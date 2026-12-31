# Data, training and evaluation

Run commands from the UADFuse root. Each stage can be run separately. The [student](../configs/student.yaml) can use previously prepared supervision. Only training or running the diffusion teacher requires the teacher environment.

## 1. Prepare aligned data

Organize each modality in its own folder. The indexer matches relative stems across all supplied directories, allows different image extensions and rejects duplicate stems, missing partners and mismatched dimensions. Nested folders can group datasets or degradations. Co-registration is the data provider's responsibility.

```text
data/
  train/
    vi/scene.png
    ir/scene.png
    clean_vi/scene.png
    clean_ir/scene.png
    enhanced_vi/scene.png
    enhanced_ir/scene.png
  val/
    vi/example.png
    ir/example.png
    clean_vi/example.png
    clean_ir/example.png
```

```bash
python -m uadfuse.manifest --vi data/train/vi --ir data/train/ir \
  --targets data/train/clean_vi data/train/clean_ir \
  --enhanced data/train/enhanced_vi data/train/enhanced_ir \
  --output data/pairs.json

python -m uadfuse.manifest --vi data/val/vi --ir data/val/ir \
  --targets data/val/clean_vi data/val/clean_ir --output data/val.json
```

The manifest is a JSON list. Paths written by these commands are relative to the repository working directory. Keep `data_base_path` and `data.image_folder` empty for these manifests. Existing absolute paths also work locally. Keep validation examples separate from training.

| Field | Role |
| --- | --- |
| `id` | Relative output stem, e.g. `haze/scene`. The visible filename stem is the fallback. |
| `input_vi`, `input_ir` | Degraded visible and infrared inputs |
| `instruction_fusion` | Restoration request for the teacher, set with `--prompt` |
| `target_vi`, `target_ir` | Clean modalities for teacher supervision, default candidate ranking and student validation |
| `enhanced_vi`, `enhanced_ir` | Pre-enhanced source pair used by the default student source loss |
| `reference_fusion` | Selected teacher RGB prediction |
| `confidence_map` | Grayscale reliability PNG. Higher values give the teacher more weight. |

For a common clean restoration target, pass the same folder twice after `--targets`. Enhanced images are external inputs. If unavailable, omit `--enhanced` and set `--source_loss_source input` when training. If clean images are unavailable, omit `--targets` and use the alternative ranking and validation settings below. Source and target images are never substituted silently.

## 2. Train a teacher or use an existing checkpoint

Install `requirements-teacher.txt`. Prepare local copies of `Qwen/Qwen3.5-0.8B` and `Skywork/UniPic2-SD3.5M-Kontext-2B` from their respective providers under the terms for those models.

```text
weights/
  Qwen3.5-0.8B/                 # config, tokenizer and model shards
  UniPic2-SD3.5M-Kontext-2B/
    scheduler/
    transformer/
    vae/
```

The base models initialize the network. A trained fusion checkpoint also contains learned projections, queries and adapted network weights. To skip training, [download the teacher](../weights/README.md#teacher-sampling) and use `--ckpt weights/teacher.pt` in section 3. The default attention backend is PyTorch SDPA. FlashAttention is optional.

### Synthetic restoration pretraining

Generate two differently degraded views from each clean training image. The generator combines exposure, blur, glare and low-light transformations with noise, compression and occasional spatial perturbations. Both target fields refer to the same clean original.

```bash
python -m uadfuse.teacher.degrade --clean data/clean --output data/degraded \
  --manifest data/teacher_train.json --seed 42 --workers 4
python -m uadfuse.teacher.train --config configs/teacher.yaml
```

The [base recipe](../configs/teacher.yaml) trains the diffusion transformer and connector with VLM adapters and a frozen VAE. Its diffusion and pixel losses supervise restoration. The default perceptual losses may download VGG19 and LPIPS weights. For offline use, populate their caches first. These configs are training recipes for the released code. Exact reproduction of any historical checkpoint also depends on the original data, weights, attention backend and training settings.

Teacher training uses one process and defaults to BF16 on CUDA. Use `CUDA_VISIBLE_DEVICES` to select GPUs. When two GPUs are visible, append `--opts model.training.vlm_device=cuda:0 model.training.dit_device=cuda:1` to split the model. The default sampler adjusts batch size by image area. To use a fixed square crop and batch size, append `--opts data.image_size=512 train.batch_size=1`.

### Optional fusion fine-tuning

Use aligned clean VI/IR targets and the [LoRA recipe](../configs/teacher_lora.yaml) to train the DiT adapters and connector with intensity, gradient and chroma losses. The VLM and VAE are frozen.

```bash
python -m uadfuse.teacher.train --config configs/teacher_lora.yaml \
  --opts data.data_path=data/pairs.json \
  model.pretrained_pth=runs/teacher/checkpoint-best/model.pt
```

- `model.pretrained_pth` loads compatible base tensors before creating new adapters. It drops old LoRA tensors. Merge any adapters that you intend to retain into the base weights before using this option.
- `resume_model` loads matching model weights after adapter setup. `resume` takes a checkpoint directory containing model, optimizer, scheduler and training state.
- Runs save a resolved `run_config.yaml`, logging data, numbered checkpoints and `checkpoint-best`. The teacher selects the lowest training loss at a save step. These checkpoints can be large. Set a new `output_dir` for each run.

## 3. Generate candidates

```bash
python -m uadfuse.teacher.infer --config configs/teacher.yaml \
  --ckpt runs/teacher/checkpoint-best/model.pt \
  --manifest data/pairs.json --output outputs/teacher \
  --seeds 4 --seed 3407 --steps 4 --max-side 1280 --batch-size 1
```

For the fine-tuned model, use `configs/teacher_lora.yaml` and its matching `runs/teacher_lora/checkpoint-best/model.pt`. The saved `run_config.yaml` is also usable. To relocate either base model, append `--opts model.qwen_path=PATH model.sd3_path=PATH`.

The sampler groups equal working resolutions, pads to multiples of 16, crops padding and restores the original size. The seed sequence depends on batch order and batch size. Keep the manifest, batching, image limit and backend fixed for comparisons. For a small CPU check, add `--device cpu --max-side 64 --steps 2 --seeds 2`. CPU loading still needs enough RAM for the complete teacher.

## 4. Select a reference and compute confidence

```bash
python -m uadfuse.teacher.postprocess --manifest data/pairs.json \
  --root outputs/teacher --seeds 4 --output data/train.json
```

Use the same seed count as sampling, or a smaller prefix of at least two seeds. Raw predictions must be under `teacher_raw/both_seed000/<id>.png`, `both_seed001` and so on. The default reference is the candidate with the highest mean normalized rank across Qabf, Qy and MS-SSIM, measured against the clean source pair. The ranking is only used to prepare supervision. These targets are not needed for student inference.

- For pairs without clean targets, use `--score-source input` or choose `--reference medoid` or `--reference mean`. The medoid minimizes mean absolute distance to the other candidates.
- MS-SSIM needs both dimensions greater than 160. For smaller inputs, pass `--metrics Qabf Qy`.
- By default, the uncertainty score is the per-pixel mean RGB variance across seeds plus 0.5 times the variance of grayscale Sobel magnitude. Per-image percentiles 1 and 99 normalize it to [0, 1]. Confidence is the Gaussian-smoothed complement of uncertainty, with sigma 1. Set `--reliability source_consistency` to also use local source-gradient correlations.
- Use a separate output root for each experiment. Rerunning postprocessing in the same root updates the processed files.

```text
outputs/teacher/
  teacher_raw/both_seed000/scene.png
  teacher_raw/both_seed001/scene.png
  ...
  teacher_processed/fusion_ref/scene.png
  teacher_processed/reliability/scene.png
  teacher_processed/uncertainty/scene.png
  teacher_processed/selection/scene.json
```

The output manifest retains all original fields and adds `reference_fusion` and `confidence_map`. The latter points to **reliability**.

## 5. Train the student

```bash
python -m uadfuse.student.train --config configs/student.yaml \
  --train_json data/train.json --test_json data/val.json
```

The default objective uses a per-pixel confidence C. Grayscale supervision mixes reference and source losses. Chroma supervision is separate.

```text
L = mean(4 C L_ref + (1 - C) L_source + 0.1 L_color)
```

| Mode | Required supervision in addition to the two inputs |
| --- | --- |
| `uncertainty_guided` | Reference, confidence and source pair |
| `reference_only` | Reference |
| `source_only` | Source pair |
| `uniform` | Reference and source pair, with a constant `--uniform_u` confidence by default |

The source pair is selected by `--source_loss_source enhanced` or `--source_loss_source input`. To train directly on input pairs without a teacher or validation set, run the following baseline.

```bash
python -m uadfuse.student.train --config configs/student.yaml \
  --train_json data/pairs.json --distill_mode source_only \
  --source_loss_source input --val_every 0 --save_path runs/source_only
```

For a two-step CPU integration run using teacher supervision, use `CUDA_VISIBLE_DEVICES="" python -m uadfuse.student.train --config configs/student_smoke.yaml`. This small model uses `data/train.json`, consumes the input pair as sources and skips validation. Use its own config for inference.

The default 200,000-iteration schedule preserves the four patch sizes reached by the original configuration. Its fourth milestone was 860,000, so the 320 and 384 stages were unreachable. [student_six_stages.yaml](../configs/student_six_stages.yaml) is a separate alternative with the fourth milestone set to 86,000. For limited memory, lower the batch size at each stage, for example `--batch_size 4 2 1 1` for the default schedule.

Training writes `effective_config.yaml`, `last.pth` and `checkpoint_last.pth` under `runs/student`. The full checkpoint includes optimizer and scheduler state. Validation also saves `best.pth` and `checkpoint_best.pth` when both mean PSNR and SSIM improve. To resume, run the original command with `--resume runs/student/checkpoint_last.pth`.

## 6. Evaluate

```bash
python -m uadfuse.student.train --config configs/student.yaml \
  --model_file runs/student/last.pth --test_json data/val.json
```

PSNR uses the mean of the two grayscale source MSEs. SSIM averages the two source comparisons. For all 25 metrics, run `python -m pip install -r requirements-metrics.txt`, provide images larger than 160 pixels on both axes and add `--full_metrics --save_path outputs/eval`. The command saves PNGs and CSVs in `outputs/eval/full_test/iter_0/`. NIQE, BRISQUE and MUSIQ may fetch their model files on first use. Multiple manifests may follow `--test_json`. In training, full evaluation is disabled by default and can be scheduled with `--full_test_every 10000`.
