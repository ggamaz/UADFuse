# Model weights

Download the checkpoints from [nonameplease/UADFuse on Hugging Face](https://huggingface.co/nonameplease/UADFuse). Git tracks only this guide in the `weights/` directory. Run the commands below from the repository root.

| What you want to run | Local path | Source |
| --- | --- | --- |
| Student inference | `weights/student.pth` | [Student](https://huggingface.co/nonameplease/UADFuse/resolve/main/student.pth) (141 MiB) |
| Teacher training and sampling | `weights/Qwen3.5-0.8B/` | [Qwen model and tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B) |
| Teacher training and sampling | `weights/UniPic2-SD3.5M-Kontext-2B/` | [UniPic2](https://huggingface.co/Skywork/UniPic2-SD3.5M-Kontext-2B) with `scheduler/`, `transformer/` and `vae/` |
| Teacher sampling | `weights/teacher.pt` | [Diffusion teacher](https://huggingface.co/nonameplease/UADFuse/resolve/main/teacher.pt) (7.29 GiB), plus both base models above |

## Student inference

Only the student is needed to fuse an image pair. For a custom architecture, pass `--config` with that run's `effective_config.yaml`.

```bash
curl -fL https://huggingface.co/nonameplease/UADFuse/resolve/main/student.pth -o weights/student.pth
python -m uadfuse.student.infer --model_path weights/student.pth \
  --vi_path docs/assets/scenes/m3svd-vi.jpg \
  --ir_path docs/assets/scenes/m3svd-ir.jpg \
  --output_path outputs/m3svd.png
```

The [paper and gallery](../docs/site.md#paper-and-experiments) use different experimental checkpoints. Outputs from the released student may vary.

## Teacher sampling

**Powered by Stability AI**

Install the teacher dependencies and prepare the two base models and a manifest as described in the [training guide](../docs/training.md). The released teacher contains the inference tensors and works with `configs/teacher.yaml`. It omits training-only loss modules and optimizer state. If you already have references and confidence maps, student training can skip this stage.

```bash
curl -fL -C - https://huggingface.co/nonameplease/UADFuse/resolve/main/teacher.pt -o weights/teacher.pt.part &&
  mv weights/teacher.pt.part weights/teacher.pt
python -m uadfuse.teacher.infer --config configs/teacher.yaml --ckpt weights/teacher.pt \
  --manifest data/pairs.json --output outputs/teacher --seeds 4 --steps 4
```

See the [model card](https://huggingface.co/nonameplease/UADFuse) for the teacher's upstream licenses and [attributions](https://huggingface.co/nonameplease/UADFuse/blob/main/NOTICE.txt).

## Verify downloads

Compare downloaded files against the [SHA-256 checksums](https://huggingface.co/nonameplease/UADFuse/blob/main/SHA256SUMS). On Linux, the following verifies whichever of the two checkpoints you downloaded.

```bash
curl -fL https://huggingface.co/nonameplease/UADFuse/resolve/main/SHA256SUMS -o weights/SHA256SUMS
(cd weights && sha256sum --check --ignore-missing SHA256SUMS)
```
