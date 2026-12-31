# UADFuse

**Uncertainty-Aware Distillation Learning of Generative Priors for Robust Multi-Modal Image Fusion**

Yiming Sun, Shengmin Song and Xin Li

**Accepted at AAAI 2027**

[Paper (PDF)](docs/assets/UADFuse.pdf) · [Project page](#project-page) · [Hugging Face](https://huggingface.co/nonameplease/UADFuse) · [BibTeX](docs/assets/UADFuse.bib) · [中文说明](docs/README_zh.md) · [Model weights](weights/README.md) · [Data and training](docs/training.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

UADFuse restores and fuses aligned visible and infrared images. A diffusion teacher generates several candidate restorations per pair. Agreement between candidates determines how strongly a dual-encoder Restormer student follows the teacher at each pixel.

**For inference, download only the [student weights](https://huggingface.co/nonameplease/UADFuse/resolve/main/student.pth) (141 MiB).** The [diffusion teacher](https://huggingface.co/nonameplease/UADFuse/resolve/main/teacher.pt) is available separately for generating supervision. This repository includes training, inference, data preparation, evaluation and tests.

```mermaid
flowchart LR
    A[Visible + infrared] --> B[Diffusion teacher]
    B --> C[Multi-seed candidates]
    C --> D[Ranked reference]
    C --> E[Pixel confidence]
    D --> F[Student training]
    E --> F
    A --> F
    F --> G[Student weights]
    G --> H[Student inference]
    I[New image pair] --> H
    H --> J[Fused RGB image]
```

## Project page

Open [docs/index.html](docs/index.html) locally or serve the bilingual site from the repository root with `python -m http.server 8000 --bind 127.0.0.1 --directory docs`. Visit [localhost:8000](http://127.0.0.1:8000/) to compare the two inputs and student predictions across nine scenes. The table shows the paper's reported results, independent of any local training run.

The site uses only relative asset paths and needs no build. For GitHub Pages, the publishing source is the `/docs` folder on `main`. See [site notes](docs/site.md) for asset provenance and maintenance.

## Getting started

Run all commands from the repository root. The reference environment is Linux, Python 3.12, PyTorch 2.8 and torchvision 0.23. Use matching PyTorch and torchvision builds for your platform.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Goal | Additional installation |
| --- | --- |
| Student training and inference, reference selection and confidence maps | None |
| Diffusion teacher training or sampling | `python -m pip install -r requirements-teacher.txt` |
| All 25 evaluation metrics | `python -m pip install -r requirements-metrics.txt` |
| CPU tests and lint | `python -m pip install -r requirements-dev.txt` |

### Check the installation without downloading weights

```bash
python -m pip install -r requirements-dev.txt
OMP_NUM_THREADS=2 python -m pytest -q
```

The [distillation tests](tests/test_distillation.py) check how disagreement between teacher samples affects confidence and how confidence steers student gradients. The [pipeline test](tests/test_pipeline.py) uses a small stand-in for the diffusion teacher. It runs candidate selection, student training and checkpoint resume on CPU, then compares single-image and directory predictions pixel by pixel.

### Fuse a single pair

Download the student and try the included M3SVD pair. For your own checkpoint, set `--model_path` to its path. See the [weights guide](weights/README.md) for checksums and teacher setup.

```bash
curl -fL https://huggingface.co/nonameplease/UADFuse/resolve/main/student.pth -o weights/student.pth
python -m uadfuse.student.infer --model_path weights/student.pth \
  --vi_path docs/assets/scenes/m3svd-vi.jpg \
  --ir_path docs/assets/scenes/m3svd-ir.jpg \
  --output_path outputs/m3svd.png
```

The visible image is read as RGB and the infrared image as grayscale. Inputs must be aligned and have the same dimensions. Padding is removed before saving the fused RGB image. Use `--device cpu` or `--device cuda:0` to select a device. For a custom architecture, pass `--config runs/student/effective_config.yaml` from the same training run.

### Fuse folders

```bash
python -m uadfuse.student.infer --model_path weights/student.pth \
  --vi_dir data/test/vi --ir_dir data/test/ir --output_dir outputs/test
```

Folders are searched recursively. Matching first uses the relative path, then the filename stem in the same subfolder. Output PNGs keep the visible image's subfolder structure. Unmatched inputs and duplicate output names are reported. For several datasets, use equal-length lists with `--vi_dirs`, `--ir_dirs` and `--output_dirs`.

## Training and evaluation

The [training guide](docs/training.md) covers synthetic degradations, teacher initialization and LoRA fine-tuning, multi-seed sampling, uncertainty and confidence, student distillation, checkpoints and evaluation. If teacher outputs are already available, start with postprocessing. For an input-only baseline, train the student with `--distill_mode source_only --source_loss_source input`.

| Component | Purpose |
| --- | --- |
| [uadfuse/manifest.py](uadfuse/manifest.py) | Validate alignment and write a shared JSON manifest |
| [uadfuse/teacher](uadfuse/teacher) | Qwen3.5, connector, SD3 transformer, sampling and supervision |
| [uadfuse/student](uadfuse/student) | Dual encoders, late fusion, decoder, losses and inference |
| [uadfuse/metrics](uadfuse/metrics) | Image fusion metrics shared by the teacher and student |
| [configs](configs) | Standard, alternate and CPU test configurations |

## License and acknowledgments

The original project carries the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for adapted components and model dependencies. This work builds on Restormer, Qwen3.5, UniPic2, DeepGen, Diffusers, Transformers, PEFT, PyIQA and pytorch-msssim.
