<h1 align="center">UADFuse</h1>

<p align="center">
  <strong>Joint restoration and fusion of visible and infrared images in a single pass</strong><br>
  <a href="https://ggamaz.github.io/UADFuse/">Project page</a> ·
  <a href="docs/assets/UADFuse.pdf">AAAI 2027 Paper</a> ·
  <a href="https://huggingface.co/nonameplease/UADFuse">Pretrained models</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/training.md">Training</a> ·
  <a href="#citation">BibTeX</a> ·
  <a href="docs/README_zh.md">中文</a>
</p>

<table>
  <thead>
    <tr><th width="33.33%" align="center">Visible</th><th width="33.33%" align="center">Infrared</th><th width="33.33%" align="center">UADFuse</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="docs/assets/scenes/stripe-vi.jpg" alt="Car and pedestrians at a crossing"></td>
      <td><img src="docs/assets/scenes/stripe-ir.jpg" alt="Vertical stripes across the thermal image"></td>
      <td><img src="docs/assets/scenes/stripe-fused.png" alt="Fused view of the car and pedestrians"></td>
    </tr>
    <tr>
      <td><img src="docs/assets/scenes/noise25-vi.jpg" alt="Noisy night scene with a parked car"></td>
      <td><img src="docs/assets/scenes/noise25-ir.jpg" alt="Pedestrians behind parked cars"></td>
      <td><img src="docs/assets/scenes/noise25-fused.png" alt="Fused view of the pedestrians and the parked car"></td>
    </tr>
  </tbody>
</table>

**DeMMI-RF examples.** From top to bottom, infrared stripe noise and visible image noise on [LLVIP](https://bupt-ai-cz.github.io/LLVIP/) frames. [Compare all methods (PDF)](docs/assets/comparison.pdf).

[Explore nine scenes in the interactive gallery](https://ggamaz.github.io/UADFuse/#gallery). Drag the slider to compare either input with UADFuse, or select **Three views** for synchronized zoom. [Offline viewing instructions](docs/site.md).

## Paper

**[UADFuse: Uncertainty-Aware Distillation Learning of Generative Priors for Robust Multi-Modal Image Fusion](docs/assets/UADFuse.pdf)**<br>
Yiming Sun, Shengmin Song and Xin Li · AAAI 2027

A diffusion teacher generates several possible restorations for each image pair. We select a reference by ranking the candidates and measure how much they disagree at each pixel. Where samples agree, the student learns from the reference. At uncertain edges and textures, it relies more on the sensor inputs. **Only the student runs at inference time.**

![UADFuse framework showing offline teacher sampling, reference selection, uncertainty estimation and student distillation](docs/assets/figures/framework.png)

## Quick start

Use Python 3.12 with PyTorch 2.8 and torchvision 0.23. The following commands download the [student checkpoint](https://huggingface.co/nonameplease/UADFuse/resolve/main/student.pth) (141 MiB) and fuse an included M3SVD pair.

```bash
git clone https://github.com/ggamaz/UADFuse.git
cd UADFuse
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
curl -fL https://huggingface.co/nonameplease/UADFuse/resolve/main/student.pth -o weights/student.pth

python -m uadfuse.student.infer --model_path weights/student.pth \
  --vi_path docs/assets/scenes/m3svd-vi.jpg \
  --ir_path docs/assets/scenes/m3svd-ir.jpg \
  --output_path outputs/m3svd.png
```

Open `outputs/m3svd.png` to see the fused RGB image. To use your own pair, supply aligned inputs of the same size. The visible image is read as RGB and the infrared image as grayscale. Append `--device cpu` or `--device cuda:0` to select a device.

<details>
<summary><strong>Batch inference and custom checkpoints</strong></summary>

```bash
python -m uadfuse.student.infer --model_path weights/student.pth \
  --vi_dir data/test/vi --ir_dir data/test/ir --output_dir outputs/test
```

Files are paired by relative path, then by stem within each subfolder. Output PNGs follow the visible folder structure. Use `--vi_dirs`, `--ir_dirs` and `--output_dirs` for several datasets. For a custom model, pass the matching `--config runs/student/effective_config.yaml` and `--model_path`.

</details>

## Results

Student results from Table 1. Arrows indicate the preferred direction. The DeMMI-RF table, examples and released weights use different checkpoints. Outputs may vary.

| Dataset | QNCIE ↑ | SCD ↑ | N<sub>abf</sub> ↓ | SSIM ↑ | MUSIQ ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DeMMI-RF | 0.8896 | 1.8956 | 0.0026 | 0.6542 | 44.5626 |
| EMS | 0.8779 | 1.8137 | 0.0111 | 0.6412 | 42.4914 |
| DVTOD | 0.8563 | 1.6189 | 0.0016 | 0.5451 | 28.2839 |
| M3SVD | 0.8835 | 1.8191 | 0.0089 | 0.6624 | 51.6021 |

On one DeMMI-RF pair, the student took **43.30 ms** on an RTX 4090, compared with **479.40 ms** for the four-step teacher (**11.1×** speedup, Table 6).

## Training and evaluation

| Task | Resources |
| --- | --- |
| Prepare paired images | [Dataset layout and manifests](docs/training.md#1-prepare-aligned-data) |
| Generate references and confidence maps | [Teacher checkpoint and dependencies](weights/README.md#teacher-sampling) · [Sampling](docs/training.md#3-generate-candidates) |
| Train and evaluate the student | [Training guide](docs/training.md) · [Student configuration](configs/student.yaml) |
| Verify downloads | [SHA-256 checksums](weights/README.md#verify-downloads) |

<details>
<summary><strong>Run the CPU tests</strong></summary>

The tests exercise uncertainty estimation, distillation, checkpoint resume and inference on synthetic data.

```bash
python -m pip install -r requirements-dev.txt
OMP_NUM_THREADS=2 python -m pytest -q
```

</details>

## Citation

```bibtex
@inproceedings{sun2027uadfuse,
  title     = {{UADFuse}: Uncertainty-Aware Distillation Learning of Generative Priors for Robust Multi-Modal Image Fusion},
  author    = {Sun, Yiming and Song, Shengmin and Li, Xin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and acknowledgments

The original UADFuse code is released under the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) and the [model card](https://huggingface.co/nonameplease/UADFuse) for upstream licenses and dataset terms. We thank the authors of [Restormer](https://github.com/swz30/Restormer), [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B), [UniPic2](https://huggingface.co/Skywork/UniPic2-SD3.5M-Kontext-2B), DeepGen, Diffusers, Transformers, PEFT, PyIQA and pytorch-msssim.
