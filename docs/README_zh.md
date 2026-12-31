<h1 align="center">UADFuse</h1>

<p align="center">
  <strong>一次前向计算，联合复原并融合可见光与红外图像</strong><br>
  <a href="https://ggamaz.github.io/UADFuse/">项目主页</a> ·
  <a href="assets/UADFuse.pdf">AAAI 2027 论文</a> ·
  <a href="https://huggingface.co/nonameplease/UADFuse">预训练权重</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#训练和蒸馏">训练</a> ·
  <a href="assets/UADFuse.bib">BibTeX</a> ·
  <a href="../README.md">English</a>
</p>

<table>
  <thead>
    <tr><th width="33.33%" align="center">可见光</th><th width="33.33%" align="center">红外</th><th width="33.33%" align="center">UADFuse</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="assets/scenes/stripe-vi.jpg" alt="夜间路口的汽车和行人"></td>
      <td><img src="assets/scenes/stripe-ir.jpg" alt="带竖向条纹的红外图"></td>
      <td><img src="assets/scenes/stripe-fused.png" alt="车辆和行人的融合结果"></td>
    </tr>
    <tr>
      <td><img src="assets/scenes/noise25-vi.jpg" alt="可见光图像中的夜间噪声"></td>
      <td><img src="assets/scenes/noise25-ir.jpg" alt="停放车辆后面的行人"></td>
      <td><img src="assets/scenes/noise25-fused.png" alt="车辆和树后行人的融合结果"></td>
    </tr>
  </tbody>
</table>

两组 DeMMI-RF 样例均取自 [LLVIP](https://bupt-ai-cz.github.io/LLVIP/)，从上到下分别为红外条纹干扰、可见光噪声。[全部方法对比（PDF）](assets/comparison.pdf)

在[交互式图廊](https://ggamaz.github.io/UADFuse/#gallery)浏览九组样例。拖动分界线对比输入和融合结果，切换到「三图联动」即可同步放大相同位置。[离线浏览说明](site.md)

## 论文

**[UADFuse: Uncertainty-Aware Distillation Learning of Generative Priors for Robust Multi-Modal Image Fusion](assets/UADFuse.pdf)**<br>
Yiming Sun、Shengmin Song、Xin Li · AAAI 2027

训练时，扩散教师为每对图像生成多张候选图。我们从中选出参考图，再根据候选图之间的差异估计逐像素置信度。候选图一致的区域，学生更多地学习参考图。分歧较大的区域，学生更依赖传感器输入。**推理时只运行学生模型。**

![离线教师采样、参考图选择、不确定性估计和学生蒸馏](assets/figures/framework.png)

## 快速开始

在 Linux 下使用 Python 3.12、PyTorch 2.8 和 torchvision 0.23。以下命令会下载[学生权重](https://huggingface.co/nonameplease/UADFuse/resolve/main/student.pth)（141 MiB），并融合仓库自带的 M3SVD 样例。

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

输出文件为 `outputs/m3svd.png`。输入时请使用已配准且尺寸相同的图像对。模型读取 RGB 可见光图和单通道红外图，可用 `--device cpu` 或 `--device cuda:0` 指定设备。自备权重时，跳过下载并将 `--model_path` 指向对应文件。

批量推理会按相对子目录和文件名匹配图像，允许扩展名不同。若使用了自定义网络结构，请追加 `--config runs/student/effective_config.yaml`。

```bash
python -m uadfuse.student.infer --model_path weights/student.pth \
  --vi_dir data/test/vi --ir_dir data/test/ir --output_dir outputs/test
```

## 实验结果

下表摘自论文表 1，箭头表示改善方向。DeMMI-RF 表格、展示图和公开模型采用了不同的实验权重，输出可能有差异。

| 数据集 | QNCIE ↑ | SCD ↑ | N<sub>abf</sub> ↓ | SSIM ↑ | MUSIQ ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DeMMI-RF | 0.8896 | 1.8956 | 0.0026 | 0.6542 | 44.5626 |
| EMS | 0.8779 | 1.8137 | 0.0111 | 0.6412 | 42.4914 |
| DVTOD | 0.8563 | 1.6189 | 0.0016 | 0.5451 | 28.2839 |
| M3SVD | 0.8835 | 1.8191 | 0.0089 | 0.6624 | 51.6021 |

论文表 6 在 RTX 4090 上测得每对 DeMMI-RF 图像的推理耗时为学生 **43.30 ms**、四步扩散教师 **479.40 ms**，学生推理速度为教师的 **11.1 倍**。

## 训练和蒸馏

### 1. 建立配对清单

每组文件夹下的相对文件名应一一对应。下例使用退化输入、干净参考图和已增强的源图。增强结果由使用者提供，缺少相应图像时可省略 `--enhanced`，并在训练学生时指定 `--source_loss_source input`。

```bash
python -m uadfuse.manifest --vi data/train/vi --ir data/train/ir \
  --targets data/train/clean_vi data/train/clean_ir \
  --enhanced data/train/enhanced_vi data/train/enhanced_ir \
  --output data/pairs.json
python -m uadfuse.manifest --vi data/val/vi --ir data/val/ir \
  --targets data/val/clean_vi data/val/clean_ir --output data/val.json
```

### 2. 准备扩散教师

先安装教师依赖并准备[两个基础模型](../weights/README.md#teacher-sampling)。使用发布的教师权重生成监督时，跳过预训练，直接执行第 3 节。

```bash
python -m pip install -r requirements-teacher.txt
```

如需自行预训练，运行以下命令。

```bash
python -m uadfuse.teacher.degrade --clean data/clean --output data/degraded \
  --manifest data/teacher_train.json --seed 42
python -m uadfuse.teacher.train --config configs/teacher.yaml
```

预训练使用同一张干净图生成两种退化视图。默认启用 BF16 和 PyTorch SDPA，感知损失首次运行可能下载 VGG19 和 LPIPS 权重。使用真实双模态干净参考做 LoRA 微调时，请参考[微调配置和权重加载区别](training.md#optional-fusion-fine-tuning)。

### 3. 生成教师监督

```bash
curl -fL -C - https://huggingface.co/nonameplease/UADFuse/resolve/main/teacher.pt -o weights/teacher.pt.part &&
  mv weights/teacher.pt.part weights/teacher.pt
python -m uadfuse.teacher.infer --ckpt weights/teacher.pt \
  --manifest data/pairs.json --output outputs/teacher --seeds 4 --steps 4
python -m uadfuse.teacher.postprocess --manifest data/pairs.json \
  --root outputs/teacher --seeds 4 --output data/train.json
```

后处理默认使用干净双模态图，按 Qabf、Qy 和 MS-SSIM 的平均排名选择参考图。若无干净参考，可在生成清单时省略 `--targets`，并给后处理追加 `--reference medoid` 或 `--score-source input`。短边不超过 160 像素时可改用 `--metrics Qabf Qy`。

输出位于 `outputs/teacher/teacher_processed/`。训练清单的 `reference_fusion` 对应 `fusion_ref/`，`confidence_map` 对应 `reliability/`。置信度越高，学生越依赖教师。另存的 `uncertainty/` 用于分析。

### 4. 训练和评估学生

```bash
python -m uadfuse.student.train --config configs/student.yaml \
  --train_json data/train.json --test_json data/val.json
python -m uadfuse.student.train --config configs/student.yaml \
  --model_file runs/student/last.pth --test_json data/val.json
```

- 默认训练 20 万步，按原训练实际可达的四个阶段设置裁剪尺寸。另有 [六阶段配置](../configs/student_six_stages.yaml)，将第四个切换点从 860000 调至 86000。它属于可选实验设置。
- 没有验证集可加 `--val_every 0`。仅检查训练流程时，使用 `configs/student_smoke.yaml` 跑两步即可。小模型权重只适配该配置。
- 断点续训使用 `--resume runs/student/checkpoint_last.pth`。推理可以加载 `last.pth`、`best.pth` 或完整训练断点。
- 默认评估输出 PSNR 和 SSIM。执行 `python -m pip install -r requirements-metrics.txt` 后，给评估命令添加 `--full_metrics --save_path outputs/eval` 可输出 25 项指标及 CSV 汇总。首次使用无参考指标时可能下载额外权重。

<details>
<summary><strong>运行 CPU 测试</strong></summary>

以下 CPU 测试使用合成输入，无需数据集和预训练权重。[蒸馏测试](../tests/test_distillation.py)检查教师候选图之间的差异如何影响置信度，以及置信度如何改变学生模型的梯度。[端到端测试](../tests/test_pipeline.py)用轻量采样器模拟扩散教师，实际执行候选图选择、学生训练和断点恢复，再逐像素比较单图与目录推理的输出。

```bash
python -m pip install -r requirements-dev.txt
OMP_NUM_THREADS=2 python -m pytest -q
```

</details>

## 引用与许可

[下载 BibTeX](assets/UADFuse.bib) · [MIT 许可](../LICENSE) · [第三方声明](../THIRD_PARTY_NOTICES.md) · [模型许可](https://huggingface.co/nonameplease/UADFuse)
