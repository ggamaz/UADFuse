# UADFuse 中文使用说明

**UADFuse 已被 AAAI 2027 录用。**

[论文 PDF](assets/UADFuse.pdf) · [项目主页](index.html) · [Hugging Face 权重](https://huggingface.co/nonameplease/UADFuse) · [BibTeX](assets/UADFuse.bib) · [English](../README.md) · [完整训练参数与数据格式](training.md) · [第三方声明](../THIRD_PARTY_NOTICES.md)

本地打开 `docs/index.html`，或在仓库根目录执行 `python -m http.server 8000 --bind 127.0.0.1 --directory docs`，访问 [本地主页](http://127.0.0.1:8000/)。右上角可切换中文。页面提供九组图像联动放大、滑动对比和四个数据集的论文结果。[维护说明](site.md)列出了图像及表格来源。

UADFuse 对已配准的可见光和红外图像进行联合复原与融合。训练时，扩散教师用不同随机种子生成多张候选图，从中选择参考图，并根据逐像素差异估计置信度。学生模型采用双编码器 Restormer，分别提取两种模态的特征，在低分辨率特征层进行融合，再解码为 RGB 图像。

**推理只需下载[学生权重](https://huggingface.co/nonameplease/UADFuse/resolve/main/student.pth)（141 MiB）。** 生成蒸馏监督时再下载[教师权重](https://huggingface.co/nonameplease/UADFuse/resolve/main/teacher.pt)（7.29 GiB）并准备基础模型。

## 环境和自检

所有命令均在仓库根目录执行。参考环境为 Linux、Python 3.12、PyTorch 2.8 和 torchvision 0.23。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

以下 CPU 测试使用合成输入，无需数据集和预训练权重。[蒸馏测试](../tests/test_distillation.py)检查教师候选图之间的差异如何影响置信度，以及置信度如何改变学生模型的梯度。[端到端测试](../tests/test_pipeline.py)用轻量采样器模拟扩散教师，实际执行候选图选择、学生训练和断点恢复，再逐像素比较单图与目录推理的输出。

```bash
python -m pip install -r requirements-dev.txt
OMP_NUM_THREADS=2 python -m pytest -q
```

## 使用训练好的学生模型

下面的命令会下载学生权重并处理仓库自带的 M3SVD 样例。使用自己的权重时，跳过下载并将 `--model_path` 指向相应文件。论文表格和部分展示图使用了不同的实验权重，实际输出可能略有差异。详见[权重与校验说明](../weights/README.md)。

单对图像的尺寸必须相同。模型保留可见光颜色，将红外图读作单通道，输出恢复至输入尺寸。可以用 `--device cpu` 切换到 CPU。

```bash
curl -fL https://huggingface.co/nonameplease/UADFuse/resolve/main/student.pth -o weights/student.pth
python -m uadfuse.student.infer --model_path weights/student.pth \
  --vi_path docs/assets/scenes/m3svd-vi.jpg \
  --ir_path docs/assets/scenes/m3svd-ir.jpg \
  --output_path outputs/m3svd.png
```

批量推理会按相对子目录和文件名匹配图像，允许扩展名不同。若使用了自定义网络结构，请追加 `--config runs/student/effective_config.yaml`。

```bash
python -m uadfuse.student.infer --model_path weights/student.pth \
  --vi_dir data/test/vi --ir_dir data/test/ir --output_dir outputs/test
```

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
