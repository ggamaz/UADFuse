import json
import math
import os
import random
from collections import OrderedDict
from glob import glob

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset, Sampler
from tqdm.auto import tqdm

from uadfuse.teacher.utils import paired_random_crop


class BucketBatchSampler(Sampler):
    """按图像尺寸分桶的 BatchSampler。

    用法::
        dataset = MaskImageEditDataset(..., image_size=None)
        bucket_sampler = BucketBatchSampler(dataset, batch_size=4)
        loader = DataLoader(dataset, batch_sampler=bucket_sampler, collate_fn=...)

    每个 batch 内的样本共享相同的 spatial resolution，
    避免将所有图像强制 crop 到单一固定尺寸，同时保留随机裁剪。

    特性:
    - 小桶合并: 样本数不足 min_bucket_size 的桶自动并入面积最接近的大桶
    - 动态 batch_size: 按像素面积反比缩放，使不同分辨率的显存占用趋于一致
    """

    def __init__(
        self,
        dataset,
        batch_size,
        shuffle=True,
        drop_last=False,
        align_multiple=64,
        min_size=256,
        max_size=1280,
        min_bucket_size=None,
        base_resolution=512,
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.align_multiple = align_multiple
        self.min_size = min_size
        self.max_size = max_size
        self.base_resolution = base_resolution  # None 禁用动态 batch_size

        # 小桶合并阈值：默认 batch_size * 2，确保每个桶至少能产出 2 个以上 batch
        self.min_bucket_size = min_bucket_size if min_bucket_size is not None else batch_size * 2

        # ── Phase 1: 轻量预扫描 ──
        self.buckets = OrderedDict()
        self._build_buckets(dataset)
        raw_bucket_count = len(self.buckets)

        # ── Phase 2: 小桶合并 ──
        self._merge_small_buckets()

        # ── Phase 3: 动态 batch_size ──
        self._compute_batch_sizes()

        self.bucket_keys = list(self.buckets.keys())

        # 将每个 sample 的 target size 写回 dataset
        dataset.target_sizes = [None] * len(dataset)
        for bucket_key, indices in self.buckets.items():
            for idx in indices:
                dataset.target_sizes[idx] = bucket_key  # (h, w)

        print(
            f"Buckets: {raw_bucket_count} raw → {len(self.buckets)} after merge, "
            f"{sum(len(v) for v in self.buckets.values())} samples total"
        )
        for k, v in self.buckets.items():
            print(f"  {k[0]:4d}x{k[1]:<4d} → {len(v):5d} samples")

    @staticmethod
    def _get_image_size(image_path):
        with Image.open(image_path) as img:
            return img.size  # (w, h)

    def _build_buckets(self, dataset):
        image_folder = dataset.image_folder or ""

        for idx, sample in enumerate(
            tqdm(dataset.data_list, desc="Pre-scanning image sizes", ascii=True)
        ):
            input_v_key = "degrade_vi" if "degrade_vi" in sample else "input_v_image"
            v_path = os.path.join(image_folder, sample[input_v_key])
            w, h = self._get_image_size(v_path)

            # 对齐到 align_multiple 的倍数
            ah = ((h + self.align_multiple - 1) // self.align_multiple) * self.align_multiple
            aw = ((w + self.align_multiple - 1) // self.align_multiple) * self.align_multiple

            # clamp 到 [min_size, max_size]
            ah = max(self.min_size, min(ah, self.max_size))
            aw = max(self.min_size, min(aw, self.max_size))

            bucket_key = (ah, aw)
            self.buckets.setdefault(bucket_key, []).append(idx)

    def _merge_small_buckets(self):
        """将样本数 < min_bucket_size 的桶合并到 log-space 距离最近的大桶."""
        small = OrderedDict(
            (k, v) for k, v in self.buckets.items() if len(v) < self.min_bucket_size
        )
        large = OrderedDict(
            (k, v) for k, v in self.buckets.items() if len(v) >= self.min_bucket_size
        )

        if not small or not large:
            return

        merged_total = 0
        for (sh, sw), s_indices in small.items():
            # 按 log-space 距离找最近的大桶（相对差异，而非绝对像素差）
            best_key = min(
                large.keys(),
                key=lambda k: (
                    abs(math.log(k[0]) - math.log(sh)) + abs(math.log(k[1]) - math.log(sw))
                ),
            )
            large[best_key].extend(s_indices)
            merged_total += len(s_indices)

        # 按面积排序保持确定性
        self.buckets = OrderedDict(sorted(large.items(), key=lambda kv: kv[0][0] * kv[0][1]))
        print(
            f"Merged {len(small)} small buckets ({merged_total} samples) → {len(self.buckets)} buckets remain"
        )

    def _compute_batch_sizes(self):
        """按像素面积反比计算每个桶的 batch_size，使不同分辨率的显存占用趋于一致."""
        if self.base_resolution is None:
            self.bucket_batch_sizes = {k: self.batch_size for k in self.buckets}
            return

        base_area = self.base_resolution**2
        self.bucket_batch_sizes = {}
        for (h, w), indices in self.buckets.items():
            area = h * w
            bs = max(1, round(self.batch_size * base_area / area))
            self.bucket_batch_sizes[(h, w)] = bs

    def __iter__(self):
        if self.shuffle:
            bucket_keys = random.sample(self.bucket_keys, len(self.bucket_keys))
        else:
            bucket_keys = list(self.bucket_keys)

        for key in bucket_keys:
            indices = list(self.buckets[key])
            if self.shuffle:
                random.shuffle(indices)

            bs = self.bucket_batch_sizes[key]

            batch = []
            for idx in indices:
                batch.append(idx)
                if len(batch) == bs:
                    yield batch
                    batch = []
            if batch and not self.drop_last:
                yield batch

    def __len__(self):
        total = 0
        for key, indices in self.buckets.items():
            n = len(indices)
            bs = self.bucket_batch_sizes[key]
            if self.drop_last:
                total += n // bs
            else:
                total += (n + bs - 1) // bs
        return total


class MaskImageEditDataset(Dataset):
    def __init__(
        self,
        data_path,
        image_folder=None,
        image_size=None,
        process_type="random_crop",
        debug=False,
        gen_seq_dropout=0.5,
    ):
        super().__init__()
        self.data_path = data_path
        self._load_data(data_path)
        self.image_folder = image_folder
        self.image_size = image_size  # 为 None 时由 BucketBatchSampler 按样本提供
        self.process_type = process_type
        self.debug = debug
        self.gen_seq_dropout = gen_seq_dropout

        # 由 BucketBatchSampler 预扫描后写入，list of (h, w) or None
        self.target_sizes = None

    def _load_data(self, data_path: str):
        if data_path.endswith(".json"):
            with open(data_path, "r") as f:
                self.data_list = json.load(f)
        else:
            json_files = glob(f"{data_path}/*.json")
            data_list = []
            for json_file in json_files:
                with open(json_file, "r") as f:
                    data_list += json.load(f)
            self.data_list = data_list
        if not self.data_list:
            raise ValueError(f"No training examples in {data_path}")
        aliases = {
            "input_vi": "input_v_image",
            "input_ir": "input_ir_image",
            "target_vi": "output_v_image",
            "target_ir": "output_ir_image",
        }
        for row in self.data_list:
            for field, legacy in aliases.items():
                if field in row:
                    row.setdefault(legacy, row[field])
        print(f"Load {len(self.data_list)} data samples from {data_path}", flush=True)

    def __len__(self):
        return len(self.data_list)

    def _process_image_group(self, images, target_size=None):
        """对一组图像做对齐的 crop/resize。

        target_size: (h, w) 或 int（与 paired_random_crop 的 size 约定一致）。
        为 None 时回退到 self.image_size（兼容旧用法，image_size 为 (w, h) 或 int）。
        """
        size = target_size if target_size is not None else self.image_size
        if size is None:
            raise ValueError(
                "image_size is None and no target_size provided — use BucketBatchSampler or set image_size"
            )

        if any(image.size != images[0].size for image in images):
            raise ValueError("Training images must have identical spatial dimensions")
        pw, ph = images[0].size  # PIL: (width, height)

        if isinstance(size, int):
            crop_h, crop_w = size, size
        else:
            # 统一使用 (h, w) 约定（与 paired_random_crop 一致）
            crop_h, crop_w = size

        if pw < crop_w or ph < crop_h:
            ratio = max(crop_w / pw, crop_h / ph)
            new_w, new_h = math.ceil(pw * ratio), math.ceil(ph * ratio)
            images = [img.resize((new_w, new_h), Image.BICUBIC) for img in images]

        if self.process_type == "random_crop":
            cropped_images = paired_random_crop(images, size=size)
        elif self.process_type == "resize":
            cropped_images = [img.resize((crop_w, crop_h), Image.BICUBIC) for img in images]
        else:
            raise ValueError(f"Unknown process type: {self.process_type}")

        pixel_values = torch.stack([TF.pil_to_tensor(img) for img in cropped_images])
        pixel_values = pixel_values.float() / 255.0 * 2.0 - 1.0
        return pixel_values.unbind(0)

    def __getitem__(self, idx):
        if self.debug:
            idx = 0
        try:
            data_sample = self.data_list[idx]
            image_folder = self.image_folder or ""

            # ── 1. 加载图像 ────────────────────────────────────────────
            input_v_key = "degrade_vi" if "degrade_vi" in data_sample else "input_v_image"
            input_ir_key = "degrade_ir" if "degrade_ir" in data_sample else "input_ir_image"
            output_v_key = "clean_vi" if "clean_vi" in data_sample else "output_v_image"
            output_ir_key = "clean_ir" if "clean_ir" in data_sample else "output_ir_image"

            if random.random() < 0.2:
                visible_image = Image.open(
                    os.path.join(image_folder, data_sample[input_v_key])
                ).convert("RGB")
                infrared_image = (
                    Image.open(os.path.join(image_folder, data_sample[input_ir_key]))
                    .convert("L")
                    .convert("RGB")
                )
            else:
                visible_image = Image.open(
                    os.path.join(image_folder, data_sample[input_v_key])
                ).convert("RGB")
                infrared_image = Image.open(
                    os.path.join(image_folder, data_sample[input_ir_key])
                ).convert("RGB")
            target_vis_image = Image.open(
                os.path.join(image_folder, data_sample[output_v_key])
            ).convert("RGB")
            target_ir_image = Image.open(
                os.path.join(image_folder, data_sample[output_ir_key])
            ).convert("RGB")

            has_mask = data_sample.get("output_mask", "") != ""
            if has_mask:
                mask_image = Image.open(
                    os.path.join(image_folder, data_sample["output_mask"])
                ).convert("RGB")

            generated_sequences = []
            for p in data_sample.get("generated_sequences", []):
                img = Image.open(os.path.join(image_folder, p)).convert("RGB")
                generated_sequences.append(img)

            # ── 2. 确定该样本的目标尺寸：bucket > 固定 image_size ────
            target_size = None
            if self.target_sizes is not None and self.target_sizes[idx] is not None:
                target_size = self.target_sizes[idx]

            # ── 3. 空间对齐裁剪 ────────────────────────────────────────
            image_group = [visible_image, infrared_image, target_vis_image, target_ir_image]
            if has_mask:
                image_group.append(mask_image)
            image_group += generated_sequences

            all_pv = self._process_image_group(image_group, target_size=target_size)
            visible_pv, infrared_pv, target_vis_pv, target_ir_pv = all_pv[:4]
            if has_mask:
                mask_pv = all_pv[4]
                generated_pv = list(all_pv[5:])
            else:
                mask_pv = None
                generated_pv = list(all_pv[4:])

            # Keep modality order stable for modality CFG:
            # source[0] = visible, source[1] = infrared.
            pixel_values_src = [visible_pv, infrared_pv]
            pixel_values_src += generated_pv  # 追加生成的图像

            # 随机丢弃 generated 序列，使模型适应不同长度的 pixel_values_src
            if self.gen_seq_dropout > 0 and generated_pv:
                pixel_values_src = pixel_values_src[:2] + [
                    g for g in generated_pv if random.random() >= self.gen_seq_dropout
                ]

            prompt_visual = data_sample.get(
                "instruction_fusion", "Fuse the images to restore high quality details."
            )
            prompt_segmentation = data_sample.get(
                "instruction_segmentation", "Segment the target object and output the mask."
            )

            task_list = ["fusion"]
            task_data = {
                "fusion": {
                    "pixel_values_src": pixel_values_src,
                    "pixel_values": target_vis_pv,
                    "pixel_values_ir": target_ir_pv,
                    "text": prompt_visual,
                },
            }
            if has_mask:
                task_list.append("segmentation")
                gray_pv = TF.rgb_to_grayscale(target_vis_pv).repeat(3, 1, 1)
                task_data["segmentation"] = {
                    "pixel_values_src": [target_vis_pv, gray_pv],
                    "pixel_values": mask_pv,
                    "text": prompt_segmentation,
                }

            return dict(task_data=task_data, task_list=task_list)

        except Exception as exc:
            raise RuntimeError(f"Unable to load {self.data_path} sample {idx}") from exc


class TaskCollator:
    """将所有任务分别 collate，batch 内包含每个任务的独立子 dict。

    用法::
        collator = TaskCollator(task_weights={'fusion': 0.6, 'segmentation': 0.4})
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator)

    返回的 batch dict::

        {
            'tasks': ['fusion', 'segmentation'],
            'task_weights': {...},
            'fusion': {
                'pixel_values_src': [B, max_n, C, H, W],
                'src_mask':         [B, max_n],
                'pixel_values':     [B, C, H, W],
                'texts':            [...],
            },
            'segmentation': {
                'pixel_values_src': [B, max_n, C, H, W],
                'src_mask':         [B, max_n],
                'pixel_values':     [B, C, H, W],
                'texts':            [...],
            },
        }
    """

    def __init__(self, task_weights):
        self.task_weights = task_weights

    def _collate_task(self, batch, task):
        """Collate 单个任务的数据."""
        src_list = [torch.stack(b["task_data"][task]["pixel_values_src"]) for b in batch]
        max_n = max(s.shape[0] for s in src_list)
        src_mask = torch.zeros(len(batch), max_n, dtype=torch.bool)
        padded_src = []
        for i, s in enumerate(src_list):
            n, c, h, w = s.shape
            src_mask[i, :n] = True
            if n < max_n:
                pad = torch.zeros(max_n - n, c, h, w, dtype=s.dtype)
                s = torch.cat([s, pad], dim=0)
            padded_src.append(s)

        task_dict = dict(
            pixel_values_src=torch.stack(padded_src),
            src_mask=src_mask,
            pixel_values=torch.stack([b["task_data"][task]["pixel_values"] for b in batch]),
            texts=[b["task_data"][task]["text"] for b in batch],
        )

        if all("pixel_values_ir" in b["task_data"][task] for b in batch):
            task_dict["pixel_values_ir"] = torch.stack(
                [b["task_data"][task]["pixel_values_ir"] for b in batch]
            )

        return task_dict

    def __call__(self, batch):
        # 找出 batch 内所有样本共有的任务
        common = set(self.task_weights.keys())
        for b in batch:
            common &= set(b["task_data"].keys())
        tasks = [t for t in self.task_weights.keys() if t in common]

        collated = {"tasks": tasks, "task_weights": self.task_weights}
        for task in tasks:
            collated[task] = self._collate_task(batch, task)

        return collated
