import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as T
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import RandomCrop


def _pad_right_bottom(img: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
    """Pad only the bottom/right sides, using a mode valid for the pad size."""
    if pad_h <= 0 and pad_w <= 0:
        return img
    _, h, w = img.shape
    mode = "reflect"
    if h <= 1 or w <= 1 or pad_h >= h or pad_w >= w:
        mode = "replicate"
    return F.pad(img, (0, max(pad_w, 0), 0, max(pad_h, 0)), mode=mode)


def pad_to_multiple(img: torch.Tensor, multiple: int = 8) -> torch.Tensor:
    """Pad image so height and width are multiples of `multiple`."""
    _, h, w = img.shape
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    pad_h = new_h - h
    pad_w = new_w - w
    return _pad_right_bottom(img, pad_h, pad_w)


def _resolve_path(data_base_path: str, path_value: str) -> str:
    if not path_value:
        return ""
    if os.path.isabs(path_value):
        return path_value
    return os.path.join(data_base_path, path_value)


def _load_single_channel_map(path: str) -> torch.Tensor:
    """Load a teacher map from image/npy/npz/pt into [1, H, W] in [0, 1]."""
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        array = np.load(path)
        tensor = torch.as_tensor(array)
    elif suffix == ".npz":
        archive = np.load(path)
        key = "arr_0" if "arr_0" in archive.files else archive.files[0]
        tensor = torch.as_tensor(archive[key])
    elif suffix in {".pt", ".pth"}:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(tensor, dict):
            key = "map" if "map" in tensor else next(iter(tensor))
            tensor = tensor[key]
        tensor = torch.as_tensor(tensor)
    else:
        tensor = T.to_tensor(Image.open(path).convert("L"))

    tensor = tensor.float()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 3:
        # Accept [H, W, C] or [C, H, W], reducing multi-channel maps to one map.
        if tensor.shape[0] in {1, 3}:
            tensor = tensor.mean(dim=0, keepdim=True)
        else:
            tensor = tensor.mean(dim=-1, keepdim=False).unsqueeze(0)
    elif tensor.ndim == 4:
        tensor = tensor[0].float()
        if tensor.shape[0] != 1:
            tensor = tensor.mean(dim=0, keepdim=True)
    else:
        raise ValueError(f"Unsupported teacher map shape {tuple(tensor.shape)} for {path}")

    if tensor.max().item() > 1.5:
        tensor = tensor / 255.0
    return torch.nan_to_num(tensor, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def _resize_map_like(map_tensor: torch.Tensor, image_tensor: torch.Tensor) -> torch.Tensor:
    if map_tensor.shape[-2:] == image_tensor.shape[-2:]:
        return map_tensor
    return (
        F.interpolate(
            map_tensor.unsqueeze(0),
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        .squeeze(0)
        .clamp(0.0, 1.0)
    )


def pad_if_smaller(img: torch.Tensor, size: int) -> torch.Tensor:
    """Pad image to at least `size` in both dimensions (for crop)."""
    _, h, w = img.shape
    pad_h = max(size - h, 0)
    pad_w = max(size - w, 0)
    return _pad_right_bottom(img, pad_h, pad_w)


def _compute_padded_size(
    img_path: str,
    multiple: int,
) -> tuple[int, int]:
    """Return (padded_h, padded_w) for an image without loading full tensor."""
    with Image.open(img_path) as im:
        pw = ((im.width + multiple - 1) // multiple) * multiple
        ph = ((im.height + multiple - 1) // multiple) * multiple
    return ph, pw


def _map_tensors(
    tensors: dict[str, torch.Tensor],
    fn,
) -> dict[str, torch.Tensor]:
    return {key: fn(value) for key, value in tensors.items()}


def _crop_tensors(
    tensors: dict[str, torch.Tensor],
    top: int,
    left: int,
    height: int,
    width: int,
) -> dict[str, torch.Tensor]:
    return _map_tensors(
        tensors,
        lambda tensor: T.crop(tensor, top, left, height, width),
    )


class MultiModalRestorationDataset(Dataset):
    """Purpose-specific VI/IR restoration and fusion dataset.

    Reads samples from a JSON file with fields:
    input_vi, input_ir, enhanced_vi, enhanced_ir,
    target_vi, target_ir, reference_fusion, confidence_map, texture_map,
    random_u_map.
    """

    def __init__(
        self,
        data_base_path: str,
        json_path: str,
        data_type: str = "train",
        patch_size: int | None = None,
        length: int | None = None,
        source_loss_source: str = "enhanced",
        load_source: bool = True,
        load_targets: bool = False,
        load_reference_fusion: bool = True,
        load_confidence_map: bool = True,
        load_u_map: bool = False,
        u_map_field: str = "texture_map",
        required_input_multiple: int = 8,
    ):
        super().__init__()
        if source_loss_source not in {"input", "enhanced"}:
            raise ValueError(
                f"source_loss_source must be 'input' or 'enhanced', got {source_loss_source!r}"
            )
        if (
            isinstance(required_input_multiple, bool)
            or not isinstance(required_input_multiple, int)
            or required_input_multiple <= 0
        ):
            raise ValueError("required_input_multiple must be a positive integer")
        if u_map_field not in {"confidence_map", "texture_map", "random_u_map"}:
            raise ValueError(
                "u_map_field must be 'confidence_map', 'texture_map', or "
                "'random_u_map', "
                f"got {u_map_field!r}"
            )

        self.data_base_path = data_base_path
        self.json_path = str(json_path)
        self.data_type = data_type
        self.patch_size = patch_size
        self.source_loss_source = source_loss_source
        self.load_source = bool(load_source)
        self.load_targets = bool(load_targets)
        self.load_reference_fusion = bool(load_reference_fusion)
        self.load_confidence_map = bool(load_confidence_map)
        self.load_u_map = bool(load_u_map)
        self.u_map_field = u_map_field
        self.required_input_multiple = required_input_multiple

        with open(json_path, "r") as f:
            self.samples = json.load(f)
        if not isinstance(self.samples, list) or not self.samples:
            raise ValueError(f"Dataset JSON must contain a non-empty list: {json_path}")

        self.num = len(self.samples)
        self.sample_num = length if length is not None else self.num

        self._padded_sizes: list[tuple[int, int]] | None = None
        if data_type != "train":
            self.sample_num = min(self.num, self.sample_num)
            self._padded_sizes = []
            for sample_index, sample in enumerate(self.samples):
                vi_path = self._required_path(sample, sample_index, "input_vi")
                self._padded_sizes.append(
                    _compute_padded_size(vi_path, self.required_input_multiple)
                )

    def __len__(self) -> int:
        return self.sample_num

    def get_padded_size(self, idx: int) -> tuple[int, int]:
        """Return the padded (H, W) for sample `idx`. Only valid for non-train."""
        if self._padded_sizes is None:
            raise RuntimeError("get_padded_size() is only available for non-train datasets")
        return self._padded_sizes[idx % self.num]

    def _required_path(
        self,
        sample: dict,
        sample_index: int,
        field: str,
    ) -> str:
        if field not in sample:
            raise KeyError(
                f"Dataset JSON '{self.json_path}' sample {sample_index} "
                f"is missing required field '{field}'"
            )
        value = sample[field]
        if not value:
            raise FileNotFoundError(
                f"Dataset JSON '{self.json_path}' sample {sample_index} "
                f"has an empty required field '{field}' "
                f"for {sample.get('input_vi', '<unknown>')}"
            )
        path = _resolve_path(self.data_base_path, str(value))
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Dataset JSON '{self.json_path}' sample {sample_index} field "
                f"'{field}' does not exist for "
                f"{sample.get('input_vi', '<unknown>')}: {path}"
            )
        return path

    @staticmethod
    def _validate_spatial_alignment(tensors: dict[str, torch.Tensor]) -> None:
        expected = tensors["input_vi"].shape[-2:]
        mismatched = {
            key: tuple(tensor.shape[-2:])
            for key, tensor in tensors.items()
            if tensor.shape[-2:] != expected
        }
        if mismatched:
            raise ValueError(
                "All paired images must share the input spatial size "
                f"{tuple(expected)}, got {mismatched}"
            )

    def __getitem__(self, idx: int) -> dict:
        sample_index = idx % self.num
        sample = self.samples[sample_index]

        input_vi_path = self._required_path(sample, sample_index, "input_vi")
        input_ir_path = self._required_path(sample, sample_index, "input_ir")
        input_vi = T.to_tensor(Image.open(input_vi_path).convert("RGB"))
        input_ir = T.to_tensor(Image.open(input_ir_path).convert("L"))
        h_orig, w_orig = input_vi.shape[1], input_vi.shape[2]

        tensors = {
            "input_vi": input_vi,
            "input_ir": input_ir,
        }
        if self.load_source:
            if self.source_loss_source == "input":
                tensors["source_vi"] = input_vi
                tensors["source_ir"] = input_ir
            else:
                enhanced_vi_path = self._required_path(sample, sample_index, "enhanced_vi")
                enhanced_ir_path = self._required_path(sample, sample_index, "enhanced_ir")
                tensors["source_vi"] = T.to_tensor(Image.open(enhanced_vi_path).convert("RGB"))
                tensors["source_ir"] = T.to_tensor(Image.open(enhanced_ir_path).convert("L"))

        if self.load_targets:
            target_vi_path = self._required_path(sample, sample_index, "target_vi")
            target_ir_path = self._required_path(sample, sample_index, "target_ir")
            tensors["target_vi"] = T.to_tensor(Image.open(target_vi_path).convert("RGB"))
            tensors["target_ir"] = T.to_tensor(Image.open(target_ir_path).convert("L"))

        if self.load_reference_fusion:
            reference_fusion_path = self._required_path(sample, sample_index, "reference_fusion")
            tensors["reference_fusion"] = T.to_tensor(
                Image.open(reference_fusion_path).convert("RGB")
            )

        if self.load_confidence_map:
            confidence_path = self._required_path(sample, sample_index, "confidence_map")
            confidence_map = _load_single_channel_map(confidence_path).to(dtype=input_vi.dtype)
            tensors["confidence_map"] = _resize_map_like(confidence_map, input_vi)

        if self.load_u_map:
            u_path = self._required_path(sample, sample_index, self.u_map_field)
            u_map = _load_single_channel_map(u_path).to(dtype=input_vi.dtype)
            tensors["u_map"] = _resize_map_like(u_map, input_vi)

        self._validate_spatial_alignment(tensors)

        if self.data_type == "train":
            if self.patch_size is not None:
                tensors = _map_tensors(
                    tensors,
                    lambda tensor: pad_if_smaller(tensor, self.patch_size),
                )
                i, j, th, tw = RandomCrop.get_params(
                    tensors["input_vi"],
                    (self.patch_size, self.patch_size),
                )
                tensors = _crop_tensors(tensors, i, j, th, tw)

            if torch.rand(1) < 0.5:
                tensors = _map_tensors(tensors, T.hflip)
            if torch.rand(1) < 0.5:
                tensors = _map_tensors(tensors, T.vflip)
        else:
            tensors = _map_tensors(
                tensors,
                lambda tensor: pad_to_multiple(tensor, self.required_input_multiple),
            )

        return {
            **tensors,
            "name": str(sample["id"]) + ".png"
            if sample.get("id")
            else os.path.basename(input_vi_path),
            "h": h_orig,
            "w": w_orig,
        }


class BucketBatchSampler(Sampler):
    """Sampler that groups samples by padded spatial size so each batch has
    uniform H×W, enabling efficient batched inference.

    Args:
        dataset:   a MultiModalRestorationDataset with get_padded_size()
        batch_size: target batch size (last batch in a bucket may be smaller)
        shuffle:    whether to shuffle bucket order and intra-bucket order
    """

    def __init__(
        self, dataset: MultiModalRestorationDataset, batch_size: int, shuffle: bool = False
    ):
        super().__init__(None)
        self.batch_size = batch_size
        self.shuffle = shuffle

        buckets = defaultdict(list)
        for idx in range(len(dataset)):
            size = dataset.get_padded_size(idx)
            buckets[size].append(idx)

        self.batches: list[list[int]] = []
        for size, indices in buckets.items():
            if shuffle:
                random.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                self.batches.append(indices[start : start + batch_size])

        if shuffle:
            random.shuffle(self.batches)

    def __iter__(self):
        for batch in self.batches:
            yield batch

    def __len__(self) -> int:
        return len(self.batches)


DATA_TENSOR_KEYS = (
    "input_vi",
    "input_ir",
    "source_vi",
    "source_ir",
    "target_vi",
    "target_ir",
    "reference_fusion",
    "confidence_map",
    "u_map",
)


def _present_tensor_keys(batch: list[dict]) -> tuple[str, ...]:
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    present = []
    for key in DATA_TENSOR_KEYS:
        flags = [key in item for item in batch]
        if any(flags) and not all(flags):
            raise ValueError(f"Tensor field '{key}' is missing from part of a batch")
        if all(flags):
            present.append(key)
    return tuple(present)


def bucket_collate_fn(batch: list[dict]) -> dict:
    """Collate a list of dataset dicts (all same padded H×W) into a batched dict.

    Tensors are stacked along dim 0; scalars (h, w, name) become lists.
    """
    result = {
        "name": [item["name"] for item in batch],
        "h": [item["h"] for item in batch],
        "w": [item["w"] for item in batch],
    }
    for key in _present_tensor_keys(batch):
        result[key] = torch.stack([item[key] for item in batch])
    return result


class AdaptiveBucketBatchSampler(Sampler):
    """Like BucketBatchSampler, but uses a coarser ``stride`` to group more
    images into each bucket, and scales the batch size by image area.

    Parameters
    ----------
    dataset : MultiModalRestorationDataset
    base_bs : int
        Target batch size for an image of ``base_pixels`` area.
    base_pixels : int
        Reference area in pixels  (default 512×512 = 262144).
    stride : int
        Quantise bucket key to multiples of ``stride`` (floor).
        Larger ⇒ fewer buckets ⇒ larger effective batches.
    max_bs : int or None
        Upper bound on adaptive batch size.
    shuffle : bool
        Whether to shuffle bucket and intra-bucket order.
    """

    def __init__(
        self,
        dataset: MultiModalRestorationDataset,
        base_bs: int = 8,
        base_pixels: int = 512 * 512,
        stride: int = 64,
        max_bs: int | None = 16,
        shuffle: bool = False,
    ):
        super().__init__(None)
        self.shuffle = shuffle
        self._batches: list[list[int]] = []
        self._pad_sizes: dict[int, tuple[int, int]] = {}

        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        bucket_max: dict[tuple[int, int], tuple[int, int]] = {}

        for idx in range(len(dataset)):
            h, w = dataset.get_padded_size(idx)
            bk = ((h // stride) * stride, (w // stride) * stride)
            buckets[bk].append(idx)
            cur = bucket_max.get(bk, (0, 0))
            bucket_max[bk] = (max(cur[0], h), max(cur[1], w))

        for bk, indices in buckets.items():
            # Batches are padded to bucket_max, not the stride-quantised key.
            # Size scaling must therefore use the actual stacked tensor area;
            # otherwise a bucket such as (576, 768) can contain 600x800 images
            # and exceed CUDA's 32-bit convolution indexing limit.
            pad_h, pad_w = bucket_max[bk]
            area = pad_h * pad_w
            adaptive_bs = max(1, int(base_bs * base_pixels / max(area, 1)))
            if max_bs is not None:
                adaptive_bs = min(adaptive_bs, max_bs)

            if shuffle:
                random.shuffle(indices)

            for start in range(0, len(indices), adaptive_bs):
                batch = indices[start : start + adaptive_bs]
                batch_idx = len(self._batches)
                self._batches.append(batch)
                self._pad_sizes[batch_idx] = (pad_h, pad_w)

        if shuffle:
            random.shuffle(self._batches)

    def __iter__(self):
        for batch in self._batches:
            yield batch

    def __len__(self) -> int:
        return len(self._batches)

    def get_pad_size(self, batch_idx: int) -> tuple[int, int]:
        """Return the (H, W) that every sample in this batch should be padded to."""
        return self._pad_sizes.get(batch_idx, (0, 0))

    @property
    def batches(self) -> list[list[int]]:
        """Allow external access (e.g. tqdm total)."""
        return self._batches


def adaptive_bucket_collate_fn(batch: list[dict]) -> dict:
    """Pad each sample to the batch's max H×W, then stack along dim 0."""

    def _pad(t: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        _, h, w = t.shape
        return _pad_right_bottom(t, target_h - h, target_w - w)

    max_h = max(item["input_vi"].shape[1] for item in batch)
    max_w = max(item["input_vi"].shape[2] for item in batch)

    result = {
        "name": [item["name"] for item in batch],
        "h": [item["h"] for item in batch],
        "w": [item["w"] for item in batch],
    }
    for key in _present_tensor_keys(batch):
        result[key] = torch.stack([_pad(item[key], max_h, max_w) for item in batch])
    return result
