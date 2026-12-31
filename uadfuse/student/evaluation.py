import math
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from uadfuse.student.dataset import (
    AdaptiveBucketBatchSampler,
    MultiModalRestorationDataset,
    adaptive_bucket_collate_fn,
)

VALIDATION_METRIC_NAMES = ["PSNR", "SSIM"]
FULL_TEST_METRIC_NAMES = [
    "CE",
    "NMI",
    "QNCIE",
    "TE",
    "EI",
    "Qy",
    "Qcb",
    "EN",
    "MI",
    "SF",
    "AG",
    "SD",
    "CC",
    "SCD",
    "VIF",
    "MSE",
    "PSNR",
    "Qabf",
    "Nabf",
    "SSIM",
    "MS_SSIM",
    "VIFF",
    "NIQE",
    "BRISQUE",
    "MUSIQ",
]


def _dataset_labels(json_paths: list[str]) -> list[str]:
    """Derive filesystem-safe, deduplicated labels from JSON paths."""
    labels: list[str] = []
    seen: dict[str, int] = {}
    for p in json_paths:
        base = re.sub(r"[\s/\\]+", "_", Path(p).stem)
        base = re.sub(r"_+", "_", base).strip("_") or "dataset"
        if base in seen:
            seen[base] += 1
            labels.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            labels.append(base)
    return labels


def _load_fusion_metrics() -> ModuleType:
    from uadfuse.metrics import fusion

    return fusion


def _as_metric_image(image_y: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(
        image_y.detach().float(),
        nan=0.0,
        posinf=255.0,
        neginf=0.0,
    ).clamp(0.0, 255.0)


def _as_metric_int32(image_y: torch.Tensor) -> torch.Tensor:
    return _as_metric_image(image_y).round().to(torch.int32)


def compute_full_test_metrics(
    vi_y: torch.Tensor,
    ir_y: torch.Tensor,
    fused_y: torch.Tensor,
    fused_rgb: torch.Tensor | None = None,
    no_ref_metrics: dict[str, float] | None = None,
) -> dict[str, float]:
    vi_y = _as_metric_image(vi_y)
    ir_y = _as_metric_image(ir_y)
    fused_y = _as_metric_image(fused_y)

    vi_u8 = _as_metric_int32(vi_y)
    ir_u8 = _as_metric_int32(ir_y)
    fused_u8 = _as_metric_int32(fused_y)

    fusion_metrics = _load_fusion_metrics()

    mi, nmi = fusion_metrics.MI_NMI_function(ir_u8, vi_u8, fused_u8)

    metrics = {
        "CE": fusion_metrics.CE_function(ir_y, vi_y, fused_y),
        "NMI": nmi,
        "QNCIE": fusion_metrics.QNCIE_function(ir_y, vi_y, fused_y),
        "TE": fusion_metrics.TE_function(ir_y, vi_y, fused_y),
        "EI": fusion_metrics.EI_function(fused_y),
        "Qy": fusion_metrics.Qy_function(ir_y, vi_y, fused_y),
        "Qcb": fusion_metrics.Qcb_function(ir_y, vi_y, fused_y),
        "EN": fusion_metrics.EN_function(fused_y),
        "MI": mi,
        "SF": fusion_metrics.SF_function(fused_y),
        "AG": fusion_metrics.AG_function(fused_y),
        "SD": fusion_metrics.SD_function(fused_y),
        "CC": fusion_metrics.CC_function(ir_y, vi_y, fused_y),
        "SCD": fusion_metrics.SCD_function(ir_y, vi_y, fused_y),
        "VIF": fusion_metrics.VIF_function(ir_y, vi_y, fused_y),
        "MSE": fusion_metrics.MSE_function(ir_y, vi_y, fused_y),
        "PSNR": fusion_metrics.PSNR_function(ir_y, vi_y, fused_y),
        "Qabf": fusion_metrics.Qabf_function(ir_y.double(), vi_y.double(), fused_y.double()),
        "Nabf": fusion_metrics.Nabf_function(ir_y, vi_y, fused_y),
        "SSIM": fusion_metrics.SSIM_function(ir_y.double(), vi_y.double(), fused_y.double()),
        "MS_SSIM": fusion_metrics.MS_SSIM_function(ir_y.double(), vi_y.double(), fused_y.double()),
        "VIFF": fusion_metrics.VIFF_function(ir_y, vi_y, fused_y),
    }

    # No-reference metrics — require RGB image in [0, 1]
    if no_ref_metrics is not None:
        metrics["NIQE"] = no_ref_metrics.get("NIQE", 0.0)
        metrics["BRISQUE"] = no_ref_metrics.get("BRISQUE", 0.0)
        metrics["MUSIQ"] = no_ref_metrics.get("MUSIQ", 0.0)
    elif fused_rgb is not None:
        metrics["NIQE"] = fusion_metrics.NIQE_function(fused_rgb)
        metrics["BRISQUE"] = fusion_metrics.BRISQUE_function(fused_rgb)
        metrics["MUSIQ"] = fusion_metrics.MUSIQ_function(fused_rgb)
    else:
        metrics["NIQE"] = 0.0
        metrics["BRISQUE"] = 0.0
        metrics["MUSIQ"] = 0.0

    return {name: metric_scalar(metrics[name]) for name in FULL_TEST_METRIC_NAMES}


def should_run_full_test(n_iter: int, every: int) -> bool:
    return every > 0 and n_iter > 0 and n_iter % every == 0


def full_test_step_dir(save_path: str, n_iter: int) -> Path:
    return Path(save_path) / "full_test" / f"iter_{n_iter}"


def full_test_images_dir(save_path: str, n_iter: int) -> Path:
    return full_test_step_dir(save_path, n_iter) / "images"


def build_full_test_loaders(args, device: torch.device) -> dict[str, DataLoader]:
    """Build one DataLoader per test_json entry, keyed by dataset label."""
    labels = _dataset_labels(args.test_json)
    loaders: dict[str, DataLoader] = {}
    for json_path, label in zip(args.test_json, labels):
        dataset = MultiModalRestorationDataset(
            args.data_base_path,
            json_path,
            "test",
            length=None,
            source_loss_source=getattr(args, "source_loss_source", "enhanced"),
            load_source=False,
            load_targets=True,
            load_reference_fusion=False,
            load_confidence_map=False,
            required_input_multiple=getattr(
                args,
                "required_input_multiple",
                2 ** (len(args.channels) - 1),
            ),
        )
        batch_size = max(1, int(args.val_batch_size))
        max_batch_size = max(1, int(args.max_val_batch_size))
        sampler = AdaptiveBucketBatchSampler(
            dataset,
            base_bs=batch_size,
            base_pixels=512 * 512,
            stride=args.val_bucket_stride,
            max_bs=max_batch_size,
            shuffle=False,
        )
        num_workers = max(0, int(getattr(args, "full_test_workers", 2)))
        loader_kwargs = {
            "batch_sampler": sampler,
            "num_workers": num_workers,
            "pin_memory": device.type == "cuda",
            "collate_fn": adaptive_bucket_collate_fn,
        }
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = max(
                1, int(getattr(args, "full_test_prefetch_factor", 2))
            )
        loaders[label] = DataLoader(dataset, **loader_kwargs)
    return loaders


def normalize_image_format(image_format: str) -> str:
    image_format = str(image_format).lower().lstrip(".")
    if image_format == "png":
        return "png"
    raise ValueError("full_test image_format must be 'png'")


def sample_output_name(name: str, image_format: str = "png") -> str:
    suffix = normalize_image_format(image_format)
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid output name {name}")
    return path.with_suffix("." + suffix).as_posix()


def save_rgb_image_array(
    image_array: np.ndarray,
    image_path: Path,
    image_format: str = "png",
) -> None:
    image_format = normalize_image_format(image_format)
    image = Image.fromarray(image_array)
    image_path.parent.mkdir(exist_ok=True, parents=True)
    image.save(image_path, format="PNG")


def metric_scalar(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        value = value.detach().float().mean().cpu().item()
    elif hasattr(value, "item"):
        value = value.item()
    return float(value)


def mean_metric_summary(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {}

    metric_names = [key for key in records[0].keys() if key != "name"]
    summary: dict[str, float] = {}
    for key in metric_names:
        values = [metric_scalar(record[key]) for record in records if key in record]
        if values:
            summary[key] = sum(values) / len(values)
    return summary


def write_metric_csvs(
    records: list[dict[str, Any]], step_dir: Path, n_iter: int
) -> dict[str, float]:
    step_dir.mkdir(parents=True, exist_ok=True)
    summary = mean_metric_summary(records)

    pd.DataFrame(records).to_csv(step_dir / "per_image_metrics.csv", index=False)
    pd.DataFrame([{"step": n_iter, "count": len(records), **summary}]).to_csv(
        step_dir / "summary.csv",
        index=False,
    )
    return summary


def _move_batch_to_device(
    batch: dict, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    non_blocking = device.type == "cuda"
    input_vi = batch["input_vi"].to(device, non_blocking=non_blocking)
    input_ir = batch["input_ir"].to(device, non_blocking=non_blocking)
    target_vi = batch["target_vi"].to(device, non_blocking=non_blocking)
    target_ir = batch["target_ir"].to(device, non_blocking=non_blocking)
    return input_vi, input_ir, target_vi, target_ir


def _original_hw(
    batch: dict, sample_index: int, fallback_h: int, fallback_w: int
) -> tuple[int, int]:
    h_value = batch.get("h", fallback_h)
    w_value = batch.get("w", fallback_w)

    if isinstance(h_value, torch.Tensor):
        h_value = h_value[sample_index].item()
    elif isinstance(h_value, (list, tuple)):
        h_value = h_value[sample_index]

    if isinstance(w_value, torch.Tensor):
        w_value = w_value[sample_index].item()
    elif isinstance(w_value, (list, tuple)):
        w_value = w_value[sample_index]

    return int(h_value), int(w_value)


def _sample_name(batch: dict, sample_index: int) -> str:
    names = batch.get("name", [f"sample_{sample_index:06d}.png"])
    if isinstance(names, (list, tuple)):
        return str(names[sample_index])
    return str(names)


def _rgb_uint8(image: torch.Tensor, h: int, w: int) -> np.ndarray:
    image = torch.nan_to_num(image.detach().float(), nan=0.0, posinf=1.0, neginf=0.0)
    image = image[:, :h, :w].clamp(0.0, 1.0)
    return (image.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def _pil_l_tensor_from_chw(image: torch.Tensor, h: int, w: int) -> torch.Tensor:
    image = torch.nan_to_num(image.detach().float(), nan=0.0, posinf=1.0, neginf=0.0)
    image = image[:, :h, :w].clamp(0.0, 1.0).cpu()
    pil_image = TF.to_pil_image(image).convert("L")
    return torch.from_numpy(np.array(pil_image)).float()


def _load_l_tensor(image_path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(image_path) as image:
        array = np.array(image.convert("L"))
    return torch.from_numpy(array).to(device=device, dtype=torch.float32)


def _load_rgb_01_tensor(image_path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(image_path) as image:
        tensor = TF.to_tensor(image.convert("RGB")).unsqueeze(0)
    return tensor.to(device=device, dtype=torch.float32)


def eval_torch_compatible_inputs(
    target_vi_rgb: torch.Tensor,
    target_ir: torch.Tensor,
    fused_image_path: Path,
    h: int,
    w: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute metric inputs from the two sources and the saved RGB prediction."""
    vi_l = _pil_l_tensor_from_chw(target_vi_rgb, h, w).to(device=device)
    ir_l = _pil_l_tensor_from_chw(target_ir, h, w).to(device=device)
    fused_l = _load_l_tensor(fused_image_path, device=device)
    fused_rgb = _load_rgb_01_tensor(fused_image_path, device=device)
    return vi_l, ir_l, fused_l, fused_rgb


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return isinstance(exc, torch.OutOfMemoryError) or (
        isinstance(exc, RuntimeError)
        and "out of memory" in message
        and ("cuda" in message or "cublas" in message)
    )


def _slice_batch_tensor(x: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return x[start:end]


def _is_index_overflow(exc: BaseException) -> bool:
    """Detect 32-bit index overflow (distinct from CUDA OOM)."""
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).lower()
    return "32bit" in message or "32-bit" in message or "canuse32bitindexmath" in message


def _forward_single_tiled(
    model: torch.nn.Module,
    vi_single: torch.Tensor,
    ir_single: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    tile_size: int = 512,
    overlap: int = 64,
) -> torch.Tensor:
    """Process one (1,C,H,W) image via overlapping spatial tiles.

    Splits a large image into overlapping tiles, forwards each tile
    through the model, and blends the results with a raised-cosine
    (Hann) window to avoid visible seams.  This avoids the 32‑bit
    index overflow that can occur in depthwise convolutions when the
    full-resolution feature map exceeds ~2.1 G elements in addressing.
    """
    _, _, full_h, full_w = vi_single.shape
    multiple = int(getattr(model, "required_input_multiple", 8))
    tile_size = max(multiple, (tile_size // multiple) * multiple)
    overlap = max(multiple, (overlap // multiple) * multiple)
    stride = max(multiple, tile_size - overlap)

    # --- single-tile fast path ------------------------------------------------
    if full_h <= tile_size and full_w <= tile_size:
        pad_h = (multiple - full_h % multiple) % multiple
        pad_w = (multiple - full_w % multiple) % multiple
        if pad_h or pad_w:
            vi_pad = F.pad(vi_single, (0, pad_w, 0, pad_h))
            ir_pad = F.pad(ir_single, (0, pad_w, 0, pad_h))
        else:
            vi_pad, ir_pad = vi_single, ir_single
        with torch.amp.autocast(
            "cuda", enabled=use_amp and device.type == "cuda", dtype=torch.bfloat16
        ):
            out = model(vi_pad, ir_pad, return_info=False)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return torch.nan_to_num(
            out[:, :, :full_h, :full_w].float(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

    # --- build raised-cosine blend kernel ------------------------------------
    ramp = (1.0 + torch.cos(math.pi * torch.arange(overlap, device=device) / overlap)) / 2.0
    ramp = ramp / ramp.max()

    def _tile_weight(th: int, tw: int) -> torch.Tensor:
        wy = torch.ones(th, device=device)
        wx = torch.ones(tw, device=device)
        if overlap > 0:
            wy[:overlap] = ramp
            wy[-overlap:] = ramp.flip(0)
            wx[:overlap] = ramp
            wx[-overlap:] = ramp.flip(0)
        return wy.unsqueeze(1) * wx.unsqueeze(0)

    # --- accumulate into full-resolution buffers -----------------------------
    output = torch.zeros(1, 3, full_h, full_w, device=device, dtype=torch.float32)
    weight_sum = torch.zeros(1, 1, full_h, full_w, device=device, dtype=torch.float32)

    y_starts = list(range(0, full_h, stride))
    if y_starts[-1] + tile_size < full_h:
        y_starts.append(full_h - tile_size)
    x_starts = list(range(0, full_w, stride))
    if x_starts[-1] + tile_size < full_w:
        x_starts.append(full_w - tile_size)

    for y in y_starts:
        for x in x_starts:
            y_end = min(y + tile_size, full_h)
            x_end = min(x + tile_size, full_w)
            th, tw = y_end - y, x_end - x

            vi_tile = vi_single[:, :, y:y_end, x:x_end]
            ir_tile = ir_single[:, :, y:y_end, x:x_end]

            pad_h = (multiple - th % multiple) % multiple
            pad_w = (multiple - tw % multiple) % multiple
            if pad_h or pad_w:
                vi_tile = F.pad(vi_tile, (0, pad_w, 0, pad_h))
                ir_tile = F.pad(ir_tile, (0, pad_w, 0, pad_h))

            with torch.amp.autocast(
                "cuda", enabled=use_amp and device.type == "cuda", dtype=torch.bfloat16
            ):
                out_tile = model(vi_tile, ir_tile, return_info=False)
            if isinstance(out_tile, (tuple, list)):
                out_tile = out_tile[0]
            out_tile = out_tile[:, :, :th, :tw].float()

            weight = _tile_weight(th, tw).unsqueeze(0).unsqueeze(0)
            output[:, :, y:y_end, x:x_end] += out_tile * weight
            weight_sum[:, :, y:y_end, x:x_end] += weight

    fused = output / weight_sum
    return torch.nan_to_num(fused, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


def _forward_full_test_adaptive(
    model: torch.nn.Module,
    degraded_vi: torch.Tensor,
    degraded_ir: torch.Tensor,
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    """Run full-test generation with OOM + 32-bit-overflow fallback.

    First tries to process the entire batch.  On failure the strategy is:

    * CUDA OOM  → halve the micro-batch size, retry.
    * 32‑bit index overflow → halve the micro-batch size if > 1 (individual
      samples may fit); otherwise fall back to overlapping spatial tiles.
    * micro_bs == 1 and still failing → per-sample tiled inference.
    """
    batch_size = degraded_vi.size(0)
    micro_bs = batch_size

    while micro_bs >= 1:
        outputs = []
        try:
            for start in range(0, batch_size, micro_bs):
                end = min(start + micro_bs, batch_size)
                vi_chunk = _slice_batch_tensor(degraded_vi, start, end)
                ir_chunk = _slice_batch_tensor(degraded_ir, start, end)
                with torch.amp.autocast(
                    "cuda",
                    enabled=use_amp and device.type == "cuda",
                    dtype=torch.bfloat16,
                ):
                    model_output = model(
                        vi_chunk,
                        ir_chunk,
                        return_info=False,
                    )
                if isinstance(model_output, (tuple, list)):
                    output_chunk = model_output[0]
                    del model_output
                else:
                    output_chunk = model_output
                outputs.append(
                    torch.nan_to_num(
                        output_chunk.float(),
                        nan=0.0,
                        posinf=1.0,
                        neginf=0.0,
                    ).clamp(0.0, 1.0)
                )
                del output_chunk
            return torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]
        except BaseException as exc:
            for output in outputs:
                del output
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # --- recoverable? -------------------------------------------------
            oom = _is_cuda_oom(exc)
            overflow = _is_index_overflow(exc)

            if micro_bs > 1 and (oom or overflow):
                micro_bs = max(1, micro_bs // 2)
                continue

            if micro_bs == 1 and overflow:
                # Per-sample overlapping-tile fallback — spatial tiling
                tiled = []
                for i in range(batch_size):
                    tiled.append(
                        _forward_single_tiled(
                            model,
                            degraded_vi[i : i + 1],
                            degraded_ir[i : i + 1],
                            device=device,
                            use_amp=use_amp,
                        )
                    )
                return torch.cat(tiled, dim=0)

            raise

    raise RuntimeError("adaptive full-test generation failed unexpectedly")


def run_full_test_pass(
    model: torch.nn.Module,
    data_loader,
    save_path: str,
    n_iter: int,
    device: torch.device,
    use_amp: bool,
    show_progress: bool = True,
    dataset_label: str | None = None,
    save_images: bool = True,
    max_saved_images: int = 0,
    image_format: str = "png",
) -> dict[str, float]:
    image_format = normalize_image_format(image_format)
    if not save_images:
        raise ValueError(
            "eval_torch-compatible full_test metrics are computed from saved PNG "
            "files, so full_test_save_images must be true."
        )
    if int(max_saved_images) > 0:
        raise ValueError(
            "eval_torch-compatible full_test metrics evaluate every sample from "
            "saved PNG files, so full_test_max_saved_images must be <= 0."
        )
    step_dir = full_test_step_dir(save_path, n_iter)
    if dataset_label:
        step_dir = step_dir / dataset_label
    images_dir = step_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, float | str]] = []
    saved_images = 0
    was_training = model.training
    model.eval()

    pbar_desc = f"Full test {n_iter}"
    if dataset_label:
        pbar_desc += f" [{dataset_label}]"
    iterator = tqdm(data_loader, desc=pbar_desc, leave=False) if show_progress else data_loader
    try:
        with torch.inference_mode():
            for batch in iterator:
                input_vi, input_ir, target_vi, target_ir = _move_batch_to_device(batch, device)
                output = _forward_full_test_adaptive(
                    model=model,
                    degraded_vi=input_vi,
                    degraded_ir=input_ir,
                    device=device,
                    use_amp=use_amp,
                )

                for sample_index in range(output.shape[0]):
                    h, w = _original_hw(batch, sample_index, output.shape[-2], output.shape[-1])
                    output_name = sample_output_name(
                        _sample_name(batch, sample_index),
                        image_format=image_format,
                    )
                    image_array = _rgb_uint8(output[sample_index], h, w)
                    image_path = images_dir / output_name
                    save_rgb_image_array(
                        image_array,
                        image_path,
                        image_format=image_format,
                    )
                    saved_images += 1

                    vi_l, ir_l, fused_l, fused_rgb = eval_torch_compatible_inputs(
                        target_vi_rgb=target_vi[sample_index],
                        target_ir=target_ir[sample_index],
                        fused_image_path=image_path,
                        h=h,
                        w=w,
                        device=device,
                    )
                    metrics = compute_full_test_metrics(
                        vi_y=vi_l,
                        ir_y=ir_l,
                        fused_y=fused_l,
                        fused_rgb=fused_rgb,
                    )
                    records.append({"name": output_name, **metrics})
    finally:
        if was_training:
            model.train()

    return write_metric_csvs(records, step_dir, n_iter)


def write_aggregate_summary(
    per_dataset_summaries: dict[str, dict[str, float]],
    step_dir: Path,
) -> Path:
    """Write aggregate_summary.csv with per-dataset rows and a mean-across-datasets row."""
    rows: list[dict[str, Any]] = []
    metric_names: list[str] = []
    all_counts = 0
    per_dataset_counts: dict[str, int] = {}

    for label in sorted(per_dataset_summaries.keys()):
        ds_dir = step_dir / label
        summary_csv = ds_dir / "summary.csv"
        count = 0
        if summary_csv.exists():
            count_df = pd.read_csv(summary_csv)
            count = int(count_df["count"].values[0]) if "count" in count_df.columns else 0
            all_counts += count
        per_dataset_counts[label] = count

        metrics = per_dataset_summaries[label]
        if not metric_names:
            metric_names = [k for k in metrics.keys() if k != "count"]
        rows.append({"dataset": label, "count": count, **metrics})

    # Weighted mean across datasets (weighted by per-dataset sample count)
    if per_dataset_summaries and metric_names:
        mean_row: dict[str, Any] = {"dataset": "mean_across_datasets", "count": all_counts}
        for key in metric_names:
            weighted_sum = 0.0
            total_weight = 0
            for label, s in per_dataset_summaries.items():
                w = per_dataset_counts.get(label, 0)
                weighted_sum += s.get(key, 0.0) * w
                total_weight += w
            mean_row[key] = weighted_sum / total_weight if total_weight > 0 else 0.0
        rows.append(mean_row)

    step_dir.mkdir(parents=True, exist_ok=True)
    out_path = step_dir / "aggregate_summary.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def run_multi_full_test_pass(
    model: torch.nn.Module,
    data_loaders: dict[str, DataLoader],
    save_path: str,
    n_iter: int,
    device: torch.device,
    use_amp: bool,
    show_progress: bool = True,
    save_images: bool = True,
    max_saved_images: int = 0,
    image_format: str = "png",
) -> dict[str, dict[str, float]]:
    """Run full test on multiple datasets and produce an aggregate summary.

    Returns {dataset_label: summary_dict}.
    """
    step_dir = full_test_step_dir(save_path, n_iter)
    all_summaries: dict[str, dict[str, float]] = {}

    for label, loader in data_loaders.items():
        if show_progress:
            print(f"  Full test dataset: {label} ({len(loader)} batches)")
        summary = run_full_test_pass(
            model=model,
            data_loader=loader,
            save_path=save_path,
            n_iter=n_iter,
            device=device,
            use_amp=use_amp,
            show_progress=show_progress,
            dataset_label=label,
            save_images=save_images,
            max_saved_images=max_saved_images,
            image_format=image_format,
        )
        all_summaries[label] = summary

    write_aggregate_summary(all_summaries, step_dir)
    return all_summaries
