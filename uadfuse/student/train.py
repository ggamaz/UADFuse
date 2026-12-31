# ruff: noqa: E402

import os
from dataclasses import dataclass


def _configure_cuda_allocator_from_env(env=os.environ):
    """Enable a less fragmentation-prone CUDA allocator unless user configured it."""
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _configure_cuda_visible_devices_from_argv():
    """Set CUDA_VISIBLE_DEVICES before torch import without overriding callers."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return

    import argparse
    import sys

    import yaml

    def _load_yaml_config_for_gpu(yaml_path, seen=None):
        if not yaml_path or not os.path.exists(yaml_path):
            return {}

        path = os.path.abspath(yaml_path)
        seen = set() if seen is None else set(seen)
        if path in seen:
            return {}
        seen.add(path)

        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        if not isinstance(cfg, dict):
            return {}

        base_ref = cfg.get("base_config")
        if not base_ref:
            return cfg

        base_path = (
            base_ref if os.path.isabs(base_ref) else os.path.join(os.path.dirname(path), base_ref)
        )
        merged = _load_yaml_config_for_gpu(base_path, seen)
        merged.update({k: v for k, v in cfg.items() if k != "base_config"})
        return merged

    prelim = argparse.ArgumentParser(add_help=False)
    prelim.add_argument("--config", type=str, default="configs/student.yaml")
    prelim.add_argument("--gpu_id", type=int, default=None)
    args, _ = prelim.parse_known_args(sys.argv[1:])

    gpu_id = 0
    yaml_config = _load_yaml_config_for_gpu(args.config)
    if yaml_config:
        gpu_id = yaml_config.get("gpu_id", gpu_id)
    if args.gpu_id is not None:
        gpu_id = args.gpu_id

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)


if __name__ == "__main__":
    _configure_cuda_allocator_from_env()
    _configure_cuda_visible_devices_from_argv()

import json
import queue
import random
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from uadfuse.metrics.ssim import ssim as fusion_ssim
from uadfuse.student.config import parse_args
from uadfuse.student.dataset import (
    AdaptiveBucketBatchSampler,
    MultiModalRestorationDataset,
    adaptive_bucket_collate_fn,
)
from uadfuse.student.evaluation import (
    VALIDATION_METRIC_NAMES,
    _dataset_labels,
    _pil_l_tensor_from_chw,
    build_full_test_loaders,
    run_multi_full_test_pass,
    should_run_full_test,
)
from uadfuse.student.losses import CombinedLoss
from uadfuse.student.model import build_model
from uadfuse.student.visualization import save_paper_visualizations

# Constants
METRIC_POSINF_CAP = 100.0
TRAINING_CHECKPOINT_KEYS = {
    "iter",
    "model",
    "optimizer",
    "scheduler",
    "best_psnr",
    "best_ssim",
    "results",
}
TRAIN_TENSOR_KEYS = (
    "input_vi",
    "input_ir",
    "source_vi",
    "source_ir",
    "reference_fusion",
    "confidence_map",
    "u_map",
)


def _fusion_psnr_metric(
    ir_y: torch.Tensor,
    vi_y: torch.Tensor,
    fused_y: torch.Tensor,
) -> torch.Tensor:
    ir = ir_y.float() / 255.0
    vi = vi_y.float() / 255.0
    fused = fused_y.float() / 255.0
    mse = 0.5 * (fused - ir).pow(2).mean() + 0.5 * (fused - vi).pow(2).mean()
    return -10.0 * torch.log10(mse.clamp_min(1e-12))


def _fusion_ssim_metric(
    ir_y: torch.Tensor,
    vi_y: torch.Tensor,
    fused_y: torch.Tensor,
) -> torch.Tensor:
    ir = ir_y.double()
    vi = vi_y.double()
    fused = fused_y.double()
    return 0.5 * (fusion_ssim(ir, fused) + fusion_ssim(vi, fused))


def _empty_metric_results() -> dict[str, list]:
    results = {name: [] for name in VALIDATION_METRIC_NAMES}
    results["Loss"] = []
    return results


def _normalise_metric_results(results: dict | None) -> dict[str, list]:
    normalised = _empty_metric_results()
    if not isinstance(results, dict):
        return normalised
    for key in normalised:
        value = results.get(key, [])
        normalised[key] = list(value) if isinstance(value, list) else []
    row_count = max((len(value) for value in normalised.values()), default=0)
    for key, value in normalised.items():
        if len(value) < row_count:
            value.extend([""] * (row_count - len(value)))
    return normalised


def _checkpoint_path(args, name: str) -> Path:
    return Path(args.save_path) / f"checkpoint_{name}.pth"


def _progressive_stage_for_iter(args, n_iter: int) -> int:
    stage_idx = 0
    while stage_idx < len(args.milestone) and n_iter > args.milestone[stage_idx]:
        stage_idx += 1
    return min(stage_idx, len(args.batch_size) - 1)


def _progressive_stage_start_iter(args, stage_idx: int) -> int:
    return args.milestone[stage_idx - 1] if stage_idx > 0 else 0


def _training_data_requirements(args) -> tuple[bool, bool, bool]:
    distill_mode = getattr(args, "distill_mode", "uncertainty_guided")
    uses_source = distill_mode != "reference_only"
    uses_reference = distill_mode != "source_only"
    uses_confidence = distill_mode == "uncertainty_guided"
    return uses_source, uses_reference, uses_confidence


def _u_map_requirements(args) -> tuple[bool, str]:
    """Return whether training needs a manifest U map and which field."""
    if getattr(args, "distill_mode", "uncertainty_guided") != "uniform":
        return False, "texture_map"
    u_mode = getattr(args, "u_mode", "uniform")
    if u_mode == "random":
        return True, "random_u_map"
    if u_mode == "inverse_confidence":
        return True, "confidence_map"
    if u_mode == "texture":
        return True, "texture_map"
    return False, "texture_map"


def _validate_training_checkpoint(checkpoint: dict) -> None:
    if not isinstance(checkpoint, dict) or not TRAINING_CHECKPOINT_KEYS.issubset(checkpoint.keys()):
        raise ValueError(
            "--resume requires a training checkpoint produced by uadfuse.student.train "
            "checkpoint_last.pth/checkpoint_best.pth; use --model_file for "
            "model-only weights."
        )


def _save_training_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    n_iter: int,
    best_psnr: float,
    best_ssim: float,
    results: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    checkpoint = {
        "iter": int(n_iter),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_psnr": float(best_psnr),
        "best_ssim": float(best_ssim),
        "results": results,
    }
    try:
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_training_checkpoint(path, model, optimizer, scheduler, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load training checkpoint '{path}'. The file may be "
            "incomplete or corrupted, often because the previous process was "
            "interrupted while saving. Try checkpoint_best.pth or an earlier "
            "valid checkpoint."
        ) from exc
    _validate_training_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return (
        int(checkpoint["iter"]) + 1,
        float(checkpoint["best_psnr"]),
        float(checkpoint["best_ssim"]),
        _normalise_metric_results(checkpoint["results"]),
    )


def _apply_config_lr_after_resume(optimizer, scheduler, configured_lr: float) -> None:
    """Re-apply the current config LR after loading optimizer/scheduler state.

    Optimizer and scheduler checkpoints carry the LR from the original run.
    When resuming an unstable run with a lower LR in the config, keep the
    optimizer state but rebase the scheduler and param groups to the new LR.
    """
    configured_lr = float(configured_lr)
    for group in optimizer.param_groups:
        group["initial_lr"] = configured_lr

    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [configured_lr for _ in scheduler.base_lrs]

    if hasattr(scheduler, "_get_closed_form_lr"):
        current_lrs = scheduler._get_closed_form_lr()
    else:
        current_lrs = [configured_lr for _ in optimizer.param_groups]

    for group, lr_value in zip(optimizer.param_groups, current_lrs):
        group["lr"] = float(lr_value)
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]


def _finite_scalar(
    x: torch.Tensor, posinf: float = METRIC_POSINF_CAP, neginf: float = 0.0
) -> torch.Tensor:
    """Return a finite scalar tensor for stable aggregation/reporting."""
    return torch.nan_to_num(x.float(), nan=0.0, posinf=posinf, neginf=neginf)


class NonFiniteLossTracker:
    """Track persistent non-finite losses so training fails loudly, not forever."""

    def __init__(self, max_consecutive: int = 3):
        self.max_consecutive = max(1, int(max_consecutive))
        self.count = 0

    def reset(self):
        self.count = 0

    def record(self, n_iter: int, loss_value: float):
        self.count += 1
        if self.count >= self.max_consecutive:
            raise RuntimeError(
                f"Non-finite loss persisted for {self.count} consecutive "
                f"iteration(s); latest iter={n_iter}, loss={loss_value}. "
                "Stop this run and resume from the latest finite checkpoint."
            )


# Data prefetching


class DataPrefetcher:
    """Prefetch next batch to GPU asynchronously while the current batch
    is being processed, hiding H2D transfer latency.

    Usage::

        prefetcher = DataPrefetcher(train_loader, device)
        batch = prefetcher.next()          # first batch (blocking)
        while batch is not None:
            # ... compute on batch ...
            batch = prefetcher.next()      # already on GPU
    """

    def __init__(self, loader, device, tensor_keys=TRAIN_TENSOR_KEYS):
        self._loader = iter(loader)
        self._device = device
        self._stream: torch.cuda.Stream | None = None
        self._tensor_keys = tuple(tensor_keys)
        self._next_batch: dict | None = None
        self._preload()

    def _preload(self):
        try:
            self._next_batch = next(self._loader)
        except StopIteration:
            self._next_batch = None
            return
        if self._device.type == "cuda" and self._stream is None:
            self._stream = torch.cuda.Stream()
        if self._stream is None:
            return
        # Begin async H2D copy on a separate stream
        with torch.cuda.stream(self._stream):
            for k in self._tensor_keys:
                t = self._next_batch.get(k)
                if t is not None and isinstance(t, torch.Tensor):
                    self._next_batch[k] = t.to(self._device, non_blocking=True)

    def next(self) -> dict | None:
        # Ensure the async copy from _preload has finished before we read the tensors
        if self._stream is not None:
            torch.cuda.current_stream().wait_stream(self._stream)
        batch = self._next_batch
        if batch is not None and self._stream is not None:
            for key in self._tensor_keys:
                tensor = batch.get(key)
                if tensor is not None and isinstance(tensor, torch.Tensor):
                    tensor.record_stream(torch.cuda.current_stream())
        self._preload()  # start loading the NEXT batch
        return batch

    def __len__(self):
        return len(self._loader)


class ThreadedCudaPrefetcher:
    """Background CPU loader + async H2D prefetcher for CUDA training.

    ``DataPrefetcher`` overlaps H2D copies, but still calls ``next(loader)`` on
    the training thread. This class moves both DataLoader iteration and H2D
    enqueueing to a background thread so CPU decoding/cropping can progress
    while the default CUDA stream is busy with the current batch.
    """

    _SENTINEL = object()

    def __init__(
        self,
        loader,
        device,
        tensor_keys=TRAIN_TENSOR_KEYS,
        depth: int = 2,
    ):
        self._loader = loader
        self._device = device
        self._tensor_keys = tuple(tensor_keys)
        self._depth = max(1, int(depth))
        self._queue: queue.Queue = queue.Queue(maxsize=self._depth)
        self._error = None
        self._stop_event = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _move_to_device(self, batch: dict) -> tuple[dict, torch.cuda.Stream]:
        stream = torch.cuda.Stream(device=self._device)
        with torch.cuda.stream(stream):
            for key in self._tensor_keys:
                tensor = batch.get(key)
                if tensor is not None and isinstance(tensor, torch.Tensor):
                    batch[key] = tensor.to(self._device, non_blocking=True)
        return batch, stream

    def _put(self, item) -> None:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _worker(self) -> None:
        try:
            for batch in self._loader:
                if self._stop_event.is_set():
                    break
                self._put(self._move_to_device(batch))
            self._put(self._SENTINEL)
        except BaseException as exc:  # propagate DataLoader/CUDA errors to main thread
            self._error = exc
            self._put(self._SENTINEL)

    def next(self) -> dict | None:
        item = self._queue.get()
        if item is self._SENTINEL:
            if self._error is not None:
                raise RuntimeError("threaded CUDA prefetcher failed") from self._error
            return None

        batch, stream = item
        torch.cuda.current_stream(self._device).wait_stream(stream)
        for key in self._tensor_keys:
            tensor = batch.get(key)
            if tensor is not None and isinstance(tensor, torch.Tensor):
                tensor.record_stream(torch.cuda.current_stream(self._device))
        return batch

    def close(self) -> None:
        self._stop_event.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def __len__(self):
        return len(self._loader)


def build_train_prefetcher(loader, device, args):
    depth = int(getattr(args, "gpu_prefetch_depth", 0))
    if device.type == "cuda" and depth > 0:
        return ThreadedCudaPrefetcher(loader, device, depth=depth)
    return DataPrefetcher(loader, device)


# Asynchronous persistence


class _AsyncSaveWorker:
    """Thin wrapper: a background thread that consumes save tasks from a queue.

    Keeps the main training thread from blocking on disk writes.  Only one
    write is in-flight at a time so checkpoint ordering is preserved.
    """

    def __init__(self):
        self._q: queue.Queue = queue.Queue()
        self._error = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop_event.is_set():
            try:
                fn = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                fn()
            except Exception as exc:
                self._error = exc
            finally:
                self._q.task_done()

    def submit(self, fn):
        """Schedule *fn* to run on the background thread.  Fire-and-forget."""
        if self._error:
            raise RuntimeError("Checkpoint write failed") from self._error
        self._q.put(fn)

    def join(self, timeout: float | None = None):
        """Wait until all queued work has been processed."""
        self._q.join()
        if timeout is not None:
            self._stop_event.set()
            self._thread.join(timeout=timeout)
        if self._error:
            raise RuntimeError("Checkpoint write failed") from self._error


# Optional GPU utilization logging


class GPUUtilLogger:
    """Record GPU active / idle intervals using CUDA events for post-hoc
    analysis.  Overhead is one pair of ``torch.cuda.Event`` per iteration.

    Enable with ``--gpu_log_interval N`` (0 = disabled).
    """

    def __init__(self, log_interval: int = 0):
        self._interval = max(0, int(log_interval))
        self._records: list[dict] = []
        self._start: torch.cuda.Event | None = None
        self._end: torch.cuda.Event | None = None

    def start_interval(self):
        if self._interval <= 0:
            return
        self._start = torch.cuda.Event(enable_timing=True)
        self._end = torch.cuda.Event(enable_timing=True)
        self._start.record()

    def end_interval(self):
        if self._interval <= 0 or self._start is None or self._end is None:
            return
        self._end.record()

    def log_if_due(self, n_iter: int):
        if (
            self._interval <= 0
            or n_iter % self._interval != 0
            or self._start is None
            or self._end is None
        ):
            return
        torch.cuda.synchronize()
        elapsed = self._start.elapsed_time(self._end)  # ms  (wall-clock incl. CPU wait)
        self._records.append({"iter": n_iter, "wall_ms": elapsed})
        # Reset for next window
        self._start.record()

    def summary(self) -> str | None:
        if not self._records:
            return None
        ms = [r["wall_ms"] for r in self._records]
        return (
            f"GPU interval stats (per {self._interval} iter) — "
            f"min: {min(ms):.1f} ms  "
            f"max: {max(ms):.1f} ms  "
            f"mean: {sum(ms) / len(ms):.1f} ms"
        )


def _compute_loss_dict_fp32(
    loss_fn,
    out,
    reference_fusion,
    source_vi,
    source_ir,
    teacher_confidence=None,
):
    """Compute training loss in fp32 even when the model forward uses AMP."""
    with torch.amp.autocast("cuda", enabled=False):
        return loss_fn(
            out.float(),
            (reference_fusion.float() if reference_fusion is not None else None),
            source_vi=(source_vi.float() if source_vi is not None else None),
            source_ir=(source_ir.float() if source_ir is not None else None),
            teacher_confidence=(
                teacher_confidence.float() if teacher_confidence is not None else None
            ),
        )


def _cleanup_after_nonfinite_iteration(optimizer, device) -> int:
    """Clear partial gradients and cached CUDA blocks after a skipped step."""
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return 0


def _scalar_to_float(value) -> float:
    """Convert a scalar tensor or numeric value for sparse host-side logging."""
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().cpu())
    return float(value)


def _loss_terms_to_floats(loss_terms: dict) -> dict[str, float]:
    return {k: _scalar_to_float(v) for k, v in loss_terms.items()}


def _should_sync_train_log(n_iter: int, args) -> bool:
    interval = max(1, int(getattr(args, "train_log_interval", 1)))
    return (
        n_iter == 1
        or n_iter == args.num_iter
        or n_iter % interval == 0
        or (getattr(args, "val_every", 0) > 0 and n_iter % args.val_every == 0)
    )


class TrainLogState:
    """Keep tqdm logs off the hot path unless a configured refresh is due."""

    def __init__(self):
        self._total_loss_tensor: torch.Tensor | None = None
        self.total_num = 0
        self.desc = ""

    def record(self, loss_raw, batch_size: int) -> None:
        with torch.no_grad():
            loss_value = loss_raw.detach().float() * int(batch_size)
            if self._total_loss_tensor is None:
                self._total_loss_tensor = loss_value.clone()
            else:
                self._total_loss_tensor.add_(loss_value)
            self.total_num += int(batch_size)

    def average_loss(self) -> float:
        if self._total_loss_tensor is None or self.total_num <= 0:
            return 0.0
        return _scalar_to_float(self._total_loss_tensor) / self.total_num

    def refresh(
        self,
        n_iter: int,
        args,
        loss_terms: dict,
    ) -> str:
        loss_log = _loss_terms_to_floats(loss_terms)
        if loss_log.get("char") is not None:
            term_parts = [f"L_ref: {loss_log['char']:.4f}"]
            if "ssim" in loss_log:
                term_parts.append(f"S: {loss_log['ssim']:.4f}")
            if "edge" in loss_log:
                term_parts.append(f"E: {loss_log['edge']:.4f}")
            if "balance" in loss_log:
                term_parts.append(f"B: {loss_log['balance']:.4f}")
            if "source_anchor" in loss_log:
                term_parts.append(f"L_src: {loss_log['source_anchor']:.4f}")
            if "preference" in loss_log:
                term_parts.append(f"Pref: {loss_log['preference']:.4f}")
            desc = (
                f"Train [{n_iter}/{args.num_iter}] "
                f"Loss(avg): {self.average_loss():.4f} | " + " ".join(term_parts)
            )
        else:
            term_parts = [f"I:{loss_log['intensity']:.3f}"]
            if "gradient" in loss_log:
                term_parts.append(f"G:{loss_log['gradient']:.3f}")
            if "color" in loss_log:
                term_parts.append(f"L_color:{loss_log['color']:.3f}")
            desc = (
                f"Train [{n_iter}/{args.num_iter}] "
                f"Loss(avg): {self.average_loss():.4f} | " + " ".join(term_parts)
            )

        self.desc = desc
        return desc


def _model_has_nonfinite_parameters(model: torch.nn.Module) -> bool:
    with torch.no_grad():
        for p in model.parameters():
            if not torch.isfinite(p).all():
                return True
    return False


def _normalise_length(length):
    return None if length is None or int(length) <= 0 else int(length)


def _configure_torch_performance(args, device):
    """Apply CUDA throughput-oriented settings for fixed-shape training stages."""
    if device.type != "cuda":
        return

    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)

    matmul_precision = getattr(args, "matmul_precision", None)
    if matmul_precision and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(matmul_precision)


def _dataloader_worker_kwargs(args):
    """Return DataLoader worker options that are valid only when workers > 0."""
    if args.workers <= 0:
        return {}
    return {
        "persistent_workers": True,
        "prefetch_factor": max(1, int(args.prefetch_factor)),
    }


def _json_has_complete_field(json_path: str, field: str) -> bool:
    """Return whether every sample contains a non-empty value for ``field``."""
    with open(json_path, "r") as file:
        samples = json.load(file)
    return bool(samples) and all(sample.get(field) for sample in samples)


def _random_visualization_batch_slices(
    data_loader,
    max_samples: int,
    seed: int,
):
    """Yield randomly selected single-sample batches from a validation loader."""
    max_samples = max(0, int(max_samples))
    if max_samples <= 0:
        return

    samples = []
    for batch in data_loader:
        batch_size = batch["input_vi"].size(0)
        for idx in range(batch_size):
            samples.append(
                {
                    key: (
                        value[idx : idx + 1]
                        if torch.is_tensor(value) and value.size(0) == batch_size
                        else value
                    )
                    for key, value in batch.items()
                }
            )

    if not samples:
        return

    rng = random.Random(int(seed))
    order = list(range(len(samples)))
    rng.shuffle(order)
    for sample_index in order[: min(max_samples, len(order))]:
        yield samples[sample_index], sample_index


def _visualization_file_label(label: str) -> str:
    """Sanitize a validation dataset label for visualization filenames."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label)).strip("_") or "dataset"


def _format_params(n: int) -> str:
    """Format parameter count in human-readable form."""
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.2f}K"
    return str(n)


def _format_flops(n: int) -> str:
    """Format FLOPs in human-readable form."""
    if n >= 1e12:
        return f"{n / 1e12:.2f}T"
    if n >= 1e9:
        return f"{n / 1e9:.2f}G"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.2f}K"
    return str(n)


@dataclass(frozen=True)
class ActiveModelProfile:
    total_params: int
    active_params: int
    active_param_names: frozenset[str]
    active_flops: int
    input_size: int


def _first_tensor(obj):
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, (list, tuple)):
        for item in obj:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(obj, dict):
        for item in obj.values():
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def _conv2d_flops(module: torch.nn.Conv2d, output: torch.Tensor) -> int:
    out_elements = output.numel()
    kernel_ops = (
        module.kernel_size[0] * module.kernel_size[1] * (module.in_channels // module.groups)
    )
    flops = 2 * out_elements * kernel_ops
    if module.bias is not None:
        flops += out_elements
    return int(flops)


def _linear_flops(module: torch.nn.Linear, output: torch.Tensor) -> int:
    out_elements = output.numel()
    flops = 2 * out_elements * module.in_features
    if module.bias is not None:
        flops += out_elements
    return int(flops)


def _module_extra_flops(module: torch.nn.Module, inputs) -> int:
    x = _first_tensor(inputs)
    if x is None:
        return 0

    name = module.__class__.__name__
    if name == "MDTA":
        b, c, h, w = x.shape
        heads = int(module.num_heads)
        head_dim = c // heads
        hw = h * w
        return int(4 * b * heads * head_dim * head_dim * hw)

    return 0


def _module_flops(module: torch.nn.Module, inputs, output) -> int:
    y = _first_tensor(output)
    if y is None:
        return 0

    if isinstance(module, torch.nn.Conv2d):
        return _conv2d_flops(module, y)
    if isinstance(module, torch.nn.Linear):
        return _linear_flops(module, y)
    if isinstance(module, torch.nn.LayerNorm):
        return int(5 * y.numel())
    if isinstance(module, torch.nn.AvgPool2d):
        kernel = module.kernel_size
        kernel_area = kernel * kernel if isinstance(kernel, int) else kernel[0] * kernel[1]
        return int(y.numel() * kernel_area)
    if isinstance(
        module,
        (
            torch.nn.ReLU,
            torch.nn.GELU,
            torch.nn.Sigmoid,
            torch.nn.Tanh,
            torch.nn.Softmax,
        ),
    ):
        return int(y.numel())

    return _module_extra_flops(module, inputs)


def _profile_active_model(
    model: torch.nn.Module,
    device: torch.device,
    input_size: int = 64,
) -> ActiveModelProfile:
    """Estimate active parameters/FLOPs from the actually executed forward path."""
    input_size = max(8, int(input_size))
    input_size = ((input_size + 7) // 8) * 8
    was_training = model.training
    old_grads = {name: p.grad for name, p in model.named_parameters()}
    total_flops = 0
    handles = []

    def hook(module, inputs, output):
        nonlocal total_flops
        total_flops += _module_flops(module, inputs, output)

    for module in model.modules():
        handles.append(module.register_forward_hook(hook))

    try:
        model.train()
        model.zero_grad(set_to_none=True)
        dummy_degraded_vi = torch.zeros(1, 3, input_size, input_size, device=device)
        dummy_degraded_ir = torch.zeros(1, 1, input_size, input_size, device=device)
        with torch.enable_grad():
            out, _ = model(dummy_degraded_vi, dummy_degraded_ir)
            out.float().mean().backward()

        active_param_names = frozenset(
            name for name, p in model.named_parameters() if p.requires_grad and p.grad is not None
        )
        total_params = sum(p.numel() for p in model.parameters())
        active_params = sum(
            p.numel() for name, p in model.named_parameters() if name in active_param_names
        )
        return ActiveModelProfile(
            total_params=total_params,
            active_params=active_params,
            active_param_names=active_param_names,
            active_flops=int(total_flops),
            input_size=input_size,
        )
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
        for name, p in model.named_parameters():
            p.grad = old_grads[name]
        model.train(was_training)


def print_model_summary(
    model: torch.nn.Module,
    active_profile: ActiveModelProfile | None = None,
):
    """Print model components and their total/active parameter counts."""
    active_names = active_profile.active_param_names if active_profile is not None else frozenset()
    param_names_by_id = {id(p): name for name, p in model.named_parameters()}

    # Count trainable params per named child
    child_params: list[tuple[str, int, int]] = []
    unassigned_ids = set(id(p) for p in model.parameters())

    for name, child in model.named_children():
        child_param_ids = set(id(p) for p in child.parameters())
        n = sum(p.numel() for p in child.parameters())
        active_n = sum(
            p.numel() for p in child.parameters() if param_names_by_id.get(id(p)) in active_names
        )
        child_params.append((name, n, active_n))
        unassigned_ids -= child_param_ids

    # Remaining params not in any direct child (e.g. registered buffers as parameters)
    remainder = sum(p.numel() for p in model.parameters() if id(p) in unassigned_ids)
    active_remainder = sum(
        p.numel()
        for p in model.parameters()
        if id(p) in unassigned_ids and param_names_by_id.get(id(p)) in active_names
    )

    total = sum(n for _, n, _ in child_params) + remainder
    active_total = (
        active_profile.active_params
        if active_profile is not None
        else sum(active_n for _, _, active_n in child_params) + active_remainder
    )

    print()
    print("=" * 60)
    print("  Model Component             Total      Active")
    print("─" * 60)
    for name, n, active_n in child_params:
        print(f"  {name:<24} {_format_params(n):>10}  {_format_params(active_n):>10}")
    if remainder:
        print(
            f"  {'(unassigned)':<24} {_format_params(remainder):>10}"
            f"  {_format_params(active_remainder):>10}"
        )
    print("─" * 60)
    print(f"  {'Total':<24} {_format_params(total):>10}  {_format_params(active_total):>10}")
    if active_profile is not None:
        print(
            f"  Active FLOPs (est.)     {_format_flops(active_profile.active_flops):>10}"
            f"  @ input {active_profile.input_size}x{active_profile.input_size}"
        )
    print("=" * 60)
    print()


def build_validation_loaders(args, length, device):
    """Build one validation DataLoader per test_json entry."""
    labels = _dataset_labels(args.test_json)
    loaders: dict[str, DataLoader] = {}
    for json_path, label in zip(args.test_json, labels):
        load_reference_fusion = _json_has_complete_field(
            json_path,
            "reference_fusion",
        )
        dataset = MultiModalRestorationDataset(
            args.data_base_path,
            json_path,
            "test",
            length=_normalise_length(length),
            source_loss_source=getattr(args, "source_loss_source", "enhanced"),
            load_source=False,
            load_targets=True,
            load_reference_fusion=load_reference_fusion,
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
        loader_kwargs = {
            "batch_sampler": sampler,
            "num_workers": args.workers,
            "collate_fn": adaptive_bucket_collate_fn,
            "pin_memory": device.type == "cuda",
        }
        loader_kwargs.update(_dataloader_worker_kwargs(args))
        loaders[label] = DataLoader(dataset, **loader_kwargs)
    return loaders


def _build_progressive_train_loaders(args, pin_memory: bool):
    """Build and retain one training DataLoader per progressive stage."""
    loaders: dict[int, DataLoader] = {}
    load_source, load_reference, load_confidence = _training_data_requirements(args)
    load_u_map, u_map_field = _u_map_requirements(args)

    for stage_idx in range(len(args.batch_size)):
        if _progressive_stage_start_iter(args, stage_idx) >= args.num_iter:
            break
        end_iter = args.milestone[stage_idx] if stage_idx < len(args.milestone) else args.num_iter
        stage_start = _progressive_stage_start_iter(args, stage_idx)
        length = args.batch_size[stage_idx] * max(1, min(args.num_iter, end_iter) - stage_start)
        dataset = MultiModalRestorationDataset(
            args.data_base_path,
            args.train_json,
            "train",
            patch_size=args.patch_size[stage_idx],
            length=length,
            source_loss_source=args.source_loss_source,
            load_source=load_source,
            load_targets=False,
            load_reference_fusion=load_reference,
            load_confidence_map=load_confidence,
            load_u_map=load_u_map,
            u_map_field=u_map_field,
            required_input_multiple=args.required_input_multiple,
        )
        loader_kwargs = {
            "batch_size": args.batch_size[stage_idx],
            "shuffle": True,
            "num_workers": args.workers,
            "pin_memory": pin_memory,
        }
        loader_kwargs.update(_dataloader_worker_kwargs(args))
        loaders[stage_idx] = DataLoader(dataset, **loader_kwargs)

    return loaders


# Validation


@torch.inference_mode()
def validate(
    model,
    data_loader,
    device,
    show_progress: bool = True,
    label: str = "",
    use_amp: bool = True,
):
    """Run validation with cheap grayscale fusion metrics.

    Returns:
        Metrics dictionary.
    """
    model.eval()
    metric_totals = {name: 0.0 for name in VALIDATION_METRIC_NAMES}
    count = 0
    use_bf16_amp = device.type == "cuda" and use_amp
    non_blocking = device.type == "cuda"
    desc = f"Val {label}" if label else "Val"
    iterator = tqdm(data_loader, desc=desc, leave=False) if show_progress else data_loader

    for batch in iterator:
        input_vi = batch["input_vi"].to(device, non_blocking=non_blocking)
        input_ir = batch["input_ir"].to(device, non_blocking=non_blocking)
        target_vi = batch["target_vi"].to(device, non_blocking=non_blocking)
        target_ir = batch["target_ir"].to(device, non_blocking=non_blocking)
        hs = batch["h"]
        ws = batch["w"]

        with torch.amp.autocast(
            "cuda",
            enabled=use_bf16_amp,
            dtype=torch.bfloat16,
        ):
            out, _ = model(input_vi, input_ir)  # AMP [B, 3, H, W]

        out = out.float().clamp(0, 1)
        target_vi = target_vi.float().clamp(0, 1)
        target_ir = target_ir.float().clamp(0, 1)

        for b in range(input_vi.size(0)):
            h = hs[b].item() if torch.is_tensor(hs[b]) else hs[b]
            w = ws[b].item() if torch.is_tensor(ws[b]) else ws[b]

            fused_y = _pil_l_tensor_from_chw(out[b], h, w).to(device=device)
            vi_y = _pil_l_tensor_from_chw(target_vi[b], h, w).to(device=device)
            ir_y = _pil_l_tensor_from_chw(target_ir[b], h, w).to(device=device)

            psnr_value = _finite_scalar(_fusion_psnr_metric(ir_y, vi_y, fused_y))
            ssim_value = _finite_scalar(
                _fusion_ssim_metric(ir_y, vi_y, fused_y),
                posinf=1.0,
            )
            metric_totals["PSNR"] += _scalar_to_float(psnr_value)
            metric_totals["SSIM"] += _scalar_to_float(ssim_value.clamp(0.0, 1.0))
            count += 1

    avg_metrics = {
        name: (metric_totals[name] / count if count > 0 else 0.0)
        for name in VALIDATION_METRIC_NAMES
    }

    return avg_metrics


def _evaluate_validation_loaders(model, loaders, device, use_amp: bool):
    metric_sums = {name: 0.0 for name in VALIDATION_METRIC_NAMES}
    for label, loader in loaders.items():
        metrics = validate(
            model,
            loader,
            device,
            label=label,
            use_amp=use_amp,
        )
        for name in VALIDATION_METRIC_NAMES:
            metric_sums[name] += metrics[name]

    dataset_count = len(loaders)
    return {
        name: metric_sums[name] / dataset_count if dataset_count else 0.0
        for name in VALIDATION_METRIC_NAMES
    }


def _update_validation_results(results, average_loss: float, metrics) -> None:
    results["Loss"].append(f"{average_loss:.4f}")
    for name in VALIDATION_METRIC_NAMES:
        precision = 4 if name.endswith("MAE") else 3
        results[name].append(f"{metrics[name]:.{precision}f}")


def _format_full_test_summary(per_dataset_summaries) -> str:
    parts = []
    for name in ("PSNR", "SSIM", "Qabf", "Nabf"):
        values = [summary[name] for summary in per_dataset_summaries.values() if name in summary]
        if values:
            parts.append(f"{name}: {sum(values) / len(values):.4f}")
    return " | ".join(parts)


def _save_validation_checkpoints(
    *,
    args,
    model,
    optimizer,
    scheduler,
    save_worker,
    n_iter: int,
    metrics,
    best_psnr: float,
    best_ssim: float,
    results,
) -> tuple[float, float]:
    """Save best/last model weights and resumable training checkpoints."""
    val_psnr = metrics["PSNR"]
    val_ssim = metrics["SSIM"]
    if (
        np.isfinite(val_psnr)
        and np.isfinite(val_ssim)
        and val_psnr > best_psnr
        and val_ssim > best_ssim
    ):
        best_psnr, best_ssim = val_psnr, val_ssim
        best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
        best_model_path = f"{args.save_path}/best.pth"
        best_text_path = Path(args.save_path) / "best.txt"
        best_text = f"Iter: {n_iter} PSNR: {best_psnr:.2f} SSIM: {best_ssim:.3f}"

        def save_best_model(
            state=best_state,
            model_path=best_model_path,
            text_path=best_text_path,
            text=best_text,
        ):
            torch.save(state, model_path)
            text_path.write_text(text)

        save_worker.submit(save_best_model)
        _save_training_checkpoint(
            _checkpoint_path(args, "best"),
            model,
            optimizer,
            scheduler,
            n_iter,
            best_psnr,
            best_ssim,
            results,
        )

    last_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
    last_model_path = f"{args.save_path}/last.pth"
    save_worker.submit(lambda state=last_state, path=last_model_path: torch.save(state, path))
    _save_training_checkpoint(
        _checkpoint_path(args, "last"),
        model,
        optimizer,
        scheduler,
        n_iter,
        best_psnr,
        best_ssim,
        results,
    )
    return best_psnr, best_ssim


def _save_validation_visualizations(
    *,
    args,
    model,
    loaders,
    device,
    use_amp: bool,
    loss_fn,
    n_iter: int,
) -> None:
    """Save deterministic random validation samples for each dataset."""
    save_base = f"{args.save_path}/{n_iter}"
    model.eval()
    with torch.inference_mode():
        for label, loader in loaders.items():
            file_label = _visualization_file_label(label)
            if not getattr(loader.dataset, "load_reference_fusion", False):
                print(f"[visualization] Skip '{label}': reference_fusion is unavailable.")
                continue
            visual_seed = int(args.seed) + int(n_iter)
            visual_seed += sum(ord(char) for char in str(label))
            samples = _random_visualization_batch_slices(
                loader,
                args.val_visual_samples,
                seed=visual_seed,
            )
            for batch, sample_index in samples:
                if batch.get("reference_fusion") is None:
                    continue
                input_vi = batch["input_vi"].to(device, non_blocking=True)
                input_ir = batch["input_ir"].to(device, non_blocking=True)
                with torch.amp.autocast(
                    "cuda",
                    enabled=use_amp,
                    dtype=torch.bfloat16,
                ):
                    output, info = model(input_vi, input_ir)
                output = torch.nan_to_num(
                    output.float(),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                ).clamp(0, 1)
                save_paper_visualizations(
                    input_vi,
                    input_ir,
                    output,
                    info,
                    batch,
                    save_base,
                    n_iter,
                    sample_index=sample_index,
                    file_label=file_label,
                    loss_fn=loss_fn,
                )


def _queue_metrics_csv(save_worker, results, args, n_iter: int) -> None:
    """Queue a snapshot of validation history for CSV persistence."""
    snapshot = {key: list(values) for key, values in results.items()}
    save_path = args.save_path
    val_every = args.val_every

    def write_csv():
        pd.DataFrame(
            data=snapshot,
            index=range(val_every, n_iter + 1, val_every),
        ).to_csv(
            f"{save_path}/metrics.csv",
            index_label="Iter",
            float_format="%.3f",
        )

    save_worker.submit(write_csv)


def _run_full_test_cycle(
    *,
    args,
    model,
    device,
    use_amp: bool,
    n_iter: int,
    loaders,
    train_bar,
):
    """Run one full-test pass and retain its lazily built DataLoaders."""
    if loaders is None:
        train_bar.write("Building full test loaders")
        loaders = build_full_test_loaders(args, device)
        train_bar.write(f"Full test datasets: {list(loaders.keys())}")

    train_bar.write(f"Running full test generation and metrics at iter {n_iter}")
    summaries = run_multi_full_test_pass(
        model=model,
        data_loaders=loaders,
        save_path=args.save_path,
        n_iter=n_iter,
        device=device,
        use_amp=use_amp,
        save_images=getattr(args, "full_test_save_images", True),
        max_saved_images=getattr(args, "full_test_max_saved_images", 0),
        image_format=getattr(args, "full_test_image_format", "png"),
    )
    summary = _format_full_test_summary(summaries)
    message = f"Full test [{n_iter}] saved to {args.save_path}/full_test/iter_{n_iter}"
    if summary:
        message += f" | avg {summary}"
    train_bar.write(message)
    torch.cuda.empty_cache()
    return loaders


def _run_test_only(args, model, device, use_amp: bool, val_length) -> None:
    """Load model-only weights and report each configured validation set."""
    weights = torch.load(args.model_file, map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("model", weights))
    if args.full_metrics:
        summaries = run_multi_full_test_pass(
            model=model,
            data_loaders=build_full_test_loaders(args, device),
            save_path=args.save_path,
            n_iter=0,
            device=device,
            use_amp=use_amp,
        )
        print(_format_full_test_summary(summaries))
        return
    loaders = build_validation_loaders(args, val_length, device)
    for label, loader in loaders.items():
        metrics = validate(
            model,
            loader,
            device,
            label=label,
            use_amp=use_amp,
        )
        print(f"Test [{label}] PSNR: {metrics['PSNR']:.2f}, SSIM: {metrics['SSIM']:.3f}")


def _run_training(args, model, device, use_amp: bool, val_length) -> None:
    pin_memory = device.type == "cuda"
    test_loaders: dict | None = None
    full_test_loaders: dict | None = None
    results = _empty_metric_results()
    best_psnr, best_ssim = 0.0, 0.0

    loss_fn = CombinedLoss(
        teacher_weight=getattr(args, "teacher_weight", 4.0),
        w_char=args.w_char,
        w_edge=args.w_edge,
        w_color=args.w_color,
        distill_mode=getattr(args, "distill_mode", "uncertainty_guided"),
        uniform_u=getattr(args, "uniform_u", 0.5),
        u_mode=getattr(args, "u_mode", "uniform"),
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.num_iter, eta_min=1e-6)
    nonfinite_tracker = NonFiniteLossTracker(args.max_consecutive_nonfinite)
    save_worker = _AsyncSaveWorker()
    grad_accum = max(1, int(getattr(args, "grad_accum_steps", 1)))
    gpu_logger = GPUUtilLogger(getattr(args, "gpu_log_interval", 0))

    start_iter = 1
    if args.resume:
        start_iter, best_psnr, best_ssim, results = _load_training_checkpoint(
            args.resume,
            model,
            optimizer,
            scheduler,
            device,
        )
        _apply_config_lr_after_resume(optimizer, scheduler, args.lr)
        print(f"Resumed training from {args.resume} at iter {start_iter}")

    stage_loaders = _build_progressive_train_loaders(args, pin_memory)
    stage_idx = _progressive_stage_for_iter(args, start_iter)
    prefetcher = build_train_prefetcher(stage_loaders[stage_idx], device, args)
    log_state = TrainLogState()
    accum_count = 0
    train_bar = tqdm(range(start_iter, args.num_iter + 1), dynamic_ncols=True)

    for n_iter in train_bar:
        gpu_logger.start_interval()

        new_stage = _progressive_stage_for_iter(args, n_iter)
        if new_stage != stage_idx:
            stage_idx = new_stage
            if hasattr(prefetcher, "close"):
                prefetcher.close()
            prefetcher = build_train_prefetcher(
                stage_loaders[stage_idx],
                device,
                args,
            )
            train_bar.write(
                f"[Stage {stage_idx}] patch={args.patch_size[stage_idx]}  "
                f"bs={args.batch_size[stage_idx]}"
            )

        model.train()
        batch = prefetcher.next()
        if batch is None:
            raise RuntimeError(f"No training batch available at iteration {n_iter}")

        input_vi = batch["input_vi"]
        input_ir = batch["input_ir"]
        reference_fusion = batch.get("reference_fusion")
        source_vi = batch.get("source_vi")
        source_ir = batch.get("source_ir")
        confidence_map = batch.get("confidence_map")
        u_map = batch.get("u_map")

        with torch.amp.autocast(
            "cuda",
            enabled=use_amp,
            dtype=torch.bfloat16,
        ):
            out, _ = model(input_vi, input_ir)
        loss_dict = _compute_loss_dict_fp32(
            loss_fn,
            out,
            reference_fusion,
            source_vi,
            source_ir,
            teacher_confidence=(
                u_map
                if (
                    getattr(args, "distill_mode", "uncertainty_guided") == "uniform"
                    and getattr(args, "u_mode", "uniform") != "uniform"
                )
                else confidence_map
            ),
        )
        loss_raw = loss_dict["total"]
        loss = loss_raw / grad_accum

        # bf16 AMP has no GradScaler, so non-finite loss is checked every step.
        if not torch.isfinite(loss):
            loss_value = float(loss_raw.detach().cpu())
            if _model_has_nonfinite_parameters(model):
                raise RuntimeError(
                    f"Non-finite model parameter detected at iter {n_iter}; "
                    "the current run is already corrupted. Resume from a "
                    "checkpoint saved before the first non-finite loss."
                )
            train_bar.write(f"Skip iter {n_iter}: non-finite loss {loss_value}")
            nonfinite_tracker.record(n_iter, loss_value)
            accum_count = _cleanup_after_nonfinite_iteration(optimizer, device)
            del out, loss_dict, loss_raw, loss
            continue
        nonfinite_tracker.reset()

        loss.backward()
        accum_count += 1
        if accum_count >= grad_accum or n_iter == args.num_iter:
            if accum_count < grad_accum:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(grad_accum / accum_count)
            if args.grad_clip_norm and args.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.grad_clip_norm,
                )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0

        loss_terms = {key: value for key, value in loss_dict.items() if key != "total"}
        log_state.record(loss_raw, input_vi.size(0))
        if _should_sync_train_log(n_iter, args):
            train_bar.set_description(log_state.refresh(n_iter, args, loss_terms))
        del out, loss_dict

        gpu_logger.end_interval()
        gpu_logger.log_if_due(n_iter)

        if args.val_every > 0 and n_iter % args.val_every == 0:
            if test_loaders is None:
                test_loaders = build_validation_loaders(args, val_length, device)
            val_metrics = _evaluate_validation_loaders(
                model,
                test_loaders,
                device,
                use_amp,
            )
            _update_validation_results(
                results,
                log_state.average_loss(),
                val_metrics,
            )
            best_psnr, best_ssim = _save_validation_checkpoints(
                args=args,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                save_worker=save_worker,
                n_iter=n_iter,
                metrics=val_metrics,
                best_psnr=best_psnr,
                best_ssim=best_ssim,
                results=results,
            )
            _save_validation_visualizations(
                args=args,
                model=model,
                loaders=test_loaders,
                device=device,
                use_amp=use_amp,
                loss_fn=loss_fn,
                n_iter=n_iter,
            )
            _queue_metrics_csv(save_worker, results, args, n_iter)
            torch.cuda.empty_cache()

        if should_run_full_test(n_iter, args.full_test_every):
            full_test_loaders = _run_full_test_cycle(
                args=args,
                model=model,
                device=device,
                use_amp=use_amp,
                n_iter=n_iter,
                loaders=full_test_loaders,
                train_bar=train_bar,
            )

    gpu_summary = gpu_logger.summary()
    if gpu_summary:
        print(gpu_summary)

    save_worker.join(timeout=30)
    if hasattr(prefetcher, "close"):
        prefetcher.close()

    torch.save(model.state_dict(), f"{args.save_path}/last.pth")
    _save_training_checkpoint(
        _checkpoint_path(args, "last"),
        model,
        optimizer,
        scheduler,
        args.num_iter,
        best_psnr,
        best_ssim,
        results,
    )
    if results["PSNR"]:
        print(f"Training complete. Best PSNR: {best_psnr:.2f}, SSIM: {best_ssim:.3f}")
    else:
        print("Training complete. No validation metrics were recorded.")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _configure_torch_performance(args, device)
    use_amp = bool(args.amp and device.type == "cuda")
    val_length = None if args.model_file else _normalise_length(args.val_length)

    model = build_model(args, device)
    summary_input_size = min(64, int(args.patch_size[0])) if args.patch_size else 64
    active_profile = _profile_active_model(model, device, input_size=summary_input_size)
    print_model_summary(model, active_profile=active_profile)

    if args.model_file:
        _run_test_only(args, model, device, use_amp, val_length)
        return
    _run_training(args, model, device, use_amp, val_length)


if __name__ == "__main__":
    main()
