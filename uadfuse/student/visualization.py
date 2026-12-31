"""Visualization helpers aligned with the paper's quality and reliability views."""

from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
#  low-level helpers
# ---------------------------------------------------------------------------


def _to_uint8(t: torch.Tensor, is_single_channel: bool = False) -> np.ndarray:
    """Convert [C,H,W] or [1,C,H,W] tensor in [0,1] to RGB uint8."""
    t = t.detach().cpu().float().clamp(0, 1)
    if t.dim() == 4:
        t = t[0]
    if t.dim() == 2:
        t = t.unsqueeze(0)
    if is_single_channel or t.shape[0] == 1:
        t = t[:1].expand(3, -1, -1)
    return t.mul(255).byte().permute(1, 2, 0).numpy()


def _resize(img: np.ndarray, h: int, w: int, nearest: bool = False) -> np.ndarray:
    if img.shape[0] == h and img.shape[1] == w:
        return img
    import cv2

    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interpolation)


def _align_like(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Move a tensor to the same device and dtype as a reference tensor."""
    return value.to(device=reference.device, dtype=reference.dtype)


def _absolute_difference(
    value: torch.Tensor,
    reference: torch.Tensor,
    scale: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Render a fixed-scale absolute difference and return its unscaled MAE."""
    reference = _align_like(reference, value)
    diff = (value[0] - reference[0]).abs().mean(dim=0, keepdim=True)
    mae = float(diff.mean().detach().cpu())
    return _to_uint8(diff * scale, is_single_channel=True), mae


def _label_strip(text: str, w: int, h: int = 24, bg: int = 255) -> np.ndarray:
    pil = Image.new("RGB", (w, h), (bg, bg, bg))
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            11,
        )
    except OSError:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((w - tw) // 2, (h - th) // 2), text, fill=(0, 0, 0), font=font)
    return np.array(pil)


def _make_header_row(names: list[str], widths: list[int], h: int = 24) -> np.ndarray:
    return np.concatenate(
        [_label_strip(name, width, h) for name, width in zip(names, widths)],
        axis=1,
    )


def _stack_rows(rows: list[np.ndarray], sep: int = 4) -> np.ndarray:
    width = max(row.shape[1] for row in rows)
    padded = []
    for row in rows:
        if row.shape[1] < width:
            pad = np.full((row.shape[0], width - row.shape[1], 3), 255, dtype=np.uint8)
            row = np.concatenate([row, pad], axis=1)
        padded.append(row)
    parts = []
    for index, row in enumerate(padded):
        if index > 0 and sep > 0:
            parts.append(np.full((sep, width, 3), 255, dtype=np.uint8))
        parts.append(row)
    return np.concatenate(parts, axis=0)


def _map_tensor(
    value: torch.Tensor,
    target_h: int,
    target_w: int,
    vmin: float = 0.0,
    vmax: float = 1.0,
    cmap: str = "viridis",
) -> np.ndarray:
    """Color-map a tensor with a fixed numeric range."""
    import cv2

    x = value.detach().float().cpu()
    if x.dim() == 4:
        x = x[0]
    if x.dim() == 3:
        x = x.mean(dim=0)
    x_np = x.numpy()
    x_np = np.nan_to_num(x_np, nan=vmin, posinf=vmax, neginf=vmin)
    if vmax <= vmin:
        scaled = np.zeros_like(x_np, dtype=np.uint8)
    else:
        scaled = ((np.clip(x_np, vmin, vmax) - vmin) / (vmax - vmin) * 255).astype(np.uint8)

    if cmap == "diverging":
        norm = scaled.astype(np.float32) / 255.0
        rgb = np.empty((*scaled.shape, 3), dtype=np.uint8)
        low = norm < 0.5
        hi = ~low
        rgb[low, 0] = (2.0 * norm[low] * 255).astype(np.uint8)
        rgb[low, 1] = (2.0 * norm[low] * 255).astype(np.uint8)
        rgb[low, 2] = 255
        rgb[hi, 0] = 255
        rgb[hi, 1] = (2.0 * (1.0 - norm[hi]) * 255).astype(np.uint8)
        rgb[hi, 2] = (2.0 * (1.0 - norm[hi]) * 255).astype(np.uint8)
    else:
        colormap = cv2.COLORMAP_VIRIDIS if cmap == "viridis" else cv2.COLORMAP_JET
        rgb = cv2.cvtColor(cv2.applyColorMap(scaled, colormap), cv2.COLOR_BGR2RGB)

    return _resize(rgb, target_h, target_w, nearest=True)


# ---------------------------------------------------------------------------
#  Panel 1: quality overview
# ---------------------------------------------------------------------------


def vis_panel1_quality(
    input_vi: torch.Tensor,
    input_ir: torch.Tensor,
    prediction: torch.Tensor,
    reference_fusion: torch.Tensor,
    target_vi: torch.Tensor,
    target_ir: torch.Tensor,
) -> np.ndarray:
    w = input_vi.shape[-1]
    vi_diff, vi_mae = _absolute_difference(input_vi, target_vi)
    ir_diff, ir_mae = _absolute_difference(input_ir, target_ir)
    pred_ref_diff, pred_ref_mae = _absolute_difference(
        prediction,
        reference_fusion,
    )

    row1 = np.concatenate(
        [
            _to_uint8(input_vi[0]),
            _to_uint8(input_ir[0], is_single_channel=True),
            _to_uint8(prediction[0]),
        ],
        axis=1,
    )
    row2 = np.concatenate(
        [
            _to_uint8(target_vi[0]),
            _to_uint8(target_ir[0], is_single_channel=True),
            _to_uint8(reference_fusion[0]),
        ],
        axis=1,
    )
    row3 = np.concatenate([vi_diff, ir_diff, pred_ref_diff], axis=1)
    header1 = _make_header_row(
        ["Input VI", "Input IR", "Prediction"],
        [w, w, w],
    )
    header2 = _make_header_row(
        ["Target VI", "Target IR", "Reference Fusion"],
        [w, w, w],
    )
    header3 = _make_header_row(
        [
            f"VI Diff ×5 (MAE={vi_mae:.4f})",
            f"IR Diff ×5 (MAE={ir_mae:.4f})",
            f"Pred-Ref Diff ×5 (MAE={pred_ref_mae:.4f})",
        ],
        [w, w, w],
    )
    return _stack_rows(
        [header1, row1, header2, row2, header3, row3],
        sep=0,
    )


# ---------------------------------------------------------------------------
#  Panel 2: reliability loss decomposition
# ---------------------------------------------------------------------------


def vis_panel2_reliability(maps: dict[str, torch.Tensor]) -> np.ndarray:
    teacher_map = maps["l_ref_map"]
    h, w = teacher_map.shape[-2], teacher_map.shape[-1]
    teacher_max = float(teacher_map.detach().max().clamp_min(1e-6).cpu())
    total_max = float(maps["total_map"].detach().max().clamp_min(1e-6).cpu())

    row_imgs = [
        _map_tensor(maps["l_ref_map"], h, w, 0.0, teacher_max, "viridis"),
        _map_tensor(maps["total_map"], h, w, 0.0, total_max, "viridis"),
    ]
    header = _make_header_row(
        ["Teacher residual", "Total pixel loss"],
        [w, w],
    )
    return _stack_rows([header, np.concatenate(row_imgs, axis=1)], sep=0)


# ---------------------------------------------------------------------------
#  Legacy reliability alias
# ---------------------------------------------------------------------------


def vis_claim2_reliability(
    student_out_full: torch.Tensor,
    student_out_norel: torch.Tensor,
    r_teacher: torch.Tensor,
    teacher_ref: torch.Tensor | None = None,
) -> np.ndarray:
    """Legacy alias for older claim-based callers."""
    diff = (student_out_full - student_out_norel).abs().mean(dim=1, keepdim=True)
    maps = {
        "l_ref_map": diff,
        "total_map": diff,
    }
    return vis_panel2_reliability(maps)


# ---------------------------------------------------------------------------
#  master save entry-point
# ---------------------------------------------------------------------------


def save_paper_visualizations(
    degraded_vi: torch.Tensor,
    degraded_ir: torch.Tensor,
    student_out: torch.Tensor,
    info: dict,
    batch: dict,
    save_dir: str,
    n_iter: int,
    sample_index: int = 0,
    file_label: str | None = None,
    loss_fn=None,
):
    """Save quality and optional reliability panels from a validation pass.

    Panel 1 compares inputs, metric targets, prediction, and teacher reference.
    Panel 2 shows teacher residual and total pixel loss when its inputs exist.
    """
    os.makedirs(save_dir, exist_ok=True)

    label_prefix = f"{file_label}_" if file_label else ""
    file_prefix = f"{label_prefix}sample_{sample_index:02d}_iter_{n_iter}"

    required = ("target_vi", "target_ir", "reference_fusion")
    missing = [key for key in required if batch.get(key) is None]
    if missing:
        raise ValueError("quality visualization requires batch field(s): " + ", ".join(missing))

    teacher_ref = batch["reference_fusion"]
    source_vi = batch.get("source_vi")
    source_ir = batch.get("source_ir")
    target_vi = batch["target_vi"]
    target_ir = batch["target_ir"]
    confidence_map = batch.get("confidence_map")

    panel1 = vis_panel1_quality(
        input_vi=degraded_vi,
        input_ir=degraded_ir,
        prediction=student_out,
        reference_fusion=teacher_ref,
        target_vi=target_vi,
        target_ir=target_ir,
    )
    Image.fromarray(panel1).save(f"{save_dir}/{file_prefix}_panel1_quality.png")

    if (
        loss_fn is not None
        and teacher_ref is not None
        and source_vi is not None
        and source_ir is not None
    ):
        maps = loss_fn.loss_maps(
            pred=student_out,
            reference_fusion=teacher_ref.to(device=student_out.device, dtype=student_out.dtype),
            source_vi=source_vi.to(device=student_out.device, dtype=student_out.dtype),
            source_ir=source_ir.to(device=student_out.device, dtype=student_out.dtype),
            teacher_confidence=(
                confidence_map.to(device=student_out.device, dtype=student_out.dtype)
                if confidence_map is not None
                else None
            ),
        )
        panel2 = vis_panel2_reliability(maps)
        Image.fromarray(panel2).save(f"{save_dir}/{file_prefix}_panel2_reliability.png")
