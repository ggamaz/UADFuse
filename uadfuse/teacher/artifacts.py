"""Rank teacher predictions and estimate pixel reliability across seeds."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

PathLike = str | Path

try:
    import cv2 as _cv2
except ImportError:  # pragma: no cover - optional acceleration dependency
    _cv2 = None

_SOBEL_X = np.array(
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    dtype=np.float32,
)
_SOBEL_Y = np.array(
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    dtype=np.float32,
)
_PNG_SAVE_KWARGS = {"compress_level": 1}
_CV2_PNG_PARAMS = (
    [int(_cv2.IMWRITE_PNG_COMPRESSION), _PNG_SAVE_KWARGS["compress_level"]]
    if _cv2 is not None
    else None
)
SELECTION_METRIC_NAMES = ("Qabf", "Qy", "MS_SSIM")
LOWER_IS_BETTER_METRICS = frozenset({"CE", "TE", "MSE", "Nabf", "NIQE", "BRISQUE"})


def _normalized_rank_scores(values: list[float], higher_is_better: bool) -> list[float]:
    if len(values) == 1:
        return [1.0]

    order = sorted(
        range(len(values)),
        key=lambda idx: values[idx],
        reverse=higher_is_better,
    )
    scores = [0.0] * len(values)
    denom = float(len(values) - 1)
    for rank, idx in enumerate(order):
        scores[idx] = 1.0 - rank / denom
    return scores


def rank_teacher_candidates(
    candidates: list[dict],
    selection_metric_names: tuple[str, ...] = SELECTION_METRIC_NAMES,
) -> list[dict]:
    if not candidates:
        raise ValueError("candidates must not be empty")
    if not selection_metric_names:
        raise ValueError("selection_metric_names must not be empty")

    ranked = [
        {**candidate, "metric_scores": {}, "selection_score": 0.0} for candidate in candidates
    ]
    for metric_name in selection_metric_names:
        values = [float(item["metrics"][metric_name]) for item in ranked]
        metric_scores = _normalized_rank_scores(
            values,
            higher_is_better=metric_name not in LOWER_IS_BETTER_METRICS,
        )
        for item, score in zip(ranked, metric_scores):
            item["metric_scores"][metric_name] = score
            item["selection_score"] += score

    metric_count = float(len(selection_metric_names))
    for item in ranked:
        item["selection_score"] /= metric_count
        item["selection_metrics"] = list(selection_metric_names)

    ranked.sort(key=lambda item: (-item["selection_score"], item["seed_index"]))
    return ranked


def compute_image_reliability_gate(
    uncertainty: np.ndarray,
    c_source: np.ndarray,
    t_ref: np.ndarray,
    vi: np.ndarray,
    ir: np.ndarray,
    weight: float = 1.0,
    source_distance_scale: float = 0.35,
) -> float:
    source_score = float(np.clip(np.mean(c_source), 0.0, 1.0))
    stability_score = float(np.clip(1.0 - np.mean(uncertainty), 0.0, 1.0))
    ref_gray = _rgb_to_gray(t_ref)
    vi_gray = _rgb_to_gray(vi)
    ir_gray = _rgb_to_gray(ir)
    nearest_source_l1 = min(
        float(np.mean(np.abs(ref_gray - vi_gray))),
        float(np.mean(np.abs(ref_gray - ir_gray))),
    )
    distance_score = float(np.clip(1.0 - nearest_source_l1 / source_distance_scale, 0.0, 1.0))
    gate = source_score * stability_score * distance_score
    if weight == 1.0:
        return gate
    return float(np.clip((1.0 - weight) + weight * gate, 0.0, 1.0))


def percentile_normalize(
    values: np.ndarray,
    low: float = 1.0,
    high: float = 99.0,
    eps: float = 1e-6,
) -> np.ndarray:
    lo, hi = np.percentile(values, [low, high])
    lo = float(lo)
    hi = float(hi)
    if hi - lo < eps:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def local_corr(
    x: np.ndarray,
    y: np.ndarray,
    window_size: int = 15,
    eps: float = 1e-6,
) -> np.ndarray:
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd")
    x = x.astype(np.float32, copy=False)
    y = y.astype(np.float32, copy=False)
    n = float(window_size * window_size)

    sum_x = _box_sum(x, window_size)
    sum_y = _box_sum(y, window_size)
    sum_x2 = _box_sum(x * x, window_size)
    sum_y2 = _box_sum(y * y, window_size)
    sum_xy = _box_sum(x * y, window_size)

    mean_x = sum_x / n
    mean_y = sum_y / n
    cov = sum_xy / n - mean_x * mean_y
    var_x = np.maximum(sum_x2 / n - mean_x * mean_x, 0.0)
    var_y = np.maximum(sum_y2 / n - mean_y * mean_y, 0.0)
    corr = cov / np.sqrt(var_x * var_y + eps)
    return corr.astype(np.float32, copy=False)


def _box_sum(values: np.ndarray, window_size: int) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    if _cv2 is not None:
        return _cv2.boxFilter(
            values,
            ddepth=-1,
            ksize=(window_size, window_size),
            normalize=False,
            borderType=_cv2.BORDER_CONSTANT,
        ).astype(np.float32, copy=False)

    tensor = torch.from_numpy(values).view(1, 1, *values.shape)
    kernel = torch.ones(1, 1, window_size, window_size, dtype=torch.float32)
    summed = F.conv2d(tensor, kernel, padding=window_size // 2)
    return summed.squeeze().numpy().astype(np.float32)


def _load_rgb_float(path: PathLike, size: tuple[int, int] | None = None) -> np.ndarray:
    if _cv2 is not None:
        bgr = _cv2.imread(str(path), _cv2.IMREAD_COLOR)
        if bgr is not None:
            if size is not None and (bgr.shape[1], bgr.shape[0]) != size:
                bgr = _cv2.resize(bgr, size, interpolation=_cv2.INTER_CUBIC)
            rgb = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
            return rgb.astype(np.float32) / 255.0

    with Image.open(path) as img:
        img = img.convert("RGB")
        if size is not None and img.size != size:
            img = img.resize(size, Image.BICUBIC)
        return np.asarray(img, dtype=np.float32) / 255.0


def _rgb_to_gray(image: np.ndarray) -> np.ndarray:
    return (0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]).astype(
        np.float32
    )


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    return _gradient_magnitude_stack(gray)


def _gradient_magnitude_stack(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.float32, copy=False)
    squeezed = False
    if gray.ndim == 2:
        gray = gray[None, ...]
        squeezed = True
    elif gray.ndim != 3:
        raise ValueError(f"Expected HW or NHW array, got shape {gray.shape}")

    if _cv2 is not None:
        grad = np.empty_like(gray, dtype=np.float32)
        for idx, image in enumerate(gray):
            grad_x = _cv2.filter2D(
                image,
                ddepth=_cv2.CV_32F,
                kernel=_SOBEL_X,
                borderType=_cv2.BORDER_CONSTANT,
            )
            grad_y = _cv2.filter2D(
                image,
                ddepth=_cv2.CV_32F,
                kernel=_SOBEL_Y,
                borderType=_cv2.BORDER_CONSTANT,
            )
            grad[idx] = np.sqrt(grad_x * grad_x + grad_y * grad_y + 1e-12)
        return grad[0] if squeezed else grad

    tensor = torch.from_numpy(gray).view(gray.shape[0], 1, *gray.shape[1:])
    sobel_x = torch.from_numpy(_SOBEL_X).view(1, 1, 3, 3)
    sobel_y = torch.from_numpy(_SOBEL_Y).view(1, 1, 3, 3)
    grad_x = F.conv2d(tensor, sobel_x, padding=1)
    grad_y = F.conv2d(tensor, sobel_y, padding=1)
    grad = torch.sqrt(grad_x * grad_x + grad_y * grad_y + 1e-12).squeeze(1).numpy()
    return grad[0] if squeezed else grad


def _gaussian_smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    if _cv2 is not None:
        arr = (np.clip(values, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        smoothed = _cv2.GaussianBlur(
            arr,
            ksize=(0, 0),
            sigmaX=float(sigma),
            sigmaY=float(sigma),
        )
        return smoothed.astype(np.float32) / 255.0

    image = Image.fromarray((np.clip(values, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    smoothed = image.filter(ImageFilter.GaussianBlur(radius=float(sigma)))
    return np.asarray(smoothed, dtype=np.float32) / 255.0


def _save_rgb_float(path: PathLike, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    if _cv2 is not None:
        bgr = _cv2.cvtColor(arr, _cv2.COLOR_RGB2BGR)
        if _cv2.imwrite(str(path), bgr, _CV2_PNG_PARAMS):
            return
    Image.fromarray(arr).save(path, **_PNG_SAVE_KWARGS)


def _save_gray_float(path: PathLike, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    if _cv2 is not None and _cv2.imwrite(str(path), arr, _CV2_PNG_PARAMS):
        return
    Image.fromarray(arr).save(path, **_PNG_SAVE_KWARGS)


def confidence_maps(stack, reference, sources=None, beta=0.5, sigma=1.0):
    """Return normalized uncertainty and the smoothed confidence used in L_ref."""
    if len(stack) < 2:
        raise ValueError("At least two independent predictions are required")
    rgb_variance = stack.var(axis=0).mean(axis=2)
    gradient_variance = _gradient_magnitude_stack(_rgb_to_gray(stack)).var(axis=0)
    uncertainty = percentile_normalize(rgb_variance + beta * gradient_variance)
    reliability = 1.0 - uncertainty
    if sources is not None:
        vi, ir = sources
        gradient = _gradient_magnitude(_rgb_to_gray(reference))
        correlations = [
            local_corr(gradient, _gradient_magnitude(_rgb_to_gray(source))) for source in sources
        ]
        consistency = np.clip(np.maximum(*correlations), 0.0, 1.0)
        reliability = percentile_normalize(reliability * consistency)
        reliability *= compute_image_reliability_gate(uncertainty, consistency, reference, vi, ir)
    if sigma > 0:
        reliability = _gaussian_smooth(reliability, sigma)
    return uncertainty, np.clip(reliability, 0.0, 1.0)


def _gray_tensor(image, device):
    rgb = (image * 255).round().astype(np.uint8)
    gray = np.array(Image.fromarray(rgb).convert("L"), dtype=np.float32)
    return torch.from_numpy(gray).to(device)


def select_reference(stack, mode, sources=None, metrics=SELECTION_METRIC_NAMES, device="cpu"):
    if mode == "mean":
        return stack.mean(axis=0), None
    if mode == "medoid":
        costs = [np.abs(image - stack).mean() for image in stack]
        winner = int(np.argmin(costs))
        return stack[winner], {"selected_seed_index": winner}
    if mode != "best_score" or sources is None:
        raise ValueError("best_score requires two aligned scoring sources")
    from uadfuse.metrics import fusion

    vi, ir = [_gray_tensor(image, device) for image in sources]
    if "MS_SSIM" in metrics and min(vi.shape) <= 160:
        raise ValueError(
            "MS_SSIM needs both dimensions >160. Use --metrics Qabf Qy for smaller images."
        )
    candidates = []
    for i, image in enumerate(stack):
        fused = _gray_tensor(image, device)
        scores = {}
        for name in metrics:
            fn = getattr(fusion, name + "_function")
            if name in ("MS_SSIM", "SSIM", "Qabf"):
                value = fn(ir.double(), vi.double(), fused.double())
            elif name == "NMI":
                value = fn(ir.int(), vi.int(), fused.int())
            elif name in ("MUSIQ", "NIQE", "BRISQUE"):
                rgb = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
                value = fn(rgb)
            else:
                value = fn(ir, vi, fused)
            scores[name] = float(value)
            if not np.isfinite(scores[name]):
                raise ValueError(f"{name} returned a nonfinite score for seed {i}")
        candidates.append({"seed_index": i, "metrics": scores})
    ranked = rank_teacher_candidates(candidates, metrics)
    winner = ranked[0]["seed_index"]
    return stack[winner], {"selected_seed_index": winner, "candidates": ranked}
