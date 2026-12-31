import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torchvision.transforms.functional as T
from PIL import Image

from .config import DEFAULT_CONFIG, load_yaml_config, merge_dicts
from .model import build_model

SUPPORTED_IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


class InferencePair(NamedTuple):
    vi_path: Path
    vi_relative_path: Path
    ir_path: Path


def is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def iter_supported_images(root: Path) -> list[Path]:
    return sorted(
        (path for path in root.rglob("*") if is_supported_image(path)),
        key=lambda path: path.relative_to(root).as_posix(),
    )


def find_ir_match(vi_relative_path: Path, ir_dir: Path) -> Path | None:
    exact_match = ir_dir / vi_relative_path
    if is_supported_image(exact_match):
        return exact_match

    candidate_dir = ir_dir / vi_relative_path.parent
    if not candidate_dir.is_dir():
        return None

    candidates = {
        path.name.lower(): path
        for path in sorted(candidate_dir.iterdir(), key=lambda path: path.name.lower())
        if is_supported_image(path)
    }
    for extension in SUPPORTED_IMAGE_EXTENSIONS:
        candidate = candidates.get(f"{vi_relative_path.stem}{extension}".lower())
        if candidate is not None:
            return candidate
    return None


def output_path_for_pair(output_dir: Path, vi_relative_path: Path) -> Path:
    return output_dir / vi_relative_path.with_suffix(".png")


def collect_directory_pairs(
    vi_dir: Path, ir_dir: Path
) -> tuple[list[InferencePair], list[tuple[Path, str]]]:
    pairs: list[InferencePair] = []
    skipped: list[tuple[Path, str]] = []
    reserved_output_paths: set[Path] = set()
    for vi_path in iter_supported_images(vi_dir):
        vi_relative_path = vi_path.relative_to(vi_dir)
        ir_path = find_ir_match(vi_relative_path, ir_dir)
        if ir_path is None:
            skipped.append((vi_relative_path, "no matching infrared image"))
            continue
        output_relative_path = vi_relative_path.with_suffix(".png")
        if output_relative_path in reserved_output_paths:
            skipped.append((vi_relative_path, "output path collision"))
            continue
        reserved_output_paths.add(output_relative_path)
        pairs.append(InferencePair(vi_path, vi_relative_path, ir_path))
    return pairs, skipped


def validate_input_args(args: argparse.Namespace) -> str:
    has_file_args = any((args.vi_path, args.ir_path))
    singular = [getattr(args, key, None) for key in ("vi_dir", "ir_dir", "output_dir")]
    plural = [getattr(args, key, None) for key in ("vi_dirs", "ir_dirs", "output_dirs")]
    if any(singular):
        if not all(singular) or any(plural):
            raise ValueError(
                "Provide either one complete directory triple or three directory lists"
            )
        args.vi_dirs, args.ir_dirs, args.output_dirs = ([Path(value)] for value in singular)
    has_multi_dir_args = any(plural) or any(singular)
    if has_file_args and not has_multi_dir_args:
        if args.vi_path and args.ir_path:
            return "single"
    elif has_multi_dir_args and not has_file_args:
        if args.vi_dirs and args.ir_dirs and args.output_dirs:
            n_vi = len(args.vi_dirs)
            n_ir = len(args.ir_dirs)
            n_out = len(args.output_dirs)
            if not (n_vi == n_ir == n_out):
                raise ValueError(
                    f"all directory lists must have the same length, got "
                    f"vi_dirs={n_vi}, ir_dirs={n_ir}, output_dirs={n_out}"
                )
            for vi_dir in args.vi_dirs:
                if not Path(vi_dir).is_dir():
                    raise ValueError(f"visible directory is invalid: {vi_dir}")
            for ir_dir in args.ir_dirs:
                if not Path(ir_dir).is_dir():
                    raise ValueError(f"infrared directory is invalid: {ir_dir}")
            for output_dir in args.output_dirs:
                out_path = Path(output_dir)
                if out_path.exists() and not out_path.is_dir():
                    raise ValueError(f"output directory is invalid: {output_dir}")
            return "directory" if any(singular) else "multi_directory"
    raise ValueError(
        "provide exactly one complete input mode: --vi_path/--ir_path or "
        "--vi_dirs/--ir_dirs/--output_dirs"
    )


def pad_to_multiple(tensor: torch.Tensor, multiple: int) -> tuple:
    """Pad to multiple, return (padded_tensor, original_h, original_w)."""
    _, h, w = tensor.shape
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    pad_h = new_h - h
    pad_w = new_w - w
    if pad_h > 0 or pad_w > 0:
        tensor = torch.nn.functional.pad(
            tensor, (0, pad_w, 0, pad_h), mode="reflect" if h > pad_h and w > pad_w else "replicate"
        )
    return tensor, h, w


def run_inference_pair(
    model: torch.nn.Module,
    vi_path: Path,
    ir_path: Path,
    output_path: Path,
    device: torch.device,
) -> None:
    vi = T.to_tensor(Image.open(vi_path).convert("RGB")).unsqueeze(0).to(device)
    ir = T.to_tensor(Image.open(ir_path).convert("L")).unsqueeze(0).to(device)

    if vi.shape[-2:] != ir.shape[-2:]:
        raise ValueError(f"Image sizes differ for {vi_path} and {ir_path}")
    if output_path.resolve() in (vi_path.resolve(), ir_path.resolve()):
        raise ValueError("Choose an output path distinct from both input paths")
    required_multiple = model.required_input_multiple
    vi_padded, height, width = pad_to_multiple(vi.squeeze(0), required_multiple)
    ir_padded, _, _ = pad_to_multiple(ir.squeeze(0), required_multiple)
    vi = vi_padded.unsqueeze(0)
    ir = ir_padded.unsqueeze(0)

    with torch.no_grad():
        output, _ = model(vi, ir)

    output = output[:, :, :height, :width].squeeze(0).clamp(0, 1)
    output_image = (output * 255).byte().permute(1, 2, 0).cpu().numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output_image).save(output_path)


def run_directory_inference(
    model: torch.nn.Module,
    pairs: list[InferencePair],
    output_dir: Path,
    device: torch.device,
    skipped: list[tuple[Path, str]],
) -> dict[str, int]:
    summary = {
        "discovered": len(pairs) + len(skipped),
        "succeeded": 0,
        "skipped": len(skipped),
        "failed": 0,
    }
    for relative_path, reason in skipped:
        print(f"[skipped] {relative_path}: {reason}")

    for pair in pairs:
        output_path = output_path_for_pair(output_dir, pair.vi_relative_path)
        try:
            run_inference_pair(model, pair.vi_path, pair.ir_path, output_path, device)
        except (OSError, RuntimeError, ValueError) as error:
            summary["failed"] += 1
            print(f"[failed] {pair.vi_relative_path}: {error}")
            continue
        summary["succeeded"] += 1
        print(f"[saved] {output_path}")

    print(
        "Summary: "
        f"discovered={summary['discovered']}, "
        f"succeeded={summary['succeeded']}, "
        f"skipped={summary['skipped']}, "
        f"failed={summary['failed']}"
    )
    return summary


def load_model(model_path: Path, config_path: Path | None, device: torch.device):
    config = DEFAULT_CONFIG.copy()
    if config_path:
        overrides = load_yaml_config(config_path)
        if overrides is None:
            raise FileNotFoundError(config_path)
        config = merge_dicts(config, overrides)
    model = build_model(SimpleNamespace(**config), device)
    weights = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("model", weights))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Fuse aligned visible and infrared images.")
    parser.add_argument(
        "--model_path", type=Path, required=True, help="Student weights or training checkpoint"
    )
    parser.add_argument("--config", type=Path, help="Use the architecture from a training YAML")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--vi_path", type=Path)
    parser.add_argument("--ir_path", type=Path)
    parser.add_argument("--output_path", type=Path, default=Path("outputs/fused.png"))
    parser.add_argument("--vi_dir", type=Path)
    parser.add_argument("--ir_dir", type=Path)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--vi_dirs", type=Path, nargs="+")
    parser.add_argument("--ir_dirs", type=Path, nargs="+")
    parser.add_argument("--output_dirs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        mode = validate_input_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    device = torch.device(args.device)
    model = load_model(args.model_path, args.config, device)
    if mode == "single":
        run_inference_pair(model, args.vi_path, args.ir_path, args.output_path, device)
        print(f"Saved {args.output_path}")
        return
    failed = False
    for vi_dir, ir_dir, output_dir in zip(args.vi_dirs, args.ir_dirs, args.output_dirs):
        pairs, skipped = collect_directory_pairs(vi_dir, ir_dir)
        summary = run_directory_inference(model, pairs, output_dir, device, skipped)
        failed |= summary["failed"] > 0 or not summary["succeeded"]
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
