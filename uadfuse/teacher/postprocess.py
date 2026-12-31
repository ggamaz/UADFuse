"""Turn multi-seed teacher predictions into a student training manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from uadfuse.manifest import image_size, read_records, relative_path, write_records

from .artifacts import (
    SELECTION_METRIC_NAMES,
    _load_rgb_float,
    _save_gray_float,
    _save_rgb_float,
    confidence_maps,
    select_reference,
)


def process_row(
    row,
    root,
    seeds=4,
    reference="best_score",
    score_source="target",
    metrics=SELECTION_METRIC_NAMES,
    reliability="self_consistency",
    device="cpu",
    beta=0.5,
    sigma=1.0,
):
    key = row["id"]
    filename = key + ".png"
    paths = [root / "teacher_raw" / f"both_seed{i:03d}" / filename for i in range(seeds)]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(next(path for path in paths if not path.is_file()))
    stack = np.stack([_load_rgb_float(path) for path in paths])
    size = stack.shape[2], stack.shape[1]
    if any(image_size(row[field]) != size for field in ("input_vi", "input_ir")):
        raise ValueError(f"Unaligned predictions for {key}")
    sources = None
    if reference == "best_score" or reliability == "source_consistency":
        fields = [f"{score_source}_vi", f"{score_source}_ir"]
        if not all(row.get(field) for field in fields):
            raise ValueError(
                f"{key} needs {fields}. Set --score-source input to use the original inputs."
            )
        sources = [_load_rgb_float(row[field]) for field in fields]
        if any(image.shape != stack[0].shape for image in sources):
            raise ValueError(f"Unaligned reference images for {key}")
    target, info = select_reference(stack, reference, sources, metrics, device)
    uncertainty, confidence = confidence_maps(
        stack, target, sources if reliability == "source_consistency" else None, beta, sigma
    )
    out = root / "teacher_processed"
    ref_path = out / "fusion_ref" / filename
    confidence_path = out / "reliability" / filename
    _save_rgb_float(ref_path, target)
    _save_gray_float(confidence_path, confidence)
    _save_gray_float(out / "uncertainty" / filename, uncertainty)
    diagnostic = out / "selection" / (key + ".json")
    diagnostic.parent.mkdir(exist_ok=True, parents=True)
    diagnostic.write_text(
        json.dumps(
            {"reference": reference, "seeds": seeds, "score_source": score_source, **(info or {})},
            indent=2,
        )
        + "\n"
    )
    return {
        **row,
        "reference_fusion": relative_path(ref_path),
        "confidence_map": relative_path(confidence_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("outputs/teacher"))
    parser.add_argument("--output", type=Path, default=Path("data/train.json"))
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument(
        "--reference", choices=("mean", "medoid", "best_score"), default="best_score"
    )
    parser.add_argument("--score-source", choices=("target", "input", "enhanced"), default="target")
    parser.add_argument(
        "--reliability",
        choices=("self_consistency", "source_consistency"),
        default="self_consistency",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=SELECTION_METRIC_NAMES,
        choices=["Qabf", "Qy", "Qcb", "SSIM", "MS_SSIM", "VIFF", "NMI", "MUSIQ", "NIQE", "BRISQUE"],
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--sigma", type=float, default=1.0)
    args = parser.parse_args()
    if args.seeds < 2 or args.beta < 0 or args.sigma < 0:
        parser.error("Use at least two seeds and nonnegative beta and sigma")
    if args.manifest.resolve() == args.output.resolve():
        parser.error("Choose an output manifest different from the input manifest")
    rows = read_records(args.manifest)
    results = [
        process_row(
            row,
            args.root,
            args.seeds,
            args.reference,
            args.score_source,
            tuple(args.metrics),
            args.reliability,
            args.device,
            args.beta,
            args.sigma,
        )
        for row in tqdm(rows, desc="Processing teacher predictions")
    ]
    write_records(args.output, results)
    print(f"Wrote {len(results)} records to {args.output}")


if __name__ == "__main__":
    main()
