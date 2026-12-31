"""Index aligned pairs for teacher sampling, teacher training or student training."""

import argparse
import json
import os
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_PROMPT = "Restore and merge the two inputs into a clear image."


def relative_path(path: Path) -> str:
    """Store image paths relative to the project working directory."""
    return Path(os.path.relpath(path)).as_posix()


def index_directory(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    images = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            key = path.relative_to(folder).with_suffix("").as_posix()
            if key in images:
                raise ValueError(f"Duplicate image stem {key} under {folder}")
            images[key] = path
    if not images:
        raise ValueError(f"No images in {folder}")
    return images


def image_size(path):
    with Image.open(path) as image:
        return image.size


def make_records(folders: dict[str, Path], prompt: str = DEFAULT_PROMPT) -> list[dict]:
    indexes = {field: index_directory(path) for field, path in folders.items()}
    keys = indexes["input_vi"].keys()
    for field, index in indexes.items():
        diff = keys ^ index.keys()
        if diff:
            raise ValueError(f"Unpaired files in input_vi and {field}: {sorted(diff)[:5]}")
    records = []
    for key in keys:
        paths = {field: index[key] for field, index in indexes.items()}
        sizes = {field: image_size(path) for field, path in paths.items()}
        if len(set(sizes.values())) != 1:
            raise ValueError(f"Image sizes differ for {key}: {sizes}")
        records.append(
            {
                "id": key,
                **{k: relative_path(v) for k, v in paths.items()},
                "instruction_fusion": prompt,
            }
        )
    return records


def read_records(manifest: Path) -> list[dict]:
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = rows.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a non-empty list of pairs in {manifest}")
    ids = set()
    for row in rows:
        for field, legacy in [("input_vi", "input_v_image"), ("input_ir", "input_ir_image")]:
            if field not in row and legacy in row:
                row[field] = row[legacy]
            if not row.get(field):
                raise ValueError(f"Missing field {field} in {manifest}")
        key = Path(row.get("id", Path(row["input_vi"]).stem))
        if key.is_absolute() or ".." in key.parts or not key.name or key in ids:
            raise ValueError(f"Unsafe or duplicate sample id {key} in {manifest}")
        row["id"] = key.as_posix()
        ids.add(key)
    return rows


def write_records(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vi", type=Path, required=True)
    parser.add_argument("--ir", type=Path, required=True)
    parser.add_argument(
        "--targets",
        type=Path,
        nargs=2,
        metavar=("VI", "IR"),
        help="Clean targets. Repeat one folder for a common restoration target.",
    )
    parser.add_argument(
        "--enhanced",
        type=Path,
        nargs=2,
        metavar=("VI", "IR"),
        help="Enhanced sources for the student loss",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    folders = {"input_vi": args.vi, "input_ir": args.ir}
    for prefix, paths in (("target", args.targets), ("enhanced", args.enhanced)):
        if paths:
            folders[f"{prefix}_vi"], folders[f"{prefix}_ir"] = paths
    rows = make_records(folders, args.prompt)
    write_records(args.output, rows)
    print(f"Wrote {len(rows)} pairs to {args.output}")


if __name__ == "__main__":
    main()
