"""Sample the teacher with one or more seeds for each aligned VI/IR pair."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

from uadfuse.manifest import DEFAULT_PROMPT, image_size, read_records


def work_size(size, max_side):
    width, height = size
    scale = min(1.0, max_side / max(size))
    return max(1, round(width * scale)), max(1, round(height * scale))


def bucket_pairs(rows, max_side):
    buckets = defaultdict(list)
    for row in rows:
        original = image_size(row["input_vi"])
        if original != image_size(row["input_ir"]):
            raise ValueError(f"Image sizes differ for {row['id']}")
        size = work_size(original, max_side)
        aligned = tuple((n + 15) // 16 * 16 for n in size)
        buckets[aligned].append((row, original, size))
    # Process large images first to expose memory pressure early.
    for width, height in sorted(buckets, key=lambda x: (x[0] * x[1], x[1], x[0]), reverse=True):
        yield (width, height), buckets[width, height]


def load_input(path, size, aligned):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32) / 255.0
    padded = np.pad(
        array, ((0, aligned[1] - size[1]), (0, aligned[0] - size[0]), (0, 0)), mode="symmetric"
    )
    return torch.from_numpy(padded).permute(2, 0, 1) * 2 - 1


def restore_size(tensor, size, original):
    image = tensor.float().cpu()[:, : size[1], : size[0]]
    if size != original:
        image = F.interpolate(
            image[None], size=original[::-1], mode="bicubic", align_corners=False
        )[0]
    rgb = (image * 127.5 + 127.5).clamp(0, 255).permute(1, 2, 0).byte().numpy()
    return Image.fromarray(rgb)


@torch.inference_mode()
def generate(model, buckets, output, steps, seeds, seed, batch_size):
    counter = 0
    with tqdm(total=sum(len(rows) for _, rows in buckets) * seeds, desc="Teacher samples") as bar:
        for aligned, rows in buckets:
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                prompts = [
                    "Image 1 is visible. Image 2 is infrared. "
                    + row.get("instruction_fusion", DEFAULT_PROMPT)
                    for row, _, _ in batch
                ]
                sources = [
                    [
                        load_input(row[k], size, aligned).to(model.device, dtype=model.dtype)
                        for k in ("input_vi", "input_ir")
                    ]
                    for row, _, size in batch
                ]
                for i in range(seeds):
                    # VAE sampling also uses the default torch RNG.
                    sample_seed = seed + counter * max(1000, seeds) + i
                    torch.manual_seed(sample_seed)
                    gen = torch.Generator(device=model.dit_device).manual_seed(sample_seed)
                    predictions = model.generate(
                        prompt=prompts,
                        pixel_values_src=sources,
                        num_inference_steps=steps,
                        generator=gen,
                        progress_bar=False,
                    )
                    if not torch.isfinite(predictions).all():
                        raise FloatingPointError(
                            f"Nonfinite teacher prediction for seed {sample_seed}"
                        )
                    for prediction, (row, original, size) in zip(predictions, batch, strict=True):
                        path = output / "teacher_raw" / f"both_seed{i:03d}" / f"{row['id']}.png"
                        path.parent.mkdir(exist_ok=True, parents=True)
                        restore_size(prediction, size, original).save(path)
                        bar.update()
                counter += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/teacher"))
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--opts", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if min(args.seeds, args.steps, args.max_side, args.batch_size) < 1:
        parser.error("seeds, steps, max-side and batch-size must be positive")
    if not args.ckpt.is_file():
        parser.error(f"Missing teacher weights: {args.ckpt}")
    buckets = list(bucket_pairs(read_records(args.manifest), args.max_side))
    from omegaconf import OmegaConf

    from .loading import load_teacher

    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.opts))
    model = load_teacher(config.model, args.ckpt, torch.device(args.device))
    generate(model, buckets, args.output, args.steps, args.seeds, args.seed, args.batch_size)


if __name__ == "__main__":
    main()
