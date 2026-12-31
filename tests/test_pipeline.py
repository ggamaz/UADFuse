"""Offline sampling through student deployment, on CPU without pretrained weights."""

import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from uadfuse import manifest
from uadfuse.student import infer, train
from uadfuse.teacher.infer import bucket_pairs, generate
from uadfuse.teacher.postprocess import process_row


class TinySampler:
    """Replace only the diffusion model with a reproducible noisy blend."""

    device = dit_device = torch.device("cpu")
    dtype = torch.float32

    def generate(self, pixel_values_src, generator, **kwargs):
        blend = torch.stack([(vi + ir) / 2 for vi, ir in pixel_values_src])
        assert blend.size(-1) % 16 == blend.size(-2) % 16 == 0
        return (blend + torch.randn(blend.shape, generator=generator) * 0.1).clamp(-1, 1)


def run_cli(monkeypatch, module, **options):
    argv = [module.__name__]
    for key, value in options.items():
        argv.extend([f"--{key}", str(value)])
    monkeypatch.setattr(sys, "argv", argv)
    module.main()


def create_pair(tmp_path):
    # Odd dimensions exercise padding and restoration. MS-SSIM needs both sides > 160.
    rng = np.random.default_rng(42)
    vi, ir = tmp_path / "vi", tmp_path / "ir"
    for folder, name in [(vi, "frame.jpg"), (ir, "frame.png")]:
        (folder / "scene").mkdir(parents=True)
        pixels = rng.integers(0, 256, (165, 177, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / "scene" / name)
    return vi, ir


def test_distill_resume_and_infer_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    vi, ir = create_pair(tmp_path)
    row = manifest.make_records({"input_vi": vi, "input_ir": ir})[0]
    assert row["id"] == "scene/frame"

    buckets = list(bucket_pairs([row], max_side=65))
    generate(TinySampler(), buckets, tmp_path, steps=1, seeds=4, seed=7, batch_size=1)
    row = process_row(row, tmp_path, seeds=4, score_source="input")
    info = json.loads((tmp_path / "teacher_processed/selection/scene/frame.json").read_text())
    best = info["candidates"][0]
    assert best["selection_metrics"] == ["Qabf", "Qy", "MS_SSIM"]
    assert info["selected_seed_index"] == best["seed_index"]
    chosen = tmp_path / f"teacher_raw/both_seed{best['seed_index']:03d}/scene/frame.png"
    with Image.open(row["reference_fusion"]) as reference, Image.open(chosen) as sample:
        np.testing.assert_array_equal(np.asarray(reference), np.asarray(sample))
    with Image.open(row["confidence_map"]) as confidence:
        assert confidence.size == (177, 165)
        assert np.ptp(np.asarray(confidence)) > 0

    data, run = tmp_path / "train.json", tmp_path / "run"
    manifest.write_records(data, [row])
    args = dict(config="configs/student_smoke.yaml", train_json=data, save_path=run)
    run_cli(monkeypatch, train, **args)
    ckpt = run / "checkpoint_last.pth"
    assert torch.load(ckpt, map_location="cpu", weights_only=True)["iter"] == 2
    run_cli(monkeypatch, train, **args, resume=ckpt, num_iter=3)
    assert torch.load(ckpt, map_location="cpu", weights_only=True)["iter"] == 3

    # A full checkpoint and standalone student weights must give the same RGB image.
    single, batch = tmp_path / "single.png", tmp_path / "batch"
    common = dict(config=run / "effective_config.yaml", device="cpu")
    paths = dict(vi_path=row["input_vi"], ir_path=row["input_ir"], output_path=single)
    dirs = dict(vi_dirs=vi, ir_dirs=ir, output_dirs=batch)
    run_cli(monkeypatch, infer, **common, model_path=ckpt, **paths)
    run_cli(monkeypatch, infer, **common, model_path=run / "last.pth", **dirs)
    with Image.open(single) as a, Image.open(batch / "scene/frame.png") as b:
        assert a.mode == b.mode == "RGB" and a.size == b.size == (177, 165)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize(
    "args",
    [
        dict(vi_path="vi.png"),
        dict(vi_dir="vi", output_dir="out"),
        dict(vi_path="vi.png", ir_path="ir.png", vi_dir="vi", ir_dir="ir", output_dir="out"),
    ],
)
def test_inference_rejects_incomplete_or_mixed_inputs(monkeypatch, args):
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, infer, model_path="student.pth", **args)
    assert exc.value.code == 2
