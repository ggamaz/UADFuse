"""Single-pass student fusion and the training schedules shipped with UADFuse."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from uadfuse.student import infer, train
from uadfuse.student.config import DEFAULT_CONFIG, Config, load_yaml_config
from uadfuse.student.model import SemanticDualCrossAttention, build_model


@pytest.fixture
def student():
    config = load_yaml_config("configs/student_smoke.yaml")
    return build_model(SimpleNamespace(**config), device="cpu")


def test_student_fuses_both_modalities_and_normalizes_skip_weights(student):
    vi, ir = torch.rand(1, 3, 16, 24), torch.rand(1, 1, 16, 24)
    fused, info = student(vi, ir)
    assert fused.shape == vi.shape
    assert torch.isfinite(fused).all()

    weights = (info["skip_weights_vi"], info["skip_weights_ir"], info["skip_weights_none"])
    assert len(weights[0]) == len(student.semantic_skip_attentions) > 0
    for visible, infrared, neither in zip(*weights, strict=True):
        torch.testing.assert_close(visible + infrared + neither, torch.ones_like(visible))

    fused.square().mean().backward()
    for layer in (
        student.vi_embed,
        student.ir_embed,
        student.latent_fusion,
        student.semantic_skip_attentions,
        student.output_conv,
    ):
        gradients = [p.grad for p in layer.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
        assert any(grad.count_nonzero() for grad in gradients)


def test_skip_attention_can_ignore_both_modalities():
    attention = SemanticDualCrossAttention(channels=8, num_heads=1)
    decoder, vi, ir = torch.rand(3, 1, 8, 4, 4)
    with torch.no_grad():
        attention.selector[-1].bias.copy_(torch.tensor([-20.0, -20.0, 20.0]))
        attention.residual_scale.fill_(1)
        output, info = attention(decoder, vi, ir)
    assert torch.all(info["none_weight"] > 0.999)
    torch.testing.assert_close(output, decoder)


def test_student_requires_aligned_and_padded_pairs(student):
    vi = torch.rand(1, 3, 16, 17)
    with pytest.raises(ValueError, match="spatial sizes"):
        student(vi, torch.rand(1, 1, 16, 16))
    with pytest.raises(ValueError, match="divisible"):
        student(vi, torch.rand(1, 1, 16, 17))


@pytest.mark.parametrize("filename", ["student", "student_six_stages", "student_smoke"])
def test_progressive_stages_are_reachable(filename):
    path = f"configs/{filename}.yaml"
    cfg = Config(
        SimpleNamespace(**{**DEFAULT_CONFIG, **load_yaml_config(path), "config_source": path})
    )
    assert train._progressive_stage_for_iter(cfg, cfg.num_iter) == len(cfg.batch_size) - 1


def test_batch_inference_reports_bad_pairs_and_saves_valid_outputs(tmp_path, student):
    vi, ir, out = tmp_path / "vi", tmp_path / "ir", tmp_path / "out"
    vi.mkdir()
    ir.mkdir()
    for path in [vi / "broken.png", ir / "broken.png", vi / "unpaired.png"]:
        path.touch()
    for path in [vi / "valid.jpg", vi / "valid.png", ir / "valid.png"]:
        Image.new("L", (19, 17), color=128).save(path)

    pairs, skipped = infer.collect_directory_pairs(vi, ir)
    assert {reason for _, reason in skipped} == {
        "output path collision",
        "no matching infrared image",
    }
    summary = infer.run_directory_inference(student.eval(), pairs, out, "cpu", skipped)
    assert summary == {"discovered": 4, "succeeded": 1, "skipped": 2, "failed": 1}
    assert list(out.iterdir()) == [out / "valid.png"]
