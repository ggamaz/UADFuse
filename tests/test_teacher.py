"""Teacher supervision, checkpoint initialization and reference selection."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from uadfuse.teacher.artifacts import rank_teacher_candidates, select_reference
from uadfuse.teacher.checkpoints import (
    filter_state_dict_for_model,
    normalize_pretrained_checkpoint_keys,
)
from uadfuse.teacher.models.fusion_loss import FusionLoss


def test_fusion_supervision_preserves_visible_color_and_infrared_edges():
    vi = torch.zeros(1, 3, 8, 8)
    vi[:, 0] = 0.5
    ir = torch.zeros_like(vi)
    ir[:, :, :, 4:] = 1
    pred = torch.zeros_like(vi, requires_grad=True)
    total, terms = FusionLoss()(pred, vi, ir)
    assert terms["fusion_chroma"] > 0
    assert terms["fusion_grad"] > 0
    assert terms["fusion_intensity"] > 0.5
    total.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0


def test_lora_training_uses_fusion_supervision():
    cfg = yaml.safe_load(Path("configs/teacher_lora.yaml").read_text())["model"]["training"]
    assert cfg["diffusion_loss_weight"] == cfg["pixel_lambda"]["total_weight"] == 0
    assert cfg["fusion_loss"]["enabled"] and cfg["fusion_loss"]["total_weight"] > 0


def test_teacher_warm_start_loads_only_compatible_base_weights():
    weights = {
        "vlm.q.base_layer.weight": torch.ones(2, 2),
        "vlm.q.lora_A.default.weight": torch.ones(1, 2),
        "dit.weight": torch.ones(3),
        "connector.weight": torch.ones(1),
    }
    target = {"vlm.q.weight": torch.zeros(2, 2), "dit.weight": torch.zeros(2)}
    normalized, skipped = normalize_pretrained_checkpoint_keys(weights)
    compatible, missing, mismatched = filter_state_dict_for_model(normalized, target)
    assert skipped == {"adapter": 1}
    assert set(compatible) == {"vlm.q.weight"}
    torch.testing.assert_close(compatible["vlm.q.weight"], weights["vlm.q.base_layer.weight"])
    assert missing == ["connector.weight"]
    assert mismatched == [("dit.weight", (3,), (2,))]


def test_quality_ranking_uses_metric_direction_and_ignores_scale():
    # The third seed wins on NIQE. The second wins both fidelity metrics.
    candidates = [
        {"seed_index": i, "metrics": {"NIQE": noise, "Qy": quality, "Qabf": edges}}
        for i, (noise, quality, edges) in enumerate([(99, 0.1, 0.2), (90, 0.9, 0.8), (1, 0.6, 0.5)])
    ]
    ranked = rank_teacher_candidates(candidates, ("NIQE", "Qy", "Qabf"))
    assert [row["seed_index"] for row in ranked] == [1, 2, 0]
    assert ranked[0]["selection_score"] == pytest.approx((0.5 + 1 + 1) / 3)


def test_medoid_selects_an_actual_candidate_without_clean_targets():
    stack = np.stack([np.full((8, 8, 3), x, dtype=np.float32) for x in (0, 0.2, 1)])
    reference, info = select_reference(stack, "medoid")
    assert info["selected_seed_index"] == 1
    np.testing.assert_array_equal(reference, stack[1])
