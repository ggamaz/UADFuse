"""From disagreement across teacher samples to the student's training gradients."""

import numpy as np
import pytest
import torch

from uadfuse.student.losses import CombinedLoss
from uadfuse.teacher.artifacts import confidence_maps


def test_disagreement_reduces_confidence_most_at_unstable_edges():
    samples = np.zeros((4, 32, 32, 3), dtype=np.float32)
    samples[0, 8:24, 8:24] = 1
    uncertainty, confidence = confidence_maps(samples, samples[0], sigma=0)
    # The boundary differs in color and gradient, the center only in color.
    assert confidence[8, 16] < confidence[16, 16] < confidence[0, 0] == 1
    np.testing.assert_allclose(uncertainty + confidence, 1)
    _, color_only = confidence_maps(samples, samples[0], beta=0, sigma=0)
    assert color_only[8, 16] == color_only[16, 16] == 0


def test_identical_samples_are_reliable_but_one_draw_is_insufficient():
    samples = np.zeros((2, 8, 8, 3), dtype=np.float32)
    uncertainty, confidence = confidence_maps(samples, samples[0])
    np.testing.assert_allclose(uncertainty, 0)
    np.testing.assert_allclose(confidence, 1)
    with pytest.raises(ValueError, match="two"):
        confidence_maps(samples[:1], samples[0])


def test_pixel_confidence_routes_gradients_between_teacher_and_sources():
    # A dark teacher and bright IR target demand opposite intensity updates.
    pred = torch.full((1, 3, 4, 4), 0.5, requires_grad=True)
    reference = torch.zeros_like(pred)
    vi = torch.zeros_like(pred)
    ir = torch.ones_like(pred[:, :1])
    confidence = torch.tensor([1.0, 0.75, 0.25, 0.0]).expand_as(ir)
    # Equal intensity weights put the change in gradient direction at C = 0.5.
    loss = CombinedLoss(teacher_weight=1, w_edge=0, w_color=0)
    loss(pred, reference, vi, ir, confidence)["total"].backward()
    # Gradient descent darkens reliable pixels and brightens uncertain ones.
    gradient = pred.grad.mean(dim=(0, 1, 2))
    assert gradient[0] > gradient[1] > 0 > gradient[2] > gradient[3]


def test_distillation_matches_reference_and_source_ablations():
    pred, reference, vi = torch.rand(3, 1, 3, 8, 8)
    ir = torch.rand(1, 1, 8, 8)
    inputs = (pred, reference, vi, ir)
    # Chroma has its own target, so compare only the grayscale mixture.
    teacher = CombinedLoss(distill_mode="reference_only", w_color=0)(pred, reference)["total"]
    source = CombinedLoss(distill_mode="source_only", w_color=0)(pred, None, vi, ir)["total"]
    guided = CombinedLoss(w_color=0)
    torch.testing.assert_close(guided(*inputs, torch.ones_like(ir))["total"], teacher)
    torch.testing.assert_close(guided(*inputs, torch.zeros_like(ir))["total"], source)
    uniform = CombinedLoss(distill_mode="uniform", uniform_u=0.3, w_color=0)
    torch.testing.assert_close(uniform(*inputs)["total"], 0.3 * teacher + 0.7 * source)


@pytest.mark.parametrize("weight", [-0.01, 1.01])
def test_uniform_confidence_must_be_a_probability(weight):
    with pytest.raises(ValueError, match="uniform_u"):
        CombinedLoss(distill_mode="uniform", uniform_u=weight)
