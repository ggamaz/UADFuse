import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionLoss(nn.Module):
    """Classical VI/IR fusion loss for image restoration fine-tuning.

    Inputs are expected in image space. The module accepts either [-1, 1] or
    [0, 1] tensors and internally compares normalized [0, 1] values.
    """

    def __init__(
        self,
        intensity_weight=1.0,
        grad_weight=5.0,
        chroma_weight=1.0,
        eps=1e-6,
    ):
        super().__init__()
        self.intensity_weight = float(intensity_weight)
        self.grad_weight = float(grad_weight)
        self.chroma_weight = float(chroma_weight)
        self.eps = float(eps)

        rgb_to_y = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32)
        self.register_buffer("rgb_to_y", rgb_to_y.view(1, 3, 1, 1), persistent=False)

    def forward(self, pred, clean_vi, clean_ir):
        pred = self._to_unit(pred.float())
        clean_vi = self._to_unit(clean_vi.float())
        clean_ir = self._to_unit(clean_ir.float())

        pred_y = self._luma(pred)
        vi_y = self._luma(clean_vi)
        ir_y = self._luma(clean_ir)

        intensity_target = torch.maximum(vi_y, ir_y)
        intensity_loss = F.l1_loss(pred_y, intensity_target)

        pred_grad = self._gradient_magnitude(pred_y)
        vi_grad = self._gradient_magnitude(vi_y)
        ir_grad = self._gradient_magnitude(ir_y)
        grad_target = torch.maximum(vi_grad, ir_grad)
        grad_loss = F.l1_loss(pred_grad, grad_target)

        pred_chroma = pred - pred_y
        vi_chroma = clean_vi - vi_y
        chroma_loss = F.l1_loss(pred_chroma, vi_chroma)

        total = (
            self.intensity_weight * intensity_loss
            + self.grad_weight * grad_loss
            + self.chroma_weight * chroma_loss
        )
        logs = {
            "fusion_intensity": intensity_loss.detach(),
            "fusion_grad": grad_loss.detach(),
            "fusion_chroma": chroma_loss.detach(),
            "fusion_total": total.detach(),
        }
        return total, logs

    def _to_unit(self, x):
        if x.detach().amin() < -self.eps:
            return (x + 1.0) / 2.0
        return x.clamp(0.0, 1.0)

    def _luma(self, x):
        weights = self.rgb_to_y.to(device=x.device, dtype=x.dtype)
        return (x * weights).sum(dim=1, keepdim=True)

    @staticmethod
    def _gradient_magnitude(x):
        grad_x = F.pad(x[:, :, :, 1:] - x[:, :, :, :-1], (0, 1, 0, 0))
        grad_y = F.pad(x[:, :, 1:, :] - x[:, :, :-1, :], (0, 0, 0, 1))
        return grad_x.abs() + grad_y.abs()
