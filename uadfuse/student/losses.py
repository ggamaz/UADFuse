"""Loss functions for multi-modal restoration with teacher distillation.

Loss formula (distill_mode dependent)
--------------------------------------

    L = teacher_weight * confidence * L_ref
      + (1 - confidence) * L_source
      + w_color * L_color

where ``confidence`` ∈ [0,1] encodes per-pixel teacher trust, and
L_ref / L_source are **grayscale-only** (intensity + structure).
Colour is handled independently by L_color, which picks its target
based on what references are available.

============================  ============================================
distill_mode                  confidence map    colour target
============================  ============================================
``'uncertainty_guided'``      U-map (teacher)   T_ref
``'reference_only'``          ≡ 1               T_ref
``'source_only'``             ≡ 0               VI
``'uniform'``                 ≡ u_mode          T_ref
============================  ============================================

Component details
-----------------
* L_ref    = Charbonnier(gray(pred), gray(T_ref))
* L_source = w_char * intensity_loss  +  w_edge * edge_loss
* L_color  = |chroma(pred) - chroma(colour_target)|
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_DISTILL_MODES = (
    "uncertainty_guided",
    "reference_only",
    "source_only",
    "uniform",
)


def _resize_guidance_map(
    guidance: torch.Tensor | None,
    target: torch.Tensor,
    fill_value: float,
) -> torch.Tensor:
    """Return a [B,1,H,W] guidance map aligned to *target*."""
    if guidance is None:
        return target.new_full(
            (target.size(0), 1, target.size(-2), target.size(-1)),
            float(fill_value),
        )
    guidance = guidance.to(device=target.device, dtype=target.dtype)
    if guidance.ndim == 3:
        guidance = guidance.unsqueeze(1)
    if guidance.ndim != 4:
        raise ValueError(f"guidance maps must be [B,1,H,W] or [B,H,W], got {tuple(guidance.shape)}")
    if guidance.size(1) != 1:
        guidance = guidance.mean(dim=1, keepdim=True)
    if guidance.shape[-2:] != target.shape[-2:]:
        guidance = F.interpolate(
            guidance,
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    return torch.nan_to_num(
        guidance,
        nan=float(fill_value),
        posinf=1.0,
        neginf=0.0,
    ).clamp(0.0, 1.0)


def _metric_tensor(x: torch.Tensor) -> torch.Tensor:
    """Detach a scalar so callers control host-device synchronisation."""
    return x.detach()


class CombinedLoss(nn.Module):
    """Teacher-distillation loss governed by ``distill_mode``.

    Parameters
    ----------
    teacher_weight: scales L_ref to balance the multi-component L_source.
    w_char:  Charbonnier (intensity) weight inside L_source.
    w_edge:  Sobel edge weight inside L_source.
    w_color: chroma-preservation weight (applied outside the confidence
             mixing — colour is an orthogonal signal).
    uniform_u: fixed teacher confidence used by ``u_mode='uniform'``.
    u_mode: ``uniform`` | ``texture`` | ``inverse_confidence`` | ``random``.
    distill_mode: ``'uncertainty_guided'`` | ``'reference_only'``
                  | ``'source_only'`` | ``'uniform'``.
    """

    def __init__(
        self,
        teacher_weight: float = 4.0,
        w_char: float = 1.0,
        w_edge: float = 0.3,
        w_color: float = 0.1,
        distill_mode: str = "uncertainty_guided",
        uniform_u: float = 0.5,
        u_mode: str = "uniform",
    ):
        super().__init__()
        self.teacher_weight = float(teacher_weight)
        self.w_char = float(w_char)
        self.w_edge = float(w_edge)
        self.w_color = float(w_color)
        self.uniform_u = float(uniform_u)
        if not math.isfinite(self.uniform_u) or not 0.0 <= self.uniform_u <= 1.0:
            raise ValueError(f"uniform_u must be finite and in [0, 1], got {uniform_u!r}")
        if u_mode not in {"uniform", "texture", "inverse_confidence", "random"}:
            raise ValueError(
                "u_mode must be one of uniform, texture, inverse_confidence, random, "
                f"got {u_mode!r}"
            )
        self.u_mode = u_mode

        if distill_mode not in _DISTILL_MODES:
            raise ValueError(
                f"distill_mode must be one of {', '.join(_DISTILL_MODES)}, got '{distill_mode}'"
            )
        self.distill_mode = distill_mode

        # BT.601 grayscale kernel  [1, 3, 1, 1]
        rgb_to_gray_k = torch.tensor(
            [0.299, 0.587, 0.114],
            dtype=torch.float32,
        ).view(1, 3, 1, 1)
        self.register_buffer("rgb_to_gray_k", rgb_to_gray_k)
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    # ------------------------------------------------------------------
    #  Utility
    # ------------------------------------------------------------------

    def _to_gray(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.rgb_to_gray_k).sum(dim=1, keepdim=True)

    def _chroma(self, x: torch.Tensor) -> torch.Tensor:
        gray = self._to_gray(x).repeat(1, x.size(1), 1, 1)
        return x - gray

    def _sobel_edges(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(
            x,
            self.sobel_x.repeat(x.size(1), 1, 1, 1),
            padding=1,
            groups=x.size(1),
        )
        gy = F.conv2d(
            x,
            self.sobel_y.repeat(x.size(1), 1, 1, 1),
            padding=1,
            groups=x.size(1),
        )
        return torch.sqrt(gx**2 + gy**2 + 1e-6)

    def _charbonnier_map(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        eps: float = 1e-3,
    ) -> torch.Tensor:
        return (torch.sqrt((pred - target).pow(2) + eps**2) - eps).mean(
            dim=1,
            keepdim=True,
        )

    @staticmethod
    def _fusion_target(
        vi_feat: torch.Tensor,
        ir_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Element-wise max of VI and IR features (equal weighting)."""
        return torch.maximum(vi_feat, ir_feat)

    # ------------------------------------------------------------------
    #  L_source  — grayscale only (intensity + structure, no colour)
    # ------------------------------------------------------------------

    def _l_source_gray_components(
        self,
        pred: torch.Tensor,
        source_vi: torch.Tensor | None,
        source_ir: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (intensity_map, edge_map), each [B,1,H,W]."""
        if source_vi is None or source_ir is None:
            z = pred.new_zeros(pred.size(0), 1, pred.size(-2), pred.size(-1))
            return z, z

        target_intensity = self._fusion_target(
            self._to_gray(source_vi),
            source_ir.float().clamp(0.0, 1.0),
        )
        target_edge = self._fusion_target(
            self._sobel_edges(self._to_gray(source_vi)),
            self._sobel_edges(source_ir.float().clamp(0.0, 1.0)),
        )

        pred_y = self._to_gray(pred)

        intensity_map = self._charbonnier_map(pred_y, target_intensity)
        edge_map = (self._sobel_edges(pred_y) - target_edge).abs()
        return intensity_map, edge_map

    def _l_source_gray_map(
        self,
        pred: torch.Tensor,
        source_vi: torch.Tensor | None,
        source_ir: torch.Tensor | None,
    ) -> torch.Tensor:
        """Per-pixel grayscale source-anchor loss (no colour)."""
        intensity, edge = self._l_source_gray_components(
            pred,
            source_vi,
            source_ir,
        )
        return self.w_char * intensity + self.w_edge * edge

    # ------------------------------------------------------------------
    #  L_color  — independent of confidence; target depends on mode
    # ------------------------------------------------------------------

    def _l_color_map(
        self,
        pred: torch.Tensor,
        reference_fusion: torch.Tensor,
        source_vi: torch.Tensor | None,
    ) -> torch.Tensor:
        """Per-pixel chroma-preservation loss.

        Colour target is chosen based on ``distill_mode``:
        * reference_only          → T_ref
        * source_only             → VI
        * uncertainty_guided / uniform → T_ref (current implementation)
        """
        pred_chroma = self._chroma(pred)

        if self.distill_mode == "reference_only":
            return (
                (pred_chroma - self._chroma(reference_fusion))
                .abs()
                .mean(
                    dim=1,
                    keepdim=True,
                )
            )

        if self.distill_mode == "source_only":
            if source_vi is None:
                return pred.new_zeros(
                    pred.size(0),
                    1,
                    pred.size(-2),
                    pred.size(-1),
                )
            return (
                (pred_chroma - self._chroma(source_vi))
                .abs()
                .mean(
                    dim=1,
                    keepdim=True,
                )
            )

        # uncertainty_guided / uniform currently use teacher colour.
        target_chroma = self._chroma(reference_fusion)

        return (pred_chroma - target_chroma).abs().mean(dim=1, keepdim=True)

    # ------------------------------------------------------------------
    #  Teacher confidence map  (distill_mode → confidence)
    # ------------------------------------------------------------------

    def _confidence_map(
        self,
        pred: torch.Tensor,
        teacher_confidence: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return the per-pixel teacher-confidence map ∈ [0,1]."""
        if self.distill_mode == "reference_only":
            return pred.new_ones(pred.size(0), 1, pred.size(-2), pred.size(-1))

        if self.distill_mode == "source_only":
            return pred.new_zeros(pred.size(0), 1, pred.size(-2), pred.size(-1))

        if self.distill_mode == "uniform" and self.u_mode == "uniform":
            return pred.new_full(
                (pred.size(0), 1, pred.size(-2), pred.size(-1)),
                self.uniform_u,
            )

        if self.distill_mode == "uniform" and self.u_mode in {
            "texture",
            "inverse_confidence",
            "random",
        }:
            if teacher_confidence is None:
                raise ValueError(f"u_map is required when u_mode='{self.u_mode}'")
            confidence = _resize_guidance_map(teacher_confidence, pred, 0.5)
            if self.u_mode == "inverse_confidence":
                confidence = 1.0 - confidence
            return confidence

        # ---- uncertainty_guided -----------------------------------------
        return _resize_guidance_map(teacher_confidence, pred, 1.0)

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def loss_maps(
        self,
        pred: torch.Tensor,
        reference_fusion: torch.Tensor,
        source_vi: torch.Tensor | None = None,
        source_ir: torch.Tensor | None = None,
        teacher_confidence: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Per-pixel decomposition of the total loss (for visualisation).

        Returns keys
        ------------
        confidence, l_ref_map, l_source_map, l_color_map,
        teacher_contrib, source_contrib, color_contrib, total_map.
        """
        confidence = self._confidence_map(pred, teacher_confidence)
        uncertainty = (1.0 - confidence).clamp(0.0, 1.0)

        # ---- grayscale losses -------------------------------------------
        l_ref_map = self._charbonnier_map(
            self._to_gray(pred),
            self._to_gray(reference_fusion),
        )

        if self.distill_mode == "reference_only":
            l_source_map = pred.new_zeros(
                pred.size(0),
                1,
                pred.size(-2),
                pred.size(-1),
            )
        else:
            l_source_map = self._l_source_gray_map(
                pred,
                source_vi,
                source_ir,
            )

        # ---- colour loss (independent of confidence) --------------------
        l_color_map = self._l_color_map(pred, reference_fusion, source_vi)

        # ---- mix --------------------------------------------------------
        teacher_contrib = self.teacher_weight * confidence * l_ref_map
        source_contrib = uncertainty * l_source_map
        color_contrib = self.w_color * l_color_map
        total_map = teacher_contrib + source_contrib + color_contrib

        return {
            "confidence": confidence,
            "uncertainty": uncertainty,
            "l_ref_map": l_ref_map,
            "l_source_map": l_source_map,
            "l_color_map": l_color_map,
            "teacher_contribution": teacher_contrib,
            "source_contribution": source_contrib,
            "color_contribution": color_contrib,
            "total_map": total_map,
        }

    def forward(
        self,
        pred: torch.Tensor,
        reference_fusion: torch.Tensor,
        source_vi: torch.Tensor | None = None,
        source_ir: torch.Tensor | None = None,
        teacher_confidence: torch.Tensor | None = None,
    ) -> dict:
        """Compute the scalar loss and per-term averages.

        Args:
            pred:               model output               [B, 3, H, W]
            reference_fusion:   teacher prior              [B, 3, H, W]
            source_vi:          visible source anchor      [B, 3, H, W]
            source_ir:          infrared source anchor     [B, 1, H, W]
            teacher_confidence: per-pixel teacher trust/U map [B, 1, H, W]
                                (used by uncertainty-guided mode or by
                                ``u_mode`` texture/inverse_confidence/random)

        Returns:
            dict with ``'total'`` (scalar loss) and per-term scalars.
        """
        # ---- source-only: no teacher needed -----------------------------
        if self.distill_mode == "source_only":
            if source_vi is None or source_ir is None:
                raise ValueError(
                    "source_vi and source_ir are required when distill_mode='source_only'"
                )
            intensity, edge = self._l_source_gray_components(
                pred,
                source_vi,
                source_ir,
            )
            l_source = self._l_source_gray_map(pred, source_vi, source_ir)
            l_color = self._l_color_map(pred, reference_fusion, source_vi)
            return {
                "total": (l_source + self.w_color * l_color).mean(),
                "intensity": _metric_tensor(intensity.mean()),
                "gradient": _metric_tensor(edge.mean()),
                "color": _metric_tensor(l_color.mean()),
            }

        # ---- teacher-based modes ----------------------------------------
        maps = self.loss_maps(
            pred=pred,
            reference_fusion=reference_fusion,
            source_vi=source_vi,
            source_ir=source_ir,
            teacher_confidence=teacher_confidence,
        )
        total = maps["total_map"].mean()

        result: dict = {"total": total}

        # Per-term averages for logging
        result["char"] = _metric_tensor(maps["l_ref_map"].mean())

        if self.distill_mode != "reference_only":
            result["source_anchor"] = _metric_tensor(maps["l_source_map"].mean())

        if self.w_color > 0.0:
            result["color"] = _metric_tensor(maps["l_color_map"].mean())

        return result
