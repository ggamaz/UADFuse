"""Late-fusion dual-encoder Restormer for degraded VI/IR fusion.

This module intentionally contains model code only.  It does not import or
modify the training loop, datasets, configuration parser, or loss functions.

The network keeps three-stage visible and infrared encoder pyramids fully
independent.  Their third downsample outputs interact directly at the fused
latent stage, after which three decoder stages retrieve information from the
two skip pyramids.  A deterministic low-frequency fusion is injected as a
gated feature prior; it is never added to the RGB output as a mandatory
residual base.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import DownSample, TransformerBlock, UpSample


def _to_tokens(x: torch.Tensor) -> torch.Tensor:
    """Convert BCHW features to B(HW)C tokens."""
    return x.flatten(2).transpose(1, 2).contiguous()


def _to_image(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Convert B(HW)C tokens back to BCHW features."""
    return x.transpose(1, 2).contiguous().view(x.size(0), -1, height, width)


class CrossMDTA(nn.Module):
    """Cross-modal transposed attention compatible with Restormer features.

    Query comes from ``query`` while key and value come from ``context``.
    Attention is computed across per-head channels, as in Restormer's MDTA,
    so its spatial cost remains linear in the number of pixels.
    """

    def __init__(self, channels: int, num_heads: int):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(
                f"channels must be divisible by num_heads, got {channels} and {num_heads}"
            )

        self.channels = channels
        self.num_heads = num_heads
        self.query_norm = nn.LayerNorm(channels)
        self.context_norm = nn.LayerNorm(channels)
        self.query = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.key_value = nn.Conv2d(
            channels,
            channels * 2,
            kernel_size=1,
            bias=False,
        )
        self.query_dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.key_value_dw = nn.Conv2d(
            channels * 2,
            channels * 2,
            kernel_size=3,
            padding=1,
            groups=channels * 2,
            bias=False,
        )
        self.temperature = nn.Parameter(torch.ones(1, num_heads, 1, 1))
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if query.shape != context.shape:
            raise ValueError(
                "query and context must have identical BCHW shapes, "
                f"got {tuple(query.shape)} and {tuple(context.shape)}"
            )

        batch, channels, height, width = query.shape
        query = _to_image(self.query_norm(_to_tokens(query)), height, width)
        context = _to_image(self.context_norm(_to_tokens(context)), height, width)

        q = self.query_dw(self.query(query))
        k, v = self.key_value_dw(self.key_value(context)).chunk(2, dim=1)

        head_channels = channels // self.num_heads
        q = q.view(batch, self.num_heads, head_channels, height * width)
        k = k.view(batch, self.num_heads, head_channels, height * width)
        v = v.view(batch, self.num_heads, head_channels, height * width)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attention = torch.matmul(q, k.transpose(-2, -1).contiguous())
        attention = torch.softmax(attention * self.temperature, dim=-1)
        out = torch.matmul(attention, v).reshape(batch, channels, height, width)
        return self.project_out(out)


class LatentFusion(nn.Module):
    """Wide cross-modal interaction with an adaptive modality bypass."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        expansion_factor: float,
        latent_fusion_channels: int | None = None,
        num_wide_fusion_blocks: int = 2,
        num_joint_blocks: int = 6,
    ):
        super().__init__()
        if isinstance(num_wide_fusion_blocks, bool) or not isinstance(num_wide_fusion_blocks, int):
            raise ValueError("num_wide_fusion_blocks must be a non-negative integer")
        if num_wide_fusion_blocks < 0:
            raise ValueError("num_wide_fusion_blocks must be non-negative")
        if isinstance(num_joint_blocks, bool) or not isinstance(num_joint_blocks, int):
            raise ValueError("num_joint_blocks must be a non-negative integer")
        if num_joint_blocks < 0:
            raise ValueError("num_joint_blocks must be non-negative")

        if latent_fusion_channels is None:
            target_channels = (3 * channels + 1) // 2
            fusion_channels = ((target_channels + num_heads - 1) // num_heads) * num_heads
        else:
            if isinstance(latent_fusion_channels, bool) or not isinstance(
                latent_fusion_channels, int
            ):
                raise ValueError("latent_fusion_channels must be a positive integer")
            fusion_channels = latent_fusion_channels
        if fusion_channels < channels:
            raise ValueError(
                "latent_fusion_channels must be at least the latent model width, "
                f"got {fusion_channels} < {channels}"
            )
        if fusion_channels % num_heads != 0:
            raise ValueError(
                "latent_fusion_channels must be divisible by num_heads, "
                f"got {fusion_channels} and {num_heads}"
            )

        self.channels = channels
        self.fusion_channels = fusion_channels

        self.vi_from_ir = CrossMDTA(channels, num_heads)
        self.ir_from_vi = CrossMDTA(channels, num_heads)
        self.wide_project_in = nn.Conv2d(
            channels * 3,
            fusion_channels,
            kernel_size=1,
            bias=False,
        )
        self.wide_blocks = nn.Sequential(
            *[
                TransformerBlock(fusion_channels, num_heads, expansion_factor)
                for _ in range(num_wide_fusion_blocks)
            ]
        )
        self.project_out = nn.Conv2d(
            fusion_channels,
            channels,
            kernel_size=1,
            bias=False,
        )

        gate_hidden = max(channels // 4, 8)
        self.modality_gate = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                gate_hidden,
                kernel_size=1,
                bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(gate_hidden, 2, kernel_size=1, bias=True),
        )
        self.vi_residual_projection = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=False,
        )
        self.ir_residual_projection = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=False,
        )
        nn.init.dirac_(self.vi_residual_projection.weight)
        nn.init.dirac_(self.ir_residual_projection.weight)
        nn.init.zeros_(self.modality_gate[-1].weight)
        nn.init.zeros_(self.modality_gate[-1].bias)

        self.joint_blocks = nn.Sequential(
            *[
                TransformerBlock(channels, num_heads, expansion_factor)
                for _ in range(num_joint_blocks)
            ]
        )

    def forward(
        self,
        vi_latent: torch.Tensor,
        ir_latent: torch.Tensor,
    ) -> torch.Tensor:
        vi_enhanced = vi_latent + self.vi_from_ir(vi_latent, ir_latent)
        ir_enhanced = ir_latent + self.ir_from_vi(ir_latent, vi_latent)

        joint_input = torch.cat(
            [vi_enhanced, ir_enhanced, (vi_enhanced - ir_enhanced).abs()],
            dim=1,
        )
        wide = self.wide_blocks(self.wide_project_in(joint_input))
        compressed = self.project_out(wide)

        modality_weights = torch.softmax(
            self.modality_gate(torch.cat([vi_enhanced, ir_enhanced], dim=1)),
            dim=1,
        )
        modality_residual = modality_weights[:, :1] * self.vi_residual_projection(
            vi_enhanced
        ) + modality_weights[:, 1:] * self.ir_residual_projection(ir_enhanced)
        return self.joint_blocks(compressed + modality_residual)


class SemanticDualCrossAttention(nn.Module):
    """Use decoder semantics to query and select VI/IR skip features."""

    def __init__(self, channels: int, num_heads: int):
        super().__init__()
        self.vi_cross_attention = CrossMDTA(channels, num_heads)
        self.ir_cross_attention = CrossMDTA(channels, num_heads)
        hidden = max(channels // 4, 8)
        self.selector = nn.Sequential(
            nn.Conv2d(
                channels * 3,
                hidden,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(hidden, 3, kernel_size=1, bias=True),
        )
        self.fuse = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=False,
        )
        self.residual_scale = nn.Parameter(torch.tensor(1e-3))
        nn.init.zeros_(self.selector[-1].weight)
        nn.init.zeros_(self.selector[-1].bias)

    @staticmethod
    def _validate_shapes(
        decoder: torch.Tensor,
        vi_skip: torch.Tensor,
        ir_skip: torch.Tensor,
    ) -> None:
        if decoder.shape != vi_skip.shape or decoder.shape != ir_skip.shape:
            raise ValueError(
                "decoder, vi_skip, and ir_skip must have identical BCHW shapes, "
                f"got {tuple(decoder.shape)}, {tuple(vi_skip.shape)}, "
                f"and {tuple(ir_skip.shape)}"
            )

    def forward(
        self,
        decoder: torch.Tensor,
        vi_skip: torch.Tensor,
        ir_skip: torch.Tensor,
        return_info: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        self._validate_shapes(decoder, vi_skip, ir_skip)
        vi_attended = self.vi_cross_attention(decoder, vi_skip)
        ir_attended = self.ir_cross_attention(decoder, ir_skip)
        weights = torch.softmax(
            self.selector(
                torch.cat(
                    [decoder, vi_attended, ir_attended],
                    dim=1,
                )
            ),
            dim=1,
        )
        retrieved = weights[:, :1] * vi_attended + weights[:, 1:2] * ir_attended
        output = decoder + self.residual_scale * self.fuse(retrieved)

        if not return_info:
            return output, None
        return output, {
            "vi_weight": weights[:, :1],
            "ir_weight": weights[:, 1:2],
            "none_weight": weights[:, 2:3],
        }


class ConservativeLowFrequencyFusion(nn.Module):
    """Deterministic low-frequency RGB prior for degraded VI/IR inputs."""

    def __init__(
        self,
        gaussian_kernel_size: int = 9,
        gaussian_sigma: float = 2.0,
        quality_kernel_size: int = 5,
        exposure_weight: float = 0.25,
        noise_weight: float = 1.0,
        stripe_weight: float = 0.75,
        temperature: float = 1.0,
    ):
        super().__init__()
        if gaussian_kernel_size < 3 or gaussian_kernel_size % 2 == 0:
            raise ValueError("gaussian_kernel_size must be an odd integer >= 3")
        if quality_kernel_size < 3 or quality_kernel_size % 2 == 0:
            raise ValueError("quality_kernel_size must be an odd integer >= 3")
        if gaussian_sigma <= 0:
            raise ValueError("gaussian_sigma must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        radius = gaussian_kernel_size // 2
        coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
        kernel_1d = torch.exp(-(coords.square()) / (2.0 * gaussian_sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        gaussian = torch.outer(kernel_1d, kernel_1d).view(
            1,
            1,
            gaussian_kernel_size,
            gaussian_kernel_size,
        )
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)

        self.register_buffer("gaussian", gaussian)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.gaussian_pad = radius
        self.quality_kernel_size = quality_kernel_size
        self.quality_pad = quality_kernel_size // 2
        self.exposure_weight = float(exposure_weight)
        self.noise_weight = float(noise_weight)
        self.stripe_weight = float(stripe_weight)
        self.temperature = float(temperature)

    @staticmethod
    def _to_luma(vi: torch.Tensor) -> torch.Tensor:
        coefficients = vi.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return (vi * coefficients).sum(dim=1, keepdim=True)

    @staticmethod
    def _safe_pad(x: torch.Tensor, pad: tuple[int, int, int, int]) -> torch.Tensor:
        left, right, top, bottom = pad
        can_reflect = x.size(-1) > max(left, right) and x.size(-2) > max(top, bottom)
        mode = "reflect" if can_reflect else "replicate"
        return F.pad(x, pad, mode=mode)

    def _low_pass(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.size(1)
        weight = self.gaussian.to(dtype=x.dtype).repeat(channels, 1, 1, 1)
        padded = self._safe_pad(
            x,
            (self.gaussian_pad,) * 4,
        )
        return F.conv2d(padded, weight, groups=channels)

    def _local_mean(self, x: torch.Tensor) -> torch.Tensor:
        padded = self._safe_pad(x, (self.quality_pad,) * 4)
        return F.avg_pool2d(
            padded,
            kernel_size=self.quality_kernel_size,
            stride=1,
        )

    def _gradient_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        padded = self._safe_pad(x, (1, 1, 1, 1))
        sobel_x = self.sobel_x.to(dtype=x.dtype)
        sobel_y = self.sobel_y.to(dtype=x.dtype)
        gx = F.conv2d(padded, sobel_x)
        gy = F.conv2d(padded, sobel_y)
        return torch.sqrt(gx.square() + gy.square() + 1e-12)

    def _stripe_penalty(self, x: torch.Tensor) -> torch.Tensor:
        column_mean = x.mean(dim=2, keepdim=True)
        kernel_width = min(31, x.size(-1))
        if kernel_width % 2 == 0:
            kernel_width -= 1
        if kernel_width < 3:
            return torch.zeros_like(x)
        padding = kernel_width // 2
        trend = F.avg_pool2d(
            self._safe_pad(column_mean, (padding, padding, 0, 0)),
            kernel_size=(1, kernel_width),
            stride=1,
        )
        return (column_mean - trend).abs().expand_as(x)

    def _quality_score(
        self,
        raw_luma: torch.Tensor,
        low_luma: torch.Tensor,
        stripe_penalty: torch.Tensor | None = None,
    ) -> torch.Tensor:
        structure = self._local_mean(self._gradient_magnitude(low_luma))
        exposure = 4.0 * low_luma.clamp(0.0, 1.0) * (1.0 - low_luma.clamp(0.0, 1.0))
        noise = self._local_mean((raw_luma - low_luma).abs())
        score = structure + self.exposure_weight * exposure
        score = score - self.noise_weight * noise
        if stripe_penalty is not None:
            score = score - self.stripe_weight * stripe_penalty
        return score

    def forward(
        self,
        degraded_vi: torch.Tensor,
        degraded_ir: torch.Tensor,
    ) -> torch.Tensor:
        vi_luma = self._to_luma(degraded_vi)
        ir_luma = degraded_ir.clamp(0.0, 1.0)
        vi_low = self._low_pass(vi_luma)
        ir_low = self._low_pass(ir_luma)

        vi_score = self._quality_score(vi_luma, vi_low)
        ir_score = self._quality_score(
            ir_luma,
            ir_low,
            stripe_penalty=self._stripe_penalty(ir_low),
        )
        weights = torch.softmax(
            torch.cat([vi_score, ir_score], dim=1) / self.temperature,
            dim=1,
        )
        fused_luma = weights[:, :1] * vi_low + weights[:, 1:] * ir_low

        vi_chroma = degraded_vi - vi_luma
        low_chroma = self._low_pass(vi_chroma)
        prior = fused_luma + low_chroma
        return prior.clamp(0.0, 1.0)


class PriorFeatureInjection(nn.Module):
    """Inject a bypassable low-frequency RGB prior into decoder features."""

    def __init__(self, channels: int):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
        )
        hidden = max(channels // 2, 8)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.project = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=True,
        )
        self.residual_scale = nn.Parameter(torch.tensor(1e-3))

    def forward(
        self,
        decoder: torch.Tensor,
        prior: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prior_feature = self.embed(prior)
        gate = self.gate(torch.cat([decoder, prior_feature], dim=1))
        update = self.project(gate * prior_feature)
        return decoder + self.residual_scale * update, gate


class LateFusionDualEncoderRestormer(nn.Module):
    """Channel-derived dual encoders, fused latent, and shared decoder."""

    def __init__(
        self,
        encoder_num_blocks: Sequence[int] = (4, 6, 6),
        decoder_num_blocks: Sequence[int] = (6, 6, 4),
        num_heads: Sequence[int] = (1, 2, 4, 8),
        channels: Sequence[int] = (48, 96, 192, 384),
        num_refinement: int = 4,
        expansion_factor: float = 2.66,
        latent_fusion_channels: int | None = None,
        num_wide_fusion_blocks: int = 2,
        num_joint_blocks: int = 6,
        prior_gaussian_kernel_size: int = 9,
        prior_gaussian_sigma: float = 2.0,
        prior_quality_kernel_size: int = 5,
        prior_exposure_weight: float = 0.25,
        prior_noise_weight: float = 1.0,
        prior_stripe_weight: float = 0.75,
        prior_temperature: float = 1.0,
    ):
        super().__init__()
        encoder_num_blocks = self._positive_int_sequence(
            "encoder_num_blocks",
            encoder_num_blocks,
        )
        decoder_num_blocks = self._positive_int_sequence(
            "decoder_num_blocks",
            decoder_num_blocks,
        )
        num_heads = self._positive_int_sequence("num_heads", num_heads)
        channels = self._positive_int_sequence("channels", channels)
        if len(channels) < 2:
            raise ValueError(
                "channels must contain at least one encoder width and one latent width"
            )
        num_encoder_stages = len(channels) - 1
        if len(encoder_num_blocks) != num_encoder_stages:
            raise ValueError(f"encoder_num_blocks must contain {num_encoder_stages} values")
        if len(decoder_num_blocks) != num_encoder_stages:
            raise ValueError(f"decoder_num_blocks must contain {num_encoder_stages} values")
        if len(num_heads) != len(channels):
            raise ValueError(f"num_heads must contain {len(channels)} values")
        if num_refinement < 0:
            raise ValueError("num_refinement must be non-negative")
        if expansion_factor <= 0:
            raise ValueError("expansion_factor must be positive")
        for index, (stage_channels, heads) in enumerate(zip(channels, num_heads)):
            if stage_channels % heads != 0:
                raise ValueError(f"channels[{index}] must be divisible by num_heads[{index}]")
        for index in range(num_encoder_stages):
            if channels[index + 1] != 2 * channels[index]:
                raise ValueError(f"channels[{index + 1}] must equal 2 * channels[{index}]")
            if channels[index] % 2 != 0:
                raise ValueError(f"channels[{index}] must be even for DownSample")

        self.channels = tuple(channels)
        self.num_encoder_stages = num_encoder_stages
        self.required_input_multiple = 2**num_encoder_stages
        encoder_levels = range(num_encoder_stages)
        self.vi_embed = nn.Conv2d(
            3,
            channels[0],
            kernel_size=3,
            padding=1,
            bias=True,
        )
        self.ir_embed = nn.Conv2d(
            1,
            channels[0],
            kernel_size=3,
            padding=1,
            bias=True,
        )

        self.vi_encoder_stages = nn.ModuleList(
            [
                self._make_stage(
                    channels[level],
                    num_heads[level],
                    encoder_num_blocks[level],
                    expansion_factor,
                )
                for level in encoder_levels
            ]
        )
        self.ir_encoder_stages = nn.ModuleList(
            [
                self._make_stage(
                    channels[level],
                    num_heads[level],
                    encoder_num_blocks[level],
                    expansion_factor,
                )
                for level in encoder_levels
            ]
        )
        self.vi_downsamples = nn.ModuleList(
            [DownSample(channels[level]) for level in encoder_levels]
        )
        self.ir_downsamples = nn.ModuleList(
            [DownSample(channels[level]) for level in encoder_levels]
        )

        self.latent_fusion = LatentFusion(
            channels[-1],
            num_heads[-1],
            expansion_factor,
            latent_fusion_channels=latent_fusion_channels,
            num_wide_fusion_blocks=num_wide_fusion_blocks,
            num_joint_blocks=num_joint_blocks,
        )

        decoder_levels = tuple(reversed(range(num_encoder_stages)))
        self.upsamples = nn.ModuleList([UpSample(channels[level + 1]) for level in decoder_levels])
        self.semantic_skip_attentions = nn.ModuleList(
            [
                SemanticDualCrossAttention(
                    channels[level],
                    num_heads[level],
                )
                for level in decoder_levels
            ]
        )
        self.decoder_stages = nn.ModuleList(
            [
                self._make_stage(
                    channels[level],
                    num_heads[level],
                    decoder_num_blocks[stage],
                    expansion_factor,
                )
                for stage, level in enumerate(decoder_levels)
            ]
        )

        self.base_fusion = ConservativeLowFrequencyFusion(
            gaussian_kernel_size=prior_gaussian_kernel_size,
            gaussian_sigma=prior_gaussian_sigma,
            quality_kernel_size=prior_quality_kernel_size,
            exposure_weight=prior_exposure_weight,
            noise_weight=prior_noise_weight,
            stripe_weight=prior_stripe_weight,
            temperature=prior_temperature,
        )
        self.prior_injection = PriorFeatureInjection(channels[0])
        self.refinement = self._make_stage(
            channels[0],
            num_heads[0],
            num_refinement,
            expansion_factor,
        )
        self.output_conv = nn.Conv2d(
            channels[0],
            3,
            kernel_size=3,
            padding=1,
            bias=True,
        )

    @staticmethod
    def _positive_int_sequence(
        name: str,
        values: Sequence[int],
    ) -> list[int]:
        result = list(values)
        if not result:
            raise ValueError(f"{name} must not be empty")
        for index, value in enumerate(result):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name}[{index}] must be a positive integer, got {value!r}")
        return result

    @staticmethod
    def _make_stage(
        channels: int,
        heads: int,
        blocks: int,
        expansion_factor: float,
    ) -> nn.Sequential:
        return nn.Sequential(
            *[TransformerBlock(channels, heads, expansion_factor) for _ in range(blocks)]
        )

    def _validate_inputs(
        self,
        degraded_vi: torch.Tensor,
        degraded_ir: torch.Tensor,
    ) -> None:
        if degraded_vi.ndim != 4 or degraded_vi.size(1) != 3:
            raise ValueError(
                f"degraded_vi must have shape [B,3,H,W], got {tuple(degraded_vi.shape)}"
            )
        if degraded_ir.ndim != 4 or degraded_ir.size(1) != 1:
            raise ValueError(
                f"degraded_ir must have shape [B,1,H,W], got {tuple(degraded_ir.shape)}"
            )
        if degraded_vi.size(0) != degraded_ir.size(0):
            raise ValueError("VI and IR batch sizes must match")
        if degraded_vi.shape[-2:] != degraded_ir.shape[-2:]:
            raise ValueError("VI and IR spatial sizes must match")
        if not torch.is_floating_point(degraded_vi) or not torch.is_floating_point(degraded_ir):
            raise ValueError("VI and IR inputs must be floating-point tensors")
        if degraded_vi.dtype != degraded_ir.dtype:
            raise ValueError(
                f"VI and IR dtypes must match, got {degraded_vi.dtype} and {degraded_ir.dtype}"
            )
        if degraded_vi.device != degraded_ir.device:
            raise ValueError(
                f"VI and IR devices must match, got {degraded_vi.device} and {degraded_ir.device}"
            )
        height, width = degraded_vi.shape[-2:]
        if height < self.required_input_multiple or width < self.required_input_multiple:
            raise ValueError(
                "input height and width must both be at least "
                f"{self.required_input_multiple}, "
                f"got {(height, width)}"
            )
        if height % self.required_input_multiple or width % self.required_input_multiple:
            raise ValueError(
                "input height and width must be divisible by "
                f"{self.required_input_multiple}; pad both modalities "
                f"consistently before forward, got {(height, width)}"
            )

    def _encode_pyramid(
        self,
        embedded: torch.Tensor,
        encoder_stages: nn.ModuleList,
        downsamples: nn.ModuleList,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        skips: list[torch.Tensor] = []
        x = embedded
        for encoder_stage, downsample in zip(encoder_stages, downsamples):
            x = encoder_stage(x)
            skips.append(x)
            x = downsample(x)
        return skips, x

    def forward(
        self,
        degraded_vi: torch.Tensor,
        degraded_ir: torch.Tensor,
        return_info: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, object]]:
        self._validate_inputs(degraded_vi, degraded_ir)

        vi_skips, vi_latent_input = self._encode_pyramid(
            self.vi_embed(degraded_vi),
            self.vi_encoder_stages,
            self.vi_downsamples,
        )
        ir_skips, ir_latent_input = self._encode_pyramid(
            self.ir_embed(degraded_ir),
            self.ir_encoder_stages,
            self.ir_downsamples,
        )
        fused = self.latent_fusion(vi_latent_input, ir_latent_input)

        skip_infos: list[dict[str, torch.Tensor]] = []
        for upsample, attention, decoder_stage, vi_skip, ir_skip in zip(
            self.upsamples,
            self.semantic_skip_attentions,
            self.decoder_stages,
            reversed(vi_skips),
            reversed(ir_skips),
        ):
            fused = upsample(fused)
            fused, stage_info = attention(
                fused,
                vi_skip,
                ir_skip,
                return_info=return_info,
            )
            fused = decoder_stage(fused)
            if stage_info is not None:
                skip_infos.append(stage_info)

        base = self.base_fusion(degraded_vi, degraded_ir)
        fused, prior_gate = self.prior_injection(fused, base)
        prediction = self.output_conv(self.refinement(fused))

        if not return_info:
            return prediction

        info: dict[str, object] = {
            "skip_weights_vi": [item["vi_weight"] for item in skip_infos],
            "skip_weights_ir": [item["ir_weight"] for item in skip_infos],
            "skip_weights_none": [item["none_weight"] for item in skip_infos],
            "base": base,
            "prior_gate": prior_gate,
            "prior_scale": self.prior_injection.residual_scale,
        }
        return prediction, info


__all__ = [
    "ConservativeLowFrequencyFusion",
    "CrossMDTA",
    "LateFusionDualEncoderRestormer",
    "LatentFusion",
    "PriorFeatureInjection",
    "SemanticDualCrossAttention",
]


def build_model(args, device):
    return LateFusionDualEncoderRestormer(
        encoder_num_blocks=args.encoder_num_blocks,
        decoder_num_blocks=args.decoder_num_blocks,
        latent_fusion_channels=args.latent_fusion_channels,
        num_wide_fusion_blocks=args.num_wide_fusion_blocks,
        num_joint_blocks=args.num_joint_blocks,
        num_heads=args.num_heads,
        channels=args.channels,
        num_refinement=args.num_refinement,
        expansion_factor=args.expansion_factor,
        prior_gaussian_kernel_size=args.prior_gaussian_kernel_size,
        prior_gaussian_sigma=args.prior_gaussian_sigma,
        prior_quality_kernel_size=args.prior_quality_kernel_size,
        prior_exposure_weight=args.prior_exposure_weight,
        prior_noise_weight=args.prior_noise_weight,
        prior_stripe_weight=args.prior_stripe_weight,
        prior_temperature=args.prior_temperature,
    ).to(device)
