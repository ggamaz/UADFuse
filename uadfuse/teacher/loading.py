"""Build the same adapters at training and inference time."""

from pathlib import Path

import torch
from omegaconf import OmegaConf
from peft import LoraConfig

from .models.qwen3p5_sd3_fusion import Qwen3p5SD3Fusion


def configure_adapters(model, training):
    for name in ("vlm", "dit"):
        component = getattr(model, name)
        frozen = training[f"freeze_{name}"]
        spec = training.get(f"{name}_lora")
        component.requires_grad_(not frozen and not spec)
        if frozen or not spec:
            continue
        options = OmegaConf.to_container(spec, resolve=True)
        if not options.get("target_modules"):
            options["target_modules"] = [
                key
                for key, layer in component.named_modules()
                if isinstance(layer, (torch.nn.Linear, torch.nn.Embedding))
            ]
        component.add_adapter(LoraConfig(**options))
    model.vae.requires_grad_(not training.freeze_vae)


def load_teacher(config, checkpoint: Path, device: torch.device):
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    model = Qwen3p5SD3Fusion(
        config, dtype=dtype, inference=True, vlm_device=device, dit_device=device
    )
    configure_adapters(model, config.training)
    model.vae.float()
    weights = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = weights.get("state_dict", weights.get("model", weights))
    state = {k.removeprefix("module."): v for k, v in state.items()}
    missing, extra = model.load_state_dict(state, strict=False)
    extra = [
        key
        for key in extra
        if not key.startswith(("lpips_model.", "pixel_model.", "fusion_loss_model.", "repa_proj."))
    ]
    if missing or extra:
        raise ValueError(
            f"Teacher checkpoint/config mismatch. Missing {len(missing)} keys {missing[:5]}, unexpected {len(extra)} keys {extra[:5]}"
        )
    return model.requires_grad_(False).eval()
