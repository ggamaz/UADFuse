from collections import Counter

_CURRENT_PREFIXES = (
    "vlm.",
    "dit.",
    "connector.",
    "vae.",
    "meta_queries.",
    "repa_proj.",
)


def normalize_pretrained_checkpoint_keys(state_dict):
    """Normalize old and current checkpoint key layouts for Qwen3p5SD3Fusion.

    `pretrained_pth` is used for warm-starting, not exact training resume. It
    may point at older checkpoints with `transformer.`/`lmm.` prefixes or at a
    full current `model.state_dict()` containing `vlm.`/`dit.`/`connector.`
    prefixes. LoRA adapter keys from a previous run are intentionally dropped
    here because the target fine-tune config may inject a different adapter set.
    """

    normalized = {}
    skipped = Counter()

    for key, value in state_dict.items():
        mapped_key = _normalize_key(key)
        if mapped_key is None:
            if key.startswith("lpips_model."):
                skipped["loss"] += 1
            else:
                skipped["adapter"] += 1
            continue
        normalized[mapped_key] = value

    return normalized, dict(skipped)


def filter_state_dict_for_model(state_dict, target_state_dict):
    compatible = {}
    missing_target = []
    shape_mismatch = []

    for key, value in state_dict.items():
        if key not in target_state_dict:
            missing_target.append(key)
            continue
        if tuple(value.shape) != tuple(target_state_dict[key].shape):
            shape_mismatch.append((key, tuple(value.shape), tuple(target_state_dict[key].shape)))
            continue
        compatible[key] = value

    return compatible, missing_target, shape_mismatch


def _normalize_key(key):
    if key.startswith("lpips_model."):
        return None
    if _is_lora_adapter_key(key):
        return None

    key = _strip_peft_base_layer(key)

    if key.startswith("connector.layers."):
        return "connector." + key
    if key.startswith(_CURRENT_PREFIXES):
        return key
    if key.startswith("transformer."):
        return key.replace("transformer.", "dit.", 1)
    if key.startswith("lmm."):
        return key.replace("lmm.", "vlm.", 1)
    if key.startswith("connector."):
        return "connector." + key
    if key.startswith("projector_"):
        return "connector." + key
    if key == "meta_queries":
        return "meta_queries.weight"
    return key


def _strip_peft_base_layer(key):
    return key.replace(".base_layer.", ".")


def _is_lora_adapter_key(key):
    lower = key.lower()
    return (
        "lora_a" in lower
        or "lora_b" in lower
        or "lora_embedding_a" in lower
        or "lora_embedding_b" in lower
        or "ranknum" in lower
    )
