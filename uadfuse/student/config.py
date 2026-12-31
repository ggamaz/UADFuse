import argparse
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.backends import cudnn

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/student.yaml"
DEFAULT_CONFIG = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


class Config:
    def __init__(self, args):
        for key in DEFAULT_CONFIG:
            setattr(self, key, getattr(args, key, DEFAULT_CONFIG[key]))
        self.config_source = getattr(args, "config_source", None)
        self.full_metrics = getattr(args, "full_metrics", False)
        if isinstance(self.test_json, str):
            self.test_json = [self.test_json]
        else:
            self.test_json = list(self.test_json)
        self.required_input_multiple = 2 ** (len(self.channels) - 1)
        self._validate()

    def _validate(self):
        if self.full_metrics and not self.model_file:
            raise ValueError("--full_metrics requires --model_file")
        if self.distill_mode not in {
            "uncertainty_guided",
            "uniform",
            "source_only",
            "reference_only",
        }:
            raise ValueError(f"Unknown distill_mode: {self.distill_mode}")
        if not self.batch_size or self.grad_accum_steps < 1:
            raise ValueError("Provide at least one batch size and a positive grad_accum_steps")

        if not np.isfinite(self.uniform_u) or not 0.0 <= self.uniform_u <= 1.0:
            raise ValueError(f"uniform_u must be finite and in [0, 1], got {self.uniform_u!r}")
        if self.u_mode not in {"uniform", "texture", "inverse_confidence", "random"}:
            raise ValueError(
                "u_mode must be one of uniform, texture, inverse_confidence, random, "
                f"got {self.u_mode!r}"
            )
        if self.source_loss_source not in {"input", "enhanced"}:
            raise ValueError(
                f"source_loss_source must be 'input' or 'enhanced', got {self.source_loss_source!r}"
            )
        if len(self.channels) < 2:
            raise ValueError(
                "channels must contain at least one encoder width and one latent width"
            )
        stage_count = len(self.channels) - 1
        if len(self.num_heads) != len(self.channels):
            raise ValueError(f"num_heads must contain {len(self.channels)} values")
        if len(self.encoder_num_blocks) != stage_count:
            raise ValueError(f"encoder_num_blocks must contain {stage_count} values")
        if len(self.decoder_num_blocks) != stage_count:
            raise ValueError(f"decoder_num_blocks must contain {stage_count} values")
        for index, (channels, heads) in enumerate(zip(self.channels, self.num_heads)):
            if channels <= 0 or heads <= 0:
                raise ValueError("channels and num_heads must be positive")
            if channels % heads != 0:
                raise ValueError(f"channels[{index}] must be divisible by num_heads[{index}]")
        for index in range(stage_count):
            if self.channels[index + 1] != 2 * self.channels[index]:
                raise ValueError(f"channels[{index + 1}] must equal 2 * channels[{index}]")
        if len(self.batch_size) != len(self.patch_size):
            raise ValueError("batch_size and patch_size must have equal lengths")
        if len(self.milestone) != len(self.batch_size) - 1:
            raise ValueError("milestone must contain one fewer value than batch_size")
        if self.num_iter < 1 or any(b <= 0 for b in self.batch_size):
            raise ValueError("num_iter and batch sizes must be positive")
        if any(b <= a for a, b in zip([0] + self.milestone, self.milestone)):
            raise ValueError("milestone values must be positive and strictly increasing")
        for index, patch_size in enumerate(self.patch_size):
            if patch_size <= 0:
                raise ValueError(f"patch_size[{index}] must be positive")
            if patch_size % self.required_input_multiple:
                raise ValueError(
                    f"patch_size[{index}]={patch_size} must be divisible by "
                    f"{self.required_input_multiple}"
                )


def load_yaml_config(yaml_path, _seen=None):
    """Load a YAML config file, resolving optional base_config inheritance."""
    if not os.path.exists(yaml_path):
        return None

    path = os.path.abspath(yaml_path)
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        raise ValueError(f"Circular base_config reference detected at '{yaml_path}'")
    seen.add(path)

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError(f"[config] YAML config must be a mapping: '{yaml_path}'")

    base_ref = cfg.pop("base_config", None)
    if not base_ref:
        return cfg

    if os.path.isabs(base_ref):
        base_path = base_ref
    else:
        base_path = os.path.join(os.path.dirname(path), base_ref)

    base_cfg = load_yaml_config(base_path, seen)
    if base_cfg is None:
        raise FileNotFoundError(
            f"[config] base_config '{base_ref}' referenced by '{yaml_path}' was not found"
        )

    merged = base_cfg.copy()
    merged.update(cfg)
    return merged


def merge_dicts(base, override):
    """Shallow merge: override keys overwrite base. Warns on unknown keys."""
    merged = base.copy()
    for k, v in override.items():
        if k in base:
            merged[k] = v
        else:
            warnings.warn(f"[config] Ignoring unrecognized key: '{k}'")
    return merged


def str_to_bool(x):
    if isinstance(x, bool):
        return x
    return str(x).lower() in ("true", "1", "yes", "y")


def build_argparse(config):
    """Build an ArgumentParser with defaults populated from `config` dict."""
    parser = argparse.ArgumentParser(
        description="Late-Fusion Restormer: Multi-Modal Restoration & Fusion"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="path to YAML config file (default: configs/student.yaml)",
    )

    parser.add_argument("--data_base_path", type=str, default=config.get("data_base_path"))
    parser.add_argument("--train_json", type=str, default=config.get("train_json"))
    parser.add_argument(
        "--test_json",
        nargs="+",
        type=str,
        default=config.get("test_json"),
        help="One or more test JSON files. All are used for validation and optional full testing.",
    )
    parser.add_argument("--save_path", type=str, default=config.get("save_path"))

    parser.add_argument("--num_heads", nargs="+", type=int, default=config.get("num_heads"))
    parser.add_argument("--channels", nargs="+", type=int, default=config.get("channels"))
    parser.add_argument("--expansion_factor", type=float, default=config.get("expansion_factor"))
    parser.add_argument("--num_refinement", type=int, default=config.get("num_refinement"))
    parser.add_argument(
        "--full_metrics",
        action="store_true",
        help="With --model_file, save PNGs and compute the full 25-metric suite",
    )
    parser.add_argument("--model_file", type=str, default=config.get("model_file"))
    parser.add_argument(
        "--resume",
        type=str,
        default=config.get("resume"),
        help="path to a full training checkpoint for resuming training",
    )
    parser.add_argument(
        "--encoder_num_blocks",
        nargs="+",
        type=int,
        default=config.get("encoder_num_blocks"),
        help="three block counts for the late-fusion VI/IR encoder pyramids",
    )
    parser.add_argument(
        "--decoder_num_blocks",
        nargs="+",
        type=int,
        default=config.get("decoder_num_blocks"),
        help="three block counts for late-fusion decoder stages H/4, H/2, H",
    )
    parser.add_argument(
        "--latent_fusion_channels",
        type=int,
        default=config.get("latent_fusion_channels"),
        help="wide latent channels before projection to the decoder width",
    )
    parser.add_argument(
        "--num_wide_fusion_blocks",
        type=int,
        default=config.get("num_wide_fusion_blocks"),
        help="Transformer blocks at the wide late-fusion width",
    )
    parser.add_argument(
        "--num_joint_blocks",
        type=int,
        default=config.get("num_joint_blocks"),
        help="joint Transformer blocks after wide latent compression",
    )
    parser.add_argument(
        "--prior_gaussian_kernel_size", type=int, default=config.get("prior_gaussian_kernel_size")
    )
    parser.add_argument(
        "--prior_gaussian_sigma", type=float, default=config.get("prior_gaussian_sigma")
    )
    parser.add_argument(
        "--prior_quality_kernel_size", type=int, default=config.get("prior_quality_kernel_size")
    )
    parser.add_argument(
        "--prior_exposure_weight", type=float, default=config.get("prior_exposure_weight")
    )
    parser.add_argument(
        "--prior_noise_weight", type=float, default=config.get("prior_noise_weight")
    )
    parser.add_argument(
        "--prior_stripe_weight", type=float, default=config.get("prior_stripe_weight")
    )
    parser.add_argument("--prior_temperature", type=float, default=config.get("prior_temperature"))
    parser.add_argument("--num_iter", type=int, default=config.get("num_iter"))
    parser.add_argument("--batch_size", nargs="+", type=int, default=config.get("batch_size"))
    parser.add_argument("--patch_size", nargs="+", type=int, default=config.get("patch_size"))
    parser.add_argument("--lr", type=float, default=config.get("lr"))
    parser.add_argument("--milestone", nargs="+", type=int, default=config.get("milestone"))

    parser.add_argument(
        "--teacher_weight",
        type=float,
        default=config.get("teacher_weight"),
        help="scale L_ref to balance against multi-component L_source",
    )
    parser.add_argument(
        "--uniform_u",
        type=float,
        default=config.get("uniform_u"),
        help="fixed teacher confidence in uniform distillation mode, in [0, 1]",
    )
    parser.add_argument(
        "--u_mode",
        type=str,
        default=config.get("u_mode"),
        choices=["uniform", "texture", "inverse_confidence", "random"],
        help="source of U when distill_mode=uniform",
    )
    parser.add_argument("--w_char", type=float, default=config.get("w_char"))
    parser.add_argument("--w_edge", type=float, default=config.get("w_edge"))
    parser.add_argument(
        "--distill_mode",
        type=str,
        default=config.get("distill_mode"),
        choices=["uncertainty_guided", "reference_only", "source_only", "uniform"],
        help="distillation mode: uncertainty_guided (default, "
        "U-weighted), reference_only (L_ref only), "
        "source_only (L_source only), "
        "uniform (constant uniform_u / 1-uniform_u mixing)",
    )
    parser.add_argument(
        "--source_loss_source",
        type=str,
        default=config.get("source_loss_source"),
        choices=["input", "enhanced"],
        help="source pair used by L_source: degraded input or enhanced images",
    )
    parser.add_argument("--w_color", type=float, default=config.get("w_color"))

    parser.add_argument("--workers", type=int, default=config.get("workers"))
    parser.add_argument("--prefetch_factor", type=int, default=config.get("prefetch_factor"))
    parser.add_argument(
        "--gpu_prefetch_depth",
        type=int,
        default=config.get("gpu_prefetch_depth"),
        help="CUDA train prefetch queue depth; <=0 uses same-thread prefetcher",
    )
    parser.add_argument("--seed", type=int, default=config.get("seed"))
    parser.add_argument("--gpu_id", type=int, default=config.get("gpu_id"))
    parser.add_argument("--val_batch_size", type=int, default=config.get("val_batch_size"))
    parser.add_argument("--max_val_batch_size", type=int, default=config.get("max_val_batch_size"))
    parser.add_argument("--val_length", type=int, default=config.get("val_length"))
    parser.add_argument("--val_every", type=int, default=config.get("val_every"))
    parser.add_argument("--val_visual_samples", type=int, default=config.get("val_visual_samples"))
    parser.add_argument(
        "--full_test_every",
        type=int,
        default=config.get("full_test_every"),
        help="Run full test-set image generation and metric evaluation every N train steps; <=0 disables it",
    )
    parser.add_argument(
        "--full_test_workers",
        type=int,
        default=config.get("full_test_workers"),
        help="Number of dataloader workers used by sparse full-test evaluation",
    )
    parser.add_argument(
        "--full_test_prefetch_factor",
        type=int,
        default=config.get("full_test_prefetch_factor"),
        help="Prefetch factor for full-test dataloader workers",
    )
    parser.add_argument(
        "--full_test_save_images",
        type=str_to_bool,
        default=config.get("full_test_save_images"),
        help="Save generated full-test PNG images; required for full-test metrics",
    )
    parser.add_argument(
        "--full_test_max_saved_images",
        type=int,
        default=config.get("full_test_max_saved_images"),
        help="Max generated images saved per full-test dataset; <=0 saves all",
    )
    parser.add_argument(
        "--full_test_image_format",
        type=str,
        default=config.get("full_test_image_format"),
        choices=["png"],
        help="Image format for saved full-test outputs; PNG is required for eval_torch-compatible metrics",
    )
    parser.add_argument("--val_bucket_stride", type=int, default=config.get("val_bucket_stride"))
    parser.add_argument("--amp", type=str_to_bool, default=config.get("amp"))
    parser.add_argument(
        "--cudnn_benchmark", type=str_to_bool, default=config.get("cudnn_benchmark")
    )
    parser.add_argument("--allow_tf32", type=str_to_bool, default=config.get("allow_tf32"))
    parser.add_argument("--matmul_precision", type=str, default=config.get("matmul_precision"))
    parser.add_argument("--grad_clip_norm", type=float, default=config.get("grad_clip_norm"))
    parser.add_argument(
        "--max_consecutive_nonfinite", type=int, default=config.get("max_consecutive_nonfinite")
    )

    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=config.get("grad_accum_steps"),
        help="Number of gradient accumulation steps (simulates larger batch)",
    )
    parser.add_argument(
        "--train_log_interval",
        type=int,
        default=config.get("train_log_interval"),
        help="Refresh tqdm loss logs every N iterations",
    )
    parser.add_argument(
        "--gpu_log_interval",
        type=int,
        default=config.get("gpu_log_interval"),
        help="Log GPU wall-clock time per-N iterations (0 = disabled)",
    )

    return parser


def _save_effective_config(args):
    """Write the fully-resolved config to the save directory for reproducibility."""
    out_path = os.path.join(args.save_path, "effective_config.yaml")
    config_dict = {
        k: v
        for k, v in vars(args).items()
        if not k.startswith("_") and k not in {"config", "config_source", "full_metrics"}
    }
    with open(out_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)


def parse_args():
    prelim_parser = argparse.ArgumentParser(add_help=False)
    prelim_parser.add_argument("--config", type=str, default="configs/student.yaml")
    prelim_args, remaining_argv = prelim_parser.parse_known_args()

    yaml_config = load_yaml_config(prelim_args.config)
    if yaml_config:
        effective = merge_dicts(DEFAULT_CONFIG.copy(), yaml_config)
        print(f"[config] Loaded {len(yaml_config)} override(s) from '{prelim_args.config}'")
    else:
        if yaml_config is None and prelim_args.config != prelim_parser.get_default("config"):
            raise FileNotFoundError(prelim_args.config)
        effective = DEFAULT_CONFIG.copy()

    if isinstance(effective.get("test_json"), str):
        effective["test_json"] = [effective["test_json"]]

    parser = build_argparse(effective)
    args = parser.parse_args(remaining_argv)

    args.config_source = prelim_args.config

    return init_config(args)


def init_config(args):
    config = Config(args)
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    if args.seed >= 0:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False

    if not args.model_file:
        _save_effective_config(args)

    return config
