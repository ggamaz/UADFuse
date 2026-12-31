"""Train or fine-tune the diffusion teacher in one process."""

import argparse
import logging
import os
import shutil
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from .checkpoints import (
    filter_state_dict_for_model,
    normalize_pretrained_checkpoint_keys,
)
from .dataset import BucketBatchSampler, MaskImageEditDataset, TaskCollator
from .utils import (
    assemble_grid,
    draw_text_image,
    summarize_model_children,
    tensor_to_pil,
)

logger = logging.getLogger(__name__)


def build_loader(config):
    data, train = config.data, config.train
    dataset = MaskImageEditDataset(
        data.data_path,
        image_folder=data.image_folder,
        image_size=data.image_size,
        process_type=data.process_type,
        gen_seq_dropout=data.gen_seq_dropout,
    )
    if data.image_size is not None:
        sampler = torch.utils.data.BatchSampler(
            torch.utils.data.RandomSampler(dataset), train.batch_size, drop_last=False
        )
    else:
        sampler = BucketBatchSampler(
            dataset, train.batch_size, align_multiple=64, min_size=256, max_size=1024
        )
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=TaskCollator(OmegaConf.to_container(data.task_weights, resolve=True)),
        num_workers=train.num_workers,
        prefetch_factor=train.prefetch_factor if train.num_workers else None,
        persistent_workers=train.num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def warm_start(model, path):
    raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = raw.get("state_dict", raw.get("model", raw))
    normalized, skipped = normalize_pretrained_checkpoint_keys(state)
    matched, unknown, mismatched = filter_state_dict_for_model(normalized, model.state_dict())
    if not matched:
        raise ValueError(f"No compatible base weights in {path}")
    missing, _ = model.load_state_dict(matched, strict=False)
    logger.info(
        "Warm start %s: loaded %d tensors, skipped %s, unknown %d, shape mismatches %d, missing %d",
        path,
        len(matched),
        skipped,
        len(unknown),
        len(mismatched),
        len(missing),
    )


@torch.no_grad()
def preview(model, batch, output: Path, step: int):
    output.mkdir(exist_ok=True, parents=True)
    model.eval()
    try:
        for task in batch["tasks"]:
            data = batch[task]
            sources = data["pixel_values_src"][0][data["src_mask"][0]]
            prompt = data["texts"][0]
            target = tensor_to_pil(data["pixel_values"][0])
            prediction = model.generate(
                prompt=[prompt],
                cfg_prompt=["Generate an image."],
                pixel_values_src=[sources],
                guidance_scale=4.5,
                num_inference_steps=5,
                progress_bar=False,
            )
            grid = assemble_grid(
                [tensor_to_pil(img) for img in sources],
                [draw_text_image(prompt, task, *target.size)],
                [tensor_to_pil(prediction[0])],
                [target],
            )
            grid.save(output / f"{task}_{step:07d}.jpg")
    finally:
        model.train()


def save_checkpoint(config, model, optimizer, scheduler, step, loss, best_loss):
    root = Path(config.output_dir)
    directory = root / f"checkpoint-{step}"
    directory.mkdir(exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    torch.save(optimizer.state_dict(), directory / "optimizer.pt")
    torch.save(scheduler.state_dict(), directory / "scheduler.pt")
    torch.save({"step": step, "best_loss": min(loss, best_loss)}, directory / "train_state.pt")
    if loss < best_loss:
        shutil.copytree(directory, root / "checkpoint-best", dirs_exist_ok=True)
    # Only rotate numbered checkpoints under this run, never paths from a loaded checkpoint.
    previous = sorted(
        (
            (int(p.name[11:]), p)
            for p in root.glob("checkpoint-*")
            if p.name[11:].isdigit() and not p.is_symlink() and (p / "train_state.pt").is_file()
        ),
    )
    for _, old_path in previous[: -config.train.checkpoints_total_limit]:
        shutil.rmtree(old_path)
    return min(loss, best_loss)


def train_teacher(config):
    from .loading import Qwen3p5SD3Fusion, configure_adapters

    options = config.train
    output = Path(config.output_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=options.grad_accum,
        mixed_precision=options.precision,
        log_with="tensorboard",
        project_config=ProjectConfiguration(
            project_dir=str(output), logging_dir=str(output / "logs")
        ),
    )
    if accelerator.num_processes != 1:
        raise ValueError(
            "Use a single process. Select the VLM and DiT devices in the model config."
        )
    set_seed(config.seed)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output / "run_config.yaml")
    accelerator.init_trackers("train")
    loader = build_loader(config)
    settings = config.model.training
    dtype = {"bf16": torch.bfloat16, "no": torch.float32}[options.precision]
    model = Qwen3p5SD3Fusion(
        config.model, dtype=dtype, vlm_device=settings.vlm_device, dit_device=settings.dit_device
    )
    if config.model.pretrained_pth and not (config.resume or config.resume_model):
        warm_start(model, config.model.pretrained_pth)
    configure_adapters(model, settings)
    model.train()
    for name, kind, total, trainable, device in summarize_model_children(model):
        logger.info(
            "%s (%s) %sM parameters, %sM trainable on %s", name, kind, total, trainable, device
        )
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=options.lr, **OmegaConf.to_container(options.optimizer_kwargs)
    )
    scheduler = get_scheduler(
        options.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=options.warmup_steps,
        num_training_steps=options.max_steps,
    )
    # The VLM and DiT may be on separate devices. The model places its own modules.
    optimizer, loader, scheduler = accelerator.prepare(optimizer, loader, scheduler)
    step, best = 0, float("inf")
    if config.resume or config.resume_model:
        path = Path(config.resume) / "model.pt" if config.resume else Path(config.resume_model)
        model.load_state_dict(torch.load(path, map_location="cpu", mmap=True, weights_only=True))
        if config.resume:

            def read(name):
                return torch.load(path.parent / name, map_location="cpu", weights_only=True)

            optimizer.load_state_dict(read("optimizer.pt"))
            scheduler.load_state_dict(read("scheduler.pt"))
            state = read("train_state.pt")
            step, best = state["step"], state["best_loss"]

    if options.sanity_log_images and step == 0:
        preview(model, next(iter(loader)), output / "samples", step)
    progress = tqdm(total=options.max_steps, initial=step, desc="Teacher")
    totals, count = {}, 0
    while step < options.max_steps:
        for batch in loader:
            with accelerator.accumulate(model):
                losses = model(batch, mode="loss", curr_step=step)
                loss = sum(value for key, value in losses.items() if not key.endswith("_log"))
                if not torch.isfinite(loss).all():
                    raise FloatingPointError(f"Nonfinite teacher loss at step {step}")
                accelerator.backward(loss)
                for key, value in losses.items():
                    totals[key] = totals.get(key, 0) + float(
                        value.detach() if torch.is_tensor(value) else value
                    )
                count += 1
                if not accelerator.sync_gradients:
                    continue
                accelerator.clip_grad_norm_(parameters, options.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            logs = {f"loss/{k}": value / count for k, value in totals.items()}
            value = sum(v for k, v in logs.items() if not k.endswith("_log"))
            totals, count = {}, 0
            accelerator.log(logs, step=step)
            progress.set_postfix(loss=value)
            progress.update()
            if options.log_image_every > 0 and step % options.log_image_every == 0:
                preview(model, batch, output / "samples", step)
            if step % options.save_every == 0 or step == options.max_steps:
                best = save_checkpoint(config, model, optimizer, scheduler, step, value, best)
            if step == options.max_steps:
                break
    progress.close()
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    parser.add_argument(
        "--opts", nargs="*", default=[], metavar="KEY=VALUE", help="OmegaConf dot-list overrides"
    )
    args = parser.parse_args()
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.opts))
    if config.resume and config.resume_model:
        parser.error("Choose either resume or resume_model")
    if config.train.precision not in ("bf16", "no"):
        parser.error("train.precision must be 'bf16' or 'no' (float32)")
    for field in ("max_steps", "batch_size", "grad_accum", "save_every", "checkpoints_total_limit"):
        if config.train[field] < 1:
            parser.error(f"train.{field} must be positive")
    logging.basicConfig(level=logging.INFO)
    train_teacher(config)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
