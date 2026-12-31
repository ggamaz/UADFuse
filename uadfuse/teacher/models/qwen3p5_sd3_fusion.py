import math
import random
from itertools import accumulate

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from einops import rearrange
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    Qwen3_5ForConditionalGeneration,
)

from uadfuse.teacher.models.fusion_loss import FusionLoss
from uadfuse.teacher.models.perceptual_loss import CombinedLoss
from uadfuse.teacher.models.projector import ConceptExtractor, MetaQuery
from uadfuse.teacher.models.scheduling import (
    calculate_shift,
    retrieve_timesteps,
)
from uadfuse.teacher.models.transformer_sd3_dynamic import SD3Transformer2DModel


class Qwen3p5SD3Fusion(nn.Module):
    def __init__(
        self,
        config,
        dtype=torch.bfloat16,
        inference=False,
        vlm_device="cuda:0",
        dit_device="cuda:0",
        **kwargs,
    ):
        super().__init__()
        self.config = config
        self.vlm_device = torch.device(vlm_device)
        self.vae_device = self.vlm_device
        self.connector_device = self.vlm_device
        self.meta_queries_device = self.vlm_device
        self.repa_proj_device = self.vlm_device
        self.pixel_loss_device = self.vlm_device
        self.dit_device = torch.device(dit_device)

        self.weighting_scheme = config.weighting_scheme
        self.logit_mean = config.logit_mean
        self.logit_std = config.logit_std
        self.unconditional = config.unconditional
        self.truncate_warning = True
        self._vlm_checkpoint_requires_input_grad = False

        # ── Device / dtype tracker ────────────────────────────────────
        self.register_buffer(
            "_device_dtype_tracker",
            torch.zeros(1, dtype=dtype),
            persistent=False,
        )

        self.vlm = Qwen3_5ForConditionalGeneration.from_pretrained(
            config.qwen_path,
            dtype=dtype,
            attn_implementation=config.connector._attn_implementation,
        )
        self.dit = SD3Transformer2DModel.from_pretrained(
            config.sd3_path,
            subfolder="transformer",
            torch_dtype=dtype,
        )
        self.vlm_hidden_size = self.vlm.config.text_config.hidden_size
        self.connector = ConceptExtractor(config.connector, dtype=dtype).to(dtype=dtype)
        self.meta_queries = MetaQuery(config.num_queries, self.vlm_hidden_size)
        self.vae = AutoencoderKL.from_pretrained(
            config.sd3_path, subfolder="vae", torch_dtype=dtype
        )
        self.vae.enable_slicing()
        self.vae.enable_tiling()
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            config.sd3_path, subfolder="scheduler"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.qwen_path)
        self.image_token_id = self.vlm.config.image_token_id

        self._device_dtype_tracker = self._device_dtype_tracker.to(self.vlm_device)
        self.vlm = self.vlm.to(self.vlm_device)
        self.dit = self.dit.to(self.dit_device)
        self.connector = self.connector.to(self.connector_device)
        self.meta_queries = self.meta_queries.to(dtype=dtype).to(self.meta_queries_device)
        self.vae = self.vae.to(self.vae_device)

        # ── VLM hidden states hook：替代 output_hidden_states=True，只保留选中的层 ──
        vlm_layers = self.vlm.model.language_model.layers
        vlm_num_layers = len(vlm_layers)
        num_selected = config.connector.num_hidden_states
        step = max(1, vlm_num_layers // num_selected)
        selected_hs = list(range(vlm_num_layers - 1, 0, -step))[:num_selected]
        if len(selected_hs) < num_selected:
            selected_hs = list(range(vlm_num_layers, max(vlm_num_layers - num_selected, 0), -1))
        self._vlm_hidden_dict = {}
        self._vlm_selected_hs = sorted(selected_hs)

        def _make_vlm_hook(hs_idx):
            def hook_fn(module, input, output):
                self._vlm_hidden_dict[hs_idx] = output  # output 就是 hidden_states

            return hook_fn

        self._vlm_hooks = []
        for hs_idx in self._vlm_selected_hs:
            self._vlm_hooks.append(
                vlm_layers[hs_idx - 1].register_forward_hook(_make_vlm_hook(hs_idx))
            )

        if inference:
            return

        # training-only fields
        self.max_text_length = config.training.max_text_length
        self.diffusion_loss_weight = float(config.training.get("diffusion_loss_weight", 1.0))
        self.soar_lambda = config.training.soar_lambda
        self.pixel_lambda = config.training.pixel_lambda.total_weight
        fusion_loss_config = config.training.get("fusion_loss", {})
        self.fusion_lambda = float(fusion_loss_config.get("total_weight", 0.0))
        self.fusion_loss_enabled = (
            bool(fusion_loss_config.get("enabled", False)) and self.fusion_lambda > 0
        )
        if self.pixel_lambda:
            self.pixel_model = CombinedLoss(
                device=self.pixel_loss_device,
                dtype=torch.float32,
                pixel_weight=config.training.pixel_lambda.pixel_weight,
                grad_weight=config.training.pixel_lambda.grad_weight,
                perceptual_weight=config.training.pixel_lambda.perceptual_weight,
                lpips_weight=config.training.pixel_lambda.lpips_weight,
                musiq_weight=config.training.pixel_lambda.musiq_weight,
                clipiqa_weight=config.training.pixel_lambda.clipiqa_weight,
            )
        if self.fusion_loss_enabled:
            self.fusion_loss_model = FusionLoss(
                intensity_weight=fusion_loss_config.get("intensity_weight", 1.0),
                grad_weight=fusion_loss_config.get("grad_weight", 5.0),
                chroma_weight=fusion_loss_config.get("chroma_weight", 1.0),
            ).to(self.pixel_loss_device)

        self.repa_lambda = config.training.repa_lambda
        self.repa_layer_idx = config.training.repa_layer_idx
        self.repa_teacher_dim = config.training.repa_teacher_dim
        self._repa_hidden = None

        if self.repa_lambda > 0:
            dit_inner_dim = self.dit.config.caption_projection_dim
            self.repa_proj = (
                nn.Conv2d(
                    dit_inner_dim,
                    self.repa_teacher_dim,
                    kernel_size=3,
                    padding=1,
                )
                .to(dtype=dtype)
                .to(self.repa_proj_device)
            )

            self._repa_capture_enabled = True

            def _repa_hook_fn(module, args, output):
                if self._repa_capture_enabled:
                    self._repa_hidden = output[1]  # 在 dit_device 上

            self._repa_hook_handle = self.dit.transformer_blocks[
                self.repa_layer_idx
            ].register_forward_hook(_repa_hook_fn)

            print(
                f"[iREPA] hooked DiT block[{self.repa_layer_idx}], "
                f"Conv2d proj: {dit_inner_dim} → {self.repa_teacher_dim}"
            )

    @property
    def device(self):  # 主设备 = vlm_device
        return self._device_dtype_tracker.device

    @property
    def dtype(self):
        return self._device_dtype_tracker.dtype

    def train(self, mode: bool = True):
        super().train(mode=mode)
        if not mode:
            self.gradient_checkpointing_disable()
            self._repa_capture_enabled = False
        elif self.config.use_activation_checkpointing:
            self.gradient_checkpointing_enable()
        return self

    def gradient_checkpointing_disable(self):
        self.vlm.gradient_checkpointing_disable()
        self.dit.disable_gradient_checkpointing()
        self.connector.gradient_checkpointing = False

    def gradient_checkpointing_enable(self):
        try:
            self.vlm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self._vlm_checkpoint_requires_input_grad = False
        except TypeError:
            self.vlm.gradient_checkpointing_enable()
            self._vlm_checkpoint_requires_input_grad = True
        self.dit.enable_gradient_checkpointing()
        self.connector.gradient_checkpointing = True

    @torch.no_grad()
    def batch_pixels_to_latents(self, pixels):
        if isinstance(pixels, list):
            pixels = torch.stack(pixels)
        # 显式移到 VAE 所在设备，无论 vlm/dit 如何交换都正确
        pixels = pixels.to(device=self.vae.device, dtype=self.vae.dtype)
        z = self.vae.encode(pixels).latent_dist.sample()
        z = (z - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        return z.to(dtype=self.dtype, device=self.vlm_device)

    def batch_latents_to_pixels(self, z: torch.Tensor):
        assert z.ndim == 4
        # 移到 VAE 所在设备
        z = z.to(device=self.vae.device, dtype=self.vae.dtype)
        z = z / self.vae.config.scaling_factor + self.vae.config.shift_factor
        # 当 VAE 冻结时，用 checkpoint 避免存储 decoder 中间激活（节省 ~800 MiB-1.6 GiB）
        if not any(p.requires_grad for p in self.vae.parameters()):
            return torch_checkpoint(lambda x: self.vae.decode(x).sample, z, use_reentrant=False)
        return self.vae.decode(z).sample

    @torch.no_grad()
    def batch_latents_to_pixels_no_grad(self, z: torch.Tensor):
        assert z.ndim == 4
        z = z.to(device=self.vae.device, dtype=self.vae.dtype)
        z = z / self.vae.config.scaling_factor + self.vae.config.shift_factor
        return self.vae.decode(z).sample

    def forward(self, data, mode="loss", curr_step=None):
        if mode == "loss":
            return self.compute_loss(data_dict=data, curr_step=curr_step)
        raise NotImplementedError(f"mode={mode} is not supported")

    def prepare_forward_input(
        self,
        query_embeds,
        input_ids=None,
        image_embeds=None,
        image_grid_thw=None,
        attention_mask=None,
        past_key_values=None,
    ):
        b, ll, _ = query_embeds.shape

        attention_mask = attention_mask.to(device=self.device, dtype=torch.bool)

        mm_token_type_ids = torch.zeros_like(input_ids)
        if image_grid_thw is not None:
            mm_token_type_ids[input_ids == self.image_token_id] = 1

        position_ids, _ = self.vlm.model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=None,
            second_per_grid_ts=None,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
        )

        last_pos = position_ids[..., -1:]
        query_pos = last_pos + torch.arange(1, ll + 1, device=self.device).view(1, 1, ll)
        position_ids = torch.cat([position_ids, query_pos], dim=-1)

        input_ids = torch.cat([input_ids, input_ids.new_zeros(b, ll)], dim=1).contiguous()
        attention_mask = torch.cat(
            [attention_mask, attention_mask.new_ones(b, ll)], dim=1
        ).contiguous()

        if past_key_values is not None:
            inputs_embeds = query_embeds
            position_ids = position_ids[..., -ll:]
        else:
            ctx_input_ids = input_ids[:, :-ll]
            if image_embeds is None:
                inputs_embeds = self.vlm.get_input_embeddings()(ctx_input_ids)
            else:
                inputs_embeds = torch.zeros(
                    *ctx_input_ids.shape,
                    self.vlm_hidden_size,
                    device=self.device,
                    dtype=self.dtype,
                )
                img_mask = ctx_input_ids == self.image_token_id
                text_mask = ~img_mask
                inputs_embeds[img_mask] = (
                    image_embeds.contiguous().view(-1, self.vlm_hidden_size).to(inputs_embeds.dtype)
                )
                inputs_embeds[text_mask] = self.vlm.get_input_embeddings()(
                    ctx_input_ids[text_mask]
                ).to(inputs_embeds.dtype)
            inputs_embeds = torch.cat([inputs_embeds, query_embeds], dim=1)

        return dict(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )

    def get_semantic_features(self, pixel_values):
        if isinstance(pixel_values, list):
            pixel_values = torch.stack(pixel_values).unsqueeze(1)
        elif pixel_values.dim() == 4:
            pixel_values = pixel_values.unsqueeze(1)
        pixel_values = pixel_values.to(device=self.vlm.device, dtype=self.dtype)

        temporal_patch_size = self.vlm.config.vision_config.temporal_patch_size
        patch_size = self.vlm.config.vision_config.patch_size
        spatial_merge_size = self.vlm.config.vision_config.spatial_merge_size

        remainder = pixel_values.shape[1] % temporal_patch_size
        if remainder != 0:
            repeat = temporal_patch_size - remainder
            pixel_values = torch.cat(
                [pixel_values, pixel_values[:, -1:].repeat(1, repeat, 1, 1, 1)], dim=1
            )

        B, T, C, H, W = pixel_values.shape
        grid_factor = patch_size * spatial_merge_size
        resized_h = max(grid_factor, round(H / grid_factor) * grid_factor)
        resized_w = max(grid_factor, round(W / grid_factor) * grid_factor)
        if resized_h != H or resized_w != W:
            pixel_values = F.interpolate(
                pixel_values.flatten(0, 1),
                size=(resized_h, resized_w),
                mode="bilinear",
                align_corners=False,
            ).view(B, T, C, resized_h, resized_w)
            H, W = resized_h, resized_w

        grid_t = T // temporal_patch_size
        grid_h, grid_w = H // patch_size, W // patch_size

        pixel_values = pixel_values.reshape(B, grid_t, temporal_patch_size, C, H, W)
        pixel_values = pixel_values.reshape(
            B,
            grid_t,
            temporal_patch_size,
            C,
            grid_h // spatial_merge_size,
            spatial_merge_size,
            patch_size,
            grid_w // spatial_merge_size,
            spatial_merge_size,
            patch_size,
        )
        pixel_values = rearrange(
            pixel_values, "b t tp c h m p w n q -> (b t h w m n) (c tp p q)"
        ).contiguous()

        image_grid_thw = torch.tensor(
            [[grid_t, grid_h, grid_w]], device=self.device, dtype=torch.long
        ).expand(B, -1)

        image_outputs = self.vlm.get_image_features(
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            return_dict=True,
        )
        image_embeds = torch.stack(image_outputs.pooler_output, dim=0)

        return image_embeds, image_grid_thw

    def _vlm_forward_and_merge(self, inputs):
        if (
            self.config.use_activation_checkpointing
            and self._vlm_checkpoint_requires_input_grad
            and "inputs_embeds" in inputs
        ):
            inputs["inputs_embeds"].requires_grad_(True)
        self._vlm_hidden_dict.clear()
        self.vlm.model(**inputs, use_cache=False, output_hidden_states=False, return_dict=True)
        merged = torch.cat([self._vlm_hidden_dict[i] for i in self._vlm_selected_hs], dim=-1)
        self._vlm_hidden_dict.clear()

        return self.connector(merged.to(dtype=self.dtype))

    def compute_loss(self, data_dict, curr_step):
        tasks = data_dict["tasks"]
        weights = [data_dict["task_weights"][t] for t in tasks]
        task = random.choices(tasks, weights=weights, k=1)[0]
        task_dict = data_dict[task]

        losses = self.image2image_loss(
            task_dict,
            soar_lambda=self.soar_lambda,
            pixel_lambda=self.pixel_lambda,
            return_dict=True,
        )

        base_key = f"loss_{task}"

        loss_dict = {
            base_key: losses["loss"],
            f"{base_key}_diff_log": losses["loss_diff_log"],
            f"{base_key}_soar_log": losses["loss_soar_log"],
            f"{base_key}_pixel_log": losses["loss_pixel_log"],
            f"{base_key}_repa_log": losses["loss_repa_log"],
            f"{base_key}_fusion_log": losses["loss_fusion_log"],
            f"{base_key}_fusion_intensity_log": losses["loss_fusion_intensity_log"],
            f"{base_key}_fusion_grad_log": losses["loss_fusion_grad_log"],
            f"{base_key}_fusion_chroma_log": losses["loss_fusion_chroma_log"],
        }
        return loss_dict

    @torch.no_grad()
    def prepare_image2image_prompts(self, texts, imgs_seqlens, **kwargs):
        prompts = []
        template = self.config.prompt_template["INSTRUCTION"]
        refine_template = self.config.prompt_template["REFINE_INSTRUCTION"]
        for text, img_lens in zip(texts, imgs_seqlens):
            message = ""
            for img_len in img_lens[:2]:
                message += (
                    self.config.prompt_template["IMG_START_TOKEN"]
                    + self.config.prompt_template["IMG_CONTEXT_TOKEN"] * img_len
                    + self.config.prompt_template["IMG_END_TOKEN"]
                )
            pmpt = template.format(input=f"{message}\n{text}")
            for img_len in img_lens[2:]:
                message = (
                    self.config.prompt_template["IMG_START_TOKEN"]
                    + self.config.prompt_template["IMG_CONTEXT_TOKEN"] * img_len
                    + self.config.prompt_template["IMG_END_TOKEN"]
                )
                pmpt += refine_template.format(input=f"{message}\nThis the fusion image.")
                pmpt += template.format(
                    input="Compare the fusion image with source images, refine the fusion image."
                )

            prompts.append(pmpt)
        return self.tokenizer(
            prompts,
            add_special_tokens=True,
            return_tensors="pt",
            padding=True,
            padding_side="left",
        ).to(self.device)

    def print_seqs_part_lens(self, tokens):
        img_token_mask = tokens == self.image_token_id
        img_token_lens = img_token_mask.sum(dim=-1)
        seq_len = tokens.shape[-1]
        text_token_lens = seq_len - img_token_lens
        print(f"max_text_length: {self.max_text_length}, seq_len: {seq_len}")
        for i, (img_len, txt_len) in enumerate(
            zip(img_token_lens.tolist(), text_token_lens.tolist())
        ):
            print(f"  sample {i}: img_tokens={img_len}, text_tokens={txt_len}")

    def image2image_loss(self, data_dict, soar_lambda, pixel_lambda, return_dict=False):
        pixel_values_src = data_dict["pixel_values_src"]

        pixel_values_src = pixel_values_src.to(self.vlm_device)
        data_dict["pixel_values"] = data_dict["pixel_values"].to(self.vlm_device)

        b, max_n, c, h, w = pixel_values_src.shape

        src_mask = data_dict.get("src_mask", None)
        if src_mask is not None:
            src_mask = src_mask.to(self.vlm_device)
            num_refs = src_mask.sum(dim=1).tolist()
            valid_mask = src_mask.nonzero(as_tuple=False)
            valid_src = pixel_values_src[valid_mask[:, 0], valid_mask[:, 1]]
        else:
            num_refs = [max_n] * b
            valid_src = pixel_values_src.view(b * max_n, c, h, w)

        image_latents = self.batch_pixels_to_latents(data_dict["pixel_values"])
        flat_src_latents = self.batch_pixels_to_latents(valid_src)
        image_latents_src = list(torch.split(flat_src_latents, num_refs))
        with torch.no_grad():
            image_embeds, image_grid_thw = self.get_semantic_features(valid_src)
        seq_len = image_embeds.shape[1]

        texts = [
            self.config.prompt_template["CFG"] if random.random() < self.unconditional else t
            for t in data_dict["texts"]
        ]
        imgs_seqlens = [[seq_len] * n for n in num_refs]
        text_inputs = self.prepare_image2image_prompts(texts, imgs_seqlens)
        if self.truncate_warning:
            self.print_seqs_part_lens(text_inputs.input_ids)
            self.truncate_warning = False

        query_emb = self.meta_queries.weight[None].expand(b, -1, -1)

        inputs = self.prepare_forward_input(
            query_embeds=query_emb,
            image_embeds=image_embeds,
            image_grid_thw=image_grid_thw,
            **text_inputs,
        )

        pooled_out, seq_out = self._vlm_forward_and_merge(inputs)

        batch_base_loss, model_pred, noisy_input, sigmas, noise, timesteps = self.compute_diff_loss(
            model_input=image_latents,
            pooled_prompt_embeds=pooled_out,
            prompt_embeds=seq_out,
            model_target=image_latents,
            cond_input=image_latents_src,
            return_internal=True,
        )
        total_batch_loss = self.diffusion_loss_weight * batch_base_loss

        # Pre-initialize to guard against UnboundLocalError if lambda == 0
        soar_loss = torch.zeros(1, device=self.device, dtype=self.dtype)
        pixel_loss = torch.zeros(1, device=self.device, dtype=self.dtype)
        fusion_loss = torch.zeros(1, device=self.device, dtype=self.dtype)
        fusion_logs = {
            "fusion_intensity": torch.zeros(1, device=self.device, dtype=self.dtype),
            "fusion_grad": torch.zeros(1, device=self.device, dtype=self.dtype),
            "fusion_chroma": torch.zeros(1, device=self.device, dtype=self.dtype),
            "fusion_total": torch.zeros(1, device=self.device, dtype=self.dtype),
        }

        if soar_lambda > 0:
            soar_N = 1

            with torch.no_grad():
                uncond_texts = [self.config.prompt_template["CFG"]] * b
                text_inputs_uncond = self.prepare_image2image_prompts(uncond_texts, imgs_seqlens)

                inputs_uncond = self.prepare_forward_input(
                    query_embeds=query_emb,
                    image_embeds=image_embeds,
                    image_grid_thw=image_grid_thw,
                    **text_inputs_uncond,
                )

                uncond_pooled_out, uncond_seq_out = self._vlm_forward_and_merge(inputs_uncond)
            soar_loss = self.compute_soar_loss(
                image_latents,
                noisy_input,
                model_pred,
                sigmas,
                noise,
                timesteps,
                pooled_out,
                seq_out,
                uncond_pooled_embeds=uncond_pooled_out,
                uncond_prompt_embeds=uncond_seq_out,
                cond_input=image_latents_src,
                soar_N=soar_N,
            )
            total_batch_loss = (total_batch_loss + soar_lambda * soar_loss) / (
                1.0 + soar_lambda * soar_N
            )
            del uncond_pooled_out, uncond_seq_out, inputs_uncond, text_inputs_uncond

        if pixel_lambda > 0:
            pixel_values = data_dict.get("pixel_values")
            if isinstance(pixel_values, list):
                pixel_values = torch.stack(pixel_values)
            pixel_loss = self.compute_pixel_loss(noisy_input, model_pred, sigmas, pixel_values)
            total_batch_loss += pixel_lambda * pixel_loss

        if self.fusion_loss_enabled and "pixel_values_ir" in data_dict:
            clean_vi = data_dict["pixel_values"]
            clean_ir = data_dict["pixel_values_ir"].to(self.vlm_device)
            fusion_loss, fusion_logs = self.compute_fusion_loss(
                noisy_input, model_pred, sigmas, clean_vi, clean_ir
            )
            total_batch_loss += self.fusion_lambda * fusion_loss

        repa_loss = torch.zeros(1, device=self.device, dtype=self.dtype)
        if self.repa_lambda > 0 and self._repa_hidden is not None:
            first_idx = [0] + list(accumulate(num_refs[:-1]))
            teacher_feats = image_embeds[first_idx]
            teacher_thw = image_grid_thw[first_idx]
            repa_loss = self.compute_repa_loss(
                teacher_features=teacher_feats,
                latent_h=image_latents.shape[-2],
                latent_w=image_latents.shape[-1],
                image_grid_thw=teacher_thw,
            )
            total_batch_loss = total_batch_loss + self.repa_lambda * repa_loss

        del image_embeds, image_grid_thw, image_latents_src
        del noisy_input, model_pred, sigmas, noise, timesteps

        if return_dict:
            # 辅助函数：统一转换为剥离计算图的均值标量，防止外层误算梯度
            def _to_scalar(v):
                return v.mean().detach() if isinstance(v, torch.Tensor) else v

            return {
                "loss": total_batch_loss.mean(),  # 只有这个主 Loss 保留梯度计算图
                "loss_diff_log": _to_scalar(batch_base_loss),
                "loss_soar_log": _to_scalar(soar_loss),
                "loss_pixel_log": _to_scalar(pixel_loss),
                "loss_repa_log": _to_scalar(repa_loss),
                "loss_fusion_log": _to_scalar(fusion_logs["fusion_total"]),
                "loss_fusion_intensity_log": _to_scalar(fusion_logs["fusion_intensity"]),
                "loss_fusion_grad_log": _to_scalar(fusion_logs["fusion_grad"]),
                "loss_fusion_chroma_log": _to_scalar(fusion_logs["fusion_chroma"]),
            }
        return total_batch_loss.mean()

    def get_sigmas(self, timesteps, n_dim=4):
        sigmas = self.scheduler.sigmas.to(device=self.vlm_device, dtype=self.dtype)
        schedule_timesteps = self.scheduler.timesteps.to(self.vlm_device)
        timesteps = timesteps.to(self.vlm_device)

        matches = schedule_timesteps.unsqueeze(0) == timesteps.unsqueeze(1)
        step_indices = matches.long().argmax(dim=1)
        sigma = sigmas[step_indices].flatten()
        while sigma.ndim < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def compute_diff_loss(
        self,
        model_input,
        pooled_prompt_embeds,
        prompt_embeds,
        model_target=None,
        cond_input=None,
        return_internal=False,
    ):
        model_input = model_input.to(self.dit_device, dtype=self.dtype)
        model_target = (
            model_input
            if model_target is None
            else model_target.to(self.dit_device, dtype=self.dtype)
        )
        noise = torch.randn_like(model_input)

        bsz = model_input.shape[0]
        u = compute_density_for_timestep_sampling(
            weighting_scheme=self.weighting_scheme,
            batch_size=bsz,
            logit_mean=self.logit_mean,
            logit_std=self.logit_std,
        )

        if self.scheduler.config.use_dynamic_shifting:
            seq_len = (model_input.shape[-2] * model_input.shape[-1]) // (
                self.dit.config.patch_size**2
            )
            image_seq_lens = torch.full((bsz,), seq_len, dtype=self.dtype, device=self.dit_device)
            mu = calculate_shift(
                image_seq_lens,
                self.scheduler.config.get("base_image_seq_len", 256),
                self.scheduler.config.get("max_image_seq_len", 4096),
                self.scheduler.config.get("base_shift", 0.5),
                self.scheduler.config.get("max_shift", 1.15),
            )
            if self.scheduler.config.time_shift_type == "exponential":
                shift = torch.exp(mu)
            elif self.scheduler.config.time_shift_type == "linear":
                shift = mu
            else:
                raise NotImplementedError
            sigmas = u.to(dtype=self.dtype, device=self.dit_device)
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
            timesteps = sigmas * self.scheduler.config.num_train_timesteps
            sigmas = sigmas.view(-1, 1, 1, 1)
        else:
            indices = (u * self.scheduler.config.num_train_timesteps).long()
            timesteps = self.scheduler.timesteps[indices].to(device=self.dit_device)
            sigmas = self.get_sigmas(timesteps, n_dim=model_input[0].ndim + 1)
            sigmas = sigmas.to(self.dit_device)

        noisy_input = (1.0 - sigmas) * model_input + sigmas * noise

        self._repa_capture_enabled = True
        if cond_input is not None:
            cond_input = (
                [c.to(self.dit_device) for c in cond_input]
                if isinstance(cond_input, list)
                else cond_input.to(self.dit_device)
            )
        model_pred = self.dit(
            hidden_states=noisy_input,
            cond_hidden_states=cond_input,
            encoder_hidden_states=prompt_embeds.to(self.dit_device),
            pooled_projections=pooled_prompt_embeds.to(self.dit_device),
            timestep=timesteps,
            return_dict=False,
        )[0]
        self._repa_capture_enabled = False

        weighting = compute_loss_weighting_for_sd3(
            weighting_scheme=self.weighting_scheme, sigmas=sigmas
        )
        target = noise - model_target
        batch_loss_base = (weighting * (model_pred - target) ** 2).view(bsz, -1).mean(dim=1)

        if return_internal:
            return (
                batch_loss_base.to(self.vlm_device),
                model_pred,
                noisy_input,
                sigmas,
                noise,
                timesteps,
            )
        return batch_loss_base.to(self.vlm_device)

    def compute_soar_loss(
        self,
        model_input,
        noisy_input,
        model_pred,
        sigmas,
        noise,
        timesteps,
        pooled_prompt_embeds,
        prompt_embeds,
        uncond_pooled_embeds,
        uncond_prompt_embeds,
        cond_input=None,
        soar_cfg_scale=4.5,
        soar_N=1,
    ):
        bsz = model_input.shape[0]
        loss_corr_sum = 0.0

        ni_d = noisy_input
        mp_d = model_pred
        sig_d = sigmas
        noise_d = noise
        ts_d = timesteps
        mi_d = model_input.to(self.dit_device)
        if cond_input is not None:
            cond_d = (
                [c.to(self.dit_device) for c in cond_input]
                if isinstance(cond_input, list)
                else cond_input.to(self.dit_device)
            )
        else:
            cond_d = None

        with torch.no_grad():
            v_uncond = self.dit(
                hidden_states=ni_d,
                cond_hidden_states=cond_d,
                encoder_hidden_states=uncond_prompt_embeds.to(self.dit_device),
                pooled_projections=uncond_pooled_embeds.to(self.dit_device),
                timestep=ts_d,
                return_dict=False,
            )[0]

            v_cfg = v_uncond + soar_cfg_scale * (mp_d - v_uncond)
            step_size = 1.0 / self.scheduler.config.num_train_timesteps
            sigmas_t1 = torch.clamp(sig_d - step_size, min=0.0)
            z_hat_t1 = ni_d + (sigmas_t1 - sig_d) * v_cfg

        for _ in range(soar_N):
            alpha = torch.rand((bsz, 1, 1, 1), device=self.dit_device, dtype=self.dtype)
            sigmas_t_prime = (1.0 - alpha) * sigmas_t1 + alpha * 1.0
            z_sigma_t_prime = (1.0 - alpha) * z_hat_t1 + alpha * noise_d
            timesteps_t_prime = sigmas_t_prime.view(-1) * self.scheduler.config.num_train_timesteps

            v_off = self.dit(
                hidden_states=z_sigma_t_prime.to(dtype=self.dtype),
                cond_hidden_states=cond_d,
                encoder_hidden_states=prompt_embeds.to(self.dit_device),
                pooled_projections=pooled_prompt_embeds.to(self.dit_device),
                timestep=timesteps_t_prime.to(dtype=ts_d.dtype),
                return_dict=False,
            )[0]

            v_corr = ((z_sigma_t_prime - mi_d) / sigmas_t_prime).detach()
            weighting_aux = compute_loss_weighting_for_sd3(
                weighting_scheme=self.weighting_scheme, sigmas=sigmas_t_prime
            )
            loss_corr_sum += (weighting_aux * (v_off - v_corr) ** 2).view(bsz, -1).mean(dim=1)

        return loss_corr_sum.to(self.vlm_device)

    def compute_pixel_loss(self, noisy_input, model_pred, sigmas, target_pixels):

        noisy_input = noisy_input.to(device=self.pixel_loss_device)
        model_pred = model_pred.to(device=self.pixel_loss_device)
        sigmas = sigmas.to(device=self.pixel_loss_device)
        target_pixels = target_pixels.to(device=self.pixel_loss_device)

        pred_z0 = noisy_input - sigmas * model_pred
        pred_pixels = self.batch_latents_to_pixels(pred_z0).to(
            self.pixel_loss_device, dtype=self.dtype
        )

        with torch.amp.autocast("cuda", enabled=False):
            pred_pixels = (pred_pixels + 1) / 2
            target_pixels = (target_pixels + 1) / 2
            loss_pixel = self.pixel_model(pred_pixels, target_pixels)[0]

        loss_pixel = loss_pixel.to(dtype=self.dtype, device=self.pixel_loss_device)
        return loss_pixel.to(self.vlm_device)

    def compute_fusion_loss(self, noisy_input, model_pred, sigmas, clean_vi, clean_ir):
        noisy_input = noisy_input.to(device=self.pixel_loss_device)
        model_pred = model_pred.to(device=self.pixel_loss_device)
        sigmas = sigmas.to(device=self.pixel_loss_device)
        clean_vi = clean_vi.to(device=self.pixel_loss_device)
        clean_ir = clean_ir.to(device=self.pixel_loss_device)

        pred_z0 = noisy_input - sigmas * model_pred
        pred_pixels = self.batch_latents_to_pixels(pred_z0).to(
            self.pixel_loss_device, dtype=self.dtype
        )

        with torch.amp.autocast("cuda", enabled=False):
            loss, logs = self.fusion_loss_model(pred_pixels, clean_vi, clean_ir)

        loss = loss.to(dtype=self.dtype, device=self.vlm_device)
        logs = {
            key: value.to(dtype=self.dtype, device=self.vlm_device) for key, value in logs.items()
        }
        return loss, logs

    def compute_repa_loss(self, teacher_features, latent_h, latent_w, image_grid_thw):
        if self._repa_hidden is None:
            return torch.zeros(1, device=self.repa_proj_device, dtype=self.dtype)

        patch_size = self.dit.config.patch_size
        H_p = latent_h // patch_size
        W_p = latent_w // patch_size
        N_p = H_p * W_p
        B = teacher_features.shape[0]

        dit_h = self._repa_hidden[:B, :N_p].contiguous().to(self.repa_proj_device)
        self._repa_hidden = None

        D_dit = dit_h.shape[-1]
        h_grid = dit_h.view(B, H_p, W_p, D_dit).permute(0, 3, 1, 2).contiguous()
        proj = self.repa_proj(h_grid)
        proj = proj.permute(0, 2, 3, 1).reshape(B, N_p, -1)

        y = teacher_features[:B].to(self.repa_proj_device)
        y = y - y.mean(dim=1, keepdim=True)
        y = y / (y.std(dim=1, keepdim=True) + 1e-6)

        L_t = y.shape[1]
        if L_t != N_p:
            merge = self.vlm.config.vision_config.spatial_merge_size
            gH = int(image_grid_thw[0, 1].item()) // merge
            gW = int(image_grid_thw[0, 2].item()) // merge
            if gH * gW != L_t:
                gH = gW = max(1, int(L_t**0.5))
            y_grid = y.view(B, gH, gW, -1).permute(0, 3, 1, 2)
            y_grid = F.interpolate(y_grid, size=(H_p, W_p), mode="bilinear", align_corners=False)
            y = y_grid.permute(0, 2, 3, 1).reshape(B, N_p, -1)

        proj_n = F.normalize(proj, dim=-1)
        y_n = F.normalize(y, dim=-1)
        loss = 1.0 - (proj_n * y_n).sum(dim=-1)
        return loss.mean().to(self.vlm_device)

    @torch.no_grad()
    def generate(
        self,
        prompt,
        cfg_prompt=None,
        pixel_values_src=None,
        guidance_scale=4.5,
        c2fg_lambda=None,
        visible_guidance_scale=None,
        infrared_guidance_scale=None,
        num_inference_steps=50,
        generator=None,
        progress_bar=True,
        **kwargs,
    ):
        """Generate images with text CFG during denoising.

        ``visible_guidance_scale`` and ``infrared_guidance_scale`` are accepted
        for backward compatibility; modality CFG is not implemented in this path.
        """
        self._repa_capture_enabled = False
        b = len(prompt)
        ignored_options = {"tile_size", "tile_stride"}
        unsupported = set(kwargs) - ignored_options
        if unsupported:
            raise TypeError("generate() got unsupported options: " + ", ".join(sorted(unsupported)))

        if pixel_values_src is not None:
            ref_h, ref_w = pixel_values_src[0][0].shape[-2:]
            pixel_values_src = [
                [img.to(device=self.device, dtype=self.dtype) for img in refs]
                for refs in pixel_values_src
            ]
            all_src = [img for refs in pixel_values_src for img in refs]
            image_embeds, image_grid_thw = self.get_semantic_features(all_src)
            num_refs = [len(r) for r in pixel_values_src]
            seq_len = image_embeds.shape[1]
            imgs_seqlens = [[seq_len] * n for n in num_refs]

            flat_src_latents = self.batch_pixels_to_latents(all_src)
            cond_latents = list(torch.split(flat_src_latents, num_refs))
        else:
            raise ValueError("pixel_values_src required")

        latent_channels = self.vae.config.latent_channels
        vae_down = 2 ** (len(self.vae.config.block_out_channels) - 1)
        latent_h, latent_w = ref_h // vae_down, ref_w // vae_down
        noise_shape = (b, latent_channels, latent_h, latent_w)
        latents_d = torch.randn(
            noise_shape,
            generator=generator,
            device=self.dit_device,
            dtype=self.dtype,
        )

        scheduler = type(self.scheduler).from_config(self.scheduler.config)
        scheduler_kwargs = {}
        if scheduler.config.get("use_dynamic_shifting", None):
            _, _, latent_h, latent_w = latents_d.shape
            image_seq_len = (latent_h // self.dit.config.patch_size) * (
                latent_w // self.dit.config.patch_size
            )
            scheduler_kwargs["mu"] = calculate_shift(
                image_seq_len,
                scheduler.config.get("base_image_seq_len", 256),
                scheduler.config.get("max_image_seq_len", 4096),
                scheduler.config.get("base_shift", 0.5),
                scheduler.config.get("max_shift", 1.16),
            )

        timesteps, num_inference_steps = retrieve_timesteps(
            scheduler,
            num_inference_steps,
            self.dit_device,
            **scheduler_kwargs,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * scheduler.order, 0)

        do_cfg = guidance_scale > 1.0
        has_c2fg = c2fg_lambda is not None and c2fg_lambda > 0

        # ── Encode conditional (prompt) ──────────────────────────
        text_inputs = self.prepare_image2image_prompts(prompt, imgs_seqlens)
        text_inputs["image_embeds"] = image_embeds
        text_inputs["image_grid_thw"] = image_grid_thw
        query_emb = self.meta_queries.weight[None].expand(b, -1, -1)
        inputs = self.prepare_forward_input(query_embeds=query_emb, **text_inputs)
        pooled_cond, seq_cond = self._vlm_forward_and_merge(inputs)

        # ── Encode unconditional (cfg_prompt) ────────────────────
        if do_cfg:
            if cfg_prompt is None:
                cfg_prompt = [self.config.prompt_template["CFG"]] * b
            cfg_text_inputs = self.prepare_image2image_prompts(cfg_prompt, imgs_seqlens)
            cfg_text_inputs["image_embeds"] = image_embeds
            cfg_text_inputs["image_grid_thw"] = image_grid_thw
            cfg_inputs = self.prepare_forward_input(query_embeds=query_emb, **cfg_text_inputs)
            pooled_uncond, seq_uncond = self._vlm_forward_and_merge(cfg_inputs)

            # Align sequence lengths
            T_c, T_u = seq_cond.shape[1], seq_uncond.shape[1]
            if T_c != T_u:
                T_max = max(T_c, T_u)
                if T_c < T_max:
                    pad = torch.zeros(
                        b,
                        T_max - T_c,
                        seq_cond.shape[-1],
                        device=seq_cond.device,
                        dtype=seq_cond.dtype,
                    )
                    seq_cond = torch.cat([seq_cond, pad], dim=1)
                if T_u < T_max:
                    pad = torch.zeros(
                        b,
                        T_max - T_u,
                        seq_uncond.shape[-1],
                        device=seq_uncond.device,
                        dtype=seq_uncond.dtype,
                    )
                    seq_uncond = torch.cat([seq_uncond, pad], dim=1)

            # Concat [uncond, cond] for batched DiT forward
            seq_embeds = torch.cat([seq_uncond, seq_cond], dim=0)
            pooled_embeds = torch.cat([pooled_uncond, pooled_cond], dim=0)
            cond_latents_d = [lat.to(self.dit_device) for lat in cond_latents] * 2
        else:
            seq_embeds = seq_cond
            pooled_embeds = pooled_cond
            cond_latents_d = [lat.to(self.dit_device) for lat in cond_latents]

        latents = latents_d
        with tqdm(total=num_inference_steps, disable=not progress_bar) as pbar:
            for i, t in enumerate(timesteps):
                latent_model_input = torch.cat([latents] * 2, dim=0) if do_cfg else latents
                timestep = t.expand(latent_model_input.shape[0])

                noise_pred = self.dit(
                    hidden_states=latent_model_input,
                    cond_hidden_states=cond_latents_d,
                    timestep=timestep,
                    encoder_hidden_states=seq_embeds.to(self.dit_device),
                    pooled_projections=pooled_embeds.to(self.dit_device),
                    return_dict=False,
                )[0]

                if do_cfg:
                    noise_u, noise_c = noise_pred.chunk(2)
                    if has_c2fg:
                        progress = i / max(len(timesteps) - 1, 1)
                        gs = guidance_scale * math.exp(c2fg_lambda * progress)
                    else:
                        gs = guidance_scale
                    noise_pred = noise_u + gs * (noise_c - noise_u)

                latents_dtype = latents.dtype
                latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                if latents.dtype != latents_dtype:
                    latents = latents.to(latents_dtype)

                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % scheduler.order == 0
                ):
                    pbar.update()

        return self.batch_latents_to_pixels_no_grad(latents.to(self.vlm_device)).clamp(-1, 1)
