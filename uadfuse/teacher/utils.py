import random
import textwrap

import torch
from PIL import Image, ImageDraw, ImageFont


def paired_random_crop(images, size):
    """
    对一组多模态图像进行位置完全对齐的随机裁剪。

    :param images: 包含多个 PIL Image 的列表，例如 [vis_img, ir_img, target_img]
    :param size: int 或 tuple (target_height, target_width)
    :return: 裁剪后相同大小的 PIL Image 列表
    """
    if not images:
        return images

    # 解析目标尺寸
    if isinstance(size, int):
        target_h = target_w = size
    else:
        target_h, target_w = size

    # 以组内第一张图像的尺寸为基准
    w, h = images[0].size

    # 如果原图刚好等于目标尺寸，直接返回
    if w == target_w and h == target_h:
        return images

    # 防止目标尺寸大于原图尺寸导致越界报错
    crop_w = min(target_w, w)
    crop_h = min(target_h, h)

    # 随机生成同一个裁剪框的左上角坐标
    x0 = random.randint(0, w - crop_w)
    y0 = random.randint(0, h - crop_h)
    x1 = x0 + crop_w
    y1 = y0 + crop_h

    # 对传入的每一张图像应用完全相同的裁剪框
    cropped_images = [img.crop((x0, y0, x1, y1)) for img in images]

    return cropped_images


def tensor_to_pil(z):
    """
    将 PyTorch Tensor 转换为 PIL Image。
    注意：输入 Tensor 的 shape 应为 [C, H, W]，如果原来是 [N, C, H, W]，需要在外部遍历。
    """
    # denomalized = (z * 0.5 + 0.5).clamp(0, 1)
    # np_img = (denomalized * 255.0).cpu().permute(1, 2, 0).byte().numpy()
    if z.ndim == 4:
        z = z[0]
    np_img = torch.clamp(127.5 * z.cpu().float() + 128.0, 0, 255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(np_img)


# 辅助拼接函数：横向拼接一行
def concat_row(images_list):
    total_width = sum(img.size[0] for img in images_list)
    max_height = max(img.size[1] for img in images_list)
    concat_img = Image.new("RGB", (total_width, max_height))
    x_offset = 0
    for img in images_list:
        concat_img.paste(img, (x_offset, 0))
        x_offset += img.size[0]
    return concat_img


# 辅助绘图函数：文本转图像
def draw_text_image(text_content, prefix="Prompt", ref_w=256, ref_h=256):
    img = Image.new("RGB", (ref_w, ref_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    wrap_width = max(20, ref_w // 12)
    wrapped_text = "\n".join(textwrap.wrap(f"[{prefix}]\n{text_content}", width=wrap_width))
    try:
        font = ImageFont.load_default(size=18)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((20, 20), wrapped_text, fill=(0, 0, 0), font=font, spacing=8)
    return img


def assemble_grid(ref_imgs, txt_imgs, gen_imgs, gt_imgs=None):
    show_gt = gt_imgs is not None
    num_cols = 3 if show_gt else 2
    if show_gt:
        ref_w, ref_h = gt_imgs[0].size
    else:
        ref_w, ref_h = ref_imgs[0].size
    blank = Image.new("RGB", (ref_w, ref_h), color=(255, 255, 255))

    # 第一行：参考图
    first_row = list(ref_imgs)
    if len(first_row) < num_cols:
        first_row = [blank] * (num_cols - len(first_row)) + first_row
    else:
        first_row = first_row[:num_cols]
    rows = [concat_row(first_row)]

    # 后续行
    for idx, (gen, txt) in enumerate(zip(gen_imgs, txt_imgs)):
        row_imgs = [txt, gen]
        if show_gt:
            row_imgs.append(gt_imgs[idx])
        rows.append(concat_row(row_imgs))

    total_height = sum(r.size[1] for r in rows)
    max_width = max(r.size[0] for r in rows)
    final_img = Image.new("RGB", (max_width, total_height))
    y_offset = 0
    for r in rows:
        final_img.paste(r, (0, y_offset))
        y_offset += r.size[1]

    return final_img


def summarize_model_children(model):
    rows = []
    for attr, child in model.named_children():
        params = list(child.parameters())
        buffers = list(child.buffers())

        total_params = sum(p.numel() for p in params) / 1_000_000
        learnable_params = sum(p.numel() for p in params if p.requires_grad) / 1_000_000

        if params:
            device = params[0].device
        elif buffers:
            device = buffers[0].device
        else:
            device = "n/a"

        rows.append(
            [
                attr,
                type(child).__name__,
                f"{total_params:.2f}",
                f"{learnable_params:.2f}",
                f"{device}",
            ]
        )
    return rows
