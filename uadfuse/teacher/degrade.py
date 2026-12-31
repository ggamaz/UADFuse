"""Synthesize paired degraded views from a clean image collection."""

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

from uadfuse.manifest import (
    DEFAULT_PROMPT,
    index_directory,
    relative_path,
    write_records,
)


def disk_kernel(radius):
    """Simple hard-edge disk kernel (kept for compatibility)."""
    size = 2 * radius + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    mask = x**2 + y**2 <= radius**2
    kernel[mask] = 1.0
    kernel /= kernel.sum()
    return kernel


def defocus_kernel(kernel_size):
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size < 3:
        kernel_size = 3

    radius = kernel_size // 2

    # Aperture blade count: 5-9, weighted toward 7 (most common)
    # Wide open: effectively circular (many-blade approximation)
    # Stopped down: polygonal becomes visible
    n_blades = random.choice([5, 6, 7, 7, 7, 8, 9, 0])
    use_circular = n_blades == 0  # ~12.5% chance: nearly-circular (lens wide open)

    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    dist = np.sqrt(x.astype(np.float32) ** 2 + y.astype(np.float32) ** 2)

    if use_circular or n_blades < 5:
        # Circular aperture (wide open or many-blade lens)
        poly_r = radius * 0.96
        edge_dist = poly_r - dist  # positive inside, negative outside
    else:
        angle = np.arctan2(y.astype(np.float32), x.astype(np.float32))
        rotation = random.uniform(0, 2 * np.pi)
        angle_rot = angle - rotation

        # Fold angle into one sector [-π/n, π/n]
        half_sector = np.pi / n_blades
        angle_folded = np.mod(angle_rot + half_sector, 2 * half_sector) - half_sector

        # Distance from center to polygon edge at each angle
        # Circumradius → apothem modulation
        poly_r = radius * 0.95
        safe_cos = np.maximum(np.abs(np.cos(angle_folded)), 1e-6)
        edge_at_angle = poly_r * np.cos(half_sector) / safe_cos
        edge_dist = edge_at_angle - dist

    # Soft edge: sigmoid transition at the aperture boundary
    # Wider kernels get proportionally softer edges (more visible aberration)
    edge_width = max(1.2, radius * 0.18)
    mask = 1.0 / (1.0 + np.exp(-edge_dist / (edge_width * 0.35)))

    # Slight Gaussian blur to polish polygon vertices and simulate diffraction
    blur_sigma = max(0.5, radius * 0.06)
    if blur_sigma > 0.3:
        blur_k = max(3, int(blur_sigma * 4) | 1)
        mask = cv2.GaussianBlur(mask.astype(np.float32), (blur_k, blur_k), blur_sigma)

    # Spherical aberration brightness profile
    # Most lenses have under-corrected SA: center-bright, gradual edge falloff
    dist_norm = np.clip(dist / max(radius, 1), 0, 1)

    if random.random() < 0.15:
        # Over-corrected SA: subtle bright ring near edge ("donut bokeh")
        ring_pos = 0.82
        ring_width = 0.12
        brightness = 0.75 + 0.35 * np.exp(-0.5 * ((dist_norm - ring_pos) / ring_width) ** 2)
    else:
        # Under-corrected SA: center-bright, soft falloff (most common)
        brightness = 1.0 - 0.35 * dist_norm**1.6
        brightness = np.clip(brightness, 0.55, 1.0)

    kernel = mask * brightness
    kernel_sum = kernel.sum()
    if kernel_sum > 1e-10:
        kernel /= kernel_sum

    return kernel.astype(np.float32)


def radial_mask(h, w, cx, cy, radius, feather=0.3):
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    feather_w = radius * feather
    return np.clip((radius + feather_w - dist) / max(feather_w, 1e-8), 0, 1).astype(np.float32)


def vignette(h, w, intensity=0.4):
    y, x = np.ogrid[:h, :w]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    dist = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2)
    return (1 - intensity * np.clip(dist, 0, 1) ** 2).astype(np.float32)


def _screen_f(a, b, alpha=1.0):
    blended = 1.0 - (1.0 - a) * (1.0 - b)
    return a * (1 - alpha) + blended * alpha


def _fbm_noise(h, w, short, octaves=3, base_div=50, blur_div=10):
    """FBM 分形噪声，归一化到 [-1, 1]，用于有机暗区/明暗不均"""
    fbm = np.zeros((h, w), dtype=np.float32)
    base_freq = max(short // base_div, 3)
    for i in range(octaves):
        freq = base_freq * (2**i)
        amp = 1.0 / (2**i)
        small_h = max(h // freq, 3)
        small_w = max(w // freq, 3)
        layer = np.random.randn(small_h, small_w).astype(np.float32)
        layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)
        fbm += layer * amp
    blur_k = short // blur_div
    if blur_k % 2 == 0:
        blur_k += 1
    fbm = cv2.GaussianBlur(fbm, (max(blur_k, 3), max(blur_k, 3)), 0)
    return fbm / (np.abs(fbm).max() + 1e-8)


def detect_lights(img, thresh=235, max_n=4):
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    max_area = H * W * 0.08
    lights = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 20 or area > max_area:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        x, y, w_box, h_box = cv2.boundingRect(c)
        fill_ratio = area / max(w_box * h_box, 1)
        aspect = max(w_box, h_box) / max(min(w_box, h_box), 1)
        if fill_ratio < 0.12 or aspect > 6.0:
            continue
        brightness = float(np.percentile(gray[y : y + h_box, x : x + w_box], 90))
        perimeter = cv2.arcLength(c, True)
        compactness = 4 * np.pi * area / (perimeter**2 + 1e-6)
        score = brightness * (0.5 + 0.5 * compactness)
        lights.append(
            dict(pos=(cx, cy), size=max(w_box, h_box), brightness=brightness, score=score)
        )
    lights.sort(key=lambda x: x["score"], reverse=True)
    return lights[:max_n]


def preserve_light_cores(original, degraded, lights, core_scale=0.55):
    """Keep the physical light source visible while leaving exaggerated flare around it."""
    if not lights:
        return degraded

    H, W = original.shape[:2]
    original_f = original.astype(np.float32) / 255.0
    degraded_f = degraded.astype(np.float32) / 255.0
    lum = 0.114 * original_f[:, :, 0] + 0.587 * original_f[:, :, 1] + 0.299 * original_f[:, :, 2]
    highlight_core = np.clip((lum - 0.55) / 0.30, 0, 1)

    mask = np.zeros((H, W), dtype=np.float32)
    for L in lights:
        lx, ly = L["pos"]
        radius = max(2.5, float(L["size"]) * core_scale)
        source_region = radial_mask(H, W, lx, ly, radius, feather=0.35)
        mask = np.maximum(mask, source_region * highlight_core)

    blur_sigma = max(0.6, min(H, W) * 0.0025)
    mask = cv2.GaussianBlur(mask, (0, 0), blur_sigma)
    mask = np.clip(mask, 0, 1)[:, :, None]

    source_core = np.maximum(original_f, degraded_f * 0.65)
    restored = degraded_f * (1.0 - mask) + source_core * mask
    return np.clip(np.round(restored * 255), 0, 255).astype(np.uint8)


def add_aperture_ghosts(composite, lights, H, W, strength=1.0):
    cx_frame, cy_frame = W / 2.0, H / 2.0
    result = composite.copy()

    for L in lights:
        lx, ly = L["pos"]
        bf = min(1.0, L["brightness"] / 210.0)
        if bf < 0.25:
            continue

        dx, dy = cx_frame - lx, cy_frame - ly

        n_ghosts = random.randint(2, 6)
        for _ in range(n_ghosts):
            t = random.uniform(0.15, 2.2)  # 沿轴的相对位置
            gx = lx + dx * t
            gy = ly + dy * t

            # 鬼影半径：占短边的 5%~20%（越靠近中心一般越大）
            r_ghost = int(random.uniform(0.05, 0.20) * min(H, W))
            ring_w = max(4, r_ghost // 6)  # 圆环宽度
            ghost_alpha = random.uniform(0.06, 0.28) * bf * strength

            # 镜片镀膜反射色（BGR顺序）：紫/粉/青/蓝
            ghost_color = random.choice(
                [
                    np.array([0.80, 0.15, 0.85], dtype=np.float32),  # 紫
                    np.array([0.55, 0.05, 0.70], dtype=np.float32),  # 深紫
                    np.array([0.75, 0.35, 0.55], dtype=np.float32),  # 粉紫
                    np.array([0.85, 0.65, 0.20], dtype=np.float32),  # 青绿
                    np.array([0.85, 0.45, 0.20], dtype=np.float32),  # 青蓝
                    np.array([0.60, 0.20, 0.90], dtype=np.float32),  # 蓝紫
                ]
            )

            y_g, x_g = np.ogrid[:H, :W]
            dist = np.sqrt((x_g - gx) ** 2 + (y_g - gy) ** 2).astype(np.float32)

            # 圆环 + 少量中心填充
            ring = np.exp(-0.5 * ((dist - r_ghost) / ring_w) ** 2)
            fill = np.exp(-0.5 * (dist / max(r_ghost * 0.4, 1)) ** 2) * 0.25
            ghost_mask = np.clip(ring + fill, 0, 1) * ghost_alpha

            ghost_layer = ghost_mask[:, :, None] * ghost_color[None, None, :]
            result = _screen_f(result, np.clip(ghost_layer, 0, 1), alpha=0.88)

    return result


def add_flare_spots(f, H, W, lights=None):
    if lights:
        source = random.choice(lights[: min(len(lights), 3)])
        sx, sy = source["pos"]
    else:
        lum = 0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]
        flat_idx = np.argmax(lum)
        sy, sx = flat_idx // W, flat_idx % W

    cx, cy = W / 2.0, H / 2.0
    dx, dy = cx - sx, cy - sy

    result = f.copy()
    n_spots = random.randint(2, 6)

    for _ in range(n_spots):
        t = random.uniform(-0.3, 1.8)
        gx = sx + dx * t
        gy = sy + dy * t

        r = max(3, int(random.uniform(0.008, 0.045) * min(H, W)))
        alpha = random.uniform(0.12, 0.40)

        # 耀斑光点颜色（BGR）：紫/蓝/青/橙
        spot_color = random.choice(
            [
                np.array([0.75, 0.10, 0.85], dtype=np.float32),  # 紫
                np.array([0.90, 0.30, 0.20], dtype=np.float32),  # 青蓝
                np.array([0.30, 0.70, 0.90], dtype=np.float32),  # 蓝
                np.array([0.10, 0.50, 0.95], dtype=np.float32),  # 橙蓝
                np.array([0.60, 0.05, 0.75], dtype=np.float32),  # 深紫
            ]
        )

        y_s, x_s = np.ogrid[:H, :W]
        dist = np.sqrt((x_s - gx) ** 2 + (y_s - gy) ** 2).astype(np.float32)
        spot = np.exp(-0.5 * (dist / max(r, 1)) ** 2) * alpha
        result = _screen_f(result, np.clip(spot[:, :, None] * spot_color, 0, 1), 0.90)

    return result


def _rotated_ellipse_mask(H, W, cx, cy, rx, ry, angle):
    y, x = np.ogrid[:H, :W]
    dx = x.astype(np.float32) - cx
    dy = y.astype(np.float32) - cy
    ca, sa = np.cos(angle), np.sin(angle)
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    return np.exp(-0.5 * ((xr / max(rx, 1e-3)) ** 2 + (yr / max(ry, 1e-3)) ** 2)).astype(np.float32)


def add_dirty_lens_petals(f, lights, H, W, strength=1.0):
    """Large translucent oval ghosts around saturated headlights."""
    result = f.copy()
    short = min(H, W)

    for L in lights[:2]:
        lx, ly = L["pos"]
        bf = min(1.0, L["brightness"] / 220.0)
        if bf < 0.25:
            continue

        n_petals = random.choice([6, 7, 8, 9])
        phase = random.uniform(0, 2 * np.pi)
        base_r = short * random.uniform(0.15, 0.26)
        color = random.choice(
            [
                np.array([0.72, 0.45, 0.88], dtype=np.float32),  # pink purple
                np.array([0.86, 0.58, 0.72], dtype=np.float32),  # pale magenta
                np.array([0.78, 0.62, 0.92], dtype=np.float32),  # lavender
            ]
        )

        for i in range(n_petals):
            theta = phase + 2 * np.pi * i / n_petals
            px = lx + np.cos(theta) * base_r * random.uniform(0.75, 1.25)
            py = ly + np.sin(theta) * base_r * random.uniform(0.65, 1.15)
            rx = short * random.uniform(0.055, 0.13)
            ry = short * random.uniform(0.09, 0.20)
            angle = theta + np.pi / 2 + random.uniform(-0.45, 0.45)
            alpha = random.uniform(0.045, 0.16) * bf * strength
            petal = _rotated_ellipse_mask(H, W, px, py, rx, ry, angle)

            # Dirty lens ghosts are uneven, not perfectly synthetic ellipses.
            texture = _fbm_noise(H, W, short, octaves=2, base_div=70, blur_div=16)
            petal = petal * np.clip(0.75 + 0.25 * texture, 0.45, 1.15)
            layer = np.clip(petal[:, :, None] * color[None, None, :] * alpha, 0, 1)
            result = _screen_f(result, layer, alpha=0.82)

        if random.random() < 0.75:
            # A few soft smudges away from the main ring, like fingerprints or moisture on glass.
            for _ in range(random.randint(2, 5)):
                px = random.uniform(0.05, 0.95) * W
                py = random.uniform(0.08, 0.92) * H
                rx = short * random.uniform(0.06, 0.16)
                ry = short * random.uniform(0.05, 0.14)
                angle = random.uniform(0, np.pi)
                alpha = random.uniform(0.025, 0.08) * bf * strength
                smudge = _rotated_ellipse_mask(H, W, px, py, rx, ry, angle)
                layer = np.clip(smudge[:, :, None] * color[None, None, :] * alpha, 0, 1)
                result = _screen_f(result, layer, alpha=0.75)

    return np.clip(result, 0, 1)


def add_headlight_starburst(f, lights, H, W, strength=1.0):
    """Broad cross-shaped and diagonal streaks from saturated point lights."""
    result = f.copy()
    short = min(H, W)
    y, x = np.ogrid[:H, :W]

    for L in lights[:2]:
        lx, ly = L["pos"]
        bf = min(1.0, L["brightness"] / 220.0)
        if bf < 0.25:
            continue

        angles = [0.0, np.pi / 2]
        if random.random() < 0.85:
            angles += [np.pi / 4, -np.pi / 4]
        if random.random() < 0.35:
            angles += [random.uniform(0, np.pi)]

        streaks = np.zeros((H, W), dtype=np.float32)
        for angle in angles:
            ca, sa = np.cos(angle), np.sin(angle)
            axial = (x - lx) * ca + (y - ly) * sa
            perp = -(x - lx) * sa + (y - ly) * ca
            length = short * random.uniform(0.32, 0.70)
            width = max(1.0, short * random.uniform(0.006, 0.022))
            line = np.exp(-0.5 * (perp / width) ** 2) * np.exp(-np.abs(axial) / max(length, 1.0))
            streaks = np.maximum(streaks, line.astype(np.float32))

        halo_r = short * random.uniform(0.20, 0.36)
        dist = np.sqrt((x - lx) ** 2 + (y - ly) ** 2).astype(np.float32)
        radial = np.exp(-0.5 * (dist / max(halo_r, 1.0)) ** 2)
        glare = np.maximum(streaks, radial * 0.35)

        color = np.array([1.00, 0.92, 0.86], dtype=np.float32)
        alpha = random.uniform(0.28, 0.65) * bf * strength
        result = _screen_f(result, np.clip(glare[:, :, None] * color * alpha, 0, 1), alpha=0.90)

    return np.clip(result, 0, 1)


# ── 原子降质效果 ────────────────────────────────────────────


def defocus_blur(img, ksize, chromatic=True):
    if ksize % 2 == 0:
        ksize += 1

    if not chromatic or ksize < 7:
        kernel = defocus_kernel(ksize)
        return cv2.filter2D(img, -1, kernel)

    # Longitudinal chromatic aberration: per-channel blur variation
    # R and B deviate from G by 6-18% of kernel size
    delta_r = max(1, int(ksize * random.uniform(0.06, 0.18)))
    delta_b = max(1, int(ksize * random.uniform(0.06, 0.18)))

    # Randomize which direction each channel goes
    # (simulates front-focus vs back-focus scenarios)
    ksizes = {
        0: ksize + delta_b if random.random() < 0.5 else ksize - delta_b,  # B channel
        1: ksize,  # G channel
        2: ksize + delta_r if random.random() < 0.5 else ksize - delta_r,  # R channel
    }
    # Ensure minimum size
    ksizes = {ch: max(3, k | 1) for ch, k in ksizes.items()}

    result = img.astype(np.float32)
    for ch, k in ksizes.items():
        kernel = defocus_kernel(k)
        result[:, :, ch] = cv2.filter2D(img[:, :, ch], -1, kernel)

    return np.clip(result, 0, 255).astype(np.uint8)


def overexpose(img):
    f = img.astype(np.float32) / 255.0
    H, W = f.shape[:2]

    # 亮场景 gamma 收窄，避免全白
    if scene_is_bright(img):
        gamma = random.uniform(0.55, 0.75)  # 原来 0.35~0.55，太猛
        bloom_strength = random.uniform(0.20, 0.40)  # bloom 也收弱
    else:
        gamma = random.uniform(0.35, 0.55)
        bloom_strength = random.uniform(0.35, 0.65)

    bloom_sigma = random.uniform(20, 40)
    veil = random.uniform(0.15, 0.35)
    ca = random.uniform(0.006, 0.015)

    # 1) gamma 提亮
    f = np.power(f, gamma)

    # 2) bloom
    highlight = np.clip((f - 0.75) * 4.0, 0, 1)
    bloom = cv2.GaussianBlur(f * highlight, (0, 0), bloom_sigma)
    f = np.clip(f + bloom * bloom_strength, 0, 1)

    # 3) 白色 veil 薄雾
    f = f * (1 - veil) + veil

    # 4) 色差
    if ca > 0:
        shift = int(W * ca)
        M0 = np.float32([[1, 0, shift], [0, 1, 0]])
        M2 = np.float32([[1, 0, -shift], [0, 1, 0]])
        f[:, :, 0] = cv2.warpAffine(f[:, :, 0], M0, (W, H), borderMode=cv2.BORDER_REPLICATE)
        f[:, :, 2] = cv2.warpAffine(f[:, :, 2], M2, (W, H), borderMode=cv2.BORDER_REPLICATE)

    # 5) 彩色镜头耀斑光点：只在检测到真实高亮源时生成
    light_thresh = 245 if scene_is_bright(img) else 225
    lights = detect_lights(img, thresh=light_thresh, max_n=3)
    if lights and random.random() < 0.75:
        f = add_flare_spots(f, H, W, lights=lights)

    return np.clip(np.round(f * 255), 0, 255).astype(np.uint8)


def underexpose(img):
    f = img.astype(np.float32) / 255.0

    gamma = random.uniform(2.2, 3.5)
    noise_std = random.uniform(0.02, 0.05)
    color_shift = (random.uniform(0.65, 0.85), 1.0, random.uniform(0.70, 0.90))
    shadow_crush = random.uniform(0.04, 0.12)

    f = np.power(f, gamma)
    f = np.clip(f - shadow_crush, 0, 1) / (1 - shadow_crush)

    for c, s in enumerate(color_shift):
        f[:, :, c] *= s
    f = np.clip(f, 0, 1)

    noise = np.random.normal(0, noise_std, f.shape).astype(np.float32)
    noise *= (1.0 - f) ** 2
    f = np.clip(f + noise, 0, 1)

    return np.clip(np.round(f * 255), 0, 255).astype(np.uint8)


def high_contrast(img, intensity=0.5):
    f = img.astype(np.float32) / 255.0
    H, W = f.shape[:2]

    bright_gamma = 1.0 - (1.0 - random.uniform(0.4, 0.65)) * intensity
    dark_gamma = 1.0 + (random.uniform(2.0, 3.5) - 1.0) * intensity
    threshold = random.uniform(0.35, 0.55)
    light_sigma = random.uniform(25, 55)
    light_strength = random.uniform(0.8, 1.5) * intensity
    noise_std = random.uniform(0.015, 0.035) * intensity

    lum = 0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]
    bright_mask = (lum > threshold).astype(np.float32)
    dark_mask = (lum <= threshold).astype(np.float32)

    bright_part = np.power(f, bright_gamma) * bright_mask[:, :, None]
    dark_part = np.power(f, dark_gamma) * dark_mask[:, :, None]

    smooth = cv2.GaussianBlur(bright_mask, (0, 0), 15)[:, :, None]
    result = bright_part * smooth + dark_part * (1 - smooth)

    # 光源 bloom
    bloom_src = np.clip(result - 0.8, 0, 1) * 5.0
    bloom = cv2.GaussianBlur(bloom_src, (0, 0), light_sigma)
    result = np.clip(result + bloom * light_strength, 0, 1)

    # [改进1] 极亮区域添加蓝白色温（氙灯/LED 高色温）
    # 真实氙灯色温约 4500-6500K，LED可达 6500K+，外观为冷蓝白
    xenon_mask = np.clip((result.max(axis=2) - 0.80) * 5.0, 0, 1)
    # 冷蓝白 (BGR): B略高于R，呈现蓝白而非暖白
    xenon_tint = np.array([1.00, 0.95, 0.82], dtype=np.float32)  # B=1.0, G=0.95, R=0.82
    result = (
        result * (1 - xenon_mask[:, :, None] * 0.45)
        + result * xenon_mask[:, :, None] * xenon_tint[None, None, :] * 1.05
    )
    result = np.clip(result, 0, 1)

    # [改进2] 光源衍射星芒（4-6条，模拟光圈叶片数）
    if random.random() < 0.65:
        flat_idx = np.argmax(lum)
        sy, sx = flat_idx // W, flat_idx % W
        n_spikes = random.choice([4, 6])
        spike_len = int(min(H, W) * random.uniform(0.25, 0.55))
        spike_width = max(1, int(spike_len * random.uniform(0.015, 0.04)))

        spikes = np.zeros((H, W), dtype=np.float32)
        for k in range(n_spikes):
            angle = np.pi * k / n_spikes + random.uniform(-0.05, 0.05)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            y_g, x_g = np.ogrid[:H, :W]
            # 沿方向轴的投影距离（即到通过光源的轴线的距离）
            axial = (x_g - sx) * cos_a + (y_g - sy) * sin_a  # 沿星芒方向
            perp = -(x_g - sx) * sin_a + (y_g - sy) * cos_a  # 垂直方向
            # 仅在轴线正方向和负方向延伸
            dist_along = np.abs(axial)
            spike_mask = (
                np.exp(-0.5 * (perp / spike_width) ** 2)
                * np.exp(-dist_along / (spike_len * 0.4))
                * (dist_along > 3)
            )
            spikes = np.maximum(spikes, spike_mask)

        spike_strength = random.uniform(0.2, 0.45) * intensity
        spike_color = np.array([1.0, 0.97, 0.88], dtype=np.float32)  # 偏冷白
        result = _screen_f(
            result, np.clip(spikes[:, :, None] * spike_color * spike_strength, 0, 1), alpha=0.80
        )

    # 暗区噪声
    noise = np.random.normal(0, noise_std, result.shape).astype(np.float32)
    noise *= (1 - smooth) * (1 - result) ** 2
    result = np.clip(result + noise, 0, 1)

    return np.clip(np.round(result * 255), 0, 255).astype(np.uint8)


def scene_is_bright(img, thresh=0.55):
    """判断是否为白天/亮场景"""
    lum = (0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]) / 255.0
    # return lum.mean() > thresh
    return float(np.median(lum)) > thresh  # median 比 mean 鲁棒


def _daylight_glare(img, lights=None):
    """白天强光眩光：太阳直射/雪地反射/玻璃反光"""
    f = img.astype(np.float32) / 255.0
    H, W = f.shape[:2]

    # 1) 整体轻微过曝（模拟测光偏移）
    gamma = random.uniform(0.6, 0.85)
    f = np.power(f, gamma)

    # 2) 高光区域强烈 bloom（雪地/天空泛白）
    highlight = np.clip((f - 0.65) * 3.0, 0, 1)
    bloom = cv2.GaussianBlur(f * highlight, (0, 0), random.uniform(30, 60))
    f = np.clip(f + bloom * random.uniform(0.4, 0.8), 0, 1)

    # 3) 白色 veil（大气散射/镜头雾气）
    veil = random.uniform(0.08, 0.20)
    f = f * (1 - veil) + veil

    # 4) 白天耀斑光点：只围绕真实高亮源，不把随机天空/白墙当太阳
    if lights is None:
        lights = detect_lights(img, thresh=245, max_n=2)
    if lights:
        f = add_flare_spots(f, H, W, lights=lights)

    # 5) 轻微色差（高对比边缘处）
    ca = random.uniform(0.003, 0.010)
    shift = max(1, int(W * ca))
    M = np.float32([[1, 0, shift], [0, 1, 0]])
    f[:, :, 0] = cv2.warpAffine(f[:, :, 0], M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(np.round(f * 255), 0, 255).astype(np.uint8)


def mixed_light(img):
    H, W = img.shape[:2]
    short = min(H, W)

    # 亮场景只在检测到紧凑高亮源时做太阳/反光耀斑，否则退回普通过曝
    if scene_is_bright(img):
        lights = detect_lights(img, thresh=245, max_n=2)
        if not lights:
            return overexpose(img)
        glared = _daylight_glare(img, lights=lights)
        return preserve_light_cores(img, glared, lights, core_scale=0.50)

    detect_thresh = random.randint(200, 235)
    max_lights = random.randint(1, 4)
    lights = detect_lights(img, thresh=detect_thresh, max_n=max_lights)
    if not lights:
        return overexpose(img)

    # 全局压暗
    gamma = random.uniform(1.15, 1.55)
    f = img.astype(np.float32) / 255.0
    f = np.power(np.clip(f, 0, 1), gamma)

    # 径向辉光叠加
    flare_strength = random.uniform(0.8, 1.3)
    glow_base_ratio = random.uniform(0.18, 0.30)
    composite = f.copy()

    for L in lights:
        lx, ly = L["pos"]
        bf = min(1.0, L["brightness"] / 220.0)
        fi = flare_strength * bf
        if fi < 0.12:
            continue

        r_s = max(12, L["size"] // 2)
        y1, y2 = max(0, ly - r_s), min(H, ly + r_s)
        x1, x2 = max(0, lx - r_s), min(W, lx + r_s)
        patch = (img[y1:y2, x1:x2].astype(np.float32) / 255.0).reshape(-1, 3)
        light_color = patch.mean(0)
        light_color = light_color / (light_color.max() + 1e-6)

        ys = np.arange(H, dtype=np.float32) - ly
        xs = np.arange(W, dtype=np.float32) - lx
        xx, yy = np.meshgrid(xs, ys)
        dist = np.sqrt(xx**2 + yy**2)

        glow_r = short * glow_base_ratio * fi

        core_r = glow_r * 0.06 + 2.0
        core = 1.0 / (1.0 + (dist / core_r) ** 2)
        core_intensity = 0.95 * fi

        mid_r = glow_r * 0.35
        mid = np.exp(-0.5 * (dist / mid_r) ** 2)
        mid_intensity = 0.50 * fi

        outer_r = glow_r * 1.1
        outer = np.exp(-0.5 * (dist / outer_r) ** 2)
        outer_intensity = 0.25 * fi

        far_r = glow_r * 2.8
        far = np.exp(-0.5 * (dist / far_r) ** 2)
        far_intensity = 0.12 * fi

        glow = (
            core * core_intensity
            + mid * mid_intensity
            + outer * outer_intensity
            + far * far_intensity
        )

        glow_norm = glow / (glow.max() + 1e-6)
        warm_white = np.array([0.72, 0.87, 1.0], dtype=np.float32)
        color = (
            light_color * (1.0 - glow_norm[:, :, None] * 0.6)
            + warm_white[None, None, :] * glow_norm[:, :, None] * 0.6
        )
        glow_colored = glow[:, :, None] * color

        composite = _screen_f(composite, np.maximum(glow_colored, 0), alpha=0.90)

    # veiling glare
    if lights:
        veil_strength = random.uniform(0.04, 0.12)
        veil = np.ones((H, W, 3), dtype=np.float32) * veil_strength
        warm_veil = np.array([0.90, 0.94, 1.0], dtype=np.float32)
        veil = veil * warm_veil[None, None, :]
        composite = _screen_f(composite, np.clip(veil, 0, 1), alpha=0.60)

    # [改进1] 圆形光圈鬼影（aperture ghosts）
    # 光源越亮、鬼影越强；概率性触发（亮度足够时高概率）
    max_brightness = max(L["brightness"] for L in lights)
    ghost_prob = min(0.95, (max_brightness - 180) / 60.0) if max_brightness > 180 else 0.0
    if random.random() < ghost_prob:
        ghost_strength = random.uniform(0.6, 1.2)
        composite = add_aperture_ghosts(composite, lights, H, W, strength=ghost_strength)

    # 有机暗区
    fbm = _fbm_noise(H, W, short, octaves=3, base_div=50, blur_div=10)
    dark_mask = np.clip(0.3 - fbm, 0, 1)
    darkness = random.uniform(0.10, 0.25)
    composite = composite * (1.0 - dark_mask[..., np.newaxis] * darkness)
    composite = np.maximum(composite, 0)

    # 暗角
    if random.random() < 0.7:
        vig_str = random.uniform(0.10, 0.25)
        y_v, x_v = np.ogrid[:H, :W]
        cx_v = (W - 1) / 2
        cy_v = (H - 1) / 2
        dist_x = (x_v - cx_v) / (W / 2)
        dist_y = (y_v - cy_v) / (H / 2)
        dist_v = np.sqrt(dist_x**2 + dist_y**2)
        vig = 1.0 - vig_str * np.clip(dist_v, 0, 1) ** 1.8
        composite = composite * vig[..., np.newaxis].astype(np.float32)

    # [改进2] 强光源触发轻微全局散焦（模拟自动曝光/对焦失调）
    composite_u8 = np.clip(np.round(composite * 255), 0, 255).astype(np.uint8)
    if max_brightness > 220 and random.random() < 0.55:
        defocus_k = random.choice([3, 5, 7])
        blurred = defocus_blur(composite_u8, defocus_k)
        blend_alpha = random.uniform(0.3, 0.7)
        composite_u8 = cv2.addWeighted(composite_u8, 1 - blend_alpha, blurred, blend_alpha, 0)
    return preserve_light_cores(img, composite_u8, lights, core_scale=0.55)


def dirty_lens_headlight_flare(img, lights=None):
    H, W = img.shape[:2]
    short = min(H, W)
    if lights is None:
        lights = detect_lights(img, thresh=random.randint(195, 225), max_n=2)
    if not lights:
        return mixed_light(img)

    f = img.astype(np.float32) / 255.0

    # Camera meters for the headlight: background gets underexposed, highlights explode.
    gamma = random.uniform(1.15, 1.75)
    composite = np.power(np.clip(f, 0, 1), gamma)
    lum = 0.114 * composite[:, :, 0] + 0.587 * composite[:, :, 1] + 0.299 * composite[:, :, 2]
    shadow_crush = random.uniform(0.04, 0.14)
    shadow_mask = np.clip((0.48 - lum) / 0.48, 0, 1)
    composite *= 1.0 - shadow_mask[:, :, None] * shadow_crush

    y, x = np.ogrid[:H, :W]
    for L in lights[:2]:
        lx, ly = L["pos"]
        bf = min(1.0, L["brightness"] / 220.0)
        if bf < 0.25:
            continue

        r_src = max(
            float(L["size"]) * random.uniform(0.7, 1.2), short * random.uniform(0.020, 0.040)
        )
        dist = np.sqrt((x - lx) ** 2 + (y - ly) ** 2).astype(np.float32)

        y1, y2 = max(0, int(ly - r_src)), min(H, int(ly + r_src) + 1)
        x1, x2 = max(0, int(lx - r_src)), min(W, int(lx + r_src) + 1)
        patch = f[y1:y2, x1:x2].reshape(-1, 3)
        light_color = patch.mean(0) if patch.size else np.array([1.0, 0.95, 0.86], dtype=np.float32)
        light_color = light_color / (light_color.max() + 1e-6)
        headlight_white = np.array([1.0, 0.94, 0.86], dtype=np.float32)
        light_color = light_color * 0.35 + headlight_white * 0.65

        core = np.exp(-0.5 * (dist / max(r_src * random.uniform(0.75, 1.25), 1.0)) ** 2)
        mid = np.exp(-0.5 * (dist / max(short * random.uniform(0.07, 0.14), 1.0)) ** 2)
        outer = np.exp(-0.5 * (dist / max(short * random.uniform(0.20, 0.34), 1.0)) ** 2)
        glare = (
            core * random.uniform(2.8, 4.5)
            + mid * random.uniform(0.75, 1.35)
            + outer * random.uniform(0.18, 0.38)
        )
        glare_layer = np.clip(glare[:, :, None] * light_color[None, None, :] * bf, 0, 1)
        composite = _screen_f(composite, glare_layer, alpha=0.96)

        # Force the sensor-clipped core and near-core bloom visible in the reference.
        core_clip = np.clip((core - 0.08) / 0.55, 0, 1)[:, :, None]
        composite = composite * (1.0 - core_clip) + np.ones_like(composite) * core_clip

    composite = add_headlight_starburst(composite, lights, H, W, strength=random.uniform(0.8, 1.4))
    composite = add_dirty_lens_petals(composite, lights, H, W, strength=random.uniform(0.85, 1.45))

    if random.random() < 0.85:
        composite = add_aperture_ghosts(composite, lights, H, W, strength=random.uniform(0.5, 1.0))

    # Full-frame veiling glare and slight magenta/green contamination from lens coatings.
    max_brightness = max(L["brightness"] for L in lights)
    veil_strength = random.uniform(0.06, 0.18) * min(1.0, max_brightness / 230.0)
    veil_color = random.choice(
        [
            np.array([0.78, 0.78, 0.92], dtype=np.float32),
            np.array([0.85, 0.76, 0.88], dtype=np.float32),
            np.array([0.75, 0.88, 0.78], dtype=np.float32),
        ]
    )
    composite = _screen_f(composite, veil_color[None, None, :] * veil_strength, alpha=0.65)

    # Low-light sensor noise: stronger in the dark background, weaker inside the clipped flare.
    lum_after = 0.114 * composite[:, :, 0] + 0.587 * composite[:, :, 1] + 0.299 * composite[:, :, 2]
    noise_weight = np.clip((0.75 - lum_after) / 0.75, 0, 1) ** 1.4
    luma_noise = np.random.normal(0, random.uniform(0.010, 0.030), (H, W)).astype(np.float32)
    chroma_noise = np.random.normal(0, random.uniform(0.003, 0.012), composite.shape).astype(
        np.float32
    )
    composite += luma_noise[:, :, None] * noise_weight[:, :, None]
    composite += chroma_noise * noise_weight[:, :, None]
    composite = np.clip(composite, 0, 1)

    out = np.clip(np.round(composite * 255), 0, 255).astype(np.uint8)
    if random.random() < 0.65:
        blurred = defocus_blur(out, random.choice([3, 5, 7]))
        out = cv2.addWeighted(
            out, random.uniform(0.45, 0.70), blurred, random.uniform(0.30, 0.55), 0
        )
    return out


def _shadow_occlusion(img):
    h, w = img.shape[:2]
    short = min(h, w)
    img_f = img.astype(np.float32)

    # ── 大尺度云影 mask（低频 FBM，软边缘）──
    # 低频+少 octave → 大块有机形状，模拟积云/层云阴影
    fbm = _fbm_noise(h, w, short, octaves=2, base_div=80, blur_div=6)

    # 偏向暗区：负半轴 → 暗影，正值 → 阳光区（微亮）
    dark_bias = random.uniform(0.55, 0.75)
    fbm_shifted = fbm - (dark_bias * 2 - 1)
    shadow_mask = np.clip(-fbm_shifted, 0, 1)
    sun_mask = np.clip(fbm_shifted, 0, 1) * 0.12  # 阳光区微提

    shadow_str = random.uniform(0.20, 0.45)
    factor = 1.0 - shadow_mask[..., np.newaxis] * shadow_str + sun_mask[..., np.newaxis]
    img_f = img_f * factor

    # ── 可选方向性阴影（模拟低角度阳光的条状云影）──
    if random.random() < 0.4:
        # 随机方向的低频渐变
        angle = random.uniform(0, np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        y, x = np.ogrid[:h, :w]
        projection = (x - w / 2) * cos_a + (y - h / 2) * sin_a
        proj_norm = projection / (short * 0.8)
        # 条带状明暗交替（模拟卷云/层积云）
        bands = np.sin(proj_norm * random.uniform(1.5, 4.0) + random.uniform(0, np.pi)) * 0.5 + 0.5
        bands = cv2.GaussianBlur(
            bands.astype(np.float32), (0, 0), short * random.uniform(0.08, 0.15)
        )
        band_str = random.uniform(0.08, 0.20)
        img_f = img_f * (1.0 - bands[..., np.newaxis] * band_str)

    return np.clip(np.round(img_f), 0, 255).astype(np.uint8)


def dark_areas(img):
    if scene_is_bright(img):
        return _shadow_occlusion(img)  # 云影/物体遮挡投影

    img_f = img.astype(np.float32)
    lum_orig = np.clip(img.mean(axis=2) / 255.0, 0, 1)
    h, w = img.shape[:2]
    short = min(h, w)

    # 多频分形噪声
    fbm = _fbm_noise(h, w, short, octaves=4, base_div=40, blur_div=8)

    dark_bias = random.uniform(0.55, 0.80)
    fbm_shifted = fbm - (dark_bias * 2 - 1)
    dark_mask = np.clip(-fbm_shifted, 0, 1)
    bright_mask = np.clip(fbm_shifted, 0, 1)

    darkness_str = random.uniform(0.25, 0.50)
    brightness_str = random.uniform(0.03, 0.10)

    factor = (
        1.0
        - dark_mask[..., np.newaxis] * darkness_str
        + bright_mask[..., np.newaxis] * brightness_str
    )
    img_f = img_f * factor

    # 椭圆暗角
    if random.random() < 0.65:
        vig_h = random.uniform(0.25, 0.50)
        vig_v = vig_h * random.uniform(0.7, 1.3)
        cx_off = random.uniform(-0.08, 0.08)
        cy_off = random.uniform(-0.08, 0.08)
        y, x = np.ogrid[:h, :w]
        cx = (w - 1) / 2 * (1 + cx_off)
        cy = (h - 1) / 2 * (1 + cy_off)
        dist_x = (x - cx) / (w / 2)
        dist_y = (y - cy) / (h / 2)
        dist_ellipse = np.sqrt((dist_x * vig_h) ** 2 + (dist_y * vig_v) ** 2)
        dist_ellipse = dist_ellipse / np.sqrt(vig_h**2 + vig_v**2)
        vig = 1.0 - np.clip(dist_ellipse, 0, 1) ** 2.2
        vig = np.clip(vig, 0, 1).astype(np.float32)
        img_f = img_f * vig[..., np.newaxis]

    # 传感器噪声模型
    noise_std = random.uniform(3.0, 10.0)
    luma_noise = np.random.randn(h, w).astype(np.float32) * noise_std
    noise_weight = np.clip((1.0 - lum_orig) ** 1.3, 0, 1)
    for ch in range(3):
        img_f[:, :, ch] += luma_noise * noise_weight

    if random.random() < 0.5:
        chroma_std = noise_std * random.uniform(0.15, 0.35)
        chroma_b = np.random.randn(h, w).astype(np.float32) * chroma_std * noise_weight
        chroma_r = np.random.randn(h, w).astype(np.float32) * chroma_std * noise_weight
        img_f[:, :, 0] += chroma_b
        img_f[:, :, 2] += chroma_r

    # [改进] 暗部色偏：钠气灯（黄橙）或 LED路灯（黄绿）而非蓝紫
    # 原代码：暗部加蓝 + 少量红 → 蓝紫色（错误，适合月光/室内荧光灯场景）
    # 新代码：根据路灯类型随机选择黄橙或黄绿（正确，适合道路/停车场夜景）
    shadow_weight = np.clip((0.30 - lum_orig) / 0.30, 0, 1)  # 亮度 < 0.30 的暗部

    lamp_type = random.random()
    if lamp_type < 0.45:
        # 钠气灯：黄橙色 (BGR: R高 G中 B低)
        r_gain = random.uniform(6.0, 16.0)
        g_gain = random.uniform(4.0, 10.0)
        b_lose = random.uniform(2.0, 7.0)
        img_f[:, :, 2] += r_gain * shadow_weight  # R 提升
        img_f[:, :, 1] += g_gain * shadow_weight  # G 提升
        img_f[:, :, 0] -= b_lose * shadow_weight  # B 压低
    elif lamp_type < 0.85:
        # LED路灯：黄绿色 (BGR: G高 R中 B低)
        g_gain = random.uniform(6.0, 18.0)
        r_gain = random.uniform(3.0, 9.0)
        b_lose = random.uniform(1.0, 5.0)
        img_f[:, :, 1] += g_gain * shadow_weight  # G 提升
        img_f[:, :, 2] += r_gain * shadow_weight  # R 轻微提升
        img_f[:, :, 0] -= b_lose * shadow_weight  # B 轻微压低
    else:
        # 混合/冷白LED（接近自然光，仅轻微偏冷白）
        img_f[:, :, 1] += random.uniform(2.0, 6.0) * shadow_weight
        img_f[:, :, 0] += random.uniform(1.0, 4.0) * shadow_weight

    return np.clip(np.round(img_f), 0, 255).astype(np.uint8)


def regional_blur(img):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    n_regions = random.randint(2, 5)
    for _ in range(n_regions):
        cx = random.randint(0, w - 1)
        cy = random.randint(0, h - 1)
        r = random.randint(min(h, w) // 8, min(h, w) // 3)
        region = radial_mask(h, w, cx, cy, r, feather=random.uniform(0.4, 0.8))
        mask = np.maximum(mask, region)
    smooth_ksize = min(h, w) // 10
    if smooth_ksize % 2 == 0:
        smooth_ksize += 1
    mask = cv2.GaussianBlur(mask, (max(smooth_ksize, 3), max(smooth_ksize, 3)), 0)
    mask = np.clip(mask, 0, 1)

    ksize = random.choice([7, 11, 15, 19, 23, 27])
    blurred = defocus_blur(img, ksize)
    mask_3d = mask[..., np.newaxis]
    result = img.astype(np.float32) * (1 - mask_3d) + blurred.astype(np.float32) * mask_3d
    return mask, np.clip(np.round(result), 0, 255).astype(np.uint8)


# ── 全局退化 ──────────────────────────────────────────────


def gaussian_noise(img):
    std = random.uniform(2.0, 12.0)
    noise = np.random.randn(*img.shape).astype(np.float32) * std
    return np.clip(np.round(img.astype(np.float32) + noise), 0, 255).astype(np.uint8)


def stripe_noise(img):
    h, w = img.shape[:2]
    result = img.astype(np.float32)
    mode = random.choice(["horizontal", "vertical", "both"])
    amp = random.uniform(0.5, 6.0)
    if mode in ("horizontal", "both"):
        result += np.random.randn(h, 1, 1).astype(np.float32) * amp
    if mode in ("vertical", "both"):
        result += np.random.randn(1, w, 1).astype(np.float32) * amp
    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def motion_blur(img):
    """全局运动模糊：模拟相机抖动或物体运动"""
    h, w = img.shape[:2]
    angle = random.uniform(0, 360)
    length = random.randint(5, 25)
    ksize = length if length % 2 == 1 else length + 1
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / ksize
    rot_mat = cv2.getRotationMatrix2D((ksize // 2, ksize // 2), angle, 1)
    kernel = cv2.warpAffine(kernel, rot_mat, (ksize, ksize))
    kernel /= kernel.sum() + 1e-8
    return cv2.filter2D(img, -1, kernel)


def jpeg_compress(img):
    quality = random.randint(50, 75)
    _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def pair_misalign(
    d1, d2, max_shift=6.0, max_angle=1.5, max_scale_delta=0.003, max_distortion=0.005
):
    h, w = d1.shape[:2]

    def _random_affine():
        tx = random.uniform(-max_shift, max_shift)
        ty = random.uniform(-max_shift, max_shift)
        angle = random.uniform(-max_angle, max_angle)
        scale = random.uniform(1.0 - max_scale_delta, 1.0 + max_scale_delta)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[:, 2] += [tx, ty]
        return M

    def _apply_distortion(img):
        """施加随机径向畸变（桶形/枕形），角落位移 0~3px"""
        # 归一化坐标：r_norm 在 [0, ~1] 范围，k1 直观可控
        max_r = np.sqrt((w / 2.0) ** 2 + (h / 2.0) ** 2)
        k1 = random.uniform(-max_distortion, max_distortion)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        y, x = np.ogrid[:h, :w]
        dx = x - cx
        dy = y - cy
        r2_norm = (dx**2 + dy**2) / (max_r**2)
        factor = 1.0 + k1 * r2_norm
        map_x = (cx + dx * factor).astype(np.float32)
        map_y = (cy + dy * factor).astype(np.float32)
        return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    d1_out = _apply_distortion(
        cv2.warpAffine(
            d1, _random_affine(), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    )
    d2_out = _apply_distortion(
        cv2.warpAffine(
            d2, _random_affine(), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    )
    return d1_out, d2_out


# ── 降质对 ─────────────────────────────────────────────────


def pair_exposure(img):
    return overexpose(img), underexpose(img)


def pair_regional_blur(img):
    mask, _ = regional_blur(img)
    k1 = random.choice([7, 11, 15, 19])
    blurred1 = defocus_blur(img, k1)
    mask_3d = mask[..., np.newaxis]
    d1 = img.astype(np.float32) * (1 - mask_3d) + blurred1.astype(np.float32) * mask_3d

    k2 = random.choice([7, 11, 15, 19])
    blurred2 = defocus_blur(img, k2)
    inv_mask_3d = 1 - mask_3d
    d2 = img.astype(np.float32) * mask_3d + blurred2.astype(np.float32) * inv_mask_3d

    return (
        np.clip(np.round(d1), 0, 255).astype(np.uint8),
        np.clip(np.round(d2), 0, 255).astype(np.uint8),
    )


def expose_for_highlights(img):
    """短曝光：保住高光，暗部欠曝"""
    f = img.astype(np.float32) / 255.0
    gamma = random.uniform(1.6, 2.5)  # 整体压暗
    f = np.power(f, gamma)
    # 暗部噪声加重（低ISO下暗部读出噪声）
    noise_std = random.uniform(0.015, 0.04)
    lum = f.mean(axis=2)
    noise = np.random.normal(0, noise_std, f.shape).astype(np.float32)
    noise *= np.clip((0.4 - lum) / 0.4, 0, 1)[:, :, None]
    f = np.clip(f + noise, 0, 1)
    return np.clip(np.round(f * 255), 0, 255).astype(np.uint8)


def expose_for_shadows(img):
    """长曝光：暗部可见，高光过曝 + bloom"""
    f = img.astype(np.float32) / 255.0
    gamma = random.uniform(0.45, 0.70)  # 整体提亮
    f = np.power(f, gamma)
    # 高光 bloom
    highlight = np.clip((f - 0.70) * 3.5, 0, 1)
    bloom = cv2.GaussianBlur(f * highlight, (0, 0), random.uniform(15, 35))
    f = np.clip(f + bloom * random.uniform(0.3, 0.6), 0, 1)

    if random.random() < 0.5:
        angle = random.uniform(0, 180)
        length = random.randint(3, 9)
        ksize = length if length % 2 == 1 else length + 1
        k2d = np.zeros((ksize, ksize), np.float32)
        k2d[ksize // 2, :] = 1.0 / ksize
        rot_k = cv2.getRotationMatrix2D((ksize // 2, ksize // 2), angle, 1)
        k2d = cv2.warpAffine(k2d, rot_k, (ksize, ksize))
        k2d /= k2d.sum() + 1e-8
        f_u8 = np.clip(np.round(f * 255), 0, 255).astype(np.uint8)
        f = cv2.filter2D(f_u8, -1, k2d).astype(np.float32) / 255.0

    return np.clip(np.round(f * 255), 0, 255).astype(np.uint8)


def pair_exposure_bracket(img):
    """短曝光（保高光） vs 长曝光（保暗部）—— 真实HDR双曝光"""
    return expose_for_highlights(img), expose_for_shadows(img)


def pair_flare_vs_dark(img):
    """耀斑夸张 vs 短曝光保高光 —— 保留真实光源核心，学习抑制过强光晕。"""
    light_thresh = 245 if scene_is_bright(img) else 215
    if not detect_lights(img, thresh=light_thresh, max_n=3):
        return pair_exposure_bracket(img)
    return mixed_light(img), expose_for_highlights(img)


def pair_dirty_lens_flare(img):
    """脏镜头/迎面车灯强眩光 vs 短曝光保高光。"""
    if scene_is_bright(img):
        return pair_flare_vs_dark(img)
    lights = detect_lights(img, thresh=random.randint(195, 225), max_n=2)
    if not lights:
        return pair_exposure_bracket(img)
    return dirty_lens_headlight_flare(img, lights=lights), expose_for_highlights(img)


def pair_night_hdr(img):
    if scene_is_bright(img):
        return pair_exposure_bracket(img)
    return high_contrast(img), expose_for_shadows(img)


DEGRADE_PAIRS = [
    pair_exposure,
    pair_regional_blur,
    pair_exposure_bracket,
    pair_flare_vs_dark,  # 耀斑 vs 短曝光保高光
    pair_dirty_lens_flare,  # 脏镜头/迎面车灯强眩光
    pair_night_hdr,
]


def generate_degraded_pair(img, apply_global=True):
    pair_func = random.choice(DEGRADE_PAIRS)
    d1, d2 = pair_func(img)
    if apply_global:
        d1 = _apply_global_degradations(d1)
        d2 = _apply_global_degradations(d2)
        # 小光源对错位很敏感；强光/HDR pair 只做轻微低概率错位。
        pair_name = pair_func.__name__
        if pair_name in {
            "pair_flare_vs_dark",
            "pair_dirty_lens_flare",
            "pair_night_hdr",
            "pair_exposure_bracket",
        }:
            if random.random() < 0.25:
                d1, d2 = pair_misalign(
                    d1,
                    d2,
                    max_shift=2.0,
                    max_angle=0.5,
                    max_scale_delta=0.001,
                    max_distortion=0.0015,
                )
        elif random.random() < 0.60:
            d1, d2 = pair_misalign(d1, d2)
    return d1, d2, pair_func.__name__


def _apply_global_degradations(img, prob=1.0):
    if random.random() < prob:
        img = gaussian_noise(img)
    if random.random() < prob:
        img = stripe_noise(img)
    if random.random() < prob * 0.5:
        img = motion_blur(img)
    if random.random() < prob:
        img = jpeg_compress(img)
    return img


def _degrade_one(job):
    key, path, output, seed = job
    random.seed(seed)
    np.random.seed(seed % 2**32)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed % (2**31))
    clean = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if clean is None:
        raise ValueError(f"Unreadable image {path}")
    first, second, kind = generate_degraded_pair(clean)
    target = relative_path(path)
    row = {
        "id": key,
        "target_vi": target,
        "target_ir": target,
        "instruction_fusion": DEFAULT_PROMPT,
        "degradation": kind,
    }
    for field, view in (("input_vi", first), ("input_ir", second)):
        destination = output / field / (key + ".png")
        destination.parent.mkdir(exist_ok=True, parents=True)
        if not cv2.imwrite(str(destination), view):
            raise OSError(f"Could not write {destination}")
        row[field] = relative_path(destination)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/degraded"))
    parser.add_argument("--manifest", type=Path, default=Path("data/teacher_train.json"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.resolve().is_relative_to(
        args.clean.resolve()
    ) or args.clean.resolve().is_relative_to(args.output.resolve()):
        parser.error("Use separate clean and degraded directories")
    images = index_directory(args.clean)
    jobs = [(key, path, args.output, args.seed + i) for i, (key, path) in enumerate(images.items())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(tqdm(pool.map(_degrade_one, jobs, chunksize=4), total=len(jobs)))
    write_records(args.manifest, rows)
    print(f"Wrote {len(rows)} training pairs to {args.manifest}")


if __name__ == "__main__":
    main()
