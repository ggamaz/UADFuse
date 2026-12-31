import threading

import numpy as np
import torch
import torch.fft
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from .ssim import ms_ssim, ssim


def EN_function(image_tensor):
    histogram = torch.histc(image_tensor, bins=256, min=0, max=255)
    histogram = histogram / histogram.sum()
    entropy = -torch.sum(histogram * torch.log2(histogram + 1e-7))
    return entropy


def CE_function(ir, vi, f, eps=1e-6):
    # Force fp32 — fp16 cannot represent 1.0 - 1e-6
    ir = ir.float()
    vi = vi.float()
    f = f.float()

    def _norm(x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=255.0, neginf=0.0)
        x_min, x_max = x.min(), x.max()
        denom = x_max - x_min
        if denom < eps:
            return torch.zeros_like(x)
        return (x - x_min) / (denom + eps)

    ir = _norm(ir)
    vi = _norm(vi)
    f = _norm(f)
    # Clamp strictly inside (0, 1) — manual BCE avoids CUDA assertion
    f = torch.clamp(f, min=eps, max=1.0 - eps)
    true = torch.clamp((ir + vi) / 2.0, min=eps, max=1.0 - eps)
    return torch.mean(-true * torch.log(f) - (1.0 - true) * torch.log(1.0 - f))


def QNCIE_function(ir_img_tensor, vi_img_tensor, f_img_tensor):
    def normalize1(img_tensor):
        img_min = img_tensor.min()
        img_max = img_tensor.max()
        if img_max == img_min:
            # 常值图像，避免除以零，返回全零张量
            return torch.zeros_like(img_tensor)
        return (img_tensor - img_min) / (img_max - img_min)

    def NCC(img1, img2):
        mean1 = torch.mean(img1)
        mean2 = torch.mean(img2)
        img1_zm = img1 - mean1
        img2_zm = img2 - mean2
        numerator = torch.sum(img1_zm * img2_zm)
        var1 = torch.sum(img1_zm**2)
        var2 = torch.sum(img2_zm**2)
        # 如果任一方差几乎为零，则图像平坦，返回完全相关（1）
        if var1 < 1e-12 or var2 < 1e-12:
            return torch.tensor(1.0, dtype=img1.dtype, device=img1.device)
        denominator = torch.sqrt(var1 * var2)
        return numerator / (denominator + 1e-10)  # 额外的 epsilon 确保数值安全

    # 归一化
    ir_img_tensor = normalize1(ir_img_tensor)
    vi_img_tensor = normalize1(vi_img_tensor)
    f_img_tensor = normalize1(f_img_tensor)

    # 计算 NCC
    NCCxy = NCC(ir_img_tensor, vi_img_tensor)
    NCCxf = NCC(ir_img_tensor, f_img_tensor)
    NCCyf = NCC(vi_img_tensor, f_img_tensor)

    # 构建相关矩阵（float64 保证精度）
    one = torch.ones((), dtype=torch.float64, device=ir_img_tensor.device)
    NCCxy = NCCxy.to(dtype=torch.float64)
    NCCxf = NCCxf.to(dtype=torch.float64)
    NCCyf = NCCyf.to(dtype=torch.float64)
    R = torch.stack(
        [
            torch.stack([one, NCCxy, NCCxf]),
            torch.stack([NCCxy, one, NCCyf]),
            torch.stack([NCCxf, NCCyf, one]),
        ]
    )

    # 使用 SVD 获取奇异值（对称半正定矩阵的奇异值 = 特征值）
    s = torch.linalg.svdvals(R)
    r = torch.clamp(s, min=1e-8)  # 避免零或负值（数值误差）

    K = 3
    b = 256
    HR = torch.sum(r * torch.log2(r / K) / K)
    HR = -HR / torch.log2(torch.tensor(b, dtype=r.dtype, device=r.device))
    QNCIE = 1 - HR.item()
    return QNCIE


def TE_function(ir_img_tensor, vi_img_tensor, f_img_tensor, q=1, ksize=256):
    def compute_entropy(img_tensor, q, ksize):
        img_tensor = img_tensor.contiguous().view(-1).float()
        histogram = torch.histc(img_tensor, bins=ksize, min=0, max=ksize - 1)
        probabilities = histogram / torch.sum(histogram)
        if q == 1:
            entropy = -torch.sum(probabilities * torch.log2(probabilities + 1e-10))
        else:
            entropy = (1 / (q - 1)) * (1 - torch.sum(probabilities**q))
        return entropy.item()

    TE_ir = compute_entropy(ir_img_tensor, q, ksize)
    TE_vi = compute_entropy(vi_img_tensor, q, ksize)
    TE_f = compute_entropy(f_img_tensor, q, ksize)
    TE = TE_ir + TE_vi - TE_f
    return TE


def EI_function(f_img_tensor):
    sobel_kernel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).to(
        f_img_tensor.device
    )

    sobel_kernel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).to(
        f_img_tensor.device
    )

    sobel_kernel_x = sobel_kernel_x.contiguous().view(1, 1, 3, 3)
    sobel_kernel_y = sobel_kernel_y.contiguous().view(1, 1, 3, 3)
    gx = F.conv2d(f_img_tensor.unsqueeze(0).unsqueeze(0), sobel_kernel_x, padding=1)
    gy = F.conv2d(f_img_tensor.unsqueeze(0).unsqueeze(0), sobel_kernel_y, padding=1)

    g = torch.sqrt(gx**2 + gy**2)
    EI = torch.mean(g).item()

    return EI


def SF_function(image_tensor):

    RF = image_tensor[1:, :] - image_tensor[:-1, :]
    CF = image_tensor[:, 1:] - image_tensor[:, :-1]
    RF1 = torch.sqrt(torch.mean(RF**2))
    CF1 = torch.sqrt(torch.mean(CF**2))

    SF = torch.sqrt(RF1**2 + CF1**2)
    return SF


def SD_function(image_tensor):
    m, n = image_tensor.shape
    u = torch.mean(image_tensor)
    SD = torch.sqrt(torch.sum((image_tensor - u) ** 2) / (m * n))
    return SD


def PSNR_function(A, B, F):
    A = A.float() / 255.0
    B = B.float() / 255.0
    F = F.float() / 255.0

    m, n = F.shape
    MSE_AF = torch.mean((F - A) ** 2)
    MSE_BF = torch.mean((F - B) ** 2)

    MSE = 0.5 * MSE_AF + 0.5 * MSE_BF
    PSNR = 20 * torch.log10(1 / torch.sqrt(MSE))

    return PSNR


def MSE_function(A, B, F):
    A = A.float() / 255.0
    B = B.float() / 255.0
    F = F.float() / 255.0

    m, n = F.shape
    MSE_AF = torch.mean((F - A) ** 2)
    MSE_BF = torch.mean((F - B) ** 2)

    MSE = 0.5 * MSE_AF + 0.5 * MSE_BF
    return MSE


def fspecial_gaussian(size, sigma):
    x = torch.linspace(-size[0] // 2, size[0] // 2, size[0])
    y = torch.linspace(-size[1] // 2, size[1] // 2, size[1])
    x, y = torch.meshgrid(x, y, indexing="ij")
    g = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
    return g / g.sum()


def convolve2d(input, kernel):
    kernel = kernel.unsqueeze(0).unsqueeze(0).to(input.device)  # Add batch and channel dimensions
    return F.conv2d(input.unsqueeze(0).unsqueeze(0), kernel, padding=kernel.shape[2] // 2)[0][0]


def convolve2d_stack(inputs, kernel):
    kernel = kernel.to(device=inputs.device, dtype=inputs.dtype).unsqueeze(0).unsqueeze(0)
    return F.conv2d(inputs.unsqueeze(1), kernel, padding=kernel.shape[2] // 2).squeeze(1)


def vifp_mscale(ref, dist):
    sigma_nsq = 2
    num = 0
    den = 0
    for scale in range(1, 5):
        N = 2 ** (4 - scale + 1) + 1
        win = fspecial_gaussian((N, N), N / 5)

        if scale > 1:
            ref = convolve2d(ref, win)
            dist = convolve2d(dist, win)
            ref = ref[::2, ::2]
            dist = dist[::2, ::2]

        mu1 = convolve2d(ref, win)
        mu2 = convolve2d(dist, win)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = convolve2d(ref * ref, win) - mu1_sq
        sigma2_sq = convolve2d(dist * dist, win) - mu2_sq
        sigma12 = convolve2d(ref * dist, win) - mu1_mu2
        sigma1_sq[sigma1_sq < 0] = 0
        sigma2_sq[sigma2_sq < 0] = 0

        g = sigma12 / (sigma1_sq + 1e-10)
        sv_sq = sigma2_sq - g * sigma12

        g[sigma1_sq < 1e-10] = 0
        sv_sq[sigma1_sq < 1e-10] = sigma2_sq[sigma1_sq < 1e-10]
        sigma1_sq[sigma1_sq < 1e-10] = 0

        g[sigma2_sq < 1e-10] = 0
        sv_sq[sigma2_sq < 1e-10] = 0

        sv_sq[g < 0] = sigma2_sq[g < 0]
        g[g < 0] = 0
        sv_sq[sv_sq <= 1e-10] = 1e-10

        num += torch.sum(torch.log10(1 + g**2 * sigma1_sq / (sv_sq + sigma_nsq)))
        den += torch.sum(torch.log10(1 + sigma1_sq / sigma_nsq))

    vifp = num / den
    return vifp


def VIF_function(A, B, F):
    VIF = vifp_mscale(A, F) + vifp_mscale(B, F)
    return VIF


def CC_function(A, B, F):
    rAF = torch.sum((A - torch.mean(A)) * (F - torch.mean(F))) / torch.sqrt(
        torch.sum((A - torch.mean(A)) ** 2) * torch.sum((F - torch.mean(F)) ** 2)
    )
    rBF = torch.sum((B - torch.mean(B)) * (F - torch.mean(F))) / torch.sqrt(
        torch.sum((B - torch.mean(B)) ** 2) * torch.sum((F - torch.mean(F)) ** 2)
    )
    CC = torch.mean(torch.tensor([rAF, rBF]))
    return CC


def corr2(a, b):
    a = a - torch.mean(a)
    b = b - torch.mean(b)
    r = torch.sum(a * b) / torch.sqrt(torch.sum(a * a) * torch.sum(b * b))
    return r


def SCD_function(S1, S2, F):

    diff_F_S1 = F - S1
    diff_S2_S1 = S2 - S1
    term1 = corr2(diff_F_S1, diff_S2_S1)

    diff_F_S2 = F - S2
    diff_S1_S2 = S1 - S2
    term2 = corr2(diff_F_S2, diff_S1_S2)

    return term1 + term2


def Qabf_function(A, B, F):
    return _get_Qabf_torch(A, B, F)


# ---- Torch-native QABF (replaces scipy.convolve2d → F.conv2d) ----


def _get_Qabf_torch(pA: torch.Tensor, pB: torch.Tensor, pF: torch.Tensor):
    """Torch-native QABF — mathematically identical to Qabf.get_Qabf()."""
    device = pF.device if isinstance(pF, torch.Tensor) else torch.device("cpu")
    dtype = torch.float32  # consumer GPUs are much faster with float32

    # Accept both numpy and torch inputs
    if not isinstance(pA, torch.Tensor):
        pA = torch.from_numpy(pA)
    if not isinstance(pB, torch.Tensor):
        pB = torch.from_numpy(pB)
    if not isinstance(pF, torch.Tensor):
        pF = torch.from_numpy(pF)

    pA = pA.to(device=device, dtype=dtype)
    pB = pB.to(device=device, dtype=dtype)
    pF = pF.to(device=device, dtype=dtype)

    if pA.dim() == 2:
        pA = pA.unsqueeze(0).unsqueeze(0)
        pB = pB.unsqueeze(0).unsqueeze(0)
        pF = pF.unsqueeze(0).unsqueeze(0)

    # QABF-specific kernels
    h1 = torch.tensor(
        [[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device, dtype=dtype
    ).view(1, 1, 3, 3)
    h3 = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=dtype
    ).view(1, 1, 3, 3)

    def _grad(img):
        """Return (magnitude, angle) for a single image."""
        SAx = F.conv2d(img, h3, padding=1)
        SAy = F.conv2d(img, h1, padding=1)
        g = torch.sqrt(SAx.square() + SAy.square())
        eps = torch.finfo(dtype).eps
        a = torch.where(
            SAx.abs() < eps, torch.full_like(SAx, torch.pi / 2.0), torch.arctan(SAy / (SAx + eps))
        )
        return g.squeeze(), a.squeeze()

    gA, aA = _grad(pA)
    gB, aB = _grad(pB)
    gF, aF = _grad(pF)

    # Parameters
    Tg, kg, Dg = 0.9994, -15.0, 0.5
    Ta, ka, Da = 0.9879, -22.0, 0.8

    def _Q(gSrc, aSrc, gFus, aFus):
        eps = torch.finfo(dtype).eps
        mask = gSrc > gFus
        GAF = torch.where(
            mask, gFus / (gSrc + eps), torch.where(gSrc == gFus, gFus, gSrc / (gFus + eps))
        )
        AAF = 1.0 - torch.abs(aSrc - aFus) / (torch.pi / 2.0)
        Qg = Tg / (1.0 + torch.exp(torch.tensor(kg, device=device, dtype=dtype) * (GAF - Dg)))
        Qa = Ta / (1.0 + torch.exp(torch.tensor(ka, device=device, dtype=dtype) * (AAF - Da)))
        return Qg * Qa

    QAF = _Q(gA, aA, gF, aF)
    QBF = _Q(gB, aB, gF, aF)

    deno = gA.sum() + gB.sum()
    if deno < 1e-10:
        return 0.0
    nume = (QAF * gA).sum() + (QBF * gB).sum()
    return float((nume / deno).cpu().item())


def Nabf_function(A, B, F):
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor) and isinstance(F, torch.Tensor):
        return _get_Nabf_torch(A, B, F)
    return _get_Nabf_torch(torch.as_tensor(A), torch.as_tensor(B), torch.as_tensor(F))


# ---- Torch-native NABF (replaces scipy.convolve2d → F.conv2d) ----


def _to_2d_double(x, target_device):
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    x = x.to(device=target_device, dtype=torch.float64).squeeze()
    if x.dim() != 2:
        raise ValueError(f"NABF expects a 2D image, got shape {tuple(x.shape)}")
    return x


def _per_extn_im_torch(x: torch.Tensor):
    h, w = x.shape
    out = torch.zeros((h + 2, w + 2), device=x.device, dtype=x.dtype)
    out[1 : h + 1, 1 : w + 1] = x
    out[0:1, :] = out[2:3, :]
    out[h + 1 : h + 2, :] = out[-3:-2, :]
    out[:, 0:1] = out[:, 2:3]
    out[:, w + 1 : w + 2] = out[:, -3:-2]
    return out


def _sobel_edges_torch(x: torch.Tensor):
    """Match Nabf.sobel_fn exactly, including its custom boundary extension."""
    x_ext = _per_extn_im_torch(x)
    vtemp = (
        torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device, dtype=x.dtype
        )
        / 8.0
    )
    htemp = (
        torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=x.device, dtype=x.dtype
        )
        / 8.0
    )

    # scipy.signal.convolve2d performs convolution; torch conv2d is correlation.
    vkernel = torch.flip(vtemp, dims=(0, 1)).view(1, 1, 3, 3)
    hkernel = torch.flip(htemp, dims=(0, 1)).view(1, 1, 3, 3)
    img = x_ext.view(1, 1, x_ext.shape[0], x_ext.shape[1])
    gv = F.conv2d(img, vkernel, padding=0).squeeze(0).squeeze(0)
    gh = F.conv2d(img, hkernel, padding=0).squeeze(0).squeeze(0)
    return gv, gh


def _get_Nabf_torch(I1: torch.Tensor, I2: torch.Tensor, f: torch.Tensor):
    """Torch-native NABF matching Nabf.get_Nabf()."""
    target_device = f.device if isinstance(f, torch.Tensor) else torch.device("cpu")
    x1 = _to_2d_double(I1, target_device)
    x2 = _to_2d_double(I2, target_device)
    xrcw = _to_2d_double(f, target_device)

    Td = 2.0
    Lg = 1.5
    Nrg = 0.9999
    kg = 19.0
    sigmag = 0.5
    Nra = 0.9995
    ka = 22.0
    sigmaa = 0.5

    gvA, ghA = _sobel_edges_torch(x1)
    gA = torch.sqrt(ghA**2 + gvA**2)

    gvB, ghB = _sobel_edges_torch(x2)
    gB = torch.sqrt(ghB**2 + gvB**2)

    gvF, ghF = _sobel_edges_torch(xrcw)
    gF = torch.sqrt(ghF**2 + gvF**2)

    maskAF1 = (gA == 0) | (gF == 0)
    maskAF2 = gA > gF
    ratioAF = torch.where(maskAF2, gF / gA, gA / gF)
    gAF = torch.where(maskAF1, torch.zeros_like(gA), ratioAF)

    maskBF1 = (gB == 0) | (gF == 0)
    maskBF2 = gB > gF
    ratioBF = torch.where(maskBF2, gF / gB, gB / gF)
    gBF = torch.where(maskBF1, torch.zeros_like(gB), ratioBF)

    aA = torch.where((gvA == 0) & (ghA == 0), torch.zeros_like(gvA), torch.arctan(gvA / ghA))
    aB = torch.where((gvB == 0) & (ghB == 0), torch.zeros_like(gvB), torch.arctan(gvB / ghB))
    aF = torch.where((gvF == 0) & (ghF == 0), torch.zeros_like(gvF), torch.arctan(gvF / ghF))

    aAF = torch.abs(torch.abs(aA - aF) - torch.pi / 2.0) * 2.0 / torch.pi
    aBF = torch.abs(torch.abs(aB - aF) - torch.pi / 2.0) * 2.0 / torch.pi

    QgAF = Nrg / (1.0 + torch.exp(-kg * (gAF - sigmag)))
    QaAF = Nra / (1.0 + torch.exp(-ka * (aAF - sigmaa)))
    QAF = torch.sqrt(QgAF * QaAF)
    QgBF = Nrg / (1.0 + torch.exp(-kg * (gBF - sigmag)))
    QaBF = Nra / (1.0 + torch.exp(-ka * (aBF - sigmaa)))
    QBF = torch.sqrt(QgBF * QaBF)

    wtA = torch.where(gA >= Td, gA**Lg, torch.zeros_like(gA))
    wtB = torch.where(gB >= Td, gB**Lg, torch.zeros_like(gB))
    wt_sum = torch.sum(wtA + wtB)

    na = torch.where((gF > gA) & (gF > gB), torch.ones_like(gF), torch.zeros_like(gF))
    NABF = torch.sum(na * ((1.0 - QAF) * wtA + (1.0 - QBF) * wtB)) / wt_sum
    return float(NABF.detach().cpu().item())


def Hab(im1, im2, gray_level):
    """Vectorized 2D joint histogram & mutual information using torch.bincount.
    Mathematically equivalent to the original nested-loop implementation but
    ~20-50x faster for typical image sizes."""
    im1 = torch.as_tensor(im1, dtype=torch.long)
    im2 = torch.as_tensor(im2, dtype=torch.long)
    idx = im1.reshape(-1) * gray_level + im2.reshape(-1)
    h_flat = torch.bincount(idx, minlength=gray_level * gray_level)
    h = h_flat.view(gray_level, gray_level).double()
    h = h / h.sum()
    im1_marg = h.sum(dim=0)  # marginal along axis=0 (columns)
    im2_marg = h.sum(dim=1)  # marginal along axis=1 (rows)

    H_x = 0.0
    mask1 = im1_marg > 0
    if mask1.any():
        H_x = torch.sum(im1_marg[mask1] * torch.log2(im1_marg[mask1])).item()
    H_y = 0.0
    mask2 = im2_marg > 0
    if mask2.any():
        H_y = torch.sum(im2_marg[mask2] * torch.log2(im2_marg[mask2])).item()
    H_xy = 0.0
    mask_xy = h > 0
    if mask_xy.any():
        H_xy = torch.sum(h[mask_xy] * torch.log2(h[mask_xy])).item()
    MI = H_xy - H_x - H_y
    return MI


def MI_function(A, B, F, gray_level=256):
    MIA = Hab(A, F, gray_level)
    MIB = Hab(B, F, gray_level)
    MI_results = MIA + MIB
    return MI_results


def entropy(im, gray_level=256):
    """Torch-based entropy: vectorized, matches numpy histogram behaviour."""
    im_t = torch.as_tensor(im, dtype=torch.float)
    hist = torch.histc(im_t, bins=gray_level, min=0, max=gray_level)
    hist = hist / hist.sum()
    mask = hist > 0
    H = -torch.sum(hist[mask] * torch.log2(hist[mask] + 1e-10)).item()
    return H


def NMI_function(A, B, F, gray_level=256):

    MIA = Hab(A, F, gray_level)
    MIB = Hab(B, F, gray_level)
    MI_results = MIA + MIB

    H_A = entropy(A, gray_level)
    H_B = entropy(B, gray_level)

    NMI = 2 * MI_results / (H_A + H_B + 1e-10)

    return NMI


def MI_NMI_function(A, B, F, gray_level=256):
    MIA = Hab(A, F, gray_level)
    MIB = Hab(B, F, gray_level)
    MI_results = MIA + MIB

    H_A = entropy(A, gray_level)
    H_B = entropy(B, gray_level)
    NMI = 2 * MI_results / (H_A + H_B + 1e-10)

    return MI_results, NMI


def AG_function(image_tensor):
    grady, gradx = torch.gradient(image_tensor)
    s = torch.sqrt((gradx**2 + grady**2) / 2)
    AG = torch.sum(s) / (image_tensor.shape[0] * image_tensor.shape[1])
    return AG


def SSIM_function(A, B, F):
    ssim_A = ssim(A, F)
    ssim_B = ssim(B, F)
    SSIM = (ssim_A + 1 * ssim_B) / 2
    return SSIM.item()


def MS_SSIM_function(A, B, F):
    ssim_A = ms_ssim(A, F)
    ssim_B = ms_ssim(B, F)
    MS_SSIM = (ssim_A + 1 * ssim_B) / 2
    return MS_SSIM.item()


def Qy_function(ir_img_tensor, vi_img_tensor, f_img_tensor):
    window_size = 7
    sigma = 1.5
    coords = torch.arange(window_size, device=ir_img_tensor.device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    window = torch.outer(g, g).double()

    ir_img_tensor = ir_img_tensor.double()
    vi_img_tensor = vi_img_tensor.double()
    f_img_tensor = f_img_tensor.double()

    pair1 = torch.stack([ir_img_tensor, ir_img_tensor, vi_img_tensor])
    pair2 = torch.stack([vi_img_tensor, f_img_tensor, f_img_tensor])
    mu1 = convolve2d_stack(pair1, window)
    mu2 = convolve2d_stack(pair2, window)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = convolve2d_stack(pair1.pow(2), window) - mu1_sq
    sigma2_sq = convolve2d_stack(pair2.pow(2), window) - mu2_sq
    sigma12 = convolve2d_stack(pair1 * pair2, window) - mu1_mu2
    C1 = 0.01**2
    C2 = 0.03**2
    ssim_maps = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    ssim_map1, ssim_map2, ssim_map3 = ssim_maps
    sigma1_sq1 = sigma1_sq[0]
    sigma2_sq1 = sigma2_sq[0]
    bin_map = (ssim_map1 >= 0.75).double()
    ramda = sigma1_sq1 / (sigma1_sq1 + sigma2_sq1 + 1e-10)

    Q1 = (ramda * ssim_map2 + (1 - ramda) * ssim_map3) * bin_map
    Q2 = torch.max(ssim_map2, ssim_map3) * (1 - bin_map)
    Qy = (Q1 + Q2).mean().item()

    return Qy


def gaussian2d(n1, n2, sigma, device):
    x = torch.arange(-15, 16, device=device, dtype=torch.double)
    y = torch.arange(-15, 16, device=device, dtype=torch.double)
    x, y = torch.meshgrid(x, y, indexing="ij")
    G = torch.exp(-(x**2 + y**2) / (2 * sigma**2)) / (2 * torch.pi * sigma**2)
    return G


def contrast(G1, G2, img):
    buff = F.conv2d(
        img.unsqueeze(0).unsqueeze(0), G1.unsqueeze(0).unsqueeze(0), padding=G1.shape[-1] // 2
    )
    buff1 = F.conv2d(
        img.unsqueeze(0).unsqueeze(0), G2.unsqueeze(0).unsqueeze(0), padding=G2.shape[-1] // 2
    )
    return buff / (buff1 + 1e-10) - 1


def Qcb_function(ir_img_tensor, vi_img_tensor, f_img_tensor):
    device = ir_img_tensor.device
    eps = 1e-10

    ir_img_tensor = ir_img_tensor.double().to(device)
    vi_img_tensor = vi_img_tensor.double().to(device)
    f_img_tensor = f_img_tensor.double().to(device)

    def norm01(x):
        return (x - x.min()) / (x.max() - x.min() + eps)

    ir_img_tensor = norm01(ir_img_tensor)
    vi_img_tensor = norm01(vi_img_tensor)
    f_img_tensor = norm01(f_img_tensor)

    f0 = 15.3870
    f1 = 1.3456
    a = 0.7622
    k = 1
    h = 1
    p = 3
    q = 2
    Z = 0.0001
    hang, lie = ir_img_tensor.shape[-2:]

    # 尺寸检查：高斯核固定 31x31，图像过小则直接返回最差值
    if hang < 31 or lie < 31:
        # 可选打印警告：print(f"Warning: Qcb requires image size >=31x31, got {hang}x{lie}, returning 0.0")
        return 0.0

    # 对比敏感度滤波 (CSF)
    u, v = torch.meshgrid(
        torch.fft.fftfreq(hang, device=device), torch.fft.fftfreq(lie, device=device), indexing="ij"
    )
    u = u * (hang / 30)
    v = v * (lie / 30)
    r = torch.sqrt(u**2 + v**2)
    Sd = (torch.exp(-((r / f0) ** 2)) - a * torch.exp(-((r / f1) ** 2))).to(device)

    fim1 = torch.fft.ifft2(torch.fft.fft2(ir_img_tensor) * Sd).real
    fim2 = torch.fft.ifft2(torch.fft.fft2(vi_img_tensor) * Sd).real
    ffim = torch.fft.ifft2(torch.fft.fft2(f_img_tensor) * Sd).real

    G1 = gaussian2d(hang, lie, 2, device).to(device)
    G2 = gaussian2d(hang, lie, 4, device).to(device)
    C1 = contrast(G1, G2, fim1)
    C2 = contrast(G1, G2, fim2)
    Cf = contrast(G1, G2, ffim)

    C1P = (k * (torch.abs(C1) ** p)) / (h * (torch.abs(C1) ** q) + Z)
    C2P = (k * (torch.abs(C2) ** p)) / (h * (torch.abs(C2) ** q) + Z)
    CfP = (k * (torch.abs(Cf) ** p)) / (h * (torch.abs(Cf) ** q) + Z)

    C1P = torch.clamp(C1P, min=eps)
    C2P = torch.clamp(C2P, min=eps)
    CfP = torch.clamp(CfP, min=eps)

    mask1 = (C1P < CfP).double()
    Q1F = (C1P / CfP) * mask1 + (CfP / C1P) * (1 - mask1)
    mask2 = (C2P < CfP).double()
    Q2F = (C2P / CfP) * mask2 + (CfP / C2P) * (1 - mask2)

    ramda1 = (C1P**2) / (C1P**2 + C2P**2 + eps)
    ramda2 = (C2P**2) / (C1P**2 + C2P**2 + eps)
    Q = ramda1 * Q1F + ramda2 * Q2F
    Qcb = Q.mean().item()

    if np.isnan(Qcb) or np.isinf(Qcb):
        return 0.0
    return Qcb


def VIFF_function(A, B, F):
    """Visual Information Fidelity for Fusion (Han et al., 2013).
    A, B: 两个源图 tensor; F: 融合图 tensor。越大越好。"""
    ref1 = A.double()
    ref2 = B.double()
    dist = F.double()
    sigma_nsq = 2.0
    eps = 1e-10
    num = 0.0
    den = 0.0

    for scale in range(1, 5):
        N = 2 ** (4 - scale + 1) + 1
        win = fspecial_gaussian((N, N), N / 5).double().to(A.device)

        if scale > 1:
            ref1, ref2, dist = convolve2d_stack(torch.stack([ref1, ref2, dist]), win)[:, ::2, ::2]

        mu1, mu2, muf = convolve2d_stack(torch.stack([ref1, ref2, dist]), win)

        mu1_sq, mu2_sq, muf_sq = mu1 * mu1, mu2 * mu2, muf * muf
        mu1_muf, mu2_muf = mu1 * muf, mu2 * muf

        sigma1_raw, sigma2_raw, sigmaf_raw, sigma1f_raw, sigma2f_raw = convolve2d_stack(
            torch.stack([ref1 * ref1, ref2 * ref2, dist * dist, ref1 * dist, ref2 * dist]),
            win,
        )
        sigma1_sq = sigma1_raw - mu1_sq
        sigma2_sq = sigma2_raw - mu2_sq
        sigmaf_sq = sigmaf_raw - muf_sq
        sigma1f = sigma1f_raw - mu1_muf
        sigma2f = sigma2f_raw - mu2_muf

        sigma1_sq = torch.clamp(sigma1_sq, min=0)
        sigma2_sq = torch.clamp(sigma2_sq, min=0)
        sigmaf_sq = torch.clamp(sigmaf_sq, min=0)

        # 把融合图看作各源图的“失真版本”，估计保留的视觉信息
        g1 = sigma1f / (sigma1_sq + eps)
        g2 = sigma2f / (sigma2_sq + eps)
        sv_sq1 = sigmaf_sq - g1 * sigma1f
        sv_sq2 = sigmaf_sq - g2 * sigma2f
        sv_sq1 = torch.clamp(sv_sq1, min=eps)
        sv_sq2 = torch.clamp(sv_sq2, min=eps)

        # F 从 A、B 各自保留的信息量
        VID1 = torch.log10(1 + g1**2 * sigma1_sq / (sv_sq1 + sigma_nsq))
        VID2 = torch.log10(1 + g2**2 * sigma2_sq / (sv_sq2 + sigma_nsq))
        # 源图本身的信息量
        VIND1 = torch.log10(1 + sigma1_sq / sigma_nsq)
        VIND2 = torch.log10(1 + sigma2_sq / sigma_nsq)

        # 按局部方差(显著性)对两源加权
        w1 = sigma1_sq / (sigma1_sq + sigma2_sq + eps)
        w2 = sigma2_sq / (sigma1_sq + sigma2_sq + eps)

        num += torch.sum(w1 * VID1 + w2 * VID2)
        den += torch.sum(w1 * VIND1 + w2 * VIND2)

    return (num / (den + eps)).item()


_iqa_cache = {}
_iqa_lock = threading.Lock()


def _get_iqa(name, device):
    import pyiqa

    key = (name, str(device))
    with _iqa_lock:
        if key not in _iqa_cache:
            _iqa_cache[key] = pyiqa.create_metric(name, device=device)
        return _iqa_cache[key]


def _iqa_score(name, image):
    if not isinstance(image, torch.Tensor):
        with Image.open(image) as source:
            image = TF.to_tensor(source.convert("RGB"))
    if image.ndim == 3:
        image = image.unsqueeze(0)
    return _get_iqa(name, image.device)(image.float()).item()


def NIQE_function(img):
    return _iqa_score("niqe", img)


def BRISQUE_function(img):
    return _iqa_score("brisque", img)


def MUSIQ_function(img):
    return _iqa_score("musiq", img)
