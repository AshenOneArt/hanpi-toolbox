"""
ComfyUI-HP · image_filter_tools（图像滤波 / 去噪工具节点）
============================================================

专为处理 ViT 类深度估计模型（Depth Anything V2/V3 等）产生的 patch 网格伪影设计，
同时提供通用图像滤波工具。

节点说明
---------
- **HPGuidedFilter**：引导滤波 ── 以 guide 图像（通常为原始彩色照片）引导 src 图像
  （深度图 / 法线图）平滑，在保留结构边缘的同时去除 patch 网格噪声；
  不接 guide 时自引导（自身为引导）。
- **HPFFTDestripe**：FFT 频域去条纹 ── 在频谱中心十字区域压制水平 / 垂直周期性噪声，
  适合有规则网格条纹的图；strength 控制与原图的混合比例。
- **HPBilateralFilter**：双边滤波 ── 同时在空间域和值域平滑，保留清晰边缘；
  sigma_range 越小边缘越锐利，越大越接近高斯模糊。
- **HPGaussianBlur**：高斯模糊 ── 可分离高斯模糊节点，支持调节 sigma。

推荐工作流（去除深度图 patch 伪影后转法线）
------------------------------------------
    原始彩色图 ──────────────────────┐
                                     │ (guide)
    深度图 ──► HPGuidedFilter ──────►│──► 平滑深度图 ──► HPDepthToNormal ──► 干净法线图

GPU / 设备约定
--------------
- 计算设备：``comfy.model_management.get_torch_device()``
- 输出设备：``comfy.model_management.intermediate_device()``
- 所有节点均在 NHWC float32 [0,1] 下工作；内部运算临时转 NCHW。
- FFT 去条纹需要 ``torch.fft``（PyTorch ≥ 1.7），GPU 上运行。

内存提示
--------
- ``HPBilateralFilter``：内存为 O(N·C·H·W·k²)，k = 2·radius+1；
  radius > 6 或大图时建议在 CPU 上运行或拆分 batch。
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

import comfy.model_management

from .functional_tools import (
    _ensure_image_nhwc,
    _gaussian_blur_nchw,
    _output_device,
)


# ─────────────────────────────────────────────────────────────────────────────
# 内部工具
# ─────────────────────────────────────────────────────────────────────────────

def _load_image_nhwc(image: torch.Tensor) -> torch.Tensor:
    """标准化加载：NHWC float32 [0,1]，搬到计算设备。"""
    device = comfy.model_management.get_torch_device()
    x = _ensure_image_nhwc(image.float().to(device))
    mx = float(x.max().item())
    mn = float(x.min().item())
    if mx > 1.0 and mx <= 255.5 and mx >= 128.0 and mn >= 0.0:
        x = x / 255.0
    return x


def _to_nchw(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 3, 1, 2).contiguous()


def _to_nhwc(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 3, 1).contiguous()


def _maybe_clamp(x: torch.Tensor, clamp_output: bool) -> torch.Tensor:
    return x.clamp(0.0, 1.0) if clamp_output else x


# ─────────────────────────────────────────────────────────────────────────────
# 引导滤波（Guided Filter, He et al. 2013）
# ─────────────────────────────────────────────────────────────────────────────

def _box_filter_nchw(x: torch.Tensor, r: int) -> torch.Tensor:
    """均值（盒式）滤波，半径 r，边界 reflect。"""
    k = 2 * r + 1
    x_p = F.pad(x, (r, r, r, r), mode="reflect")
    return F.avg_pool2d(x_p, kernel_size=k, stride=1, padding=0)


def _guided_filter_nchw(
    guide: torch.Tensor,
    src: torch.Tensor,
    r: int,
    eps: float,
) -> torch.Tensor:
    """
    引导滤波核心（NCHW float）。

    guide 为多通道时先转 Rec.709 亮度作单通道引导；
    src 的每个通道独立滤波，通道数可与 guide 不同。

    输出值域与 src 相同（未做 clamp）。
    """
    C_g = guide.shape[1]
    if C_g >= 3:
        luma = (
            0.2126 * guide[:, 0:1]
            + 0.7152 * guide[:, 1:2]
            + 0.0722 * guide[:, 2:3]
        )
    else:
        luma = guide[:, 0:1]

    mean_l = _box_filter_nchw(luma, r)
    mean_l2 = _box_filter_nchw(luma * luma, r)
    var_l = mean_l2 - mean_l * mean_l  # 局部方差

    out_channels: list[torch.Tensor] = []
    for c in range(src.shape[1]):
        s = src[:, c : c + 1]
        mean_s = _box_filter_nchw(s, r)
        mean_ls = _box_filter_nchw(luma * s, r)
        cov_ls = mean_ls - mean_l * mean_s  # 局部协方差

        a = cov_ls / (var_l + eps)
        b = mean_s - a * mean_l

        mean_a = _box_filter_nchw(a, r)
        mean_b = _box_filter_nchw(b, r)
        out_channels.append(mean_a * luma + mean_b)

    return torch.cat(out_channels, dim=1)


def _weighted_box_filter_nchw(
    x: torch.Tensor, w: torch.Tensor, r: int
) -> torch.Tensor:
    """
    加权均值滤波：sum(w·x) / sum(w)，边界 reflect。

    x: [N, C, H, W]
    w: [N, 1, H, W]，范围 [0,1]；广播到所有通道。
    """
    wx = _box_filter_nchw(w * x, r)
    w_sum = _box_filter_nchw(w, r)
    return wx / w_sum.clamp(min=1e-8)


def _guided_filter_weighted_nchw(
    guide: torch.Tensor,
    src: torch.Tensor,
    weight: torch.Tensor,
    r: int,
    eps: float,
) -> torch.Tensor:
    """
    加权引导滤波（Weighted Guided Filter）。

    在标准引导滤波的每个窗口统计量（均值、协方差、方差）里，
    用 weight 对邻域像素加权，使深度不连续处（weight≈0）的像素
    几乎不参与统计，从而阻断高深度区域向低深度区域的「扩散」。

    weight: [N, 1, H, W]，由 HPDepthEdgeWeight 生成；
            深度平坦区 ≈ 1（正常参与），深度断层处 ≈ 0（被压制）。
    """
    C_g = guide.shape[1]
    if C_g >= 3:
        luma = (
            0.2126 * guide[:, 0:1]
            + 0.7152 * guide[:, 1:2]
            + 0.0722 * guide[:, 2:3]
        )
    else:
        luma = guide[:, 0:1]

    mean_l = _weighted_box_filter_nchw(luma, weight, r)
    mean_l2 = _weighted_box_filter_nchw(luma * luma, weight, r)
    var_l = mean_l2 - mean_l * mean_l

    out_channels: list[torch.Tensor] = []
    for c in range(src.shape[1]):
        s = src[:, c : c + 1]
        mean_s = _weighted_box_filter_nchw(s, weight, r)
        mean_ls = _weighted_box_filter_nchw(luma * s, weight, r)
        cov_ls = mean_ls - mean_l * mean_s

        a = cov_ls / (var_l + eps)
        b = mean_s - a * mean_l

        mean_a = _weighted_box_filter_nchw(a, weight, r)
        mean_b = _weighted_box_filter_nchw(b, weight, r)
        out_channels.append(mean_a * luma + mean_b)

    return torch.cat(out_channels, dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# FFT 频域去条纹
# ─────────────────────────────────────────────────────────────────────────────

def _fft_destripe_nchw(
    x: torch.Tensor,
    notch_width: int,
    preserve_center: int,
    strength: float,
) -> torch.Tensor:
    """
    FFT 频域去条纹（NCHW float）。

    在频谱中心建立十字形陷波掩码（suppresses horizontal / vertical stripes）：
    - notch_width：十字臂宽（单侧半宽，像素）
    - preserve_center：DC 中心保护区半径（避免低频细节被误删）
    - strength：滤波结果与原图的混合权重（1.0 = 完全用滤波结果）
    """
    N, C, H, W = x.shape
    device = x.device

    ch, cw = H // 2, W // 2
    hw = max(1, int(notch_width))
    pc = max(0, int(preserve_center))

    # 陷波掩码：1 = 保留，0 = 抑制
    mask = torch.ones(H, W, device=device, dtype=torch.float32)
    mask[max(0, ch - hw) : min(H, ch + hw + 1), :] = 0.0   # 水平条纹 → 频域水平轴
    mask[:, max(0, cw - hw) : min(W, cw + hw + 1)] = 0.0   # 垂直条纹 → 频域垂直轴
    if pc > 0:
        mask[
            max(0, ch - pc) : min(H, ch + pc + 1),
            max(0, cw - pc) : min(W, cw + pc + 1),
        ] = 1.0  # 恢复 DC / 低频区

    results: list[torch.Tensor] = []
    for n in range(N):
        channels: list[torch.Tensor] = []
        for c in range(C):
            f = torch.fft.fft2(x[n, c])
            fshift = torch.fft.fftshift(f)
            fshift_f = torch.view_as_real(fshift) * mask.unsqueeze(-1)
            fshift_f = torch.view_as_complex(fshift_f.contiguous())
            f_ishift = torch.fft.ifftshift(fshift_f)
            channels.append(torch.fft.ifft2(f_ishift).real)
        results.append(torch.stack(channels, dim=0))

    filtered = torch.stack(results, dim=0)
    return x * (1.0 - float(strength)) + filtered * float(strength)


# ─────────────────────────────────────────────────────────────────────────────
# 双边滤波（vectorized unfold 实现）
# ─────────────────────────────────────────────────────────────────────────────

def _bilateral_filter_nchw(
    x: torch.Tensor,
    r: int,
    sigma_s: float,
    sigma_r: float,
) -> torch.Tensor:
    """
    双边滤波（NCHW float）。

    使用 unfold 向量化实现（无 Python 循环），GPU 友好。
    内存开销约 O(N·C·H·W·(2r+1)²)，r 较大时请注意 VRAM。

    - sigma_s：空间高斯 sigma（像素距离）
    - sigma_r：值域高斯 sigma（像素值差异，0–1 范围；越小边缘越锐利）
    """
    N, C, H, W = x.shape
    device = x.device
    k = 2 * r + 1

    coords = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    # 空间权重 [1,1,1,1,k²]
    sp_w = torch.exp(-(gx**2 + gy**2) / (2.0 * float(sigma_s) ** 2)).view(
        1, 1, 1, 1, k * k
    )

    x_padded = F.pad(x, (r, r, r, r), mode="reflect")
    # patches: [N, C, H, W, k, k]
    patches = x_padded.unfold(2, k, 1).unfold(3, k, 1)
    patches = patches.contiguous().view(N, C, H, W, k * k)  # [N,C,H,W,k²]

    center = x.unsqueeze(-1)  # [N,C,H,W,1]
    range_w = torch.exp(
        -((patches - center) ** 2) / (2.0 * float(sigma_r) ** 2)
    )  # [N,C,H,W,k²]

    weights = sp_w * range_w
    out = (weights * patches).sum(-1) / weights.sum(-1).clamp(min=1e-8)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 节点：HPGuidedFilter
# ─────────────────────────────────────────────────────────────────────────────

class HPGuidedFilter:
    """
    引导滤波（Guided Filter）。

    以 ``guide``（通常为原始彩色照片）引导 ``src``（深度图 / 法线图）平滑，
    保留结构边缘的同时去除 ViT patch 网格噪声。

    - 不接 ``guide`` 时自动以 ``src`` 自身为引导（Self-Guided）。
    - 接入 ``weight``（由 ``HPDepthEdgeWeight`` 生成）时，启用 **加权引导滤波**：
      深度断层处权重≈0，阻断高深度向低深度的扩散/出血；
      深度平坦区权重≈1，正常平滑。
    - ``radius``：引导窗口半径（越大越平滑，典型值 4–16）。
    - ``eps``：正则化系数，控制「允许跨越多强的边缘」；越小保边越强，越大越接近模糊。

    典型用法
    ---------
    原始照片 ──────────────────────────(guide)──┐
    深度图 → HPDepthEdgeWeight → (weight)       │
                  └──────────────────────────►  HPGuidedFilter → HPDepthToNormal
    深度图 ──────────────────────────── (src) ──┘
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "src": ("IMAGE", {"tooltip": "待平滑图像（深度图 / 法线图 / 任意图）"}),
                "radius": (
                    "INT",
                    {
                        "default": 8,
                        "min": 1,
                        "max": 64,
                        "step": 1,
                        "tooltip": "引导窗口半径（像素）；越大越平滑",
                    },
                ),
                "eps": (
                    "FLOAT",
                    {
                        "default": 0.01,
                        "min": 1e-6,
                        "max": 1.0,
                        "step": 0.001,
                        "tooltip": "正则化系数；越小保边越强（典型范围 0.001–0.1）",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "True：输出 clamp 到 0–1"},
                ),
            },
            "optional": {
                "guide": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "引导图像（原始彩色照片效果最佳）；"
                            "不接则以 src 自身为引导（Self-Guided）"
                        )
                    },
                ),
                "weight": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "逐像素权重图（建议由 HPDepthEdgeWeight 生成）；"
                            "1=正常参与统计，0=被压制；"
                            "用于阻断深度断层处的扩散/出血"
                        )
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/filter"

    def apply(
        self,
        src: torch.Tensor,
        radius: int,
        eps: float,
        clamp_output: bool,
        guide: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
    ):
        src_t = _load_image_nhwc(src)
        H, W = src_t.shape[1], src_t.shape[2]

        if guide is not None:
            guide_t = _load_image_nhwc(guide)
            if guide_t.shape[1:3] != (H, W):
                guide_t = _to_nhwc(
                    F.interpolate(
                        _to_nchw(guide_t), size=(H, W),
                        mode="bilinear", align_corners=False,
                    )
                )
            b = max(src_t.shape[0], guide_t.shape[0])
            src_t = src_t.expand(b, -1, -1, -1).contiguous()
            guide_t = guide_t.expand(b, -1, -1, -1).contiguous()
        else:
            guide_t = src_t

        src_nchw = _to_nchw(src_t)
        guide_nchw = _to_nchw(guide_t)

        if weight is not None:
            w_t = _load_image_nhwc(weight)
            # 尺寸对齐
            if w_t.shape[1:3] != (H, W):
                w_t = _to_nhwc(
                    F.interpolate(
                        _to_nchw(w_t), size=(H, W),
                        mode="bilinear", align_corners=False,
                    )
                )
            # 多通道权重取均值，压缩为单通道 [N, 1, H, W]
            w_nchw = _to_nchw(w_t.expand(src_t.shape[0], -1, -1, -1).contiguous())
            w_nchw = w_nchw.mean(dim=1, keepdim=True).clamp(0.0, 1.0)
            out_nchw = _guided_filter_weighted_nchw(
                guide_nchw, src_nchw, w_nchw, int(radius), float(eps)
            )
        else:
            out_nchw = _guided_filter_nchw(guide_nchw, src_nchw, int(radius), float(eps))

        out = _to_nhwc(out_nchw)
        out = _maybe_clamp(out, clamp_output)
        return (out.to(_output_device()),)


# ─────────────────────────────────────────────────────────────────────────────
# 节点：HPFFTDestripe
# ─────────────────────────────────────────────────────────────────────────────

class HPFFTDestripe:
    """
    FFT 频域去条纹。

    在频谱中心建立十字形陷波掩码，抑制水平 / 垂直方向的周期性噪声，
    再逆变换回空域。适合处理 ViT patch 网格、扫描仪条纹等有规则周期噪声。

    - ``notch_width``：陷波宽度（频域像素，通常 1–4 即可）。
    - ``preserve_center``：DC 中心保护半径（保留低频细节，避免整体亮度 / 颜色偏移）。
    - ``strength``：混合权重（0 = 原图不变，1 = 完全用滤波结果；可先从低值试起）。

    注意：若条纹频率不在中心十字上，需结合频谱可视化调整参数。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "notch_width": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 32,
                        "step": 1,
                        "tooltip": "频域陷波宽度（单侧半宽像素）；过大会损失细节",
                    },
                ),
                "preserve_center": (
                    "INT",
                    {
                        "default": 10,
                        "min": 0,
                        "max": 128,
                        "step": 1,
                        "tooltip": "DC 低频保护区半径；建议 ≥ notch_width×2",
                    },
                ),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "与原图混合比例：0=不处理，1=完全滤波",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "True：输出 clamp 到 0–1"},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/filter"

    def apply(
        self,
        image: torch.Tensor,
        notch_width: int,
        preserve_center: int,
        strength: float,
        clamp_output: bool,
    ):
        x = _load_image_nhwc(image)
        x_nchw = _to_nchw(x)

        out_nchw = _fft_destripe_nchw(
            x_nchw,
            notch_width=int(notch_width),
            preserve_center=int(preserve_center),
            strength=float(strength),
        )

        out = _to_nhwc(out_nchw)
        out = _maybe_clamp(out, clamp_output)
        return (out.to(_output_device()),)


# ─────────────────────────────────────────────────────────────────────────────
# 节点：HPBilateralFilter
# ─────────────────────────────────────────────────────────────────────────────

class HPBilateralFilter:
    """
    双边滤波（Bilateral Filter）。

    同时在空间域（距离权重）和值域（亮度差异权重）平滑，保留清晰边缘。

    - ``radius``：滤波半径（kernel_size = 2·radius+1）；越大越平滑，速度越慢。
    - ``sigma_space``：空间高斯 sigma（像素）；控制「多远的像素参与平滑」。
    - ``sigma_range``：值域高斯 sigma（0–1 范围）；越小边缘越锐利，越大趋近高斯模糊。

    内存提示：开销约 O(N·C·H·W·(2r+1)²)；radius > 5 或大图时建议缩小图像再滤波。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "radius": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 8,
                        "step": 1,
                        "tooltip": "滤波半径；kernel_size = 2r+1；越大越平滑",
                    },
                ),
                "sigma_space": (
                    "FLOAT",
                    {
                        "default": 3.0,
                        "min": 0.1,
                        "max": 20.0,
                        "step": 0.1,
                        "tooltip": "空间高斯 sigma（像素）；控制邻域平滑范围",
                    },
                ),
                "sigma_range": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.001,
                        "max": 1.0,
                        "step": 0.005,
                        "tooltip": "值域高斯 sigma（0–1）；越小保边越强；建议 0.05–0.2",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "True：输出 clamp 到 0–1"},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/filter"

    def apply(
        self,
        image: torch.Tensor,
        radius: int,
        sigma_space: float,
        sigma_range: float,
        clamp_output: bool,
    ):
        x = _load_image_nhwc(image)
        x_nchw = _to_nchw(x)

        out_nchw = _bilateral_filter_nchw(
            x_nchw,
            r=int(radius),
            sigma_s=float(sigma_space),
            sigma_r=float(sigma_range),
        )

        out = _to_nhwc(out_nchw)
        out = _maybe_clamp(out, clamp_output)
        return (out.to(_output_device()),)


# ─────────────────────────────────────────────────────────────────────────────
# 节点：HPGaussianBlur
# ─────────────────────────────────────────────────────────────────────────────

class HPGaussianBlur:
    """
    可分离高斯模糊。

    使用 1D 可分离卷积实现（先横后竖），边界 replicate；
    复用 ``functional_tools`` 中的 ``_gaussian_blur_nchw``。

    - ``sigma``：高斯 sigma（像素）；kernel 半径自动设为 ``ceil(3·sigma)``。
    - ``sigma`` ≤ 0 时直通原图（无操作）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "sigma": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 0.0,
                        "max": 512.0,
                        "step": 0.1,
                        "tooltip": "高斯 sigma（像素）；0 = 直通不处理",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "True：输出 clamp 到 0–1"},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/filter"

    def apply(self, image: torch.Tensor, sigma: float, clamp_output: bool):
        x = _load_image_nhwc(image)

        if float(sigma) <= 1e-6:
            out = _maybe_clamp(x, clamp_output)
            return (out.to(_output_device()),)

        x_nchw = _to_nchw(x)
        out_nchw = _gaussian_blur_nchw(x_nchw, float(sigma))
        out = _to_nhwc(out_nchw)
        out = _maybe_clamp(out, clamp_output)
        return (out.to(_output_device()),)


# ─────────────────────────────────────────────────────────────────────────────
# 节点：HPDepthEdgeWeight
# ─────────────────────────────────────────────────────────────────────────────

class HPDepthEdgeWeight:
    """
    深度边缘权重图（Depth Edge Weight）。

    根据深度图的梯度幅度，生成 **[0,1]** 的逐像素权重图：

    - 深度平坦区（梯度小）→ 权重 ≈ **1**（保留，正常参与引导滤波统计）
    - 深度断层/边缘（梯度大）→ 权重 ≈ **0**（被压制，阻断跨边缘扩散）

    将此权重接入 ``HPGuidedFilter`` 的 ``weight`` 端口，
    可有效防止高深度区域向低深度区域出血。

    参数
    -----
    - ``sigma_depth``：深度梯度灵敏度。值越小，只有非常剧烈的深度断层才被压制；
      值越大，轻微的深度变化也会被压制（建议范围 0.02–0.15）。
    - ``blur_sigma``：计算梯度前先对深度图做高斯预模糊，去除深度图本身的噪声干扰；
      0 = 不预模糊（适合深度图已经较平滑的场景）。

    输出
    -----
    单通道灰度 IMAGE（白=高权重=平坦，黑=低权重=深度边缘）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth": (
                    "IMAGE",
                    {"tooltip": "深度图（单通道或多通道；多通道取第 1 通道）"},
                ),
                "sigma_depth": (
                    "FLOAT",
                    {
                        "default": 0.05,
                        "min": 0.001,
                        "max": 1.0,
                        "step": 0.005,
                        "tooltip": (
                            "深度梯度灵敏度：越小只压制锐利断层，"
                            "越大连平缓过渡也压制（建议 0.02–0.15）"
                        ),
                    },
                ),
                "blur_sigma": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 16.0,
                        "step": 0.1,
                        "tooltip": "计算梯度前预模糊深度图（去噪）；0 = 不模糊",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("weight",)
    FUNCTION = "apply"
    CATEGORY = "image/filter"

    def apply(
        self,
        depth: torch.Tensor,
        sigma_depth: float,
        blur_sigma: float,
    ):
        d = _load_image_nhwc(depth)
        device = d.device
        dtype = d.dtype

        # 取第 1 通道作为深度，转 NCHW 单通道
        d_nchw = _to_nchw(d)[:, 0:1, :, :]  # [N, 1, H, W]

        # 可选预模糊，抑制深度图噪声对梯度的影响
        if float(blur_sigma) > 1e-6:
            d_nchw = _gaussian_blur_nchw(d_nchw, float(blur_sigma))

        # 中心差分计算深度梯度（x / y 方向）
        cx = torch.tensor(
            [[-0.5, 0.0, 0.5]], device=device, dtype=dtype
        ).view(1, 1, 1, 3)
        cy = torch.tensor(
            [[-0.5], [0.0], [0.5]], device=device, dtype=dtype
        ).view(1, 1, 3, 1)

        d_px = F.pad(d_nchw, (1, 1, 0, 0), mode="reflect")
        d_py = F.pad(d_nchw, (0, 0, 1, 1), mode="reflect")
        grad_x = F.conv2d(d_px, cx, padding=0)  # [N, 1, H, W]
        grad_y = F.conv2d(d_py, cy, padding=0)  # [N, 1, H, W]

        # 梯度幅度（L2）
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2)

        # 转换为权重：梯度大 → 权重小
        sd = float(sigma_depth)
        weight = torch.exp(-grad_mag ** 2 / (2.0 * sd * sd))  # [N, 1, H, W]

        # 输出转回 NHWC，3 通道（RGB 灰度，兼容后续节点）
        weight_nhwc = _to_nhwc(weight.expand(-1, 3, -1, -1).contiguous())
        return (weight_nhwc.to(_output_device()),)


# ─────────────────────────────────────────────────────────────────────────────
# 节点：HPDA3Resize
# ─────────────────────────────────────────────────────────────────────────────

class HPDA3Resize:
    """
    DA3 / ViT 专用分辨率对齐（Resize to Nearest Multiple of 14）。

    Depth Anything V3（以及所有 ViT patch_size=14 的模型）要求输入分辨率是 **14 的整数倍**。
    若分辨率不对齐，模型内部会强制 padding，patch 边界处产生额外伪影（网格噪声）。

    本节点在保持宽高比的前提下，将图像缩放到最接近目标边长且是 14 倍数的分辨率：

    1. 若设置了 ``max_size``，先将长边缩到 ``max_size`` 以内（保持比例）。
    2. 将宽高分别对齐到最近的 14 倍数（可选 up / down / nearest 取整方向）。

    输出
    -----
    - ``image``：对齐后的图像
    - ``width`` / ``height``：实际输出分辨率（INT），便于后续节点引用

    参数
    -----
    - ``max_size``：长边最大像素数（0 = 不限制）；建议 DA3-Giant 用 1024，显存充足可用 1512。
    - ``rounding``：对 14 倍数的取整方向：
        - ``nearest``：最近整数倍（可能稍大或稍小）
        - ``up``：向上取整（保留更多像素）
        - ``down``：向下取整（严格不超原尺寸）
    - ``interpolation``：缩放插值方式（``bilinear`` 适合照片，``bicubic`` 适合细节纹理）。
    """

    _PATCH = 14

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "max_size": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 0,
                        "max": 8192,
                        "step": 14,
                        "tooltip": "长边最大像素数；0 = 不限制。建议 1024（DA3-Giant 显存友好）",
                    },
                ),
                "rounding": (
                    ["nearest", "up", "down"],
                    {
                        "default": "nearest",
                        "tooltip": (
                            "对 14 的取整方向：nearest=最近，up=向上，down=向下"
                        ),
                    },
                ),
                "interpolation": (
                    ["bilinear", "bicubic", "nearest"],
                    {"default": "bicubic"},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("image", "width", "height")
    FUNCTION = "apply"
    CATEGORY = "image/filter"

    @staticmethod
    def _align14(v: int, mode: str) -> int:
        p = HPDA3Resize._PATCH
        if mode == "up":
            return math.ceil(v / p) * p
        if mode == "down":
            return max(p, (v // p) * p)
        # nearest
        return max(p, round(v / p) * p)

    def apply(
        self,
        image: torch.Tensor,
        max_size: int,
        rounding: str,
        interpolation: str,
    ):
        x = _load_image_nhwc(image)
        N, H, W, C = x.shape

        # ── 1. 长边限制 ──────────────────────────────────────────────────────
        tH, tW = H, W
        if int(max_size) > 0:
            ms = int(max_size)
            if max(H, W) > ms:
                if H >= W:
                    tH = ms
                    tW = max(1, round(W * ms / H))
                else:
                    tW = ms
                    tH = max(1, round(H * ms / W))

        # ── 2. 对齐到 14 倍数 ────────────────────────────────────────────────
        tH = self._align14(tH, rounding)
        tW = self._align14(tW, rounding)

        # ── 3. 缩放 ──────────────────────────────────────────────────────────
        if tH == H and tW == W:
            out = x
        else:
            mode_map = {
                "bilinear": "bilinear",
                "bicubic": "bicubic",
                "nearest": "nearest",
            }
            imode = mode_map.get(interpolation, "bicubic")
            align = False if imode in ("bilinear", "bicubic") else None
            kwargs = {"align_corners": align} if align is not None else {}
            x_nchw = _to_nchw(x)
            out_nchw = F.interpolate(
                x_nchw, size=(tH, tW), mode=imode, **kwargs
            )
            out = _to_nhwc(out_nchw)

        return (out.to(_output_device()), int(tW), int(tH))


# ─────────────────────────────────────────────────────────────────────────────
# 节点注册
# ─────────────────────────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "HPGuidedFilter": HPGuidedFilter,
    "HPFFTDestripe": HPFFTDestripe,
    "HPBilateralFilter": HPBilateralFilter,
    "HPGaussianBlur": HPGaussianBlur,
    "HPDepthEdgeWeight": HPDepthEdgeWeight,
    "HPDA3Resize": HPDA3Resize,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HPGuidedFilter": "HP Guided Filter（引导滤波）",
    "HPFFTDestripe": "HP FFT Destripe（频域去条纹）",
    "HPBilateralFilter": "HP Bilateral Filter（双边滤波）",
    "HPGaussianBlur": "HP Gaussian Blur（高斯模糊）",
    "HPDepthEdgeWeight": "HP Depth Edge Weight（深度边缘权重）",
    "HPDA3Resize": "HP DA3 Resize（14倍数对齐）",
}
