"""
ComfyUI-HP · pbr_tools（PBR 贴图辅助）
====================================

- **HPDepthToNormal** / **HPColorToNormal**：高度/深度或彩色亮度 → 切线空间法线（Sobel，与旧版行为一致）。
- **HPNormalizeNormal**：法线 RGB 解码 → 单位化 → 编码。
- **HPHeightHorizonAO**：单通道高度图 **地平线法** 近似环境光遮蔽（多方向、多步长采样）。

依赖 ``functional_tools`` 中的 ``_luminance_rgb_nhwc``、``_decode_normal_tangent`` 等，避免重复实现。
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

import comfy.model_management

from .functional_tools import (
    _decode_normal_tangent,
    _encode_normal_tangent,
    _ensure_image_nhwc,
    _gaussian_blur_nchw,
    _luminance_rgb_nhwc,
    _output_device,
    _sobel_kernels,
)


def _height_field_to_normal_sobel(
    depth_1ch: torch.Tensor,
    normal_intensity: float,
    delta_pixels: float,
    flip_x: bool,
    flip_y: bool,
    atrous_dilation: int = 1,
    atrous_passes: int = 1,
    prefilter_sigma: float = 0.0,
    gradient_kernel: str = "3x3",
) -> torch.Tensor:
    """单通道高度 [B,H,W,1] → 切线空间法线 RGB [0,1]。"""
    device = depth_1ch.device
    dtype = depth_1ch.dtype
    height, width = depth_1ch.shape[1:3]
    pixel_size_y = 1.0 / float(height)
    pixel_size_x = 1.0 / float(width)

    dpx = max(float(delta_pixels), 1e-6)
    denom_x = 8.0 * pixel_size_x * dpx
    denom_y = 8.0 * pixel_size_y * dpx

    gk = (gradient_kernel or "3x3").strip().lower()
    ks = 5 if gk in ("5x5", "5", "large") else 3
    sobel_x, sobel_y, pad_mul = _sobel_kernels(device, dtype, ks)

    dhwc = depth_1ch.permute(0, 3, 1, 2)
    if float(prefilter_sigma) > 1e-6:
        dhwc = _gaussian_blur_nchw(dhwc, float(prefilter_sigma))

    passes = max(1, min(int(atrous_passes), 16))
    base_d = max(1, int(atrous_dilation))
    max_d = max(1, min(height, width) // 2)

    grad_x_acc: Optional[torch.Tensor] = None
    grad_y_acc: Optional[torch.Tensor] = None
    count = 0

    for p in range(passes):
        d = base_d * (2**p)
        d = min(d, max_d)
        pad = pad_mul * d
        dhwc_pad = F.pad(dhwc, (pad, pad, pad, pad), mode="replicate")
        gx = F.conv2d(dhwc_pad, sobel_x, padding=0, dilation=d) / (denom_x * float(d))
        gy = F.conv2d(dhwc_pad, sobel_y, padding=0, dilation=d) / (denom_y * float(d))

        if grad_x_acc is None:
            grad_x_acc = gx
            grad_y_acc = gy
        else:
            grad_x_acc = grad_x_acc + gx
            grad_y_acc = grad_y_acc + gy
        count += 1

    grad_x = (grad_x_acc / float(count)).permute(0, 2, 3, 1)
    grad_y = (grad_y_acc / float(count)).permute(0, 2, 3, 1)

    ni = float(normal_intensity)
    normal_maps = torch.cat(
        [-grad_x * ni, grad_y * ni, torch.ones_like(grad_x)],
        dim=-1,
    )
    normal_maps = F.normalize(normal_maps, p=2, dim=-1, eps=1e-6)

    if flip_x:
        normal_maps[..., 0] *= -1
    if flip_y:
        normal_maps[..., 1] *= -1

    return (normal_maps + 1.0) / 2.0


def _color_image_to_height_1ch(x: torch.Tensor, luma_mode: str) -> torch.Tensor:
    """[B,H,W,C] 已归一化 0–1 → 单通道伪高度 [B,H,W,1]。"""
    c = x.shape[-1]
    if c >= 3:
        return _luminance_rgb_nhwc(x[..., :3], luma_mode)
    if c == 1:
        return x[..., :1]
    return x.mean(dim=-1, keepdim=True)


def _scalar1_to_rgb_nhwc(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] == 1:
        return x.repeat(1, 1, 1, 3)
    return x


def _horizon_ao_nchw(
    h: torch.Tensor,
    num_dirs: int,
    max_r: int,
    height_scale: float,
    strength: float,
) -> torch.Tensor:
    """
    h: [B,1,H,W]。返回 [B,1,H,W]，值越大越亮（少遮蔽）。白≈1 未遮蔽，暗≈遮蔽。
    """
    B, _, H, W = h.shape
    device = h.device
    dtype = h.dtype
    max_r = max(1, min(int(max_r), min(H, W) // 2))
    num_dirs = max(4, min(int(num_dirs), 64))
    pad = max_r
    hp = F.pad(h, (pad, pad, pad, pad), mode="replicate")

    occ_sum = torch.zeros(B, 1, H, W, device=device, dtype=dtype)
    hs = float(height_scale)
    st = max(0.0, float(strength))

    for d in range(num_dirs):
        theta = 2.0 * math.pi * d / float(num_dirs)
        dx = math.cos(theta)
        dy = math.sin(theta)
        max_elev = torch.zeros(B, 1, H, W, device=device, dtype=dtype)
        for step in range(1, max_r + 1):
            ix = int(round(dx * float(step)))
            iy = int(round(dy * float(step)))
            shifted = hp[:, :, pad + iy : pad + iy + H, pad + ix : pad + ix + W]
            dh = shifted - h
            dh_pos = F.relu(dh)
            dist = max(float(step), 1e-3)
            elev = torch.atan2(dh_pos * hs, torch.full_like(dh_pos, dist))
            max_elev = torch.maximum(max_elev, elev)
        occ_sum = occ_sum + torch.sin(torch.clamp(max_elev, max=math.pi * 0.5))

    ao = 1.0 - (occ_sum / float(num_dirs)) * st
    return ao.clamp(0.0, 1.0)


class HPNormalizeNormal:
    """
    切线空间法线贴图 **单位化**：RGB 解码为 ``(nx, ny, nz)`` 后 ``F.normalize``，再编码回 ``[0,1]``。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "normal_map": ("IMAGE",),
                "invert_r": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "解码前反转 R（切线 X / nx）"},
                ),
                "invert_g": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "解码前反转 G（切线 Y / ny）"},
                ),
                "invert_b": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "解码前反转 B（切线 Z / nz）"},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normal_map",)
    FUNCTION = "apply"
    CATEGORY = "image/pbr"

    def apply(
        self,
        normal_map: torch.Tensor,
        invert_r: bool,
        invert_g: bool,
        invert_b: bool,
    ):
        device = comfy.model_management.get_torch_device()
        x = _ensure_image_nhwc(normal_map.float().to(device))
        if x.shape[-1] < 3:
            raise ValueError("normal_map 至少需要 3 通道（切线法线 RGB）")

        rgb = x[..., :3]
        if float(rgb.max().item()) > 1.0:
            rgb = rgb / 255.0

        n = _decode_normal_tangent(rgb, invert_r, invert_g, invert_b)
        n = F.normalize(n, p=2, dim=-1, eps=1e-6)
        out_rgb = _encode_normal_tangent(n)

        if x.shape[-1] > 3:
            out = torch.cat([out_rgb, x[..., 3:]], dim=-1)
        else:
            out = out_rgb

        return (out.to(_output_device()),)


class HPDepthToNormal:
    """
    深度图 → 切线空间法线（Sobel；可选 atrous、prefilter、5×5）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth_maps": ("IMAGE",),
                "normal_intensity": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01}),
                "delta_pixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 32.0,
                        "step": 0.05,
                        "tooltip": "乘在 Sobel 梯度分母 (8×pixel_size) 上；>1 更平滑，<1 更锐利。",
                    },
                ),
                "flip_x": ("BOOLEAN", {"default": True}),
                "flip_y": ("BOOLEAN", {"default": False}),
                "depth_scale": ("FLOAT", {"default": 1.0, "min": 0.02, "max": 2.0, "step": 0.01}),
                "atrous_dilation": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 16,
                        "tooltip": "空洞 Sobel 的基础 dilation",
                    },
                ),
                "atrous_passes": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 8,
                        "tooltip": "多尺度梯度平均",
                    },
                ),
                "prefilter_sigma": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 16.0,
                        "step": 0.05,
                        "tooltip": "求导前对高度高斯模糊（σ，像素）",
                    },
                ),
                "gradient_kernel": (
                    ["3x3", "5x5"],
                    {"default": "3x3", "tooltip": "Sobel 核尺寸"},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normal_map",)
    FUNCTION = "convert_depth_to_normal"
    CATEGORY = "image/pbr"

    def convert_depth_to_normal(
        self,
        depth_maps: torch.Tensor,
        normal_intensity: float,
        delta_pixels: float,
        flip_x: bool,
        flip_y: bool,
        depth_scale: float,
        atrous_dilation: int,
        atrous_passes: int,
        prefilter_sigma: float,
        gradient_kernel: str,
    ):
        device = comfy.model_management.get_torch_device()
        depth_maps = _ensure_image_nhwc(depth_maps.float().to(device))

        if depth_maps.max() > 1.0:
            depth_maps = depth_maps / 255.0

        if depth_maps.shape[-1] > 1:
            depth_maps = depth_maps[..., 0].unsqueeze(-1)

        depth_maps = depth_maps * (depth_scale / 5.0)

        normal_maps = _height_field_to_normal_sobel(
            depth_maps,
            normal_intensity,
            delta_pixels,
            flip_x,
            flip_y,
            atrous_dilation,
            atrous_passes,
            prefilter_sigma,
            gradient_kernel,
        )

        return (normal_maps.to(_output_device()),)


class HPColorToNormal:
    """
    彩色图 → 亮度伪高度 → Sobel 法线（与 **HPDepthToNormal** 共用 Sobel 参数）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "luma_mode": (
                    ["Rec.709", "Rec.601", "Average"],
                    {"default": "Rec.709", "tooltip": "RGB：亮度公式；单通道：无效"},
                ),
                "normal_intensity": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01}),
                "delta_pixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 32.0,
                        "step": 0.05,
                        "tooltip": "Sobel 分母尺度",
                    },
                ),
                "flip_x": ("BOOLEAN", {"default": True}),
                "flip_y": ("BOOLEAN", {"default": False}),
                "depth_scale": ("FLOAT", {"default": 1.0, "min": 0.02, "max": 2.0, "step": 0.01}),
                "atrous_dilation": ("INT", {"default": 1, "min": 1, "max": 16}),
                "atrous_passes": ("INT", {"default": 1, "min": 1, "max": 8}),
                "prefilter_sigma": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 16.0, "step": 0.05},
                ),
                "gradient_kernel": (["3x3", "5x5"], {"default": "3x3"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normal_map",)
    FUNCTION = "convert_color_to_normal"
    CATEGORY = "image/pbr"

    def convert_color_to_normal(
        self,
        image: torch.Tensor,
        luma_mode: str,
        normal_intensity: float,
        delta_pixels: float,
        flip_x: bool,
        flip_y: bool,
        depth_scale: float,
        atrous_dilation: int,
        atrous_passes: int,
        prefilter_sigma: float,
        gradient_kernel: str,
    ):
        device = comfy.model_management.get_torch_device()
        x = _ensure_image_nhwc(image.float().to(device))

        if x.max() > 1.0:
            x = x / 255.0

        height_1ch = _color_image_to_height_1ch(x, luma_mode)
        height_1ch = height_1ch * (float(depth_scale) / 5.0)

        normal_maps = _height_field_to_normal_sobel(
            height_1ch,
            normal_intensity,
            delta_pixels,
            flip_x,
            flip_y,
            atrous_dilation,
            atrous_passes,
            prefilter_sigma,
            gradient_kernel,
        )

        return (normal_maps.to(_output_device()),)


class HPHeightHorizonAO:
    """
    单通道 **高度/深度** 图 → **地平线法** 近似 AO。

    多方位角沿射线步进，取各方向最大仰角并合成遮蔽；亮部=少遮蔽，暗部=凹缝/被挡区域。
    ``height_scale`` 把 0–1 高度差映射到与像素步长相称的坡度（与法线管线一致时可从 0.2–2 试）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "height_map": ("IMAGE",),
                "height_channel": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 3,
                        "step": 1,
                        "tooltip": "用作高度的通道索引（灰度/深度用 0）",
                    },
                ),
                "num_directions": (
                    "INT",
                    {
                        "default": 12,
                        "min": 4,
                        "max": 64,
                        "step": 1,
                        "tooltip": "方位角采样数，越多越稳、越慢",
                    },
                ),
                "max_radius": (
                    "INT",
                    {
                        "default": 32,
                        "min": 4,
                        "max": 256,
                        "step": 1,
                        "tooltip": "每条射线最大步长（像素）",
                    },
                ),
                "height_scale": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 32.0,
                        "step": 0.05,
                        "tooltip": "高度差相对像素距离的权重；越大 AO 对比越强",
                    },
                ),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.05,
                        "tooltip": "整体遮蔽强度",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("ambient_occlusion",)
    FUNCTION = "compute"
    CATEGORY = "image/pbr"

    def compute(
        self,
        height_map: torch.Tensor,
        height_channel: int,
        num_directions: int,
        max_radius: int,
        height_scale: float,
        strength: float,
    ):
        device = comfy.model_management.get_torch_device()
        x = _ensure_image_nhwc(height_map.float().to(device))
        if x.max() > 1.0:
            x = x / 255.0

        c = x.shape[-1]
        ch = min(int(height_channel), c - 1)
        h = x[..., ch : ch + 1].permute(0, 3, 1, 2).contiguous()

        ao = _horizon_ao_nchw(
            h,
            num_directions,
            max_radius,
            height_scale,
            strength,
        )
        ao_nhwc = ao.permute(0, 2, 3, 1).contiguous()
        ao_nhwc = _scalar1_to_rgb_nhwc(ao_nhwc)
        return (ao_nhwc.to(_output_device()),)


NODE_CLASS_MAPPINGS = {
    "HPNormalizeNormal": HPNormalizeNormal,
    "HPDepthToNormal": HPDepthToNormal,
    "HPColorToNormal": HPColorToNormal,
    "HPHeightHorizonAO": HPHeightHorizonAO,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HPNormalizeNormal": "HP Normalize Normal（法线单位化）",
    "HPDepthToNormal": "HP Depth To Normal",
    "HPColorToNormal": "HP Color To Normal",
    "HPHeightHorizonAO": "HP Height Horizon AO（地平线遮蔽）",
}
