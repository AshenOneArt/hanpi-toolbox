"""
ComfyUI-HP · functional_tools（功能工具 / Note 类节点）
====================================================

本文件与 ``DiffuseLighting`` 解耦，提供独立小工具节点；**不含** ``HP_LIGHTING`` 等打包类型
（打包类型见 ``DiffuseLighting.py`` 中的 ``HPLighting`` / ``HPLightingNote``）。

命名约定（Note / 输入）
------------------------
- **``*_st`` 后缀**：表示该入口支持 **纹理 / IMAGE** 驱动（逐像素或与图同尺寸），与纯标量滑条区分。
  当前实现：**``HPLerp.factor_st``** — 接 IMAGE 时为逐像素混合权重；未接时使用标量 ``factor``。
- **``HPSaturation.luma_mode``**：亮度权重可选 **Rec.709 / Rec.601 / Average**（彩色转法线见 ``pbr_tools.HPColorToNormal``）。
- 普通 **IMAGE** 输入（如 ``image_a`` / ``image_b``）名称可不带 ``_st``；需要强调「既可接图又可标量」的参
  数，用 ``foo`` + ``foo_st`` 成对出现（标量 + 可选纹理）。

GPU / 设备与张量约定
----------------------
- 计算设备：``comfy.model_management.get_torch_device()`` — 与 ComfyUI 主流程一致（**CUDA 可用则用 GPU**；
  无独显时多为 **CPU**；部分环境为 **MPS** 等，由 ComfyUI / PyTorch 决定）。
- 输出设备：``comfy.model_management.intermediate_device()``，与后续节点衔接。
- 本文件节点均在 **同一 Python 进程** 内执行，张量 **.to(device)** 后运算；**无需**在节点里单独写 CUDA 开关。
- **IMAGE** 布局：``N × H × W × C``（NHWC），浮点 **0–1**；若最大值 **> 1** 则按 **0~255** 归一化。
- **``HPUpscaleReadyNote``**：接 **Upscale Image (using Model)** 前，将 **3 维**、**BCHW 误接**、**C<3** 等规范为 **``[B,H,W,3]``**。

其它
----
- 法线相关节点（``HPNormalStrengthNote`` / ``HPNormalBlend``）按切线空间 **OpenGL 式** RGB 编码（需翻转时用 ``invert_r/g/b``）。
- 深度/彩色转法线、法线单位化、地平线 AO：**``pbr_tools``**。
- **``HPTextureTranslate``**：纹理 **环向平移**（``torch.roll``），边界 **repeat**；平移量 **相对分辨率**（``0.5`` = 宽/高的一半）。
- **``HPTileCrop``**：``HP Tile Preview`` 的 **逆变换**（同一 ``scale``）；Preview 以中心为锚点「缩小」查看四方连续时，本节点 **放大** 回与输入同尺寸的单周期观感。
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

import comfy.model_management


def _output_device():
    return comfy.model_management.intermediate_device()


def _ensure_image_nhwc(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 3:
        return x.unsqueeze(0)
    if x.dim() == 4:
        return x
    raise ValueError(
        f"IMAGE tensor must be 3D (H,W,C) or 4D (N,H,W,C), got {x.dim()}D shape {tuple(x.shape)}"
    )


def _image_nhwc_for_upscale(x: torch.Tensor) -> torch.Tensor:
    """
    Comfy ``Upscale Image (using Model)`` 要求 **4 维 BHWC、C≥3**。
    3 维处理：
      - ``shape[-1] <= 4`` → ``[H,W,C]`` 缺 batch → ``unsqueeze(0)``
      - ``shape[-1] >  4`` → ``[B,H,W]`` 缺通道（Chord rou/met）→ ``unsqueeze(-1)``
    单/双通道（C<3）→ 重复到 3 通道，避免 RealESRGAN 等模型报 channel 数不匹配。
    4 维且疑似 ``[B,C,H,W]``（C≤4 且 H,W 较大）→ ``permute`` 为 NHWC。
    4 通道（RGBA）→ 截取前 3 通道（RGB），丢弃 Alpha，兼容仅支持 3ch 的超分模型。
    """
    if x.dim() == 3:
        if x.shape[-1] <= 4:
            x = x.unsqueeze(0)
        else:
            x = x.unsqueeze(-1)
    if x.dim() != 4:
        raise ValueError(
            f"IMAGE tensor must be 3D or 4D for upscale, got {x.dim()}D shape {tuple(x.shape)}"
        )
    _b, d1, d2, d3 = x.shape
    if d1 <= 4 and d2 > 4 and d3 > 4:
        x = x.permute(0, 2, 3, 1).contiguous()
    if x.shape[-1] < 3:
        x = x.expand(-1, -1, -1, 3).contiguous()
    elif x.shape[-1] > 3:
        x = x[..., :3].contiguous()  # 截掉多余通道（如 RGBA→RGB），RealESRGAN 等仅支持 3ch
    return x


def _decode_normal_tangent(
    rgb: torch.Tensor,
    invert_r: bool,
    invert_g: bool,
    invert_b: bool,
) -> torch.Tensor:
    """RGB [0,1] -> tangent normals；反转在解码前对编码通道做 1-x。"""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    if invert_r:
        r = 1.0 - r
    if invert_g:
        g = 1.0 - g
    if invert_b:
        b = 1.0 - b
    nx = r * 2.0 - 1.0
    ny = g * 2.0 - 1.0
    nz = b * 2.0 - 1.0
    return torch.stack([nx, ny, nz], dim=-1)


def _encode_normal_tangent(n: torch.Tensor) -> torch.Tensor:
    """Unit tangent normals -> RGB [0,1]."""
    return n * 0.5 + 0.5


def _luminance_rgb_nhwc(rgb: torch.Tensor, luma_mode: str) -> torch.Tensor:
    """RGB [...,3] -> single channel luma [...,1]."""
    r = rgb[..., 0:1]
    g = rgb[..., 1:2]
    b = rgb[..., 2:3]
    m = (luma_mode or "rec709").lower().replace(".", "").replace("-", "")
    if m in ("rec709", "709", "bt709"):
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    if m in ("rec601", "601", "bt601"):
        return 0.299 * r + 0.587 * g + 0.114 * b
    if m in ("average", "avg", "mean"):
        return (r + g + b) / 3.0
    raise ValueError(f"Unknown luma_mode: {luma_mode!r}")


def _gaussian_blur_nchw(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """可分离高斯模糊；``x`` 为 NCHW，边界 **replicate**。"""
    if sigma <= 1e-6:
        return x
    dev = x.device
    dt = x.dtype
    radius = max(1, int(math.ceil(3.0 * sigma)))
    klen = 2 * radius + 1
    coords = torch.arange(-radius, radius + 1, device=dev, dtype=torch.float32)
    g = torch.exp(-(coords**2) / (2.0 * float(sigma) * float(sigma)))
    g = g / g.sum()
    g = g.to(dtype=dt)
    c = x.shape[1]
    pad = radius
    x_p = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    w_h = g.view(1, 1, 1, klen).expand(c, 1, 1, klen)
    out = F.conv2d(x_p, w_h, padding=0, groups=c)
    out = F.pad(out, (pad, pad, pad, pad), mode="replicate")
    w_v = g.view(1, 1, klen, 1).expand(c, 1, klen, 1)
    return F.conv2d(out, w_v, padding=0, groups=c)


def _sobel_kernels(device: torch.device, dtype: torch.dtype, ks: int):
    """返回 ``(sobel_x, sobel_y, padding_factor)``；``padding_factor`` 为相对 dilation 的 replicate 边宽（3×3→1，5×5→2）。"""
    if ks <= 3:
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device)
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device)
        return sx.to(dtype).view(1, 1, 3, 3), sy.to(dtype).view(1, 1, 3, 3), 1
    sx = torch.tensor(
        [
            [-1, -2, 0, 2, 1],
            [-4, -8, 0, 8, 4],
            [-6, -12, 0, 12, 6],
            [-4, -8, 0, 8, 4],
            [-1, -2, 0, 2, 1],
        ],
        dtype=torch.float32,
        device=device,
    )
    sy = sx.t()
    return sx.to(dtype).view(1, 1, 5, 5), sy.to(dtype).view(1, 1, 5, 5), 2


class HPNormalStrengthNote:
    """
    调整切线空间法线贴图的「强度」：在平面法线 (0,0,1) 与原始法线之间按 strength 插值/外推后归一化。
    strength=0 为完全平面；1 为原始；>1 增强凹凸感；<1 减弱。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "normal_map": ("IMAGE",),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 60.0,
                        "step": 0.01,
                        "tooltip": "0=平面法线，1=保持原图，>1 增强凹凸",
                    },
                ),
                "invert_r": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "反转 R 通道（切线 X / nx）"},
                ),
                "invert_g": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "反转 G 通道（切线 Y / ny）"},
                ),
                "invert_b": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "反转 B 通道（切线 Z / nz）"},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normal_map",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        normal_map: torch.Tensor,
        strength: float,
        invert_r: bool,
        invert_g: bool,
        invert_b: bool,
    ):
        device = comfy.model_management.get_torch_device()
        x = normal_map.to(device)
        rgb = x[..., :3]

        n = _decode_normal_tangent(rgb, invert_r, invert_g, invert_b)
        n = F.normalize(n, p=2, dim=-1, eps=1e-6)

        # flat = (0,0,1); n_out = normalize(flat + strength * (n - flat))
        flat = torch.tensor([0.0, 0.0, 1.0], dtype=n.dtype, device=device).view(1, 1, 1, 3)
        delta = n - flat
        n_out = flat + float(strength) * delta
        n_out = F.normalize(n_out, p=2, dim=-1, eps=1e-6)

        out_rgb = _encode_normal_tangent(n_out)

        if x.shape[-1] > 3:
            out = torch.cat([out_rgb, x[..., 3:]], dim=-1)
        else:
            out = out_rgb

        return (out.to(_output_device()),)


def _expand_batch_nhwc(image: torch.Tensor, batch_size: int) -> torch.Tensor:
    if image.shape[0] == batch_size:
        return image
    if image.shape[0] == 1:
        return image.expand(batch_size, -1, -1, -1)
    raise ValueError(
        "Batch mismatch: image batch must match reference or be 1, "
        f"got {image.shape[0]} vs {batch_size}"
    )


def _resize_nhwc_to_hw(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if image.shape[1] == height and image.shape[2] == width:
        return image
    x = image.permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
    return x.permute(0, 2, 3, 1)


def _mask_weight_from_image(fs: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """factor_st: [B,H,W,C] -> [B,H,W,1] weights in [0,1]. RGB uses Rec.709 luma; else channel 0."""
    if fs.shape[-1] >= 3:
        r = fs[..., 0:1]
        g = fs[..., 1:2]
        b = fs[..., 2:3]
        w = 0.2126 * r + 0.7152 * g + 0.0722 * b
    else:
        w = fs[..., :1]
    return w.clamp(0.0, 1.0).to(dtype=dtype, device=device)


class HPLerp:
    """
    线性混合两张 IMAGE：out = lerp(a, b, t) = a + t * (b - a)。
    - 标量 factor：全局混合系数。
    - 可选 factor_st（纹理）：按像素混合，覆盖标量 factor。
    """

    DESCRIPTION = "st后缀为支持纹理（factor_st：逐像素混合权重，接 IMAGE；未接时用 factor）"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "image_b": ("IMAGE",),
                "factor": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "全局权重；若连接 factor_st 则被逐像素权重覆盖",
                    },
                ),
            },
            "optional": {
                "factor_st": (
                    "IMAGE",
                    {
                        "tooltip": "逐像素混合权重纹理；RGB 用 Rec.709 亮度映射到 0–1。连接时忽略 factor",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "lerp"
    CATEGORY = "image/material"

    def lerp(
        self,
        image_a: torch.Tensor,
        image_b: torch.Tensor,
        factor: float,
        factor_st: Optional[torch.Tensor] = None,
    ):
        device = comfy.model_management.get_torch_device()
        a = _ensure_image_nhwc(image_a.float().to(device))
        b = _ensure_image_nhwc(image_b.float().to(device))

        if a.max() > 1.0:
            a = a / 255.0
        if b.max() > 1.0:
            b = b / 255.0

        batch = max(a.shape[0], b.shape[0])
        a = _expand_batch_nhwc(a, batch)
        b = _expand_batch_nhwc(b, batch)

        h, w = a.shape[1], a.shape[2]
        b = _resize_nhwc_to_hw(b, h, w)

        ca, cb = a.shape[-1], b.shape[-1]

        use_tex = factor_st is not None
        if use_tex:
            fs = _ensure_image_nhwc(factor_st.float().to(device))
            if fs.max() > 1.0:
                fs = fs / 255.0
            fs = _expand_batch_nhwc(fs, batch)
            fs = _resize_nhwc_to_hw(fs, h, w)
            w_map = _mask_weight_from_image(fs, device, a.dtype)
        else:
            t = max(0.0, min(1.0, float(factor)))
            w_map = torch.full(
                (batch, h, w, 1),
                t,
                dtype=a.dtype,
                device=device,
            )

        def _lerp_weighted(a_, b_) -> torch.Tensor:
            return a_ + w_map * (b_ - a_)

        if ca == cb:
            out = _lerp_weighted(a, b)
        elif ca > cb:
            blended = _lerp_weighted(a[..., :cb], b)
            out = torch.cat([blended, a[..., cb:]], dim=-1)
        else:
            blended = _lerp_weighted(a, b[..., :ca])
            out = torch.cat([blended, b[..., ca:]], dim=-1)

        return (out.clamp(0.0, 1.0).to(_output_device()),)


class HPContrast:
    """
    对比度：以 0.5 为中心缩放，``contrast=1`` 为原图，``>1`` 增强，``<1`` 发灰。
    仅对 RGB 前三通道；若有 alpha 则原样保留。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "contrast": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.01,
                        "tooltip": "1=不变；>1 对比更强；<1 更平",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(self, image: torch.Tensor, contrast: float):
        device = comfy.model_management.get_torch_device()
        x = _ensure_image_nhwc(image.float().to(device))
        if x.max() > 1.0:
            x = x / 255.0

        c = float(contrast)
        rgb = x[..., :3]
        out_rgb = (rgb - 0.5) * c + 0.5

        if x.shape[-1] > 3:
            out = torch.cat([out_rgb.clamp(0.0, 1.0), x[..., 3:]], dim=-1)
        else:
            out = out_rgb.clamp(0.0, 1.0)

        return (out.to(_output_device()),)


class HPSaturation:
    """
    饱和度：在亮度与彩色之间插值；``saturation=1`` 为原图，``0`` 为灰度，``>1`` 更艳。
    ``luma_mode`` 决定亮度权重（Rec.709 / Rec.601 / 三通道平均）。
    仅处理 RGB；alpha 保留。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "saturation": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.01,
                        "tooltip": "0=灰度；1=原图；>1 提高饱和度",
                    },
                ),
                "luma_mode": (
                    ["Rec.709", "Rec.601", "Average"],
                    {"default": "Rec.709", "tooltip": "计算亮度的权重方式"},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(self, image: torch.Tensor, saturation: float, luma_mode: str):
        device = comfy.model_management.get_torch_device()
        x = _ensure_image_nhwc(image.float().to(device))
        if x.max() > 1.0:
            x = x / 255.0

        s = float(saturation)
        rgb = x[..., :3]
        luma = _luminance_rgb_nhwc(rgb, luma_mode)
        out_rgb = luma + s * (rgb - luma)

        if x.shape[-1] > 3:
            out = torch.cat([out_rgb.clamp(0.0, 1.0), x[..., 3:]], dim=-1)
        else:
            out = out_rgb.clamp(0.0, 1.0)

        return (out.to(_output_device()),)


class HPTextureTranslate:
    """
    纹理 **环向平移**：与贴图 ``repeat`` / ``wrap`` 一致，对 ``IMAGE`` 在 H、W 上做 ``torch.roll``。
    ``shift_x`` / ``shift_y`` 为 **相对连接图像的宽高**（``0.5`` = 半幅）；内部换算为像素并四舍五入。
    无缝工作流示例：``shift_x=0.5``、``shift_y=0.5`` 等价于各方向平移半张纹理，接缝移至中央附近。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "shift_x": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -4.0,
                        "max": 4.0,
                        "step": 0.001,
                        "tooltip": "相对宽度：平移像素 = 值 × 图像宽度；0.5 = 水平半幅",
                    },
                ),
                "shift_y": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -4.0,
                        "max": 4.0,
                        "step": 0.001,
                        "tooltip": "相对高度：平移像素 = 值 × 图像高度；0.5 = 垂直半幅",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "translate"
    CATEGORY = "image/material"

    def translate(self, image: torch.Tensor, shift_x: float, shift_y: float):
        device = comfy.model_management.get_torch_device()
        x = _ensure_image_nhwc(image.float().to(device))
        if x.max() > 1.0:
            x = x / 255.0

        _, h, w, _ = x.shape
        sx = int(round(float(shift_x) * float(w)))
        sy = int(round(float(shift_y) * float(h)))
        if sy != 0:
            x = torch.roll(x, shifts=sy, dims=1)
        if sx != 0:
            x = torch.roll(x, shifts=sx, dims=2)

        return (x.to(_output_device()),)


class HPUpscaleReadyNote:
    """
    接在 **Upscale Image (using Model)** 之前，确保输入是 **标准 ``[B,H,W,3]`` NHWC**。

    无需修改 ComfyUI 内部文件，可修复：

    - ``IndexError: tuple index out of range`` — 3 维缺 batch
    - ``RuntimeError: expected input … to have 3 channels, but got 512`` — Chord ``[B,H,W]`` 被误当成 BHWC
    - ``RuntimeError: expected input … to have 3 channels, but got 1`` — 单通道灰度图放入 RealESRGAN
    - ``RuntimeError: expected input … to have 3 channels, but got 4`` — RGBA 4 通道图（如 HP Image From Float 输出）放入 RealESRGAN

    处理逻辑（按顺序）：

    1. 3D ``shape[-1] ≤ 4`` → ``[H,W,C]`` 缺 batch → ``unsqueeze(0)``
    2. 3D ``shape[-1] > 4`` → Chord ``[B,H,W]`` 缺通道 → ``unsqueeze(-1)``
    3. 4D 疑似 ``[B,C,H,W]`` → ``permute`` 为 NHWC
    4. ``C < 3`` → 重复通道到 **3 通道 RGB**
    5. ``C > 3`` → 截取前 3 通道，丢弃 Alpha
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(self, image: torch.Tensor):
        x = _image_nhwc_for_upscale(image)
        return (x.to(_output_device()),)


class HPNormalBlend:
    """
    切线空间法线叠加（Normal Blend）。

    将两张切线空间法线贴图按选定算法合并为一张：

    - **RNM**（Reoriented Normal Mapping）：把 ``normal_a`` 当作新的切线基，
      在其上施加 ``normal_b`` 的偏转；数学上最精确，两张法线权重相近时首选。
    - **Whiteout**：XY 相加、Z 取乘积后归一化；质量接近 RNM，计算略简单。
    - **Linear**：XY 相加、Z 固定为 1 后归一化；类 Shader Graph 默认方式，
      适合细节法线叠加到大结构法线上。
    - **UDN**：XY 相加、Z 取 normal_a.z；比 Linear 更好保留底层倾斜角。
    - **Lerp**：在两张法线的向量之间线性插值后归一化；适合按遮罩混合两套材质。

    所有模式均支持 ``strength`` 参数：在「完全混合结果」与「直通 normal_a」
    之间插值（0 = 输出 normal_a，1 = 完全应用叠加，>1 外推增强）。

    尺寸不一致时以 ``normal_a`` 为准（双线性缩放 normal_b）；batch 取较大。
    """

    _MODES = ["rnm", "whiteout", "linear", "udn", "lerp"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "normal_a": ("IMAGE", {"tooltip": "基础法线（底层 / 大结构）"}),
                "normal_b": ("IMAGE", {"tooltip": "叠加法线（细节 / 遮罩混合）"}),
                "mode": (
                    cls._MODES,
                    {
                        "default": "rnm",
                        "tooltip": (
                            "rnm=最精确；whiteout=次之；"
                            "linear=快速细节叠加；udn=保倾斜角；lerp=材质混合"
                        ),
                    },
                ),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.01,
                        "tooltip": "0=直通 normal_a，1=完全叠加，>1 外推增强",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("normal_map",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    @staticmethod
    def _blend(na: torch.Tensor, nb: torch.Tensor, mode: str) -> torch.Tensor:
        """na / nb: [..., 3]，切线空间单位向量（已解码）。返回叠加后归一化向量。"""
        if mode == "rnm":
            # t = na + (0,0,1)；u = nb * (-1,-1,1)；result = normalize(t·<t,u> - u·t.z)
            t = na + torch.tensor([0.0, 0.0, 1.0], dtype=na.dtype, device=na.device)
            u = nb * torch.tensor([-1.0, -1.0, 1.0], dtype=nb.dtype, device=nb.device)
            dot = (t * u).sum(dim=-1, keepdim=True)
            r = t * dot - u * t[..., 2:3]
        elif mode == "whiteout":
            r = torch.stack(
                [na[..., 0] + nb[..., 0],
                 na[..., 1] + nb[..., 1],
                 na[..., 2] * nb[..., 2]],
                dim=-1,
            )
        elif mode == "linear":
            r = torch.stack(
                [na[..., 0] + nb[..., 0],
                 na[..., 1] + nb[..., 1],
                 torch.ones_like(na[..., 2])],
                dim=-1,
            )
        elif mode == "udn":
            r = torch.stack(
                [na[..., 0] + nb[..., 0],
                 na[..., 1] + nb[..., 1],
                 na[..., 2]],
                dim=-1,
            )
        else:  # lerp
            r = na + nb  # lerp(na,nb,0.5) 等效于归一化后相加再归一化
        return F.normalize(r, p=2, dim=-1, eps=1e-6)

    def apply(
        self,
        normal_a: torch.Tensor,
        normal_b: torch.Tensor,
        mode: str,
        strength: float,
    ):
        device = comfy.model_management.get_torch_device()
        xa = _ensure_image_nhwc(normal_a.float().to(device))
        xb = _ensure_image_nhwc(normal_b.float().to(device))

        # batch / 尺寸对齐
        b = max(xa.shape[0], xb.shape[0])
        xa = _expand_batch_nhwc(xa, b)
        xb = _expand_batch_nhwc(xb, b)
        h, w = xa.shape[1], xa.shape[2]
        xb = _resize_nhwc_to_hw(xb, h, w)

        # 解码 RGB→法线向量（前 3 通道；不做翻转，用户可先接 HPNormalStrengthNote）
        na = _decode_normal_tangent(xa[..., :3], False, False, False)
        na = F.normalize(na, p=2, dim=-1, eps=1e-6)
        nb = _decode_normal_tangent(xb[..., :3], False, False, False)
        nb = F.normalize(nb, p=2, dim=-1, eps=1e-6)

        blended = self._blend(na, nb, mode)

        # strength：在 na 与 blended 之间插值/外推
        s = float(strength)
        if abs(s - 1.0) > 1e-6:
            flat = torch.tensor([0.0, 0.0, 1.0], dtype=na.dtype, device=device).expand_as(na)
            # 以 na 为基，按 strength 缩放偏转量
            delta = blended - na
            blended = F.normalize(na + s * delta, p=2, dim=-1, eps=1e-6)

        out_rgb = _encode_normal_tangent(blended)  # [0,1]

        # 保留 alpha 通道（若有）
        if xa.shape[-1] == 4:
            out = torch.cat([out_rgb, xa[..., 3:4]], dim=-1)
        else:
            out = out_rgb

        return (out.clamp(0.0, 1.0).to(_output_device()),)


class HPMakeSeamless:
    """
    无缝化处理（Make Seamless）。

    通过「平移 0.5 + Cosine 权重混合」消除图像四边的接缝，使其可四方连续平铺。

    **适合用在深度图上**（转法线之前），比直接处理法线图更精确：
    深度图无缝后，Sobel 在边缘处能得到正确的跨边梯度，法线接缝自然消失。

    算法
    -----
    1. 将图像 wrap 平移半幅（``torch.roll`` W/2, H/2），原来的四边接缝移到图像中心。
    2. 用 **Cosine 平方权重图**（中心=1，边缘=0，在 ``blend_width`` 范围内平滑过渡）
       混合原图与平移图：

       ::

           result = w × original + (1-w) × shifted

       - 图像中心（w≈1）：保留原图内容（该区域没有接缝）。
       - 图像边缘（w≈0）：使用平移图内容（其接缝在中心，此处内容干净）。
    3. 输出的四边自然连续，无需再平移回去。

    参数
    -----
    - ``blend_width``：混合区宽度（相对图像尺寸的比例，0–0.5）；
      越大混合区越宽、接缝消除越彻底，但图像中心内容的比例越小；
      **0.25–0.35** 是常用范围；0.5 = 整图全混合（中心也会被改动）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "blend_width": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.01,
                        "max": 0.5,
                        "step": 0.01,
                        "tooltip": (
                            "混合区占图像边长的比例（0–0.5）；"
                            "建议 0.25–0.35；越大接缝越彻底但中心改动越多"
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    @staticmethod
    def _cosine_taper_1d(n: int, bw: float, device: torch.device) -> torch.Tensor:
        """
        长度为 n 的 1D 权重：边缘 = 0，中心 = 1，余弦平滑过渡。
        bw：过渡带占总长比例（0–0.5）。
        """
        t = torch.linspace(0.0, 1.0, n, device=device)  # [0,1]
        left  = (t / bw).clamp(0.0, 1.0)                # 左侧 0→1
        right = ((1.0 - t) / bw).clamp(0.0, 1.0)        # 右侧 1→0
        w = torch.minimum(left, right)                   # 两侧取 min
        return ((1.0 - torch.cos(w * math.pi)) / 2.0)   # cosine smoothstep

    def apply(self, image: torch.Tensor, blend_width: float):
        device = comfy.model_management.get_torch_device()
        x = _ensure_image_nhwc(image.float().to(device))
        if float(x.max().item()) > 1.5:
            x = x / 255.0

        N, H, W, C = x.shape
        bw = float(blend_width)

        # ── 平移半幅（接缝从四边移到中心） ────────────────────────────────
        shifted = torch.roll(x, shifts=(H // 2, W // 2), dims=(1, 2))

        # ── 权重图 [1, H, W, 1]（中心=1，边缘=0）────────────────────────
        wx = self._cosine_taper_1d(W, bw, device).view(1, 1, W, 1)  # [1,1,W,1]
        wy = self._cosine_taper_1d(H, bw, device).view(1, H, 1, 1)  # [1,H,1,1]
        weight = wx * wy                                              # broadcast [1,H,W,1]

        # ── 混合 ──────────────────────────────────────────────────────────
        out = weight * x + (1.0 - weight) * shifted

        return (out.clamp(0.0, 1.0).to(_output_device()),)


def _load_image_nhwc_tile(image: torch.Tensor) -> torch.Tensor:
    """与 ``base_tools._to_gpu_image`` 相同的归一化与设备，避免 ``functional_tools`` 反向导入 ``base_tools``。"""
    device = comfy.model_management.get_torch_device()
    x = _ensure_image_nhwc(image.float().to(device))
    mx = float(x.max().item())
    mn = float(x.min().item())
    if mx > 1.0 and mx <= 255.5 and mx >= 128.0 and mn >= 0.0:
        x = x / 255.0
    return x


def _pixel_center_uv_meshgrid(
    h: int,
    w: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """像素中心归一化 UV，u 向右、v 向下，形状 ``[H, W]``。"""
    jj, ii = torch.meshgrid(
        torch.arange(w, device=device, dtype=dtype),
        torch.arange(h, device=device, dtype=dtype),
        indexing="xy",
    )
    u = (jj + 0.5) / float(w)
    v = (ii + 0.5) / float(h)
    return u, v


def _uv_to_grid_sample_xy(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``[H,W]`` UV → ``grid_sample`` 的 ``[H,W,2]``（x=宽、y=高），``align_corners=False``。"""
    gx = 2.0 * u - 1.0
    gy = 2.0 * v - 1.0
    return torch.stack([gx, gy], dim=-1)


def _sample_image_nchw_grid(
    x_nchw: torch.Tensor,
    grid_hw2: torch.Tensor,
    mode: str,
    padding_mode: str,
) -> torch.Tensor:
    """``x_nchw`` ``[N,C,H,W]``，``grid_hw2`` ``[H_out,W_out,2]``，逐 batch 扩展。"""
    n = x_nchw.shape[0]
    g = grid_hw2.unsqueeze(0).expand(n, -1, -1, -1)
    return F.grid_sample(
        x_nchw,
        g,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=False,
    )


class HPTileCrop:
    """
    **``HP Tile Preview`` 的逆变换**（类着色器 UV 反算）。

    与 Preview 使用**同一** ``scale``：Preview 以图像中心为锚点、按 ``scale`` 做四方连续「缩小」
    预览时，本节点对输出图做 **1/scale 的采样放大**，得到与 Preview **输入**同分辨率的单周期还原结果。

    输出 ``width`` / ``height`` 为结果图尺寸（与输入张量空间尺寸一致）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scale": (
                    "FLOAT",
                    {
                        "default": 3.0,
                        "min": 0.05,
                        "max": 64.0,
                        "step": 0.05,
                        "tooltip": "须与 HP Tile Preview 的 scale 一致；>1 表示对应 Preview 的「缩小」倍数",
                    },
                ),
                "interpolation": (
                    ["nearest", "bilinear"],
                    {
                        "default": "nearest",
                        "tooltip": "须与 HP Tile Preview 一致；最近邻与 Preview 默认一致、往返更接近恒等",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("image", "width", "height")
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        image: torch.Tensor,
        scale: float,
        interpolation: str,
    ):
        x = _load_image_nhwc_tile(image)
        s = float(scale)
        if s <= 0.0:
            raise ValueError("scale 必须为正")

        n, h, w, c = x.shape
        u, v = _pixel_center_uv_meshgrid(h, w, x.device, x.dtype)
        su = (u - 0.5) / s + 0.5
        sv = (v - 0.5) / s + 0.5
        grid = _uv_to_grid_sample_xy(su, sv)

        mode = "nearest" if interpolation == "nearest" else "bilinear"
        pad = "reflection" if mode != "nearest" else "border"

        x_nchw = x.permute(0, 3, 1, 2).contiguous()
        out_nchw = _sample_image_nchw_grid(x_nchw, grid, mode=mode, padding_mode=pad)
        out = out_nchw.permute(0, 2, 3, 1).contiguous()
        return (out.to(_output_device()), int(w), int(h))


NODE_CLASS_MAPPINGS = {
    "HPNormalStrengthNote": HPNormalStrengthNote,
    "HPLerp": HPLerp,
    "HPContrast": HPContrast,
    "HPSaturation": HPSaturation,
    "HPTextureTranslate": HPTextureTranslate,
    "HPUpscaleReadyNote": HPUpscaleReadyNote,
    "HPNormalBlend": HPNormalBlend,
    "HPMakeSeamless": HPMakeSeamless,
    "HPTileCrop": HPTileCrop,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HPNormalStrengthNote": "HP NormalStrength Note",
    "HPLerp": "HP Lerp（st后缀为支持纹理）",
    "HPContrast": "HP Contrast",
    "HPSaturation": "HP Saturation",
    "HPTextureTranslate": "HP Texture Translate (Repeat)",
    "HPUpscaleReadyNote": "HP Upscale Ready Note",
    "HPNormalBlend": "HP Normal Blend（法线叠加）",
    "HPMakeSeamless": "HP Make Seamless（无缝化）",
    "HPTileCrop": "HP Tile Crop（Preview 逆变换）",
}
