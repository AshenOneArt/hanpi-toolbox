"""
ComfyUI-HP · base_tools（类 Shader Graph 的 UV / 标量运算节点）
============================================================

- **UV**：输出 ``R=U``、``G=V``，范围 **0–1**；``B=0``、``A=1``。U 为水平向左到右，V 默认 **顶行 v=0**（与图像行序一致），可选 **底行 v=0**（更接近 OpenGL 纹理原点在下侧）。
- **Pow / Add / Sub / Mul / Div / Max / Min / Clamp / Remap / Abs / OneMinus**：对 ``IMAGE`` 逐像素、**GPU** 上运算；**每个节点均有 ``clamp_output``**（默认多为 **False**；``HPAdd`` 默认 **True**），为 **True** 时在输出前 **再** ``clamp(0,1)``。**加、减、乘、除** 的第二路为 **可选图 + 标量** 成对出现：**已接图则只走图、该路标量不参与**；**未接图则只走标量**（``HPPow`` 的 ``exponent`` / ``exponent_st`` 同理；``HPUV`` 的 ``size_image`` 与 ``width``/``height``/``batch_size`` 同理）。**Max / Min** 为两路 ``IMAGE`` 逐像素取大/小；**未接 image_b** 时直通 ``image_a``（类 Shader Graph ``Maximum`` / ``Minimum``）。**Remap** 为逐通道线性映射 ``[in_min, in_max] → [out_min, out_max]``（类 Shader Graph ``Remap``；输入区间长度近 0 时输出取 ``out`` 区间中点）。
- **Tile Preview**：与输入**同分辨率**，在 GPU 上按类 shader 的 UV（以**中心为锚**、``fract((uv-0.5)*scale+0.5)``、周期 repeat）采样，查看 **四方连续** 接缝；单参数 ``scale``（如 ``3`` 约等于旧版 ``3×3`` 居中平铺的疏密感）。逆变换见 ``functional_tools`` 的 ``HPTileCrop``。
- **Combine RGB**：三路 ``IMAGE`` 对齐后，**每路取第 1 通道**（``R``）分别作为输出 **R / G / B**，**A=1**（四通道 ``IMAGE``）。
- **Image From Float**：用单个 **FLOAT** 填满整张 ``IMAGE``（**R=G=B=该值**，**A=1**）；**1 = 白**，**0 = 黑**（与 Comfy 常规 0–1 一致）；可接 ``size_image`` 定分辨率。
- 双输入节点在 batch / 尺寸不一致时：**batch 取较大、空间尺寸以 ``image_a`` 为准** 并对另一张图双线性缩放对齐。

- **标量范围**：各 ``FLOAT`` 滑条默认允许 **IEEE 754 float16 有限值范围**（约 ``±65504``）；张量运算仍在 **float32** 下进行，与 Comfy ``IMAGE`` 一致。
"""

from __future__ import annotations

from typing import Optional

import torch

import comfy.model_management

from .functional_tools import (
    _ensure_image_nhwc,
    _expand_batch_nhwc,
    _output_device,
    _pixel_center_uv_meshgrid,
    _resize_nhwc_to_hw,
    _sample_image_nchw_grid,
    _uv_to_grid_sample_xy,
)

# IEEE 754 binary16 最大有限值（与 torch.finfo(torch.float16).max 一致，约 65504）
_FP16_MAX: float = float(torch.finfo(torch.float16).max)


def _align_binary_nhwc(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = max(a.shape[0], b.shape[0])
    a = _expand_batch_nhwc(a, batch)
    b = _expand_batch_nhwc(b, batch)
    h, w = a.shape[1], a.shape[2]
    b = _resize_nhwc_to_hw(b, h, w)
    return a, b


def _align_three_nhwc(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """三图对齐：batch 取最大，空间尺寸以 ``a`` 为准。"""
    batch = max(a.shape[0], b.shape[0], c.shape[0])
    a = _expand_batch_nhwc(a, batch)
    b = _expand_batch_nhwc(b, batch)
    c = _expand_batch_nhwc(c, batch)
    h, w = a.shape[1], a.shape[2]
    b = _resize_nhwc_to_hw(b, h, w)
    c = _resize_nhwc_to_hw(c, h, w)
    return a, b, c


def _binary_op_channels(
    a: torch.Tensor, b: torch.Tensor, op: str
) -> torch.Tensor:
    """op: add | sub | mul | div — div 时 b 须已为安全分母。"""
    ca, cb = a.shape[-1], b.shape[-1]
    if op == "add":
        if ca == cb:
            return a + b
        if ca > cb:
            return torch.cat([a[..., :cb] + b, a[..., cb:]], dim=-1)
        return torch.cat([a + b[..., :ca], b[..., ca:]], dim=-1)
    if op == "sub":
        if ca == cb:
            return a - b
        if ca > cb:
            return torch.cat([a[..., :cb] - b, a[..., cb:]], dim=-1)
        return torch.cat([a - b[..., :ca], b[..., ca:]], dim=-1)
    if op == "mul":
        if ca == cb:
            return a * b
        if ca > cb:
            return torch.cat([a[..., :cb] * b, a[..., cb:]], dim=-1)
        return torch.cat([a * b[..., :ca], b[..., ca:]], dim=-1)
    if op == "div":
        if ca == cb:
            return a / b
        if ca > cb:
            return torch.cat([a[..., :cb] / b, a[..., cb:]], dim=-1)
        return torch.cat([a / b[..., :ca], b[..., ca:]], dim=-1)
    raise ValueError(f"unknown op: {op}")


def _binary_max_min(a: torch.Tensor, b: torch.Tensor, op: str) -> torch.Tensor:
    """op: max | min — 逐像素，通道数不一致时与 add/mul 相同规则对齐。"""
    if op not in ("max", "min"):
        raise ValueError(f"unknown op: {op}")
    ca, cb = a.shape[-1], b.shape[-1]
    fn = torch.maximum if op == "max" else torch.minimum
    if ca == cb:
        return fn(a, b)
    if ca > cb:
        return torch.cat([fn(a[..., :cb], b), a[..., cb:]], dim=-1)
    return torch.cat([fn(a, b[..., :ca]), b[..., ca:]], dim=-1)


def _to_gpu_image(image: torch.Tensor) -> torch.Tensor:
    """
    将 ``IMAGE`` 搬到 GPU/float32。

    **不**再对「只要 max>1 就 /255」：否则 **UV×10**、**HDR（0–10）** 等会被误当成 0–255 图，
    变成 ``10/255``，后续减 1 会全负、预览全黑。

    仅当 **max 落在典型 8-bit 高段**（``>=128`` 且 ``<=255``）时，才按 ``/255`` 归一化到 0–1。
    纯 0–1 或 0–10 等运算结果保持不变。
    """
    device = comfy.model_management.get_torch_device()
    x = _ensure_image_nhwc(image.float().to(device))
    mx = float(x.max().item())
    mn = float(x.min().item())
    if mx > 1.0 and mx <= 255.5 and mx >= 128.0 and mn >= 0.0:
        x = x / 255.0
    return x


def _maybe_clamp_01(x: torch.Tensor, clamp_output: bool) -> torch.Tensor:
    """为 True 时将结果 **额外** 限制在 0–1（与 Comfy 预览/LDR 衔接）。"""
    if clamp_output:
        return x.clamp(0.0, 1.0)
    return x


class HPUV:
    """
    生成 **0–1** 的 UV 坐标图（类 Shader Graph ``UV`` 节点）。

    输出 ``IMAGE``：**R = U**，**G = V**，**B = 0**，**A = 1**。
    可选连接 ``size_image`` 时，分辨率与该图一致（忽略 ``width``/``height``；batch 与其一致）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": (
                    "INT",
                    {"default": 512, "min": 1, "max": 8192, "step": 1},
                ),
                "height": (
                    "INT",
                    {"default": 512, "min": 1, "max": 8192, "step": 1},
                ),
                "batch_size": (
                    "INT",
                    {"default": 1, "min": 1, "max": 4096, "step": 1},
                ),
                "v_origin": (
                    ["top_is_v0", "bottom_is_v0"],
                    {
                        "default": "top_is_v0",
                        "tooltip": "top: 图像第 0 行 v=0；bottom: 底行 v=0（偏 OpenGL）",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "True：输出再 clamp 到 0–1（UV 本身已在 0–1，一般可关）",
                    },
                ),
            },
            "optional": {
                "size_image": (
                    "IMAGE",
                    {"tooltip": "若连接则使用其宽高与 batch，覆盖 width/height/batch_size"},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "make_uv"
    CATEGORY = "image/material"

    def make_uv(
        self,
        width: int,
        height: int,
        batch_size: int,
        v_origin: str,
        clamp_output: bool,
        size_image: Optional[torch.Tensor] = None,
    ):
        device = comfy.model_management.get_torch_device()
        dt = torch.float32

        if size_image is not None:
            ref = _to_gpu_image(size_image)
            _, h, w, _ = ref.shape
            b = ref.shape[0]
        else:
            w, h, b = int(width), int(height), int(batch_size)

        if w < 1 or h < 1:
            raise ValueError(f"Invalid size: {w}x{h}")

        xs = torch.arange(w, device=device, dtype=dt).view(1, 1, w, 1).expand(1, h, w, 1)
        ys = torch.arange(h, device=device, dtype=dt).view(1, h, 1, 1).expand(1, h, w, 1)

        u = (xs + 0.5) / float(w)
        if v_origin == "bottom_is_v0":
            v = 1.0 - (ys + 0.5) / float(h)
        else:
            v = (ys + 0.5) / float(h)

        one = torch.ones((1, h, w, 1), device=device, dtype=dt)
        zero = torch.zeros((1, h, w, 1), device=device, dtype=dt)
        out = torch.cat([u, v, zero, one], dim=-1)

        out = out.expand(b, -1, -1, -1).contiguous()
        out = _maybe_clamp_01(out, clamp_output)

        return (out.to(_output_device()),)


class HPPow:
    """
    指数 **图 / 标量** 二选一（互斥）：底数按通道 **clamp 到 ≥0**。

    - **未接 exponent_st**：``out = pow(base, exponent)``（标量指数）。
    - **已接 exponent_st**：用其 **R 通道** 作逐像素指数（对齐到 base），**exponent 滑条不参与**。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base": ("IMAGE",),
                "exponent": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.01,
                        "tooltip": "未接 exponent_st 时使用。已接 exponent_st 时此项忽略；范围同 fp16 最大有限值",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "True：输出 clamp 到 0–1"},
                ),
            },
            "optional": {
                "exponent_st": (
                    "IMAGE",
                    {"tooltip": "接则仅用 R 作逐像素指数（exponent 滑条忽略）；不接则用 exponent"},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        base: torch.Tensor,
        exponent: float,
        clamp_output: bool,
        exponent_st: Optional[torch.Tensor] = None,
    ):
        x = _to_gpu_image(base)
        bsz, h, w, c = x.shape
        x0 = x.clamp(min=0.0)

        if exponent_st is not None:
            eimg = _to_gpu_image(exponent_st)
            eimg = _expand_batch_nhwc(eimg, bsz)
            eimg = _resize_nhwc_to_hw(eimg, h, w)
            e = eimg[..., 0:1].expand(-1, -1, -1, c)
        else:
            e = float(exponent)

        if isinstance(e, float):
            out = torch.pow(x0, e)
        else:
            out = torch.pow(x0, e)

        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPAdd:
    """
    第二路 **图 / 标量** 二选一（互斥）：

    - **未接 image_b**：``out = image_a + add_float``（逐通道加标量）。
    - **已接 image_b**：``out = image_a + image_b``（对齐后逐像素相加），**add_float 不参与**。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "add_float": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                        "tooltip": "未接 image_b 时：整图加该标量。已接 image_b 时：仅用两图相加，此项忽略；范围 ±fp16_max",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "True：结果 clamp 到 0–1"},
                ),
            },
            "optional": {
                "image_b": ("IMAGE", {"tooltip": "可选；接则 out=image_a+image_b（add_float 忽略）；不接则 out=image_a+add_float"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        image_a: torch.Tensor,
        add_float: float,
        clamp_output: bool,
        image_b: Optional[torch.Tensor] = None,
    ):
        a = _to_gpu_image(image_a)
        if image_b is not None:
            b = _to_gpu_image(image_b)
            a, b = _align_binary_nhwc(a, b)
            out = _binary_op_channels(a, b, "add")
        else:
            out = a + float(add_float)

        out = _maybe_clamp_01(out, clamp_output)

        return (out.to(_output_device()),)


class HPClamp:
    """``out = clamp(image, min, max)`` 逐像素、按通道。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "min_value": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                    },
                ),
                "max_value": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                    },
                ),
                "clamp_output": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        image: torch.Tensor,
        min_value: float,
        max_value: float,
        clamp_output: bool,
    ):
        x = _to_gpu_image(image)
        lo = float(min_value)
        hi = float(max_value)
        if hi < lo:
            lo, hi = hi, lo
        out = x.clamp(lo, hi)
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPAbs:
    """逐像素 ``out = abs(image)``，全通道。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "clamp_output": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(self, image: torch.Tensor, clamp_output: bool):
        x = _to_gpu_image(image)
        out = torch.abs(x)
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPOneMinus:
    """
    Shader Graph 风格 **One Minus**：``out = 1 - image``，逐通道。

    常用于遮罩反转、``1-UV`` 等；输入可为 HDR（不限于 0–1）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "clamp_output": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(self, image: torch.Tensor, clamp_output: bool):
        x = _to_gpu_image(image)
        out = 1.0 - x
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPSubtract:
    """
    第二路 **图 / 标量** 二选一（互斥）：

    - **未接 image_b**：``out = image_a - sub_float``。
    - **已接 image_b**：``out = image_a - image_b``（对齐），**sub_float 不参与**。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "sub_float": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                        "tooltip": "未接 image_b 时：image_a 减该标量。已接 image_b 时：仅 image_a−image_b，此项忽略；范围 ±fp16_max",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "True：clamp 到 0–1"},
                ),
            },
            "optional": {
                "image_b": ("IMAGE", {"tooltip": "接则 out=a−b（sub_float 忽略）；不接则 out=a−sub_float"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        image_a: torch.Tensor,
        sub_float: float,
        clamp_output: bool,
        image_b: Optional[torch.Tensor] = None,
    ):
        a = _to_gpu_image(image_a)
        if image_b is not None:
            b = _to_gpu_image(image_b)
            a, b = _align_binary_nhwc(a, b)
            out = _binary_op_channels(a, b, "sub")
        else:
            out = a - float(sub_float)
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPMultiply:
    """
    第二路 **图 / 标量** 二选一（互斥）：

    - **未接 image_b**：``out = image_a * mul_float``（整图乘标量，可 >1 提亮）。
    - **已接 image_b**：``out = image_a * image_b``（对齐后逐像素相乘），**mul_float 不参与**。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "mul_float": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                        "tooltip": "未接 image_b 时：整图乘该标量。已接 image_b 时：仅两图逐像素相乘，此项忽略；范围 ±fp16_max",
                    },
                ),
                "clamp_output": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "image_b": ("IMAGE", {"tooltip": "可选；接则 out=a*b（mul_float 忽略）；不接则 out=a*mul_float"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        image_a: torch.Tensor,
        mul_float: float,
        clamp_output: bool,
        image_b: Optional[torch.Tensor] = None,
    ):
        a = _to_gpu_image(image_a)
        if image_b is not None:
            b = _to_gpu_image(image_b)
            a, b = _align_binary_nhwc(a, b)
            out = _binary_op_channels(a, b, "mul")
        else:
            out = a * float(mul_float)
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPDivide:
    """
    第二路 **图 / 标量除数** 二选一（互斥）：

    - **未接 image_b**：``out = image_a / div_float``（``div_float`` 为 0 时用 **epsilon** 作安全分母）。
    - **已接 image_b**：``out = image_a / (image_b + epsilon)``，**div_float 不参与**。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "div_float": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                        "tooltip": "仅未接 image_b 时作除数；为 0 时用 epsilon。已接 image_b 时此项忽略；范围 ±fp16_max",
                    },
                ),
                "epsilon": (
                    "FLOAT",
                    {
                        "default": 1e-6,
                        "min": 1e-12,
                        "max": _FP16_MAX,
                        "step": 1e-9,
                        "tooltip": "分母保护；上限同 fp16 最大有限值",
                    },
                ),
                "clamp_output": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "image_b": ("IMAGE", {"tooltip": "接则 out=a/(b+ε)（div_float 忽略）；不接则 out=a/div_float"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        image_a: torch.Tensor,
        div_float: float,
        epsilon: float,
        clamp_output: bool,
        image_b: Optional[torch.Tensor] = None,
    ):
        a = _to_gpu_image(image_a)
        eps = max(float(epsilon), 1e-12)
        if image_b is not None:
            b = _to_gpu_image(image_b)
            a, b = _align_binary_nhwc(a, b)
            denom = b + eps
            out = _binary_op_channels(a, denom, "div")
        else:
            d = float(div_float)
            if abs(d) < eps:
                d = eps if d >= 0.0 else -eps
            out = a / d
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPCombineRGB:
    """
    将三路 ``IMAGE`` 合成为一张 **RGB**（实为 **RGBA**，**A=1**）。

    对齐规则与双输入节点相同：**batch 取最大、空间尺寸以 ``image_r`` 为准**。合成时 **每路仅取第 1 通道**
   （``[...,0]``）作为 **R / G / B**；多通道图若需指定其它通道，请先 **Shuffle / 分离** 再接入。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_r": ("IMAGE", {"tooltip": "写入输出 R；取第 1 通道"}),
                "image_g": ("IMAGE", {"tooltip": "写入输出 G；取第 1 通道"}),
                "image_b": ("IMAGE", {"tooltip": "写入输出 B；取第 1 通道"}),
                "clamp_output": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "True：输出再 clamp 到 0–1"},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "combine"
    CATEGORY = "image/material"

    def combine(
        self,
        image_r: torch.Tensor,
        image_g: torch.Tensor,
        image_b: torch.Tensor,
        clamp_output: bool,
    ):
        r = _to_gpu_image(image_r)
        g = _to_gpu_image(image_g)
        b = _to_gpu_image(image_b)
        r, g, b = _align_three_nhwc(r, g, b)
        r1 = r[..., 0:1]
        g1 = g[..., 0:1]
        b1 = b[..., 0:1]
        one = torch.ones_like(r1)
        out = torch.cat([r1, g1, b1, one], dim=-1)
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPMax:
    """
    逐像素 ``out = max(image_a, image_b)``（对齐 batch/尺寸与通道规则同 **Add**）。

    常用于遮罩 **并集**（十字、多条形相加时比 **Add** 更不会在中间叠亮）。**未接 image_b** 时输出等于 ``image_a``。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "clamp_output": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "image_b": ("IMAGE", {"tooltip": "两图逐像素取较大值；不接则直通 image_a"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        image_a: torch.Tensor,
        clamp_output: bool,
        image_b: Optional[torch.Tensor] = None,
    ):
        a = _to_gpu_image(image_a)
        if image_b is None:
            out = a
        else:
            b = _to_gpu_image(image_b)
            a, b = _align_binary_nhwc(a, b)
            out = _binary_max_min(a, b, "max")
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPMin:
    """
    逐像素 ``out = min(image_a, image_b)``（对齐规则同 **Max**）。**未接 image_b** 时输出等于 ``image_a``。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "clamp_output": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "image_b": ("IMAGE", {"tooltip": "两图逐像素取较小值；不接则直通 image_a"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        image_a: torch.Tensor,
        clamp_output: bool,
        image_b: Optional[torch.Tensor] = None,
    ):
        a = _to_gpu_image(image_a)
        if image_b is None:
            out = a
        else:
            b = _to_gpu_image(image_b)
            a, b = _align_binary_nhwc(a, b)
            out = _binary_max_min(a, b, "min")
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPRemap:
    """
    逐像素、**逐通道**线性重映射（类 Shader Graph **Remap**）：

    ``out = out_min + (x - in_min) * (out_max - out_min) / (in_max - in_min)``

    输入可落在区间外，结果**线性外推**。若 ``|in_max - in_min|`` 过小（近 0），避免除零，输出 **out_min 与 out_max 的中点**。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "in_min": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                        "tooltip": "输入范围下界",
                    },
                ),
                "in_max": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                        "tooltip": "输入范围上界（与 in_min 相等时输出 out 区间中点）",
                    },
                ),
                "out_min": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                        "tooltip": "输出范围下界",
                    },
                ),
                "out_max": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.001,
                        "tooltip": "输出范围上界",
                    },
                ),
                "clamp_output": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        image: torch.Tensor,
        in_min: float,
        in_max: float,
        out_min: float,
        out_max: float,
        clamp_output: bool,
    ):
        x = _to_gpu_image(image)
        lo_i = float(in_min)
        hi_i = float(in_max)
        lo_o = float(out_min)
        hi_o = float(out_max)
        den = hi_i - lo_i
        if abs(den) < 1e-12:
            mid = (lo_o + hi_o) * 0.5
            out = torch.full_like(x, mid)
        else:
            t = (x - lo_i) / den
            out = t * (hi_o - lo_o) + lo_o
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPTilePreview:
    """
    **四方连续预览**（类 fragment shader）：输出与输入**相同分辨率**，以**图像中心**为 UV 锚点缩放，
    采样坐标按周期 **repeat**（四方连续）。

    **scale**（单值，同时作用于宽、高）
        - ``scale = 1``：恒等。
        - ``scale > 1``：图案相对画面「缩小」约 ``1/scale``（例如 ``1.5`` 即缩小 1.5 倍），同尺寸内可见更多重复，便于看接缝。
        等价 GLSL 思路：``uv = fract((uv - 0.5) * scale + 0.5)`` 再 ``texture(tex, uv)``。

    **DA3 等**：``scale=3`` 时疏密接近旧版 ``tiles_x=tiles_y=3``、居中锚点；处理后再用 ``HPTileCrop``（同一 ``scale``）拉回单周期观感。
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
                        "tooltip": ">1：以中心为锚四方连续缩小预览（如 1.5 ≈ 缩小为约 1/1.5）",
                    },
                ),
                "interpolation": (
                    ["nearest", "bilinear"],
                    {
                        "default": "nearest",
                        "tooltip": "最近邻=像素对齐、利观察接缝；双线性略柔，周期边界可能有轻微杂糅",
                    },
                ),
                "clamp_output": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "preview"
    CATEGORY = "image/material"

    def preview(
        self,
        image: torch.Tensor,
        scale: float,
        interpolation: str,
        clamp_output: bool,
    ):
        x = _to_gpu_image(image)
        s = float(scale)
        if s <= 0.0:
            raise ValueError("scale 必须为正")

        n, h, w, _ = x.shape
        u, v = _pixel_center_uv_meshgrid(h, w, x.device, x.dtype)
        su = torch.remainder((u - 0.5) * s + 0.5, 1.0)
        sv = torch.remainder((v - 0.5) * s + 0.5, 1.0)

        if interpolation == "nearest":
            ix = torch.remainder((su * float(w)).floor().long(), w)
            iy = torch.remainder((sv * float(h)).floor().long(), h)
            n_idx = torch.arange(n, device=x.device).view(n, 1, 1).expand(n, h, w)
            iy_e = iy.unsqueeze(0).expand(n, -1, -1)
            ix_e = ix.unsqueeze(0).expand(n, -1, -1)
            out = x[n_idx, iy_e, ix_e, :].contiguous()
        else:
            grid = _uv_to_grid_sample_xy(su, sv)
            x_nchw = x.permute(0, 3, 1, 2).contiguous()
            out_nchw = _sample_image_nchw_grid(
                x_nchw, grid, mode="bilinear", padding_mode="border"
            )
            out = out_nchw.permute(0, 2, 3, 1).contiguous()

        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


class HPImageFromFloat:
    """
    用单个标量生成**纯色** ``IMAGE``：**R = G = B = value**，**A = 1**。

    **value = 1** 为白，**0** 为黑（与 Comfy ``IMAGE`` 常见 0–1 范围一致）；亦可大于 1 作 HDR（``clamp_output`` 关时保留）。
    分辨率由 ``width``/``height``/``batch_size`` 或可选 ``size_image`` 决定（与 **HPUV** 相同）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -_FP16_MAX,
                        "max": _FP16_MAX,
                        "step": 0.01,
                        "tooltip": "1=白，0=黑；R=G=B 为该值，A=1",
                    },
                ),
                "width": (
                    "INT",
                    {"default": 512, "min": 1, "max": 8192, "step": 1},
                ),
                "height": (
                    "INT",
                    {"default": 512, "min": 1, "max": 8192, "step": 1},
                ),
                "batch_size": (
                    "INT",
                    {"default": 1, "min": 1, "max": 4096, "step": 1},
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "True：输出 clamp 到 0–1（与多数预览一致）",
                    },
                ),
            },
            "optional": {
                "size_image": (
                    "IMAGE",
                    {"tooltip": "若连接则使用其宽高与 batch，覆盖 width/height/batch_size"},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "make_solid"
    CATEGORY = "image/material"

    def make_solid(
        self,
        value: float,
        width: int,
        height: int,
        batch_size: int,
        clamp_output: bool,
        size_image: Optional[torch.Tensor] = None,
    ):
        device = comfy.model_management.get_torch_device()
        dt = torch.float32

        if size_image is not None:
            ref = _to_gpu_image(size_image)
            _, h, w, _ = ref.shape
            b = ref.shape[0]
        else:
            w, h, b = int(width), int(height), int(batch_size)

        if w < 1 or h < 1:
            raise ValueError(f"Invalid size: {w}x{h}")

        v = torch.full((b, h, w, 1), float(value), device=device, dtype=dt)
        one = torch.ones((b, h, w, 1), device=device, dtype=dt)
        out = torch.cat([v, v, v, one], dim=-1)
        out = _maybe_clamp_01(out, clamp_output)
        return (out.to(_output_device()),)


NODE_CLASS_MAPPINGS = {
    "HPUV": HPUV,
    "HPImageFromFloat": HPImageFromFloat,
    "HPPow": HPPow,
    "HPAdd": HPAdd,
    "HPSubtract": HPSubtract,
    "HPClamp": HPClamp,
    "HPRemap": HPRemap,
    "HPAbs": HPAbs,
    "HPOneMinus": HPOneMinus,
    "HPMultiply": HPMultiply,
    "HPDivide": HPDivide,
    "HPMax": HPMax,
    "HPMin": HPMin,
    "HPTilePreview": HPTilePreview,
    "HPCombineRGB": HPCombineRGB,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HPUV": "HP UV (0-1)",
    "HPImageFromFloat": "HP Image From Float (1=white)",
    "HPPow": "HP Pow",
    "HPAdd": "HP Add (+float)",
    "HPSubtract": "HP Subtract (-float)",
    "HPClamp": "HP Clamp",
    "HPRemap": "HP Remap (range)",
    "HPAbs": "HP Abs",
    "HPOneMinus": "HP One Minus (1-x)",
    "HPMultiply": "HP Multiply (*float)",
    "HPDivide": "HP Divide (/float)",
    "HPMax": "HP Maximum (max)",
    "HPMin": "HP Minimum (min)",
    "HPTilePreview": "HP Tile Preview (四方连续)",
    "HPCombineRGB": "HP Combine RGB (3→1)",
}
