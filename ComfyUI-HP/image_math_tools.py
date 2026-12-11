"""
ComfyUI-HP · image_math_tools（图像域标量分析）
==============================================

- **HPLaplacian2D**：对 ``IMAGE`` 中**指定的一个通道**视为标量场 ``f(x,y)``，计算 **二维标量拉普拉斯**
  ``∇²f = ∂²f/∂x² + ∂²f/∂y²``。离散为 **五点模板**（四邻域 −4 中心），**x 沿宽度向右**、**y 沿高度向下**，
  与 NHWC 像素索引一致；边界 **replicate**，避免零填充假边。
- **HPPoissonJacobi2D**：求 **泊松方程** ``∇²u = f``（与 **HPLaplacian2D** 同一离散：邻域和 − 4u = f）。
  ``initial`` 为 **u 的初值**，``divergence`` 为右端 **f**（常由散度场接入）；**雅可比迭代**次数可调。
  尺寸/batch 以 ``initial`` 为准，``divergence`` 双线性缩放并对齐 batch。解 **u** 以 **3 通道**（R=G=B）输出以便保存/预览。
- **HPPoissonDCT2D**：用 **DCT-II（余弦变换）** 一次精确求解 ``∇²u = f``，等价于无限次雅可比迭代收敛后的精确结果。
  边界为 **Neumann**（法向导数 = 0，即偶延拓），不产生周期跳变伪影，适合图像处理。
  ``dc_value`` 控制输出的直流均值（0 = 零均值，0.5 = 中灰基准）；
  典型用法：接 **HPLaplacian2D** 输出作为 ``divergence``，可精确去除图像的低频背景变化。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import comfy.model_management

from .functional_tools import (
    _ensure_image_nhwc,
    _expand_batch_nhwc,
    _output_device,
    _resize_nhwc_to_hw,
    _sobel_kernels,
)


def _load_image_nhwc(image: torch.Tensor) -> torch.Tensor:
    """NHWC float32，典型 0–1；8-bit 高段则 /255。"""
    device = comfy.model_management.get_torch_device()
    x = _ensure_image_nhwc(image.float().to(device))
    mx = float(x.max().item())
    mn = float(x.min().item())
    if mx > 1.0 and mx <= 255.5 and mx >= 128.0 and mn >= 0.0:
        x = x / 255.0
    return x


def _scalar1_to_rgb_nhwc(x: torch.Tensor) -> torch.Tensor:
    """``[B,H,W,1]`` → ``[B,H,W,3]``（R=G=B）。Comfy ``Save Image`` 对单通道 ``HxWx1`` 转 PIL 会报错。"""
    if x.shape[-1] == 1:
        return x.repeat(1, 1, 1, 3)
    return x


def _laplacian_scalar_nhwc(f: torch.Tensor, pad_mode: str = "replicate") -> torch.Tensor:
    """
    f: [B,H,W,1] 标量场。pad_mode: replicate | circular。
    返回 [B,H,W,1]，∇²f（五点差分，单位：「像素格」上的二阶差分）。
    """
    fn = f.permute(0, 3, 1, 2).contiguous()
    dt = fn.dtype
    dev = fn.device
    k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=dt,
        device=dev,
    ).view(1, 1, 3, 3)
    fp = F.pad(fn, (1, 1, 1, 1), mode=pad_mode)
    lap = F.conv2d(fp, k)
    return lap.permute(0, 2, 3, 1).contiguous()


class HPLaplacian2D:
    """
    **标量**二维拉普拉斯：``∇²f = ∂²f/∂x² + ∂²f/∂y²``（与矢量场 ``∇·F``、矢量拉普拉斯均不同）。

    仅取 ``channel`` 指定的一路作为 ``f``；内部为标量场，输出 **3 通道**（R=G=B，与标量一致），便于 **Save Image** / 预览。

    ``boundary_mode``：

    - **replicate**（默认）：边缘复制最近邻，Neumann 边界；边角像素只有 2–3 个有效邻居，Laplacian
      值在边缘会被人为压低，仅适合非无缝场景；
    - **circular**：周期性卷积，四边绕回，**与 HPPoissonJacobi2D circular 模式配合使用**，
      可保证 Laplacian 与 Poisson 求解边界条件一致，用于四方连续高度图/法线贴图。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "channel": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 63,
                        "step": 1,
                        "tooltip": "作为标量场 f 的通道索引（0=R；灰度图用 0）",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "True：结果 clamp 到 0–1（拉普拉斯有正有负，一般关）",
                    },
                ),
                "boundary_mode": (
                    ["replicate", "circular"],
                    {
                        "default": "replicate",
                        "tooltip": (
                            "replicate：Neumann 边界（默认）；"
                            "circular：周期性边界，与 Jacobi circular 模式配合使用，边界条件一致"
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("laplacian",)
    FUNCTION = "compute"
    CATEGORY = "image/material"

    def compute(
        self,
        image: torch.Tensor,
        channel: int,
        clamp_output: bool,
        boundary_mode: str,
    ):
        x = _load_image_nhwc(image)
        c = x.shape[-1]
        ci = int(channel)
        if c < 1:
            raise ValueError("IMAGE must have at least 1 channel")
        if ci < 0 or ci >= c:
            raise ValueError(f"channel must be in [0,{c - 1}], got {ci}")

        pad_mode = boundary_mode if boundary_mode in ("replicate", "circular") else "replicate"
        f = x[..., ci : ci + 1]
        out = _laplacian_scalar_nhwc(f, pad_mode)
        if clamp_output:
            out = out.clamp(0.0, 1.0)
        out = _scalar1_to_rgb_nhwc(out)
        return (out.to(_output_device()),)


def _neighbor_sum_4_nhwc(u: torch.Tensor, pad_mode: str = "replicate") -> torch.Tensor:
    """u: [B,H,W,1]；四邻域之和（不含中心）。pad_mode: replicate | circular。"""
    un = u.permute(0, 3, 1, 2).contiguous()
    dt = un.dtype
    dev = un.device
    k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=dt,
        device=dev,
    ).view(1, 1, 3, 3)
    up = F.pad(un, (1, 1, 1, 1), mode=pad_mode)
    nb = F.conv2d(up, k)
    return nb.permute(0, 2, 3, 1).contiguous()


def _align_rhs_to_initial_nhwc(
    initial: torch.Tensor, rhs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """initial / rhs: [B,H,W,1]；batch 取大，空间以 initial 为准缩放 rhs。"""
    batch = max(initial.shape[0], rhs.shape[0])
    initial = _expand_batch_nhwc(initial, batch)
    rhs = _expand_batch_nhwc(rhs, batch)
    h, w = initial.shape[1], initial.shape[2]
    rhs = _resize_nhwc_to_hw(rhs, h, w)
    return initial, rhs


class HPPoissonJacobi2D:
    """
    二维泊松方程 ``∇²u = f`` 的 **雅可比迭代**（与 **HPLaplacian2D** 一致的五点离散）。

    离散形式：``u_{i+1,j}+u_{i-1,j}+u_{i,j+1}+u_{i,j-1} - 4u_{i,j} = f_{i,j}``，
    迭代：``u^{k+1} = (邻域和(u^k) - f) / 4``。``initial`` 为 ``u^0``；``divergence`` 为 **右端项 f**
    （物理上常为散度场；与拉普拉斯节点使用相同网格时，``f`` 与 ``∇²u`` 定义一致）。

    ``boundary_mode``：

    - **replicate**（默认）：边缘复制最近邻，Neumann 边界，无缝需求时不适用；
    - **circular**：边缘绕回对面（周期性），收敛结果**左=右、上=下**，天然无缝；
      适合生成 **四方连续** 高度图 / 法线贴图。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "initial": (
                    "IMAGE",
                    {"tooltip": "标量场 u 的初值 u⁰（取 initial_channel）"},
                ),
                "divergence": (
                    "IMAGE",
                    {
                        "tooltip": "泊松右端 f（取 divergence_channel）；与 ∇² 离散配对时即目标「散度」",
                    },
                ),
                "iterations": (
                    "INT",
                    {
                        "default": 200,
                        "min": 1,
                        "max": 20000,
                        "step": 1,
                        "tooltip": "雅可比迭代次数",
                    },
                ),
                "initial_channel": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 63,
                        "step": 1,
                        "tooltip": "initial 作为 u 的通道索引",
                    },
                ),
                "divergence_channel": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 63,
                        "step": 1,
                        "tooltip": "divergence 作为 f 的通道索引",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "True：结果 clamp 到 0–1",
                    },
                ),
                "boundary_mode": (
                    ["replicate", "circular"],
                    {
                        "default": "replicate",
                        "tooltip": (
                            "replicate：Neumann 边界（默认）；"
                            "circular：周期性边界，输出左=右、上=下，用于四方连续无缝贴图"
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("u",)
    FUNCTION = "solve"
    CATEGORY = "image/material"

    def solve(
        self,
        initial: torch.Tensor,
        divergence: torch.Tensor,
        iterations: int,
        initial_channel: int,
        divergence_channel: int,
        clamp_output: bool,
        boundary_mode: str,
    ):
        u0 = _load_image_nhwc(initial)
        f_img = _load_image_nhwc(divergence)

        c0 = u0.shape[-1]
        cf = f_img.shape[-1]
        ic = int(initial_channel)
        dc = int(divergence_channel)
        if c0 < 1:
            raise ValueError("initial must have at least 1 channel")
        if cf < 1:
            raise ValueError("divergence must have at least 1 channel")
        if ic < 0 or ic >= c0:
            raise ValueError(f"initial_channel must be in [0,{c0 - 1}], got {ic}")
        if dc < 0 or dc >= cf:
            raise ValueError(
                f"divergence_channel must be in [0,{cf - 1}], got {dc}"
            )

        pad_mode = boundary_mode if boundary_mode in ("replicate", "circular") else "replicate"

        u = u0[..., ic : ic + 1].contiguous()
        f = f_img[..., dc : dc + 1].contiguous()
        u, f = _align_rhs_to_initial_nhwc(u, f)

        n = max(1, int(iterations))
        for _ in range(n):
            nb = _neighbor_sum_4_nhwc(u, pad_mode)
            u = (nb - f) * 0.25

        if clamp_output:
            u = u.clamp(0.0, 1.0)
        u = _scalar1_to_rgb_nhwc(u)
        return (u.to(_output_device()),)


def _dct2_2d(x: torch.Tensor) -> torch.Tensor:
    """
    二维 DCT-II（正变换），用 FFT 实现。
    x: [B, C, H, W]（float32，计算设备）
    返回同形状的 DCT 系数。
    """
    _, _, h, w = x.shape
    # 行方向 DCT
    x_flip = torch.flip(x, dims=[-1])
    v = torch.cat([x, x_flip], dim=-1)
    V = torch.fft.rfft(v, n=2 * w, dim=-1)
    k = torch.arange(w, dtype=x.dtype, device=x.device)
    phase = torch.exp(-1j * torch.pi * k / (2.0 * w))
    X = (V[..., :w] * phase.view(1, 1, 1, w)).real
    # 列方向 DCT
    x2_flip = torch.flip(X, dims=[-2])
    v2 = torch.cat([X, x2_flip], dim=-2)
    V2 = torch.fft.rfft(v2, n=2 * h, dim=-2)
    k2 = torch.arange(h, dtype=x.dtype, device=x.device)
    phase2 = torch.exp(-1j * torch.pi * k2 / (2.0 * h))
    return (V2[..., :h, :] * phase2.view(1, 1, h, 1)).real


def _idct2_2d(X: torch.Tensor) -> torch.Tensor:
    """
    二维 DCT-III（反变换，DCT-II 的逆），用 FFT 实现。
    X: [B, C, H, W]（DCT 系数）
    返回空间域信号，形状不变。
    """
    _, _, h, w = X.shape
    # 列方向 IDCT
    k2 = torch.arange(h, dtype=X.dtype, device=X.device)
    W2 = X * torch.exp(1j * torch.pi * k2 / (2.0 * h)).view(1, 1, h, 1)
    W2[..., 0, :] = W2[..., 0, :] * 0.5
    v2 = torch.fft.irfft(
        torch.cat([W2, torch.conj(torch.flip(W2[..., 1:h - 1, :], dims=[-2]))], dim=-2),
        n=2 * h,
        dim=-2,
    )[..., :h, :]
    x_col = v2 * 2.0
    # 行方向 IDCT
    k = torch.arange(w, dtype=X.dtype, device=X.device)
    W = x_col * torch.exp(1j * torch.pi * k / (2.0 * w)).view(1, 1, 1, w)
    W[..., 0] = W[..., 0] * 0.5
    v = torch.fft.irfft(
        torch.cat([W, torch.conj(torch.flip(W[..., 1:w - 1], dims=[-1]))], dim=-1),
        n=2 * w,
        dim=-1,
    )[..., :w]
    return v * 2.0


def _poisson_dct_solve(
    f: torch.Tensor,
    dc_value: float,
    low_freq_alpha: float = 0.0,
    high_freq_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    用 DCT-II 精确求解 ∇²u = f（Neumann 边界），支持 Tikhonov 频谱加权。

    f: [B, 1, H, W] NCHW float32。
    返回 (u [B,1,H,W], mask_nhwc [B,H,W,3])。

    Tikhonov 修改后的有效分母（|λ| ∈ [0,4]）：
        D = (|λ| + α_low + ε) × (1 + |λ| × α_high)
        U = F / (-D)     →  等价于原始 U=F/λ 时乘以频谱权重 w
        w = |λ| / D      →  即 mask 所显示的内容（白=被保留，黑=被压制）
    """
    b, _, h, w = f.shape
    F_dct = _dct2_2d(f)

    ky = torch.arange(h, dtype=f.dtype, device=f.device)
    kx = torch.arange(w, dtype=f.dtype, device=f.device)
    lambda_y = 2.0 * torch.cos(torch.pi * ky / h) - 2.0
    lambda_x = 2.0 * torch.cos(torch.pi * kx / w) - 2.0
    lam = lambda_y.view(1, 1, h, 1) + lambda_x.view(1, 1, 1, w)   # ∈ [-4, 0]
    lam_abs = lam.abs()                                              # ∈ [0, 4]

    al = float(max(low_freq_alpha * 0.1, 0.0))
    ah = float(max(high_freq_alpha * 0.1, 0.0))
    EPS = 1e-9

    # Tikhonov 修改分母：恒负、恒非零，DC 项极小（由后面 override 覆盖）
    denom = -(lam_abs + al + EPS) * (1.0 + lam_abs * ah)
    U_dct = F_dct / denom
    # DC 项 = dc_value × H × W（DCT-II 非归一化约定；覆盖 Tikhonov 结果）
    U_dct[..., 0, 0] = dc_value * float(h * w)

    u = _idct2_2d(U_dct)

    # ── 频谱通过权重 mask：w = |λ| / D ∈ [0, 1] ──────────────────────────────
    # DC 处 |λ|=0 → w=0（始终黑，因为 DC 被 override）
    # 未压制时：w ≈ 1（白）；低频/高频被压制时趋近 0（黑）
    w_mask = (lam_abs / ((lam_abs + al + EPS) * (1.0 + lam_abs * ah))).clamp(0.0, 1.0)
    # 归一化到 [0,1]（使最亮格子=1，方便观察相对分布）
    w_max = float(w_mask.max().item())
    if w_max > 1e-6:
        w_mask = w_mask / w_max
    mask_2d = w_mask[0, 0]  # [H, W]，对所有 batch 相同
    mask_nhwc = mask_2d.unsqueeze(0).unsqueeze(-1).expand(b, h, w, 1).contiguous()
    mask_nhwc = mask_nhwc.repeat(1, 1, 1, 3)  # [B,H,W,3]，灰度→RGB

    return u, mask_nhwc


class HPPoissonDCT2D:
    """
    二维泊松方程 ``∇²u = f`` 的 **DCT-II 精确解**（O(N log N)，一次 pass）。

    与 **HPPoissonJacobi2D** 的区别：

    - DCT 版为精确解（等价于无限次雅可比收敛）；
    - 边界为 **Neumann**（法向导数 = 0），图像边缘不产生周期跳变伪影；
    - ``dc_value`` 控制输出的 **直流均值**：``0`` = 零均值，``0.5`` = 以中灰为基准（推荐）；
    - ``low_freq_alpha``：**低频压制**（Tikhonov）。``0`` = 不压制（默认精确解）；越大越抑制
      大尺度背景渐变，效果类似有限次雅可比迭代对低频的截断；
    - ``high_freq_alpha``：**高频压制**。``0`` = 不压制；越大越平滑高频细节；
    - ``freq_mask``（第二输出）：**频谱通过权重图**（DCT 频域空间，左上=DC，右下=最高频）；
      白色 = 该频率被保留，黑色 = 被压制；可接 ``HPOneMinus`` 得到"被忽略"遮罩。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "divergence": (
                    "IMAGE",
                    {
                        "tooltip": "右端 f（常接 HPLaplacian2D 输出；取 divergence_channel）",
                    },
                ),
                "divergence_channel": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 63,
                        "step": 1,
                        "tooltip": "divergence 图中作为 f 的通道索引（0=R）",
                    },
                ),
                "dc_value": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": -10.0,
                        "max": 10.0,
                        "step": 0.01,
                        "tooltip": "输出直流（均值）：0=零均值，0.5=中灰基准，1=白基准",
                    },
                ),
                "clamp_output": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "True：结果 clamp 到 0–1（推荐开，便于预览/保存）",
                    },
                ),
                "low_freq_alpha": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.001,
                        "tooltip": (
                            "低频压制（Tikhonov α_low）：0=精确解；越大越抑制大尺度背景渐变。"
                            "频谱权重 w = |λ|/(|λ|+α_low)，|λ|∈[0,4]"
                        ),
                    },
                ),
                "high_freq_alpha": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.001,
                        "tooltip": (
                            "高频压制（Tikhonov α_high）：0=不压制；越大越平滑高频细节。"
                            "频谱权重 w = 1/(1+|λ|×α_high)"
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("u", "freq_mask")
    FUNCTION = "solve"
    CATEGORY = "image/material"

    def solve(
        self,
        divergence: torch.Tensor,
        divergence_channel: int,
        dc_value: float,
        clamp_output: bool,
        low_freq_alpha: float,
        high_freq_alpha: float,
    ):
        f_img = _load_image_nhwc(divergence)
        cf = f_img.shape[-1]
        dc = int(divergence_channel)
        if dc < 0 or dc >= cf:
            raise ValueError(f"divergence_channel must be in [0,{cf - 1}], got {dc}")

        # [B,H,W,1] → [B,1,H,W]
        f = f_img[..., dc : dc + 1].permute(0, 3, 1, 2).contiguous()
        u_nchw, mask_nhwc = _poisson_dct_solve(
            f, float(dc_value), float(low_freq_alpha), float(high_freq_alpha)
        )
        # [B,1,H,W] → [B,H,W,1]
        u = u_nchw.permute(0, 2, 3, 1).contiguous()

        if clamp_output:
            u = u.clamp(0.0, 1.0)
        u = _scalar1_to_rgb_nhwc(u)
        dev = _output_device()
        return (u.to(dev), mask_nhwc.clamp(0.0, 1.0).to(dev))


def _sobel_grad_nchw(
    f: torch.Tensor, ks: int = 3
) -> tuple[torch.Tensor, torch.Tensor]:
    """f: [B,1,H,W] → (Gx, Gy) 各 [B,1,H,W]，Sobel 一阶梯度，replicate 边界。"""
    sx, sy, pad = _sobel_kernels(f.device, f.dtype, ks)
    fp = F.pad(f, (pad, pad, pad, pad), mode="replicate")
    return F.conv2d(fp, sx), F.conv2d(fp, sy)


def _divergence_2ch_nchw(
    gx: torch.Tensor, gy: torch.Tensor
) -> torch.Tensor:
    """gx, gy: [B,1,H,W] → 散度 [B,1,H,W]，中心差分，replicate 边界。"""
    dt, dev = gx.dtype, gx.device
    kx = torch.tensor([[-0.5, 0.0, 0.5]], dtype=dt, device=dev).view(1, 1, 1, 3)
    ky = torch.tensor([[-0.5], [0.0], [0.5]], dtype=dt, device=dev).view(1, 1, 3, 1)
    return (
        F.conv2d(F.pad(gx, (1, 1, 0, 0), mode="replicate"), kx)
        + F.conv2d(F.pad(gy, (0, 0, 1, 1), mode="replicate"), ky)
    )


class HPGradientBlend2D:
    """
    **梯度域引导**（Poisson Gradient Blending）：将 ``reference`` 的梯度信息注入 ``height``
    （通常是泊松低频截断后丢失了石头斜面的重建图）。

    流程：

    1. Sobel 分别计算 ``reference`` / ``height`` 的梯度场 (Gx, Gy)
    2. 梯度残差 ``dG = ∇ref − ∇height``（丢失的斜面/细节梯度）
    3. 以 reference 梯度幅度为 **Cauchy 软阈值**：  
       ``w = |G_ref|² / (|G_ref|² + T²)``（T = gradient_threshold）  
       → T=0 用全部梯度；T 越大只保留强边（石头边缘），抑制弱梯度（背景）
    4. 计算带权梯度残差的散度 ``f = ∂(w·dGx)/∂x + ∂(w·dGy)/∂y``
    5. DCT 泊松精确求解 ``∇²correction = f``（dc=0，只修正形状不改均值）
    6. 输出 ``height + strength × correction``
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "height": (
                    "IMAGE",
                    {"tooltip": "待引导的高度图（通常是 HPPoissonDCT2D 输出）"},
                ),
                "reference": (
                    "IMAGE",
                    {"tooltip": "梯度来源参考图（通常是原始深度/高度图）"},
                ),
                "height_channel": (
                    "INT",
                    {"default": 0, "min": 0, "max": 63, "step": 1,
                     "tooltip": "height 中作为标量场的通道索引"},
                ),
                "reference_channel": (
                    "INT",
                    {"default": 0, "min": 0, "max": 63, "step": 1,
                     "tooltip": "reference 中作为标量场的通道索引"},
                ),
                "gradient_threshold": (
                    "FLOAT",
                    {
                        "default": 0.02,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.001,
                        "tooltip": (
                            "Cauchy 软阈值 T：0=用全部梯度（含背景），越大越只保留强梯度（石头斜面）。"
                            "w = |G_ref|²/(|G_ref|²+T²)"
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
                        "tooltip": "correction 的混合强度；1=完全应用，0=不应用，>1 外推增强",
                    },
                ),
                "gradient_kernel": (
                    ["3x3", "5x5"],
                    {"default": "3x3", "tooltip": "Sobel 核尺寸；5×5 感受野更大"},
                ),
                "clamp_output": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("guided_height",)
    FUNCTION = "apply"
    CATEGORY = "image/material"

    def apply(
        self,
        height: torch.Tensor,
        reference: torch.Tensor,
        height_channel: int,
        reference_channel: int,
        gradient_threshold: float,
        strength: float,
        gradient_kernel: str,
        clamp_output: bool,
    ):
        h_img = _load_image_nhwc(height)
        r_img = _load_image_nhwc(reference)

        # 对齐 batch / 尺寸（以 height 为准）
        batch = max(h_img.shape[0], r_img.shape[0])
        h_img = _expand_batch_nhwc(h_img, batch)
        r_img = _expand_batch_nhwc(r_img, batch)
        hh, hw = h_img.shape[1], h_img.shape[2]
        r_img = _resize_nhwc_to_hw(r_img, hh, hw)

        hc = int(height_channel)
        rc = int(reference_channel)
        if hc >= h_img.shape[-1]:
            raise ValueError(f"height_channel {hc} >= channels {h_img.shape[-1]}")
        if rc >= r_img.shape[-1]:
            raise ValueError(f"reference_channel {rc} >= channels {r_img.shape[-1]}")

        h_f = h_img[..., hc : hc + 1].permute(0, 3, 1, 2).contiguous()  # [B,1,H,W]
        r_f = r_img[..., rc : rc + 1].permute(0, 3, 1, 2).contiguous()

        ks = 3 if gradient_kernel == "3x3" else 5
        gx_h, gy_h = _sobel_grad_nchw(h_f, ks)
        gx_r, gy_r = _sobel_grad_nchw(r_f, ks)

        # 梯度残差（reference 比 height 多出的梯度）
        dgx = gx_r - gx_h
        dgy = gy_r - gy_h

        # Cauchy 软阈值权重：保留 reference 强梯度，抑制弱梯度（背景）
        T = float(gradient_threshold)
        if T > 1e-9:
            mag2 = gx_r ** 2 + gy_r ** 2
            w = mag2 / (mag2 + T * T)
            dgx = dgx * w
            dgy = dgy * w

        # 带权梯度残差的散度 → 泊松右端 f
        f_res = _divergence_2ch_nchw(dgx, dgy)  # [B,1,H,W]

        # DCT 泊松精确求解（dc=0：correction 零均值，不改全局亮度）
        correction_nchw, _ = _poisson_dct_solve(f_res, 0.0, 0.0, 0.0)

        result_nchw = h_f + float(strength) * correction_nchw
        result = result_nchw.permute(0, 2, 3, 1).contiguous()

        if clamp_output:
            result = result.clamp(0.0, 1.0)
        result = _scalar1_to_rgb_nhwc(result)
        return (result.to(_output_device()),)


def _fix_boundary_nhwc(u: torch.Tensor, boundary_mode: str, width: int = 1) -> torch.Tensor:
    """
    修复最外 width 圈像素，使其与边界条件一致（Laplacian = 0 目标）。
    u: [B,H,W,C]。由外向内逐圈处理（第 0 圈最外）。

    replicate → Neumann：第 d 圈直接复制第 d+1 圈（∂u/∂n = 0）。
    circular  → 周期性：第 d=0 圈 Jacobi 步，outer 取对边（circular padding）；
                第 d>0 圈 Jacobi 步，outer 取已更新的第 d-1 圈（replicate padding 即可）。
    角点由列方向最后写入（等效于内侧对角邻居），Neumann 意义上完全合法。
    """
    B, H, W, C = u.shape
    out = u.clone()
    max_d = min(int(width), H // 2, W // 2)

    if boundary_mode == "circular":
        dev = out.device
        k = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
            device=dev,
        ).view(1, 1, 3, 3).expand(C, 1, 3, 3).contiguous()

        for d in range(max_d):
            un = out.permute(0, 3, 1, 2).float().contiguous()
            # d=0：外侧取对边（circular）；d>0：外侧已在 out 中，replicate 无影响
            pad_mode = "circular" if d == 0 else "replicate"
            up = F.pad(un, (1, 1, 1, 1), mode=pad_mode)
            nb = F.conv2d(up, k, groups=C)
            avg = (nb * 0.25).permute(0, 2, 3, 1)  # [B,H,W,C]

            out[:, d, d : W - d, :]             = avg[:, d, d : W - d, :]           # 上
            out[:, H - 1 - d, d : W - d, :]     = avg[:, H - 1 - d, d : W - d, :]  # 下
            out[:, d + 1 : H - 1 - d, d, :]     = avg[:, d + 1 : H - 1 - d, d, :]  # 左（不含角）
            out[:, d + 1 : H - 1 - d, W-1-d, :] = avg[:, d + 1 : H - 1 - d, W-1-d, :]  # 右（不含角）

    else:  # replicate → Neumann
        for d in range(max_d):
            # 读 out（此时第 d+1 圈尚未被修改），角点由列方向二次写入
            out[:, d, d : W - d, :]             = out[:, d + 1, d : W - d, :]           # 上
            out[:, H - 1 - d, d : W - d, :]     = out[:, H - 2 - d, d : W - d, :]      # 下
            out[:, d : H - d, d, :]             = out[:, d : H - d, d + 1, :]           # 左
            out[:, d : H - d, W - 1 - d, :]     = out[:, d : H - d, W - 2 - d, :]      # 右

    return out


class HPBoundaryFix:
    """
    **图像边界像素修复**：将最外 ``width`` 圈像素替换为与边界条件一致的估计值（由外向内逐圈处理）。

    - **replicate**（Neumann）：第 d 圈直接复制第 d+1 圈，法向导数 ≈ 0；
      消除 replicate padding 造成的边缘压低伪影。
    - **circular**（周期性）：第 0 圈 Jacobi 步，outer 取对边；后续圈 outer 取已修复的前一圈；
      趋向左=右、上=下，与 **HPPoissonJacobi2D circular** 配合使用，消除无缝贴图接缝。

    ``width`` 控制修复深度（圈数）；``iterations`` 对整个 width 区域重复多遍（circular 模式下可进一步平滑）。
    支持任意通道数，3 通道同时处理。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "boundary_mode": (
                    ["replicate", "circular"],
                    {
                        "default": "circular",
                        "tooltip": (
                            "replicate：Neumann 边界修复；"
                            "circular：周期性边界修复，用于无缝贴图接缝消除"
                        ),
                    },
                ),
                "width": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 256,
                        "step": 1,
                        "tooltip": "向内修复的圈数（像素深度）；1=只修外边框，N=修最外 N 圈",
                    },
                ),
                "iterations": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 64,
                        "step": 1,
                        "tooltip": "对 width 区域整体重复修复次数；circular 下多次可进一步平滑",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "fix"
    CATEGORY = "image/material"

    def fix(
        self,
        image: torch.Tensor,
        boundary_mode: str,
        width: int,
        iterations: int,
    ):
        u = _load_image_nhwc(image)
        mode = boundary_mode if boundary_mode in ("replicate", "circular") else "replicate"
        w = max(1, int(width))
        n = max(1, int(iterations))
        for _ in range(n):
            u = _fix_boundary_nhwc(u, mode, w)
        return (u.to(_output_device()),)


NODE_CLASS_MAPPINGS = {
    "HPLaplacian2D": HPLaplacian2D,
    "HPPoissonJacobi2D": HPPoissonJacobi2D,
    "HPPoissonDCT2D": HPPoissonDCT2D,
    "HPGradientBlend2D": HPGradientBlend2D,
    "HPBoundaryFix": HPBoundaryFix,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HPLaplacian2D": "HP Laplacian 2D (∇²f 标量)",
    "HPPoissonJacobi2D": "HP Poisson 2D (Jacobi ∇²u=f)",
    "HPPoissonDCT2D": "HP Poisson 2D (DCT exact ∇²u=f)",
    "HPGradientBlend2D": "HP Gradient Blend 2D (梯度域引导)",
    "HPBoundaryFix": "HP Boundary Fix (边界像素修复)",
}
