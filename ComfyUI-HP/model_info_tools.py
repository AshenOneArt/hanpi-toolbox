"""
ComfyUI-HP · model_info_tools（模型显存信息节点）
=================================================

提供 ``HPModelVRAMInfo`` 节点，用于查看 MODEL / VAE / CLIP 各自
实际占用的权重显存大小（基于 ``module_size``，即 ``state_dict``
中所有张量 ``nbytes`` 之和，精确反映当前精度）。
"""

from __future__ import annotations

from typing import Optional

import torch

import comfy.model_management


def _bytes_to_str(n: int) -> str:
    """将字节数格式化为易读字符串（KB / MB / GB）。"""
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.2f} KB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.2f} MB"
    return f"{n / 1024 ** 3:.3f} GB"


def _dtype_name(module: torch.nn.Module) -> str:
    """取模型第一个参数的 dtype 名称作为代表精度。"""
    for p in module.parameters():
        return str(p.dtype).replace("torch.", "")
    for b in module.buffers():
        return str(b.dtype).replace("torch.", "")
    return "unknown"


class HPModelVRAMInfo:
    """查看 MODEL / VAE / CLIP 权重显存大小。

    - MODEL（必选）：UNet / DiT 等主模型，通过 ``ModelPatcher.model_size()`` 获取。
    - VAE（可选）：通过 ``VAE.model_size()`` 获取。
    - CLIP（可选）：通过 ``CLIP.patcher.model_size()`` 获取；多个 TE 时为总和。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
            },
            "optional": {
                "vae": ("VAE",),
                "clip": ("CLIP",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("info",)
    OUTPUT_NODE = True
    FUNCTION = "inspect"
    CATEGORY = "utils"

    def inspect(
        self,
        model,
        vae: Optional[object] = None,
        clip: Optional[object] = None,
    ) -> tuple[str]:
        lines: list[str] = ["=== 模型权重显存信息 ===", ""]

        # --- MODEL ---
        model_bytes: int = model.model_size()
        model_dtype = _dtype_name(model.model)
        lines.append("[ MODEL ]")
        lines.append(f"  大小   : {_bytes_to_str(model_bytes)}")
        lines.append(f"  精度   : {model_dtype}")
        lines.append(f"  推理设备 : {model.load_device}")
        lines.append(f"  卸载设备 : {model.offload_device}")

        # --- VAE ---
        lines.append("")
        lines.append("[ VAE ]")
        if vae is not None:
            vae_bytes: int = vae.model_size()
            vae_dtype = _dtype_name(vae.first_stage_model)
            lines.append(f"  大小   : {_bytes_to_str(vae_bytes)}")
            lines.append(f"  精度   : {vae_dtype}")
            lines.append(f"  推理设备 : {vae.patcher.load_device}")
            lines.append(f"  卸载设备 : {vae.patcher.offload_device}")
        else:
            lines.append("  (未连接)")

        # --- CLIP ---
        lines.append("")
        lines.append("[ CLIP ]")
        if clip is not None:
            clip_bytes: int = clip.patcher.model_size()
            clip_dtype = _dtype_name(clip.patcher.model)
            lines.append(f"  大小   : {_bytes_to_str(clip_bytes)}")
            lines.append(f"  精度   : {clip_dtype}")
            lines.append(f"  推理设备 : {clip.patcher.load_device}")
            lines.append(f"  卸载设备 : {clip.patcher.offload_device}")
        else:
            lines.append("  (未连接)")

        # --- 合计 ---
        connected = [model_bytes]
        if vae is not None:
            connected.append(vae_bytes)
        if clip is not None:
            connected.append(clip_bytes)
        total = sum(connected)
        lines.append("")
        lines.append("─" * 20)
        lines.append(f"合计 : {_bytes_to_str(total)}")

        info = "\n".join(lines)
        print(info)
        return (info,)


NODE_CLASS_MAPPINGS = {
    "HPModelVRAMInfo": HPModelVRAMInfo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HPModelVRAMInfo": "HP Model VRAM Info",
}
