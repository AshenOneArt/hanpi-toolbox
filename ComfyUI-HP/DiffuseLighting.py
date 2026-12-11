from dataclasses import dataclass

import torch
import torch.nn.functional as F

import comfy.model_management


# ---------------------------------------------------------------------------
# Packed lighting for reuse across multiple GGX / shading nodes (wire type: HP_LIGHTING)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HPLighting:
    light_x: float
    light_y: float
    light_z: float
    light_intensity: float
    ambient: float
    ambient_r: float = 1.0
    ambient_g: float = 1.0
    ambient_b: float = 1.0


# Internal tone-mapping exposure (not exposed in node UI).
_EXPOSURE = 1.0


class HPLightingNote:
    """Pack light direction + intensity + ambient for multiple downstream GGX nodes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "light_x": ("FLOAT", {"default": 0.5, "min": -1.0, "max": 1.0, "step": 0.01}),
                "light_y": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01}),
                "light_z": ("FLOAT", {"default": 0.2, "min": -1.0, "max": 1.0, "step": 0.01}),
                "light_intensity": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 50.0, "step": 0.01}),
                "ambient": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01}),
                "ambient_r": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Linear RGB ambient tint (1,1,1)=neutral white. Not sRGB gamma.",
                    },
                ),
                "ambient_g": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Linear RGB ambient tint (1,1,1)=neutral white. Not sRGB gamma.",
                    },
                ),
                "ambient_b": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Linear RGB ambient tint (1,1,1)=neutral white. Not sRGB gamma.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("HP_LIGHTING",)
    RETURN_NAMES = ("lighting",)
    FUNCTION = "pack"
    CATEGORY = "image/material"

    def pack(self, light_x, light_y, light_z, light_intensity, ambient, ambient_r, ambient_g, ambient_b):
        return (
            HPLighting(
                light_x,
                light_y,
                light_z,
                light_intensity,
                ambient,
                ambient_r,
                ambient_g,
                ambient_b,
            ),
        )


def _render_device():
    return comfy.model_management.get_torch_device()


def _output_device():
    return comfy.model_management.intermediate_device()


def _normalize_safe(x, dim=-1, eps=1e-6):
    return x / torch.clamp(torch.linalg.norm(x, dim=dim, keepdim=True), min=eps)


def _decode_normal(normal_map, invert_y):
    rgb = normal_map[..., :3]
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    if invert_y:
        g = 1.0 - g

    nx = r * 2.0 - 1.0
    ny = g * 2.0 - 1.0
    nz = b * 2.0 - 1.0
    return _normalize_safe(torch.stack([nx, ny, nz], dim=-1), dim=-1)


def _ensure_image_nhwc(x: torch.Tensor) -> torch.Tensor:
    """ComfyUI IMAGE is NHWC; some upstream nodes pass HWC without batch dim."""
    if x.dim() == 3:
        return x.unsqueeze(0)
    if x.dim() == 4:
        return x
    raise ValueError(
        f"IMAGE tensor must be 3D (H,W,C) or 4D (N,H,W,C), got {x.dim()}D shape {tuple(x.shape)}"
    )


def _resize_like(image, target_hw):
    image = _ensure_image_nhwc(image)
    if image.shape[1:3] == target_hw:
        return image

    image_chw = image.permute(0, 3, 1, 2)
    resized = F.interpolate(image_chw, size=target_hw, mode="bilinear", align_corners=False)
    return resized.permute(0, 2, 3, 1)


def _expand_to_batch(image, batch_size):
    if image.shape[0] == batch_size:
        return image
    if image.shape[0] == 1:
        return image.expand(batch_size, -1, -1, -1)
    raise ValueError("Optional image input batch size must match normal_map batch size or be 1.")


def _prepare_optional_map(image, reference, default_value):
    batch_size = reference.shape[0]
    target_hw = reference.shape[1:3]

    if image is None:
        channels = len(default_value)
        base = torch.tensor(default_value, dtype=reference.dtype, device=reference.device)
        return base.view(1, 1, 1, channels).expand(batch_size, target_hw[0], target_hw[1], channels)

    image = image[..., : len(default_value)].to(reference.device, dtype=reference.dtype)
    image = _ensure_image_nhwc(image)
    image = _expand_to_batch(image, batch_size)
    return _resize_like(image, target_hw)


def _linear_to_srgb(x):
    """Linear -> sRGB gamma encoding for display output (IEC 61966-2-1)."""
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * torch.pow(x.clamp(min=0.0031308), 1.0 / 2.4) - 0.055)


def _tonemap(x):
    """Luminance-based Reinhard: preserves hue, maps HDR [0,∞) → [0,1)."""
    lum = 0.2126 * x[..., :1] + 0.7152 * x[..., 1:2] + 0.0722 * x[..., 2:3]
    lum_out = lum / (lum + 1.0)
    scale = torch.where(lum > 1e-6, lum_out / lum, torch.ones_like(lum))
    return x * scale


def _srgb_to_linear(x):
    """sRGB gamma decoding for input albedo maps."""
    return torch.where(x <= 0.04045, x / 12.92, torch.pow((x.clamp(min=0.04045) + 0.055) / 1.055, 2.4))


class GGXPreview:
    """GGX 预览：光照参数仅从 `lighting`（HPLightingNote）接入，不在此节点重复暴露。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "normal_map": ("IMAGE",),
                "lighting": ("HP_LIGHTING",),
                "albedo": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "roughness": ("FLOAT", {"default": 0.1, "min": 0.02, "max": 1.0, "step": 0.01}),
                "metallic": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "specular": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 4.0, "step": 0.01}),
                "invert_y": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "albedo_map": ("IMAGE",),
                "roughness_map": ("IMAGE",),
                "metallic_map": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("beauty", "diffuse", "specular", "ldotn")
    FUNCTION = "compute"
    CATEGORY = "image/material"

    def compute(
        self,
        normal_map,
        lighting: HPLighting,
        albedo,
        roughness,
        metallic,
        specular,
        invert_y,
        albedo_map=None,
        roughness_map=None,
        metallic_map=None,
    ):
        device = _render_device()
        normal_map = normal_map.to(device)

        n = _decode_normal(normal_map, invert_y)
        lx, ly, lz = lighting.light_x, lighting.light_y, lighting.light_z
        lint = lighting.light_intensity
        amb = lighting.ambient
        amb_r, amb_g, amb_b = lighting.ambient_r, lighting.ambient_g, lighting.ambient_b
        light = _normalize_safe(
            torch.tensor([lx, ly, lz], dtype=n.dtype, device=device),
            dim=0,
        )
        # Preview assumes a camera-facing view vector (camera looks along +Z).
        view = torch.tensor([0.0, 0.0, 1.0], dtype=n.dtype, device=device)

        # Albedo: optional map is multiplied by the scalar (tint / overall level).
        # albedo_map is assumed sRGB (standard image), linearise before BRDF use.
        if albedo_map is None:
            albedo = _prepare_optional_map(None, normal_map, [albedo, albedo, albedo]).clamp(0.0, 1.0)
        else:
            alb = _prepare_optional_map(albedo_map, normal_map, [1.0, 1.0, 1.0]).clamp(0.0, 1.0)
            alb = _srgb_to_linear(alb)
            albedo = (alb * albedo).clamp(0.0, 1.0)

        # Roughness / metallic: map * scalar so UI slider always scales the map (UE-like).
        if roughness_map is None:
            roughness_tex = _prepare_optional_map(None, normal_map, [roughness])[..., :1].clamp(0.02, 1.0)
        else:
            rm = _prepare_optional_map(roughness_map, normal_map, [1.0])[..., :1].clamp(0.0, 1.0)
            roughness_tex = (rm * roughness).clamp(0.02, 1.0)

        if metallic_map is None:
            metallic_tex = _prepare_optional_map(None, normal_map, [metallic])[..., :1].clamp(0.0, 1.0)
        else:
            mm = _prepare_optional_map(metallic_map, normal_map, [1.0])[..., :1].clamp(0.0, 1.0)
            metallic_tex = (mm * metallic).clamp(0.0, 1.0)

        v = view.view(1, 1, 1, 3).expand_as(n)
        l = light.view(1, 1, 1, 3).expand_as(n)
        h = _normalize_safe(v + l, dim=-1)

        eps = 1e-6
        ndotl = torch.clamp((n * l).sum(dim=-1, keepdim=True), 0.0, 1.0)
        ndotv = torch.clamp((n * v).sum(dim=-1, keepdim=True), eps, 1.0)
        ndoth = torch.clamp((n * h).sum(dim=-1, keepdim=True), eps, 1.0)
        vdoth = torch.clamp((v * h).sum(dim=-1, keepdim=True), 0.0, 1.0)

        # UE4-style GGX: alpha = Roughness^2 for NDF; Smith G uses perceptual Roughness.
        r = roughness_tex
        alpha = r * r
        alpha2 = alpha * alpha
        denom = ndoth * ndoth * (alpha2 - 1.0) + 1.0
        d = alpha2 / torch.clamp(torch.pi * denom * denom, min=eps)

        k = ((r + 1.0) * (r + 1.0)) / 8.0
        g_v = ndotv / torch.clamp(ndotv * (1.0 - k) + k, min=eps)
        g_l = ndotl / torch.clamp(ndotl * (1.0 - k) + k, min=eps)
        g = g_v * g_l

        dielectric_f0 = max(0.0, min(1.0, 0.04 * specular))
        f0 = dielectric_f0 * (1.0 - metallic_tex) + albedo * metallic_tex
        fresnel = f0 + (1.0 - f0) * torch.pow(1.0 - vdoth, 5.0)

        # Cook-Torrance specular BRDF (cosine on light already applied via radiance).
        specular_term = (d * g * fresnel) / torch.clamp(4.0 * ndotv * ndotl, min=eps)
        diffuse_term = ((1.0 - fresnel) * (1.0 - metallic_tex) * albedo) / torch.pi

        radiance = lint * ndotl
        diffuse_lit = diffuse_term * radiance
        specular_lit = specular_term * radiance
        # Ambient RGB sliders are linear multipliers (same convention as UE/Unity color params).
        # Do NOT apply sRGB decode here: it can introduce tiny per-channel drift (esp. in fp16)
        # that reads as a cold/blue cast after tonemap when defaults are meant to be neutral white.
        amb_color_lin = torch.tensor([amb_r, amb_g, amb_b], dtype=torch.float32, device=device).view(1, 1, 1, 3)
        amb_color_lin = torch.clamp(amb_color_lin, 0.0, 1.0).to(dtype=n.dtype)
        ambient_term = albedo * amb * amb_color_lin

        # exposure → luminance Reinhard → sRGB encode.
        # Reinhard is required: BRDF HDR range is [ambient(~0.4) … highlight peak(100+)],
        # simple clamp would wash out highlights into the ambient floor.
        hdr = diffuse_lit + specular_lit + ambient_term
        beauty = torch.clamp(_linear_to_srgb(_tonemap(hdr * _EXPOSURE)), 0.0, 1.0)
        ldotn = ndotl.repeat(1, 1, 1, 3)
        diffuse_hdr = diffuse_lit + ambient_term
        diffuse_out = torch.clamp(_linear_to_srgb(_tonemap(diffuse_hdr * _EXPOSURE)), 0.0, 1.0)
        specular_out = torch.clamp(_linear_to_srgb(_tonemap(specular_lit * _EXPOSURE)), 0.0, 1.0)

        return (
            beauty.to(_output_device()),
            diffuse_out.to(_output_device()),
            specular_out.to(_output_device()),
            ldotn.to(_output_device()),
        )


NODE_CLASS_MAPPINGS = {
    "GGXPreview": GGXPreview,
    "HPLightingNote": HPLightingNote,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GGXPreview": "HP Diffuse Lighting Preview",
    "HPLightingNote": "HP Lighting Note",
}
