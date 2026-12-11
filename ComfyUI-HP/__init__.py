from . import api_prompt_dump  # noqa: F401 — 排队落盘 user/unity/workflows
from .DiffuseLighting import NODE_CLASS_MAPPINGS as _DL_MAP, NODE_DISPLAY_NAME_MAPPINGS as _DL_NAMES, HPLighting
from .functional_tools import NODE_CLASS_MAPPINGS as _FT_MAP, NODE_DISPLAY_NAME_MAPPINGS as _FT_NAMES
from .pbr_tools import NODE_CLASS_MAPPINGS as _PB_MAP, NODE_DISPLAY_NAME_MAPPINGS as _PB_NAMES
from .base_tools import NODE_CLASS_MAPPINGS as _BT_MAP, NODE_DISPLAY_NAME_MAPPINGS as _BT_NAMES
from .model_info_tools import NODE_CLASS_MAPPINGS as _MI_MAP, NODE_DISPLAY_NAME_MAPPINGS as _MI_NAMES
from .image_filter_tools import NODE_CLASS_MAPPINGS as _IF_MAP, NODE_DISPLAY_NAME_MAPPINGS as _IF_NAMES
from .image_math_tools import NODE_CLASS_MAPPINGS as _IM_MAP, NODE_DISPLAY_NAME_MAPPINGS as _IM_NAMES

NODE_CLASS_MAPPINGS = {**_DL_MAP, **_FT_MAP, **_PB_MAP, **_BT_MAP, **_MI_MAP, **_IF_MAP, **_IM_MAP}
NODE_DISPLAY_NAME_MAPPINGS = {**_DL_NAMES, **_FT_NAMES, **_PB_NAMES, **_BT_NAMES, **_MI_NAMES, **_IF_NAMES, **_IM_NAMES}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "HPLighting"]
