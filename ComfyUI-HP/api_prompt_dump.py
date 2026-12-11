"""
ComfyUI-HP · API 工作流落盘
===========================
每次排队（POST /prompt）时，将 API 工作流写入
  <ComfyUI>/user/unity/workflows/<工作流名>.api.json

找不到工作流名时**不写文件**（不产生 last_prompt.api.json 之类的垃圾文件）。
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
from urllib.parse import unquote

from aiohttp import web

_LOG = logging.getLogger(__name__)

_BAD_STEM_CHARS = re.compile(r'[<>:"/\\|?\x00-\x1f]')
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

# { workflow_uuid → filename stem }
# 启动时扫描磁盘预热；前端保存工作流时由中间件实时更新
_uuid_to_stem: dict[str, str] = {}
_warmed_up = False


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _dump_dir() -> str:
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), "unity", "workflows")


def _sanitize(name: str) -> str:
    n = _BAD_STEM_CHARS.sub("_", name.strip(" ."))
    return n[:200] if len(n) > 200 else n


def _warmup() -> None:
    """扫描 user/*/workflows/*.json，每个文件只读前 4 KB，预热映射表。"""
    global _warmed_up
    if _warmed_up:
        return
    _warmed_up = True
    try:
        import folder_paths
        user_dir = folder_paths.get_user_directory()
    except Exception:
        return

    seen: set[str] = set()
    count = 0
    for pat in (
        os.path.join(user_dir, "default", "workflows", "*.json"),
        os.path.join(user_dir, "*", "workflows", "*.json"),
    ):
        for path in glob.glob(pat):
            ap = os.path.normcase(os.path.abspath(path))
            if ap in seen:
                continue
            seen.add(ap)
            try:
                with open(path, "rb") as f:
                    head = f.read(4096).decode("utf-8", errors="ignore")
                m = re.match(r'\s*\{\s*"id"\s*:\s*"([^"]+)"', head)
                if m and _UUID_RE.match(m.group(1)):
                    stem = _sanitize(os.path.splitext(os.path.basename(path))[0])
                    _uuid_to_stem.setdefault(m.group(1), stem)
                    count += 1
            except OSError:
                continue
    _LOG.debug("[ComfyUI-HP] uuid map: %d workflows indexed", count)


def _resolve_stem(json_data: dict) -> str | None:
    """从请求体推断工作流名，推断不出返回 None（调用方跳过写文件）。"""
    _warmup()

    # 1. 调用方显式传入
    for key in ("workflow_name", "hp_workflow_name", "workflow_stem"):
        v = json_data.get(key)
        if isinstance(v, str) and v.strip():
            return _sanitize(v.strip())

    extra = json_data.get("extra_data")
    if isinstance(extra, dict):
        # 2. extra_data 显式字段
        for key in ("workflow_name", "hp_workflow_name"):
            v = extra.get(key)
            if isinstance(v, str) and v.strip():
                return _sanitize(v.strip())

        wf = (extra.get("extra_pnginfo") or {}).get("workflow")
        if isinstance(wf, dict):
            # 3. UUID 查映射表（最准确）
            wid = wf.get("id")
            if isinstance(wid, str) and _UUID_RE.match(wid.strip()):
                stem = _uuid_to_stem.get(wid.strip())
                if stem:
                    return stem

            # 4. workflow 对象内置字段
            for k in ("name", "title", "workflow_name"):
                v = wf.get(k)
                if isinstance(v, str) and v.strip():
                    return _sanitize(v.strip())

    return None  # 无法确定名称，不写文件


# ---------------------------------------------------------------------------
# aiohttp 中间件：拦截 POST /userdata/workflows/*.json，实时更新映射表
# ---------------------------------------------------------------------------

@web.middleware
async def _save_tracker(request: web.Request, handler):
    if request.method != "POST" or "/userdata/" not in (request.path or ""):
        return await handler(request)

    rel = unquote(request.match_info.get("file", "") or "").replace("\\", "/")
    if not (rel.lower().startswith("workflows/") and rel.lower().endswith(".json")):
        return await handler(request)

    body = await request.read()          # aiohttp 会缓存，handler 里 read() 取同一份
    response = await handler(request)

    if response.status == 200 and body:
        try:
            data = json.loads(body.decode("utf-8", errors="replace"))
            wid = data.get("id") or (data.get("workflow") or {}).get("id")
            if isinstance(wid, str) and _UUID_RE.match(wid.strip()):
                stem = _sanitize(os.path.splitext(os.path.basename(rel))[0])
                _uuid_to_stem[wid.strip()] = stem          # 覆盖旧值（支持改名）
                _LOG.debug("[ComfyUI-HP] save tracker: %s → %s", wid, stem)
        except Exception:
            pass

    return response


def _register_save_tracker() -> None:
    try:
        from server import PromptServer
    except ImportError:
        return
    if getattr(PromptServer, "_hp_save_tracker_patched", False):
        return
    PromptServer._hp_save_tracker_patched = True

    _orig = PromptServer.add_routes

    def _patched(self):
        _orig(self)
        if _save_tracker not in self.app.middlewares:
            self.app.middlewares.insert(0, _save_tracker)
        _LOG.info("[ComfyUI-HP] workflow save tracker registered")

    PromptServer.add_routes = _patched


# ---------------------------------------------------------------------------
# 排队钩子：POST /prompt → 写 <stem>.api.json
# ---------------------------------------------------------------------------

def _register_prompt_hook() -> None:
    try:
        from server import PromptServer
    except ImportError:
        return
    inst = getattr(PromptServer, "instance", None)
    if inst is None:
        return

    try:
        dump_dir = _dump_dir()
        os.makedirs(dump_dir, exist_ok=True)
    except Exception as e:
        _LOG.warning("[ComfyUI-HP] api_prompt_dump: cannot create directory: %s", e)
        return

    def _handler(json_data):
        try:
            prompt = json_data.get("prompt")
            if prompt is None:
                return json_data

            stem = _resolve_stem(json_data)
            if not stem:
                return json_data          # 无法确定名称，跳过

            path = os.path.join(dump_dir, f"{stem}.api.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(prompt, f, indent=2, ensure_ascii=False)
            _LOG.info("[ComfyUI-HP] api dump → %s", path)
        except Exception:
            _LOG.exception("[ComfyUI-HP] api_prompt_dump: write failed")
        return json_data

    inst.add_on_prompt_handler(_handler)
    _LOG.info("[ComfyUI-HP] api prompt dump enabled → %s", os.path.abspath(dump_dir))


_register_save_tracker()
_register_prompt_hook()
