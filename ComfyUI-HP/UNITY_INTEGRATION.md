# ComfyUI-HP 与 Unity 对接说明

本文说明如何从 Unity（或其它工具）驱动 ComfyUI，以及如何使用本包提供的 **API 工作流落盘** 功能。

---

## 1. 控制生成：HTTP API

ComfyUI 默认监听 `http://127.0.0.1:8188`（端口以你启动参数为准）。

### 1.1 提交任务

- **方法 / 路径**：`POST /prompt`
- **Content-Type**：`application/json`
- **Body 要点**：
  - `prompt`（必填）：API 格式工作流，与 ComfyUI 前端 **Graph → Export (API)** 导出的 JSON **结构相同**（节点 id 为字符串键的字典）。
  - `client_id`（建议）：字符串，用于 WebSocket 关联同一客户端；Unity 可每次生成一个 GUID。
  - `workflow_name`（可选）：字符串，ComfyUI-HP 落盘时用其作为主文件名（见 §3.3）；Unity 等 API 客户端建议传入，与 ComfyUI 里保存的工作流名一致。

示例（仅结构示意，具体节点以你导出为准）：

```json
{
  "client_id": "unity-abc-123",
  "workflow_name": "Stylize_Transform_WorkFlow",
  "prompt": {
    "3": {
      "class_type": "KSampler",
      "inputs": { }
    }
  }
}
```

成功时响应里会有 `prompt_id`，可用 `GET /history/{prompt_id}` 查询结果。

### 1.2 下载输出图

生成完成后，从 WebSocket 的 `executed` 事件或 history 里可拿到 `filename`、`subfolder`、`type`。

- **GET**  
  `http://127.0.0.1:8188/view?filename=<文件名>&subfolder=<子目录>&type=output`  
  返回图片二进制（PNG 等），Unity 用 `UnityWebRequest` 或 `HttpClient` 下载后写入 `Assets/...` 再 `AssetDatabase.ImportAsset` 即可。

### 1.3 WebSocket（推荐用于「何时算跑完」）

- **URL**：`ws://127.0.0.1:8188/ws?clientId=<与 POST 相同的 client_id>`
- 监听 `type == "executing"` / `"executed"` 等消息；在对应 `prompt_id` 且输出节点完成时，解析 `output.images` 再调 `/view` 拉图。

官方行为以当前 ComfyUI 版本为准；若仅做简单集成，也可轮询 `GET /history/{prompt_id}`。

---

## 2. API 工作流从哪里来？

- **推荐**：在 ComfyUI 里搭好图 → **Graph → Export (API)** → 将 JSON 作为模板放进 Unity 工程（如 `StreamingAssets`），运行时替换提示词、种子等字段后再 `POST /prompt`。
- **可选 · 本包落盘**：见下一节，提交任务时，插件可按工作流名把当次的 `prompt` 写到磁盘，便于对齐浏览器排队与 Unity 调试。

---

## 3. ComfyUI-HP：排队时自动落盘 `<stem>.api.json`

### 3.1 作用

处理 **`POST /prompt`** 时，插件根据第 3.3 节的规则确定文件名，将本次请求里的 **`prompt` 对象**写入本机。

| 文件 | 内容 |
|------|------|
| `<stem>.api.json` | 与请求 body 中 `prompt` 相同，即完整 API 工作流。 |

同名任务再次提交时会覆盖对应的 `<stem>.api.json`。

### 3.2 存放目录

插件加载时会在 ComfyUI 用户目录下创建 `unity/workflows`。使用默认用户目录时，完整位置为 `ComfyUI/user/unity/workflows`。

### 3.3 主文件名 `<stem>` 怎么来？

插件按以下顺序查找文件名，并替换文件名中的非法字符。

1. 请求根字段 **`workflow_name`** / `hp_workflow_name` / `workflow_stem`（推荐 Unity 显式传 `workflow_name`）。
2. `extra_data.workflow_name` / `extra_data.hp_workflow_name`。
3. **内存映射表（最准确）**：前端每次 **Save / Save As** 时（`POST /userdata/workflows/*.json`），扩展从 URL 取当前文件名、从 body 取 `workflow.id`，建立 `{uuid → stem}` 映射。排队时用 `extra_pnginfo.workflow.id` 直接查表。**改名后只需 Save 一次**，后续排队即用新名字。
4. `extra_data.extra_pnginfo.workflow` 的 `name`、`title`、`workflow_name`（前端若写入则用）。

无法确定工作流名时跳过写入。

首次处理入队请求时，插件会尝试从用户目录中已保存的工作流建立 UUID 映射。

### 3.4 Unity 端可怎么用？

1. **调试对齐**：提交时在 JSON 根级带上 `"workflow_name": "Stylize_Transform_WorkFlow"`（示例），再在 `user/unity/workflows` 下打开同名 `Stylize_Transform_WorkFlow.api.json`。
2. **模板同步（辅助）**：可监视 `*.api.json` 变化；**正式管线仍建议**在版本库里固定模板。
3. **读取时机**。插件处理提交请求时写入文件。可用 `FileSystemWatcher` 监视文件变化。

### 3.5 如何自测（不要单独 `python api_prompt_dump.py`）

`api_prompt_dump.py` 会在 **ComfyUI 加载 ComfyUI-HP 时**自动执行注册，没有独立的「运行这个 py」入口；单独用 Python 直接执行该文件会因缺少 `PromptServer` 等环境而无意义或报错。

**推荐自测步骤：**

1. 启动 ComfyUI。
2. 在启动日志中查找 `[ComfyUI-HP] api prompt dump enabled`。
3. 在网页里保存工作流后点击 **Queue Prompt**，或请求 `POST /prompt` 并提供有效的 `prompt` 和 `workflow_name`。
4. 打开 ComfyUI 用户目录中的 `unity/workflows`，检查对应的 `<stem>.api.json`。

用浏览器排队时，写入的就是当次 API 工作流（与 **Export (API)** 结构一致）。

---

## 4. 材质贴图替换（简要）

- 在 ComfyUI 的 **Save Image** 节点上用统一前缀命名输出（如 `albedo_`、`normal_`、`roughness_`），便于 Unity 根据文件名映射到 `Material.SetTexture` 的属性（URP Lit 常见为 `_BaseMap`、`_BumpMap` 等）。
- 法线：ComfyUI-HP 节点说明为 OpenGL 风格切线法线时，Unity 纹理导入可勾选 **Flip Green Channel**，或在工作流里对 G 通道取反后再导出。

---

## 5. 小结

| 需求 | 做法 |
|------|------|
| Unity 发起生成 | `POST /prompt`，body 含 API 格式 `prompt` |
| 拿结果图 | WebSocket 或 `/history` + `GET /view` |
| 自动保存 API 工作流（排队） | `<stem>.api.json`，可用 `workflow_name` 指定文件名（§3.3） |
| 稳定版本的工作流模板 | Graph → **Export (API)**，纳入 Unity/版本库 |

更多节点与法线约定见本目录下各 `.py` 文件顶部说明。
