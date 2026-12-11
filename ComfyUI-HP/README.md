# ComfyUI-HP

用于 PBR 贴图处理和材质预览的 ComfyUI 自定义节点。节点可从颜色图或深度图生成法线，从高度图生成 AO，并用 GGX 光照预览材质。插件也提供图像运算、滤波和无缝平铺辅助节点。

## 安装

1. 下载或克隆 [HanPi 百宝箱仓库](https://github.com/AshenOneArt/hanpi-toolbox)。
2. 将仓库中的 `ComfyUI-HP` 文件夹复制到 `ComfyUI/custom_nodes/`。安装后应能在 `ComfyUI/custom_nodes/ComfyUI-HP/__init__.py` 找到入口文件。
3. 重启 ComfyUI。在节点菜单的 `image/pbr` 和 `image/material` 分类下查找对应节点，或搜索 `HP`。

## Unity 接入

工作流提交时，如果插件能确定工作流名，会把 API 格式写入本机 ComfyUI 用户目录的 `unity/workflows`。详见 [Unity 接入说明](UNITY_INTEGRATION.md)。
