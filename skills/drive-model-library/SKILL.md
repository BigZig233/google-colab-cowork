---
name: drive-model-library
description: Use when the user asks an AI agent to organize, upload, list, initialize, inspect quota, or mount models, LoRAs, checkpoints, VAEs, or large weights in Google Drive via the colab-cowork MCP server.
---

# Google Drive 模型库存储与同步（Google Colab Cowork MCP）

本 Skill 配套通用 **Google Colab Cowork MCP 服务器**（`colab-cowork`）使用，基于原生 **Google Drive API v3**（支持大文件断点续传，不依赖任何特定宿主客户端；并可选回退 `rclone` / `gdrive`），管理多账号的 Google Drive 模型库。

## 推荐目录结构

默认子目录（可在 `driveSubfolders` 自定义）：
- `diffusion_models/` — 主扩散模型 / DiT / UNet 权重
- `text_encoders/` — CLIP / T5 / Qwen 等文本编码器
- `loras/` — 训练好的 LoRA 与微调权重
- `vae/` — VAE 解码器权重
- `checkpoints/` — 完整 Checkpoint 或断点存档

## MCP 工具（`colab-cowork`）

1. `cowork_drive_quota` — 查询一个或全部已启用 Google 账号的总空间、已用空间、回收站与剩余可用字节。
2. `cowork_drive_list` — 列出指定账号与目录（或模型库子目录）的文件清单。
3. `cowork_drive_init` — 在目标 Drive 文件夹内一键创建缺失的标准子目录。
4. `cowork_drive_upload` — 使用原生 Drive API v3 resumable upload 上传任意大小的模型权重（支持自动回退 `gdrive` / `rclone`）。

## CLI 授权与兜底命令

首次使用原生 Drive API v3 时，先执行一次交互式 OAuth2 授权（同时支持 Gmail 只读以自动识别会员到期时间）：

```bash
python -B tools/cowork.py drive-auth acc1
python -B tools/cowork.py drive-quota --json
python -B tools/cowork.py drive-init --account acc1 --json
python -B tools/cowork.py drive-list --account acc1 --subfolder loras --json
python -B tools/cowork.py drive-upload ./my_lora.safetensors --account acc1 --subfolder loras --json
```
