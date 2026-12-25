---
name: colab-training-cowork
description: Use when the user asks an AI agent to run model training, inference, rendering, or Python scripts on Google Colab via the colab-cowork MCP server, check enabled Colab accounts and CU balances, or enforce auto-shutdown and post-run billing verification.
---

# Colab 算力调度与训练闭环（Google Colab Cowork MCP）

本 Skill 配套通用 **Google Colab Cowork MCP 服务器**（`colab-cowork`）使用，适用于任何支持 MCP 的 Agent（Codex、Claude Code、Cursor、Windsurf、Cline 等）。所有运行配置统一存储在用户缓存目录的 `runtime-config.json` 中（也可通过 `COLAB_COWORK_CONFIG` 指定）。

> [!WARNING]
> **Colab 临时磁盘红线（使用前必读）**
> Google Colab 实例的本地磁盘（包括 `/content`）是**临时存储**——实例超时、断开或停机后数据会**全部清空**，不可找回！
> **严禁**将模型权重、LoRA、Checkpoint 或最终产出只留在 Colab 机器内。

## 三段式持久化分工

1. **Google Drive 模型库（长期存放模型与大依赖）**：
   - 基础大模型、LoRA、VAE、Text Encoder、Checkpoint 统一存放在 Google Drive 模型库目录。
   - Colab 运行时通过 `mount_drive: true` 挂载到 `/content/drive`，训练脚本通过环境变量 `COLAB_DRIVE_MODEL_DIR` 读取模型，并在产出新权重时**立刻写回 Drive**。
2. **本地产出目录（保存最终成果与日志）**：
   - 最终成片、图片、音频、日志与报告必须在**停机前**通过 `download` 回传到本地目录（可通过 `cowork_local_outputs` 查看）。
3. **Colab 纯算力执行器（跑完必关机核账）**：
   - 执行前先调 `cowork_colab_usage` 查已启用账号的 CU 余额与活跃实例，优先挑余额充足且空闲的启用账号；**绝不擅自调用已停用账号**。
   - 按性价比选型：预处理优先 `CPU + high_mem`；常规推理/微调优先 `T4` 或 `L4`；显存刚需 >24 GB 时再选 `A100 / G4 / H100`。
   - 保持默认 `auto_stop`（不传 `keep: true`），并在跑完后汇报：**使用账号、本次消耗 CU、最新剩余余额、产物路径**。

## MCP 工具（`colab-cowork`）

1. `cowork_doctor` — 检查 Python、`google-colab-cli`、`keyring`、Drive OAuth / `rclone` 与本地配置就绪度。
2. `cowork_config_get` / `cowork_config_update` — 读取或更新非敏感运行配置（账号、Drive 目录、本地产出目录）。
3. `cowork_colab_usage` — 查询已启用 Colab 账号的实时 CU 余额、消耗速率与活跃实例。
4. `cowork_colab_run` — 执行训练/推理闭环（支持 `dry_run: true` 零成本预演，默认自动停机核账）。
5. `cowork_colab_stop` — 手动停止指定会话或 `--all` 全部实例。
6. `cowork_local_outputs` — 按五大分类保底查看本地产出目录中的最近文件。

## CLI 兜底调用（`tools/cowork.py`）

```bash
python -B tools/cowork.py doctor --json
python -B tools/cowork.py status --json
python -B tools/cowork.py run-job train.py --gpu T4 --mount-drive --download /content/out.mp4 --dry-run --json
python -B tools/cowork.py stop --account acc1 --all --json
```
