---
name: gpu-snipe-and-resume
description: Use when the user asks an AI agent to snipe a Colab GPU across multiple accounts with priority fallback, run long training jobs asynchronously with automatic checkpoint discovery and cross-account auto-resume relay, mount another Google account's Drive inside Colab, enforce CU/runtime/idle-GPU budget guards, or reap idle orphan sessions.
---

# 一键抢卡、异步断点续训与跨账号挂载 Drive（Google Colab Cowork MCP v2.1）

## 1. 一键抢卡（`cowork_gpu_snipe`）
- 传入 `gpu_priority`（如 `["H100", "A100", "L4"]`）与策略 `strategy: "expiring_first"`（默认优先消耗临期会员未自动续订账号的 CU）。
- 抢到后默认自动运行 `nvidia-smi` 核验实际 GPU 型号与 `min_vram_gb`；若 Colab 静默降级或显存不符，自动 `stop` 释放避免白扣 CU 并继续下一轮抢卡。
- 首次调度建议先传 `dry_run: true` 查看账号排序与尝试矩阵。

## 2. 跨账号挂载不同 Google 账号的 Drive
Google Colab 原生 `--mount-drive` 只能挂载当前算力账号自己的 MyDrive，本服务内置两种跨账号挂载方案：
1. **Shortcut 快捷方式模式（`cross_drive_mode: "shortcut"`，推荐 / `auto` 优先）**：
   - 先调用 `cowork_drive_share_library`（或在任务中自动触发）将存储账号的 Drive 模型库共享给算力账号（`writer` 可写回 checkpoint，`reader` 只读），并在算力账号 MyDrive 创建幂等 Shortcut。
   - 算力账号使用原生 `--mount-drive` 挂载后，`/content/drive/MyDrive/<shortcut_name>` 直接穿透到存储账号的 Google Drive，**原生速度且无需把存储账号 OAuth token 上传到 Colab 容器**。
2. **rclone FUSE 直挂模式（`cross_drive_mode: "rclone"`）**：
   - 当无法创建快捷方式或需直接挂载另一账号完整 Drive 时，自动生成临时 `rclone.conf` 上传到 Colab，在容器内 `rclone mount` 到 `/content/drive_<drive_account>`，退出时由 `trap` 自动卸载并删除凭证文件。

## 3. 异步长任务与跨账号自动续训接力（`cowork_job_submit`）
- 默认后台异步启动（脱离 MCP 单次超时限制），立刻返回 `jobId`，随后用：
  - `cowork_job_status` 查看当前账号、GPU、Drive 挂载方式、已接力次数与累计消耗 CU；
  - `cowork_job_logs` 拉取实时 stdout/stderr 尾部日志；
  - `cowork_job_cancel` 一键取消任务并立刻停机释放 GPU。
- **自动续训协议**：
  - 自动在持久化 Drive 上创建 `COLAB_CKPT_DIR`（默认 `<drive_model_dir>/_checkpoints/<job_id>`）；
  - 每次启动/接力前自动扫描最新断点（`checkpoint-* / *.safetensors / *.ckpt / *.pth / *.pt`），导出 `COLAB_RESUME_FROM`；若设置了 `resume_arg`（如 `--resume`），自动拼在脚本参数后；
  - 脚本正常结束（退出码 `0`）或写出 `COLAB_DONE_FILE` 即视为完成；中途断线、抢占或账号 CU 低于 `min_cu` 时，自动停机核账并切换下一个健康账号续训，直到完成或触达 `max_relays` / `max_cu_budget` / `max_runtime_min` / `idle_gpu_min`。
- **极速冷启动缓存**：默认 `enable_cache: true`，自动将 `HF_HOME / TORCH_HOME / PIP_CACHE_DIR` 指向 Drive `.cowork_cache/`，可选 `cache_archive: "venv.tar.zst"` 秒解压预装环境。

## 4. 看门狗巡检与长会话调试
- `cowork_reap_orphans`：定期巡检所有启用账号的未受控或 GPU 利用率 <= 5% 的孤儿实例（默认 `dry_run: true`，确认后传 `dry_run: false` 清场）。
- `cowork_colab_exec`：在 `keep: true` 的会话内直接执行 `nvidia-smi`、检查目录或热重启调试脚本。
