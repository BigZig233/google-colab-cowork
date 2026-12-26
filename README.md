# Google Colab Cowork MCP (v3.0.0)

**面向所有 AI Agent 的通用、零依赖 MCP 服务器与 CLI 工具集** — 整合多账号 Google Colab **一键抢卡**、**异步长任务与跨账号断点续训接力**、**Colab 跨账号挂载不同 Google Drive**、**Google Drive API v3 模型库管理**，以及 **会员到期检测与 Drive 跨账号自动续约迁移**。

适用于 **Codex、Claude Code、Cursor、Windsurf、Cline、Antigravity** 或任何支持 stdio Model Context Protocol (MCP) 的客户端。无前端代码、无特定宿主耦合、零第三方 npm/pip 强依赖（Colab 多账号需 `google-colab-cli` + `keyring`）。

---

## 核心能力（v3.0.0）

1. **通用 MCP Stdio 服务器（`tools/mcp-server.mjs`，37 个工具）**：
   - 兼容标准换行分隔 JSON-RPC 与 `Content-Length` 帧格式，Node.js >= 18 开箱即用。
2. **一键抢卡（`cowork_gpu_snipe`）+ 临期 CU 优先调度**：
   - 多账号 × GPU/TPU 优先级矩阵（如 `["H100", "A100", "L4", "T4"]`）；
   - 默认 `expiring_first` 策略：联动会员到期日，优先消耗即将到期且未自动续订账号的 CU；
   - 智能区分致命错误（未登录/无余额跳过账号）与瞬态缺卡（冷却重试）；
   - 开机后自动运行 `nvidia-smi` 校验真实 GPU 型号与显存，若静默降级立刻 `stop` 释放防烧费。
3. **异步长任务引擎 + 自动断点续训 & 跨账号接力（`cowork_job_submit / status / logs / cancel`）**：
   - 脱离 MCP 同步超时限制，后台独立运行并持续落盘状态与实时日志；
   - 自动在 Drive 创建 `COLAB_CKPT_DIR`，每次启动/接力自动发现最新 checkpoint 并注入 `COLAB_RESUME_FROM`（支持自动附加 `--resume` 等参数）；
   - 遇断线、抢占、超时或账号余额不足时，强制停机核账 → 自动换号抢卡 → 从最新断点无缝续训；
   - 内置 **CU 预算熔断（`max_cu_budget`）**、**时长熔断（`max_runtime_min`）**、**空闲 GPU 熔断（`idle_gpu_min`）** 与 **Drive 持久化 HF/Torch/Pip 缓存极速冷启动（`enable_cache` / `cache_archive`）**。
4. **Colab 跨账号挂载不同 Google 账号的 Drive（双模式）**：
   - Google Colab 原生 `--mount-drive` 仅允许挂载当前算力账号的 MyDrive；本服务提供两种无缝跨账号挂载方案：
     - **`shortcut` 模式（默认/推荐）**：自动通过 Drive API v3 将存储账号的模型库以 `writer`/`reader` 权限共享给算力账号，并在算力账号 MyDrive 创建幂等快捷方式（`cowork_drive_share_library`）。算力账号开启原生 `--mount-drive` 后，`/content/drive/MyDrive/<shortcut_name>` 直接读写存储账号云盘，零拷贝、原生 FUSE 速度、不上传存储账号 OAuth token。
     - **`rclone` 模式**：由存储账号 OAuth token 生成临时 `rclone.conf`，在 Colab 容器内 `rclone mount` 到 `/content/drive_<drive_account>`，任务退出时 `trap` 自动卸载并销毁临时凭证。
5. **Drive 续约迁移（`cowork_drive_renewal_check` / `cowork_drive_migrate`）**：
   - 三层会员过期时间获取（Gmail 订阅/取消邮件自动解析 + 账号配置覆盖 + Drive 实时配额）；
   - 默认 `dry_run: true`，服务端零本地流量跨账号复制（临时共享 → 目标 `files.copy` → 大小/MD5 校验 → 撤销共享 → 校验通过才清理源），失败自动回退流式下载+续传，迁移完成后自动切换默认 `driveAccount`。
6. **运维保障与交互工具**：
   - `cowork_reap_orphans`：巡检所有启用账号未受控或 GPU 空闲的孤儿会话并一键清场；
   - `cowork_colab_exec`：在保持的 Colab 会话内直接执行调试/监控命令；
   - `cowork_drive_auth_start` / `cowork_drive_auth_complete`：对话内 2 步完成 OAuth2 授权；
   - `cowork_webhook_test` & 自动通知：支持飞书、钉钉、企业微信、Telegram、通用 Webhook。

---

## 项目结构

```text
google-colab-cowork/
├── package.json                           # 零依赖 Node 入口与测试脚本
├── tools/
│   ├── mcp-server.mjs                     # 通用 MCP stdio 服务器入口（37 个工具）
│   ├── mcp-tools-extended.mjs             # v3.0 扩展工具定义与分发（抢卡/续训/跨账号挂载等）
│   ├── cowork.py                          # 核心 CLI 入口与配置管理
│   ├── orchestrator.py                    # 抢卡/异步任务/续训接力/跨账号挂载/缓存/孤儿清理/Webhook 引擎
│   ├── drive_api.py                       # Google Drive v3 & Gmail OAuth2 客户端 + 共享快捷方式 + 续约迁移
│   └── colabx.py                          # 多账号 google-colab-cli 凭证切换包装器
├── skills/
│   ├── colab-training-cowork/SKILL.md     # Agent 技能：Colab 训练闭环
│   ├── drive-model-library/SKILL.md       # Agent 技能：Drive 模型库管理
│   ├── drive-renewal-migration/SKILL.md   # Agent 技能：Drive 会员到期续约迁移
│   └── gpu-snipe-and-resume/SKILL.md      # Agent 技能：一键抢卡、异步续训与跨账号挂载
└── tests/
    ├── test_cowork_and_renewal.py         # Python 单元测试（邮件解析/续约/跨账号迁移/CLI）
    ├── test_orchestrator_and_cross_drive.py # Python 单元测试（抢卡/验卡/跨账号挂载/续训接力/孤儿清理）
    └── mcp-server.test.mjs                # MCP 25 工具协议与全链路集成测试
```

---

## 快速接入任意 AI Agent（MCP 配置）

```json
{
  "mcpServers": {
    "colab-cowork": {
      "command": "node",
      "args": ["/absolute/path/to/google-colab-cowork/tools/mcp-server.mjs"]
    }
  }
}
```

> 可选环境变量：`COLAB_COWORK_CONFIG`（自定义 `runtime-config.json` 路径）、`COLAB_COWORK_PYTHON`（指定 Python 路径）、`COLAB_COWORK_JOBS_DIR`（自定义异步任务与日志目录）。

---

## MCP 工具清单（共 37 个）

| 分类 | 工具名 | 功能说明 |
| :--- | :--- | :--- |
| **基础与配置** | `cowork_doctor` | 检查 Python、`colab`、`keyring`、Drive OAuth、`rclone` 与本地目录就绪状态 |
| | `cowork_config_get` / `cowork_config_update` | 读取 / 合并更新非敏感 `runtime-config.json`（含 `webhooks`、`accountStrategy`） |
| | `cowork_account_set_membership` | 设置账号会员过期日期、套餐、自动续订、邮箱、Drive 文件夹或 `rclone` remote |
| | `cowork_local_outputs` | 扫描本地产出目录，按 video/audio/image/record/document 五类保底返回最近产出 |
| **算力与一键抢卡** | `cowork_colab_usage` | 查询已启用 Colab 账号的 CU 余额、费率与活跃实例 |
| | `cowork_gpu_snipe` | **一键多账号/多卡型优先级抢卡**（临期 CU 优先 + 跨账号 Drive 挂载 + `nvidia-smi` 验卡） |
| | `cowork_colab_run` | 同步执行单次训练/推理脚本并自动停机核账 |
| | `cowork_colab_exec` | 在已保持的 Colab 会话内直接执行调试/监控命令 |
| | `cowork_colab_stop` | 停止指定或全部 Colab 会话并核对余额 |
| | `cowork_reap_orphans` | 巡检并停止未受控/空闲 GPU 孤儿会话（默认 `dry_run: true`） |
| **异步长任务与续训** | `cowork_job_submit` | **提交异步/同步长训练任务**（抢卡 + 跨账号 Drive + 缓存预热 + 自动断点续训接力 + 预算熔断） |
| | `cowork_job_status` | 查询单个任务完整状态或列出最近任务 |
| | `cowork_job_logs` | 查看异步任务实时 stdout/stderr 尾部日志 |
| | `cowork_job_cancel` | 取消任务并立即停止其 Colab 会话止损 |
| **Drive 模型库与跨账号** | `cowork_drive_quota` / `cowork_drive_list` / `cowork_drive_init` / `cowork_drive_upload` | Drive v3 配额查询、目录列举、模型库子目录初始化、大文件断点续传上传 |
| | `cowork_drive_share_library` | **零拷贝共享模型库 & 跨账号原生挂载**：共享文件夹并自动在各算力账号 MyDrive 创建快捷方式 |
| | `cowork_drive_auth_start` / `cowork_drive_auth_complete` | 对话内非阻塞 2 步完成 Google Drive/Gmail OAuth2 授权 |
| **Drive 续约迁移** | `cowork_drive_renewal_check` | 综合 Gmail 账单邮件、账号配置与 Drive 配额检查会员过期时间并推荐迁移目标 |
| | `cowork_drive_migrate` | 将临期/过期账号的 Drive 存储安全移动/复制到未过期账号（默认 `dry_run: true`） |
| **通知告警** | `cowork_webhook_test` | 测试飞书/钉钉/企业微信/Telegram/通用 Webhook 连通性 |

---

---

## v3.0 弹性多卡训练集群（自建公网 Hub + 多账号 Colab GPU）

面向拥有**自建公网 CPU 服务器（如 200GB 内存、无 GPU）+ 多个 Google Colab 账号**的用户，v3.0 在 `tools/cluster_hub.py`、`tools/cluster_worker.py`、`tools/cluster_manager.py` 与 `tools/mcp-tools-cluster.mjs` 中提供完整集群引擎（新增 **12 个集群 MCP 工具**，总计 **37 个通用 MCP 工具**）：

### 核心能力
1. **自建公网 Control Hub（零强制依赖，一键部署）**：
   - Python 标准库多线程 HTTP + SQLite WAL + 流式对象存储（支持 HTTP `Range` 续传与 SHA-256 校验），可选安装 `numpy` 自动加速张量聚合。
   - `cowork_hub_deploy_bundle` 一键生成 `hub-start.sh`、`systemd` 服务、`Dockerfile.hub`、`docker-compose.hub.yml`、`Caddyfile`（自动 HTTPS）以及自建服务器 CPU 仿真 Worker 脚本。
2. **多卡 LLM & LoRA 合训（支持 7B 一直到 700B+）**：
   - `cowork_llm_plan`：精确评估显存、公网带宽、最少 GPU 张数，自动区分单卡可容纳的 **DiLoCo (`diloco_lora` / `diloco_full`)** 与超大模型的 **Pipeline 并行 (`pipeline_shard`)**。
   - **DiLoCo + Nesterov 外优化器**：支持多卡本地跑 `H` 步后同步伪梯度、流式分片聚合、`int8_quant / fp16` 带宽压缩、异步过期衰减与容错。
   - **700B+ Pipeline 并行（Swarm PP + QLoRA）**：按每张 Colab 卡实测 VRAM 异构分配 Transformer 层范围，利用自建服务器 200GB 内存构建有界 RAM 激活/梯度中继（长轮询直通 NAT），某 Stage 被抢占时补位卡自动接管对应层段与断点。
3. **大规模超参数实验（Grid / Random / TPE + ASHA 早停）**：
   - 零依赖纯 Python TPE（贝叶斯）采样 + ASHA 指数阶梯早停剪枝；Worker 实时解析 `__COWORK_METRIC__` 行并立即终止劣质 Trial 节省 CU；掉卡租约超时自动重派。
4. **双模强化学习 Rollout & Learner（LLM RL + 仿真 RL）**：
   - **LLM RL（GRPO / PPO / RLOO / Online DPO）**：支持多张 L4/T4 并发 Rollout + A100/H100 异步 Learner，Hub 内置数学/正则可验证打分、GRPO 组内优势归一化与 `max_policy_lag` 过时轨迹丢弃。
   - **仿真 RL（Gymnasium / MuJoCo / Isaac）**：支持 on-policy 消费与 off-policy 随机经验回放；CPU 仿真可直接跑在 200GB 内存自建服务器上，GPU 留给 Learner。
5. **弹性算力池与掉卡自动补位（Auto-Heal）**：
   - `cowork_cluster_up` / `cowork_cluster_status` / `cowork_cluster_scale`（支持 `autoheal` 防抖动跨健康账号补位、`scale` 扩缩容、`down` 一键停机核账）。

### v3.0 新增 MCP 工具一览（12 个）

| 分类 | 工具名 | 用途 |
| :--- | :--- | :--- |
| **自建 Hub** | `cowork_hub_deploy_bundle` | 生成公网服务器 systemd / Docker / Caddyfile / 启动脚本部署包 |
| | `cowork_hub_status` | 查看自建 Hub 在线节点、总显存、活跃任务与 RAM 激活中继状态 |
| **集群编排** | `cowork_llm_plan` | 评估 7B~700B+ LLM/LoRA 显存、带宽及 DiLoCo / Pipeline 异构分层方案 |
| | `cowork_cluster_up` | 跨多账号一键拉起异构角色 Colab 集群并出站接入自建 Hub |
| | `cowork_cluster_status` | 核对本地集群清单与 Hub 实时节点心跳及掉卡补位需求 |
| | `cowork_cluster_scale` | 执行掉卡自动补位 (`autoheal`)、扩缩容 (`scale`) 或一键清场停机 (`down`) |
| **LLM & LoRA** | `cowork_diloco_create` | 创建 DiLoCo / LoRA 多卡稀疏同步合训任务（支持 INT8/FP16 压缩） |
| | `cowork_pipeline_create` | 创建 700B+ Pipeline 并行分层训练任务与内存激活中继 |
| **超参搜索** | `cowork_sweep_create` | 创建大规模超参搜索（Grid / Random / TPE + ASHA 早停） |
| | `cowork_sweep_status` | 查看超参实验进度、剪枝统计与 Top-K 排行榜 |
| **强化学习** | `cowork_rl_create` | 创建双模 RL 任务（`llm_rl` GRPO/PPO/DPO 或 `sim_rl` Gym/MuJoCo/Isaac） |
| | `cowork_rl_status` | 查看 RL 策略版本、滚动奖励、Rollout 进度与经验池水位 |

---

## 运行测试

```bash
npm test
```
