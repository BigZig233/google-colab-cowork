---
name: colab-cluster-v3
description: Use when the user asks an AI agent to deploy the self-hosted Control Hub (public-IP CPU server with large RAM), plan or run multi-GPU LLM & LoRA training (from 7B DiLoCo up to 700B+ Pipeline Parallelism), launch large-scale hyperparameter sweeps (Grid/Random/TPE + ASHA early pruning), run dual-mode RL Rollouts & Learners (LLM GRPO/PPO/DPO or Simulation Gym/MuJoCo/Isaac), or provision and auto-heal an elastic multi-account Colab GPU cluster.
---

# 自建服务器 + 多账号 Colab 弹性训练集群（v3.0）

## 架构分工
- **自建公网服务器（无 GPU，大内存如 200GB RAM + 大硬盘）**：运行 `tools/cluster_hub.py serve`，提供：
  1. 节点心跳注册与掉卡租约回收；
  2. 高速流式 Artifact/Checkpoint/Shard 对象存储（支持 HTTP `Range` 续传与 SHA-256 校验，彻底脱离 Google Drive 并发限流）；
  3. **LLM/LoRA 多卡合训聚合器**（DiLoCo Nesterov 外优化器 + 700B+ Pipeline 分层协调与 64GB 内存激活中继缓冲）；
  4. **超参搜索调度器**（Grid / Random / 零依赖 TPE 贝叶斯采样 + ASHA 早停剪枝）；
  5. **双模 RL 经验池与策略注册中心**（LLM GRPO/PPO/DPO 与 仿真 Gym/MuJoCo/Isaac）；
  6. （可选）直接在自建服务器多核 CPU 上运行 `cluster_worker.py --role rl_rollout` 跑 CPU 仿真环境（MuJoCo/Gymnasium），把 Colab GPU 全部留给 Learner 或 GPU 仿真！
- **多账号 Colab GPU（弹性 Spot 算力池）**：所有 Colab 节点只需**主动出站 HTTPS** 连接自建 Hub，无需公网入站 IP；随时可被抢占、随时通过 `cowork_cluster_scale(action="autoheal")` 跨健康账号自动抢卡热替换。

---

## 标准操作流程

### 1. 一键部署自建 Control Hub
1. 调用 `cowork_hub_deploy_bundle` 生成 `hub-start.sh`、`colab-cowork-hub.service`、`Dockerfile.hub`、`docker-compose.hub.yml`、`Caddyfile`（自动 HTTPS）和 `cpu-sim-rollout-worker.sh`。
2. 在服务器上启动 Hub 后，调用 `cowork_config_update` 写入 `hubUrl` 和 `hubToken`，再用 `cowork_hub_status` 验证连通性。

### 2. LLM & LoRA 多卡合训（7B ~ 700B+）
1. **先做显存与拓扑评估**：调用 `cowork_llm_plan`（传入 `params_b`、`method`、`quantization`、`workers`）。
   - 单卡可放下（如 7B~32B QLoRA/LoRA）→ 自动推荐 **`diloco_lora` / `diloco_full`**，每 `H=50..500` 步同步一次伪梯度（开启 `compression: "int8_quant"` 节省 4 倍公网带宽）。
   - 单卡放不下（如 70B BF16 或 **700B+ NF4 QLoRA**）→ 自动推荐 **`pipeline_shard`**，按每张 Colab 卡的真实显存异构切分 Transformer 层范围（例如 126 层分给 8~10 张 A100-80GB/40GB），通过自建服务器 200GB 内存激活中继完成 1F1B 微批次前反向接力；某 Stage 掉卡时，补位卡自动 `claim_stage` 拉取该 Stage 最新 checkpoint 热恢复。
2. 调用 `cowork_diloco_create` 或 `cowork_pipeline_create` 创建任务，再用 `cowork_cluster_up` 拉起对应角色的 Colab 算力节点。

### 3. 大规模超参数实验（Grid / Random / TPE + ASHA 早停）
1. 调用 `cowork_sweep_create` 定义 `search_space`、`strategy: "tpe"`、`metric_name`、`goal` 与 `asha` 剪枝参数。
2. 训练脚本通过环境变量 `COWORK_TRIAL_PARAMS_JSON` 读取超参，每到验证步打印一行：
   `__COWORK_METRIC__ {"step": 100, "val_loss": 1.23}`
   Worker 会实时上报 Hub；若排名垫底触发 ASHA 早停，Worker 立即终止该 Trial 释放 GPU 并领取下一组超参，大幅节省 Colab CU。
3. 随时调用 `cowork_sweep_status` 查看进度与 Top-K 最优配置。

### 4. 强化学习 Rollout & Learner（LLM RL + 仿真 RL）
- **LLM RL（GRPO / PPO / RLOO / DPO）**：
  - `cowork_rl_create(mode="llm_rl", algorithm="grpo", group_size=8, prompts=[...], reward_spec={"type": "numeric"})`
  - 异构配卡：`cowork_cluster_up` 同时拉起多张 `L4/T4` 做 `rl_rollout`（vLLM/HF 采样）+ 1 张 `A100/H100` 做 `rl_learner`。
  - Hub 自动完成规则/数学可验证打分 + GRPO 组内优势归一化，并丢弃超出 `max_policy_lag` 的过时 on-policy 轨迹。
- **仿真 RL（Gymnasium / MuJoCo / Isaac）**：
  - `cowork_rl_create(mode="sim_rl", algorithm="ppo" 或 "sac", env_name="...")`
  - CPU 仿真可直接用 `cpu-sim-rollout-worker.sh` 跑在自建 200GB 内存服务器上，GPU 仿真与 Learner 跑在 Colab 上。

### 5. 掉卡自动补位与收尾核账
- 巡检健康度：`cowork_cluster_status(cluster_id=...)`
- 自动补位（带防抖动避开刚被抢占的账号）：`cowork_cluster_scale(cluster_id=..., action="autoheal")`
- 实验完成务必清场停机：`cowork_cluster_scale(cluster_id=..., action="down")`，避免 Colab GPU 空转扣 CU。
