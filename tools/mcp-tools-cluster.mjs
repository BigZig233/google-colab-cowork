/**
 * v3.0 Cluster MCP tools for Google Colab Cowork:
 *   - Self-hosted Control Hub deployment bundle & live status
 *   - 7B -> 700B+ LLM/LoRA VRAM & DiLoCo / Pipeline Parallelism planner
 *   - Elastic multi-account Colab GPU cluster provisioning, scaling, auto-heal & teardown
 *   - DiLoCo / LoRA multi-GPU runs & 700B+ Pipeline-Parallel Swarm runs
 *   - Large-scale Hyperparameter Sweeps (Grid / Random / TPE + ASHA early stopping)
 *   - Dual-mode RL Rollout & Learner runs (LLM GRPO/PPO/DPO & Simulation Gym/MuJoCo/Isaac)
 */

export const CLUSTER_TOOLS = [
  {
    name: "cowork_hub_deploy_bundle",
    description: "Generate turnkey deployment files (hub-start.sh, systemd unit, Dockerfile, docker-compose, Caddyfile HTTPS proxy, and CPU Sim-RL rollout launcher) for your self-hosted public-IP Control Hub server (tuned for 200GB RAM CPU).",
    inputSchema: {
      type: "object",
      properties: {
        output_dir: { type: "string", description: "Local directory where deployment files will be written (default ./hub-deploy)." },
        public_host: { type: "string", description: "Public IP or hostname of your self-hosted server." },
        port: { type: "number", description: "Hub listening port (default 8765)." },
        data_dir: { type: "string", description: "Server disk path for SQLite state, artifacts, and DiLoCo shards (default /data/colab-cowork-hub)." },
        relay_max_ram_gb: { type: "number", description: "RAM cap for 700B+ pipeline activation relay buffer (default 64 GB on a 200GB RAM host)." },
        token: { type: "string", description: "Optional explicit Bearer token; auto-generated securely if omitted." },
        tls_domain: { type: "string", description: "Optional domain for automatic HTTPS via Caddyfile." }
      }
    }
  },
  {
    name: "cowork_hub_status",
    description: "Query live self-hosted Control Hub status: online Colab/CPU workers, total online GPU VRAM, active DiLoCo/Pipeline/Sweep/RL runs, RAM relay utilization, and artifact count.",
    inputSchema: {
      type: "object",
      properties: {
        hub_url: { type: "string", description: "Override configured hubUrl." },
        hub_token: { type: "string", description: "Override configured hubToken." }
      }
    }
  },
  {
    name: "cowork_llm_plan",
    description: "Calculate exact VRAM breakdown, WAN bandwidth, minimum GPU counts, and recommended multi-GPU parallelism mode (diloco_lora / diloco_full / pipeline_shard with per-GPU heterogeneous layer split) for any LLM from 0.5B up to 700B+.",
    inputSchema: {
      type: "object",
      properties: {
        params_b: { type: "number", description: "Model parameter count in billions (e.g. 7, 70, 405, 700)." },
        method: { type: "string", enum: ["qlora", "lora", "full"], description: "Training method (default qlora)." },
        quantization: { type: "string", enum: ["nf4", "int4", "int8", "fp8", "bf16", "fp16", "fp32"], description: "Base weight quantization (default nf4 for qlora, bf16 otherwise)." },
        workers: { type: "array", items: { type: "object" }, description: "Optional worker inventory [{worker_id, gpu_name, vram_gb}] to compute exact heterogeneous stage splits." },
        num_layers: { type: "number", description: "Optional explicit transformer layer count." },
        hidden_size: { type: "number", description: "Optional explicit hidden dimension." },
        lora_rank: { type: "number", description: "LoRA rank r (default 32)." },
        seq_len: { type: "number", description: "Training sequence length (default 2048)." },
        micro_batch_size: { type: "number", description: "Micro-batch size per GPU (default 1)." },
        hub_ram_gb: { type: "number", description: "Self-hosted Hub RAM in GB (default 200)." }
      },
      required: ["params_b"]
    }
  },
  {
    name: "cowork_cluster_up",
    description: "Provision an elastic multi-account Google Colab GPU cluster connected outbound to your self-hosted Hub. Supports heterogeneous role pools (diloco, pipeline_stage, sweep, rl_rollout, rl_learner) with GPU priority sniping and expiring-CU-first routing.",
    inputSchema: {
      type: "object",
      properties: {
        name: { type: "string", description: "Cluster label." },
        roles: {
          type: "array",
          items: { type: "object" },
          description: "Role pool specs: [{role, run_id, count, gpu_priority, min_vram_gb, script, command, batch_size, max_iters}]."
        },
        hub_url: { type: "string" },
        hub_token: { type: "string" },
        strategy: { type: "string", enum: ["expiring_first", "highest_balance", "least_active"] },
        max_cu_budget: { type: "number" },
        allow_shared_account: { type: "boolean", description: "Allow multiple workers on the same account (default false)." },
        dry_run: { type: "boolean", description: "Preview snipe plan and cluster layout without starting sessions." }
      },
      required: ["roles"]
    }
  },
  {
    name: "cowork_cluster_status",
    description: "Inspect local cluster manifest reconciled against live self-hosted Hub worker heartbeats, showing online vs lost Colab nodes and auto-heal needs.",
    inputSchema: {
      type: "object",
      properties: {
        cluster_id: { type: "string", description: "Cluster ID; omit to list all known clusters." },
        hub_url: { type: "string" },
        hub_token: { type: "string" }
      }
    }
  },
  {
    name: "cowork_cluster_scale",
    description: "Auto-heal preempted/lost Colab workers by sniping replacement GPUs on healthy accounts, scale a role pool up/down, or cleanly tear down the entire cluster (action='down').",
    inputSchema: {
      type: "object",
      properties: {
        cluster_id: { type: "string", description: "Target cluster ID." },
        action: { type: "string", enum: ["autoheal", "scale", "down"], description: "Operation mode (default autoheal)." },
        role: { type: "string", description: "Optional role filter for scaling." },
        target_count: { type: "number", description: "New desired worker count when action='scale'." },
        hub_url: { type: "string" },
        hub_token: { type: "string" },
        dry_run: { type: "boolean" }
      },
      required: ["cluster_id"]
    }
  },
  {
    name: "cowork_diloco_create",
    description: "Create a multi-GPU LLM/LoRA DiLoCo (Distributed Low-Communication) training run on the self-hosted Hub with Nesterov outer optimizer, streaming shard aggregation, and optional INT8/FP16 delta compression.",
    inputSchema: {
      type: "object",
      properties: {
        run_id: { type: "string" },
        name: { type: "string" },
        mode: { type: "string", enum: ["diloco_lora", "diloco_full"] },
        model_name: { type: "string" },
        inner_steps: { type: "number", description: "Local SGD steps before syncing pseudo-gradient delta (default 100)." },
        quorum: { type: "number", description: "Workers per outer step in sync mode (default 2)." },
        outer_lr: { type: "number", description: "Outer Nesterov learning rate (default 0.7)." },
        outer_momentum: { type: "number", description: "Outer Nesterov momentum (default 0.9)." },
        async_mode: { type: "boolean", description: "Apply staleness-weighted updates immediately without waiting for slow workers." },
        compression: { type: "string", enum: ["float32", "fp16", "int8_quant"] },
        shards: { type: "array", items: { type: "string" }, description: "Parameter shard names (default ['lora_adapter'])." },
        lora_rank: { type: "number" },
        hub_url: { type: "string" },
        hub_token: { type: "string" }
      }
    }
  },
  {
    name: "cowork_pipeline_create",
    description: "Create a 700B+ ultra-large LLM Pipeline-Parallel (Swarm PP + QLoRA) sharded training run on the Hub, automatically partitioning transformer layers across heterogeneous Colab GPUs and coordinating activation relay through the 200GB RAM server.",
    inputSchema: {
      type: "object",
      properties: {
        run_id: { type: "string" },
        name: { type: "string" },
        model_name: { type: "string" },
        params_b: { type: "number", description: "Model size in billions (default 700)." },
        method: { type: "string", enum: ["qlora", "lora", "full"] },
        quantization: { type: "string", enum: ["nf4", "int8", "fp8", "bf16"] },
        num_layers: { type: "number" },
        hidden_size: { type: "number" },
        num_stages: { type: "number", description: "Number of stage slots if workers are not yet online." },
        stage_vram_gb: { type: "number", description: "Default VRAM per stage slot (default 80)." },
        workers: { type: "array", items: { type: "object" } },
        micro_batches: { type: "number", description: "Pipeline micro-batches per step (default 8)." },
        activation_dtype: { type: "string", enum: ["int8_quant", "fp16", "float32"] },
        lora_rank: { type: "number" },
        hub_url: { type: "string" },
        hub_token: { type: "string" }
      }
    }
  },
  {
    name: "cowork_sweep_create",
    description: "Create a large-scale distributed Hyperparameter Sweep on the Hub supporting Grid, Random, or zero-dependency TPE (Bayesian) search with ASHA early stopping and fault-tolerant lease reassignment.",
    inputSchema: {
      type: "object",
      properties: {
        sweep_id: { type: "string" },
        name: { type: "string" },
        strategy: { type: "string", enum: ["tpe", "random", "grid"] },
        search_space: { type: "object", description: "Parameter space definitions (lists or {type: uniform|log_uniform|int_range|choice, ...})." },
        metric_name: { type: "string", description: "Target metric name (default val_loss)." },
        goal: { type: "string", enum: ["minimize", "maximize"] },
        max_trials: { type: "number" },
        asha: { type: "object", description: "Optional ASHA early-pruning settings {enabled, min_rung, reduction_factor}." },
        lease_timeout_s: { type: "number" },
        hub_url: { type: "string" },
        hub_token: { type: "string" }
      },
      required: ["search_space"]
    }
  },
  {
    name: "cowork_sweep_status",
    description: "Query Hyperparameter Sweep progress, trial counts (running/completed/pruned/failed), best hyperparameters, and Top-K leaderboard.",
    inputSchema: {
      type: "object",
      properties: {
        sweep_id: { type: "string" },
        top_k: { type: "number", description: "Leaderboard size (default 10)." },
        hub_url: { type: "string" },
        hub_token: { type: "string" }
      },
      required: ["sweep_id"]
    }
  },
  {
    name: "cowork_rl_create",
    description: "Create a dual-mode distributed RL Rollout & Learner run on the Hub: supports LLM RL (GRPO / PPO / RLOO / Online DPO with verifiable reward scoring & group advantage) AND Simulation RL (Gymnasium / MuJoCo / Isaac with centralized replay buffer).",
    inputSchema: {
      type: "object",
      properties: {
        run_id: { type: "string" },
        name: { type: "string" },
        mode: { type: "string", enum: ["llm_rl", "sim_rl"] },
        algorithm: { type: "string", enum: ["grpo", "ppo", "rloo", "dpo", "sac", "td3", "impala"] },
        model_name: { type: "string" },
        env_name: { type: "string" },
        group_size: { type: "number", description: "Completions per prompt for GRPO/RLOO (default 8)." },
        max_policy_lag: { type: "number", description: "Max policy version lag before dropping stale on-policy trajectories (default 3)." },
        replay_capacity: { type: "number", description: "Max trajectory chunks retained in Hub buffer." },
        reward_spec: { type: "object", description: "Optional verifiable reward config {type: exact_or_boxed|numeric|regex_match}." },
        prompts: { type: "array", description: "Optional initial prompts or simulation task specs to enqueue immediately." },
        hub_url: { type: "string" },
        hub_token: { type: "string" }
      },
      required: ["mode"]
    }
  },
  {
    name: "cowork_rl_status",
    description: "Query RL run status: current policy version, pending/done rollout tasks, replay buffer occupancy, rolling mean reward, stale trajectory drops, and recent policy updates.",
    inputSchema: {
      type: "object",
      properties: {
        run_id: { type: "string" },
        hub_url: { type: "string" },
        hub_token: { type: "string" }
      },
      required: ["run_id"]
    }
  }
]

function appendHubArgs(cli, args) {
  if (args.hub_url) cli.push("--hub-url", String(args.hub_url))
  if (args.hub_token) cli.push("--hub-token", String(args.hub_token))
}

function stripHubKeys(args) {
  const out = { ...args }
  delete out.hub_url
  delete out.hub_token
  return out
}

export async function invokeClusterTool(name, args, runCowork) {
  if (name === "cowork_hub_deploy_bundle") {
    const cli = ["hub-deploy-bundle"]
    if (args.output_dir) cli.push("--output-dir", String(args.output_dir))
    if (args.public_host) cli.push("--public-host", String(args.public_host))
    if (args.port) cli.push("--port", String(args.port))
    if (args.data_dir) cli.push("--data-dir", String(args.data_dir))
    if (args.relay_max_ram_gb) cli.push("--relay-max-ram-gb", String(args.relay_max_ram_gb))
    if (args.token) cli.push("--token", String(args.token))
    if (args.tls_domain) cli.push("--tls-domain", String(args.tls_domain))
    cli.push("--json")
    return runCowork(cli, 60_000)
  }

  if (name === "cowork_hub_status") {
    const cli = ["hub-status"]
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 30_000)
  }

  if (name === "cowork_llm_plan") {
    const cli = ["llm-plan", "--params-b", String(args.params_b)]
    if (args.method) cli.push("--method", String(args.method))
    if (args.quantization) cli.push("--quantization", String(args.quantization))
    if (args.workers) cli.push("--workers-json", JSON.stringify(args.workers))
    if (args.num_layers) cli.push("--num-layers", String(args.num_layers))
    if (args.hidden_size) cli.push("--hidden-size", String(args.hidden_size))
    if (args.lora_rank) cli.push("--lora-rank", String(args.lora_rank))
    if (args.seq_len) cli.push("--seq-len", String(args.seq_len))
    if (args.micro_batch_size) cli.push("--micro-batch-size", String(args.micro_batch_size))
    if (args.hub_ram_gb) cli.push("--hub-ram-gb", String(args.hub_ram_gb))
    cli.push("--json")
    return runCowork(cli, 30_000)
  }

  if (name === "cowork_cluster_up") {
    const cli = ["cluster-up", "--roles-json", JSON.stringify(args.roles || [])]
    if (args.name) cli.push("--name", String(args.name))
    if (args.strategy) cli.push("--strategy", String(args.strategy))
    if (args.max_cu_budget) cli.push("--max-cu-budget", String(args.max_cu_budget))
    if (args.allow_shared_account) cli.push("--allow-shared-account")
    if (args.dry_run) cli.push("--dry-run")
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 600_000)
  }

  if (name === "cowork_cluster_status") {
    const cli = ["cluster-status"]
    if (args.cluster_id) cli.push(String(args.cluster_id))
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 45_000)
  }

  if (name === "cowork_cluster_scale") {
    const cli = ["cluster-scale", String(args.cluster_id)]
    if (args.action) cli.push("--action", String(args.action))
    if (args.role) cli.push("--role", String(args.role))
    if (args.target_count !== undefined) cli.push("--target-count", String(args.target_count))
    if (args.dry_run) cli.push("--dry-run")
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 600_000)
  }

  if (name === "cowork_diloco_create") {
    const cli = ["diloco-create", "--spec-json", JSON.stringify(stripHubKeys(args))]
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 30_000)
  }

  if (name === "cowork_pipeline_create") {
    const cli = ["pipeline-create", "--spec-json", JSON.stringify(stripHubKeys(args))]
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 30_000)
  }

  if (name === "cowork_sweep_create") {
    const cli = ["sweep-create", "--spec-json", JSON.stringify(stripHubKeys(args))]
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 30_000)
  }

  if (name === "cowork_sweep_status") {
    const cli = ["sweep-status", String(args.sweep_id)]
    if (args.top_k) cli.push("--top-k", String(args.top_k))
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 30_000)
  }

  if (name === "cowork_rl_create") {
    const cli = ["rl-create", "--spec-json", JSON.stringify(stripHubKeys(args))]
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 30_000)
  }

  if (name === "cowork_rl_status") {
    const cli = ["rl-status", String(args.run_id)]
    appendHubArgs(cli, args)
    cli.push("--json")
    return runCowork(cli, 30_000)
  }

  return null
}