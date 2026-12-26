#!/usr/bin/env python3
"""Local Cluster Control Plane & Self-Hosted Hub Deployment Helper (v3.0).

Coordinates multi-account Google Colab GPU worker pools against a user's
self-hosted Control Hub (public IP, 200GB RAM CPU server):
  - One-command Hub deployment bundle generator (systemd / Docker / Caddyfile / shell)
  - Elastic multi-role cluster provisioning (`cluster_up`), scaling (`cluster_scale`),
    preemption auto-healing (`cluster_autoheal`), and clean teardown (`cluster_down`)
  - High-level clients for LLM 700B+ Planner, DiLoCo/LoRA, Pipeline Parallelism,
    Hyperparameter Sweeps (TPE + ASHA), and Dual-Mode RL (LLM GRPO/PPO + Sim RL)
"""

import json
import os
import secrets
import shlex
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cluster_hub
import cluster_worker
import orchestrator


def clusters_dir(cfg: Optional[Dict[str, Any]] = None) -> Path:
    env_dir = os.environ.get("COLAB_COWORK_CLUSTERS_DIR")
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
    elif cfg and cfg.get("clustersDir"):
        p = Path(str(cfg["clustersDir"])).expanduser().resolve()
    else:
        p = orchestrator.user_cache_dir() / "clusters"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cluster_state_path(cluster_id: str, cfg: Optional[Dict[str, Any]] = None) -> Path:
    return clusters_dir(cfg) / f"{cluster_id}.json"


def save_cluster_state(state: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> Path:
    p = cluster_state_path(state["clusterId"], cfg)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def load_cluster_state(cluster_id: str, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    p = cluster_state_path(cluster_id, cfg)
    if not p.is_file():
        raise FileNotFoundError(f"Cluster not found: {cluster_id}")
    return json.loads(p.read_text(encoding="utf-8"))


def list_clusters(cfg: Optional[Dict[str, Any]] = None, limit: int = 20) -> List[Dict[str, Any]]:
    d = clusters_dir(cfg)
    items: List[Dict[str, Any]] = []
    for p in sorted(d.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            items.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
        if len(items) >= limit:
            break
    return items


def resolve_hub_connection(
    cfg: Dict[str, Any],
    hub_url: Optional[str] = None,
    hub_token: Optional[str] = None,
) -> Tuple[str, str]:
    url = str(hub_url or os.environ.get("COLAB_HUB_URL") or cfg.get("hubUrl") or "").strip().rstrip("/")
    tok = str(hub_token or os.environ.get("COLAB_HUB_TOKEN") or cfg.get("hubToken") or "").strip()
    if not url:
        raise ValueError(
            "未配置自建 Control Hub 地址。请通过 cowork_config_update 设置 hubUrl / hubToken，"
            "或在参数中传入 hub_url / hub_token（也可先调用 cowork_hub_deploy_bundle 生成服务器一键部署包）。"
        )
    return url, tok


def make_hub_client(
    cfg: Dict[str, Any],
    hub_url: Optional[str] = None,
    hub_token: Optional[str] = None,
    timeout: float = 60.0,
) -> cluster_worker.HubWorkerClient:
    url, tok = resolve_hub_connection(cfg, hub_url=hub_url, hub_token=hub_token)
    return cluster_worker.HubWorkerClient(url, token=tok, timeout=timeout)


# ---------------------------------------------------------------------------
# 1. Self-Hosted Server Deployment Bundle Generator (Public IP, 200GB RAM CPU)
# ---------------------------------------------------------------------------

def generate_hub_deploy_bundle(
    output_dir: Path,
    *,
    public_host: str = "your-server-ip-or-domain",
    port: int = 8765,
    data_dir: str = "/data/colab-cowork-hub",
    relay_max_ram_gb: float = 64.0,
    auth_token: Optional[str] = None,
    enable_tls_domain: str = "",
) -> Dict[str, Any]:
    """Generate turnkey systemd, Docker Compose, Caddyfile (HTTPS), and start scripts."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    token = (auth_token or "").strip() or secrets.token_urlsafe(32)
    scheme = "https" if enable_tls_domain else "http"
    public_url = f"https://{enable_tls_domain}" if enable_tls_domain else f"http://{public_host}:{port}"

    start_sh = f"""#!/usr/bin/env bash
set -euo pipefail
export COLAB_HUB_TOKEN="{token}"
mkdir -p "{data_dir}"
# Recommended on a 200GB RAM CPU server: reserve {relay_max_ram_gb:g}GB for 700B+ pipeline activation relay
exec python3 -B tools/cluster_hub.py serve \\
  --host 0.0.0.0 \\
  --port {int(port)} \\
  --data-dir "{data_dir}" \\
  --token "$COLAB_HUB_TOKEN" \\
  --relay-max-ram-gb {relay_max_ram_gb:g}
"""

    systemd_unit = f"""[Unit]
Description=Google Colab Cowork Self-Hosted Control Hub v3.0
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/google-colab-cowork
Environment="COLAB_HUB_TOKEN={token}"
Environment="PYTHONUNBUFFERED=1"
ExecStart=/usr/bin/python3 -B /opt/google-colab-cowork/tools/cluster_hub.py serve --host 0.0.0.0 --port {int(port)} --data-dir {data_dir} --relay-max-ram-gb {relay_max_ram_gb:g}
Restart=always
RestartSec=3
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
"""

    dockerfile = """FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy
COPY tools/cluster_hub.py tools/cluster_worker.py /app/tools/
EXPOSE 8765
ENTRYPOINT ["python3", "-B", "/app/tools/cluster_hub.py", "serve"]
"""

    compose_yml = f"""services:
  colab-cowork-hub:
    build:
      context: .
      dockerfile: Dockerfile.hub
    container_name: colab-cowork-hub
    restart: unless-stopped
    ports:
      - "{int(port)}:{int(port)}"
    environment:
      COLAB_HUB_TOKEN: "{token}"
    volumes:
      - "{data_dir}:/data/hub"
    command:
      - "--host=0.0.0.0"
      - "--port={int(port)}"
      - "--data-dir=/data/hub"
      - "--relay-max-ram-gb={relay_max_ram_gb:g}"
"""

    caddy_host = enable_tls_domain or f":{int(port)}"
    caddyfile = f"""{caddy_host} {{
    reverse_proxy 127.0.0.1:{int(port)} {{
        flush_interval -1
        transport http {{
            read_timeout 10m
            write_timeout 10m
        }}
    }}
}}
"""

    cpu_sim_worker_sh = f"""#!/usr/bin/env bash
# Optional: Run CPU-bound Simulation RL Rollouts (Gymnasium / MuJoCo) directly on your 200GB RAM CPU server!
set -euo pipefail
RUN_ID="${{1:?Usage: $0 <rl_run_id> <sim_rollout_script.py>}}"
SCRIPT="${{2:?Usage: $0 <rl_run_id> <sim_rollout_script.py>}}"
exec python3 -B tools/cluster_worker.py \\
  --hub-url "{public_url}" \\
  --token "{token}" \\
  --role rl_rollout \\
  --run-id "$RUN_ID" \\
  --script "$SCRIPT"
"""

    files = {
        "hub-start.sh": start_sh,
        "colab-cowork-hub.service": systemd_unit,
        "Dockerfile.hub": dockerfile,
        "docker-compose.hub.yml": compose_yml,
        "Caddyfile": caddyfile,
        "cpu-sim-rollout-worker.sh": cpu_sim_worker_sh,
    }
    written: List[str] = []
    for name, content in files.items():
        fp = out / name
        fp.write_text(content, encoding="utf-8")
        written.append(str(fp))

    return {
        "ok": True,
        "outputDir": str(out),
        "files": written,
        "hubUrl": public_url,
        "scheme": scheme,
        "port": int(port),
        "relayMaxRamGb": relay_max_ram_gb,
        "tokenRedacted": f"{token[:6]}...{token[-4:]}" if len(token) > 12 else "***",
        "nextSteps": [
            f"1. 将仓库中的 tools/cluster_hub.py、tools/cluster_worker.py 和 {out} 里的配置上传到你的公网服务器（200GB 内存）",
            "2. 在服务器上运行 `bash hub-start.sh` 或 `docker compose -f docker-compose.hub.yml up -d`（如绑定域名建议前挂 Caddyfile 自动签发 HTTPS 证书）",
            f"3. 在本地运行 cowork_config_update 配置 hubUrl='{public_url}' 与对应的 hubToken（完整 token 已写入 {out / 'hub-start.sh'}）",
        ],
    }

# ---------------------------------------------------------------------------
# 2. Elastic Multi-Account Colab Cluster Provisioner & Auto-Healer
# ---------------------------------------------------------------------------

def _build_colab_worker_bootstrap(
    *,
    hub_url: str,
    hub_token: str,
    worker_id: str,
    account: str,
    role: str,
    run_id: str,
    remote_worker_py: str,
    remote_script: str = "",
    command: str = "",
    stage_id: Optional[int] = None,
    batch_size: int = 8,
    max_iters: int = 1000,
) -> str:
    args = [
        "python3", "-u", "-B", remote_worker_py,
        "--hub-url", hub_url,
        "--token", hub_token,
        "--worker-id", worker_id,
        "--account", account,
        "--role", role,
        "--run-id", run_id,
        "--batch-size", str(batch_size),
        "--max-iters", str(max_iters),
    ]
    if remote_script:
        args.extend(["--script", remote_script])
    if command:
        args.extend(["--command", command])
    if stage_id is not None:
        args.extend(["--stage-id", str(stage_id)])
    cmd_str = " ".join(shlex.quote(a) for a in args)
    # Launch detached inside Colab container so colabx exec returns cleanly while worker keeps running
    log_path = f"/content/cowork_{worker_id}.log"
    return (
        f"nohup {cmd_str} > {shlex.quote(log_path)} 2>&1 < /dev/null & "
        f"WPID=$!; sleep 1; echo WORKER_STARTED pid=$WPID log={log_path}"
    )


def _provision_single_worker(
    cfg: Dict[str, Any],
    *,
    cluster_id: str,
    role_spec: Dict[str, Any],
    slot_index: int,
    hub_url: str,
    hub_token: str,
    exclude_accounts: Optional[Sequence[str]] = None,
    strategy: str = "expiring_first",
    dry_run: bool = False,
    runner: Optional[Callable[[List[str], int], Tuple[int, str, str]]] = None,
) -> Dict[str, Any]:
    role = str(role_spec.get("role") or "sweep")
    run_id = str(role_spec.get("run_id") or role_spec.get("runId") or "")
    gpu_priority = list(role_spec.get("gpu_priority") or role_spec.get("gpuPriority") or ["A100", "L4", "T4"])
    min_vram_gb = float(role_spec.get("min_vram_gb") or role_spec.get("minVramGb") or 0.0)
    worker_id = f"{cluster_id}-{role}-{slot_index}-{secrets.token_hex(2)}"

    snipe_res = orchestrator.snipe_gpu(
        cfg,
        gpu_priority=gpu_priority,
        min_vram_gb=min_vram_gb,
        strategy=strategy,
        excluded_accounts=list(exclude_accounts or []),
        max_wait_seconds=int(role_spec.get("snipe_wait_s") or 180),
        poll_interval=int(role_spec.get("snipe_poll_s") or 10),
        verify_gpu=bool(role_spec.get("verify_gpu", True)),
        dry_run=dry_run,
        runner=runner,
    )
    if dry_run:
        return {
            "workerId": worker_id,
            "role": role,
            "runId": run_id,
            "slot": slot_index,
            "status": "dry_run",
            "snipePlan": snipe_res,
        }
    if not snipe_res.get("ok"):
        return {
            "workerId": worker_id,
            "role": role,
            "runId": run_id,
            "slot": slot_index,
            "status": "failed_snipe",
            "error": snipe_res.get("error") or "GPU snipe failed",
            "snipeResult": snipe_res,
        }

    account = snipe_res["account"]
    gpu_info = snipe_res.get("verifiedGpu") or {}
    run_fn = runner or orchestrator._default_runner
    local_worker_py = Path(__file__).resolve().parent / "cluster_worker.py"
    remote_worker_py = "/content/cluster_worker.py"
    rc_up, out_up, err_up = run_fn(
        orchestrator._default_colabx_cmd(cfg, "run", account, "upload", str(local_worker_py), remote_worker_py),
        120,
    )
    if rc_up != 0:
        return {
            "workerId": worker_id,
            "account": account,
            "role": role,
            "runId": run_id,
            "slot": slot_index,
            "status": "failed_upload",
            "error": f"Failed uploading cluster_worker.py: {err_up or out_up}",
        }

    remote_script = ""
    local_script = str(role_spec.get("script") or "").strip()
    if local_script:
        sp = Path(local_script).expanduser().resolve()
        if sp.is_file():
            remote_script = f"/content/{sp.name}"
            run_fn(orchestrator._default_colabx_cmd(cfg, "run", account, "upload", str(sp), remote_script), 180)
        else:
            remote_script = local_script

    stage_id = role_spec.get("stage_id")
    if role == "pipeline_stage" and stage_id is None:
        stage_id = slot_index

    boot_cmd = _build_colab_worker_bootstrap(
        hub_url=hub_url,
        hub_token=hub_token,
        worker_id=worker_id,
        account=account,
        role=role,
        run_id=run_id,
        remote_worker_py=remote_worker_py,
        remote_script=remote_script,
        command=str(role_spec.get("command") or ""),
        stage_id=stage_id,
        batch_size=int(role_spec.get("batch_size") or 8),
        max_iters=int(role_spec.get("max_iters") or 1000),
    )
    rc_boot, out_boot, err_boot = run_fn(
        orchestrator._default_colabx_cmd(cfg, "run", account, "exec", boot_cmd),
        120,
    )
    if rc_boot != 0:
        return {
            "workerId": worker_id,
            "account": account,
            "role": role,
            "runId": run_id,
            "slot": slot_index,
            "status": "failed_boot",
            "error": f"Failed booting worker: {err_boot or out_boot}",
        }

    return {
        "workerId": worker_id,
        "account": account,
        "role": role,
        "runId": run_id,
        "slot": slot_index,
        "stageId": stage_id,
        "gpuName": gpu_info.get("name") or snipe_res.get("gpu"),
        "vramGb": gpu_info.get("vramGb") or 0.0,
        "status": "launched",
        "bootOutput": (out_boot or "").strip()[:300],
        "launchedAt": orchestrator._utc_now_iso(),
    }


def cluster_up(
    cfg: Dict[str, Any],
    *,
    name: str = "",
    roles: Sequence[Dict[str, Any]],
    hub_url: Optional[str] = None,
    hub_token: Optional[str] = None,
    strategy: str = "expiring_first",
    max_cu_budget: float = 0.0,
    allow_shared_account: bool = False,
    dry_run: bool = False,
    runner: Optional[Callable[[List[str], int], Tuple[int, str, str]]] = None,
) -> Dict[str, Any]:
    """Provision an elastic multi-account Colab GPU cluster connected to the self-hosted Hub."""
    url, tok = resolve_hub_connection(cfg, hub_url=hub_url, hub_token=hub_token)
    if not roles:
        raise ValueError("roles must be a non-empty list of role specs, e.g. [{role, run_id, count, gpu_priority}]")

    cluster_id = f"cls-{secrets.token_hex(4)}"
    normalized_roles: List[Dict[str, Any]] = []
    for r in roles:
        cnt = max(1, int(r.get("count") or 1))
        nr = dict(r)
        nr["count"] = cnt
        nr["role"] = str(r.get("role") or "sweep")
        nr["run_id"] = str(r.get("run_id") or r.get("runId") or "")
        normalized_roles.append(nr)

    used_accounts: List[str] = []
    workers_out: List[Dict[str, Any]] = []
    for rspec in normalized_roles:
        for slot in range(rspec["count"]):
            w = _provision_single_worker(
                cfg,
                cluster_id=cluster_id,
                role_spec=rspec,
                slot_index=slot,
                hub_url=url,
                hub_token=tok,
                exclude_accounts=[] if allow_shared_account else used_accounts,
                strategy=strategy,
                dry_run=dry_run,
                runner=runner,
            )
            workers_out.append(w)
            if w.get("account") and not allow_shared_account:
                used_accounts.append(str(w["account"]))

    launched_cnt = sum(1 for w in workers_out if w["status"] == "launched")
    state = {
        "clusterId": cluster_id,
        "name": name or cluster_id,
        "hubUrl": url,
        "strategy": strategy,
        "maxCuBudget": float(max_cu_budget or 0.0),
        "allowSharedAccount": bool(allow_shared_account),
        "roles": normalized_roles,
        "workers": workers_out,
        "status": "dry_run" if dry_run else ("active" if launched_cnt > 0 else "degraded"),
        "createdAt": orchestrator._utc_now_iso(),
        "updatedAt": orchestrator._utc_now_iso(),
    }
    if not dry_run:
        save_cluster_state(state, cfg)
    return {"ok": True, "dryRun": dry_run, "cluster": state}


def cluster_status(
    cfg: Dict[str, Any],
    cluster_id: Optional[str] = None,
    *,
    hub_url: Optional[str] = None,
    hub_token: Optional[str] = None,
) -> Dict[str, Any]:
    if not cluster_id:
        return {"ok": True, "clusters": list_clusters(cfg)}
    state = load_cluster_state(cluster_id, cfg)
    live_workers: Dict[str, Dict[str, Any]] = {}
    hub_error: Optional[str] = None
    try:
        client = make_hub_client(cfg, hub_url=hub_url or state.get("hubUrl"), hub_token=hub_token)
        resp = client.request_json("GET", "/api/v1/workers")
        for w in resp.get("workers") or []:
            live_workers[w["workerId"]] = w
    except Exception as e:
        hub_error = str(e)

    # Reconcile desired vs live counts per role
    role_health: List[Dict[str, Any]] = []
    for rspec in state.get("roles") or []:
        role = rspec["role"]
        run_id = rspec.get("run_id", "")
        desired = int(rspec.get("count") or 0)
        matching = [
            w for w in state.get("workers") or []
            if w.get("role") == role and w.get("runId", "") == run_id and w.get("status") == "launched"
        ]
        online = 0
        lost = []
        for w in matching:
            lw = live_workers.get(w["workerId"])
            if lw and lw.get("status") == "online":
                online += 1
                w["hubStatus"] = "online"
                w["gpuUtil"] = lw.get("gpuUtil", 0.0)
            else:
                w["hubStatus"] = lw.get("status") if lw else "unknown"
                if lw and lw.get("status") == "lost":
                    lost.append(w["workerId"])
        role_health.append({
            "role": role,
            "runId": run_id,
            "desiredCount": desired,
            "launchedCount": len(matching),
            "onlineOnHub": online,
            "lostWorkers": lost,
            "needsAutoHeal": max(0, desired - online) if not hub_error else 0,
        })

    return {
        "ok": True,
        "cluster": state,
        "hubError": hub_error,
        "roleHealth": role_health,
    }


def cluster_scale_or_heal(
    cfg: Dict[str, Any],
    cluster_id: str,
    *,
    action: str = "autoheal",
    role: Optional[str] = None,
    target_count: Optional[int] = None,
    hub_url: Optional[str] = None,
    hub_token: Optional[str] = None,
    dry_run: bool = False,
    runner: Optional[Callable[[List[str], int], Tuple[int, str, str]]] = None,
) -> Dict[str, Any]:
    """Auto-heal lost Colab workers, scale a specific role up/down, or tear down entire cluster (`action='down'`)."""
    state = load_cluster_state(cluster_id, cfg)
    url, tok = resolve_hub_connection(cfg, hub_url=hub_url or state.get("hubUrl"), hub_token=hub_token)
    run_fn = runner or orchestrator._default_runner
    act = str(action or "autoheal").lower()

    if act == "down":
        stopped: List[Dict[str, Any]] = []
        client = None
        try:
            client = cluster_worker.HubWorkerClient(url, token=tok, timeout=15.0)
        except Exception:
            client = None
        seen_accounts = set()
        for w in state.get("workers") or []:
            if w.get("status") != "launched":
                continue
            if client and not dry_run:
                try:
                    client.request_json("POST", f"/api/v1/workers/{urllib.parse.quote(w['workerId'])}/action", {"action": "stop"})
                except Exception:
                    pass
            acc = w.get("account")
            if acc and acc not in seen_accounts:
                seen_accounts.add(acc)
                if not dry_run:
                    rc, out, err = run_fn(orchestrator._default_colabx_cmd(cfg, "run", acc, "stop"), 60)
                    stopped.append({"account": acc, "stopped": rc == 0, "output": (out or err).strip()[:200]})
                else:
                    stopped.append({"account": acc, "wouldStop": True})
            if not dry_run:
                w["status"] = "stopped"
        if not dry_run:
            state["status"] = "stopped"
            state["updatedAt"] = orchestrator._utc_now_iso()
            save_cluster_state(state, cfg)
        return {"ok": True, "action": "down", "dryRun": dry_run, "clusterId": cluster_id, "stoppedAccounts": stopped}

    # Check live Hub workers to see which ones are alive vs lost
    client = cluster_worker.HubWorkerClient(url, token=tok, timeout=30.0)
    live_map: Dict[str, Dict[str, Any]] = {}
    try:
        for lw in (client.request_json("GET", "/api/v1/workers").get("workers") or []):
            live_map[lw["workerId"]] = lw
    except Exception:
        pass

    actions_taken: List[Dict[str, Any]] = []
    active_accounts = set()
    recently_lost_accounts = set()
    for w in state.get("workers") or []:
        if w.get("status") == "launched":
            lw = live_map.get(w["workerId"])
            if lw and lw.get("status") == "lost":
                # Cleanly stop any zombie Colab session on that lost worker's account
                if w.get("account"):
                    recently_lost_accounts.add(str(w["account"]))
                if not dry_run and w.get("account"):
                    run_fn(orchestrator._default_colabx_cmd(cfg, "run", w["account"], "stop"), 60)
                    w["status"] = "lost_replaced"
                actions_taken.append({"event": "reaped_lost_worker", "workerId": w["workerId"], "account": w.get("account")})
            elif w.get("account"):
                active_accounts.add(str(w["account"]))

    for rspec in state.get("roles") or []:
        if role and rspec["role"] != role:
            continue
        if act == "scale" and target_count is not None:
            rspec["count"] = max(0, int(target_count))
        desired = int(rspec.get("count") or 0)
        alive_for_role = [
            w for w in state.get("workers") or []
            if w.get("role") == rspec["role"]
            and w.get("runId", "") == rspec.get("run_id", "")
            and w.get("status") == "launched"
            and (live_map.get(w["workerId"], {}).get("status", "online") == "online")
        ]

        if len(alive_for_role) < desired:
            missing = desired - len(alive_for_role)
            for idx in range(missing):
                slot_idx = len(alive_for_role) + idx
                pref_exclude = [] if state.get("allowSharedAccount") else list(active_accounts | recently_lost_accounts)
                try:
                    nw = _provision_single_worker(
                        cfg,
                        cluster_id=cluster_id,
                        role_spec=rspec,
                        slot_index=slot_idx,
                        hub_url=url,
                        hub_token=tok,
                        exclude_accounts=pref_exclude,
                        strategy=state.get("strategy", "expiring_first"),
                        dry_run=dry_run,
                        runner=runner,
                    )
                except RuntimeError:
                    # Fallback to retrying recently lost accounts if no fresh account is available
                    nw = _provision_single_worker(
                        cfg,
                        cluster_id=cluster_id,
                        role_spec=rspec,
                        slot_index=slot_idx,
                        hub_url=url,
                        hub_token=tok,
                        exclude_accounts=[] if state.get("allowSharedAccount") else list(active_accounts),
                        strategy=state.get("strategy", "expiring_first"),
                        dry_run=dry_run,
                        runner=runner,
                    )
                actions_taken.append({"event": "provisioned_replacement", "worker": nw})
                if not dry_run:
                    state["workers"].append(nw)
                    if nw.get("account"):
                        active_accounts.add(str(nw["account"]))
        elif len(alive_for_role) > desired:
            excess = len(alive_for_role) - desired
            for w in alive_for_role[-excess:]:
                if not dry_run:
                    try:
                        client.request_json("POST", f"/api/v1/workers/{urllib.parse.quote(w['workerId'])}/action", {"action": "drain"})
                    except Exception:
                        pass
                    if w.get("account"):
                        run_fn(orchestrator._default_colabx_cmd(cfg, "run", w["account"], "stop"), 60)
                    w["status"] = "scaled_down"
                actions_taken.append({"event": "scaled_down_worker", "workerId": w["workerId"], "account": w.get("account")})

    if not dry_run:
        state["updatedAt"] = orchestrator._utc_now_iso()
        save_cluster_state(state, cfg)
    return {
        "ok": True,
        "action": act,
        "dryRun": dry_run,
        "clusterId": cluster_id,
        "actionsTaken": actions_taken,
        "cluster": state,
    }


# ---------------------------------------------------------------------------
# 3. High-Level Wrappers for CLI & MCP Tools
# ---------------------------------------------------------------------------

def hub_status(cfg: Dict[str, Any], hub_url: Optional[str] = None, hub_token: Optional[str] = None) -> Dict[str, Any]:
    client = make_hub_client(cfg, hub_url=hub_url, hub_token=hub_token, timeout=20.0)
    return client.request_json("GET", "/api/v1/summary")


def llm_plan(
    params_b: float,
    *,
    method: str = "qlora",
    quantization: Optional[str] = None,
    workers: Optional[Sequence[Dict[str, Any]]] = None,
    num_layers: Optional[int] = None,
    hidden_size: Optional[int] = None,
    lora_rank: int = 32,
    seq_len: int = 2048,
    micro_batch_size: int = 1,
    hub_ram_gb: float = 200.0,
) -> Dict[str, Any]:
    return cluster_hub.estimate_llm_cluster_plan(
        params_b=params_b,
        method=method,
        quantization=quantization,
        workers=workers,
        num_layers=num_layers,
        hidden_size=hidden_size,
        lora_rank=lora_rank,
        seq_len=seq_len,
        micro_batch_size=micro_batch_size,
        hub_ram_gb=hub_ram_gb,
    )


def diloco_create(cfg: Dict[str, Any], spec: Dict[str, Any], hub_url: Optional[str] = None, hub_token: Optional[str] = None) -> Dict[str, Any]:
    return make_hub_client(cfg, hub_url=hub_url, hub_token=hub_token).request_json("POST", "/api/v1/diloco/runs", spec)


def pipeline_create(cfg: Dict[str, Any], spec: Dict[str, Any], hub_url: Optional[str] = None, hub_token: Optional[str] = None) -> Dict[str, Any]:
    return make_hub_client(cfg, hub_url=hub_url, hub_token=hub_token).request_json("POST", "/api/v1/pipeline/runs", spec)


def sweep_create(cfg: Dict[str, Any], spec: Dict[str, Any], hub_url: Optional[str] = None, hub_token: Optional[str] = None) -> Dict[str, Any]:
    return make_hub_client(cfg, hub_url=hub_url, hub_token=hub_token).request_json("POST", "/api/v1/sweeps", spec)


def sweep_status(cfg: Dict[str, Any], sweep_id: str, top_k: int = 10, hub_url: Optional[str] = None, hub_token: Optional[str] = None) -> Dict[str, Any]:
    return make_hub_client(cfg, hub_url=hub_url, hub_token=hub_token).request_json("GET", f"/api/v1/sweeps/{urllib.parse.quote(sweep_id)}?top_k={int(top_k)}")


def rl_create(cfg: Dict[str, Any], spec: Dict[str, Any], hub_url: Optional[str] = None, hub_token: Optional[str] = None) -> Dict[str, Any]:
    return make_hub_client(cfg, hub_url=hub_url, hub_token=hub_token).request_json("POST", "/api/v1/rl/runs", spec)


def rl_status(cfg: Dict[str, Any], run_id: str, hub_url: Optional[str] = None, hub_token: Optional[str] = None) -> Dict[str, Any]:
    return make_hub_client(cfg, hub_url=hub_url, hub_token=hub_token).request_json("GET", f"/api/v1/rl/runs/{urllib.parse.quote(run_id)}")