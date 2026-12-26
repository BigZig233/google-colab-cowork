#!/usr/bin/env python3
"""Universal Worker Agent for Google Colab Cowork Cluster v3.0.

Runs inside preemptible Google Colab GPU instances (outbound HTTPS only—no
inbound ports required!) OR directly on a self-hosted 200GB RAM CPU server
(for CPU-bound simulation RL rollouts like Gymnasium / MuJoCo).

Roles supported:
  - diloco          : Multi-GPU LLM / LoRA DiLoCo & streaming-layer outer-sync worker
  - pipeline_stage  : 700B+ Pipeline-Parallel stage worker using Hub RAM activation relay
  - sweep           : Fault-tolerant Hyperparameter Sweep worker with ASHA early pruning
  - rl_rollout      : Dual-mode RL Rollout actor (LLM GRPO/PPO/DPO & Sim Gym/MuJoCo/Isaac)
  - rl_learner      : Async RL Policy Learner pulling trajectories & publishing policy versions

Zero mandatory third-party dependencies for networking, heartbeats, and orchestration.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

METRIC_LINE_PREFIX = "__COWORK_METRIC__"


def detect_local_hardware() -> Dict[str, Any]:
    """Detect local GPU via nvidia-smi, falling back cleanly to CPU worker metadata."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            gpu_name = parts[0] if len(parts) > 0 else "GPU"
            vram_mb = float(parts[1]) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else 0.0
            util = float(parts[2]) if len(parts) > 2 and parts[2].replace(".", "", 1).isdigit() else 0.0
            return {
                "gpu_name": gpu_name,
                "vram_gb": round(vram_mb / 1024.0, 2),
                "gpu_util": util,
                "has_gpu": True,
            }
    except Exception:
        pass
    return {
        "gpu_name": f"CPU-{os.cpu_count() or 1}c",
        "vram_gb": 0.0,
        "gpu_util": 0.0,
        "has_gpu": False,
    }


class HubWorkerClient:
    """Zero-dependency HTTP client for talking outbound to the self-hosted Control Hub."""

    def __init__(self, hub_url: str, token: str = "", timeout: float = 60.0):
        self.hub_url = str(hub_url or "").rstrip("/")
        if not self.hub_url:
            raise ValueError("hub_url is required")
        self.token = str(token or "").strip()
        self.timeout = float(timeout)

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h: Dict[str, str] = {}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        if extra:
            h.update({str(k): str(v) for k, v in extra.items()})
        return h

    def request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        url = f"{self.hub_url}{path}"
        data = None
        headers = self._headers()
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {"ok": True}
        except urllib.error.HTTPError as e:
            try:
                body = e.read().decode("utf-8", errors="replace")
            finally:
                e.close()
            try:
                parsed = json.loads(body)
                parsed.setdefault("httpStatus", e.code)
                return parsed
            except Exception:
                raise RuntimeError(f"Hub HTTP {e.code} on {method} {path}: {body}")

    def request_bytes(
        self,
        method: str,
        path: str,
        data: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[int, bytes, Dict[str, str]]:
        url = f"{self.hub_url}{path}"
        hdrs = self._headers(headers)
        if data is not None:
            hdrs.setdefault("Content-Type", "application/octet-stream")
            hdrs["Content-Length"] = str(len(data))
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return resp.status, resp.read(), {k.lower(): v for k, v in resp.headers.items()}
        except urllib.error.HTTPError as e:
            try:
                return e.code, e.read(), {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
            finally:
                e.close()

    def upload_artifact(self, key: str, local_path: Path) -> Dict[str, Any]:
        raw = Path(local_path).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        quoted = urllib.parse.quote(key.lstrip("/"), safe="/")
        code, body, _ = self.request_bytes("PUT", f"/api/v1/artifacts/{quoted}", data=raw, headers={"X-SHA256": sha}, timeout=300.0)
        parsed = json.loads(body.decode("utf-8")) if body else {}
        if code >= 400:
            raise RuntimeError(f"Artifact upload failed ({code}): {parsed}")
        return parsed

    def download_artifact(self, key: str, dest_path: Path) -> Path:
        quoted = urllib.parse.quote(key.lstrip("/"), safe="/")
        code, body, _ = self.request_bytes("GET", f"/api/v1/artifacts/{quoted}", timeout=300.0)
        if code >= 400:
            raise RuntimeError(f"Artifact download failed ({code}): {key}")
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        return dest

    def put_relay(self, run_id: str, relay_subkey: str, data: bytes, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        hdrs = {}
        if meta:
            if "dtype" in meta:
                hdrs["X-Tensor-Dtype"] = str(meta["dtype"])
            if "shape" in meta:
                hdrs["X-Tensor-Shape"] = str(meta["shape"])
            if "scale" in meta:
                hdrs["X-Tensor-Scale"] = str(meta["scale"])
        code, body, _ = self.request_bytes(
            "PUT",
            f"/api/v1/pipeline/runs/{urllib.parse.quote(run_id)}/relay/{urllib.parse.quote(relay_subkey, safe='/')}",
            data=data,
            headers=hdrs,
            timeout=120.0,
        )
        parsed = json.loads(body.decode("utf-8")) if body else {}
        if code >= 400:
            raise RuntimeError(f"Relay PUT failed ({code}): {parsed}")
        return parsed

    def get_relay(self, run_id: str, relay_subkey: str, wait_s: float = 30.0, consume: bool = True) -> Optional[Tuple[bytes, Dict[str, str]]]:
        qs = urllib.parse.urlencode({"wait": str(wait_s), "consume": "1" if consume else "0"})
        code, body, hdrs = self.request_bytes(
            "GET",
            f"/api/v1/pipeline/runs/{urllib.parse.quote(run_id)}/relay/{urllib.parse.quote(relay_subkey, safe='/')}?{qs}",
            timeout=max(self.timeout, wait_s + 15.0),
        )
        if code == 404:
            return None
        if code >= 400:
            raise RuntimeError(f"Relay GET failed ({code}): {body.decode('utf-8', errors='replace')}")
        return body, hdrs


class HeartbeatLoop:
    """Background heartbeat thread keeping worker registered & watching drain/stop commands."""

    def __init__(self, client: HubWorkerClient, worker_id: str, interval_s: float = 15.0):
        self.client = client
        self.worker_id = worker_id
        self.interval_s = max(1.0, float(interval_s))
        self.stop_event = threading.Event()
        self.desired_action = "continue"
        self.meta: Dict[str, Any] = {}
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                hw = detect_local_hardware()
                res = self.client.request_json(
                    "POST",
                    "/api/v1/workers/heartbeat",
                    {"worker_id": self.worker_id, "gpu_util": hw["gpu_util"], "meta": self.meta},
                    timeout=15.0,
                )
                if res.get("desiredAction"):
                    self.desired_action = str(res["desiredAction"])
            except Exception:
                pass
            self.stop_event.wait(self.interval_s)

def _build_command(command_tpl: str, script_path: str, extra_args: Sequence[str] = ()) -> List[str]:
    if command_tpl:
        return shlex.split(command_tpl) + list(extra_args)
    if script_path:
        return [sys.executable, "-B", script_path] + list(extra_args)
    raise ValueError("Either --command or --script must be provided for this worker role")


# ---------------------------------------------------------------------------
# Role 1: Hyperparameter Sweep Worker (with ASHA live pruning)
# ---------------------------------------------------------------------------

def run_sweep_worker(
    client: HubWorkerClient,
    hb: HeartbeatLoop,
    *,
    sweep_id: str,
    worker_id: str,
    command_tpl: str = "",
    script_path: str = "",
    max_trials: int = 0,
    idle_poll_s: float = 3.0,
) -> Dict[str, Any]:
    completed = 0
    pruned = 0
    failed = 0

    while hb.desired_action == "continue":
        if max_trials > 0 and (completed + pruned + failed) >= max_trials:
            break
        claim = client.request_json("POST", f"/api/v1/sweeps/{urllib.parse.quote(sweep_id)}/claim", {"worker_id": worker_id})
        if not claim.get("hasTrial"):
            if claim.get("reason") in ("max_trials_reached", "grid_exhausted") and int(claim.get("runningTrials") or 0) == 0:
                break
            time.sleep(idle_poll_s)
            continue

        trial_id = claim["trialId"]
        params = claim["params"]
        hb.meta = {"sweepId": sweep_id, "trialId": trial_id}

        env = os.environ.copy()
        env["COWORK_HUB_URL"] = client.hub_url
        env["COWORK_HUB_TOKEN"] = client.token
        env["COWORK_SWEEP_ID"] = sweep_id
        env["COWORK_TRIAL_ID"] = trial_id
        env["COWORK_TRIAL_PARAMS_JSON"] = json.dumps(params, ensure_ascii=False)
        env["COWORK_METRIC_NAME"] = str(claim.get("metricName") or "val_loss")

        cmd = _build_command(command_tpl, script_path)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        was_pruned = False
        last_metric: Optional[float] = None
        last_lines: List[str] = []

        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            last_lines.append(s)
            if len(last_lines) > 40:
                last_lines.pop(0)
            if s.startswith(METRIC_LINE_PREFIX):
                try:
                    payload = json.loads(s[len(METRIC_LINE_PREFIX):].strip())
                    step = int(payload.get("step") or 0)
                    metric_name = str(claim.get("metricName") or "val_loss")
                    mval = payload.get("metric", payload.get(metric_name))
                    if mval is not None:
                        last_metric = float(mval)
                        rep = client.request_json(
                            "POST",
                            f"/api/v1/sweeps/{urllib.parse.quote(sweep_id)}/trials/{urllib.parse.quote(trial_id)}/report",
                            {"step": step, "metric": last_metric, "extra": payload},
                        )
                        if rep.get("shouldPrune"):
                            was_pruned = True
                            proc.terminate()
                            break
                except Exception:
                    pass
            if hb.desired_action == "stop":
                proc.terminate()
                break

        try:
            rc = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
        finally:
            if proc.stdout:
                proc.stdout.close()

        if was_pruned:
            pruned += 1
            client.request_json(
                "POST",
                f"/api/v1/sweeps/{urllib.parse.quote(sweep_id)}/trials/{urllib.parse.quote(trial_id)}/complete",
                {"status": "pruned", "metric": last_metric},
            )
        elif rc == 0:
            completed += 1
            client.request_json(
                "POST",
                f"/api/v1/sweeps/{urllib.parse.quote(sweep_id)}/trials/{urllib.parse.quote(trial_id)}/complete",
                {"status": "completed", "metric": last_metric},
            )
        else:
            failed += 1
            client.request_json(
                "POST",
                f"/api/v1/sweeps/{urllib.parse.quote(sweep_id)}/trials/{urllib.parse.quote(trial_id)}/complete",
                {"status": "failed", "metric": last_metric, "error": "\n".join(last_lines[-8:])},
            )

    return {"ok": True, "role": "sweep", "sweepId": sweep_id, "completed": completed, "pruned": pruned, "failed": failed}


# ---------------------------------------------------------------------------
# Role 2: DiLoCo / LoRA / Streaming-Layer Worker
# ---------------------------------------------------------------------------

def run_diloco_worker(
    client: HubWorkerClient,
    hb: HeartbeatLoop,
    *,
    run_id: str,
    worker_id: str,
    command_tpl: str = "",
    script_path: str = "",
    max_rounds: int = 10,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    wdir = Path(work_dir or tempfile.mkdtemp(prefix=f"diloco-{run_id}-"))
    wdir.mkdir(parents=True, exist_ok=True)
    rounds_done = 0

    for _ in range(max(1, int(max_rounds))):
        if hb.desired_action != "continue":
            break
        info = client.request_json("GET", f"/api/v1/diloco/runs/{urllib.parse.quote(run_id)}")
        if not info.get("ok"):
            raise RuntimeError(f"Cannot fetch DiLoCo run {run_id}: {info}")
        cfg = info["config"]
        base_round = int(info["roundId"])
        shards = list(cfg.get("shards") or ["lora_adapter"])
        compression = str(cfg.get("compression") or "float32")
        hb.meta = {"dilocoRunId": run_id, "roundId": base_round}

        global_dir = wdir / "global"
        local_dir = wdir / "local"
        delta_dir = wdir / "deltas"
        for d in (global_dir, local_dir, delta_dir):
            d.mkdir(parents=True, exist_ok=True)

        # 1. Pull latest global shards (if initialized on Hub)
        pulled_shards: List[str] = []
        for sname in shards:
            code, body, hdrs = client.request_bytes(
                "GET",
                f"/api/v1/diloco/runs/{urllib.parse.quote(run_id)}/global/{urllib.parse.quote(sname)}?dtype=float32",
            )
            if code == 200 and body:
                (global_dir / f"{sname}.f32").write_bytes(body)
                pulled_shards.append(sname)

        # 2. Invoke user inner-loop training script for H steps
        env = os.environ.copy()
        env["COWORK_HUB_URL"] = client.hub_url
        env["COWORK_HUB_TOKEN"] = client.token
        env["COWORK_DILOCO_RUN_ID"] = run_id
        env["COWORK_DILOCO_ROUND"] = str(base_round)
        env["COWORK_DILOCO_INNER_STEPS"] = str(cfg.get("innerSteps", 100))
        env["COWORK_DILOCO_SHARDS_JSON"] = json.dumps(shards)
        env["COWORK_DILOCO_GLOBAL_DIR"] = str(global_dir)
        env["COWORK_DILOCO_LOCAL_DIR"] = str(local_dir)
        env["COWORK_DILOCO_DELTA_DIR"] = str(delta_dir)

        cmd = _build_command(command_tpl, script_path)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"DiLoCo inner step failed (rc={proc.returncode}): {proc.stderr[-600:] or proc.stdout[-600:]}")

        # Parse optional loss metric line
        loss_val = ""
        for line in proc.stdout.splitlines():
            if line.strip().startswith(METRIC_LINE_PREFIX):
                try:
                    m = json.loads(line.strip()[len(METRIC_LINE_PREFIX):].strip())
                    if m.get("loss") is not None:
                        loss_val = str(m["loss"])
                except Exception:
                    pass

        # 3. Upload shard deltas (either precomputed in delta_dir or auto-diff global vs local)
        for sname in shards:
            delta_file = delta_dir / f"{sname}.f32"
            local_file = local_dir / f"{sname}.f32"
            global_file = global_dir / f"{sname}.f32"
            raw_f32: Optional[bytes] = None
            if delta_file.is_file():
                raw_f32 = delta_file.read_bytes()
            elif local_file.is_file():
                loc = local_file.read_bytes()
                n = len(loc) // 4
                loc_v = struct.unpack(f"<{n}f", loc)
                if global_file.is_file() and global_file.stat().st_size == len(loc):
                    glob_v = struct.unpack(f"<{n}f", global_file.read_bytes())
                    diff_v = [glob_v[i] - loc_v[i] for i in range(n)]
                else:
                    # First round initialization if Hub had no global shard yet: delta = -local so theta = 0 - lr*(-local)
                    diff_v = [-x for x in loc_v]
                raw_f32 = struct.pack(f"<{n}f", *diff_v)

            if raw_f32 is not None:
                send_dtype = "float32"
                send_scale = "1.0"
                send_bytes = raw_f32
                if compression in ("int8", "int8_quant"):
                    n = len(raw_f32) // 4
                    vals = struct.unpack(f"<{n}f", raw_f32)
                    max_abs = max((abs(x) for x in vals), default=0.0)
                    sc = max_abs / 127.0 if max_abs > 0 else 1.0
                    q = [max(-127, min(127, int(round(x / sc)))) for x in vals]
                    send_bytes = struct.pack(f"<{n}b", *q)
                    send_dtype = "int8_quant"
                    send_scale = str(sc)
                hdrs = {
                    "X-Worker-Id": worker_id,
                    "X-Base-Round": str(base_round),
                    "X-Tensor-Dtype": send_dtype,
                    "X-Tensor-Scale": send_scale,
                    "X-Weight": "1.0",
                }
                if loss_val:
                    hdrs["X-Loss"] = loss_val
                client.request_bytes(
                    "POST",
                    f"/api/v1/diloco/runs/{urllib.parse.quote(run_id)}/deltas/{urllib.parse.quote(sname)}",
                    data=send_bytes,
                    headers=hdrs,
                    timeout=180.0,
                )
        rounds_done += 1

    return {"ok": True, "role": "diloco", "runId": run_id, "roundsSubmitted": rounds_done}


# ---------------------------------------------------------------------------
# Role 3: 700B+ Pipeline-Parallel Stage Worker (via Hub 200GB RAM Relay)
# ---------------------------------------------------------------------------

def run_pipeline_stage_worker(
    client: HubWorkerClient,
    hb: HeartbeatLoop,
    *,
    run_id: str,
    worker_id: str,
    preferred_stage_id: Optional[int] = None,
    command_tpl: str = "",
    script_path: str = "",
) -> Dict[str, Any]:
    claim = client.request_json(
        "POST",
        f"/api/v1/pipeline/runs/{urllib.parse.quote(run_id)}/claim_stage",
        {"worker_id": worker_id, "preferred_stage_id": preferred_stage_id},
    )
    if not claim.get("ok"):
        raise RuntimeError(f"Failed to claim pipeline stage: {claim}")
    stage = claim["stage"]
    hb.meta = {
        "pipelineRunId": run_id,
        "stageId": stage["stage_id"],
        "layers": f"{stage['start_layer']}-{stage['end_layer']}",
    }

    env = os.environ.copy()
    env["COWORK_HUB_URL"] = client.hub_url
    env["COWORK_HUB_TOKEN"] = client.token
    env["COWORK_PIPELINE_RUN_ID"] = run_id
    env["COWORK_WORKER_ID"] = worker_id
    env["COWORK_STAGE_ID"] = str(stage["stage_id"])
    env["COWORK_TOTAL_STAGES"] = str(claim["totalStages"])
    env["COWORK_START_LAYER"] = str(stage["start_layer"])
    env["COWORK_END_LAYER"] = str(stage["end_layer"])
    env["COWORK_HAS_EMBEDDING"] = "1" if stage.get("has_embedding") else "0"
    env["COWORK_HAS_LM_HEAD"] = "1" if stage.get("has_lm_head") else "0"
    env["COWORK_UPSTREAM_STAGE"] = "" if claim["upstreamStageId"] is None else str(claim["upstreamStageId"])
    env["COWORK_DOWNSTREAM_STAGE"] = "" if claim["downstreamStageId"] is None else str(claim["downstreamStageId"])
    env["COWORK_MICRO_BATCHES"] = str(claim.get("microBatches", 8))
    env["COWORK_ACTIVATION_DTYPE"] = str(claim.get("activationDtype", "int8_quant"))
    if stage.get("checkpoint_artifact_key"):
        env["COWORK_STAGE_CHECKPOINT_KEY"] = str(stage["checkpoint_artifact_key"])

    cmd = _build_command(command_tpl, script_path)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Pipeline stage script failed (rc={proc.returncode}): {proc.stderr[-600:] or proc.stdout[-600:]}")
    return {"ok": True, "role": "pipeline_stage", "runId": run_id, "stage": stage, "returncode": proc.returncode}


# ---------------------------------------------------------------------------
# Role 4 & 5: Dual-Mode RL Rollout Actor & RL Policy Learner
# ---------------------------------------------------------------------------

def run_rl_rollout_worker(
    client: HubWorkerClient,
    hb: HeartbeatLoop,
    *,
    run_id: str,
    worker_id: str,
    command_tpl: str = "",
    script_path: str = "",
    batch_size: int = 8,
    max_iters: int = 20,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    wdir = Path(work_dir or tempfile.mkdtemp(prefix=f"rl-rollout-{run_id}-"))
    wdir.mkdir(parents=True, exist_ok=True)
    cached_pv = -1
    iters = 0

    for _ in range(max(1, int(max_iters))):
        if hb.desired_action != "continue":
            break
        claimed = client.request_json(
            "POST",
            f"/api/v1/rl/runs/{urllib.parse.quote(run_id)}/tasks/claim",
            {"worker_id": worker_id, "batch_size": batch_size},
        )
        if not claimed.get("ok"):
            raise RuntimeError(f"RL claim failed: {claimed}")
        pv = int(claimed.get("policyVersion") or 0)
        art_key = claimed.get("policyArtifactKey")
        policy_path = wdir / f"policy_v{pv}.bin"
        if art_key and pv != cached_pv:
            client.download_artifact(art_key, policy_path)
            cached_pv = pv

        tasks = claimed.get("tasks") or []
        if claimed.get("mode") == "llm_rl" and not tasks:
            time.sleep(2.0)
            continue

        tasks_file = wdir / f"tasks_iter{iters}.json"
        out_file = wdir / f"trajs_iter{iters}.json"
        tasks_file.write_text(json.dumps(claimed, ensure_ascii=False), encoding="utf-8")
        hb.meta = {"rlRunId": run_id, "policyVersion": pv, "iter": iters}

        env = os.environ.copy()
        env["COWORK_HUB_URL"] = client.hub_url
        env["COWORK_HUB_TOKEN"] = client.token
        env["COWORK_RL_RUN_ID"] = run_id
        env["COWORK_RL_MODE"] = str(claimed.get("mode") or "llm_rl")
        env["COWORK_RL_ALGORITHM"] = str(claimed.get("algorithm") or "grpo")
        env["COWORK_POLICY_VERSION"] = str(pv)
        env["COWORK_POLICY_PATH"] = str(policy_path) if policy_path.is_file() else ""
        env["COWORK_RL_TASKS_FILE"] = str(tasks_file)
        env["COWORK_RL_OUTPUT_FILE"] = str(out_file)

        cmd = _build_command(command_tpl, script_path)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"RL rollout script failed (rc={proc.returncode}): {proc.stderr[-600:] or proc.stdout[-600:]}")

        if out_file.is_file():
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                payload = {"trajectories": payload}
            payload.setdefault("worker_id", worker_id)
            payload.setdefault("policy_version", pv)
            payload.setdefault("task_ids", [t.get("taskId") for t in tasks if t.get("taskId") is not None])
            client.request_json("POST", f"/api/v1/rl/runs/{urllib.parse.quote(run_id)}/trajectories", payload)
        iters += 1

    return {"ok": True, "role": "rl_rollout", "runId": run_id, "iterations": iters}


def run_rl_learner_worker(
    client: HubWorkerClient,
    hb: HeartbeatLoop,
    *,
    run_id: str,
    worker_id: str,
    command_tpl: str = "",
    script_path: str = "",
    batch_size: int = 4,
    max_updates: int = 20,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    wdir = Path(work_dir or tempfile.mkdtemp(prefix=f"rl-learner-{run_id}-"))
    wdir.mkdir(parents=True, exist_ok=True)
    updates = 0

    for _ in range(max(1, int(max_updates))):
        if hb.desired_action != "continue":
            break
        sampled = client.request_json(
            "POST",
            f"/api/v1/rl/runs/{urllib.parse.quote(run_id)}/batches/sample",
            {"batch_size": batch_size},
        )
        if not sampled.get("count"):
            time.sleep(2.0)
            continue

        batch_file = wdir / f"batch_{updates}.json"
        out_policy = wdir / f"new_policy_{updates}.bin"
        out_meta = wdir / f"train_meta_{updates}.json"
        batch_file.write_text(json.dumps(sampled, ensure_ascii=False), encoding="utf-8")
        hb.meta = {"rlRunId": run_id, "update": updates, "policyVersion": sampled.get("policyVersion")}

        env = os.environ.copy()
        env["COWORK_HUB_URL"] = client.hub_url
        env["COWORK_HUB_TOKEN"] = client.token
        env["COWORK_RL_RUN_ID"] = run_id
        env["COWORK_RL_BATCH_FILE"] = str(batch_file)
        env["COWORK_RL_NEW_POLICY_FILE"] = str(out_policy)
        env["COWORK_RL_TRAIN_META_FILE"] = str(out_meta)

        cmd = _build_command(command_tpl, script_path)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"RL learner script failed (rc={proc.returncode}): {proc.stderr[-600:] or proc.stdout[-600:]}")

        art_key = None
        if out_policy.is_file():
            next_v = int(sampled.get("policyVersion") or 0) + 1
            art_key = f"rl/{run_id}/policy_v{next_v}.bin"
            client.upload_artifact(art_key, out_policy)
        meta = json.loads(out_meta.read_text(encoding="utf-8")) if out_meta.is_file() else {}
        if art_key:
            meta["policy_artifact_key"] = art_key
        client.request_json("POST", f"/api/v1/rl/runs/{urllib.parse.quote(run_id)}/policy/publish", meta)
        updates += 1

    return {"ok": True, "role": "rl_learner", "runId": run_id, "updates": updates}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Google Colab Cowork Universal Cluster Worker v3.0")
    parser.add_argument("--hub-url", default=os.environ.get("COWORK_HUB_URL", ""), required=False)
    parser.add_argument("--token", default=os.environ.get("COWORK_HUB_TOKEN", ""))
    parser.add_argument("--worker-id", default=os.environ.get("COWORK_WORKER_ID", ""))
    parser.add_argument("--account", default=os.environ.get("COWORK_ACCOUNT", ""))
    parser.add_argument("--role", required=True, choices=["diloco", "pipeline_stage", "sweep", "rl_rollout", "rl_learner"])
    parser.add_argument("--run-id", default=os.environ.get("COWORK_RUN_ID", ""), required=True)
    parser.add_argument("--command", default="")
    parser.add_argument("--script", default="")
    parser.add_argument("--stage-id", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--heartbeat-interval", type=float, default=15.0)
    args = parser.parse_args(argv)

    if not args.hub_url:
        raise SystemExit("Error: --hub-url (or COWORK_HUB_URL) is required")

    hw = detect_local_hardware()
    wid = args.worker_id or f"{args.role}-{socket.gethostname()}-{os.getpid()}"
    client = HubWorkerClient(args.hub_url, token=args.token)
    client.request_json(
        "POST",
        "/api/v1/workers/register",
        {
            "worker_id": wid,
            "account": args.account,
            "role": args.role,
            "run_id": args.run_id,
            "gpu_name": hw["gpu_name"],
            "vram_gb": hw["vram_gb"],
            "hostname": socket.gethostname(),
        },
    )
    hb = HeartbeatLoop(client, wid, interval_s=args.heartbeat_interval)
    hb.start()
    try:
        if args.role == "sweep":
            res = run_sweep_worker(client, hb, sweep_id=args.run_id, worker_id=wid, command_tpl=args.command, script_path=args.script, max_trials=args.max_iters)
        elif args.role == "diloco":
            res = run_diloco_worker(client, hb, run_id=args.run_id, worker_id=wid, command_tpl=args.command, script_path=args.script, max_rounds=args.max_iters)
        elif args.role == "pipeline_stage":
            res = run_pipeline_stage_worker(client, hb, run_id=args.run_id, worker_id=wid, preferred_stage_id=args.stage_id, command_tpl=args.command, script_path=args.script)
        elif args.role == "rl_rollout":
            res = run_rl_rollout_worker(client, hb, run_id=args.run_id, worker_id=wid, command_tpl=args.command, script_path=args.script, batch_size=args.batch_size, max_iters=args.max_iters)
        else:
            res = run_rl_learner_worker(client, hb, run_id=args.run_id, worker_id=wid, command_tpl=args.command, script_path=args.script, batch_size=args.batch_size, max_updates=args.max_iters)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    finally:
        hb.stop()


if __name__ == "__main__":
    sys.exit(main())