#!/usr/bin/env python3
"""Self-hosted Control Hub server for Google Colab Cowork Cluster v3.0.

Designed for a public-IP CPU server with abundant RAM (e.g., 200 GB) and disk,
acting as the stable anchor for elastic, preemptible multi-account Colab GPUs:
  1. Worker Registry & Heartbeat / Preemption Detection
  2. High-Speed Streaming Artifact & Shard Store (HTTP PUT/GET with Range + SHA256)
  3. Multi-GPU LLM & LoRA Training Engine:
     - DiLoCo / LoRA / Streaming Layer-Wise Nesterov Outer-Optimizer Aggregator
     - 700B+ Pipeline-Parallel (Swarm PP + QLoRA) Stage Coordinator & RAM Activation Relay
     - Accurate VRAM & Stage Feasibility Planner (7B -> 700B+)
  4. Massive Hyperparameter Sweep Engine (Grid / Random / TPE + ASHA Early Pruning)
  5. Dual-Mode RL Rollout & Learner Engine:
     - LLM RL (GRPO / PPO / RLOO / Online DPO) with verifiable reward scoring & group advantage
     - Simulation RL (Gymnasium / MuJoCo / Isaac / custom envs) with RAM-backed Replay Buffer

Zero mandatory third-party dependencies (Python 3.10+ stdlib; accelerates tensor
aggregation with NumPy automatically when installed).
"""

import argparse
import base64
import collections
import contextlib
import hashlib
import hmac
import http.server
import io
import json
import math
import os
import random
import re
import secrets
import shutil
import socketserver
import sqlite3
import struct
import sys
import threading
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # type: ignore


HUB_VERSION = "3.0.0"
DEFAULT_HUB_PORT = 8765
DEFAULT_HEARTBEAT_TIMEOUT_S = 90.0
DEFAULT_RELAY_MAX_RAM_GB = 64.0  # Safe default on a 200GB RAM server
DEFAULT_RELAY_TTL_S = 600.0
SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9._/\-]{1,240}$")


def _utc_now(ts: Optional[float] = None) -> float:
    return float(time.time() if ts is None else ts)


def _utc_iso(ts: Optional[float] = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(_utc_now(ts)))


def _safe_rel_key(key: str) -> str:
    cleaned = str(key or "").strip().lstrip("/")
    if not cleaned or ".." in cleaned.split("/") or not SAFE_KEY_RE.match(cleaned):
        raise ValueError(f"Invalid artifact key: {key!r}")
    return cleaned


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# 1. LLM & LoRA Feasibility & Pipeline-Stage Planner (7B -> 700B+)
# ---------------------------------------------------------------------------

QUANT_BYTES_PER_PARAM = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "nf4": 0.55,   # 4-bit NF4 + double-quant metadata overhead
    "int4": 0.55,
    "q4": 0.55,
}

# Representative defaults when user specifies only parameter count
def _infer_llm_arch(params_b: float) -> Dict[str, int]:
    if params_b >= 500:
        # e.g. 671B DeepSeek-V3 / 700B dense-equivalent
        return {"num_layers": 126, "hidden_size": 16384, "num_heads": 128}
    if params_b >= 300:
        return {"num_layers": 126, "hidden_size": 16384, "num_heads": 128}
    if params_b >= 100:
        return {"num_layers": 96, "hidden_size": 12288, "num_heads": 96}
    if params_b >= 60:
        return {"num_layers": 80, "hidden_size": 8192, "num_heads": 64}
    if params_b >= 25:
        return {"num_layers": 64, "hidden_size": 5120, "num_heads": 40}
    if params_b >= 10:
        return {"num_layers": 40, "hidden_size": 5120, "num_heads": 40}
    return {"num_layers": 32, "hidden_size": 4096, "num_heads": 32}


def estimate_llm_cluster_plan(
    params_b: float,
    *,
    method: str = "qlora",
    quantization: Optional[str] = None,
    workers: Optional[Sequence[Dict[str, Any]]] = None,
    num_layers: Optional[int] = None,
    hidden_size: Optional[int] = None,
    lora_rank: int = 32,
    lora_target_fraction: float = 0.015,
    seq_len: int = 2048,
    micro_batch_size: int = 1,
    grad_checkpointing: bool = True,
    hub_ram_gb: float = 200.0,
    vram_reserve_gb: float = 4.5,
) -> Dict[str, Any]:
    """Compute realistic VRAM breakdown, recommended parallelism mode, and stage split.

    Handles models from 0.5B all the way up to 700B+ honestly:
      - If the model fits on each single GPU -> recommends DiLoCo (`diloco_lora` or `diloco_full`)
        for minimal WAN communication (sync every H=50..500 inner steps).
      - If the model exceeds single-GPU VRAM -> recommends Pipeline Parallelism (`pipeline_shard`)
        with QLoRA + activation checkpointing, and computes heterogeneous layer splits proportional
        to each worker's actual VRAM.
    """
    params_b = max(0.1, float(params_b))
    method_norm = str(method or "qlora").strip().lower()
    if method_norm not in ("qlora", "lora", "full"):
        raise ValueError("method must be one of: qlora, lora, full")

    if not quantization:
        quant_norm = "nf4" if method_norm == "qlora" else "bf16"
    else:
        quant_norm = str(quantization).strip().lower()
    if quant_norm not in QUANT_BYTES_PER_PARAM:
        raise ValueError(f"Unsupported quantization: {quantization}")

    arch = _infer_llm_arch(params_b)
    layers = int(num_layers or arch["num_layers"])
    hidden = int(hidden_size or arch["hidden_size"])
    bpp = QUANT_BYTES_PER_PARAM[quant_norm]

    # Base model weights in GB (1e9 / 1024^3 ~ 0.9313 GiB)
    gb_factor = 1e9 / (1024 ** 3)
    base_weights_gb = params_b * bpp * gb_factor

    # Trainable parameters & optimizer states (AdamW 8-bit or FP32)
    if method_norm == "full":
        trainable_params_b = params_b
        # Mixed-precision AdamW: master fp32 (4B) + grads (2B) + m/v (8B) = 14B/param;
        # with 8-bit AdamW ~ 8B/param. Use standard 12B/param conservative estimate.
        trainable_weights_gb = 0.0  # already counted in base_weights_gb
        optimizer_and_grad_gb = trainable_params_b * 12.0 * gb_factor
        delta_mb_fp16 = params_b * 2.0 * 1000.0
    else:
        # LoRA/QLoRA trainable fraction scales mildly with rank (baseline r=32)
        eff_frac = max(0.001, min(0.15, float(lora_target_fraction) * (max(1, int(lora_rank)) / 32.0)))
        trainable_params_b = params_b * eff_frac
        trainable_weights_gb = trainable_params_b * 2.0 * gb_factor  # bf16 adapters
        # FP32 AdamW for LoRA params (master + m + v + grad ~ 16B/param)
        optimizer_and_grad_gb = trainable_params_b * 16.0 * gb_factor
        delta_mb_fp16 = trainable_params_b * 2.0 * 1000.0

    # Activation memory per layer (with or without gradient checkpointing)
    # Checkpointed: stores layer inputs (~2 bytes * B * S * H per layer) + 1 active layer workspace
    act_per_layer_gb = (micro_batch_size * seq_len * hidden * (4.0 if grad_checkpointing else 28.0)) / (1024 ** 3)
    total_activations_gb = act_per_layer_gb * layers + (micro_batch_size * seq_len * hidden * 16.0) / (1024 ** 3)

    # Embedding + LM Head overhead (vocab ~ 128k * hidden * 2 bytes)
    embed_head_gb = (2.0 * 128000 * hidden * 2.0) / (1024 ** 3)
    total_required_vram_gb = base_weights_gb + trainable_weights_gb + optimizer_and_grad_gb + total_activations_gb + embed_head_gb

    # Normalize worker inventory
    worker_list: List[Dict[str, Any]] = []
    for idx, w in enumerate(workers or []):
        vram = float(w.get("vram_gb") or w.get("vramGb") or w.get("memory_gb") or 0.0)
        if vram <= 0:
            gpu_name = str(w.get("gpu_name") or w.get("gpu") or "").upper()
            if "H100" in gpu_name or "A100" in gpu_name and "80" in gpu_name:
                vram = 80.0
            elif "A100" in gpu_name:
                vram = 40.0
            elif "L4" in gpu_name or "V100" in gpu_name:
                vram = 24.0 if "L4" in gpu_name else 16.0
            elif "T4" in gpu_name:
                vram = 15.0
            else:
                vram = 40.0
        worker_list.append({
            "worker_id": str(w.get("worker_id") or w.get("workerId") or f"worker-{idx+1}"),
            "gpu_name": str(w.get("gpu_name") or w.get("gpu") or f"GPU-{int(vram)}GB"),
            "vram_gb": round(vram, 2),
            "usable_vram_gb": round(max(1.0, vram - vram_reserve_gb), 2),
        })

    min_single_usable = min((w["usable_vram_gb"] for w in worker_list), default=35.0)
    total_usable_vram = sum(w["usable_vram_gb"] for w in worker_list)

    # Decide recommended mode
    fits_single_gpu = total_required_vram_gb <= min_single_usable
    if fits_single_gpu:
        recommended_mode = "diloco_full" if method_norm == "full" else "diloco_lora"
    else:
        recommended_mode = "pipeline_shard"

    stages: List[Dict[str, Any]] = []
    feasible = True
    warnings: List[str] = []

    if recommended_mode == "pipeline_shard":
        # Per-layer memory (excluding embed/head on first & last stage)
        per_layer_gb = (base_weights_gb + trainable_weights_gb + optimizer_and_grad_gb + act_per_layer_gb * layers) / max(1, layers)
        if worker_list:
            stages = plan_pipeline_stages(
                num_layers=layers,
                workers=worker_list,
                per_layer_gb=per_layer_gb,
                embed_head_gb=embed_head_gb,
                vram_reserve_gb=vram_reserve_gb,
            )
            if total_usable_vram < total_required_vram_gb:
                feasible = False
                shortfall = round(total_required_vram_gb - total_usable_vram, 2)
                min_a100_80 = math.ceil(total_required_vram_gb / max(1.0, 80.0 - vram_reserve_gb))
                min_a100_40 = math.ceil(total_required_vram_gb / max(1.0, 40.0 - vram_reserve_gb))
                warnings.append(
                    f"当前在线 GPU 总可用显存 {total_usable_vram:.1f} GB < 所需 {total_required_vram_gb:.1f} GB "
                    f"(缺口 {shortfall:.1f} GB)。建议：至少准备 {min_a100_80}×A100-80GB 或 {min_a100_40}×A100-40GB "
                    f"（或开启 4-bit NF4 QLoRA + Hub {hub_ram_gb:.0f}GB RAM 分层 CPU Offload 模式）。"
                )
        else:
            min_a100_80 = math.ceil(total_required_vram_gb / max(1.0, 80.0 - vram_reserve_gb))
            min_a100_40 = math.ceil(total_required_vram_gb / max(1.0, 40.0 - vram_reserve_gb))
            warnings.append(
                f"单卡无法容纳 {params_b:g}B ({method_norm}/{quant_norm}, 约需 {total_required_vram_gb:.1f} GB)。"
                f"需要 Pipeline 并行：约 {min_a100_80} 张 A100-80GB/H100 或 {min_a100_40} 张 A100-40GB。"
            )
    else:
        if method_norm == "full" and delta_mb_fp16 > 4000:
            warnings.append(
                f"全参数 DiLoCo 单轮上传约 {delta_mb_fp16/1024:.1f} GB/worker，建议增大 inner_steps (>=200) "
                "并开启 compression='int8_quant' 或改用 LoRA/QLoRA DiLoCo。"
            )

    # Activation payload per micro-batch boundary (FP16)
    act_boundary_mb = (micro_batch_size * seq_len * hidden * 2.0) / (1024 ** 2)
    hub_ram_ok = (base_weights_gb <= hub_ram_gb * 0.85) or (recommended_mode == "pipeline_shard" and delta_mb_fp16 / 1024.0 <= hub_ram_gb * 0.5)
    if not hub_ram_ok:
        warnings.append(
            f"模型权重体积 ({base_weights_gb:.1f} GB) 超过自建服务器 {hub_ram_gb:.0f} GB RAM 的 85%，"
            "Hub 将自动使用流式逐层磁盘聚合（streaming shard mode）避免 OOM。"
        )

    return {
        "ok": True,
        "paramsB": params_b,
        "method": method_norm,
        "quantization": quant_norm,
        "architecture": {"numLayers": layers, "hiddenSize": hidden},
        "recommendedMode": recommended_mode,
        "fitsSingleGpu": fits_single_gpu,
        "feasibleWithCurrentWorkers": feasible,
        "vramEstimateGb": {
            "baseWeightsGb": round(base_weights_gb, 2),
            "trainableWeightsGb": round(trainable_weights_gb, 2),
            "optimizerAndGradGb": round(optimizer_and_grad_gb, 2),
            "activationsGb": round(total_activations_gb, 2),
            "embedAndLmHeadGb": round(embed_head_gb, 2),
            "totalRequiredGb": round(total_required_vram_gb, 2),
            "totalClusterUsableGb": round(total_usable_vram, 2),
        },
        "wanTrafficEstimate": {
            "dilocoDeltaMbFp16PerRound": round(delta_mb_fp16, 2),
            "dilocoDeltaMbInt8PerRound": round(delta_mb_fp16 * 0.52, 2),
            "pipelineActivationMbPerMicrobatchFp16": round(act_boundary_mb, 2),
            "pipelineActivationMbPerMicrobatchInt8": round(act_boundary_mb * 0.52, 2),
        },
        "minimumGpuCounts": {
            "A100_80GB_or_H100": max(1, math.ceil(total_required_vram_gb / max(1.0, 80.0 - vram_reserve_gb))),
            "A100_40GB": max(1, math.ceil(total_required_vram_gb / max(1.0, 40.0 - vram_reserve_gb))),
            "L4_24GB": max(1, math.ceil(total_required_vram_gb / max(1.0, 24.0 - vram_reserve_gb))),
        },
        "stages": stages,
        "warnings": warnings,
    }


def plan_pipeline_stages(
    num_layers: int,
    workers: Sequence[Dict[str, Any]],
    per_layer_gb: float = 0.0,
    embed_head_gb: float = 0.0,
    vram_reserve_gb: float = 4.5,
) -> List[Dict[str, Any]]:
    """Assign contiguous transformer layer ranges proportional to each worker's usable VRAM.

    First and last stages reserve half of embed_head_gb each (token embeddings & LM head).
    """
    n = len(workers)
    if n <= 0:
        return []
    layers = max(1, int(num_layers))
    # Sort descending by VRAM so the beefiest cards handle embedding/head boundaries smoothly
    ordered = sorted(
        workers,
        key=lambda w: float(w.get("usable_vram_gb") or max(1.0, float(w.get("vram_gb") or 40.0) - vram_reserve_gb)),
        reverse=True,
    )
    eff_caps: List[float] = []
    for i, w in enumerate(ordered):
        usable = float(w.get("usable_vram_gb") or max(1.0, float(w.get("vram_gb") or 40.0) - vram_reserve_gb))
        boundary_cost = (embed_head_gb * 0.5) if (i == 0 or i == n - 1) else 0.0
        eff_caps.append(max(1.0, usable - boundary_cost))

    total_cap = sum(eff_caps) or float(n)
    # Initial proportional floor allocation, ensuring at least 1 layer if n <= layers
    counts: List[int] = []
    for cap in eff_caps:
        counts.append(max(1 if n <= layers else 0, int(math.floor(layers * (cap / total_cap)))))

    # Adjust counts to sum exactly to `layers`
    diff = layers - sum(counts)
    if diff > 0:
        # Give extra layers to workers with largest remaining headroom
        order_idx = sorted(range(n), key=lambda i: (eff_caps[i] / max(1, counts[i] + 1)), reverse=True)
        for k in range(diff):
            counts[order_idx[k % n]] += 1
    elif diff < 0:
        # Remove from workers with highest count > 1
        for _ in range(-diff):
            candidates = [i for i in range(n) if counts[i] > 1]
            if not candidates:
                candidates = [i for i in range(n) if counts[i] > 0]
            pick = max(candidates, key=lambda i: counts[i] / eff_caps[i])
            counts[pick] -= 1

    stages: List[Dict[str, Any]] = []
    cursor = 0
    for i, w in enumerate(ordered):
        cnt = counts[i]
        start_layer = cursor
        end_layer = cursor + cnt
        cursor = end_layer
        extra = (embed_head_gb * 0.5) if (i == 0 or i == n - 1) else 0.0
        est_vram = cnt * per_layer_gb + extra
        usable = float(w.get("usable_vram_gb") or max(1.0, float(w.get("vram_gb") or 40.0) - vram_reserve_gb))
        stages.append({
            "stage_id": i,
            "worker_id": w.get("worker_id"),
            "gpu_name": w.get("gpu_name"),
            "vram_gb": w.get("vram_gb"),
            "start_layer": start_layer,
            "end_layer": end_layer,
            "num_layers": cnt,
            "has_embedding": i == 0,
            "has_lm_head": i == n - 1,
            "estimated_vram_gb": round(est_vram, 2),
            "fits_vram": est_vram <= usable if per_layer_gb > 0 else True,
        })
    return stages

# ---------------------------------------------------------------------------
# 2. Tensor Codec & Nesterov DiLoCo Aggregation (NumPy fast-path + Pure Python)
# ---------------------------------------------------------------------------

def encode_tensor_bytes(values: Sequence[float], dtype: str = "float32") -> Tuple[bytes, Dict[str, Any]]:
    """Encode a 1D float sequence into raw bytes with optional fp16 or int8 symmetric quantization."""
    dt = str(dtype or "float32").lower()
    if np is not None:
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if dt in ("int8", "int8_quant"):
            max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
            scale = max_abs / 127.0 if max_abs > 0 else 1.0
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            return q.tobytes(), {"dtype": "int8_quant", "scale": scale, "length": int(arr.size)}
        if dt == "fp16":
            return arr.astype(np.float16).tobytes(), {"dtype": "fp16", "scale": 1.0, "length": int(arr.size)}
        return arr.astype(np.float32).tobytes(), {"dtype": "float32", "scale": 1.0, "length": int(arr.size)}

    # Pure Python fallback
    vals = [float(x) for x in values]
    n = len(vals)
    if dt in ("int8", "int8_quant"):
        max_abs = max((abs(x) for x in vals), default=0.0)
        scale = max_abs / 127.0 if max_abs > 0 else 1.0
        q = [max(-127, min(127, int(round(x / scale)))) for x in vals]
        return struct.pack(f"<{n}b", *q), {"dtype": "int8_quant", "scale": scale, "length": n}
    if dt == "fp16":
        return struct.pack(f"<{n}e", *vals), {"dtype": "fp16", "scale": 1.0, "length": n}
    return struct.pack(f"<{n}f", *vals), {"dtype": "float32", "scale": 1.0, "length": n}


def decode_tensor_bytes(raw: bytes, dtype: str = "float32", scale: float = 1.0) -> Any:
    """Decode raw bytes into a float32 NumPy array (if installed) or Python list[float]."""
    dt = str(dtype or "float32").lower()
    if np is not None:
        if dt in ("int8", "int8_quant"):
            arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32) * float(scale or 1.0)
            return arr
        if dt == "fp16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        return np.frombuffer(raw, dtype=np.float32).copy()

    if dt in ("int8", "int8_quant"):
        n = len(raw)
        s = float(scale or 1.0)
        return [float(x) * s for x in struct.unpack(f"<{n}b", raw)]
    if dt == "fp16":
        n = len(raw) // 2
        return [float(x) for x in struct.unpack(f"<{n}e", raw)]
    n = len(raw) // 4
    return [float(x) for x in struct.unpack(f"<{n}f", raw)]


def _apply_nesterov_step(
    theta: Any,
    momentum_buf: Any,
    pseudo_grad: Any,
    outer_lr: float,
    outer_momentum: float,
    nesterov: bool = True,
) -> Tuple[Any, Any]:
    """Perform one DiLoCo outer optimizer step (SGD + Nesterov momentum)."""
    lr = float(outer_lr)
    mu = float(outer_momentum)
    if np is not None and isinstance(pseudo_grad, np.ndarray):
        g = pseudo_grad.astype(np.float32, copy=False)
        th = np.zeros_like(g) if theta is None else np.asarray(theta, dtype=np.float32)
        v = np.zeros_like(g) if momentum_buf is None else np.asarray(momentum_buf, dtype=np.float32)
        v_new = mu * v + g
        step_dir = (g + mu * v_new) if nesterov else v_new
        th_new = th - lr * step_dir
        return th_new.astype(np.float32), v_new.astype(np.float32)

    g_list = list(pseudo_grad)
    n = len(g_list)
    th_list = [0.0] * n if theta is None else list(theta)
    v_list = [0.0] * n if momentum_buf is None else list(momentum_buf)
    v_new_list = [mu * v_list[i] + g_list[i] for i in range(n)]
    if nesterov:
        th_new_list = [th_list[i] - lr * (g_list[i] + mu * v_new_list[i]) for i in range(n)]
    else:
        th_new_list = [th_list[i] - lr * v_new_list[i] for i in range(n)]
    return th_new_list, v_new_list


def _weighted_average_tensors(items: List[Tuple[Any, float]]) -> Any:
    total_w = sum(max(1e-6, float(w)) for _, w in items) or 1.0
    if np is not None and isinstance(items[0][0], np.ndarray):
        acc = np.zeros_like(items[0][0], dtype=np.float32)
        for arr, w in items:
            acc += arr.astype(np.float32, copy=False) * (max(1e-6, float(w)) / total_w)
        return acc
    n = len(items[0][0])
    acc_list = [0.0] * n
    for vec, w in items:
        scale = max(1e-6, float(w)) / total_w
        for i in range(n):
            acc_list[i] += float(vec[i]) * scale
    return acc_list


# ---------------------------------------------------------------------------
# 3. Hyperparameter Sweep Samplers (Grid / Random / Pure-Python TPE) + ASHA
# ---------------------------------------------------------------------------

def _expand_grid_space(search_space: Dict[str, Any], limit: int = 5000) -> List[Dict[str, Any]]:
    keys = sorted(search_space.keys())
    value_lists: List[List[Any]] = []
    for k in keys:
        spec = search_space[k]
        if isinstance(spec, list):
            value_lists.append(list(spec))
        elif isinstance(spec, dict):
            stype = str(spec.get("type") or "choice").lower()
            if stype in ("choice", "grid", "categorical"):
                value_lists.append(list(spec.get("values") or spec.get("choices") or []))
            elif stype == "int_range":
                lo, hi = int(spec["low"]), int(spec["high"])
                step = max(1, int(spec.get("step", 1)))
                value_lists.append(list(range(lo, hi + 1, step)))
            elif stype in ("uniform", "log_uniform"):
                steps = max(2, int(spec.get("grid_points", 5)))
                lo, hi = float(spec["low"]), float(spec["high"])
                if stype == "log_uniform":
                    l_lo, l_hi = math.log(max(1e-12, lo)), math.log(max(1e-12, hi))
                    value_lists.append([round(math.exp(l_lo + (l_hi - l_lo) * i / (steps - 1)), 10) for i in range(steps)])
                else:
                    value_lists.append([round(lo + (hi - lo) * i / (steps - 1), 10) for i in range(steps)])
            else:
                value_lists.append([spec.get("value")])
        else:
            value_lists.append([spec])

    combos: List[Dict[str, Any]] = [{}]
    for k, vals in zip(keys, value_lists):
        if not vals:
            continue
        next_combos: List[Dict[str, Any]] = []
        for c in combos:
            for v in vals:
                nc = dict(c)
                nc[k] = v
                next_combos.append(nc)
                if len(next_combos) >= limit:
                    break
            if len(next_combos) >= limit:
                break
        combos = next_combos
    return combos


def _sample_random_point(search_space: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, spec in search_space.items():
        if isinstance(spec, list):
            out[k] = rng.choice(spec) if spec else None
        elif isinstance(spec, dict):
            stype = str(spec.get("type") or "choice").lower()
            if stype in ("choice", "grid", "categorical"):
                vals = spec.get("values") or spec.get("choices") or []
                out[k] = rng.choice(vals) if vals else None
            elif stype == "int_range":
                lo, hi = int(spec["low"]), int(spec["high"])
                step = max(1, int(spec.get("step", 1)))
                n_steps = max(0, (hi - lo) // step)
                out[k] = lo + rng.randint(0, n_steps) * step
            elif stype == "log_uniform":
                lo = math.log(max(1e-12, float(spec["low"])))
                hi = math.log(max(1e-12, float(spec["high"])))
                out[k] = float(math.exp(rng.uniform(lo, hi)))
            elif stype == "uniform":
                out[k] = float(rng.uniform(float(spec["low"]), float(spec["high"])))
            else:
                out[k] = spec.get("value")
        else:
            out[k] = spec
    return out


def _sample_tpe_point(
    search_space: Dict[str, Any],
    completed_trials: List[Dict[str, Any]],
    goal: str,
    rng: random.Random,
    startup_trials: int = 8,
    n_candidates: int = 24,
    gamma: float = 0.25,
) -> Dict[str, Any]:
    """Zero-dependency pure-Python Tree-structured Parzen Estimator (TPE) sampler."""
    valid = [t for t in completed_trials if t.get("metric") is not None]
    if len(valid) < startup_trials:
        return _sample_random_point(search_space, rng)

    reverse = str(goal or "minimize").lower() == "maximize"
    ordered = sorted(valid, key=lambda t: float(t["metric"]), reverse=reverse)
    n_good = max(2, int(math.ceil(len(ordered) * gamma)))
    good = [t["params"] for t in ordered[:n_good]]
    bad = [t["params"] for t in ordered[n_good:]] or good

    def _kde_log_prob(val: Any, obs_vals: List[Any], spec: Any) -> float:
        if isinstance(spec, list) or (isinstance(spec, dict) and str(spec.get("type", "choice")).lower() in ("choice", "grid", "categorical")):
            choices = spec if isinstance(spec, list) else (spec.get("values") or spec.get("choices") or [])
            k_cat = max(1, len(choices))
            cnt = sum(1 for x in obs_vals if x == val)
            return math.log((cnt + 1.0) / (len(obs_vals) + k_cat))
        if isinstance(spec, dict) and str(spec.get("type", "")).lower() in ("uniform", "log_uniform", "int_range"):
            stype = str(spec["type"]).lower()
            to_x = (lambda z: math.log(max(1e-12, float(z)))) if stype == "log_uniform" else (lambda z: float(z))
            lo_x = to_x(spec["low"])
            hi_x = to_x(spec["high"])
            span = max(1e-6, hi_x - lo_x)
            xv = to_x(val)
            xs = [to_x(o) for o in obs_vals if o is not None]
            if not xs:
                return 0.0
            mean_x = sum(xs) / len(xs)
            var_x = sum((o - mean_x) ** 2 for o in xs) / max(1, len(xs))
            bw = max(span * 0.08, math.sqrt(var_x) * (len(xs) ** -0.2) * 1.06)
            density = sum(math.exp(-0.5 * ((xv - o) / bw) ** 2) for o in xs) / (len(xs) * bw * math.sqrt(2 * math.pi))
            return math.log(max(1e-12, density))
        return 0.0

    # Generate candidate points (mix of perturbations around good trials + uniform exploration)
    best_cand = None
    best_score = -1e18
    for idx in range(n_candidates):
        if idx < n_candidates // 2:
            # Perturb a random good point
            base = dict(rng.choice(good))
            cand = dict(base)
            for k, spec in search_space.items():
                if isinstance(spec, dict) and str(spec.get("type", "")).lower() in ("uniform", "log_uniform", "int_range"):
                    stype = str(spec["type"]).lower()
                    if stype == "log_uniform":
                        lo, hi = math.log(max(1e-12, float(spec["low"]))), math.log(max(1e-12, float(spec["high"])))
                        cur = math.log(max(1e-12, float(base.get(k, math.exp((lo + hi) / 2)))))
                        nv = max(lo, min(hi, rng.gauss(cur, (hi - lo) * 0.15)))
                        cand[k] = float(math.exp(nv))
                    elif stype == "uniform":
                        lo, hi = float(spec["low"]), float(spec["high"])
                        cur = float(base.get(k, (lo + hi) / 2))
                        cand[k] = max(lo, min(hi, rng.gauss(cur, (hi - lo) * 0.15)))
                    elif stype == "int_range":
                        lo, hi = int(spec["low"]), int(spec["high"])
                        step = max(1, int(spec.get("step", 1)))
                        cur = int(base.get(k, (lo + hi) // 2))
                        nv = int(round(max(lo, min(hi, rng.gauss(cur, max(1.0, (hi - lo) * 0.2))))))
                        cand[k] = lo + ((nv - lo) // step) * step
                elif rng.random() < 0.3:
                    cand[k] = _sample_random_point({k: spec}, rng)[k]
        else:
            cand = _sample_random_point(search_space, rng)

        log_l = 0.0
        log_g = 0.0
        for k, spec in search_space.items():
            log_l += _kde_log_prob(cand.get(k), [p.get(k) for p in good], spec)
            log_g += _kde_log_prob(cand.get(k), [p.get(k) for p in bad], spec)
        score = log_l - log_g
        if score > best_score:
            best_score = score
            best_cand = cand
    return best_cand or _sample_random_point(search_space, rng)


def evaluate_asha_pruning(
    step: int,
    metric: float,
    goal: str,
    historical_metrics_at_step: List[float],
    asha_cfg: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Asynchronous Successive Halving (ASHA) rung check."""
    if not asha_cfg or not asha_cfg.get("enabled", True):
        return {"shouldPrune": False, "reason": "asha_disabled"}
    min_rung = max(1, int(asha_cfg.get("min_rung", 10)))
    rf = max(2, int(asha_cfg.get("reduction_factor", 3)))
    min_trials_for_rung = max(3, int(asha_cfg.get("min_trials_at_rung", rf)))
    if step < min_rung:
        return {"shouldPrune": False, "reason": "below_min_rung"}

    # Check if step sits on or near an exponential rung: min_rung * rf^k
    ratio = step / float(min_rung)
    k = round(math.log(max(1.0, ratio), rf))
    rung_step = int(round(min_rung * (rf ** max(0, k))))
    if abs(step - rung_step) > max(1, int(rung_step * 0.05)) and step != rung_step:
        return {"shouldPrune": False, "reason": "not_a_rung_step", "nearestRung": rung_step}

    all_vals = list(historical_metrics_at_step) + [float(metric)]
    if len(all_vals) < min_trials_for_rung:
        return {"shouldPrune": False, "reason": "insufficient_rung_history", "rungSamples": len(all_vals)}

    maximize = str(goal or "minimize").lower() == "maximize"
    sorted_vals = sorted(all_vals, reverse=maximize)
    keep_count = max(1, int(math.ceil(len(sorted_vals) / float(rf))))
    cutoff = sorted_vals[keep_count - 1]
    should_prune = (metric < cutoff) if maximize else (metric > cutoff)
    rank = sorted_vals.index(float(metric)) + 1
    return {
        "shouldPrune": bool(should_prune),
        "rungStep": rung_step,
        "rungSamples": len(all_vals),
        "rank": rank,
        "keepTop": keep_count,
        "cutoff": cutoff,
    }


# ---------------------------------------------------------------------------
# 4. RL Reward Verifier & GRPO Group-Normalized Advantage Computation
# ---------------------------------------------------------------------------

def score_verifiable_reward(completion: str, reference: Any, reward_spec: Optional[Dict[str, Any]] = None) -> float:
    """Built-in rule/verifiable reward scorer for LLM RL (exact / boxed / regex / numeric)."""
    spec = reward_spec or {}
    rtype = str(spec.get("type") or "exact_or_boxed").lower()
    text = str(completion or "").strip()
    ref = str(reference or "").strip()

    if rtype == "regex_match":
        pattern = str(spec.get("pattern") or ref)
        return 1.0 if (pattern and re.search(pattern, text)) else 0.0

    # Extract \boxed{...} or #### <answer> if present
    extracted = text
    m_boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m_boxed:
        extracted = m_boxed[-1].strip()
    else:
        m_hash = re.search(r"####\s*([^\n]+)", text)
        if m_hash:
            extracted = m_hash.group(1).strip()

    if rtype == "numeric":
        try:
            a = float(re.sub(r"[,$\s]", "", extracted))
            b = float(re.sub(r"[,$\s]", "", ref))
            return 1.0 if abs(a - b) <= float(spec.get("tol", 1e-4)) else 0.0
        except Exception:
            return 0.0

    if not ref:
        return 0.0
    if extracted.lower() == ref.lower():
        return 1.0
    if ref.lower() in extracted.lower():
        return 0.5
    return 0.0


def compute_grpo_advantages(rewards: Sequence[float], eps: float = 1e-8) -> List[float]:
    """GRPO group-relative advantage: A_i = (r_i - mean(r)) / (std(r) + eps)."""
    vals = [float(r) for r in rewards]
    if not vals:
        return []
    mean_r = sum(vals) / len(vals)
    var_r = sum((r - mean_r) ** 2 for r in vals) / len(vals)
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0 for _ in vals]
    return [round((r - mean_r) / (std_r + eps), 6) for r in vals]


# ---------------------------------------------------------------------------
# 5. Bounded-RAM Pipeline Activation & Gradient Relay (Leverages 200GB RAM!)
# ---------------------------------------------------------------------------

class ActivationRelayBuffer:
    """Thread-safe, bounded-RAM key-value ring buffer with long-polling for 700B+ Pipeline Stages."""

    def __init__(self, max_bytes: int, ttl_s: float = DEFAULT_RELAY_TTL_S):
        self.max_bytes = max(16 * 1024 * 1024, int(max_bytes))
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._items: "collections.OrderedDict[str, Dict[str, Any]]" = collections.OrderedDict()
        self._used_bytes = 0
        self._stats = {"puts": 0, "gets": 0, "evictions": 0, "bytesPut": 0}

    def _evict_locked(self, needed: int = 0) -> None:
        now = time.time()
        # Evict expired first
        expired = [k for k, v in self._items.items() if now - v["ts"] > self.ttl_s]
        for k in expired:
            v = self._items.pop(k)
            self._used_bytes -= len(v["data"])
            self._stats["evictions"] += 1
        # Evict oldest LRU if over RAM cap
        while self._items and (self._used_bytes + needed > self.max_bytes):
            _, v = self._items.popitem(last=False)
            self._used_bytes -= len(v["data"])
            self._stats["evictions"] += 1

    def put(self, key: str, data: bytes, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._cond:
            if key in self._items:
                old = self._items.pop(key)
                self._used_bytes -= len(old["data"])
            self._evict_locked(len(data))
            if len(data) > self.max_bytes:
                raise MemoryError(f"Tensor payload ({len(data)}B) exceeds relay max_bytes ({self.max_bytes}B)")
            self._items[key] = {"data": data, "meta": dict(meta or {}), "ts": time.time()}
            self._used_bytes += len(data)
            self._stats["puts"] += 1
            self._stats["bytesPut"] += len(data)
            self._cond.notify_all()
            return {"key": key, "sizeBytes": len(data), "usedBytes": self._used_bytes}

    def get(self, key: str, wait_s: float = 0.0, consume: bool = True) -> Optional[Dict[str, Any]]:
        deadline = time.time() + max(0.0, float(wait_s))
        with self._cond:
            while True:
                self._evict_locked(0)
                if key in self._items:
                    item = self._items.pop(key) if consume else self._items[key]
                    if consume:
                        self._used_bytes -= len(item["data"])
                    self._stats["gets"] += 1
                    return item
                rem = deadline - time.time()
                if rem <= 0:
                    return None
                self._cond.wait(timeout=min(1.0, rem))

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            self._evict_locked(0)
            return {
                "bufferedTensors": len(self._items),
                "usedBytes": self._used_bytes,
                "usedGb": round(self._used_bytes / (1024 ** 3), 4),
                "maxGb": round(self.max_bytes / (1024 ** 3), 2),
                **self._stats,
            }

# ---------------------------------------------------------------------------
# 6. Persistent HubStore (SQLite WAL + Streaming Disk Artifacts + Engines)
# ---------------------------------------------------------------------------

class HubStore:
    def __init__(
        self,
        data_dir: Path,
        *,
        heartbeat_timeout_s: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
        relay_max_ram_gb: float = DEFAULT_RELAY_MAX_RAM_GB,
    ):
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = self.data_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.diloco_dir = self.data_dir / "diloco"
        self.diloco_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "hub.sqlite3"
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self.relay = ActivationRelayBuffer(max_bytes=int(relay_max_ram_gb * (1024 ** 3)))
        self._lock = threading.RLock()
        self._rng = random.Random()
        self._init_db()

    @contextlib.contextmanager
    def _conn(self):
        conn = getattr(self, "_db", None)
        if conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._db = conn
        with conn:
            yield conn

    def close(self) -> None:
        with self._lock:
            conn = getattr(self, "_db", None)
            if conn is not None:
                try:
                    conn.close()
                finally:
                    self._db = None

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workers (
                    worker_id TEXT PRIMARY KEY,
                    account TEXT,
                    role TEXT,
                    run_id TEXT,
                    gpu_name TEXT,
                    vram_gb REAL,
                    hostname TEXT,
                    status TEXT,
                    desired_action TEXT DEFAULT 'continue',
                    gpu_util REAL DEFAULT 0.0,
                    meta_json TEXT,
                    registered_at REAL,
                    last_heartbeat REAL
                );
                CREATE TABLE IF NOT EXISTS diloco_runs (
                    run_id TEXT PRIMARY KEY,
                    name TEXT,
                    mode TEXT,
                    config_json TEXT,
                    round_id INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'active',
                    metrics_json TEXT DEFAULT '[]',
                    created_at REAL,
                    updated_at REAL
                );
                CREATE TABLE IF NOT EXISTS diloco_deltas (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    round_id INTEGER,
                    shard_name TEXT,
                    worker_id TEXT,
                    base_round INTEGER,
                    weight REAL,
                    dtype TEXT,
                    scale REAL,
                    delta_path TEXT,
                    metrics_json TEXT,
                    created_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_diloco_deltas_rrs ON diloco_deltas(run_id, round_id, shard_name);

                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    run_id TEXT PRIMARY KEY,
                    name TEXT,
                    config_json TEXT,
                    stages_json TEXT,
                    current_step INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'active',
                    metrics_json TEXT DEFAULT '[]',
                    created_at REAL,
                    updated_at REAL
                );

                CREATE TABLE IF NOT EXISTS sweeps (
                    sweep_id TEXT PRIMARY KEY,
                    name TEXT,
                    config_json TEXT,
                    grid_queue_json TEXT,
                    status TEXT DEFAULT 'active',
                    created_at REAL,
                    updated_at REAL
                );
                CREATE TABLE IF NOT EXISTS sweep_trials (
                    trial_id TEXT PRIMARY KEY,
                    sweep_id TEXT,
                    seq INTEGER,
                    params_json TEXT,
                    status TEXT,
                    worker_id TEXT,
                    lease_expires_at REAL,
                    metric REAL,
                    history_json TEXT DEFAULT '[]',
                    artifact_key TEXT,
                    error TEXT,
                    created_at REAL,
                    updated_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_sweep_trials_sw ON sweep_trials(sweep_id, status);

                CREATE TABLE IF NOT EXISTS rl_runs (
                    run_id TEXT PRIMARY KEY,
                    name TEXT,
                    mode TEXT,
                    algorithm TEXT,
                    config_json TEXT,
                    policy_version INTEGER DEFAULT 0,
                    policy_artifact_key TEXT,
                    status TEXT DEFAULT 'active',
                    stats_json TEXT DEFAULT '{}',
                    created_at REAL,
                    updated_at REAL
                );
                CREATE TABLE IF NOT EXISTS rl_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    payload_json TEXT,
                    status TEXT DEFAULT 'pending',
                    worker_id TEXT,
                    lease_expires_at REAL,
                    assigned_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_rl_tasks_rs ON rl_tasks(run_id, status);

                CREATE TABLE IF NOT EXISTS rl_trajectories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    worker_id TEXT,
                    policy_version INTEGER,
                    reward_mean REAL,
                    sample_count INTEGER,
                    payload_json TEXT,
                    artifact_key TEXT,
                    consumed INTEGER DEFAULT 0,
                    created_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_rl_traj_rc ON rl_trajectories(run_id, consumed, policy_version);
                """
            )

    # ---------------- Workers ----------------
    def register_worker(self, data: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        wid = str(data.get("worker_id") or data.get("workerId") or f"w-{secrets.token_hex(4)}")
        account = str(data.get("account") or "")
        role = str(data.get("role") or "general")
        run_id = str(data.get("run_id") or data.get("runId") or "")
        gpu_name = str(data.get("gpu_name") or data.get("gpuName") or "CPU")
        vram_gb = float(data.get("vram_gb") or data.get("vramGb") or 0.0)
        hostname = str(data.get("hostname") or "")
        meta = dict(data.get("meta") or {})
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO workers (worker_id, account, role, run_id, gpu_name, vram_gb, hostname, status, desired_action, gpu_util, meta_json, registered_at, last_heartbeat)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'online', 'continue', 0.0, ?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    account=excluded.account, role=excluded.role, run_id=excluded.run_id,
                    gpu_name=excluded.gpu_name, vram_gb=excluded.vram_gb, hostname=excluded.hostname,
                    status='online', desired_action='continue', meta_json=excluded.meta_json,
                    last_heartbeat=excluded.last_heartbeat
                """,
                (wid, account, role, run_id, gpu_name, vram_gb, hostname, _json_dumps(meta), now, now),
            )
        return {
            "ok": True,
            "workerId": wid,
            "status": "online",
            "desiredAction": "continue",
            "serverTime": _utc_iso(now),
        }

    def heartbeat_worker(self, data: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        wid = str(data.get("worker_id") or data.get("workerId") or "")
        if not wid:
            raise ValueError("worker_id is required")
        gpu_util = float(data.get("gpu_util") or data.get("gpuUtil") or 0.0)
        status = str(data.get("status") or "online")
        extra_meta = data.get("meta") if isinstance(data.get("meta"), dict) else None
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM workers WHERE worker_id = ?", (wid,)).fetchone()
            if not row:
                return self.register_worker(data)
            meta = json.loads(row["meta_json"] or "{}")
            if extra_meta:
                meta.update(extra_meta)
            conn.execute(
                "UPDATE workers SET status = ?, gpu_util = ?, meta_json = ?, last_heartbeat = ? WHERE worker_id = ?",
                (status, gpu_util, _json_dumps(meta), now, wid),
            )
            desired = row["desired_action"] or "continue"
            return {"ok": True, "workerId": wid, "desiredAction": desired, "serverTime": _utc_iso(now)}

    def set_worker_action(self, worker_id: str, action: str) -> Dict[str, Any]:
        act = str(action or "drain").lower()
        if act not in ("continue", "drain", "stop"):
            raise ValueError("action must be continue, drain, or stop")
        with self._lock, self._conn() as conn:
            cur = conn.execute("UPDATE workers SET desired_action = ? WHERE worker_id = ?", (act, worker_id))
            if cur.rowcount == 0:
                raise KeyError(f"Worker not found: {worker_id}")
        return {"ok": True, "workerId": worker_id, "desiredAction": act}

    def sweep_stale_workers(self) -> List[str]:
        """Mark workers without recent heartbeats as lost and release their leases."""
        cutoff = _utc_now() - self.heartbeat_timeout_s
        lost_ids: List[str] = []
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT worker_id FROM workers WHERE status = 'online' AND last_heartbeat < ?",
                (cutoff,),
            ).fetchall()
            lost_ids = [r["worker_id"] for r in rows]
            if lost_ids:
                conn.executemany("UPDATE workers SET status = 'lost' WHERE worker_id = ?", [(w,) for w in lost_ids])
                # Re-queue expired sweep trials held by lost workers
                conn.executemany(
                    "UPDATE sweep_trials SET status = 'pending', worker_id = NULL, lease_expires_at = NULL WHERE status = 'running' AND worker_id = ?",
                    [(w,) for w in lost_ids],
                )
                conn.executemany(
                    "UPDATE rl_tasks SET status = 'pending', worker_id = NULL, lease_expires_at = NULL WHERE status = 'claimed' AND worker_id = ?",
                    [(w,) for w in lost_ids],
                )
        return lost_ids

    def list_workers(self, role: Optional[str] = None, only_online: bool = False) -> List[Dict[str, Any]]:
        self.sweep_stale_workers()
        now = _utc_now()
        with self._lock, self._conn() as conn:
            q = "SELECT * FROM workers WHERE 1=1"
            params: List[Any] = []
            if role:
                q += " AND role = ?"
                params.append(role)
            if only_online:
                q += " AND status = 'online'"
            q += " ORDER BY last_heartbeat DESC"
            rows = conn.execute(q, params).fetchall()
        out = []
        for r in rows:
            out.append({
                "workerId": r["worker_id"],
                "account": r["account"],
                "role": r["role"],
                "runId": r["run_id"],
                "gpuName": r["gpu_name"],
                "vramGb": r["vram_gb"],
                "hostname": r["hostname"],
                "status": r["status"],
                "desiredAction": r["desired_action"],
                "gpuUtil": r["gpu_util"],
                "ageSeconds": round(max(0.0, now - float(r["last_heartbeat"] or 0.0)), 1),
                "meta": json.loads(r["meta_json"] or "{}"),
            })
        return out

    # ---------------- Artifacts ----------------
    def artifact_path(self, key: str) -> Path:
        rel = _safe_rel_key(key)
        p = (self.artifacts_dir / rel).resolve()
        if not str(p).startswith(str(self.artifacts_dir)):
            raise ValueError("Path escapes artifacts root")
        return p

    def list_artifacts(self, prefix: str = "") -> List[Dict[str, Any]]:
        base = self.artifacts_dir
        if prefix:
            rel = _safe_rel_key(prefix)
            base = (self.artifacts_dir / rel).resolve()
            if not base.exists():
                return []
        items: List[Dict[str, Any]] = []
        for root, _, files in os.walk(base):
            for fn in files:
                if fn.endswith(".tmp"):
                    continue
                fp = Path(root) / fn
                rel_key = fp.relative_to(self.artifacts_dir).as_posix()
                st = fp.stat()
                items.append({
                    "key": rel_key,
                    "sizeBytes": st.st_size,
                    "modifiedAt": _utc_iso(st.st_mtime),
                })
        items.sort(key=lambda x: x["key"])
        return items

    # ---------------- DiLoCo / Streaming Layer-Wise Aggregator ----------------
    def create_diloco_run(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        run_id = str(spec.get("run_id") or spec.get("runId") or f"diloco-{secrets.token_hex(4)}")
        mode = str(spec.get("mode") or "diloco_lora").lower()
        if mode not in ("diloco_lora", "diloco_full"):
            raise ValueError("mode must be diloco_lora or diloco_full")
        cfg = {
            "modelName": str(spec.get("model_name") or spec.get("modelName") or ""),
            "innerSteps": max(1, int(spec.get("inner_steps") or spec.get("innerSteps") or 100)),
            "quorum": max(1, int(spec.get("quorum") or 2)),
            "outerLr": float(spec.get("outer_lr") if spec.get("outer_lr") is not None else spec.get("outerLr", 0.7)),
            "outerMomentum": float(spec.get("outer_momentum") if spec.get("outer_momentum") is not None else spec.get("outerMomentum", 0.9)),
            "nesterov": bool(spec.get("nesterov", True)),
            "asyncMode": bool(spec.get("async_mode") or spec.get("asyncMode") or False),
            "maxStaleness": max(0, int(spec.get("max_staleness") if spec.get("max_staleness") is not None else 4)),
            "compression": str(spec.get("compression") or "fp16").lower(),
            "shards": list(spec.get("shards") or ["lora_adapter"]),
            "loraRank": int(spec.get("lora_rank") or spec.get("loraRank") or 32),
        }
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO diloco_runs (run_id, name, mode, config_json, round_id, status, metrics_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, 'active', '[]', ?, ?)
                """,
                (run_id, str(spec.get("name") or run_id), mode, _json_dumps(cfg), now, now),
            )
        (self.diloco_dir / run_id).mkdir(parents=True, exist_ok=True)
        return self.get_diloco_run(run_id)

    def get_diloco_run(self, run_id: str) -> Dict[str, Any]:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM diloco_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"DiLoCo run not found: {run_id}")
            cfg = json.loads(row["config_json"])
            round_id = int(row["round_id"])
            pending = conn.execute(
                "SELECT shard_name, COUNT(DISTINCT worker_id) AS cnt FROM diloco_deltas WHERE run_id = ? AND round_id = ? GROUP BY shard_name",
                (run_id, round_id),
            ).fetchall()
            pending_map = {r["shard_name"]: int(r["cnt"]) for r in pending}
            metrics = json.loads(row["metrics_json"] or "[]")
        return {
            "ok": True,
            "runId": row["run_id"],
            "name": row["name"],
            "mode": row["mode"],
            "status": row["status"],
            "roundId": round_id,
            "config": cfg,
            "pendingDeltasByShard": pending_map,
            "recentRounds": metrics[-10:],
            "updatedAt": _utc_iso(row["updated_at"]),
        }

    def _diloco_shard_paths(self, run_id: str, shard_name: str) -> Tuple[Path, Path]:
        safe_s = re.sub(r"[^A-Za-z0-9._\-]", "_", shard_name)
        rdir = self.diloco_dir / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        return rdir / f"global_{safe_s}.f32", rdir / f"momentum_{safe_s}.f32"

    def set_diloco_initial_shard(self, run_id: str, shard_name: str, raw_bytes: bytes, dtype: str = "float32", scale: float = 1.0) -> Dict[str, Any]:
        vec = decode_tensor_bytes(raw_bytes, dtype=dtype, scale=scale)
        g_bytes, meta = encode_tensor_bytes(vec, dtype="float32")
        g_path, _ = self._diloco_shard_paths(run_id, shard_name)
        g_path.write_bytes(g_bytes)
        return {"ok": True, "runId": run_id, "shardName": shard_name, "length": meta["length"], "bytes": len(g_bytes)}

    def get_diloco_global_shard(self, run_id: str, shard_name: str, dtype: str = "float32") -> Tuple[bytes, Dict[str, Any]]:
        with self._lock:
            run = self.get_diloco_run(run_id)
            g_path, _ = self._diloco_shard_paths(run_id, shard_name)
            if not g_path.is_file():
                raise KeyError(f"Global shard not initialized yet: {run_id}/{shard_name}")
            raw_f32 = g_path.read_bytes()
        if dtype != "float32":
            vec = decode_tensor_bytes(raw_f32, dtype="float32")
            out_bytes, meta = encode_tensor_bytes(vec, dtype=dtype)
        else:
            out_bytes = raw_f32
            meta = {"dtype": "float32", "scale": 1.0, "length": len(raw_f32) // 4}
        meta["roundId"] = run["roundId"]
        return out_bytes, meta

    def submit_diloco_delta(
        self,
        run_id: str,
        *,
        worker_id: str,
        shard_name: str,
        base_round: int,
        raw_bytes: bytes,
        dtype: str = "float32",
        scale: float = 1.0,
        weight: float = 1.0,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Accept a worker's pseudo-gradient delta (theta_global - theta_local) and aggregate via Nesterov."""
        now = _utc_now()
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM diloco_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"DiLoCo run not found: {run_id}")
            cfg = json.loads(row["config_json"])
            cur_round = int(row["round_id"])
            async_mode = bool(cfg.get("asyncMode", False))
            max_stale = int(cfg.get("maxStaleness", 4))
            staleness = max(0, cur_round - int(base_round))
            if staleness > max_stale:
                return {
                    "ok": False,
                    "rejected": True,
                    "reason": f"delta too stale (base_round={base_round}, current_round={cur_round}, max_staleness={max_stale})",
                    "currentRound": cur_round,
                }

            eff_weight = max(1e-4, float(weight)) / (1.0 + staleness) if async_mode else max(1e-4, float(weight))
            safe_s = re.sub(r"[^A-Za-z0-9._\-]", "_", shard_name)
            d_file = self.diloco_dir / run_id / f"delta_r{cur_round}_{safe_s}_{re.sub(r'[^A-Za-z0-9_-]', '_', worker_id)}_{secrets.token_hex(3)}.bin"
            d_file.write_bytes(raw_bytes)
            conn.execute(
                """
                INSERT INTO diloco_deltas (run_id, round_id, shard_name, worker_id, base_round, weight, dtype, scale, delta_path, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, cur_round, shard_name, worker_id, int(base_round), eff_weight, dtype, float(scale), str(d_file), _json_dumps(metrics or {}), now),
            )

            # Check if quorum reached (or immediate step in async_mode)
            target_quorum = 1 if async_mode else max(1, int(cfg.get("quorum", 2)))
            rows = conn.execute(
                "SELECT * FROM diloco_deltas WHERE run_id = ? AND round_id = ? AND shard_name = ?",
                (run_id, cur_round, shard_name),
            ).fetchall()
            distinct_workers = {r["worker_id"] for r in rows}
            aggregated_shard = False
            advanced_round = False

            if len(distinct_workers) >= target_quorum:
                # Stream-aggregate this shard using bounded memory
                decoded_items = []
                loss_vals = []
                for r in rows:
                    p = Path(r["delta_path"])
                    if p.is_file():
                        vec = decode_tensor_bytes(p.read_bytes(), dtype=r["dtype"], scale=float(r["scale"] or 1.0))
                        decoded_items.append((vec, float(r["weight"] or 1.0)))
                    m = json.loads(r["metrics_json"] or "{}")
                    if isinstance(m.get("loss"), (int, float)):
                        loss_vals.append(float(m["loss"]))

                if decoded_items:
                    avg_delta = _weighted_average_tensors(decoded_items)
                    g_path, m_path = self._diloco_shard_paths(run_id, shard_name)
                    theta = decode_tensor_bytes(g_path.read_bytes(), dtype="float32") if g_path.is_file() else None
                    mom = decode_tensor_bytes(m_path.read_bytes(), dtype="float32") if m_path.is_file() else None
                    new_theta, new_mom = _apply_nesterov_step(
                        theta,
                        mom,
                        avg_delta,
                        outer_lr=float(cfg.get("outerLr", 0.7)),
                        outer_momentum=float(cfg.get("outerMomentum", 0.9)),
                        nesterov=bool(cfg.get("nesterov", True)),
                    )
                    g_bytes, _ = encode_tensor_bytes(new_theta, dtype="float32")
                    m_bytes, _ = encode_tensor_bytes(new_mom, dtype="float32")
                    g_path.write_bytes(g_bytes)
                    m_path.write_bytes(m_bytes)
                    aggregated_shard = True

                # Clean up processed delta files to keep disk tidy
                for r in rows:
                    try:
                        Path(r["delta_path"]).unlink(missing_ok=True)
                    except Exception:
                        pass

                # Record shard completion; if all configured shards in this round are aggregated, bump round_id
                expected_shards = list(cfg.get("shards") or [shard_name])
                if shard_name not in expected_shards:
                    expected_shards.append(shard_name)
                    cfg["shards"] = expected_shards
                done_shards = set(cfg.get("_roundDoneShards") or [])
                done_shards.add(shard_name)
                if set(expected_shards).issubset(done_shards):
                    cur_round += 1
                    advanced_round = True
                    cfg["_roundDoneShards"] = []
                    hist = json.loads(row["metrics_json"] or "[]")
                    hist.append({
                        "roundId": cur_round,
                        "workers": sorted(distinct_workers),
                        "avgLoss": round(sum(loss_vals) / len(loss_vals), 6) if loss_vals else None,
                        "timestamp": _utc_iso(now),
                    })
                    hist = hist[-200:]
                    conn.execute(
                        "UPDATE diloco_runs SET round_id = ?, config_json = ?, metrics_json = ?, updated_at = ? WHERE run_id = ?",
                        (cur_round, _json_dumps(cfg), _json_dumps(hist), now, run_id),
                    )
                else:
                    cfg["_roundDoneShards"] = sorted(done_shards)
                    conn.execute(
                        "UPDATE diloco_runs SET config_json = ?, updated_at = ? WHERE run_id = ?",
                        (_json_dumps(cfg), now, run_id),
                    )

            return {
                "ok": True,
                "runId": run_id,
                "shardName": shard_name,
                "accepted": True,
                "aggregatedShard": aggregated_shard,
                "advancedRound": advanced_round,
                "currentRound": cur_round,
                "contributorsThisRound": len(distinct_workers),
                "quorum": target_quorum,
            }
    # ---------------- 700B+ Pipeline Parallelism Coordinator ----------------
    def create_pipeline_run(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        run_id = str(spec.get("run_id") or spec.get("runId") or f"pp-{secrets.token_hex(4)}")
        params_b = float(spec.get("params_b") or spec.get("paramsB") or 700.0)
        method = str(spec.get("method") or "qlora").lower()
        quant = str(spec.get("quantization") or ("nf4" if method == "qlora" else "bf16")).lower()
        arch = _infer_llm_arch(params_b)
        num_layers = int(spec.get("num_layers") or spec.get("numLayers") or arch["num_layers"])
        hidden_size = int(spec.get("hidden_size") or spec.get("hiddenSize") or arch["hidden_size"])
        workers = list(spec.get("workers") or [])
        if not workers:
            online = self.list_workers(role="pipeline_stage", only_online=True)
            workers = [{"worker_id": w["workerId"], "gpu_name": w["gpuName"], "vram_gb": w["vramGb"]} for w in online]
        if not workers and spec.get("num_stages"):
            n_st = max(1, int(spec["num_stages"]))
            default_vram = float(spec.get("stage_vram_gb") or 80.0)
            workers = [{"worker_id": None, "gpu_name": f"StageSlot-{i}", "vram_gb": default_vram} for i in range(n_st)]

        plan = estimate_llm_cluster_plan(
            params_b=params_b,
            method=method,
            quantization=quant,
            workers=workers,
            num_layers=num_layers,
            hidden_size=hidden_size,
            lora_rank=int(spec.get("lora_rank") or 32),
            seq_len=int(spec.get("seq_len") or 2048),
            micro_batch_size=int(spec.get("micro_batch_size") or 1),
            hub_ram_gb=float(spec.get("hub_ram_gb") or 200.0),
        )
        stages = plan.get("stages") or []
        if not stages:
            stages = [{
                "stage_id": 0,
                "worker_id": workers[0]["worker_id"] if workers else None,
                "gpu_name": workers[0]["gpu_name"] if workers else "pending",
                "vram_gb": workers[0]["vram_gb"] if workers else 80.0,
                "start_layer": 0,
                "end_layer": num_layers,
                "num_layers": num_layers,
                "has_embedding": True,
                "has_lm_head": True,
                "estimated_vram_gb": plan["vramEstimateGb"]["totalRequiredGb"],
                "fits_vram": True,
            }]
        for st in stages:
            st.setdefault("checkpoint_artifact_key", None)
            st.setdefault("status", "assigned" if st.get("worker_id") else "unassigned")

        cfg = {
            "modelName": str(spec.get("model_name") or spec.get("modelName") or f"llm-{params_b:g}B"),
            "paramsB": params_b,
            "method": method,
            "quantization": quant,
            "numLayers": num_layers,
            "hiddenSize": hidden_size,
            "loraRank": int(spec.get("lora_rank") or 32),
            "microBatches": max(1, int(spec.get("micro_batches") or spec.get("microBatches") or 8)),
            "schedule": str(spec.get("schedule") or "1f1b").lower(),
            "activationDtype": str(spec.get("activation_dtype") or spec.get("activationDtype") or "int8_quant").lower(),
            "plan": plan,
        }
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO pipeline_runs (run_id, name, config_json, stages_json, current_step, status, metrics_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, 'active', '[]', ?, ?)
                """,
                (run_id, str(spec.get("name") or run_id), _json_dumps(cfg), _json_dumps(stages), now, now),
            )
        return self.get_pipeline_run(run_id)

    def get_pipeline_run(self, run_id: str) -> Dict[str, Any]:
        self.sweep_stale_workers()
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM pipeline_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"Pipeline run not found: {run_id}")
            cfg = json.loads(row["config_json"])
            stages = json.loads(row["stages_json"])
            w_rows = conn.execute("SELECT worker_id, status FROM workers").fetchall()
            w_status = {r["worker_id"]: r["status"] for r in w_rows}
            for st in stages:
                wid = st.get("worker_id")
                st["worker_online"] = bool(wid and (wid not in w_status or w_status[wid] == "online"))
            metrics = json.loads(row["metrics_json"] or "[]")
        return {
            "ok": True,
            "runId": row["run_id"],
            "name": row["name"],
            "status": row["status"],
            "currentStep": int(row["current_step"]),
            "config": cfg,
            "stages": stages,
            "recentSteps": metrics[-20:],
            "relayStats": self.relay.stats(),
            "updatedAt": _utc_iso(row["updated_at"]),
        }

    def claim_pipeline_stage(self, run_id: str, worker_id: str, preferred_stage_id: Optional[int] = None) -> Dict[str, Any]:
        """Claim an unassigned or lost pipeline stage (supports hot-swap recovery on Colab preemption)."""
        self.sweep_stale_workers()
        now = _utc_now()
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM pipeline_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"Pipeline run not found: {run_id}")
            stages = json.loads(row["stages_json"])
            cfg = json.loads(row["config_json"])
            w_rows = conn.execute("SELECT worker_id, status, gpu_name, vram_gb FROM workers").fetchall()
            w_map = {r["worker_id"]: dict(r) for r in w_rows}

            chosen = None
            if preferred_stage_id is not None:
                for st in stages:
                    if int(st["stage_id"]) == int(preferred_stage_id):
                        chosen = st
                        break
            if chosen is None:
                for st in stages:
                    if st.get("worker_id") == worker_id:
                        chosen = st
                        break
            if chosen is None:
                for st in stages:
                    wid = st.get("worker_id")
                    if not wid or (wid in w_map and w_map[wid]["status"] != "online"):
                        chosen = st
                        break
            if chosen is None:
                return {"ok": False, "error": "All pipeline stages currently occupied by online workers", "stages": stages}

            chosen["worker_id"] = worker_id
            chosen["status"] = "assigned"
            if worker_id in w_map:
                chosen["gpu_name"] = w_map[worker_id]["gpu_name"]
                chosen["vram_gb"] = w_map[worker_id]["vram_gb"]
            conn.execute(
                "UPDATE pipeline_runs SET stages_json = ?, updated_at = ? WHERE run_id = ?",
                (_json_dumps(stages), now, run_id),
            )
        sid = int(chosen["stage_id"])
        return {
            "ok": True,
            "runId": run_id,
            "stage": chosen,
            "totalStages": len(stages),
            "upstreamStageId": sid - 1 if sid > 0 else None,
            "downstreamStageId": sid + 1 if sid + 1 < len(stages) else None,
            "currentStep": int(row["current_step"]),
            "microBatches": cfg.get("microBatches", 8),
            "activationDtype": cfg.get("activationDtype", "int8_quant"),
        }

    def record_pipeline_step(self, run_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM pipeline_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"Pipeline run not found: {run_id}")
            stages = json.loads(row["stages_json"])
            step = max(int(row["current_step"]), int(data.get("step") or (int(row["current_step"]) + 1)))
            stage_id = data.get("stage_id")
            ckpt_key = data.get("checkpoint_artifact_key")
            if stage_id is not None and ckpt_key:
                for st in stages:
                    if int(st["stage_id"]) == int(stage_id):
                        st["checkpoint_artifact_key"] = str(ckpt_key)
            hist = json.loads(row["metrics_json"] or "[]")
            if data.get("loss") is not None or data.get("is_final_stage"):
                hist.append({
                    "step": step,
                    "loss": data.get("loss"),
                    "tokensPerSec": data.get("tokens_per_sec"),
                    "timestamp": _utc_iso(now),
                })
                hist = hist[-300:]
            conn.execute(
                "UPDATE pipeline_runs SET current_step = ?, stages_json = ?, metrics_json = ?, updated_at = ? WHERE run_id = ?",
                (step, _json_dumps(stages), _json_dumps(hist), now, run_id),
            )
        return {"ok": True, "runId": run_id, "currentStep": step}

    # ---------------- Massive Hyperparameter Sweep Engine ----------------
    def create_sweep(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        sweep_id = str(spec.get("sweep_id") or spec.get("sweepId") or f"sweep-{secrets.token_hex(4)}")
        strategy = str(spec.get("strategy") or "tpe").lower()
        if strategy not in ("grid", "random", "tpe"):
            raise ValueError("strategy must be one of: grid, random, tpe")
        search_space = dict(spec.get("search_space") or spec.get("searchSpace") or {})
        if not search_space:
            raise ValueError("search_space must be a non-empty object")
        max_trials = max(1, int(spec.get("max_trials") or spec.get("maxTrials") or 50))
        grid_queue = _expand_grid_space(search_space, limit=max_trials) if strategy == "grid" else []
        if strategy == "grid" and grid_queue:
            max_trials = min(max_trials, len(grid_queue))
        cfg = {
            "strategy": strategy,
            "searchSpace": search_space,
            "metricName": str(spec.get("metric_name") or spec.get("metricName") or "val_loss"),
            "goal": str(spec.get("goal") or "minimize").lower(),
            "maxTrials": max_trials,
            "leaseTimeoutS": max(30, int(spec.get("lease_timeout_s") or spec.get("leaseTimeoutS") or 600)),
            "startupTrials": max(2, int(spec.get("startup_trials") or 8)),
            "asha": dict(spec.get("asha") or {"enabled": True, "min_rung": 10, "reduction_factor": 3}),
            "command": str(spec.get("command") or ""),
            "script": str(spec.get("script") or ""),
        }
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO sweeps (sweep_id, name, config_json, grid_queue_json, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'active', ?, ?)
                """,
                (sweep_id, str(spec.get("name") or sweep_id), _json_dumps(cfg), _json_dumps(grid_queue), now, now),
            )
        return self.get_sweep(sweep_id)

    def _reclaim_expired_sweep_leases(self, conn: sqlite3.Connection, sweep_id: str, now: float) -> None:
        conn.execute(
            """
            UPDATE sweep_trials SET status = 'pending', worker_id = NULL, lease_expires_at = NULL, updated_at = ?
            WHERE sweep_id = ? AND status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?
            """,
            (now, sweep_id, now),
        )

    def claim_sweep_trial(self, sweep_id: str, worker_id: str) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock, self._conn() as conn:
            srow = conn.execute("SELECT * FROM sweeps WHERE sweep_id = ?", (sweep_id,)).fetchone()
            if not srow:
                raise KeyError(f"Sweep not found: {sweep_id}")
            cfg = json.loads(srow["config_json"])
            self._reclaim_expired_sweep_leases(conn, sweep_id, now)
            lease_exp = now + float(cfg.get("leaseTimeoutS", 600))

            pending = conn.execute(
                "SELECT * FROM sweep_trials WHERE sweep_id = ? AND status = 'pending' ORDER BY seq ASC LIMIT 1",
                (sweep_id,),
            ).fetchone()
            if pending:
                conn.execute(
                    "UPDATE sweep_trials SET status = 'running', worker_id = ?, lease_expires_at = ?, updated_at = ? WHERE trial_id = ?",
                    (worker_id, lease_exp, now, pending["trial_id"]),
                )
                return {
                    "ok": True,
                    "hasTrial": True,
                    "sweepId": sweep_id,
                    "trialId": pending["trial_id"],
                    "seq": int(pending["seq"]),
                    "params": json.loads(pending["params_json"]),
                    "metricName": cfg["metricName"],
                    "goal": cfg["goal"],
                    "reclaimed": True,
                }

            total_cnt = int(conn.execute("SELECT COUNT(*) FROM sweep_trials WHERE sweep_id = ?", (sweep_id,)).fetchone()[0])
            if total_cnt >= int(cfg["maxTrials"]):
                running_cnt = int(conn.execute("SELECT COUNT(*) FROM sweep_trials WHERE sweep_id = ? AND status = 'running'", (sweep_id,)).fetchone()[0])
                if running_cnt == 0 and srow["status"] != "completed":
                    conn.execute("UPDATE sweeps SET status = 'completed', updated_at = ? WHERE sweep_id = ?", (now, sweep_id))
                return {"ok": True, "hasTrial": False, "sweepId": sweep_id, "reason": "max_trials_reached", "runningTrials": running_cnt}

            strategy = cfg["strategy"]
            if strategy == "grid":
                grid_q = json.loads(srow["grid_queue_json"] or "[]")
                if not grid_q:
                    return {"ok": True, "hasTrial": False, "sweepId": sweep_id, "reason": "grid_exhausted"}
                params = grid_q.pop(0)
                conn.execute("UPDATE sweeps SET grid_queue_json = ?, updated_at = ? WHERE sweep_id = ?", (_json_dumps(grid_q), now, sweep_id))
            elif strategy == "tpe":
                done_rows = conn.execute(
                    "SELECT params_json, metric FROM sweep_trials WHERE sweep_id = ? AND status IN ('completed', 'pruned') AND metric IS NOT NULL",
                    (sweep_id,),
                ).fetchall()
                obs = [{"params": json.loads(r["params_json"]), "metric": float(r["metric"])} for r in done_rows]
                params = _sample_tpe_point(
                    cfg["searchSpace"],
                    obs,
                    cfg["goal"],
                    self._rng,
                    startup_trials=int(cfg.get("startupTrials", 8)),
                )
            else:
                params = _sample_random_point(cfg["searchSpace"], self._rng)

            seq = total_cnt + 1
            trial_id = f"{sweep_id}-t{seq:04d}"
            conn.execute(
                """
                INSERT INTO sweep_trials (trial_id, sweep_id, seq, params_json, status, worker_id, lease_expires_at, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?)
                """,
                (trial_id, sweep_id, seq, _json_dumps(params), worker_id, lease_exp, now, now),
            )
            return {
                "ok": True,
                "hasTrial": True,
                "sweepId": sweep_id,
                "trialId": trial_id,
                "seq": seq,
                "params": params,
                "metricName": cfg["metricName"],
                "goal": cfg["goal"],
                "reclaimed": False,
            }

    def report_sweep_metric(self, sweep_id: str, trial_id: str, step: int, metric: float, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock, self._conn() as conn:
            srow = conn.execute("SELECT * FROM sweeps WHERE sweep_id = ?", (sweep_id,)).fetchone()
            trow = conn.execute("SELECT * FROM sweep_trials WHERE sweep_id = ? AND trial_id = ?", (sweep_id, trial_id)).fetchone()
            if not srow or not trow:
                raise KeyError(f"Sweep or trial not found: {sweep_id}/{trial_id}")
            cfg = json.loads(srow["config_json"])
            hist = json.loads(trow["history_json"] or "[]")
            hist.append({"step": int(step), "metric": float(metric), "extra": extra or {}, "ts": now})

            other_rows = conn.execute(
                "SELECT history_json FROM sweep_trials WHERE sweep_id = ? AND trial_id != ?",
                (sweep_id, trial_id),
            ).fetchall()
            hist_at_step: List[float] = []
            tol = max(1, int(step * 0.05))
            for r in other_rows:
                oh = json.loads(r["history_json"] or "[]")
                matched = [float(item["metric"]) for item in oh if abs(int(item["step"]) - int(step)) <= tol]
                if matched:
                    hist_at_step.append(matched[-1])

            asha_res = evaluate_asha_pruning(int(step), float(metric), cfg["goal"], hist_at_step, cfg.get("asha"))
            lease_exp = now + float(cfg.get("leaseTimeoutS", 600))
            conn.execute(
                "UPDATE sweep_trials SET metric = ?, history_json = ?, lease_expires_at = ?, updated_at = ? WHERE trial_id = ?",
                (float(metric), _json_dumps(hist), lease_exp, now, trial_id),
            )
            return {"ok": True, "sweepId": sweep_id, "trialId": trial_id, "step": int(step), "metric": float(metric), **asha_res}

    def complete_sweep_trial(self, sweep_id: str, trial_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        status = str(data.get("status") or "completed").lower()
        if status not in ("completed", "pruned", "failed"):
            status = "completed"
        metric = data.get("metric")
        with self._lock, self._conn() as conn:
            trow = conn.execute("SELECT * FROM sweep_trials WHERE sweep_id = ? AND trial_id = ?", (sweep_id, trial_id)).fetchone()
            if not trow:
                raise KeyError(f"Trial not found: {sweep_id}/{trial_id}")
            final_metric = float(metric) if metric is not None else trow["metric"]
            conn.execute(
                """
                UPDATE sweep_trials SET status = ?, metric = ?, artifact_key = ?, error = ?, lease_expires_at = NULL, updated_at = ?
                WHERE trial_id = ?
                """,
                (status, final_metric, data.get("artifact_key"), data.get("error"), now, trial_id),
            )
        return {"ok": True, "sweepId": sweep_id, "trialId": trial_id, "status": status, "metric": final_metric}

    def get_sweep(self, sweep_id: str, top_k: int = 10) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock, self._conn() as conn:
            srow = conn.execute("SELECT * FROM sweeps WHERE sweep_id = ?", (sweep_id,)).fetchone()
            if not srow:
                raise KeyError(f"Sweep not found: {sweep_id}")
            cfg = json.loads(srow["config_json"])
            self._reclaim_expired_sweep_leases(conn, sweep_id, now)
            rows = conn.execute("SELECT * FROM sweep_trials WHERE sweep_id = ? ORDER BY seq ASC", (sweep_id,)).fetchall()
        counts = {"pending": 0, "running": 0, "completed": 0, "pruned": 0, "failed": 0}
        scored: List[Dict[str, Any]] = []
        for r in rows:
            st = r["status"]
            counts[st] = counts.get(st, 0) + 1
            if r["metric"] is not None and st in ("completed", "pruned", "running"):
                scored.append({
                    "trialId": r["trial_id"],
                    "seq": int(r["seq"]),
                    "status": st,
                    "metric": float(r["metric"]),
                    "params": json.loads(r["params_json"]),
                    "workerId": r["worker_id"],
                    "artifactKey": r["artifact_key"],
                })
        maximize = str(cfg.get("goal") or "minimize").lower() == "maximize"
        scored.sort(key=lambda t: t["metric"], reverse=maximize)
        completed_scored = [t for t in scored if t["status"] == "completed"]
        best = completed_scored[0] if completed_scored else (scored[0] if scored else None)
        return {
            "ok": True,
            "sweepId": srow["sweep_id"],
            "name": srow["name"],
            "status": srow["status"],
            "config": cfg,
            "counts": counts,
            "totalTrialsCreated": len(rows),
            "bestTrial": best,
            "leaderboard": scored[: max(1, int(top_k))],
        }
    # ---------------- Dual-Mode RL Rollout & Learner Engine ----------------
    def create_rl_run(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        run_id = str(spec.get("run_id") or spec.get("runId") or f"rl-{secrets.token_hex(4)}")
        mode = str(spec.get("mode") or "llm_rl").lower()
        if mode not in ("llm_rl", "sim_rl"):
            raise ValueError("mode must be llm_rl or sim_rl")
        algo = str(spec.get("algorithm") or ("grpo" if mode == "llm_rl" else "ppo")).lower()
        cfg = {
            "modelName": str(spec.get("model_name") or spec.get("modelName") or ""),
            "envName": str(spec.get("env_name") or spec.get("envName") or ""),
            "groupSize": max(1, int(spec.get("group_size") or spec.get("groupSize") or (8 if algo == "grpo" else 1))),
            "maxPolicyLag": max(0, int(spec.get("max_policy_lag") if spec.get("max_policy_lag") is not None else 3)),
            "replayCapacity": max(100, int(spec.get("replay_capacity") or spec.get("replayCapacity") or 50000)),
            "leaseTimeoutS": max(30, int(spec.get("lease_timeout_s") or 600)),
            "rewardSpec": dict(spec.get("reward_spec") or spec.get("rewardSpec") or {}),
            "offPolicy": bool(spec.get("off_policy") if spec.get("off_policy") is not None else (algo in ("sac", "td3", "dqn", "dpo"))),
        }
        stats = {"totalTrajectories": 0, "totalSamples": 0, "staleDropped": 0, "recentRewards": [], "policyHistory": []}
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO rl_runs (run_id, name, mode, algorithm, config_json, policy_version, policy_artifact_key, status, stats_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, ?, 'active', ?, ?, ?)
                """,
                (run_id, str(spec.get("name") or run_id), mode, algo, _json_dumps(cfg), spec.get("initial_policy_artifact_key"), _json_dumps(stats), now, now),
            )
        if spec.get("prompts") or spec.get("tasks"):
            self.enqueue_rl_tasks(run_id, spec.get("prompts") or spec.get("tasks") or [])
        return self.get_rl_run(run_id)

    def enqueue_rl_tasks(self, run_id: str, tasks: Sequence[Any]) -> Dict[str, Any]:
        now = _utc_now()
        rows = []
        for t in tasks:
            payload = t if isinstance(t, dict) else {"prompt": str(t)}
            rows.append((run_id, _json_dumps(payload), now))
        with self._lock, self._conn() as conn:
            if not conn.execute("SELECT 1 FROM rl_runs WHERE run_id = ?", (run_id,)).fetchone():
                raise KeyError(f"RL run not found: {run_id}")
            conn.executemany(
                "INSERT INTO rl_tasks (run_id, payload_json, status, assigned_at) VALUES (?, ?, 'pending', ?)",
                rows,
            )
            total_pending = int(conn.execute("SELECT COUNT(*) FROM rl_tasks WHERE run_id = ? AND status = 'pending'", (run_id,)).fetchone()[0])
        return {"ok": True, "runId": run_id, "enqueued": len(rows), "pendingTasks": total_pending}

    def claim_rl_tasks(self, run_id: str, worker_id: str, batch_size: int = 8) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock, self._conn() as conn:
            rrow = conn.execute("SELECT * FROM rl_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not rrow:
                raise KeyError(f"RL run not found: {run_id}")
            cfg = json.loads(rrow["config_json"])
            conn.execute(
                "UPDATE rl_tasks SET status = 'pending', worker_id = NULL, lease_expires_at = NULL WHERE run_id = ? AND status = 'claimed' AND lease_expires_at < ?",
                (run_id, now),
            )
            rows = conn.execute(
                "SELECT * FROM rl_tasks WHERE run_id = ? AND status = 'pending' ORDER BY id ASC LIMIT ?",
                (run_id, max(1, int(batch_size))),
            ).fetchall()
            lease_exp = now + float(cfg.get("leaseTimeoutS", 600))
            claimed = []
            for r in rows:
                conn.execute(
                    "UPDATE rl_tasks SET status = 'claimed', worker_id = ?, lease_expires_at = ?, assigned_at = ? WHERE id = ?",
                    (worker_id, lease_exp, now, r["id"]),
                )
                claimed.append({"taskId": int(r["id"]), **json.loads(r["payload_json"])})
        return {
            "ok": True,
            "runId": run_id,
            "mode": rrow["mode"],
            "algorithm": rrow["algorithm"],
            "policyVersion": int(rrow["policy_version"]),
            "policyArtifactKey": rrow["policy_artifact_key"],
            "groupSize": int(cfg.get("groupSize", 1)),
            "tasks": claimed,
        }

    def push_rl_trajectories(self, run_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Accept LLM RL rollouts (with auto reward + GRPO advantage) or Sim RL episode chunks."""
        now = _utc_now()
        worker_id = str(data.get("worker_id") or data.get("workerId") or "unknown")
        policy_version = int(data.get("policy_version") if data.get("policy_version") is not None else 0)
        trajs = list(data.get("trajectories") or [])
        artifact_key = data.get("artifact_key")
        task_ids = [int(x) for x in (data.get("task_ids") or []) if x is not None]

        with self._lock, self._conn() as conn:
            rrow = conn.execute("SELECT * FROM rl_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not rrow:
                raise KeyError(f"RL run not found: {run_id}")
            cfg = json.loads(rrow["config_json"])
            stats = json.loads(rrow["stats_json"] or "{}")
            cur_pv = int(rrow["policy_version"])
            max_lag = int(cfg.get("maxPolicyLag", 3))

            if (not cfg.get("offPolicy")) and (cur_pv - policy_version > max_lag):
                stats["staleDropped"] = int(stats.get("staleDropped", 0)) + max(1, len(trajs))
                conn.execute("UPDATE rl_runs SET stats_json = ?, updated_at = ? WHERE run_id = ?", (_json_dumps(stats), now, run_id))
                return {
                    "ok": True,
                    "accepted": False,
                    "staleDropped": True,
                    "currentPolicyVersion": cur_pv,
                    "workerPolicyVersion": policy_version,
                    "maxPolicyLag": max_lag,
                }

            processed_trajs = []
            reward_list: List[float] = []
            sample_count = int(data.get("sample_count") or 0)

            if rrow["mode"] == "llm_rl":
                reward_spec = cfg.get("rewardSpec") or {}
                for item in trajs:
                    entry = dict(item)
                    completions = entry.get("completions") or []
                    if completions:
                        ref = entry.get("reference") or entry.get("answer")
                        rewards = entry.get("rewards")
                        if not rewards or len(rewards) != len(completions):
                            rewards = [score_verifiable_reward(c, ref, reward_spec) for c in completions]
                        rewards = [float(r) for r in rewards]
                        entry["rewards"] = rewards
                        if rrow["algorithm"] in ("grpo", "rloo") and "advantages" not in entry:
                            entry["advantages"] = compute_grpo_advantages(rewards)
                        reward_list.extend(rewards)
                        sample_count += len(completions)
                    elif entry.get("reward") is not None:
                        reward_list.append(float(entry["reward"]))
                        sample_count += 1
                    processed_trajs.append(entry)
            else:
                for item in trajs:
                    entry = dict(item)
                    if entry.get("episode_return") is not None:
                        reward_list.append(float(entry["episode_return"]))
                    elif entry.get("reward_mean") is not None:
                        reward_list.append(float(entry["reward_mean"]))
                    sample_count += int(entry.get("steps") or len(entry.get("transitions") or []) or 1)
                    processed_trajs.append(entry)
                if not processed_trajs and data.get("reward_mean") is not None:
                    reward_list.append(float(data["reward_mean"]))
                sample_count = max(sample_count, 1)

            mean_r = round(sum(reward_list) / len(reward_list), 6) if reward_list else None
            conn.execute(
                """
                INSERT INTO rl_trajectories (run_id, worker_id, policy_version, reward_mean, sample_count, payload_json, artifact_key, consumed, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (run_id, worker_id, policy_version, mean_r, sample_count, _json_dumps(processed_trajs), artifact_key, now),
            )
            if task_ids:
                conn.executemany("UPDATE rl_tasks SET status = 'done' WHERE run_id = ? AND id = ?", [(run_id, tid) for tid in task_ids])

            cap = int(cfg.get("replayCapacity", 50000))
            cnt = int(conn.execute("SELECT COUNT(*) FROM rl_trajectories WHERE run_id = ?", (run_id,)).fetchone()[0])
            if cnt > cap:
                overflow = cnt - cap
                conn.execute(
                    "DELETE FROM rl_trajectories WHERE id IN (SELECT id FROM rl_trajectories WHERE run_id = ? ORDER BY id ASC LIMIT ?)",
                    (run_id, overflow),
                )

            stats["totalTrajectories"] = int(stats.get("totalTrajectories", 0)) + max(1, len(processed_trajs))
            stats["totalSamples"] = int(stats.get("totalSamples", 0)) + sample_count
            if mean_r is not None:
                rr = list(stats.get("recentRewards") or [])
                rr.append(mean_r)
                stats["recentRewards"] = rr[-200:]
            conn.execute("UPDATE rl_runs SET stats_json = ?, updated_at = ? WHERE run_id = ?", (_json_dumps(stats), now, run_id))

        return {
            "ok": True,
            "accepted": True,
            "runId": run_id,
            "policyVersion": cur_pv,
            "sampleCount": sample_count,
            "rewardMean": mean_r,
            "processedTrajectories": len(processed_trajs),
        }

    def sample_rl_batch(self, run_id: str, batch_size: int = 8, consume: Optional[bool] = None, max_lag: Optional[int] = None) -> Dict[str, Any]:
        with self._lock, self._conn() as conn:
            rrow = conn.execute("SELECT * FROM rl_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not rrow:
                raise KeyError(f"RL run not found: {run_id}")
            cfg = json.loads(rrow["config_json"])
            cur_pv = int(rrow["policy_version"])
            off_policy = bool(cfg.get("offPolicy", False))
            do_consume = (not off_policy) if consume is None else bool(consume)
            lag = int(cfg.get("maxPolicyLag", 3)) if max_lag is None else int(max_lag)
            min_pv = 0 if off_policy else max(0, cur_pv - lag)

            if do_consume:
                rows = conn.execute(
                    "SELECT * FROM rl_trajectories WHERE run_id = ? AND consumed = 0 AND policy_version >= ? ORDER BY id ASC LIMIT ?",
                    (run_id, min_pv, max(1, int(batch_size))),
                ).fetchall()
                if rows:
                    conn.executemany("UPDATE rl_trajectories SET consumed = 1 WHERE id = ?", [(r["id"],) for r in rows])
            else:
                rows = conn.execute(
                    "SELECT * FROM rl_trajectories WHERE run_id = ? ORDER BY RANDOM() LIMIT ?",
                    (run_id, max(1, int(batch_size))),
                ).fetchall()

            batch = []
            for r in rows:
                batch.append({
                    "id": int(r["id"]),
                    "workerId": r["worker_id"],
                    "policyVersion": int(r["policy_version"]),
                    "rewardMean": r["reward_mean"],
                    "sampleCount": int(r["sample_count"]),
                    "artifactKey": r["artifact_key"],
                    "trajectories": json.loads(r["payload_json"] or "[]"),
                })
        return {
            "ok": True,
            "runId": run_id,
            "policyVersion": cur_pv,
            "consumed": do_consume,
            "count": len(batch),
            "batch": batch,
        }

    def publish_rl_policy(self, run_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock, self._conn() as conn:
            rrow = conn.execute("SELECT * FROM rl_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not rrow:
                raise KeyError(f"RL run not found: {run_id}")
            new_pv = int(rrow["policy_version"]) + 1
            art_key = data.get("policy_artifact_key") or data.get("artifact_key") or rrow["policy_artifact_key"]
            stats = json.loads(rrow["stats_json"] or "{}")
            ph = list(stats.get("policyHistory") or [])
            ph.append({
                "policyVersion": new_pv,
                "loss": data.get("loss"),
                "kl": data.get("kl"),
                "meanReward": data.get("mean_reward"),
                "artifactKey": art_key,
                "timestamp": _utc_iso(now),
            })
            stats["policyHistory"] = ph[-200:]
            conn.execute(
                "UPDATE rl_runs SET policy_version = ?, policy_artifact_key = ?, stats_json = ?, updated_at = ? WHERE run_id = ?",
                (new_pv, art_key, _json_dumps(stats), now, run_id),
            )
        return {"ok": True, "runId": run_id, "policyVersion": new_pv, "policyArtifactKey": art_key}

    def get_rl_run(self, run_id: str) -> Dict[str, Any]:
        with self._lock, self._conn() as conn:
            rrow = conn.execute("SELECT * FROM rl_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not rrow:
                raise KeyError(f"RL run not found: {run_id}")
            pending_tasks = int(conn.execute("SELECT COUNT(*) FROM rl_tasks WHERE run_id = ? AND status = 'pending'", (run_id,)).fetchone()[0])
            done_tasks = int(conn.execute("SELECT COUNT(*) FROM rl_tasks WHERE run_id = ? AND status = 'done'", (run_id,)).fetchone()[0])
            unconsumed_trajs = int(conn.execute("SELECT COUNT(*) FROM rl_trajectories WHERE run_id = ? AND consumed = 0", (run_id,)).fetchone()[0])
            total_buf = int(conn.execute("SELECT COUNT(*) FROM rl_trajectories WHERE run_id = ?", (run_id,)).fetchone()[0])
            stats = json.loads(rrow["stats_json"] or "{}")
            rr = stats.get("recentRewards") or []
            rolling_r = round(sum(rr[-50:]) / len(rr[-50:]), 6) if rr else None
        return {
            "ok": True,
            "runId": rrow["run_id"],
            "name": rrow["name"],
            "mode": rrow["mode"],
            "algorithm": rrow["algorithm"],
            "status": rrow["status"],
            "policyVersion": int(rrow["policy_version"]),
            "policyArtifactKey": rrow["policy_artifact_key"],
            "config": json.loads(rrow["config_json"]),
            "tasks": {"pending": pending_tasks, "done": done_tasks},
            "buffer": {"unconsumedChunks": unconsumed_trajs, "totalChunks": total_buf},
            "metrics": {
                "totalTrajectories": stats.get("totalTrajectories", 0),
                "totalSamples": stats.get("totalSamples", 0),
                "staleDropped": stats.get("staleDropped", 0),
                "rollingMeanReward": rolling_r,
                "recentPolicies": (stats.get("policyHistory") or [])[-10:],
            },
        }

    # ---------------- Dashboard Summary ----------------
    def hub_summary(self) -> Dict[str, Any]:
        workers = self.list_workers()
        online = [w for w in workers if w["status"] == "online"]
        with self._lock, self._conn() as conn:
            diloco = [dict(r) for r in conn.execute("SELECT run_id, name, mode, round_id, status FROM diloco_runs ORDER BY updated_at DESC LIMIT 20").fetchall()]
            pipes = [dict(r) for r in conn.execute("SELECT run_id, name, current_step, status FROM pipeline_runs ORDER BY updated_at DESC LIMIT 20").fetchall()]
            sweeps = [dict(r) for r in conn.execute("SELECT sweep_id, name, status FROM sweeps ORDER BY updated_at DESC LIMIT 20").fetchall()]
            rl = [dict(r) for r in conn.execute("SELECT run_id, name, mode, algorithm, policy_version, status FROM rl_runs ORDER BY updated_at DESC LIMIT 20").fetchall()]
        return {
            "ok": True,
            "hubVersion": HUB_VERSION,
            "serverTime": _utc_iso(),
            "numpyAccelerated": np is not None,
            "workers": {
                "onlineCount": len(online),
                "totalCount": len(workers),
                "totalOnlineVramGb": round(sum(float(w.get("vramGb") or 0.0) for w in online), 2),
                "items": workers,
            },
            "runs": {
                "diloco": diloco,
                "pipeline": pipes,
                "sweeps": sweeps,
                "rl": rl,
            },
            "relay": self.relay.stats(),
            "artifactsCount": len(self.list_artifacts()),
        }

# ---------------------------------------------------------------------------
# 7. Threaded HTTP API Server (Zero-Dependency Production-Ready Control Hub)
# ---------------------------------------------------------------------------

class HubHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], store: HubStore, auth_token: str = ""):
        self.store = store
        self.auth_token = str(auth_token or "").strip()
        super().__init__(server_address, HubRequestHandler)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            self.store.close()


class HubRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("COLAB_HUB_QUIET") == "1":
            return
        sys.stderr.write(f"[hub {_utc_iso()}] {self.address_string()} {fmt % args}\n")

    def _send_json(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, code: int, data: bytes, headers: Optional[Dict[str, str]] = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(data)

    def _check_auth(self) -> bool:
        expected = getattr(self.server, "auth_token", "")
        if not expected:
            return True
        auth = self.headers.get("Authorization") or ""
        token = ""
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        elif self.headers.get("X-Hub-Token"):
            token = str(self.headers.get("X-Hub-Token")).strip()
        if not token or not hmac.compare_digest(token, expected):
            self._send_json(401, {"ok": False, "error": "Unauthorized: invalid or missing Hub token"})
            return False
        return True

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _read_json(self) -> Dict[str, Any]:
        raw = self._read_body()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    @property
    def store(self) -> HubStore:
        return self.server.store  # type: ignore[attr-defined]

    def _parse_url(self) -> Tuple[str, Dict[str, List[str]]]:
        parsed = urllib.parse.urlsplit(self.path)
        return parsed.path.rstrip("/") or "/", urllib.parse.parse_qs(parsed.query)

    def _q1(self, qs: Dict[str, List[str]], key: str, default: str = "") -> str:
        vals = qs.get(key)
        return vals[0] if vals else default

    def do_GET(self) -> None:
        path, qs = self._parse_url()
        if path == "/health":
            self._send_json(200, {"ok": True, "hubVersion": HUB_VERSION, "serverTime": _utc_iso()})
            return
        if not self._check_auth():
            return
        try:
            if path == "/api/v1/summary":
                self._send_json(200, self.store.hub_summary())
                return
            if path == "/api/v1/workers":
                role = self._q1(qs, "role") or None
                only_on = self._q1(qs, "online") in ("1", "true", "yes")
                self._send_json(200, {"ok": True, "workers": self.store.list_workers(role=role, only_online=only_on)})
                return
            if path == "/api/v1/artifacts":
                prefix = self._q1(qs, "prefix")
                self._send_json(200, {"ok": True, "artifacts": self.store.list_artifacts(prefix=prefix)})
                return
            if path.startswith("/api/v1/artifacts/"):
                key = urllib.parse.unquote(path[len("/api/v1/artifacts/"):])
                p = self.store.artifact_path(key)
                if not p.is_file():
                    self._send_json(404, {"ok": False, "error": f"Artifact not found: {key}"})
                    return
                size = p.stat().st_size
                range_hdr = self.headers.get("Range")
                start, end = 0, size - 1
                status = 200
                if range_hdr and range_hdr.startswith("bytes="):
                    m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
                    if m:
                        if m.group(1):
                            start = int(m.group(1))
                        if m.group(2):
                            end = min(size - 1, int(m.group(2)))
                        status = 206
                length = max(0, end - start + 1) if size > 0 else 0
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                with p.open("rb") as fh:
                    fh.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = fh.read(min(1024 * 1024, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
                return

            # DiLoCo GET
            m = re.match(r"^/api/v1/diloco/runs/([^/]+)$", path)
            if m:
                self._send_json(200, self.store.get_diloco_run(urllib.parse.unquote(m.group(1))))
                return
            m = re.match(r"^/api/v1/diloco/runs/([^/]+)/global/(.+)$", path)
            if m:
                run_id = urllib.parse.unquote(m.group(1))
                shard = urllib.parse.unquote(m.group(2))
                dtype = self._q1(qs, "dtype", "float32")
                data, meta = self.store.get_diloco_global_shard(run_id, shard, dtype=dtype)
                self._send_bytes(200, data, {
                    "X-Round-Id": str(meta["roundId"]),
                    "X-Tensor-Dtype": str(meta["dtype"]),
                    "X-Tensor-Scale": str(meta["scale"]),
                    "X-Tensor-Length": str(meta["length"]),
                })
                return

            # Pipeline GET
            m = re.match(r"^/api/v1/pipeline/runs/([^/]+)$", path)
            if m:
                self._send_json(200, self.store.get_pipeline_run(urllib.parse.unquote(m.group(1))))
                return
            m = re.match(r"^/api/v1/pipeline/runs/([^/]+)/relay/(.+)$", path)
            if m:
                rkey = f"{urllib.parse.unquote(m.group(1))}/{urllib.parse.unquote(m.group(2))}"
                wait_s = float(self._q1(qs, "wait", "0") or 0)
                consume = self._q1(qs, "consume", "1") not in ("0", "false", "no")
                item = self.store.relay.get(rkey, wait_s=wait_s, consume=consume)
                if item is None:
                    self._send_json(404, {"ok": False, "error": "Relay tensor not available within timeout", "key": rkey})
                    return
                hdrs = {f"X-Meta-{k}": str(v) for k, v in item["meta"].items()}
                self._send_bytes(200, item["data"], hdrs)
                return

            # Sweep GET
            m = re.match(r"^/api/v1/sweeps/([^/]+)$", path)
            if m:
                top_k = int(self._q1(qs, "top_k", "10") or 10)
                self._send_json(200, self.store.get_sweep(urllib.parse.unquote(m.group(1)), top_k=top_k))
                return

            # RL GET
            m = re.match(r"^/api/v1/rl/runs/([^/]+)$", path)
            if m:
                self._send_json(200, self.store.get_rl_run(urllib.parse.unquote(m.group(1))))
                return

            self._send_json(404, {"ok": False, "error": f"Unknown GET endpoint: {path}"})
        except KeyError as e:
            self._send_json(404, {"ok": False, "error": str(e)})
        except ValueError as e:
            self._send_json(400, {"ok": False, "error": str(e)})
        except Exception as e:
            self._send_json(500, {"ok": False, "error": str(e)})

    def do_PUT(self) -> None:
        path, qs = self._parse_url()
        if not self._check_auth():
            return
        try:
            if path.startswith("/api/v1/artifacts/"):
                key = urllib.parse.unquote(path[len("/api/v1/artifacts/"):])
                dest = self.store.artifact_path(key)
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + f".{secrets.token_hex(4)}.tmp")
                length = int(self.headers.get("Content-Length") or "0")
                h = hashlib.sha256()
                written = 0
                with tmp.open("wb") as fh:
                    rem = length
                    while rem > 0:
                        chunk = self.rfile.read(min(1024 * 1024, rem))
                        if not chunk:
                            break
                        fh.write(chunk)
                        h.update(chunk)
                        written += len(chunk)
                        rem -= len(chunk)
                expected_sha = (self.headers.get("X-SHA256") or "").strip().lower()
                actual_sha = h.hexdigest()
                if expected_sha and expected_sha != actual_sha:
                    tmp.unlink(missing_ok=True)
                    self._send_json(400, {"ok": False, "error": f"SHA256 mismatch: expected {expected_sha}, got {actual_sha}"})
                    return
                tmp.replace(dest)
                self._send_json(200, {"ok": True, "key": _safe_rel_key(key), "sizeBytes": written, "sha256": actual_sha})
                return

            m = re.match(r"^/api/v1/diloco/runs/([^/]+)/global/(.+)$", path)
            if m:
                run_id = urllib.parse.unquote(m.group(1))
                shard = urllib.parse.unquote(m.group(2))
                dtype = self.headers.get("X-Tensor-Dtype") or self._q1(qs, "dtype", "float32")
                scale = float(self.headers.get("X-Tensor-Scale") or self._q1(qs, "scale", "1.0") or 1.0)
                raw = self._read_body()
                self._send_json(200, self.store.set_diloco_initial_shard(run_id, shard, raw, dtype=dtype, scale=scale))
                return

            m = re.match(r"^/api/v1/pipeline/runs/([^/]+)/relay/(.+)$", path)
            if m:
                rkey = f"{urllib.parse.unquote(m.group(1))}/{urllib.parse.unquote(m.group(2))}"
                raw = self._read_body()
                meta = {
                    "dtype": self.headers.get("X-Tensor-Dtype") or "fp16",
                    "shape": self.headers.get("X-Tensor-Shape") or "",
                    "scale": self.headers.get("X-Tensor-Scale") or "1.0",
                }
                res = self.store.relay.put(rkey, raw, meta=meta)
                self._send_json(200, {"ok": True, **res})
                return

            self._send_json(404, {"ok": False, "error": f"Unknown PUT endpoint: {path}"})
        except KeyError as e:
            self._send_json(404, {"ok": False, "error": str(e)})
        except ValueError as e:
            self._send_json(400, {"ok": False, "error": str(e)})
        except Exception as e:
            self._send_json(500, {"ok": False, "error": str(e)})

    def do_POST(self) -> None:
        path, qs = self._parse_url()
        if not self._check_auth():
            return
        try:
            # Binary delta submission endpoint for DiLoCo
            m = re.match(r"^/api/v1/diloco/runs/([^/]+)/deltas/(.+)$", path)
            if m:
                run_id = urllib.parse.unquote(m.group(1))
                shard = urllib.parse.unquote(m.group(2))
                raw = self._read_body()
                worker_id = self.headers.get("X-Worker-Id") or self._q1(qs, "worker_id", "unknown")
                base_round = int(self.headers.get("X-Base-Round") or self._q1(qs, "base_round", "0") or 0)
                dtype = self.headers.get("X-Tensor-Dtype") or self._q1(qs, "dtype", "float32")
                scale = float(self.headers.get("X-Tensor-Scale") or self._q1(qs, "scale", "1.0") or 1.0)
                weight = float(self.headers.get("X-Weight") or self._q1(qs, "weight", "1.0") or 1.0)
                loss_hdr = self.headers.get("X-Loss") or self._q1(qs, "loss", "")
                metrics = {"loss": float(loss_hdr)} if loss_hdr else {}
                res = self.store.submit_diloco_delta(
                    run_id,
                    worker_id=worker_id,
                    shard_name=shard,
                    base_round=base_round,
                    raw_bytes=raw,
                    dtype=dtype,
                    scale=scale,
                    weight=weight,
                    metrics=metrics,
                )
                self._send_json(200 if res.get("ok") else 409, res)
                return

            body = self._read_json()

            if path == "/api/v1/plan/llm":
                res = estimate_llm_cluster_plan(
                    params_b=float(body.get("params_b") or body.get("paramsB") or 7.0),
                    method=str(body.get("method") or "qlora"),
                    quantization=body.get("quantization"),
                    workers=body.get("workers"),
                    num_layers=body.get("num_layers"),
                    hidden_size=body.get("hidden_size"),
                    lora_rank=int(body.get("lora_rank") or 32),
                    seq_len=int(body.get("seq_len") or 2048),
                    micro_batch_size=int(body.get("micro_batch_size") or 1),
                    hub_ram_gb=float(body.get("hub_ram_gb") or 200.0),
                )
                self._send_json(200, res)
                return

            if path == "/api/v1/workers/register":
                self._send_json(200, self.store.register_worker(body))
                return
            if path == "/api/v1/workers/heartbeat":
                self._send_json(200, self.store.heartbeat_worker(body))
                return
            m = re.match(r"^/api/v1/workers/([^/]+)/action$", path)
            if m:
                self._send_json(200, self.store.set_worker_action(urllib.parse.unquote(m.group(1)), str(body.get("action") or "drain")))
                return

            # DiLoCo JSON endpoints
            if path == "/api/v1/diloco/runs":
                self._send_json(200, self.store.create_diloco_run(body))
                return

            # Pipeline JSON endpoints
            if path == "/api/v1/pipeline/runs":
                self._send_json(200, self.store.create_pipeline_run(body))
                return
            m = re.match(r"^/api/v1/pipeline/runs/([^/]+)/claim_stage$", path)
            if m:
                res = self.store.claim_pipeline_stage(
                    urllib.parse.unquote(m.group(1)),
                    worker_id=str(body.get("worker_id") or body.get("workerId") or ""),
                    preferred_stage_id=body.get("preferred_stage_id"),
                )
                self._send_json(200 if res.get("ok") else 409, res)
                return
            m = re.match(r"^/api/v1/pipeline/runs/([^/]+)/step$", path)
            if m:
                self._send_json(200, self.store.record_pipeline_step(urllib.parse.unquote(m.group(1)), body))
                return

            # Sweep JSON endpoints
            if path == "/api/v1/sweeps":
                self._send_json(200, self.store.create_sweep(body))
                return
            m = re.match(r"^/api/v1/sweeps/([^/]+)/claim$", path)
            if m:
                self._send_json(200, self.store.claim_sweep_trial(urllib.parse.unquote(m.group(1)), str(body.get("worker_id") or "unknown")))
                return
            m = re.match(r"^/api/v1/sweeps/([^/]+)/trials/([^/]+)/report$", path)
            if m:
                res = self.store.report_sweep_metric(
                    urllib.parse.unquote(m.group(1)),
                    urllib.parse.unquote(m.group(2)),
                    step=int(body.get("step") or 0),
                    metric=float(body["metric"]),
                    extra=body.get("extra"),
                )
                self._send_json(200, res)
                return
            m = re.match(r"^/api/v1/sweeps/([^/]+)/trials/([^/]+)/complete$", path)
            if m:
                res = self.store.complete_sweep_trial(urllib.parse.unquote(m.group(1)), urllib.parse.unquote(m.group(2)), body)
                self._send_json(200, res)
                return

            # RL JSON endpoints
            if path == "/api/v1/rl/runs":
                self._send_json(200, self.store.create_rl_run(body))
                return
            m = re.match(r"^/api/v1/rl/runs/([^/]+)/tasks$", path)
            if m:
                self._send_json(200, self.store.enqueue_rl_tasks(urllib.parse.unquote(m.group(1)), body.get("tasks") or body.get("prompts") or []))
                return
            m = re.match(r"^/api/v1/rl/runs/([^/]+)/tasks/claim$", path)
            if m:
                self._send_json(200, self.store.claim_rl_tasks(urllib.parse.unquote(m.group(1)), str(body.get("worker_id") or "unknown"), int(body.get("batch_size") or 8)))
                return
            m = re.match(r"^/api/v1/rl/runs/([^/]+)/trajectories$", path)
            if m:
                self._send_json(200, self.store.push_rl_trajectories(urllib.parse.unquote(m.group(1)), body))
                return
            m = re.match(r"^/api/v1/rl/runs/([^/]+)/batches/sample$", path)
            if m:
                self._send_json(
                    200,
                    self.store.sample_rl_batch(
                        urllib.parse.unquote(m.group(1)),
                        batch_size=int(body.get("batch_size") or 8),
                        consume=body.get("consume"),
                        max_lag=body.get("max_lag"),
                    ),
                )
                return
            m = re.match(r"^/api/v1/rl/runs/([^/]+)/policy/publish$", path)
            if m:
                self._send_json(200, self.store.publish_rl_policy(urllib.parse.unquote(m.group(1)), body))
                return

            self._send_json(404, {"ok": False, "error": f"Unknown POST endpoint: {path}"})
        except KeyError as e:
            self._send_json(404, {"ok": False, "error": str(e)})
        except ValueError as e:
            self._send_json(400, {"ok": False, "error": str(e)})
        except Exception as e:
            self._send_json(500, {"ok": False, "error": str(e)})


def create_hub_server(
    host: str = "0.0.0.0",
    port: int = DEFAULT_HUB_PORT,
    data_dir: Optional[Path] = None,
    auth_token: str = "",
    heartbeat_timeout_s: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
    relay_max_ram_gb: float = DEFAULT_RELAY_MAX_RAM_GB,
) -> HubHTTPServer:
    ddir = Path(data_dir or Path.home() / ".cache" / "google-colab-cowork" / "hub-data")
    store = HubStore(ddir, heartbeat_timeout_s=heartbeat_timeout_s, relay_max_ram_gb=relay_max_ram_gb)
    return HubHTTPServer((host, int(port)), store, auth_token=auth_token)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Google Colab Cowork Self-Hosted Control Hub v3.0")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Start the self-hosted Control Hub HTTP server")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=DEFAULT_HUB_PORT)
    p_srv.add_argument("--data-dir", default=str(Path.home() / ".cache" / "google-colab-cowork" / "hub-data"))
    p_srv.add_argument("--token", default=os.environ.get("COLAB_HUB_TOKEN") or "")
    p_srv.add_argument("--heartbeat-timeout", type=float, default=DEFAULT_HEARTBEAT_TIMEOUT_S)
    p_srv.add_argument("--relay-max-ram-gb", type=float, default=DEFAULT_RELAY_MAX_RAM_GB)

    p_plan = sub.add_parser("plan-llm", help="Estimate VRAM and stage layout for an LLM/LoRA cluster (7B -> 700B+)")
    p_plan.add_argument("--params-b", type=float, required=True)
    p_plan.add_argument("--method", default="qlora", choices=["qlora", "lora", "full"])
    p_plan.add_argument("--quantization", default=None)
    p_plan.add_argument("--lora-rank", type=int, default=32)
    p_plan.add_argument("--seq-len", type=int, default=2048)
    p_plan.add_argument("--hub-ram-gb", type=float, default=200.0)
    p_plan.add_argument("--workers-json", default="[]")

    args = parser.parse_args(argv)
    if args.cmd == "plan-llm":
        workers = json.loads(args.workers_json) if args.workers_json else []
        res = estimate_llm_cluster_plan(
            params_b=args.params_b,
            method=args.method,
            quantization=args.quantization,
            workers=workers,
            lora_rank=args.lora_rank,
            seq_len=args.seq_len,
            hub_ram_gb=args.hub_ram_gb,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    token = args.token
    if not token:
        token = secrets.token_urlsafe(24)
        sys.stderr.write(f"[hub] Generated ephemeral auth token: {token}\n")
    srv = create_hub_server(
        host=args.host,
        port=args.port,
        data_dir=Path(args.data_dir),
        auth_token=token,
        heartbeat_timeout_s=args.heartbeat_timeout,
        relay_max_ram_gb=args.relay_max_ram_gb,
    )
    actual_port = srv.server_address[1]
    sys.stderr.write(
        f"[hub] Google Colab Cowork Control Hub v{HUB_VERSION} listening on http://{args.host}:{actual_port} "
        f"(data_dir={args.data_dir}, relay_max_ram_gb={args.relay_max_ram_gb}, numpy={np is not None})\n"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())