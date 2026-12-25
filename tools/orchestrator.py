#!/usr/bin/env python3
"""Google Colab Cowork — Advanced Compute & Cross-Account Drive Orchestrator.

Provides:
  1. Smart multi-account routing (expiring_first / highest_balance / round_robin)
     integrating live CU balances with Google membership expiration dates.
  2. One-click GPU sniping (multi-account x GPU priority fallback + nvidia-smi verification).
  3. Cross-account Google Drive mounting inside Colab:
     - Shortcut mode (recommended, native FUSE speed, zero token upload)
     - rclone mount mode (mounts another account's full Drive directly inside Colab)
  4. Fast cold-start environment cache bootstrap (HF_HOME, TORCH_HOME, PIP_CACHE_DIR, venv archive).
  5. Async long-running Job Manager with real-time log streaming, automatic checkpoint
     discovery, cross-account auto-resume relay, CU/runtime/idle-GPU budget guards.
  6. Orphan session auditor & reaper + interactive remote exec + Webhook notifications.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import drive_api  # noqa: E402

VALID_GPUS = {"T4", "L4", "G4", "A100", "H100"}
VALID_TPUS = {"V5E1", "V6E1"}
VALID_STRATEGIES = {"expiring_first", "highest_balance", "round_robin"}
VALID_CROSS_DRIVE_MODES = {"auto", "shortcut", "rclone", "none"}

GPU_MATCH_TOKENS: Dict[str, Tuple[str, ...]] = {
    "T4": ("T4",),
    "L4": ("L4",),
    "G4": ("G4", "RTX", "PRO 6000", "B200"),
    "A100": ("A100",),
    "H100": ("H100",),
}

DEFAULT_CHECKPOINT_PATTERNS = [
    "checkpoint-*",
    "*.safetensors",
    "*.ckpt",
    "*.pth",
    "*.pt",
]

FATAL_ACCOUNT_ERROR_PATTERNS = (
    "not logged in",
    "unauthenticated",
    "invalid_grant",
    "run: colabx login",
    "insufficient compute units",
    "no compute units",
    "0.00 compute units",
    "account is suspended",
    "forbidden",
)

TRANSIENT_SNIPE_ERROR_PATTERNS = (
    "cannot connect to gpu backend",
    "unavailable",
    "no backend",
    "usage limit",
    "rate limit",
    "quota",
    "try again",
    "busy",
    "timeout",
    "timed out",
    "429",
    "503",
    "resource exhausted",
)

RunnerFn = Callable[[List[str], int], Tuple[int, str, str]]


def user_cache_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "google-colab-cowork"


def jobs_dir(cfg: Optional[Dict[str, Any]] = None) -> Path:
    env_dir = os.environ.get("COLAB_COWORK_JOBS_DIR")
    if env_dir:
        return Path(env_dir)
    if cfg and cfg.get("jobsDir"):
        return Path(str(cfg["jobsDir"]))
    return user_cache_dir() / "jobs"


def _utc_now_iso(now_ts: Optional[float] = None) -> str:
    ts = time.time() if now_ts is None else now_ts
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_colabx_cmd(cfg: Dict[str, Any], *args: str) -> List[str]:
    py = str(cfg.get("pythonCommand") or sys.executable or "python")
    colabx = str(cfg.get("colabxPath") or (TOOLS_DIR / "colabx.py"))
    return [py, "-B", colabx, *args]


def _default_runner(cmd: List[str], timeout: int = 120) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"命令执行超时（>{timeout}s）: {' '.join(cmd[:4])}"
    except FileNotFoundError as exc:
        return 127, "", f"找不到可执行程序: {exc}"


def parse_usage_output(raw: str) -> List[Dict[str, Any]]:
    accounts: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for line in (raw or "").splitlines():
        m_head = re.match(r"^===\s+([^\s(]+)(?:\s+\(([^)]+)\))?\s+===\s*$", line.strip())
        if m_head:
            cur = {
                "alias": m_head.group(1),
                "email": m_head.group(2) or "",
                "balance": None,
                "rate": None,
                "active": None,
                "unauthenticated": False,
            }
            accounts.append(cur)
            continue
        if cur is None:
            continue
        low = line.lower()
        if "not logged in" in low or "login" in low and "run:" in low:
            cur["unauthenticated"] = True
        m_bal = re.search(r"balance\s*:\s*([0-9]+(?:\.[0-9]+)?)", line, re.I)
        if m_bal:
            cur["balance"] = float(m_bal.group(1))
        m_rate = re.search(r"rate\s*:\s*([0-9]+(?:\.[0-9]+)?)", line, re.I)
        if m_rate:
            cur["rate"] = float(m_rate.group(1))
        m_act = re.search(r"(?:active(?:\s+assignments|\s+sessions)?|assignments)\s*:\s*(\d+)", line, re.I)
        if m_act:
            cur["active"] = int(m_act.group(1))
    return accounts


def parse_nvidia_smi_output(raw: str) -> Optional[Dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits`."""
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            mem_total_mb = float(re.sub(r"[^0-9.]", "", parts[1]) or 0)
        except ValueError:
            continue
        mem_free_mb = 0.0
        util_pct: Optional[float] = None
        if len(parts) >= 3:
            try:
                mem_free_mb = float(re.sub(r"[^0-9.]", "", parts[2]) or 0)
            except ValueError:
                mem_free_mb = 0.0
        if len(parts) >= 4:
            try:
                num = re.sub(r"[^0-9.]", "", parts[3])
                util_pct = float(num) if num else None
            except ValueError:
                util_pct = None
        return {
            "name": name,
            "memoryTotalMb": int(round(mem_total_mb)),
            "memoryTotalGb": round(mem_total_mb / 1024.0, 2),
            "memoryFreeMb": int(round(mem_free_mb)),
            "utilizationGpuPct": util_pct,
        }
    return None


def gpu_matches_requirement(
    gpu_info: Optional[Dict[str, Any]],
    requested_gpu: Optional[str],
    min_vram_gb: Optional[float] = None,
) -> Tuple[bool, str]:
    if not gpu_info:
        return False, "未能从 nvidia-smi 解析到 GPU 信息"
    name_up = str(gpu_info.get("name") or "").upper()
    vram_gb = float(gpu_info.get("memoryTotalGb") or 0.0)
    if requested_gpu:
        req = requested_gpu.upper()
        tokens = GPU_MATCH_TOKENS.get(req, (req,))
        if not any(tok in name_up for tok in tokens):
            return False, f"实际分配 GPU 为 '{gpu_info.get('name')}'，与目标 '{req}' 不匹配"
    if min_vram_gb is not None and vram_gb + 0.5 < float(min_vram_gb):
        return False, f"实际显存 {vram_gb:.1f} GB 小于最低要求 {float(min_vram_gb):.1f} GB"
    return True, f"校验通过: {gpu_info.get('name')} ({vram_gb:.1f} GB)"


# ---------------------------------------------------------------------------
# 1. Smart Account Pool Routing (expiring_first / highest_balance / round_robin)
# ---------------------------------------------------------------------------


def rank_accounts_for_compute(
    cfg: Dict[str, Any],
    live_accounts: Sequence[Dict[str, Any]],
    strategy: str = "expiring_first",
    min_cu: float = 0.5,
    warn_days: Optional[int] = None,
    requested_accounts: Optional[Sequence[str]] = None,
    excluded_accounts: Optional[Sequence[str]] = None,
    now_date: Optional[dt.date] = None,
) -> List[Dict[str, Any]]:
    """Rank eligible Colab accounts combining live CU balance, active sessions, and membership expiry."""
    if strategy not in VALID_STRATEGIES:
        raise RuntimeError(f"不支持的账号调度策略: {strategy}（可选: {', '.join(sorted(VALID_STRATEGIES))}）")
    today = now_date or dt.date.today()
    warn = int(warn_days if warn_days is not None else (cfg.get("renewalWarnDays") or 7))
    req_set = {a.lower() for a in (requested_accounts or []) if str(a).strip()}
    excl_set = {a.lower() for a in (excluded_accounts or []) if str(a).strip()}
    enabled_set = {str(a).lower() for a in (cfg.get("enabledAccounts") or [])}

    acc_meta = {
        str(a.get("alias", "")).lower(): a
        for a in (cfg.get("accounts") or [])
        if isinstance(a, dict) and a.get("alias")
    }

    candidates: List[Dict[str, Any]] = []
    for idx, live in enumerate(live_accounts):
        alias = str(live.get("alias") or "").strip()
        if not alias:
            continue
        low = alias.lower()
        if low in excl_set:
            continue
        if req_set and low not in req_set:
            continue
        if not req_set and enabled_set and low not in enabled_set:
            continue
        if live.get("unauthenticated"):
            continue
        balance = live.get("balance")
        if balance is not None and float(balance) < float(min_cu):
            continue

        meta = acc_meta.get(low) or {}
        exp_str = str(meta.get("membershipExpiresAt") or "").strip()
        permanent = bool(meta.get("membershipPermanent"))
        auto_renew = meta.get("membershipAutoRenew")
        days_rem: Optional[int] = None
        if not permanent and exp_str:
            parsed = drive_api.parse_date_string(exp_str)
            if parsed is not None:
                days_rem = (parsed - today).days

        # Expiring soon & NOT auto-renewing -> burn these CU before they expire!
        is_expiring_burn = (
            days_rem is not None
            and 0 <= days_rem <= warn
            and auto_renew is not True
        )
        is_expired = days_rem is not None and days_rem < 0

        entry = dict(live)
        entry.update(
            {
                "membershipExpiresAt": exp_str or None,
                "daysRemaining": days_rem,
                "membershipAutoRenew": auto_renew,
                "membershipPermanent": permanent,
                "expiringBurnPriority": is_expiring_burn,
                "membershipExpired": is_expired,
                "_order": idx,
            }
        )
        candidates.append(entry)

    if strategy == "expiring_first":
        candidates.sort(
            key=lambda a: (
                1 if a.get("membershipExpired") else 0,
                0 if a.get("expiringBurnPriority") else 1,
                a.get("daysRemaining") if a.get("expiringBurnPriority") and a.get("daysRemaining") is not None else 99999,
                a.get("active") if a.get("active") is not None else 99,
                -(float(a["balance"]) if a.get("balance") is not None else -1.0),
            )
        )
    elif strategy == "highest_balance":
        candidates.sort(
            key=lambda a: (
                a.get("active") if a.get("active") is not None else 99,
                -(float(a["balance"]) if a.get("balance") is not None else -1.0),
            )
        )
    elif strategy == "round_robin":
        candidates.sort(
            key=lambda a: (
                a.get("active") if a.get("active") is not None else 99,
                a.get("_order", 0),
            )
        )

    for c in candidates:
        c.pop("_order", None)
    return candidates


# ---------------------------------------------------------------------------
# 2. Webhook Notifier (Feishu / DingTalk / WeCom / Telegram / Generic)
# ---------------------------------------------------------------------------


def _format_webhook_payload(hook_type: str, event: str, title: str, message: str, data: Dict[str, Any], hook_cfg: Dict[str, Any]) -> Dict[str, Any]:
    ht = (hook_type or "generic").strip().lower()
    text_body = f"[{title}]\n{message}"
    if ht == "feishu":
        return {"msg_type": "text", "content": {"text": text_body}}
    if ht == "dingtalk":
        return {"msgtype": "text", "text": {"content": text_body}}
    if ht == "wecom":
        return {"msgtype": "text", "text": {"content": text_body}}
    if ht == "telegram":
        return {"chat_id": str(hook_cfg.get("chatId") or ""), "text": text_body}
    return {
        "source": "google-colab-cowork-mcp",
        "event": event,
        "title": title,
        "message": message,
        "timestamp": _utc_now_iso(),
        "data": data,
    }


def dispatch_webhooks(
    cfg: Dict[str, Any],
    event: str,
    title: str,
    message: str,
    data: Optional[Dict[str, Any]] = None,
    extra_webhooks: Optional[List[Dict[str, Any]]] = None,
    http_post_fn: Optional[Callable[[str, Dict[str, Any], int], Tuple[int, str]]] = None,
) -> List[Dict[str, Any]]:
    hooks: List[Dict[str, Any]] = []
    for h in (cfg.get("webhooks") or []):
        if isinstance(h, dict) and h.get("url") and h.get("enabled", True):
            hooks.append(h)
    for h in (extra_webhooks or []):
        if isinstance(h, dict) and h.get("url"):
            hooks.append(h)

    results: List[Dict[str, Any]] = []
    payload_data = data or {}
    for hook in hooks:
        allowed_events = hook.get("events")
        if isinstance(allowed_events, list) and allowed_events and event != "test" and event not in allowed_events and "*" not in allowed_events:
            continue
        url = str(hook["url"]).strip()
        htype = str(hook.get("type") or "generic").strip().lower()
        body = _format_webhook_payload(htype, event, title, message, payload_data, hook)
        try:
            if http_post_fn is not None:
                status, resp_text = http_post_fn(url, body, 10)
            else:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json; charset=utf-8"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    status = int(resp.status)
                    resp_text = resp.read().decode("utf-8", errors="replace")[:400]
            results.append({"name": hook.get("name") or htype, "type": htype, "ok": 200 <= status < 300, "status": status, "response": resp_text})
        except Exception as exc:
            results.append({"name": hook.get("name") or htype, "type": htype, "ok": False, "error": str(exc)})
    return results


# ---------------------------------------------------------------------------
# 3. Cross-Account Drive Mount & Environment Cache Bootstrap
# ---------------------------------------------------------------------------


def prepare_cross_account_drive(
    cfg: Dict[str, Any],
    compute_alias: str,
    drive_alias: Optional[str] = None,
    mode: str = "auto",
    role: str = "writer",
    folder_id: Optional[str] = None,
    shortcut_name: Optional[str] = None,
    client_factory: Optional[Callable[[str, Dict[str, Any]], drive_api.DriveClient]] = None,
) -> Dict[str, Any]:
    """Prepare mounting a Google Drive belonging to `drive_alias` inside a Colab session running on `compute_alias`.

    Returns a plan dict describing:
      - mountNativeDrive (bool): whether `colab start --mount-drive` should be used
      - effectiveModelDir (str): the POSIX path inside Colab where the Drive folder is accessible
      - modeUsed (str): 'same_account' | 'shortcut' | 'rclone' | 'none'
      - rcloneConfigText / rcloneRemote / rcloneMountPoint (only for modeUsed == 'rclone')
    """
    if mode not in VALID_CROSS_DRIVE_MODES:
        raise RuntimeError(f"不支持的跨账号挂载模式: {mode}（可选: auto, shortcut, rclone, none）")

    folder_name = str(cfg.get("driveFolderName") or "模型库")
    target_drive = (drive_alias or str(cfg.get("driveAccount") or "") or compute_alias).strip()

    if mode == "none":
        return {
            "ok": True,
            "modeUsed": "none",
            "computeAccount": compute_alias,
            "driveAccount": target_drive,
            "mountNativeDrive": False,
            "effectiveModelDir": None,
        }

    if target_drive.lower() == compute_alias.lower():
        return {
            "ok": True,
            "modeUsed": "same_account",
            "computeAccount": compute_alias,
            "driveAccount": target_drive,
            "mountNativeDrive": True,
            "effectiveModelDir": f"/content/drive/MyDrive/{folder_name}",
            "note": "算力账号与 Drive 存储账号一致，直接使用 Colab 原生 --mount-drive。",
        }

    # Different accounts: try shortcut first if mode is 'shortcut' or 'auto'
    shortcut_err: Optional[str] = None
    if mode in ("shortcut", "auto"):
        can_try_shortcut = client_factory is not None or drive_api.has_account_token(target_drive, cfg)
        if can_try_shortcut:
            try:
                share_res = drive_api.share_library_with_accounts(
                    cfg=cfg,
                    source_alias=target_drive,
                    target_aliases=[compute_alias],
                    role=role,
                    folder_id=folder_id,
                    shortcut_name=shortcut_name or folder_name,
                    client_factory=client_factory,
                )
                tgt = (share_res.get("targets") or [{}])[0]
                if tgt.get("ok") and (tgt.get("shortcutReady") or mode == "shortcut"):
                    return {
                        "ok": bool(tgt.get("ok")),
                        "modeUsed": "shortcut",
                        "computeAccount": compute_alias,
                        "driveAccount": target_drive,
                        "mountNativeDrive": True,
                        "effectiveModelDir": tgt.get("mountPath") or f"/content/drive/MyDrive/{shortcut_name or folder_name}",
                        "shortcutReady": bool(tgt.get("shortcutReady")),
                        "shareResult": share_res,
                        "note": tgt.get("note"),
                    }
                shortcut_err = tgt.get("error") or tgt.get("shortcutError") or "目标账号尚未授权 Drive OAuth，无法自动创建快捷方式"
            except Exception as exc:
                shortcut_err = str(exc)
        else:
            shortcut_err = f"存储账号 '{target_drive}' 尚未授权 Drive OAuth"

        if mode == "shortcut":
            raise RuntimeError(f"跨账号 Shortcut 挂载准备失败: {shortcut_err}")

    # Fallback or explicit rclone mount mode
    if mode in ("rclone", "auto"):
        if not drive_api.has_account_token(target_drive, cfg) and client_factory is None:
            raise RuntimeError(
                f"无法以 rclone 跨账号挂载 '{target_drive}' 的 Drive（缺少 OAuth token）；"
                f"此前 Shortcut 尝试原因: {shortcut_err or '无'}"
            )
        resolved_folder_id = (folder_id or "").strip() or str(cfg.get("driveFolderId") or "").strip() or None
        rc_cfg = drive_api.build_rclone_drive_config(
            alias=target_drive,
            cfg=cfg,
            remote_name=f"cowork_{target_drive}",
            root_folder_id=resolved_folder_id,
        )
        mount_point = f"/content/drive_{re.sub(r'[^A-Za-z0-9_-]', '_', target_drive)}"
        effective_dir = mount_point if resolved_folder_id else f"{mount_point}/{folder_name}"
        return {
            "ok": True,
            "modeUsed": "rclone",
            "computeAccount": compute_alias,
            "driveAccount": target_drive,
            "mountNativeDrive": False,
            "effectiveModelDir": effective_dir,
            "rcloneMountPoint": mount_point,
            "rcloneRemote": rc_cfg["remoteName"],
            "rcloneConfigText": rc_cfg["configText"],
            "note": (
                f"将通过 rclone mount 在 Colab 内把账号 '{target_drive}' 的 Drive 挂载到 {mount_point}，"
                "并在任务结束/退出时自动卸载并清理临时凭证。"
            ),
        }

    raise RuntimeError(f"未能准备跨账号 Drive 挂载: {shortcut_err or '未知错误'}")


def build_remote_launcher_script(
    remote_script: str,
    drive_model_dir: Optional[str],
    job_id: str,
    relay_index: int = 0,
    ckpt_dir: Optional[str] = None,
    checkpoint_patterns: Optional[Sequence[str]] = None,
    resume_arg: Optional[str] = None,
    script_args: Optional[Sequence[str]] = None,
    enable_cache: bool = False,
    cache_archive: Optional[str] = None,
    rclone_mount_point: Optional[str] = None,
    rclone_remote: Optional[str] = None,
    rclone_conf_remote: Optional[str] = None,
) -> str:
    """Generate a POSIX shell launcher executed inside Colab with:
      - optional rclone cross-account Drive mount + trap cleanup
      - optional fast cold-start cache env (HF_HOME, TORCH_HOME, PIP_CACHE_DIR, venv archive)
      - automatic latest checkpoint discovery (COLAB_RESUME_FROM) & resume_arg injection
      - standardized COLAB_JOB_ID / COLAB_CKPT_DIR / COLAB_DONE_FILE / COLAB_DRIVE_MODEL_DIR exports
    """
    patterns = list(checkpoint_patterns or DEFAULT_CHECKPOINT_PATTERNS)
    lines: List[str] = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"export COLAB_JOB_ID={shlex.quote(job_id)}",
        f"export COLAB_RELAY_INDEX={shlex.quote(str(relay_index))}",
    ]

    if rclone_mount_point and rclone_remote and rclone_conf_remote:
        mp_q = shlex.quote(rclone_mount_point)
        rc_q = shlex.quote(rclone_conf_remote)
        rem_q = shlex.quote(f"{rclone_remote}:")
        lines += [
            "_cowork_cleanup() {",
            f"  fusermount -u {mp_q} 2>/dev/null || umount {mp_q} 2>/dev/null || true",
            f"  rm -f {rc_q} 2>/dev/null || true",
            "}",
            "trap _cowork_cleanup EXIT",
            f"chmod 600 {rc_q}",
            "if ! command -v rclone >/dev/null 2>&1; then",
            "  curl -fsSL https://rclone.org/install.sh | bash >/dev/null 2>&1 || apt-get update -qq && apt-get install -y -qq rclone >/dev/null 2>&1",
            "fi",
            f"mkdir -p {mp_q}",
            f"rclone mount {rem_q} {mp_q} --config {rc_q} --daemon --vfs-cache-mode writes --vfs-cache-max-age 1h --dir-cache-time 30s || {{ echo '[cowork] rclone mount failed' >&2; exit 21; }}",
            "sleep 2",
        ]

    if drive_model_dir:
        dm_q = shlex.quote(drive_model_dir)
        lines += [
            f"export COLAB_DRIVE_MODEL_DIR={dm_q}",
            f"mkdir -p {dm_q}",
        ]

    if enable_cache and drive_model_dir:
        cache_root = f"{drive_model_dir}/.cowork_cache"
        cr_q = shlex.quote(cache_root)
        lines += [
            f"mkdir -p {cr_q}/hf {cr_q}/torch {cr_q}/pip {cr_q}/xdg",
            f"export HF_HOME={shlex.quote(cache_root + '/hf')}",
            f"export TORCH_HOME={shlex.quote(cache_root + '/torch')}",
            f"export PIP_CACHE_DIR={shlex.quote(cache_root + '/pip')}",
            f"export XDG_CACHE_HOME={shlex.quote(cache_root + '/xdg')}",
        ]
        if cache_archive:
            arc_path = shlex.quote(f"{cache_root}/{cache_archive}")
            lines += [
                f"if [ -f {arc_path} ]; then",
                "  mkdir -p /content/.cowork_env",
                f"  if [[ {arc_path} == *.tar.zst ]]; then tar --zstd -xf {arc_path} -C /content/.cowork_env; else tar -xf {arc_path} -C /content/.cowork_env; fi",
                '  if [ -d /content/.cowork_env/bin ]; then export PATH="/content/.cowork_env/bin:$PATH"; fi',
                "fi",
            ]

    if ckpt_dir:
        ck_q = shlex.quote(ckpt_dir)
        done_file = f"{ckpt_dir}/.cowork_done"
        hb_file = f"{ckpt_dir}/.cowork_heartbeat.json"
        pat_json = shlex.quote(json.dumps(patterns))
        lines += [
            f"export COLAB_CKPT_DIR={ck_q}",
            f"export COLAB_DONE_FILE={shlex.quote(done_file)}",
            f"export COLAB_HEARTBEAT_FILE={shlex.quote(hb_file)}",
            f"mkdir -p {ck_q}",
            f"COLAB_RESUME_FROM=$(python3 - {ck_q} {pat_json} <<'PYEOF'",
            "import fnmatch, json, os, sys",
            "from pathlib import Path",
            "root = Path(sys.argv[1])",
            "patterns = json.loads(sys.argv[2])",
            "best = None",
            "best_mtime = -1.0",
            "if root.exists():",
            "    for p in root.iterdir():",
            "        if p.name.startswith('.cowork_') or p.name.endswith('.tmp'):",
            "            continue",
            "        if any(fnmatch.fnmatch(p.name, pat) for pat in patterns):",
            "            try:",
            "                mt = p.stat().st_mtime",
            "            except OSError:",
            "                continue",
            "            if mt > best_mtime:",
            "                best_mtime = mt",
            "                best = str(p)",
            "print(best or '')",
            "PYEOF",
            ")",
            'export COLAB_RESUME_FROM',
            'if [ -n "${COLAB_RESUME_FROM:-}" ]; then echo "[cowork] Auto-resume checkpoint detected: $COLAB_RESUME_FROM"; fi',
        ]

    cmd_parts = ["python3", shlex.quote(remote_script)]
    for a in (script_args or []):
        cmd_parts.append(shlex.quote(str(a)))
    base_cmd = " ".join(cmd_parts)
    if resume_arg and ckpt_dir:
        ra_q = shlex.quote(resume_arg)
        lines += [
            'if [ -n "${COLAB_RESUME_FROM:-}" ]; then',
            f'  {base_cmd} {ra_q} "$COLAB_RESUME_FROM"',
            "else",
            f"  {base_cmd}",
            "fi",
        ]
    else:
        lines.append(base_cmd)

    lines.append("exit $?")
    return "\n".join(lines) + "\n"

# ---------------------------------------------------------------------------
# 4. One-Click GPU Sniping (Multi-Account x GPU Priority + Hardware Verify)
# ---------------------------------------------------------------------------


def _classify_snipe_error(text: str) -> str:
    low = (text or "").lower()
    for pat in FATAL_ACCOUNT_ERROR_PATTERNS:
        if pat in low:
            return "fatal_account"
    for pat in TRANSIENT_SNIPE_ERROR_PATTERNS:
        if pat in low:
            return "transient"
    return "transient"


def query_live_usage(
    cfg: Dict[str, Any],
    aliases: Optional[Sequence[str]] = None,
    runner: Optional[RunnerFn] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    run_fn = runner or _default_runner
    target_aliases = list(aliases or cfg.get("enabledAccounts") or [])
    args = ["usage", *target_aliases] if target_aliases else ["usage"]
    rc, out, err = run_fn(_default_colabx_cmd(cfg, *args), 45)
    parsed = parse_usage_output(out)
    if rc != 0 and not parsed:
        return [], (err or out or "colabx usage 执行失败").strip()
    return parsed, None


def verify_remote_gpu(
    cfg: Dict[str, Any],
    alias: str,
    session_name: str,
    requested_gpu: Optional[str] = None,
    min_vram_gb: Optional[float] = None,
    runner: Optional[RunnerFn] = None,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    run_fn = runner or _default_runner
    smi_cmd = "nvidia-smi --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits"
    rc, out, err = run_fn(
        _default_colabx_cmd(cfg, "run", alias, "exec", "-s", session_name, smi_cmd),
        45,
    )
    if rc != 0:
        return False, None, f"nvidia-smi 执行失败 (rc={rc}): {(err or out).strip()[:300]}"
    info = parse_nvidia_smi_output(out)
    ok, msg = gpu_matches_requirement(info, requested_gpu=requested_gpu, min_vram_gb=min_vram_gb)
    return ok, info, msg


def snipe_gpu(
    cfg: Dict[str, Any],
    gpu_priority: Optional[Sequence[str]] = None,
    tpu_priority: Optional[Sequence[str]] = None,
    accounts: Optional[Sequence[str]] = None,
    excluded_accounts: Optional[Sequence[str]] = None,
    strategy: str = "expiring_first",
    min_cu: float = 0.5,
    min_vram_gb: Optional[float] = None,
    high_mem: bool = False,
    mount_drive: bool = False,
    drive_account: Optional[str] = None,
    cross_drive_mode: str = "auto",
    cross_drive_role: str = "writer",
    session_prefix: str = "snipe",
    max_wait_seconds: int = 300,
    poll_interval: int = 15,
    max_attempts: int = 20,
    verify_gpu: bool = True,
    dry_run: bool = False,
    runner: Optional[RunnerFn] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    now_fn: Optional[Callable[[], float]] = None,
    now_date: Optional[dt.date] = None,
    client_factory: Optional[Callable[[str, Dict[str, Any]], drive_api.DriveClient]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """One-click GPU sniping across multiple accounts and GPU tiers with hardware verification."""
    run_fn = runner or _default_runner
    sleeper = sleep_fn or time.sleep
    clock = now_fn or time.time

    gpus = [g.strip().upper() for g in (gpu_priority or []) if str(g).strip()]
    tpus = [t.strip().upper() for t in (tpu_priority or []) if str(t).strip()]
    if gpus and tpus:
        raise RuntimeError("不能同时指定 gpu_priority 和 tpu_priority。")
    for g in gpus:
        if g not in VALID_GPUS:
            raise RuntimeError(f"不支持的 GPU 型号: {g}（可选: {', '.join(sorted(VALID_GPUS))}）")
    for t in tpus:
        if t not in VALID_TPUS:
            raise RuntimeError(f"不支持的 TPU 型号: {t}（可选: {', '.join(sorted(VALID_TPUS))}）")

    tiers: List[Tuple[str, Optional[str]]] = (
        [("gpu", g) for g in gpus]
        if gpus
        else ([("tpu", t) for t in tpus] if tpus else [("cpu", None)])
    )

    live_accounts, usage_err = query_live_usage(cfg, aliases=accounts, runner=run_fn)
    ranked = rank_accounts_for_compute(
        cfg=cfg,
        live_accounts=live_accounts,
        strategy=strategy,
        min_cu=min_cu,
        requested_accounts=accounts,
        excluded_accounts=excluded_accounts,
        now_date=now_date,
    )

    if not ranked and dry_run:
        fallback_aliases = list(accounts or cfg.get("enabledAccounts") or [])
        excl = {a.lower() for a in (excluded_accounts or [])}
        synthetic = [
            {"alias": a, "email": "", "balance": None, "rate": None, "active": 0, "unauthenticated": False}
            for a in fallback_aliases
            if a.lower() not in excl
        ]
        ranked = rank_accounts_for_compute(
            cfg=cfg,
            live_accounts=synthetic,
            strategy=strategy,
            min_cu=0.0,
            requested_accounts=accounts,
            excluded_accounts=excluded_accounts,
            now_date=now_date,
        )

    plan_matrix = [
        {"tierKind": tk, "accelerator": acc_type, "account": acc["alias"], "balance": acc.get("balance"), "expiringBurnPriority": acc.get("expiringBurnPriority")}
        for tk, acc_type in tiers
        for acc in ranked
    ]

    if dry_run:
        return {
            "ok": len(ranked) > 0,
            "dryRun": True,
            "strategy": strategy,
            "tiers": [{"kind": tk, "accelerator": ac} for tk, ac in tiers],
            "rankedAccounts": ranked,
            "attemptMatrix": plan_matrix,
            "usageWarning": usage_err,
            "mountDrive": mount_drive,
            "driveAccount": drive_account or cfg.get("driveAccount") or None,
            "crossDriveMode": cross_drive_mode,
            "verifyGpu": verify_gpu,
            "maxWaitSeconds": max_wait_seconds,
            "pollInterval": poll_interval,
            "maxAttempts": max_attempts,
        }

    if not ranked:
        raise RuntimeError(
            f"没有符合条件的可抢卡账号（strategy={strategy}, min_cu={min_cu}）。"
            + (f" usage 错误: {usage_err}" if usage_err else "")
        )

    start_ts = clock()
    attempts: List[Dict[str, Any]] = []
    dead_accounts: set[str] = set()
    attempt_no = 0
    round_no = 0

    while True:
        round_no += 1
        active_accounts = [a for a in ranked if a["alias"].lower() not in dead_accounts]
        if not active_accounts:
            break

        for tk, acc_type in tiers:
            for acc in active_accounts:
                alias = str(acc["alias"])
                if alias.lower() in dead_accounts:
                    continue
                if attempt_no >= max_attempts:
                    break
                if attempt_no > 0 and (clock() - start_ts) >= max_wait_seconds:
                    break

                attempt_no += 1
                safe_prefix = re.sub(r"[^A-Za-z0-9._-]", "-", session_prefix or "snipe")[:24]
                session_name = f"{safe_prefix}-{int(clock())}-{attempt_no}"

                drive_plan: Optional[Dict[str, Any]] = None
                native_mount = False
                if mount_drive:
                    try:
                        drive_plan = prepare_cross_account_drive(
                            cfg=cfg,
                            compute_alias=alias,
                            drive_alias=drive_account,
                            mode=cross_drive_mode,
                            role=cross_drive_role,
                            client_factory=client_factory,
                        )
                        native_mount = bool(drive_plan.get("mountNativeDrive"))
                    except Exception as exc:
                        attempts.append(
                            {
                                "attempt": attempt_no,
                                "account": alias,
                                "accelerator": acc_type or "CPU",
                                "ok": False,
                                "phase": "prepare_drive",
                                "error": str(exc),
                            }
                        )
                        if log_cb:
                            log_cb(f"[snipe #{attempt_no}] {alias}/{acc_type or 'CPU'} Drive 准备失败: {exc}")
                        continue

                start_args = ["run", alias, "start", "-s", session_name]
                if tk == "gpu" and acc_type:
                    start_args += ["--gpu", acc_type]
                elif tk == "tpu" and acc_type:
                    start_args += ["--tpu", acc_type]
                if high_mem:
                    start_args.append("--high-mem")
                if native_mount:
                    start_args.append("--mount-drive")

                if log_cb:
                    log_cb(f"[snipe #{attempt_no}] 尝试账号 {alias} 抢占 {acc_type or 'CPU'} (session={session_name})...")

                rc, out, err = run_fn(_default_colabx_cmd(cfg, *start_args), 180)
                combined = (err or out or "").strip()
                if rc != 0:
                    err_kind = _classify_snipe_error(combined)
                    attempts.append(
                        {
                            "attempt": attempt_no,
                            "account": alias,
                            "accelerator": acc_type or "CPU",
                            "session": session_name,
                            "ok": False,
                            "phase": "start",
                            "errorKind": err_kind,
                            "error": combined[-400:],
                        }
                    )
                    if err_kind == "fatal_account":
                        dead_accounts.add(alias.lower())
                    if log_cb:
                        log_cb(f"[snipe #{attempt_no}] 失败 ({err_kind}): {combined[-200:]}")
                    continue

                gpu_info: Optional[Dict[str, Any]] = None
                verify_msg = "未启用硬件校验"
                if tk == "gpu" and verify_gpu:
                    v_ok, gpu_info, verify_msg = verify_remote_gpu(
                        cfg=cfg,
                        alias=alias,
                        session_name=session_name,
                        requested_gpu=acc_type,
                        min_vram_gb=min_vram_gb,
                        runner=run_fn,
                    )
                    if not v_ok:
                        run_fn(_default_colabx_cmd(cfg, "run", alias, "stop", "-s", session_name), 60)
                        attempts.append(
                            {
                                "attempt": attempt_no,
                                "account": alias,
                                "accelerator": acc_type,
                                "session": session_name,
                                "ok": False,
                                "phase": "verify_gpu",
                                "gpuInfo": gpu_info,
                                "error": verify_msg,
                                "autoStoppedBadSession": True,
                            }
                        )
                        if log_cb:
                            log_cb(f"[snipe #{attempt_no}] 验卡未通过并已释放: {verify_msg}")
                        continue

                result = {
                    "ok": True,
                    "account": alias,
                    "session": session_name,
                    "tierKind": tk,
                    "accelerator": acc_type or "CPU",
                    "gpuInfo": gpu_info,
                    "verifyMessage": verify_msg,
                    "balanceBefore": acc.get("balance"),
                    "expiringBurnPriority": acc.get("expiringBurnPriority"),
                    "driveMount": drive_plan,
                    "attemptsCount": attempt_no,
                    "elapsedSeconds": round(max(0.0, clock() - start_ts), 2),
                    "attempts": attempts,
                }
                dispatch_webhooks(
                    cfg,
                    event="gpu_snipe_success",
                    title="Colab 抢卡成功",
                    message=f"账号 {alias} 成功抢到 {acc_type or 'CPU'} (session={session_name}) | {verify_msg}",
                    data={"account": alias, "session": session_name, "accelerator": acc_type or "CPU", "gpuInfo": gpu_info},
                )
                return result

            if attempt_no >= max_attempts or (clock() - start_ts) >= max_wait_seconds:
                break

        if attempt_no >= max_attempts or (clock() - start_ts) >= max_wait_seconds:
            break

        wait_s = min(float(poll_interval) * min(round_no, 4), max(0.0, max_wait_seconds - (clock() - start_ts)))
        if wait_s <= 0:
            break
        if log_cb:
            log_cb(f"[snipe] 第 {round_no} 轮未命中，冷却 {wait_s:.1f}s 后重试...")
        sleeper(wait_s)

    return {
        "ok": False,
        "error": f"抢卡失败：共尝试 {attempt_no} 次（耗时 {round(max(0.0, clock() - start_ts), 1)}s），未获取到可用算力。",
        "attemptsCount": attempt_no,
        "elapsedSeconds": round(max(0.0, clock() - start_ts), 2),
        "deadAccounts": sorted(dead_accounts),
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# 5. Remote Interactive Exec & Orphan Session Auditor / Reaper
# ---------------------------------------------------------------------------


def colab_exec(
    cfg: Dict[str, Any],
    alias: str,
    session_name: str,
    command: str,
    timeout: int = 300,
    runner: Optional[RunnerFn] = None,
) -> Dict[str, Any]:
    run_fn = runner or _default_runner
    rc, out, err = run_fn(_default_colabx_cmd(cfg, "run", alias, "exec", "-s", session_name, command), timeout)
    return {
        "ok": rc == 0,
        "account": alias,
        "session": session_name,
        "command": command,
        "exitCode": rc,
        "stdout": out,
        "stderr": err,
    }


def _parse_colab_list_sessions(raw: str) -> List[Dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
        if isinstance(parsed, dict) and isinstance(parsed.get("sessions"), list):
            return [x for x in parsed["sessions"] if isinstance(x, dict)]
    except Exception:
        pass

    sessions: List[Dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("---") or s.startswith("===") or s.lower().startswith("no active") or s.lower().startswith("name "):
            continue
        m_kv = re.search(r"(?:session|name)\s*[:=]\s*([A-Za-z0-9._-]+)", s, re.I)
        if m_kv:
            sessions.append({"name": m_kv.group(1), "raw": s})
            continue
        parts = re.split(r"\s{2,}|\t", s)
        if parts and re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$", parts[0]):
            sessions.append({"name": parts[0], "detail": " ".join(parts[1:]), "raw": s})
    return sessions


def reap_orphans(
    cfg: Dict[str, Any],
    accounts: Optional[Sequence[str]] = None,
    check_gpu_idle: bool = True,
    idle_util_threshold: float = 5.0,
    stop_all: bool = False,
    dry_run: bool = True,
    runner: Optional[RunnerFn] = None,
) -> Dict[str, Any]:
    run_fn = runner or _default_runner
    live_accounts, usage_err = query_live_usage(cfg, aliases=accounts, runner=run_fn)
    active_job_sessions: set[Tuple[str, str]] = set()
    for job in list_jobs(cfg, limit=100):
        if job.get("status") in ("queued", "sniping", "running", "relaying"):
            if job.get("currentAccount") and job.get("currentSession"):
                active_job_sessions.add((str(job["currentAccount"]).lower(), str(job["currentSession"])))

    audited: List[Dict[str, Any]] = []
    stopped_actions: List[Dict[str, Any]] = []

    for acc in live_accounts:
        if acc.get("unauthenticated"):
            continue
        alias = str(acc["alias"])
        active_cnt = acc.get("active")
        if active_cnt == 0:
            audited.append({"account": alias, "activeCount": 0, "sessions": []})
            continue

        rc_ls, out_ls, _ = run_fn(_default_colabx_cmd(cfg, "run", alias, "list"), 30)
        sessions = _parse_colab_list_sessions(out_ls) if rc_ls == 0 else []
        acc_report: Dict[str, Any] = {
            "account": alias,
            "balance": acc.get("balance"),
            "rate": acc.get("rate"),
            "activeCount": active_cnt,
            "sessions": [],
        }

        if not sessions and (active_cnt and active_cnt > 0):
            candidate = {
                "name": "__all__",
                "orphan": True,
                "reason": "usage 显示存在活跃实例但本地会话列表未登记",
                "shouldStop": True,
            }
            acc_report["sessions"].append(candidate)
            if not dry_run:
                rc_st, out_st, err_st = run_fn(_default_colabx_cmd(cfg, "run", alias, "stop", "--all"), 60)
                stopped_actions.append(
                    {"account": alias, "session": "__all__", "ok": rc_st == 0, "output": (out_st or err_st).strip()}
                )
            audited.append(acc_report)
            continue

        for sess in sessions:
            sname = str(sess.get("name") or "")
            tracked = (alias.lower(), sname) in active_job_sessions
            gpu_info: Optional[Dict[str, Any]] = None
            is_idle = False
            if check_gpu_idle and sname:
                _, gpu_info, _ = verify_remote_gpu(cfg, alias, sname, requested_gpu=None, runner=run_fn)
                if gpu_info and gpu_info.get("utilizationGpuPct") is not None:
                    is_idle = float(gpu_info["utilizationGpuPct"]) <= float(idle_util_threshold)

            should_stop = bool(stop_all or (not tracked and (not check_gpu_idle or is_idle or gpu_info is None)))
            reason = (
                "强制停止全部活跃会话 (stop_all=true)"
                if stop_all
                else (
                    "受控异步任务运行中（保留）"
                    if tracked
                    else (
                        f"未受控且 GPU 利用率空闲 ({gpu_info.get('utilizationGpuPct')}% <= {idle_util_threshold}%)"
                        if (gpu_info and is_idle)
                        else ("未受控的孤儿会话" if not tracked else "活跃使用中")
                    )
                )
            )
            acc_report["sessions"].append(
                {
                    "name": sname,
                    "trackedByJob": tracked,
                    "gpuInfo": gpu_info,
                    "isIdle": is_idle,
                    "shouldStop": should_stop,
                    "reason": reason,
                }
            )
            if should_stop and not dry_run and sname:
                rc_st, out_st, err_st = run_fn(_default_colabx_cmd(cfg, "run", alias, "stop", "-s", sname), 60)
                stopped_actions.append(
                    {"account": alias, "session": sname, "ok": rc_st == 0, "output": (out_st or err_st).strip()}
                )
        audited.append(acc_report)

    candidates_count = sum(1 for a in audited for s in a.get("sessions", []) if s.get("shouldStop"))
    return {
        "ok": True,
        "dryRun": dry_run,
        "usageWarning": usage_err,
        "candidatesCount": candidates_count,
        "stoppedCount": sum(1 for x in stopped_actions if x.get("ok")),
        "accounts": audited,
        "stopped": stopped_actions,
    }

# ---------------------------------------------------------------------------
# 6. Async Long-Running Job Manager + Auto-Resume & Cross-Account Relay
# ---------------------------------------------------------------------------


def job_state_path(job_id: str, cfg: Optional[Dict[str, Any]] = None) -> Path:
    return jobs_dir(cfg) / f"{job_id}.json"


def job_log_path(job_id: str, cfg: Optional[Dict[str, Any]] = None) -> Path:
    return jobs_dir(cfg) / f"{job_id}.log"


def save_job_state(job: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> Path:
    p = job_state_path(str(job["jobId"]), cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    job["updatedAt"] = _utc_now_iso()
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def load_job_state(job_id: str, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    p = job_state_path(job_id, cfg)
    if not p.is_file():
        raise RuntimeError(f"找不到任务记录: {job_id}")
    return json.loads(p.read_text(encoding="utf-8"))


def append_job_log(job_id: str, line: str, cfg: Optional[Dict[str, Any]] = None) -> None:
    p = job_log_path(job_id, cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%H:%M:%S")
    with p.open("a", encoding="utf-8") as fh:
        for seg in str(line).splitlines() or [""]:
            fh.write(f"[{ts}] {seg}\n")


def list_jobs(cfg: Optional[Dict[str, Any]] = None, limit: int = 20) -> List[Dict[str, Any]]:
    d = jobs_dir(cfg)
    if not d.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for p in d.glob("*.json"):
        try:
            items.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    items.sort(key=lambda x: str(x.get("updatedAt") or x.get("createdAt") or ""), reverse=True)
    return items[: max(1, limit)]


def read_job_logs(job_id: str, cfg: Optional[Dict[str, Any]] = None, tail: int = 120) -> Dict[str, Any]:
    job = load_job_state(job_id, cfg)
    lp = job_log_path(job_id, cfg)
    lines: List[str] = []
    if lp.is_file():
        all_lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
        lines = all_lines[-max(1, tail) :]
    return {
        "ok": True,
        "jobId": job_id,
        "status": job.get("status"),
        "currentAccount": job.get("currentAccount"),
        "currentSession": job.get("currentSession"),
        "relayCount": job.get("relayCount", 0),
        "logPath": str(lp),
        "lineCount": len(lines),
        "logs": "\n".join(lines),
    }


def cancel_job(
    job_id: str,
    cfg: Dict[str, Any],
    runner: Optional[RunnerFn] = None,
) -> Dict[str, Any]:
    run_fn = runner or _default_runner
    job = load_job_state(job_id, cfg)
    job["cancelRequested"] = True
    prev_status = job.get("status")

    worker_killed = False
    pid = job.get("workerPid")
    if isinstance(pid, int) and pid > 0 and pid != os.getpid():
        try:
            os.kill(pid, signal.SIGTERM)
            worker_killed = True
        except Exception:
            worker_killed = False

    session_stopped = False
    stop_output = ""
    acc = job.get("currentAccount")
    sess = job.get("currentSession")
    if acc and sess:
        rc, out, err = run_fn(_default_colabx_cmd(cfg, "run", str(acc), "stop", "-s", str(sess)), 60)
        session_stopped = rc == 0
        stop_output = (out or err).strip()

    if prev_status not in ("completed", "failed"):
        job["status"] = "cancelled"
        job["finishedAt"] = _utc_now_iso()
    save_job_state(job, cfg)
    append_job_log(job_id, f"收到取消指令: worker_killed={worker_killed}, session_stopped={session_stopped}", cfg)
    return {
        "ok": True,
        "jobId": job_id,
        "previousStatus": prev_status,
        "status": job["status"],
        "workerKilled": worker_killed,
        "sessionStopped": session_stopped,
        "stopOutput": stop_output,
    }


def create_job_record(cfg: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    script = Path(str(spec["script"])).resolve()
    if not script.is_file():
        raise RuntimeError(f"训练/推理脚本不存在: {script}")

    job_id = str(spec.get("jobId") or f"job-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}")
    gpu_priority = [g.strip().upper() for g in (spec.get("gpuPriority") or []) if str(g).strip()]
    tpu_priority = [t.strip().upper() for t in (spec.get("tpuPriority") or []) if str(t).strip()]
    if gpu_priority and tpu_priority:
        raise RuntimeError("不能同时指定 gpuPriority 和 tpuPriority。")
    for g in gpu_priority:
        if g not in VALID_GPUS:
            raise RuntimeError(f"不支持的 GPU 型号: {g}")
    for t in tpu_priority:
        if t not in VALID_TPUS:
            raise RuntimeError(f"不支持的 TPU 型号: {t}")

    strategy = str(spec.get("strategy") or "expiring_first")
    if strategy not in VALID_STRATEGIES:
        raise RuntimeError(f"不支持的调度策略: {strategy}")

    cross_drive_mode = str(spec.get("crossDriveMode") or "auto")
    if cross_drive_mode not in VALID_CROSS_DRIVE_MODES:
        raise RuntimeError(f"不支持的跨账号 Drive 挂载模式: {cross_drive_mode}")

    enabled_roots = list(cfg.get("enabledLocalRoots") or [])
    out_dir = (
        str(Path(str(spec["outDir"])).resolve())
        if spec.get("outDir")
        else (str(Path(enabled_roots[0]).resolve()) if enabled_roots else str(Path.cwd()))
    )

    now_iso = _utc_now_iso()
    return {
        "jobId": job_id,
        "status": "queued",
        "createdAt": now_iso,
        "updatedAt": now_iso,
        "startedAt": None,
        "finishedAt": None,
        "workerPid": None,
        "cancelRequested": False,
        "spec": {
            "script": str(script),
            "scriptArgs": list(spec.get("scriptArgs") or []),
            "accounts": list(spec.get("accounts") or []),
            "strategy": strategy,
            "gpuPriority": gpu_priority,
            "tpuPriority": tpu_priority,
            "highMem": bool(spec.get("highMem")),
            "minCu": float(spec.get("minCu") if spec.get("minCu") is not None else 0.5),
            "minVramGb": spec.get("minVramGb"),
            "verifyGpu": bool(spec.get("verifyGpu", True)),
            "snipeMaxWaitSeconds": int(spec.get("snipeMaxWaitSeconds") or 300),
            "snipePollInterval": int(spec.get("snipePollInterval") or 15),
            "snipeMaxAttempts": int(spec.get("snipeMaxAttempts") or 20),
            "mountDrive": bool(spec.get("mountDrive", True)),
            "driveAccount": spec.get("driveAccount") or cfg.get("driveAccount") or None,
            "crossDriveMode": cross_drive_mode,
            "crossDriveRole": str(spec.get("crossDriveRole") or "writer"),
            "autoResume": bool(spec.get("autoResume", True)),
            "maxRelays": int(spec.get("maxRelays") if spec.get("maxRelays") is not None else 5),
            "relayDelaySeconds": int(spec.get("relayDelaySeconds") if spec.get("relayDelaySeconds") is not None else 10),
            "checkpointDir": spec.get("checkpointDir") or None,
            "checkpointPatterns": list(spec.get("checkpointPatterns") or DEFAULT_CHECKPOINT_PATTERNS),
            "resumeArg": spec.get("resumeArg") or None,
            "enableCache": bool(spec.get("enableCache", True)),
            "cacheArchive": spec.get("cacheArchive") or None,
            "uploads": list(spec.get("uploads") or []),
            "downloads": list(spec.get("downloads") or []),
            "outDir": out_dir,
            "keepOnSuccess": bool(spec.get("keepOnSuccess", False)),
            "maxCuBudget": float(spec["maxCuBudget"]) if spec.get("maxCuBudget") is not None else None,
            "maxRuntimeMinutes": float(spec["maxRuntimeMinutes"]) if spec.get("maxRuntimeMinutes") is not None else None,
            "idleGpuMinutes": float(spec["idleGpuMinutes"]) if spec.get("idleGpuMinutes") is not None else None,
            "stepTimeoutSeconds": int(spec.get("stepTimeoutSeconds") or 7200),
        },
        "currentAccount": None,
        "currentSession": None,
        "currentGpu": None,
        "currentDriveMount": None,
        "relayCount": 0,
        "cuConsumedTotal": 0.0,
        "downloadedFiles": [],
        "excludedAccounts": [],
        "relays": [],
        "error": None,
        "logPath": str(job_log_path(job_id, cfg)),
    }


def spawn_detached_job_worker(job_id: str, cfg: Dict[str, Any]) -> int:
    py = str(cfg.get("pythonCommand") or sys.executable or "python")
    cowork_py = str(TOOLS_DIR / "cowork.py")
    cmd = [py, "-B", cowork_py, "_job-worker", "--job-id", job_id]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    kwargs: Dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": env,
        "close_fds": True,
    }
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        kwargs["creationflags"] = creationflags
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    return int(proc.pid)


def submit_job(
    cfg: Dict[str, Any],
    spec: Dict[str, Any],
    dry_run: bool = False,
    sync: bool = False,
    runner: Optional[RunnerFn] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    now_fn: Optional[Callable[[], float]] = None,
    client_factory: Optional[Callable[[str, Dict[str, Any]], drive_api.DriveClient]] = None,
) -> Dict[str, Any]:
    job = create_job_record(cfg, spec)
    if dry_run:
        snipe_preview = snipe_gpu(
            cfg=cfg,
            gpu_priority=job["spec"]["gpuPriority"],
            tpu_priority=job["spec"]["tpuPriority"],
            accounts=job["spec"]["accounts"] or None,
            strategy=job["spec"]["strategy"],
            min_cu=job["spec"]["minCu"],
            min_vram_gb=job["spec"]["minVramGb"],
            high_mem=job["spec"]["highMem"],
            mount_drive=job["spec"]["mountDrive"],
            drive_account=job["spec"]["driveAccount"],
            cross_drive_mode=job["spec"]["crossDriveMode"],
            verify_gpu=job["spec"]["verifyGpu"],
            dry_run=True,
            runner=runner,
        )
        return {
            "ok": True,
            "dryRun": True,
            "jobId": job["jobId"],
            "spec": job["spec"],
            "snipePreview": snipe_preview,
        }

    save_job_state(job, cfg)
    append_job_log(
        job["jobId"],
        f"任务已创建: script={job['spec']['script']}, gpuPriority={job['spec']['gpuPriority']}, autoResume={job['spec']['autoResume']}",
        cfg,
    )

    if sync:
        return run_managed_job(
            job_id=job["jobId"],
            cfg=cfg,
            runner=runner,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            client_factory=client_factory,
        )

    pid = spawn_detached_job_worker(job["jobId"], cfg)
    job["workerPid"] = pid
    save_job_state(job, cfg)
    return {
        "ok": True,
        "async": True,
        "jobId": job["jobId"],
        "status": job["status"],
        "workerPid": pid,
        "logPath": job["logPath"],
        "statePath": str(job_state_path(job["jobId"], cfg)),
        "nextSteps": "使用 cowork_job_status 查看进度，使用 cowork_job_logs 查看实时日志，或使用 cowork_job_cancel 中止并释放 GPU。",
    }


def _resolve_upload_pairs(raw_uploads: Sequence[str]) -> List[Tuple[Path, str]]:
    pairs: List[Tuple[Path, str]] = []
    for item in raw_uploads:
        if ":" in item and not Path(item).exists():
            lp_s, rp = item.rsplit(":", 1)
            lp = Path(lp_s).resolve()
        else:
            lp = Path(item).resolve()
            rp = f"/content/{lp.name}"
        if not lp.exists():
            raise RuntimeError(f"待上传文件不存在: {lp}")
        pairs.append((lp, rp))
    return pairs


def run_managed_job(
    job_id: str,
    cfg: Dict[str, Any],
    runner: Optional[RunnerFn] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    now_fn: Optional[Callable[[], float]] = None,
    client_factory: Optional[Callable[[str, Dict[str, Any]], drive_api.DriveClient]] = None,
) -> Dict[str, Any]:
    run_fn = runner or _default_runner
    sleeper = sleep_fn or time.sleep
    clock = now_fn or time.time

    job = load_job_state(job_id, cfg)
    spec = job["spec"]
    job["workerPid"] = os.getpid()
    job["startedAt"] = job.get("startedAt") or _utc_now_iso(clock())
    job["status"] = "sniping"
    save_job_state(job, cfg)

    start_ts = clock()
    max_relays = int(spec.get("maxRelays", 5)) if spec.get("autoResume", True) else 0
    excluded_accounts: List[str] = list(job.get("excludedAccounts") or [])
    uploads = _resolve_upload_pairs(spec.get("uploads") or [])
    script_path = Path(str(spec["script"]))
    out_dir = Path(str(spec["outDir"]))
    max_cu_budget = spec.get("maxCuBudget")
    max_runtime_min = spec.get("maxRuntimeMinutes")
    idle_gpu_min = spec.get("idleGpuMinutes")

    def log(msg: str) -> None:
        append_job_log(job_id, msg, cfg)

    for relay_idx in range(0, max_relays + 1):
        fresh = load_job_state(job_id, cfg)
        if fresh.get("cancelRequested"):
            job["cancelRequested"] = True
            job["status"] = "cancelled"
            job["finishedAt"] = _utc_now_iso(clock())
            save_job_state(job, cfg)
            log("检测到 cancelRequested，停止任务。")
            return job

        if max_cu_budget is not None and float(job.get("cuConsumedTotal") or 0.0) >= float(max_cu_budget):
            job["status"] = "budget_exceeded"
            job["error"] = f"已达到 CU 预算上限 ({job['cuConsumedTotal']:.2f} >= {max_cu_budget})"
            job["finishedAt"] = _utc_now_iso(clock())
            save_job_state(job, cfg)
            log(job["error"])
            dispatch_webhooks(cfg, "job_budget_exceeded", "Colab 任务触发 CU 预算熔断", job["error"], {"jobId": job_id})
            return job

        if max_runtime_min is not None and ((clock() - start_ts) / 60.0) >= float(max_runtime_min):
            job["status"] = "budget_exceeded"
            job["error"] = f"已达到最长运行时间上限 ({max_runtime_min} 分钟)"
            job["finishedAt"] = _utc_now_iso(clock())
            save_job_state(job, cfg)
            log(job["error"])
            dispatch_webhooks(cfg, "job_budget_exceeded", "Colab 任务触发时长熔断", job["error"], {"jobId": job_id})
            return job

        job["relayCount"] = relay_idx
        job["status"] = "sniping" if relay_idx == 0 else "relaying"
        save_job_state(job, cfg)
        log(f"=== 开始第 {relay_idx + 1} 轮算力调度 (relay={relay_idx}/{max_relays}) ===")

        try:
            snipe_res = snipe_gpu(
                cfg=cfg,
                gpu_priority=spec.get("gpuPriority"),
                tpu_priority=spec.get("tpuPriority"),
                accounts=spec.get("accounts") or None,
                excluded_accounts=excluded_accounts,
                strategy=spec.get("strategy") or "expiring_first",
                min_cu=float(spec.get("minCu", 0.5)),
                min_vram_gb=spec.get("minVramGb"),
                high_mem=bool(spec.get("highMem")),
                mount_drive=bool(spec.get("mountDrive", True)),
                drive_account=spec.get("driveAccount"),
                cross_drive_mode=spec.get("crossDriveMode") or "auto",
                cross_drive_role=spec.get("crossDriveRole") or "writer",
                session_prefix=f"j{job_id[-6:]}r{relay_idx}",
                max_wait_seconds=int(spec.get("snipeMaxWaitSeconds") or 300),
                poll_interval=int(spec.get("snipePollInterval") or 15),
                max_attempts=int(spec.get("snipeMaxAttempts") or 20),
                verify_gpu=bool(spec.get("verifyGpu", True)),
                dry_run=False,
                runner=run_fn,
                sleep_fn=sleeper,
                now_fn=clock,
                client_factory=client_factory,
                log_cb=log,
            )
        except Exception as exc:
            snipe_res = {"ok": False, "error": str(exc)}

        if not snipe_res.get("ok"):
            err_msg = str(snipe_res.get("error") or "抢卡失败")
            log(f"抢卡失败: {err_msg}")
            job["relays"].append({"relay": relay_idx, "ok": False, "phase": "snipe", "error": err_msg})
            if relay_idx < max_relays:
                sleeper(int(spec.get("relayDelaySeconds") or 10))
                continue
            job["status"] = "failed"
            job["error"] = err_msg
            job["finishedAt"] = _utc_now_iso(clock())
            save_job_state(job, cfg)
            dispatch_webhooks(cfg, "job_failed", "Colab 任务失败", f"{job_id}: {err_msg}", {"jobId": job_id})
            return job

        alias = str(snipe_res["account"])
        session_name = str(snipe_res["session"])
        balance_before = snipe_res.get("balanceBefore")
        drive_mount = snipe_res.get("driveMount") or {}
        effective_model_dir = drive_mount.get("effectiveModelDir")
        ckpt_dir = (
            str(spec["checkpointDir"])
            if spec.get("checkpointDir")
            else (f"{effective_model_dir}/_checkpoints/{job_id}" if effective_model_dir else f"/content/_checkpoints/{job_id}")
        )

        job["currentAccount"] = alias
        job["currentSession"] = session_name
        job["currentGpu"] = snipe_res.get("gpuInfo") or {"name": snipe_res.get("accelerator")}
        job["currentDriveMount"] = {k: v for k, v in drive_mount.items() if k != "rcloneConfigText"}
        job["status"] = "running"
        save_job_state(job, cfg)

        relay_record: Dict[str, Any] = {
            "relay": relay_idx,
            "account": alias,
            "session": session_name,
            "accelerator": snipe_res.get("accelerator"),
            "gpuInfo": snipe_res.get("gpuInfo"),
            "driveMountMode": drive_mount.get("modeUsed"),
            "ckptDir": ckpt_dir,
            "startedAt": _utc_now_iso(clock()),
        }

        temp_files: List[Path] = []
        run_rc = -1
        run_err: Optional[str] = None
        done_marker_found = False
        stopped = False

        try:
            rclone_conf_remote: Optional[str] = None
            if drive_mount.get("modeUsed") == "rclone" and drive_mount.get("rcloneConfigText"):
                rclone_conf_remote = f"/tmp/.cowork_rclone_{session_name}.conf"
                with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".conf", delete=False) as tf:
                    tf.write(str(drive_mount["rcloneConfigText"]))
                    local_rc_conf = Path(tf.name)
                temp_files.append(local_rc_conf)
                rc_u, out_u, err_u = run_fn(
                    _default_colabx_cmd(cfg, "run", alias, "upload", "-s", session_name, str(local_rc_conf), rclone_conf_remote),
                    120,
                )
                if rc_u != 0:
                    raise RuntimeError(f"上传临时 rclone 配置失败: {(err_u or out_u).strip()}")

            for lp, rp in uploads:
                rc_u, out_u, err_u = run_fn(
                    _default_colabx_cmd(cfg, "run", alias, "upload", "-s", session_name, str(lp), rp),
                    600,
                )
                if rc_u != 0:
                    raise RuntimeError(f"上传文件失败 ({lp.name}): {(err_u or out_u).strip()}")

            remote_script = f"/content/{script_path.name}"
            rc_s, out_s, err_s = run_fn(
                _default_colabx_cmd(cfg, "run", alias, "upload", "-s", session_name, str(script_path), remote_script),
                120,
            )
            if rc_s != 0:
                raise RuntimeError(f"上传脚本失败: {(err_s or out_s).strip()}")

            launcher_text = build_remote_launcher_script(
                remote_script=remote_script,
                drive_model_dir=effective_model_dir,
                job_id=job_id,
                relay_index=relay_idx,
                ckpt_dir=ckpt_dir if spec.get("autoResume", True) else None,
                checkpoint_patterns=spec.get("checkpointPatterns"),
                resume_arg=spec.get("resumeArg"),
                script_args=spec.get("scriptArgs"),
                enable_cache=bool(spec.get("enableCache", True)),
                cache_archive=spec.get("cacheArchive"),
                rclone_mount_point=drive_mount.get("rcloneMountPoint"),
                rclone_remote=drive_mount.get("rcloneRemote"),
                rclone_conf_remote=rclone_conf_remote,
            )
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".sh", newline="\n", delete=False) as tf:
                tf.write(launcher_text)
                local_launcher = Path(tf.name)
            temp_files.append(local_launcher)
            remote_launcher = f"/content/.cowork_launch_{job_id}_r{relay_idx}.sh"
            rc_l, out_l, err_l = run_fn(
                _default_colabx_cmd(cfg, "run", alias, "upload", "-s", session_name, str(local_launcher), remote_launcher),
                120,
            )
            if rc_l != 0:
                raise RuntimeError(f"上传启动器脚本失败: {(err_l or out_l).strip()}")

            stop_watchdog = threading.Event()
            guard_reason: Dict[str, str] = {}

            def watchdog_loop() -> None:
                idle_streak_start: Optional[float] = None
                while not stop_watchdog.wait(30.0):
                    try:
                        st = load_job_state(job_id, cfg)
                        if st.get("cancelRequested"):
                            guard_reason["reason"] = "cancelled"
                            run_fn(_default_colabx_cmd(cfg, "run", alias, "stop", "-s", session_name), 45)
                            return
                        if max_runtime_min is not None and ((clock() - start_ts) / 60.0) >= float(max_runtime_min):
                            guard_reason["reason"] = f"达到运行时间上限 ({max_runtime_min} min)"
                            run_fn(_default_colabx_cmd(cfg, "run", alias, "stop", "-s", session_name), 45)
                            return
                        if max_cu_budget is not None and balance_before is not None:
                            lv, _ = query_live_usage(cfg, aliases=[alias], runner=run_fn)
                            if lv and lv[0].get("balance") is not None:
                                est = float(job.get("cuConsumedTotal") or 0.0) + max(0.0, float(balance_before) - float(lv[0]["balance"]))
                                if est >= float(max_cu_budget):
                                    guard_reason["reason"] = f"达到 CU 预算上限 ({est:.2f} >= {max_cu_budget})"
                                    run_fn(_default_colabx_cmd(cfg, "run", alias, "stop", "-s", session_name), 45)
                                    return
                        if idle_gpu_min is not None and idle_gpu_min > 0:
                            _, gi, _ = verify_remote_gpu(cfg, alias, session_name, requested_gpu=None, runner=run_fn)
                            if gi and gi.get("utilizationGpuPct") is not None:
                                if float(gi["utilizationGpuPct"]) <= 2.0:
                                    if idle_streak_start is None:
                                        idle_streak_start = clock()
                                    elif ((clock() - idle_streak_start) / 60.0) >= float(idle_gpu_min):
                                        guard_reason["reason"] = f"GPU 持续空闲超过 {idle_gpu_min} 分钟，自动停机防烧费"
                                        run_fn(_default_colabx_cmd(cfg, "run", alias, "stop", "-s", session_name), 45)
                                        return
                                else:
                                    idle_streak_start = None
                    except Exception:
                        pass

            wd_thread: Optional[threading.Thread] = None
            if runner is None and (max_runtime_min or max_cu_budget or idle_gpu_min):
                wd_thread = threading.Thread(target=watchdog_loop, daemon=True)
                wd_thread.start()

            try:
                log(f"开始在 {alias}/{session_name} 执行 {remote_script} (ckptDir={ckpt_dir})")
                run_rc, run_out, run_err_txt = run_fn(
                    _default_colabx_cmd(cfg, "run", alias, "exec", "-s", session_name, f"bash {shlex.quote(remote_launcher)}"),
                    int(spec.get("stepTimeoutSeconds") or 7200),
                )
            finally:
                stop_watchdog.set()
                if wd_thread is not None:
                    wd_thread.join(timeout=2.0)

            if run_out:
                log(run_out[-4000:])
            if run_err_txt:
                log(f"[stderr] {run_err_txt[-2000:]}")

            if guard_reason.get("reason"):
                if guard_reason["reason"] == "cancelled":
                    job["cancelRequested"] = True
                else:
                    run_err = guard_reason["reason"]
                    job["status"] = "budget_exceeded"

            if run_rc == 0:
                done_marker_found = True
            elif spec.get("autoResume", True):
                rc_done, out_done, _ = run_fn(
                    _default_colabx_cmd(cfg, "run", alias, "exec", "-s", session_name, f"test -f {shlex.quote(ckpt_dir + '/.cowork_done')} && echo DONE"),
                    30,
                )
                if rc_done == 0 and "DONE" in out_done:
                    done_marker_found = True

            if done_marker_found and spec.get("downloads"):
                out_dir.mkdir(parents=True, exist_ok=True)
                for remote_item in spec["downloads"]:
                    local_target = out_dir / Path(str(remote_item)).name
                    rc_d, out_d, err_d = run_fn(
                        _default_colabx_cmd(cfg, "run", alias, "download", "-s", session_name, str(remote_item), str(local_target)),
                        900,
                    )
                    if rc_d != 0:
                        log(f"下载产物失败 ({remote_item}): {(err_d or out_d).strip()}")
                    else:
                        job["downloadedFiles"].append(str(local_target))
        except Exception as exc:
            run_err = str(exc)
            log(f"执行异常: {run_err}")
        finally:
            for tf in temp_files:
                try:
                    tf.unlink(missing_ok=True)
                except Exception:
                    pass
            should_keep = bool(done_marker_found and spec.get("keepOnSuccess"))
            if not should_keep:
                rc_st, _, _ = run_fn(_default_colabx_cmd(cfg, "run", alias, "stop", "-s", session_name), 60)
                stopped = rc_st == 0

            after_live, _ = query_live_usage(cfg, aliases=[alias], runner=run_fn)
            balance_after = after_live[0].get("balance") if after_live else None
            relay_cu = 0.0
            if balance_before is not None and balance_after is not None:
                relay_cu = round(max(0.0, float(balance_before) - float(balance_after)), 4)
                job["cuConsumedTotal"] = round(float(job.get("cuConsumedTotal") or 0.0) + relay_cu, 4)
            if balance_after is not None and float(balance_after) < float(spec.get("minCu", 0.5)):
                if alias.lower() not in {x.lower() for x in excluded_accounts}:
                    excluded_accounts.append(alias)
                    log(f"账号 {alias} 剩余余额 ({balance_after} CU) 低于阈值，下一轮接力将自动切换其他账号。")

            relay_record.update(
                {
                    "finishedAt": _utc_now_iso(clock()),
                    "exitCode": run_rc,
                    "completed": done_marker_found,
                    "autoStopped": stopped,
                    "balanceBefore": balance_before,
                    "balanceAfter": balance_after,
                    "cuConsumed": relay_cu,
                    "error": run_err,
                }
            )
            job["relays"].append(relay_record)
            job["excludedAccounts"] = excluded_accounts
            if not should_keep:
                job["currentSession"] = None
            save_job_state(job, cfg)

        if done_marker_found:
            job["status"] = "completed"
            job["error"] = None
            job["finishedAt"] = _utc_now_iso(clock())
            save_job_state(job, cfg)
            log(f"任务完成！共经历 {relay_idx + 1} 轮，累计消耗 {job['cuConsumedTotal']} CU。")
            dispatch_webhooks(
                cfg,
                event="job_completed",
                title="Colab 训练任务完成",
                message=f"{job_id} 已完成（账号 {alias}，接力 {relay_idx} 次，累计消耗 {job['cuConsumedTotal']} CU）",
                data={"jobId": job_id, "account": alias, "cuConsumedTotal": job["cuConsumedTotal"], "downloadedFiles": job["downloadedFiles"]},
            )
            return job

        if job.get("cancelRequested"):
            job["status"] = "cancelled"
            job["finishedAt"] = _utc_now_iso(clock())
            save_job_state(job, cfg)
            return job

        if job.get("status") == "budget_exceeded":
            job["error"] = run_err or "触发预算/时长/空闲熔断"
            job["finishedAt"] = _utc_now_iso(clock())
            save_job_state(job, cfg)
            dispatch_webhooks(cfg, "job_budget_exceeded", "Colab 任务触发熔断", f"{job_id}: {job['error']}", {"jobId": job_id})
            return job

        if spec.get("autoResume", True) and relay_idx < max_relays:
            delay_s = int(spec.get("relayDelaySeconds") or 10)
            log(f"第 {relay_idx + 1} 轮中断 (rc={run_rc})，{delay_s}s 后自动抢卡并从 {ckpt_dir} 续训...")
            dispatch_webhooks(
                cfg,
                event="job_relaying",
                title="Colab 任务中断，正在自动续训接力",
                message=f"{job_id} 在账号 {alias} 中断 (rc={run_rc})，准备第 {relay_idx + 2} 轮自动抢卡续训。",
                data={"jobId": job_id, "previousAccount": alias, "relayNext": relay_idx + 1},
            )
            sleeper(delay_s)
            continue

        job["status"] = "failed"
        job["error"] = run_err or f"脚本退出码 rc={run_rc}（已达最大续训接力次数 {max_relays}）"
        job["finishedAt"] = _utc_now_iso(clock())
        save_job_state(job, cfg)
        dispatch_webhooks(cfg, "job_failed", "Colab 任务失败", f"{job_id}: {job['error']}", {"jobId": job_id})
        return job

    return job
