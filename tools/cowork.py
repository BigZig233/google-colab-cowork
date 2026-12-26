#!/usr/bin/env python3
"""Google Colab Cowork — Agent-agnostic Colab compute & Google Drive model library / renewal CLI.

Reads and manages non-secret runtime settings from the user's cache directory
(or the path specified in COLAB_COWORK_CONFIG; never stores secrets inside the repo):
  - Windows: %LOCALAPPDATA%/google-colab-cowork/runtime-config.json
  - macOS:   ~/Library/Caches/google-colab-cowork/runtime-config.json
  - Linux:   $XDG_CACHE_HOME/google-colab-cowork/runtime-config.json (or ~/.cache/...)

Commands:
  cowork.py doctor [--json]
  cowork.py status [--json]
  cowork.py config-show [--json]
  cowork.py config-set --patch-json '{...}' [--json]
  cowork.py account-set-membership --account ALIAS [--expires-at YYYY-MM-DD | --permanent]
                                   [--plan NAME] [--auto-renew true|false] [--email EMAIL]
                                   [--drive-folder-id ID] [--rclone-remote REMOTE] [--enabled true|false] [--json]
  cowork.py run-job <script> [--account ALIAS] [--gpu T4|L4|A100|G4|H100] [--tpu V5E1|V6E1]
                    [--high-mem] [--mount-drive] [--upload LOCAL[:REMOTE]]...
                    [--download REMOTE]... [--out-dir DIR] [--session NAME]
                    [--keep] [--dry-run] [--json]
  cowork.py stop --account ALIAS [--session NAME | --all] [--json]
  cowork.py drive-auth <alias> [--no-gmail] [--no-browser] [--json]
  cowork.py drive-quota [--account ALIAS] [--json]
  cowork.py drive-list [--account ALIAS] [--folder-id ID] [--subfolder NAME] [--json]
  cowork.py drive-init [--account ALIAS] [--folder-id ID] [--json]
  cowork.py drive-upload <local_file> [--account ALIAS] [--folder-id ID] [--subfolder NAME] [--json]
  cowork.py drive-snippet
  cowork.py drive-renewal-check [--warn-days 7] [--refresh-gmail] [--include-disabled] [--json]
  cowork.py drive-migrate [--source ALIAS] [--target ALIAS] [--source-folder ID] [--target-folder ID]
                          [--target-name NAME] [--mode move|copy] [--warn-days 7]
                          [--dry-run | --execute] [--permanent-delete] [--no-skip-existing]
                          [--allow-expiring-target] [--refresh-gmail] [--no-update-config]
                          [--max-files N] [--json]
  cowork.py local-list [--limit N] [--json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import drive_api  # noqa: E402
import orchestrator
import cluster_manager  # noqa: E402


VALID_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
VALID_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
VALID_GPUS = {"T4", "L4", "G4", "A100", "H100"}
VALID_TPUS = {"V5E1", "V6E1"}

LOCAL_EXTENSIONS = {
    "video": {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"},
    "audio": {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"},
    "image": {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"},
    "record": {".json", ".jsonl", ".csv", ".tsv", ".log", ".yaml", ".yml"},
    "document": {".md", ".txt", ".pdf", ".html", ".htm"},
}


def user_cache_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "google-colab-cowork"


def runtime_config_path() -> Path:
    override = os.environ.get("COLAB_COWORK_CONFIG")
    if override:
        return Path(override)
    return user_cache_dir() / "runtime-config.json"


def default_colabx_path() -> str:
    candidate = TOOLS_DIR / "colabx.py"
    return str(candidate) if candidate.exists() else ""


def _normalize_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    data = dict(raw) if isinstance(raw, dict) else {}
    data.pop("orcaCommand", None)
    data.setdefault("pythonCommand", os.environ.get("COLAB_COWORK_PYTHON") or sys.executable or "python")
    data.setdefault("colabxPath", default_colabx_path())
    data.setdefault("gdrivePath", "")
    data.setdefault("rclonePath", shutil.which("rclone") or "rclone")
    data.setdefault("googleOAuthClientPath", os.environ.get("GOOGLE_OAUTH_CLIENT_PATH") or "")
    data.setdefault("driveAccount", "")
    data.setdefault("driveFolderId", "")
    data.setdefault("driveFolderName", "模型库")
    data.setdefault("driveSubfolders", ["diffusion_models", "text_encoders", "loras", "vae", "checkpoints"])
    data.setdefault("renewalWarnDays", 7)
    data.setdefault("hubUrl", os.environ.get("COLAB_HUB_URL") or "")
    data.setdefault("hubToken", os.environ.get("COLAB_HUB_TOKEN") or "")

    # Normalize accounts list & enabledAccounts consistently
    raw_accounts = data.get("accounts") or []
    normalized_accounts: List[Dict[str, Any]] = []
    seen = set()
    for item in raw_accounts:
        if isinstance(item, str) and item.strip():
            alias = item.strip()
            if alias.lower() in seen:
                continue
            seen.add(alias.lower())
            normalized_accounts.append({"alias": alias, "enabled": True})
        elif isinstance(item, dict) and str(item.get("alias") or "").strip():
            alias = str(item["alias"]).strip()
            if alias.lower() in seen:
                continue
            seen.add(alias.lower())
            entry = dict(item)
            entry["alias"] = alias
            entry.setdefault("enabled", True)
            normalized_accounts.append(entry)

    # Backfill enabledAccounts if provided without structured accounts
    raw_enabled = [str(a).strip() for a in (data.get("enabledAccounts") or []) if str(a).strip()]
    if not normalized_accounts and raw_enabled:
        for alias in raw_enabled:
            if alias.lower() not in seen:
                seen.add(alias.lower())
                normalized_accounts.append({"alias": alias, "enabled": True})

    data["accounts"] = normalized_accounts
    if normalized_accounts:
        data["enabledAccounts"] = [a["alias"] for a in normalized_accounts if a.get("enabled", True)]
    else:
        data["enabledAccounts"] = raw_enabled

    # Normalize localRoots & enabledLocalRoots
    raw_roots = data.get("localRoots") or []
    normalized_roots: List[Dict[str, Any]] = []
    for r in raw_roots:
        if isinstance(r, str) and r.strip():
            normalized_roots.append({"path": r.strip(), "label": Path(r.strip()).name or r.strip(), "enabled": True})
        elif isinstance(r, dict) and str(r.get("path") or "").strip():
            p = str(r["path"]).strip()
            entry = dict(r)
            entry["path"] = p
            entry.setdefault("label", Path(p).name or p)
            entry.setdefault("enabled", True)
            normalized_roots.append(entry)
    raw_enabled_roots = [str(p).strip() for p in (data.get("enabledLocalRoots") or []) if str(p).strip()]
    if not normalized_roots and raw_enabled_roots:
        for p in raw_enabled_roots:
            normalized_roots.append({"path": p, "label": Path(p).name or p, "enabled": True})
    data["localRoots"] = normalized_roots
    data["enabledLocalRoots"] = (
        [r["path"] for r in normalized_roots if r.get("enabled", True)] if normalized_roots else raw_enabled_roots
    )
    data.setdefault("recentLimit", 24)
    return data


def load_runtime_config() -> Dict[str, Any]:
    path = runtime_config_path()
    data: Dict[str, Any] = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    return _normalize_config(data)


def save_runtime_config(cfg: Dict[str, Any]) -> Path:
    path = runtime_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = _normalize_config(cfg)
    # Never persist raw OAuth client secrets into runtime-config.json if passed transiently
    normalized.pop("googleClientSecret", None)
    path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def run_cmd(cmd: List[str], timeout: int = 60) -> Tuple[int, str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except FileNotFoundError:
        return 127, "", f"命令未找到: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"命令执行超时（{timeout}s）"


def emit(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2))


def parse_usage(stdout: str) -> List[Dict[str, Any]]:
    accounts: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    cleaned = re.sub(r"\x1b\[[0-9;]*m", "", stdout)
    for raw in cleaned.splitlines():
        line = raw.strip()
        m_head = re.match(r"^==\s*(\S+)\s*\(([^)]*)\)\s*==$", line)
        if m_head:
            alias, email = m_head.group(1), m_head.group(2).strip()
            not_logged = email.lower() == "not logged in"
            current = {
                "alias": alias,
                "email": "" if not_logged else email,
                "balance": None,
                "rate": None,
                "active": None,
                "unauthenticated": not_logged,
            }
            accounts.append(current)
            continue
        if current is None:
            continue
        if line.lower() == "not logged in":
            current["unauthenticated"] = True
            continue
        m_val = re.match(r"^(Current balance|Usage rate|Active assignments):\s*([\d,.]+)", line)
        if m_val:
            num = float(m_val.group(2).replace(",", ""))
            label = m_val.group(1)
            if label == "Current balance":
                current["balance"] = num
            elif label == "Usage rate":
                current["rate"] = num
            else:
                current["active"] = int(num)
    return accounts


def parse_sessions(stdout: str, account: str) -> List[Dict[str, Any]]:
    if re.search(r"No active sessions(?: found)?(?: on server)?\.", stdout, re.IGNORECASE):
        return []
    sessions: List[Dict[str, Any]] = []
    cleaned = re.sub(r"\x1b\[[0-9;]*m", "", stdout)
    for raw in cleaned.splitlines():
        parts = [p.strip() for p in raw.strip().split("|")]
        if not parts:
            continue
        m_head = re.match(r"^\[([^\]]+)\]\s+(\S+)$", parts[0])
        if not m_head or not any(p.startswith("Hardware:") for p in parts):
            continue
        fields = {}
        for p in parts[1:]:
            if ":" in p:
                k, v = p.split(":", 1)
                fields[k.strip()] = v.strip()
        raw_status = fields.get("Status", "")
        m_st = re.match(r"^(BUSY|IDLE|RUNNING|PENDING)\b", raw_status, re.IGNORECASE)
        sessions.append(
            {
                "account": account,
                "name": "未命名会话" if m_head.group(1) == "?" else m_head.group(1),
                "endpoint": m_head.group(2),
                "hardware": fields.get("Hardware", ""),
                "shape": fields.get("Shape", ""),
                "variant": fields.get("Variant", ""),
                "status": m_st.group(1).upper() if m_st else ("UNKNOWN" if raw_status else ""),
            }
        )
    return sessions


def colabx_cmd(cfg: Dict[str, Any], *args: str) -> List[str]:
    py = str(cfg.get("pythonCommand") or sys.executable or "python")
    colabx = str(cfg.get("colabxPath") or default_colabx_path())
    if not colabx or not os.path.exists(colabx):
        raise RuntimeError("colabx.py 未找到，请通过 cowork_config_update 配置 colabxPath 或保留内置 tools/colabx.py。")
    return [py, "-B", colabx, *args]


def query_enabled_usage(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    enabled = list(cfg.get("enabledAccounts") or [])
    configured_accounts = list(cfg.get("accounts") or [])
    if configured_accounts and not enabled:
        return [], "所有已配置 Colab 账号当前均处于停用状态，请先通过 cowork_config_update 或 cowork_account_set_membership 启用至少一个账号。"
    args = ["usage", *enabled] if enabled else ["usage"]
    rc, out, err = run_cmd(colabx_cmd(cfg, *args), timeout=45)
    parsed = parse_usage(out)
    if rc != 0 and not parsed:
        return [], (err or out or "colabx usage 执行失败").strip()
    return parsed, None


def pick_account(cfg: Dict[str, Any], requested: Optional[str], allow_disabled: bool) -> Tuple[str, List[Dict[str, Any]]]:
    configured = list(cfg.get("accounts") or [])
    enabled_set = {str(a).lower() for a in (cfg.get("enabledAccounts") or [])}
    if requested:
        if not VALID_ALIAS_RE.match(requested):
            raise RuntimeError(f"无效的账号别名: {requested}")
        if configured and not allow_disabled and requested.lower() not in enabled_set:
            raise RuntimeError(f"账号 '{requested}' 当前已停用。请先启用该账号，或传入 --allow-disabled。")
        rc, out, _ = run_cmd(colabx_cmd(cfg, "usage", requested), timeout=35)
        parsed = parse_usage(out)
        if not parsed and rc != 0:
            return requested, []
        return requested, parsed

    accounts, err = query_enabled_usage(cfg)
    if err:
        raise RuntimeError(err)
    strategy = str(cfg.get("accountStrategy") or "expiring_first")
    candidates = orchestrator.rank_accounts_for_compute(
        cfg=cfg,
        live_accounts=accounts,
        strategy=strategy if strategy in orchestrator.VALID_STRATEGIES else "expiring_first",
        min_cu=0.0,
    )
    if not candidates:
        raise RuntimeError("没有可用的已登录 Colab 账号。请先运行 `python -B tools/colabx.py login <alias>` 完成授权登录。")
    return str(candidates[0]["alias"]), accounts

def _parse_bool_flag(raw: Any) -> Optional[bool]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in ("true", "1", "yes", "y", "on"):
        return True
    if text in ("false", "0", "no", "n", "off"):
        return False
    raise RuntimeError(f"无效的布尔值: {raw}（期望 true / false）")


def _resolve_drive_account(cfg: Dict[str, Any], requested: Optional[str] = None) -> str:
    if requested and requested.strip():
        return requested.strip()
    configured = str(cfg.get("driveAccount") or "").strip()
    if configured:
        return configured
    enabled = list(cfg.get("enabledAccounts") or [])
    for alias in enabled:
        if drive_api.has_account_token(alias, cfg):
            return alias
    if enabled:
        return str(enabled[0])
    accounts = list(cfg.get("accounts") or [])
    if accounts:
        return str(accounts[0]["alias"])
    return "default"


def cmd_doctor(cfg: Dict[str, Any], as_json: bool) -> int:
    py = str(cfg.get("pythonCommand") or sys.executable or "python")
    rc_py, out_py, _ = run_cmd([py, "--version"], timeout=5)
    rc_kr, _, _ = run_cmd([py, "-B", "-c", "import keyring"], timeout=5)
    colab_bin = shutil.which("colab")
    if not colab_bin and sys.platform == "win32":
        guess = Path(os.environ.get("APPDATA", "")) / "Python" / "Python312" / "Scripts" / "colab.exe"
        if guess.exists():
            colab_bin = str(guess)
    gdrive_path = str(cfg.get("gdrivePath") or "").strip()
    rclone_path = str(cfg.get("rclonePath") or "rclone").strip()
    rclone_bin = rclone_path if (os.path.exists(rclone_path) and os.path.isfile(rclone_path)) else shutil.which(rclone_path)
    colabx_path = str(cfg.get("colabxPath") or default_colabx_path())
    enabled_accounts = list(cfg.get("enabledAccounts") or [])
    all_accounts = list(cfg.get("accounts") or [])
    enabled_roots = list(cfg.get("enabledLocalRoots") or [])

    oauth_ready = False
    try:
        drive_api.load_oauth_client_config(cfg)
        oauth_ready = True
    except Exception:
        oauth_ready = False

    drive_authed = [a["alias"] for a in all_accounts if drive_api.has_account_token(a["alias"], cfg)]
    rclone_configured = [a["alias"] for a in all_accounts if a.get("rcloneRemote")]
    has_drive_backend = bool(drive_authed or rclone_configured or (gdrive_path and os.path.exists(gdrive_path)))

    report = {
        "runtimeConfigPath": str(runtime_config_path()),
        "runtimeConfigExists": runtime_config_path().is_file(),
        "checks": [
            {"id": "python", "ok": rc_py == 0, "detail": (out_py.strip() or py) if rc_py == 0 else "Python 不可用"},
            {"id": "colab-cli", "ok": bool(colab_bin), "detail": colab_bin or "未找到 colab CLI（执行 pip install google-colab-cli）"},
            {"id": "keyring", "ok": rc_kr == 0, "optional": True, "detail": "keyring 已就绪" if rc_kr == 0 else "未安装 keyring（Drive token 将回退本地加密权限文件；Colab 多账号需 pip install keyring）"},
            {"id": "colabx", "ok": bool(colabx_path and os.path.exists(colabx_path)), "detail": colabx_path or "未配置 colabx.py"},
            {
                "id": "accounts",
                "ok": len(enabled_accounts) > 0 or (len(all_accounts) == 0 and bool(colabx_path)),
                "detail": f"已启用 {len(enabled_accounts)} / 共 {len(all_accounts)} 个账号" if all_accounts else "自动发现 colabx 已登录账号",
            },
            {
                "id": "drive-oauth-client",
                "ok": oauth_ready,
                "optional": True,
                "detail": "已配置 Google OAuth2 客户端凭证" if oauth_ready else "未配置 googleOAuthClientPath（若使用原生 Drive API v3 / 会员续约功能请配置）",
            },
            {
                "id": "drive-backend",
                "ok": has_drive_backend,
                "optional": True,
                "detail": (
                    f"OAuth 已授权: {drive_authed or '无'} | rclone: {rclone_configured or '无'} | gdrive: {gdrive_path or '无'}"
                    if has_drive_backend
                    else "尚未授权 Drive OAuth 账号或配置 rclone/gdrive（执行 drive-auth <alias>）"
                ),
            },
            {
                "id": "rclone",
                "ok": bool(rclone_bin),
                "optional": True,
                "detail": str(rclone_bin) if rclone_bin else "可选未安装（可用于跨账号 Drive 迁移备选引擎）",
            },
            {
                "id": "drive-folder",
                "ok": bool(cfg.get("driveFolderId")),
                "optional": True,
                "detail": f"{cfg.get('driveFolderName')} ({cfg.get('driveFolderId')})" if cfg.get("driveFolderId") else "未配置默认 Drive 文件夹 ID（可省略并按账号根目录操作）",
            },
            {
                "id": "local-roots",
                "ok": len(enabled_roots) > 0,
                "optional": True,
                "detail": f"已启用 {len(enabled_roots)} 个本地产出目录" if enabled_roots else "未配置本地产出目录（默认下载到当前工作目录）",
            },
        ],
    }
    report["ready"] = all(c["ok"] for c in report["checks"] if not c.get("optional"))
    if as_json:
        emit(report, True)
    else:
        print("=== Google Colab Cowork 环境自检 ===")
        for c in report["checks"]:
            mark = "OK " if c["ok"] else ("OPT" if c.get("optional") else "ERR")
            print(f"  [{mark}] {c['id']}: {c['detail']}")
        print(f"总体状态: {'就绪' if report['ready'] else '待补全上述 ERR 项'}")
    return 0 if report["ready"] else 1


def cmd_status(cfg: Dict[str, Any], as_json: bool) -> int:
    accounts, err = query_enabled_usage(cfg)
    payload = {
        "enabledAccounts": cfg.get("enabledAccounts") or [],
        "liveAccounts": accounts,
        "colabError": err,
        "driveAccount": cfg.get("driveAccount") or None,
        "driveFolderName": cfg.get("driveFolderName"),
        "driveFolderId": cfg.get("driveFolderId"),
        "driveSubfolders": cfg.get("driveSubfolders"),
        "enabledLocalRoots": cfg.get("enabledLocalRoots") or [],
        "recentLimit": cfg.get("recentLimit", 24),
    }
    if as_json:
        emit(payload, True)
    else:
        print("=== Colab 已启用账号 ===")
        if err:
            print(f"  提示: {err}")
        for a in accounts:
            bal = "未知" if a["balance"] is None else f"{a['balance']:.2f} CU"
            rate = "未知" if a["rate"] is None else f"{a['rate']:.2f} CU/h"
            act = "未知" if a["active"] is None else f"{a['active']} 实例"
            print(f"  - {a['alias']} ({a['email'] or '未登录'}): {bal} | {rate} | {act}")
        print("=== Drive 模型库 ===")
        print(f"  主账号: {payload['driveAccount'] or '自动'} | 名称: {payload['driveFolderName']} | ID: {payload['driveFolderId'] or '未配置'}")
        print("=== 本地产出目录 ===")
        for r in payload["enabledLocalRoots"]:
            print(f"  - {r}")
    return 0


def cmd_config_show(cfg: Dict[str, Any], as_json: bool) -> int:
    payload = {
        "ok": True,
        "configPath": str(runtime_config_path()),
        "exists": runtime_config_path().is_file(),
        "config": cfg,
    }
    emit(payload, as_json)
    return 0


def cmd_config_set(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    patch = json.loads(args.patch_json)
    if not isinstance(patch, dict):
        raise RuntimeError("patch-json 必须是 JSON 对象。")
    merged = dict(cfg)
    for k, v in patch.items():
        if k in ("googleClientSecret", "orcaCommand"):
            continue
        merged[k] = v
    saved_path = save_runtime_config(merged)
    reloaded = load_runtime_config()
    emit({"ok": True, "configPath": str(saved_path), "config": reloaded}, args.json)
    return 0


def cmd_account_set_membership(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    alias = str(args.account or "").strip()
    if not VALID_ALIAS_RE.match(alias):
        raise RuntimeError(f"无效的账号别名: {alias}")

    expires_at = None
    if args.expires_at:
        parsed = drive_api.parse_date_string(args.expires_at)
        if not parsed:
            raise RuntimeError(f"无法解析过期日期: {args.expires_at}（推荐 YYYY-MM-DD 格式）")
        expires_at = parsed.isoformat()

    accounts = list(cfg.get("accounts") or [])
    target = next((a for a in accounts if str(a.get("alias", "")).lower() == alias.lower()), None)
    if target is None:
        target = {"alias": alias, "enabled": True}
        accounts.append(target)

    if expires_at is not None:
        target["membershipExpiresAt"] = expires_at
        target["membershipPermanent"] = False
        target["membershipManualOverride"] = True
    if args.permanent:
        target["membershipPermanent"] = True
        target["membershipManualOverride"] = True
        target.pop("membershipExpiresAt", None)
    if args.plan is not None:
        target["membershipPlan"] = args.plan
    if args.auto_renew is not None:
        target["membershipAutoRenew"] = _parse_bool_flag(args.auto_renew)
    if args.email is not None:
        target["email"] = args.email.strip()
    if args.drive_folder_id is not None:
        target["driveFolderId"] = args.drive_folder_id.strip()
    if args.rclone_remote is not None:
        target["rcloneRemote"] = args.rclone_remote.strip()
    if args.enabled is not None:
        target["enabled"] = bool(_parse_bool_flag(args.enabled))

    cfg["accounts"] = accounts
    saved_path = save_runtime_config(cfg)
    emit({"ok": True, "configPath": str(saved_path), "account": target}, args.json)
    return 0


def cmd_run_job(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    script = Path(args.script).resolve()
    if not script.is_file():
        raise RuntimeError(f"脚本文件不存在: {script}")
    if args.gpu and args.gpu.upper() not in VALID_GPUS:
        raise RuntimeError(f"不支持的 GPU 型号: {args.gpu}（可选: {', '.join(sorted(VALID_GPUS))}）")
    if args.tpu and args.tpu.upper() not in VALID_TPUS:
        raise RuntimeError(f"不支持的 TPU 型号: {args.tpu}（可选: {', '.join(sorted(VALID_TPUS))}）")
    if args.gpu and args.tpu:
        raise RuntimeError("不能同时指定 --gpu 和 --tpu。")

    alias, before_accounts = pick_account(cfg, args.account, args.allow_disabled)
    before_entry = next((a for a in before_accounts if a["alias"].lower() == alias.lower()), None)
    balance_before = before_entry["balance"] if before_entry else None

    session_name = args.session or f"cowork-{int(time.time())}"
    if not VALID_SESSION_RE.match(session_name):
        raise RuntimeError(f"无效的会话名: {session_name}")

    enabled_roots = list(cfg.get("enabledLocalRoots") or [])
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path(enabled_roots[0]).resolve() if enabled_roots else Path.cwd())
    drive_folder_name = str(cfg.get("driveFolderName") or "模型库")
    drive_model_dir = f"/content/drive/MyDrive/{drive_folder_name}"

    uploads: List[Tuple[Path, str]] = []
    for item in args.upload or []:
        if ":" in item and not Path(item).exists():
            local_part, remote_part = item.rsplit(":", 1)
            lp = Path(local_part).resolve()
            rp = remote_part
        else:
            lp = Path(item).resolve()
            rp = f"/content/{lp.name}"
        if not lp.exists():
            raise RuntimeError(f"待上传本地文件不存在: {lp}")
        uploads.append((lp, rp))

    downloads = list(args.download or [])
    needs_session_lifecycle = bool(args.mount_drive or uploads or downloads or args.keep)

    plan = {
        "account": alias,
        "balanceBefore": balance_before,
        "session": session_name,
        "script": str(script),
        "gpu": args.gpu.upper() if args.gpu else None,
        "tpu": args.tpu.upper() if args.tpu else None,
        "highMem": bool(args.high_mem),
        "mountDrive": bool(args.mount_drive),
        "driveModelDir": drive_model_dir if args.mount_drive else None,
        "uploads": [{"local": str(lp), "remote": rp} for lp, rp in uploads],
        "downloads": downloads,
        "outDir": str(out_dir),
        "autoStop": not bool(args.keep),
        "ephemeralDiskWarning": "Colab 本地磁盘(/content)会在关机后清空；请务必将模型写入 COLAB_DRIVE_MODEL_DIR，并用 --download 将最终成果拉回本地。",
    }
    if args.dry_run:
        emit({"dryRun": True, **plan}, args.json)
        return 0

    logs: List[Dict[str, Any]] = []
    downloaded_files: List[str] = []
    job_error: Optional[str] = None
    stopped = False

    def exec_step(step_name: str, step_args: List[str], timeout: int = 1800) -> Tuple[int, str, str]:
        rc, out, err = run_cmd(colabx_cmd(cfg, *step_args), timeout=timeout)
        logs.append({"step": step_name, "rc": rc, "stdout": out.strip()[-4000:], "stderr": err.strip()[-2000:]})
        return rc, out, err

    try:
        if not needs_session_lifecycle:
            run_args = ["run", alias, "run", str(script)]
            if args.gpu:
                run_args += ["--gpu", args.gpu.upper()]
            if args.tpu:
                run_args += ["--tpu", args.tpu.upper()]
            if args.high_mem:
                run_args.append("--high-mem")
            rc, out, err = exec_step("run", run_args, timeout=7200)
            stopped = True
            if rc != 0:
                raise RuntimeError(f"Colab 脚本执行失败 (rc={rc}): {(err or out).strip()[-800:]}")
        else:
            start_args = ["run", alias, "start", "-s", session_name]
            if args.gpu:
                start_args += ["--gpu", args.gpu.upper()]
            if args.tpu:
                start_args += ["--tpu", args.tpu.upper()]
            if args.high_mem:
                start_args.append("--high-mem")
            if args.mount_drive:
                start_args.append("--mount-drive")
            rc, out, err = exec_step("start", start_args, timeout=300)
            if rc != 0:
                raise RuntimeError(f"启动 Colab 实例失败: {(err or out).strip()[-600:]}")

            for lp, rp in uploads:
                rc, out, err = exec_step("upload", ["run", alias, "upload", "-s", session_name, str(lp), rp], timeout=600)
                if rc != 0:
                    raise RuntimeError(f"上传文件失败 ({lp.name}): {(err or out).strip()}")

            remote_script = f"/content/{script.name}"
            rc, out, err = exec_step("upload-script", ["run", alias, "upload", "-s", session_name, str(script), remote_script], timeout=120)
            if rc != 0:
                raise RuntimeError(f"上传训练脚本失败: {(err or out).strip()}")

            env_prefix = f"COLAB_DRIVE_MODEL_DIR='{drive_model_dir}' " if args.mount_drive else ""
            exec_cmd = f"{env_prefix}python3 '{remote_script}'"
            rc, out, err = exec_step("exec", ["run", alias, "exec", "-s", session_name, exec_cmd], timeout=7200)
            if rc != 0:
                raise RuntimeError(f"远端脚本执行失败 (rc={rc}): {(err or out).strip()[-800:]}")

            if downloads:
                out_dir.mkdir(parents=True, exist_ok=True)
                for remote in downloads:
                    local_target = out_dir / Path(remote).name
                    rc, out, err = exec_step("download", ["run", alias, "download", "-s", session_name, remote, str(local_target)], timeout=900)
                    if rc != 0:
                        raise RuntimeError(f"下载产物失败 ({remote}): {(err or out).strip()}")
                    downloaded_files.append(str(local_target))
    except Exception as exc:
        job_error = str(exc)
    finally:
        if needs_session_lifecycle and not args.keep:
            rc_stop, _, _ = exec_step("stop", ["run", alias, "stop", "-s", session_name], timeout=60)
            stopped = rc_stop == 0

    _, after_out, _ = run_cmd(colabx_cmd(cfg, "usage", alias), timeout=35)
    after_parsed = parse_usage(after_out)
    balance_after = after_parsed[0]["balance"] if after_parsed else None
    consumed = (
        round(max(0.0, balance_before - balance_after), 4)
        if (balance_before is not None and balance_after is not None)
        else None
    )
    summary = {
        "ok": job_error is None,
        "account": alias,
        "session": session_name,
        "autoStopped": stopped,
        "keptAlive": bool(args.keep),
        "driveModelDir": drive_model_dir if args.mount_drive else None,
        "downloadedFiles": downloaded_files,
        "balanceBefore": balance_before,
        "balanceAfter": balance_after,
        "cuConsumed": consumed,
        "error": job_error,
        "steps": logs,
    }
    emit(summary, args.json)
    return 0 if job_error is None else 1


def cmd_stop(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    alias = args.account
    if not VALID_ALIAS_RE.match(alias):
        raise RuntimeError(f"无效的账号别名: {alias}")
    stop_args = ["run", alias, "stop", "--all"] if args.all else ["run", alias, "stop", "-s", args.session]
    rc, out, err = run_cmd(colabx_cmd(cfg, *stop_args), timeout=60)
    _, usage_out, _ = run_cmd(colabx_cmd(cfg, "usage", alias), timeout=35)
    parsed = parse_usage(usage_out)
    payload = {
        "ok": rc == 0,
        "account": alias,
        "output": (out or err).strip(),
        "balance": parsed[0]["balance"] if parsed else None,
        "active": parsed[0]["active"] if parsed else None,
    }
    emit(payload, args.json)
    return 0 if rc == 0 else 1

def _get_account_entry(cfg: Dict[str, Any], alias: str) -> Optional[Dict[str, Any]]:
    for a in cfg.get("accounts") or []:
        if str(a.get("alias", "")).lower() == alias.lower():
            return a
    return None


def _resolve_root_folder_id(cfg: Dict[str, Any], alias: str, explicit_folder_id: Optional[str]) -> str:
    if explicit_folder_id and explicit_folder_id.strip():
        return explicit_folder_id.strip()
    acc = _get_account_entry(cfg, alias)
    if acc and str(acc.get("driveFolderId") or "").strip():
        return str(acc["driveFolderId"]).strip()
    global_id = str(cfg.get("driveFolderId") or "").strip()
    return global_id or "root"


def cmd_drive_auth(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    alias = str(args.account or "").strip()
    if not VALID_ALIAS_RE.match(alias):
        raise RuntimeError(f"无效的账号别名: {alias}")
    res = drive_api.oauth_login(
        alias=alias,
        cfg=cfg,
        include_gmail=not bool(args.no_gmail),
        open_browser=not bool(args.no_browser),
    )
    # Persist discovered email into account config automatically
    accounts = list(cfg.get("accounts") or [])
    acc = next((a for a in accounts if str(a.get("alias", "")).lower() == alias.lower()), None)
    if acc is None:
        acc = {"alias": alias, "enabled": True}
        accounts.append(acc)
    if res.get("email"):
        acc["email"] = res["email"]
    cfg["accounts"] = accounts
    if not cfg.get("driveAccount"):
        cfg["driveAccount"] = alias
    save_runtime_config(cfg)
    emit(res, args.json)
    return 0


def cmd_drive_quota(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    accounts = list(cfg.get("accounts") or [])
    if args.account:
        targets = [args.account.strip()]
    elif accounts:
        targets = [a["alias"] for a in accounts if a.get("enabled", True)]
    else:
        targets = [_resolve_drive_account(cfg)]

    rclone_path = str(cfg.get("rclonePath") or "rclone")
    gdrive_path = str(cfg.get("gdrivePath") or "").strip()
    results: List[Dict[str, Any]] = []

    for alias in targets:
        acc = _get_account_entry(cfg, alias) or {"alias": alias}
        try:
            if drive_api.has_account_token(alias, cfg):
                client = drive_api.DriveClient(alias=alias, cfg=cfg)
                results.append({"alias": alias, "ok": True, "quota": client.about()})
            elif acc.get("rcloneRemote"):
                q = drive_api.rclone_about(str(acc["rcloneRemote"]), rclone_path=rclone_path)
                q["alias"] = alias
                results.append({"alias": alias, "ok": True, "quota": q})
            elif gdrive_path and os.path.exists(gdrive_path):
                rc, out, err = run_cmd([gdrive_path, "readonly", "quota", "--json"], timeout=15)
                if rc != 0:
                    raise RuntimeError((err or out or "gdrive quota 失败").strip())
                q = drive_api.parse_gdrive_quota_output(out)
                q["alias"] = alias
                results.append({"alias": alias, "ok": True, "quota": q})
            else:
                results.append(
                    {
                        "alias": alias,
                        "ok": False,
                        "error": f"账号 '{alias}' 尚未授权 Drive OAuth，也未配置 rcloneRemote / gdrivePath。",
                    }
                )
        except Exception as exc:
            results.append({"alias": alias, "ok": False, "error": str(exc)})

    emit({"ok": any(r["ok"] for r in results), "accounts": results}, args.json)
    return 0 if any(r["ok"] for r in results) else 1


def cmd_drive_list(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    alias = _resolve_drive_account(cfg, args.account)
    root_id = _resolve_root_folder_id(cfg, alias, args.folder_id)
    client = drive_api.DriveClient(alias=alias, cfg=cfg)
    entries = client.list_files(root_id)
    target_id = root_id
    target_name = str(cfg.get("driveFolderName") or "MyDrive") if root_id != "root" else "MyDrive"

    if args.subfolder:
        sub = next(
            (
                f for f in entries
                if f.get("mimeType") == drive_api.FOLDER_MIME
                and str(f.get("name", "")).lower() == args.subfolder.lower()
            ),
            None,
        )
        if not sub:
            raise RuntimeError(f"在账号 '{alias}' 的目标目录中未找到子文件夹 '{args.subfolder}'，可先执行 drive-init 初始化目录。")
        target_id = str(sub["id"])
        entries = client.list_files(target_id)
        target_name = f"{target_name}/{sub['name']}"

    listed_bytes = sum(int(f.get("size") or 0) for f in entries if f.get("mimeType") != drive_api.FOLDER_MIME)
    emit(
        {
            "ok": True,
            "account": alias,
            "folder": target_name,
            "folderId": target_id,
            "fileCount": len(entries),
            "listedBytes": listed_bytes,
            "files": entries,
        },
        args.json,
    )
    return 0


def cmd_drive_init(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    alias = _resolve_drive_account(cfg, args.account)
    root_id = _resolve_root_folder_id(cfg, alias, args.folder_id)
    client = drive_api.DriveClient(alias=alias, cfg=cfg)
    entries = client.list_files(root_id, extra_query=f"mimeType = '{drive_api.FOLDER_MIME}'")
    existing_map = {str(f.get("name", "")).lower(): str(f.get("id", "")) for f in entries}

    created: List[str] = []
    existing: List[str] = []
    failed: List[Dict[str, str]] = []
    for name in cfg.get("driveSubfolders") or []:
        if name.lower() in existing_map:
            existing.append(name)
            continue
        try:
            client.mkdir(name, root_id)
            created.append(name)
        except Exception as exc:
            failed.append({"name": name, "error": str(exc)})

    emit(
        {"ok": not failed, "account": alias, "folderId": root_id, "created": created, "existing": existing, "failed": failed},
        args.json,
    )
    return 0 if not failed else 1


def cmd_drive_upload(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    alias = _resolve_drive_account(cfg, args.account)
    root_id = _resolve_root_folder_id(cfg, alias, args.folder_id)
    local_file = Path(args.file).resolve()
    if not local_file.is_file():
        raise RuntimeError(f"待上传文件不存在: {local_file}")
    size_bytes = local_file.stat().st_size

    # Prefer native Google Drive API v3 resumable upload when OAuth token is present
    if drive_api.has_account_token(alias, cfg):
        client = drive_api.DriveClient(alias=alias, cfg=cfg)
        target_folder_id = root_id
        if args.subfolder:
            folder = client.find_or_create_folder(args.subfolder, root_id)
            target_folder_id = str(folder["id"])
        uploaded = client.upload_file(local_file, target_folder_id)
        emit(
            {
                "ok": True,
                "method": "drive-api-v3-resumable",
                "account": alias,
                "file": str(local_file),
                "sizeBytes": size_bytes,
                "targetFolderId": target_folder_id,
                "subfolder": args.subfolder or "",
                "uploaded": uploaded,
            },
            args.json,
        )
        return 0

    # Fallback 1: gdrive CLI
    gdrive_path = str(cfg.get("gdrivePath") or "").strip()
    if gdrive_path and os.path.exists(gdrive_path):
        target_folder_id = root_id
        cmd = [gdrive_path, "files", "upload"]
        if target_folder_id and target_folder_id != "root":
            cmd += ["--parent", target_folder_id]
        cmd.append(str(local_file))
        rc, out, err = run_cmd(cmd, timeout=3600)
        if rc != 0:
            raise RuntimeError(f"gdrive 上传失败: {(err or out).strip()}")
        emit(
            {
                "ok": True,
                "method": "gdrive",
                "account": alias,
                "file": str(local_file),
                "sizeBytes": size_bytes,
                "targetFolderId": target_folder_id,
                "subfolder": args.subfolder or "",
                "output": out.strip(),
            },
            args.json,
        )
        return 0

    # Fallback 2: rclone
    acc = _get_account_entry(cfg, alias) or {}
    if acc.get("rcloneRemote"):
        rclone = str(cfg.get("rclonePath") or "rclone")
        remote = str(acc["rcloneRemote"]).rstrip(":")
        sub = f"{cfg.get('driveFolderName') or ''}/{args.subfolder or ''}".strip("/")
        dest = f"{remote}:{sub}"
        rc, out, err = run_cmd([rclone, "copy", str(local_file), dest, "-v"], timeout=3600)
        if rc != 0:
            raise RuntimeError(f"rclone 上传失败: {(err or out).strip()}")
        emit(
            {
                "ok": True,
                "method": "rclone",
                "account": alias,
                "file": str(local_file),
                "sizeBytes": size_bytes,
                "destination": dest,
                "output": (out or err).strip()[-2000:],
            },
            args.json,
        )
        return 0

    raise RuntimeError(
        f"账号 '{alias}' 尚未授权 Google Drive OAuth，也未配置 gdrivePath / rcloneRemote。"
        f"请先运行 `python -B tools/cowork.py drive-auth {alias}` 完成授权。"
    )


def cmd_drive_snippet(cfg: Dict[str, Any]) -> int:
    name = str(cfg.get("driveFolderName") or "模型库")
    snippet = f'''import os
from pathlib import Path

# 在 Colab 中通过 --mount-drive 挂载 Google Drive 后，优先读取 COLAB_DRIVE_MODEL_DIR
MODEL_DIR = Path(os.environ.get("COLAB_DRIVE_MODEL_DIR", "/content/drive/MyDrive/{name}"))
LORA_DIR = MODEL_DIR / "loras"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
LORA_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
print("Using Google Drive model library:", MODEL_DIR)
'''
    print(snippet)
    return 0


def cmd_drive_renewal_check(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    warn_days = int(args.warn_days if args.warn_days is not None else cfg.get("renewalWarnDays", 7))
    report = drive_api.check_drive_renewal(
        cfg=cfg,
        warn_days=warn_days,
        refresh_gmail=bool(args.refresh_gmail),
        include_disabled=bool(args.include_disabled),
    )
    # Cache Gmail-discovered expiry dates back into runtime-config if not manually overridden
    changed = False
    by_alias = {str(a.get("alias", "")).lower(): a for a in (cfg.get("accounts") or [])}
    for item in report["accounts"]:
        acc = by_alias.get(item["alias"].lower())
        if not acc:
            continue
        m = item["membership"]
        if m.get("source") == "gmail" and m.get("expiresAt") and not acc.get("membershipManualOverride"):
            if acc.get("membershipExpiresAt") != m["expiresAt"]:
                acc["membershipExpiresAt"] = m["expiresAt"]
                if m.get("plan"):
                    acc["membershipPlan"] = m["plan"]
                if m.get("autoRenew") is not None:
                    acc["membershipAutoRenew"] = m["autoRenew"]
                changed = True
        if item.get("email") and not acc.get("email"):
            acc["email"] = item["email"]
            changed = True
    if changed:
        save_runtime_config(cfg)

    emit(report, args.json)
    return 0


def cmd_drive_migrate(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    warn_days = int(args.warn_days if args.warn_days is not None else cfg.get("renewalWarnDays", 7))
    dry_run = not bool(args.execute)
    result = drive_api.migrate_drive_storage(
        cfg=cfg,
        source_account=args.source,
        target_account=args.target,
        source_folder_id=args.source_folder,
        target_folder_id=args.target_folder,
        target_folder_name=args.target_name,
        mode=args.mode,
        warn_days=warn_days,
        dry_run=dry_run,
        permanent_delete=bool(args.permanent_delete),
        skip_existing=not bool(args.no_skip_existing),
        allow_expiring_target=bool(args.allow_expiring_target),
        refresh_gmail=bool(args.refresh_gmail),
        max_files=args.max_files,
    )

    config_updated = False
    if not dry_run and result.get("ok") and not args.no_update_config:
        target_alias = result.get("targetAccount")
        target_fid = result.get("targetFolderId")
        if target_alias:
            cfg["driveAccount"] = target_alias
            if target_fid:
                cfg["driveFolderId"] = target_fid
                acc = _get_account_entry(cfg, target_alias)
                if acc is not None:
                    acc["driveFolderId"] = target_fid
            cfg["lastMigration"] = {
                "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                "sourceAccount": result.get("sourceAccount"),
                "targetAccount": target_alias,
                "targetFolderId": target_fid,
                "mode": result.get("mode"),
                "transferredCount": result.get("transferredCount"),
                "bytesTransferred": result.get("bytesTransferred"),
            }
            save_runtime_config(cfg)
            config_updated = True

    result["configUpdated"] = config_updated
    emit(result, args.json)
    return 0 if result.get("ok") else 1


def _classify_extension(suffix: str) -> Optional[str]:
    ext = suffix.lower()
    for kind, exts in LOCAL_EXTENSIONS.items():
        if ext in exts:
            return kind
    return None


def cmd_local_list(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    limit = max(1, min(200, int(args.limit or cfg.get("recentLimit") or 24)))
    roots = [Path(p) for p in (cfg.get("enabledLocalRoots") or []) if p]
    if not roots:
        emit({"ok": True, "roots": [], "entries": [], "note": "尚未配置本地产出目录（enabledLocalRoots）。"}, args.json)
        return 0

    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in LOCAL_EXTENSIONS}
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("node_modules", "__pycache__", ".git")]
            for fname in filenames:
                p = Path(dirpath) / fname
                kind = _classify_extension(p.suffix)
                if not kind:
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                buckets[kind].append(
                    {
                        "name": fname,
                        "path": str(p),
                        "root": str(root),
                        "kind": kind,
                        "sizeBytes": st.st_size,
                        "mtime": int(st.st_mtime * 1000),
                    }
                )

    for items in buckets.values():
        items.sort(key=lambda x: x["mtime"], reverse=True)

    # Fair per-category floor + newest fill so image bursts don't crowd out video/audio/records/docs
    selected: List[Dict[str, Any]] = []
    seen_paths = set()
    floor = max(1, min(3, limit // 5))
    for kind in ("video", "audio", "image", "record", "document"):
        for item in buckets[kind][:floor]:
            if item["path"] not in seen_paths and len(selected) < limit:
                seen_paths.add(item["path"])
                selected.append(item)

    remainder = [it for items in buckets.values() for it in items if it["path"] not in seen_paths]
    remainder.sort(key=lambda x: x["mtime"], reverse=True)
    for item in remainder:
        if len(selected) >= limit:
            break
        selected.append(item)

    selected.sort(key=lambda x: x["mtime"], reverse=True)
    emit(
        {
            "ok": True,
            "roots": [str(r) for r in roots],
            "limit": limit,
            "counts": {k: len(v) for k, v in buckets.items()},
            "entries": selected,
        },
        args.json,
    )
    return 0




def _split_csv_or_list(values: Optional[List[str]]) -> List[str]:
    out: List[str] = []
    for item in values or []:
        for part in str(item).split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out


def cmd_gpu_snipe(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = orchestrator.snipe_gpu(
        cfg=cfg,
        gpu_priority=_split_csv_or_list(args.gpu_priority),
        tpu_priority=_split_csv_or_list(args.tpu_priority),
        accounts=_split_csv_or_list(args.accounts) or None,
        strategy=args.strategy or str(cfg.get("accountStrategy") or "expiring_first"),
        min_cu=float(args.min_cu),
        min_vram_gb=args.min_vram_gb,
        high_mem=bool(args.high_mem),
        mount_drive=bool(args.mount_drive),
        drive_account=args.drive_account,
        cross_drive_mode=args.cross_drive_mode,
        cross_drive_role=args.cross_drive_role,
        session_prefix=args.session_prefix,
        max_wait_seconds=int(args.max_wait_seconds),
        poll_interval=int(args.poll_interval),
        max_attempts=int(args.max_attempts),
        verify_gpu=not bool(args.no_verify_gpu),
        dry_run=bool(args.dry_run),
    )
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_job_submit(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    spec: Dict[str, Any] = {
        "jobId": args.job_id,
        "script": args.script,
        "scriptArgs": list(args.script_arg or []),
        "accounts": _split_csv_or_list(args.accounts),
        "strategy": args.strategy or str(cfg.get("accountStrategy") or "expiring_first"),
        "gpuPriority": _split_csv_or_list(args.gpu_priority),
        "tpuPriority": _split_csv_or_list(args.tpu_priority),
        "highMem": bool(args.high_mem),
        "minCu": float(args.min_cu),
        "minVramGb": args.min_vram_gb,
        "verifyGpu": not bool(args.no_verify_gpu),
        "snipeMaxWaitSeconds": int(args.snipe_max_wait),
        "snipePollInterval": int(args.snipe_poll_interval),
        "snipeMaxAttempts": int(args.snipe_max_attempts),
        "mountDrive": not bool(args.no_mount_drive),
        "driveAccount": args.drive_account,
        "crossDriveMode": args.cross_drive_mode,
        "crossDriveRole": args.cross_drive_role,
        "autoResume": not bool(args.no_auto_resume),
        "maxRelays": int(args.max_relays),
        "relayDelaySeconds": int(args.relay_delay),
        "checkpointDir": args.checkpoint_dir,
        "checkpointPatterns": _split_csv_or_list(args.checkpoint_pattern) or None,
        "resumeArg": args.resume_arg,
        "enableCache": not bool(args.no_cache),
        "cacheArchive": args.cache_archive,
        "uploads": list(args.upload or []),
        "downloads": list(args.download or []),
        "outDir": args.out_dir,
        "keepOnSuccess": bool(args.keep_on_success),
        "maxCuBudget": args.max_cu_budget,
        "maxRuntimeMinutes": args.max_runtime_min,
        "idleGpuMinutes": args.idle_gpu_min,
        "stepTimeoutSeconds": int(args.step_timeout),
    }
    res = orchestrator.submit_job(cfg=cfg, spec=spec, dry_run=bool(args.dry_run), sync=bool(args.sync))
    emit(res, args.json)
    return 0 if res.get("ok") or res.get("status") == "completed" else 1


def cmd_job_status(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    if args.job_id:
        job = orchestrator.load_job_state(args.job_id, cfg)
        emit({"ok": True, "job": job}, args.json)
        return 0
    jobs = orchestrator.list_jobs(cfg, limit=int(args.limit))
    emit({"ok": True, "count": len(jobs), "jobs": jobs}, args.json)
    return 0


def cmd_job_logs(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = orchestrator.read_job_logs(args.job_id, cfg=cfg, tail=int(args.tail))
    emit(res, args.json)
    return 0


def cmd_job_cancel(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = orchestrator.cancel_job(args.job_id, cfg=cfg)
    emit(res, args.json)
    return 0


def cmd_job_worker(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = orchestrator.run_managed_job(args.job_id, cfg=cfg)
    return 0 if res.get("status") in ("completed", "cancelled") else 1


def cmd_colab_exec(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    if not VALID_ALIAS_RE.match(args.account):
        raise RuntimeError(f"无效的账号别名: {args.account}")
    if not VALID_SESSION_RE.match(args.session):
        raise RuntimeError(f"无效的会话名: {args.session}")
    res = orchestrator.colab_exec(cfg, args.account, args.session, args.command_str, timeout=int(args.timeout))
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_reap_orphans(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    dry_run = not bool(args.execute)
    res = orchestrator.reap_orphans(
        cfg=cfg,
        accounts=_split_csv_or_list(args.accounts) or None,
        check_gpu_idle=not bool(args.no_gpu_check),
        idle_util_threshold=float(args.idle_threshold),
        stop_all=bool(args.stop_all),
        dry_run=dry_run,
    )
    emit(res, args.json)
    return 0


def cmd_drive_share_library(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    source = _resolve_drive_account(cfg, args.source)
    targets = _split_csv_or_list(args.targets)
    if not targets:
        targets = [a["alias"] for a in (cfg.get("accounts") or []) if a.get("enabled", True) and a["alias"].lower() != source.lower()]
    if not targets:
        raise RuntimeError("请通过 --targets 指定至少一个目标算力账号，或在配置中启用多个账号。")
    res = drive_api.share_library_with_accounts(
        cfg=cfg,
        source_alias=source,
        target_aliases=targets,
        role=args.role,
        folder_id=args.folder_id,
        shortcut_name=args.shortcut_name,
    )
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_drive_auth_url(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    alias = str(args.account or "").strip()
    if not VALID_ALIAS_RE.match(alias):
        raise RuntimeError(f"无效的账号别名: {alias}")
    res = drive_api.build_oauth_authorize_url(
        alias=alias,
        cfg=cfg,
        include_gmail=not bool(args.no_gmail),
        redirect_uri=args.redirect_uri,
    )
    emit(res, args.json)
    return 0


def cmd_drive_auth_complete(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    alias = str(args.account or "").strip()
    if not VALID_ALIAS_RE.match(alias):
        raise RuntimeError(f"无效的账号别名: {alias}")
    res = drive_api.exchange_oauth_code(
        alias=alias,
        code_or_url=args.code_or_url,
        redirect_uri=args.redirect_uri,
        cfg=cfg,
        include_gmail=not bool(args.no_gmail),
    )
    accounts = list(cfg.get("accounts") or [])
    acc = next((a for a in accounts if str(a.get("alias", "")).lower() == alias.lower()), None)
    if acc is None:
        acc = {"alias": alias, "enabled": True}
        accounts.append(acc)
    if res.get("email"):
        acc["email"] = res["email"]
    cfg["accounts"] = accounts
    if not cfg.get("driveAccount"):
        cfg["driveAccount"] = alias
    save_runtime_config(cfg)
    emit(res, args.json)
    return 0


def cmd_webhook_test(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    extra = []
    if args.url:
        extra.append({"name": "inline-test", "type": args.type or "generic", "url": args.url, "chatId": args.chat_id or ""})
    results = orchestrator.dispatch_webhooks(
        cfg=cfg,
        event="test",
        title=args.title or "Google Colab Cowork MCP 测试通知",
        message=args.message or "Webhook 连通性测试成功。",
        data={"test": True},
        extra_webhooks=extra,
    )
    ok = bool(results) and all(r.get("ok") for r in results)
    emit({"ok": ok, "sentCount": len(results), "results": results}, args.json)
    return 0 if ok else 1



# ---------------------------------------------------------------------------
# Cluster v3.0 Commands (Self-Hosted Hub, 700B+ LLM/LoRA, Sweeps, Dual-Mode RL)
# ---------------------------------------------------------------------------

def _parse_json_arg(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    return json.loads(raw)


def cmd_hub_deploy_bundle(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = cluster_manager.generate_hub_deploy_bundle(
        Path(args.output_dir),
        public_host=args.public_host,
        port=args.port,
        data_dir=args.data_dir,
        relay_max_ram_gb=args.relay_max_ram_gb,
        auth_token=args.token,
        enable_tls_domain=args.tls_domain or "",
    )
    emit(res, args.json)
    return 0


def cmd_hub_status(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = cluster_manager.hub_status(cfg, hub_url=args.hub_url, hub_token=args.hub_token)
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_llm_plan(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    workers = _parse_json_arg(args.workers_json, [])
    res = cluster_manager.llm_plan(
        params_b=args.params_b,
        method=args.method,
        quantization=args.quantization,
        workers=workers,
        num_layers=args.num_layers,
        hidden_size=args.hidden_size,
        lora_rank=args.lora_rank,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        hub_ram_gb=args.hub_ram_gb,
    )
    emit(res, args.json)
    return 0


def cmd_cluster_up(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    roles = _parse_json_arg(args.roles_json, [])
    res = cluster_manager.cluster_up(
        cfg,
        name=args.name or "",
        roles=roles,
        hub_url=args.hub_url,
        hub_token=args.hub_token,
        strategy=args.strategy,
        max_cu_budget=args.max_cu_budget,
        allow_shared_account=args.allow_shared_account,
        dry_run=args.dry_run,
    )
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_cluster_status(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = cluster_manager.cluster_status(cfg, cluster_id=args.cluster_id, hub_url=args.hub_url, hub_token=args.hub_token)
    emit(res, args.json)
    return 0


def cmd_cluster_scale(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = cluster_manager.cluster_scale_or_heal(
        cfg,
        args.cluster_id,
        action=args.action,
        role=args.role,
        target_count=args.target_count,
        hub_url=args.hub_url,
        hub_token=args.hub_token,
        dry_run=args.dry_run,
    )
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_diloco_create(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    spec = _parse_json_arg(args.spec_json, {})
    res = cluster_manager.diloco_create(cfg, spec, hub_url=args.hub_url, hub_token=args.hub_token)
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_pipeline_create(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    spec = _parse_json_arg(args.spec_json, {})
    res = cluster_manager.pipeline_create(cfg, spec, hub_url=args.hub_url, hub_token=args.hub_token)
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_sweep_create(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    spec = _parse_json_arg(args.spec_json, {})
    res = cluster_manager.sweep_create(cfg, spec, hub_url=args.hub_url, hub_token=args.hub_token)
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_sweep_status(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = cluster_manager.sweep_status(cfg, args.sweep_id, top_k=args.top_k, hub_url=args.hub_url, hub_token=args.hub_token)
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_rl_create(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    spec = _parse_json_arg(args.spec_json, {})
    res = cluster_manager.rl_create(cfg, spec, hub_url=args.hub_url, hub_token=args.hub_token)
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def cmd_rl_status(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    res = cluster_manager.rl_status(cfg, args.run_id, hub_url=args.hub_url, hub_token=args.hub_token)
    emit(res, args.json)
    return 0 if res.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cowork.py", description="Google Colab Cowork — Universal MCP & CLI Backend")
    sub = p.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="检查本地 Colab / Drive / 目录环境就绪状态")
    p_doc.add_argument("--json", action="store_true")

    p_st = sub.add_parser("status", help="查看已启用账号余额、Drive 模型库和本地产出目录")
    p_st.add_argument("--json", action="store_true")

    p_cs = sub.add_parser("config-show", help="查看当前非敏感运行配置")
    p_cs.add_argument("--json", action="store_true")

    p_cu = sub.add_parser("config-set", help="以 JSON patch 方式更新运行配置")
    p_cu.add_argument("--patch-json", required=True, help="要合并到 runtime-config.json 的 JSON 对象")
    p_cu.add_argument("--json", action="store_true")

    p_am = sub.add_parser("account-set-membership", help="设置/更新 Google 账号会员过期时间与 Drive 绑定信息")
    p_am.add_argument("--account", required=True, help="账号别名")
    p_am.add_argument("--expires-at", help="会员过期日期（YYYY-MM-DD）")
    p_am.add_argument("--permanent", action="store_true", help="标记为长期/永久有效账号（不视为即将过期）")
    p_am.add_argument("--plan", help="会员套餐名称，如 Google One 2TB / Google AI Pro / Colab Pro")
    p_am.add_argument("--auto-renew", help="是否自动续订: true / false")
    p_am.add_argument("--email", help="Google 账号邮箱")
    p_am.add_argument("--drive-folder-id", help="该账号绑定的 Drive 文件夹 ID")
    p_am.add_argument("--rclone-remote", help="可选 rclone remote 名（如 gdrive_acc1）")
    p_am.add_argument("--enabled", help="是否启用该账号: true / false")
    p_am.add_argument("--json", action="store_true")

    p_run = sub.add_parser("run-job", help="在已启用的 Colab 账号上运行训练/推理脚本并自动关机核账")
    p_run.add_argument("script", help="本地 Python 脚本路径")
    p_run.add_argument("--account", help="指定已启用的账号别名（省略则自动选余额最高且空闲的启用账号）")
    p_run.add_argument("--allow-disabled", action="store_true", help="允许显式使用已停用账号")
    p_run.add_argument("--gpu", help="GPU 型号: T4 / L4 / A100 / G4 / H100")
    p_run.add_argument("--tpu", help="TPU 型号: V5E1 / V6E1")
    p_run.add_argument("--high-mem", action="store_true", help="申请高内存机型")
    p_run.add_argument("--session", help="自定义会话名")
    p_run.add_argument("--mount-drive", action="store_true", help="挂载 Google Drive 模型库到 /content/drive")
    p_run.add_argument("--upload", action="append", help="上传额外文件: LOCAL 或 LOCAL:/remote/path")
    p_run.add_argument("--download", action="append", help="训练后下载远程文件到本地产出目录")
    p_run.add_argument("--out-dir", help="覆盖本地下载目录（默认使用首个已启用产出目录）")
    p_run.add_argument("--keep", action="store_true", help="保留实例不自动停机（默认强制自动停机）")
    p_run.add_argument("--dry-run", action="store_true", help="仅打印执行计划，不启动实例不花 CU")
    p_run.add_argument("--json", action="store_true")

    p_stop = sub.add_parser("stop", help="停止 Colab 实例并核对余额")
    p_stop.add_argument("--account", required=True)
    group = p_stop.add_mutually_exclusive_group(required=True)
    group.add_argument("--session")
    group.add_argument("--all", action="store_true")
    p_stop.add_argument("--json", action="store_true")

    p_da = sub.add_parser("drive-auth", help="为指定账号执行 Google Drive (+ Gmail 只读) OAuth2 授权")
    p_da.add_argument("account", help="账号别名")
    p_da.add_argument("--no-gmail", action="store_true", help="仅请求 Drive 权限，不请求 Gmail 只读权限")
    p_da.add_argument("--no-browser", action="store_true", help="仅打印授权链接，不自动打开浏览器")
    p_da.add_argument("--json", action="store_true")

    p_dq = sub.add_parser("drive-quota", help="查询一个或多个 Google 账号的 Drive 存储配额")
    p_dq.add_argument("--account", help="可选账号别名；省略则查询全部已启用账号")
    p_dq.add_argument("--json", action="store_true")

    p_dl = sub.add_parser("drive-list", help="列出配置的 Drive 模型库或指定文件夹内容")
    p_dl.add_argument("--account", help="可选账号别名")
    p_dl.add_argument("--folder-id", help="可选文件夹 ID（默认读取配置的 driveFolderId 或 root）")
    p_dl.add_argument("--subfolder", help="可选子文件夹名")
    p_dl.add_argument("--json", action="store_true")

    p_di = sub.add_parser("drive-init", help="在配置的 Drive 模型库中初始化标准子目录")
    p_di.add_argument("--account", help="可选账号别名")
    p_di.add_argument("--folder-id", help="可选文件夹 ID")
    p_di.add_argument("--json", action="store_true")

    p_du = sub.add_parser("drive-upload", help="上传模型/LoRA/文件到配置的 Drive 模型库")
    p_du.add_argument("file", help="待上传本地文件路径")
    p_du.add_argument("--account", help="可选账号别名")
    p_du.add_argument("--folder-id", help="可选目标文件夹 ID")
    p_du.add_argument("--subfolder", help="可选目标子文件夹名")
    p_du.add_argument("--json", action="store_true")

    sub.add_parser("drive-snippet", help="输出在 Colab 中读取 Drive 模型库的 Python 模板代码")

    p_rc = sub.add_parser("drive-renewal-check", help="检查 Google 账号会员过期时间与 Drive 配额，识别即将过期账号并推荐迁移目标")
    p_rc.add_argument("--warn-days", type=int, help="提前预警天数（默认 7 天）")
    p_rc.add_argument("--refresh-gmail", action="store_true", help="强制从 Gmail 账单/订阅邮件刷新会员过期时间")
    p_rc.add_argument("--include-disabled", action="store_true", help="包含已停用账号")
    p_rc.add_argument("--json", action="store_true")

    p_dm = sub.add_parser("drive-migrate", help="将即将过期 Google 账号的 Drive 存储迁移到未过期账号的 Drive")
    p_dm.add_argument("--source", help="源账号别名（省略则自动选择最紧急的即将过期账号）")
    p_dm.add_argument("--target", help="目标未过期账号别名（省略则自动选择有效期最长且空间充足的健康账号）")
    p_dm.add_argument("--source-folder", help="源 Drive 文件夹 ID（省略则迁移源账号绑定目录或整个 My Drive）")
    p_dm.add_argument("--target-folder", help="目标 Drive 文件夹 ID（省略则在目标根目录自动创建文件夹）")
    p_dm.add_argument("--target-name", help="目标新建文件夹名称")
    p_dm.add_argument("--mode", choices=["move", "copy"], default="move", help="move（复制校验后清理源文件）或 copy（仅复制保留源文件）")
    p_dm.add_argument("--warn-days", type=int, help="判定即将过期的天数阈值（默认 7 天）")
    exec_group = p_dm.add_mutually_exclusive_group()
    exec_group.add_argument("--dry-run", action="store_true", help="仅预演迁移计划，不实际移动文件（默认）")
    exec_group.add_argument("--execute", action="store_true", help="真正执行跨账号迁移")
    p_dm.add_argument("--permanent-delete", action="store_true", help="move 模式下校验完成后永久删除源文件（默认移入回收站）")
    p_dm.add_argument("--no-skip-existing", action="store_true", help="不跳过目标已存在的同名同大小/MD5 文件")
    p_dm.add_argument("--allow-expiring-target", action="store_true", help="允许显式向即将过期账号迁移")
    p_dm.add_argument("--refresh-gmail", action="store_true", help="迁移前先通过 Gmail 刷新会员到期时间")
    p_dm.add_argument("--no-update-config", action="store_true", help="迁移成功后不自动将默认 driveAccount/driveFolderId 切换到目标账号")
    p_dm.add_argument("--max-files", type=int, help="可选：限制单次迁移的最大文件数")
    p_dm.add_argument("--json", action="store_true")

    p_ll = sub.add_parser("local-list", help="列出本地多产出目录中的最近文件（按五大分类保底）")
    p_ll.add_argument("--limit", type=int, help="返回最大条数（1-200）")
    p_ll.add_argument("--json", action="store_true")

    p_snipe = sub.add_parser("gpu-snipe", help="一键多账号/多卡型优先级抢卡 + nvidia-smi 验卡")
    p_snipe.add_argument("--gpu-priority", action="append", help="GPU 优先级（可多次传或逗号分隔，如 H100,A100,L4）")
    p_snipe.add_argument("--tpu-priority", action="append", help="TPU 优先级（如 V6E1,V5E1）")
    p_snipe.add_argument("--accounts", action="append", help="限定参与抢卡的账号列表（可逗号分隔）")
    p_snipe.add_argument("--strategy", choices=["expiring_first", "highest_balance", "round_robin"], help="账号排序策略")
    p_snipe.add_argument("--min-cu", type=float, default=0.5, help="参与抢卡的最低 CU 余额（默认 0.5）")
    p_snipe.add_argument("--min-vram-gb", type=float, help="验卡最低显存要求（GB）")
    p_snipe.add_argument("--high-mem", action="store_true")
    p_snipe.add_argument("--mount-drive", action="store_true")
    p_snipe.add_argument("--drive-account", help="要挂载的 Drive 所属账号（可与算力账号不同）")
    p_snipe.add_argument("--cross-drive-mode", choices=["auto", "shortcut", "rclone", "none"], default="auto")
    p_snipe.add_argument("--cross-drive-role", choices=["reader", "writer"], default="writer")
    p_snipe.add_argument("--session-prefix", default="snipe")
    p_snipe.add_argument("--max-wait-seconds", type=int, default=300)
    p_snipe.add_argument("--poll-interval", type=int, default=15)
    p_snipe.add_argument("--max-attempts", type=int, default=20)
    p_snipe.add_argument("--no-verify-gpu", action="store_true")
    p_snipe.add_argument("--dry-run", action="store_true")
    p_snipe.add_argument("--json", action="store_true")

    p_js = sub.add_parser("job-submit", help="提交异步/同步长训练任务（支持抢卡、跨账号 Drive 挂载、自动断点续训接力、预算熔断）")
    p_js.add_argument("script", help="本地 Python 训练/推理脚本路径")
    p_js.add_argument("--job-id", help="可选自定义任务 ID（复用同一 ID 可继续上次断点目录）")
    p_js.add_argument("--script-arg", action="append", help="传给训练脚本的额外参数（可重复）")
    p_js.add_argument("--accounts", action="append", help="限定参与调度的账号列表")
    p_js.add_argument("--strategy", choices=["expiring_first", "highest_balance", "round_robin"])
    p_js.add_argument("--gpu-priority", action="append", help="GPU 优先级序列，如 A100,L4,T4")
    p_js.add_argument("--tpu-priority", action="append", help="TPU 优先级序列")
    p_js.add_argument("--high-mem", action="store_true")
    p_js.add_argument("--min-cu", type=float, default=0.5)
    p_js.add_argument("--min-vram-gb", type=float)
    p_js.add_argument("--no-verify-gpu", action="store_true")
    p_js.add_argument("--snipe-max-wait", type=int, default=300)
    p_js.add_argument("--snipe-poll-interval", type=int, default=15)
    p_js.add_argument("--snipe-max-attempts", type=int, default=20)
    p_js.add_argument("--no-mount-drive", action="store_true")
    p_js.add_argument("--drive-account", help="模型库与 Checkpoint 所在 Drive 账号（支持跨账号挂载）")
    p_js.add_argument("--cross-drive-mode", choices=["auto", "shortcut", "rclone", "none"], default="auto")
    p_js.add_argument("--cross-drive-role", choices=["reader", "writer"], default="writer")
    p_js.add_argument("--no-auto-resume", action="store_true")
    p_js.add_argument("--max-relays", type=int, default=5, help="最大自动续训接力次数（默认 5）")
    p_js.add_argument("--relay-delay", type=int, default=10, help="断线后接力等待秒数（默认 10）")
    p_js.add_argument("--checkpoint-dir", help="自定义远端 Checkpoint 目录")
    p_js.add_argument("--checkpoint-pattern", action="append", help="自动识别最新断点的文件名 glob 模式")
    p_js.add_argument("--resume-arg", help="检测到最新断点时自动追加给脚本的 CLI 参数名（如 --resume 或 --resume_from_checkpoint）")
    p_js.add_argument("--no-cache", action="store_true", help="禁用 Drive 持久化 HF/Torch/Pip 缓存")
    p_js.add_argument("--cache-archive", help="可选：Drive .cowork_cache 目录内的预装环境压缩包（如 venv.tar.zst）")
    p_js.add_argument("--upload", action="append", default=[])
    p_js.add_argument("--download", action="append", default=[])
    p_js.add_argument("--out-dir")
    p_js.add_argument("--keep-on-success", action="store_true")
    p_js.add_argument("--max-cu-budget", type=float, help="CU 预算熔断上限")
    p_js.add_argument("--max-runtime-min", type=float, help="最长运行时长熔断（分钟）")
    p_js.add_argument("--idle-gpu-min", type=float, help="GPU 持续空闲熔断（分钟）")
    p_js.add_argument("--step-timeout", type=int, default=7200)
    p_js.add_argument("--sync", action="store_true", help="同步阻塞执行（默认后台异步执行）")
    p_js.add_argument("--dry-run", action="store_true")
    p_js.add_argument("--json", action="store_true")

    p_jst = sub.add_parser("job-status", help="查询单个异步任务状态或列出最近任务")
    p_jst.add_argument("--job-id", help="任务 ID（不传则列出最近任务）")
    p_jst.add_argument("--limit", type=int, default=20)
    p_jst.add_argument("--json", action="store_true")

    p_jlg = sub.add_parser("job-logs", help="查看异步任务实时日志尾部")
    p_jlg.add_argument("--job-id", required=True)
    p_jlg.add_argument("--tail", type=int, default=120)
    p_jlg.add_argument("--json", action="store_true")

    p_jcn = sub.add_parser("job-cancel", help="取消异步任务并立即停机释放 Colab GPU")
    p_jcn.add_argument("--job-id", required=True)
    p_jcn.add_argument("--json", action="store_true")

    p_jw = sub.add_parser("_job-worker", help=argparse.SUPPRESS)
    p_jw.add_argument("--job-id", required=True)

    p_ex = sub.add_parser("colab-exec", help="在已保持的 Colab 会话内直接执行调试/监控命令")
    p_ex.add_argument("--account", required=True)
    p_ex.add_argument("--session", required=True)
    p_ex.add_argument("--command", dest="command_str", required=True)
    p_ex.add_argument("--timeout", type=int, default=300)
    p_ex.add_argument("--json", action="store_true")

    p_rp = sub.add_parser("reap-orphans", help="巡检并清理未受控/空闲的 Colab 孤儿实例（默认 dry-run）")
    p_rp.add_argument("--accounts", action="append")
    p_rp.add_argument("--no-gpu-check", action="store_true")
    p_rp.add_argument("--idle-threshold", type=float, default=5.0)
    p_rp.add_argument("--stop-all", action="store_true")
    rp_g = p_rp.add_mutually_exclusive_group()
    rp_g.add_argument("--dry-run", action="store_true")
    rp_g.add_argument("--execute", action="store_true")
    p_rp.add_argument("--json", action="store_true")

    p_dsl = sub.add_parser("drive-share-library", help="将主模型库共享给其他算力账号并自动在对方 MyDrive 创建快捷方式（实现跨账号原生挂载）")
    p_dsl.add_argument("--source", help="源存储账号别名（默认 driveAccount）")
    p_dsl.add_argument("--targets", action="append", help="目标算力账号列表（可逗号分隔；默认其余启用账号）")
    p_dsl.add_argument("--role", choices=["reader", "writer"], default="writer")
    p_dsl.add_argument("--folder-id", help="要共享的 Drive 文件夹 ID")
    p_dsl.add_argument("--shortcut-name", help="目标账号 MyDrive 下的快捷方式名称")
    p_dsl.add_argument("--json", action="store_true")

    p_dau = sub.add_parser("drive-auth-url", help="生成非阻塞 OAuth2 授权链接（适合 MCP 对话内引导授权）")
    p_dau.add_argument("account", help="账号别名")
    p_dau.add_argument("--no-gmail", action="store_true")
    p_dau.add_argument("--redirect-uri", default="http://127.0.0.1:8765/callback")
    p_dau.add_argument("--json", action="store_true")

    p_dac = sub.add_parser("drive-auth-complete", help="用 OAuth2 回调 URL 或授权码完成令牌保存")
    p_dac.add_argument("account", help="账号别名")
    p_dac.add_argument("--code", dest="code_or_url", required=True, help="浏览器回调完整 URL 或 code 参数")
    p_dac.add_argument("--redirect-uri", default="http://127.0.0.1:8765/callback")
    p_dac.add_argument("--no-gmail", action="store_true")
    p_dac.add_argument("--json", action="store_true")

    p_wh = sub.add_parser("webhook-test", help="发送测试通知到已配置的 Webhook（飞书/钉钉/企微/Telegram/通用）")
    p_wh.add_argument("--url", help="可选临时测试 Webhook URL")
    p_wh.add_argument("--type", choices=["generic", "feishu", "dingtalk", "wecom", "telegram"], default="generic")
    p_wh.add_argument("--chat-id", help="Telegram chat_id")
    p_wh.add_argument("--title")
    p_wh.add_argument("--message")
    p_wh.add_argument("--json", action="store_true")

    # --- v3.0 Cluster & Self-Hosted Hub subcommands ---
    p_hdb = sub.add_parser("hub-deploy-bundle", help="生成自建公网服务器(200GB RAM CPU)的 Control Hub 一键部署文件")
    p_hdb.add_argument("--output-dir", default="./hub-deploy")
    p_hdb.add_argument("--public-host", default="your-server-ip")
    p_hdb.add_argument("--port", type=int, default=8765)
    p_hdb.add_argument("--data-dir", default="/data/colab-cowork-hub")
    p_hdb.add_argument("--relay-max-ram-gb", type=float, default=64.0)
    p_hdb.add_argument("--token", default=None)
    p_hdb.add_argument("--tls-domain", default="")
    p_hdb.add_argument("--json", action="store_true")

    p_hs = sub.add_parser("hub-status", help="查询自建 Control Hub 运行状态、在线 GPU 节点与任务汇总")
    p_hs.add_argument("--hub-url", default=None)
    p_hs.add_argument("--hub-token", default=None)
    p_hs.add_argument("--json", action="store_true")

    p_lp = sub.add_parser("llm-plan", help="评估 LLM/LoRA(7B~700B+) 多卡显存、带宽与 DiLoCo/Pipeline 分层方案")
    p_lp.add_argument("--params-b", type=float, required=True)
    p_lp.add_argument("--method", choices=["qlora", "lora", "full"], default="qlora")
    p_lp.add_argument("--quantization", default=None)
    p_lp.add_argument("--workers-json", default="[]")
    p_lp.add_argument("--num-layers", type=int, default=None)
    p_lp.add_argument("--hidden-size", type=int, default=None)
    p_lp.add_argument("--lora-rank", type=int, default=32)
    p_lp.add_argument("--seq-len", type=int, default=2048)
    p_lp.add_argument("--micro-batch-size", type=int, default=1)
    p_lp.add_argument("--hub-ram-gb", type=float, default=200.0)
    p_lp.add_argument("--json", action="store_true")

    p_cu = sub.add_parser("cluster-up", help="跨多账号一键拉起弹性 Colab GPU 集群并接入自建 Hub")
    p_cu.add_argument("--name", default="")
    p_cu.add_argument("--roles-json", required=True)
    p_cu.add_argument("--hub-url", default=None)
    p_cu.add_argument("--hub-token", default=None)
    p_cu.add_argument("--strategy", choices=["expiring_first", "highest_balance", "least_active"], default="expiring_first")
    p_cu.add_argument("--max-cu-budget", type=float, default=0.0)
    p_cu.add_argument("--allow-shared-account", action="store_true")
    p_cu.add_argument("--dry-run", action="store_true")
    p_cu.add_argument("--json", action="store_true")

    p_cs = sub.add_parser("cluster-status", help="查看本地集群状态与 Hub 实时节点健康度")
    p_cs.add_argument("cluster_id", nargs="?", default=None)
    p_cs.add_argument("--hub-url", default=None)
    p_cs.add_argument("--hub-token", default=None)
    p_cs.add_argument("--json", action="store_true")

    p_csc = sub.add_parser("cluster-scale", help="集群弹性扩缩容、掉卡自动补位(autoheal)或一键停机(down)")
    p_csc.add_argument("cluster_id")
    p_csc.add_argument("--action", choices=["autoheal", "scale", "down"], default="autoheal")
    p_csc.add_argument("--role", default=None)
    p_csc.add_argument("--target-count", type=int, default=None)
    p_csc.add_argument("--hub-url", default=None)
    p_csc.add_argument("--hub-token", default=None)
    p_csc.add_argument("--dry-run", action="store_true")
    p_csc.add_argument("--json", action="store_true")

    p_dc = sub.add_parser("diloco-create", help="在自建 Hub 上创建 DiLoCo / LoRA 多卡合训任务")
    p_dc.add_argument("--spec-json", required=True)
    p_dc.add_argument("--hub-url", default=None)
    p_dc.add_argument("--hub-token", default=None)
    p_dc.add_argument("--json", action="store_true")

    p_pc = sub.add_parser("pipeline-create", help="在自建 Hub 上创建 700B+ Pipeline 并行分层训练任务")
    p_pc.add_argument("--spec-json", required=True)
    p_pc.add_argument("--hub-url", default=None)
    p_pc.add_argument("--hub-token", default=None)
    p_pc.add_argument("--json", action="store_true")

    p_swc = sub.add_parser("sweep-create", help="在自建 Hub 上创建大规模超参搜索(Grid/Random/TPE + ASHA早停)")
    p_swc.add_argument("--spec-json", required=True)
    p_swc.add_argument("--hub-url", default=None)
    p_swc.add_argument("--hub-token", default=None)
    p_swc.add_argument("--json", action="store_true")

    p_sws = sub.add_parser("sweep-status", help="查看超参搜索进度、早停统计与 Top-K 排行榜")
    p_sws.add_argument("sweep_id")
    p_sws.add_argument("--top-k", type=int, default=10)
    p_sws.add_argument("--hub-url", default=None)
    p_sws.add_argument("--hub-token", default=None)
    p_sws.add_argument("--json", action="store_true")

    p_rlc = sub.add_parser("rl-create", help="在自建 Hub 上创建双模 RL Rollout/Learner 任务(LLM GRPO/PPO 或仿真 RL)")
    p_rlc.add_argument("--spec-json", required=True)
    p_rlc.add_argument("--hub-url", default=None)
    p_rlc.add_argument("--hub-token", default=None)
    p_rlc.add_argument("--json", action="store_true")

    p_rls = sub.add_parser("rl-status", help="查看 RL 策略版本、Rollout 吞吐、奖励曲线与经验池状态")
    p_rls.add_argument("run_id")
    p_rls.add_argument("--hub-url", default=None)
    p_rls.add_argument("--hub-token", default=None)
    p_rls.add_argument("--json", action="store_true")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_runtime_config()
    try:
        if args.command == "doctor":
            return cmd_doctor(cfg, args.json)
        if args.command == "status":
            return cmd_status(cfg, args.json)
        if args.command == "config-show":
            return cmd_config_show(cfg, args.json)
        if args.command == "config-set":
            return cmd_config_set(cfg, args)
        if args.command == "account-set-membership":
            return cmd_account_set_membership(cfg, args)
        if args.command == "run-job":
            return cmd_run_job(cfg, args)
        if args.command == "stop":
            return cmd_stop(cfg, args)
        if args.command == "drive-auth":
            return cmd_drive_auth(cfg, args)
        if args.command == "drive-quota":
            return cmd_drive_quota(cfg, args)
        if args.command == "drive-list":
            return cmd_drive_list(cfg, args)
        if args.command == "drive-init":
            return cmd_drive_init(cfg, args)
        if args.command == "drive-upload":
            return cmd_drive_upload(cfg, args)
        if args.command == "drive-snippet":
            return cmd_drive_snippet(cfg)
        if args.command == "drive-renewal-check":
            return cmd_drive_renewal_check(cfg, args)
        if args.command == "drive-migrate":
            return cmd_drive_migrate(cfg, args)
        if args.command == "local-list":
            return cmd_local_list(cfg, args)
        if args.command == "gpu-snipe":
            return cmd_gpu_snipe(cfg, args)
        if args.command == "job-submit":
            return cmd_job_submit(cfg, args)
        if args.command == "job-status":
            return cmd_job_status(cfg, args)
        if args.command == "job-logs":
            return cmd_job_logs(cfg, args)
        if args.command == "job-cancel":
            return cmd_job_cancel(cfg, args)
        if args.command == "_job-worker":
            return cmd_job_worker(cfg, args)
        if args.command == "colab-exec":
            return cmd_colab_exec(cfg, args)
        if args.command == "reap-orphans":
            return cmd_reap_orphans(cfg, args)
        if args.command == "drive-share-library":
            return cmd_drive_share_library(cfg, args)
        if args.command == "drive-auth-url":
            return cmd_drive_auth_url(cfg, args)
        if args.command == "drive-auth-complete":
            return cmd_drive_auth_complete(cfg, args)
        if args.command == "webhook-test":
            return cmd_webhook_test(cfg, args)
        if args.command == "hub-deploy-bundle":
            return cmd_hub_deploy_bundle(cfg, args)
        if args.command == "hub-status":
            return cmd_hub_status(cfg, args)
        if args.command == "llm-plan":
            return cmd_llm_plan(cfg, args)
        if args.command == "cluster-up":
            return cmd_cluster_up(cfg, args)
        if args.command == "cluster-status":
            return cmd_cluster_status(cfg, args)
        if args.command == "cluster-scale":
            return cmd_cluster_scale(cfg, args)
        if args.command == "diloco-create":
            return cmd_diloco_create(cfg, args)
        if args.command == "pipeline-create":
            return cmd_pipeline_create(cfg, args)
        if args.command == "sweep-create":
            return cmd_sweep_create(cfg, args)
        if args.command == "sweep-status":
            return cmd_sweep_status(cfg, args)
        if args.command == "rl-create":
            return cmd_rl_create(cfg, args)
        if args.command == "rl-status":
            return cmd_rl_status(cfg, args)
        parser.error(f"unknown command: {args.command}")
        return 2
    except Exception as exc:
        if getattr(args, "json", False):
            emit({"ok": False, "error": str(exc)}, True)
        else:
            print(f"错误: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
