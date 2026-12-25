#!/usr/bin/env python3
"""Google Drive v3 & Gmail Readonly OAuth2 multi-account client + Drive renewal & migration engine.

Zero third-party hard dependencies (uses Python standard library urllib + optional keyring).
Supports:
  - Multi-account OAuth2 token vault (keyring with ~/.config/google-colab-cowork/drive-tokens fallback)
  - Google Drive REST API v3: about/quota, list, mkdir, resumable upload, download, share, server-side copy, trash/delete
  - Optional rclone / gdrive CLI fallback
  - Google account membership expiration detection (Gmail billing/subscription emails + account registry + Drive quota)
  - Drive renewal check & cross-account storage migration (server-side share->copy->verify->cleanup, with download+upload fallback)
"""
from __future__ import annotations

import base64
import datetime as dt
import email.utils
import http.server
import json
import mimetypes
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import keyring  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    keyring = None


DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_BASE = "https://www.googleapis.com/upload/drive/v3"
GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1"
OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"

SCOPE_DRIVE = "https://www.googleapis.com/auth/drive"
SCOPE_GMAIL_READONLY = "https://www.googleapis.com/auth/gmail.readonly"
FOLDER_MIME = "application/vnd.google-apps.folder"
SHORTCUT_MIME = "application/vnd.google-apps.shortcut"
FREE_DRIVE_THRESHOLD_BYTES = 16 * 1024 * 1024 * 1024  # >16 GiB indicates paid Google One / Workspace storage

DRIVE_VAULT_SERVICE = "google-colab-cowork-drive"
DEFAULT_TOKEN_DIR = Path.home() / ".config" / "google-colab-cowork" / "drive-tokens"
DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB resumable upload chunk

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


class DriveApiError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None, payload: Any = None):
        super().__init__(message)
        self.status = status
        self.payload = payload


def token_dir(cfg: Optional[Dict[str, Any]] = None) -> Path:
    override = os.environ.get("COLAB_COWORK_TOKEN_DIR") or (cfg or {}).get("driveTokenDir")
    return Path(override) if override else DEFAULT_TOKEN_DIR


def load_oauth_client_config(cfg: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    cfg = cfg or {}
    client_id = str(os.environ.get("GOOGLE_CLIENT_ID") or cfg.get("googleClientId") or "").strip()
    client_secret = str(os.environ.get("GOOGLE_CLIENT_SECRET") or cfg.get("googleClientSecret") or "").strip()
    if client_id and client_secret:
        return client_id, client_secret

    client_path = str(os.environ.get("GOOGLE_OAUTH_CLIENT_PATH") or cfg.get("googleOAuthClientPath") or "").strip()
    if client_path and Path(client_path).is_file():
        raw = json.loads(Path(client_path).read_text(encoding="utf-8"))
        section = raw.get("installed") or raw.get("web") or raw
        cid = str(section.get("client_id") or "").strip()
        csec = str(section.get("client_secret") or "").strip()
        if cid and csec:
            return cid, csec

    raise DriveApiError(
        "未配置 Google OAuth2 客户端凭证。请在配置中设置 googleOAuthClientPath（Google Cloud Desktop OAuth JSON 路径）"
        "或设置 googleClientId / googleClientSecret（亦可通过环境变量 GOOGLE_OAUTH_CLIENT_PATH / GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET 传入）。"
    )


def save_account_token(alias: str, token_data: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> str:
    serialized = json.dumps(token_data, ensure_ascii=False)
    use_keyring = os.environ.get("COLAB_COWORK_NO_KEYRING", "").strip() != "1"
    if use_keyring and keyring is not None:
        try:
            keyring.set_password(DRIVE_VAULT_SERVICE, alias, serialized)
            return "keyring"
        except Exception:
            pass
    d = token_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{alias}.json"
    p.write_text(serialized, encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except Exception:
        pass
    return str(p)


def load_account_token(alias: str, cfg: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    use_keyring = os.environ.get("COLAB_COWORK_NO_KEYRING", "").strip() != "1"
    if use_keyring and keyring is not None:
        try:
            raw = keyring.get_password(DRIVE_VAULT_SERVICE, alias)
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    p = token_dir(cfg) / f"{alias}.json"
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            return None
    return None


def has_account_token(alias: str, cfg: Optional[Dict[str, Any]] = None) -> bool:
    tok = load_account_token(alias, cfg)
    return bool(tok and (tok.get("refresh_token") or tok.get("access_token")))


def _http_json(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    body: Optional[bytes] = None,
    timeout: int = 30,
) -> Tuple[int, Dict[str, str], Any]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            raw = resp.read()
            if not raw:
                return status, resp_headers, {}
            try:
                return status, resp_headers, json.loads(raw.decode("utf-8"))
            except Exception:
                return status, resp_headers, raw.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raw = exc.read() if exc.fp else b""
        text = raw.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text)
            msg = (parsed.get("error") or {}).get("message") if isinstance(parsed.get("error"), dict) else parsed.get("error_description") or parsed.get("error")
            raise DriveApiError(str(msg or text or f"HTTP {exc.code}"), status=exc.code, payload=parsed) from exc
        except DriveApiError:
            raise
        except Exception:
            raise DriveApiError(text or f"HTTP {exc.code}", status=exc.code) from exc
    except urllib.error.URLError as exc:
        raise DriveApiError(f"网络请求失败: {exc.reason}") from exc


def refresh_access_token(alias: str, token_data: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    refresh_token = str(token_data.get("refresh_token") or "").strip()
    if not refresh_token:
        raise DriveApiError(f"账号 '{alias}' 缺少 refresh_token，请重新执行 drive-auth {alias} 授权。")
    client_id = str(token_data.get("client_id") or "").strip()
    client_secret = str(token_data.get("client_secret") or "").strip()
    if not (client_id and client_secret):
        client_id, client_secret = load_oauth_client_config(cfg)

    form = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
    ).encode("utf-8")
    _, _, payload = _http_json(
        OAUTH_TOKEN_URL,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=form,
        timeout=30,
    )
    access_token = str(payload.get("access_token") or "").strip()
    if not access_token:
        raise DriveApiError(f"刷新账号 '{alias}' 的 Google OAuth token 失败。")
    expires_in = int(payload.get("expires_in") or 3600)
    updated = dict(token_data)
    updated["access_token"] = access_token
    updated["expires_at"] = int(time.time()) + max(60, expires_in - 60)
    updated["client_id"] = client_id
    updated["client_secret"] = client_secret
    if payload.get("scope"):
        updated["scope"] = payload["scope"]
    save_account_token(alias, updated, cfg)
    return updated


def get_valid_token(alias: str, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    tok = load_account_token(alias, cfg)
    if not tok:
        raise DriveApiError(f"账号 '{alias}' 尚未完成 Google Drive OAuth 授权。请运行: python -B tools/cowork.py drive-auth {alias}")
    now = int(time.time())
    if tok.get("access_token") and int(tok.get("expires_at") or 0) > now + 30:
        return tok
    if tok.get("refresh_token"):
        return refresh_access_token(alias, tok, cfg)
    if tok.get("access_token"):
        return tok
    raise DriveApiError(f"账号 '{alias}' 的 OAuth token 已失效，请重新授权。")


def oauth_login(
    alias: str,
    cfg: Optional[Dict[str, Any]] = None,
    include_gmail: bool = True,
    open_browser: bool = True,
    timeout_seconds: int = 300,
) -> Dict[str, Any]:
    client_id, client_secret = load_oauth_client_config(cfg)
    scopes = [SCOPE_DRIVE]
    if include_gmail:
        scopes.append(SCOPE_GMAIL_READONLY)
    state = secrets.token_urlsafe(24)
    result_box: Dict[str, Any] = {}
    done = threading.Event()

    class CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if qs.get("state", [""])[0] != state:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"Invalid OAuth state.")
                return
            if "error" in qs:
                result_box["error"] = qs["error"][0]
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"Authorization failed. You may close this tab.")
                done.set()
                return
            code = qs.get("code", [""])[0]
            if code:
                result_box["code"] = code
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(
                    "<html><body><h3>Google Drive 授权成功，可以关闭此页面。</h3></body></html>".encode("utf-8")
                )
                done.set()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), CallbackHandler)
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": " ".join(scopes),
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
    )
    auth_url = f"{OAUTH_AUTH_URL}?{params}"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        print(f"正在为账号 '{alias}' 启动 Google OAuth 授权：\n{auth_url}\n", file=sys.stderr)
        if open_browser:
            try:
                webbrowser.open(auth_url)
            except Exception:
                pass
        if not done.wait(timeout=timeout_seconds):
            raise DriveApiError("等待 OAuth 授权回调超时。")
        if result_box.get("error"):
            raise DriveApiError(f"OAuth 授权被拒绝或失败: {result_box['error']}")
        code = str(result_box.get("code") or "")
        if not code:
            raise DriveApiError("未收到 OAuth authorization code。")
    finally:
        server.shutdown()
        server.server_close()

    form = urllib.parse.urlencode(
        {
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
    ).encode("utf-8")
    _, _, payload = _http_json(
        OAUTH_TOKEN_URL,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=form,
        timeout=30,
    )
    expires_in = int(payload.get("expires_in") or 3600)
    token_data = {
        "access_token": payload.get("access_token"),
        "refresh_token": payload.get("refresh_token"),
        "expires_at": int(time.time()) + max(60, expires_in - 60),
        "scope": payload.get("scope") or " ".join(scopes),
        "client_id": client_id,
        "client_secret": client_secret,
    }
    storage = save_account_token(alias, token_data, cfg)
    client = DriveClient(alias=alias, cfg=cfg)
    about = client.about()
    return {
        "ok": True,
        "alias": alias,
        "email": about.get("email") or "",
        "scopes": str(token_data.get("scope") or "").split(),
        "storage": storage,
        "quota": about,
    }

class DriveClient:
    """Google Drive v3 & Gmail API client bound to a single account alias."""

    def __init__(
        self,
        alias: str,
        cfg: Optional[Dict[str, Any]] = None,
        token_provider: Optional[Callable[[], str]] = None,
    ):
        self.alias = alias
        self.cfg = cfg or {}
        self._token_provider = token_provider

    def _bearer(self) -> str:
        if self._token_provider is not None:
            return self._token_provider()
        tok = get_valid_token(self.alias, self.cfg)
        return str(tok["access_token"])

    def has_gmail_scope(self) -> bool:
        tok = load_account_token(self.alias, self.cfg)
        if not tok:
            return False
        return "gmail" in str(tok.get("scope") or "").lower()

    def _api_json(
        self,
        url: str,
        method: str = "GET",
        json_body: Optional[Dict[str, Any]] = None,
        timeout: int = 30,
    ) -> Any:
        headers = {"Authorization": f"Bearer {self._bearer()}"}
        body: Optional[bytes] = None
        if json_body is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
            body = json.dumps(json_body).encode("utf-8")
        _, _, data = _http_json(url, method=method, headers=headers, body=body, timeout=timeout)
        return data

    def about(self) -> Dict[str, Any]:
        qs = urllib.parse.urlencode(
            {"fields": "user(displayName,emailAddress),storageQuota(limit,usage,usageInDrive,usageInDriveTrash)"}
        )
        data = self._api_json(f"{DRIVE_API_BASE}/about?{qs}")
        user = data.get("user") or {}
        q = data.get("storageQuota") or {}
        limit = int(q["limit"]) if q.get("limit") is not None else None
        usage = int(q["usage"]) if q.get("usage") is not None else 0
        usage_drive = int(q["usageInDrive"]) if q.get("usageInDrive") is not None else None
        usage_trash = int(q["usageInDriveTrash"]) if q.get("usageInDriveTrash") is not None else None
        free_bytes = max(0, limit - usage) if limit is not None else None
        return {
            "alias": self.alias,
            "email": str(user.get("emailAddress") or ""),
            "displayName": str(user.get("displayName") or ""),
            "limit": limit,
            "usage": usage,
            "usageInDrive": usage_drive,
            "usageInDriveTrash": usage_trash,
            "freeBytes": free_bytes,
            "isPaidStorage": bool(limit is not None and limit > FREE_DRIVE_THRESHOLD_BYTES),
            "source": "drive-api-v3",
        }

    def list_files(
        self,
        folder_id: str = "root",
        page_size: int = 100,
        include_trashed: bool = False,
        extra_query: Optional[str] = None,
        max_items: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        escaped = folder_id.replace("'", "\\'")
        clauses = [f"'{escaped}' in parents"]
        if not include_trashed:
            clauses.append("trashed = false")
        if extra_query:
            clauses.append(f"({extra_query})")
        query = " and ".join(clauses)

        out: List[Dict[str, Any]] = []
        page_token: Optional[str] = None
        fields = "nextPageToken,files(id,name,mimeType,size,md5Checksum,modifiedTime,parents,shortcutDetails)"
        while True:
            params: Dict[str, Any] = {
                "q": query,
                "pageSize": min(1000, max(1, page_size)),
                "fields": fields,
                "orderBy": "folder,name",
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            data = self._api_json(f"{DRIVE_API_BASE}/files?{urllib.parse.urlencode(params)}")
            files = data.get("files") or []
            for item in files:
                out.append(
                    {
                        "id": str(item.get("id") or ""),
                        "name": str(item.get("name") or ""),
                        "mimeType": str(item.get("mimeType") or ""),
                        "size": int(item["size"]) if item.get("size") is not None else None,
                        "md5Checksum": item.get("md5Checksum"),
                        "modifiedTime": str(item.get("modifiedTime") or ""),
                        "parents": list(item.get("parents") or []),
                        "shortcutDetails": item.get("shortcutDetails"),
                    }
                )
                if max_items is not None and len(out) >= max_items:
                    return out[:max_items]
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return out

    def get_file(self, file_id: str) -> Dict[str, Any]:
        qs = urllib.parse.urlencode(
            {"fields": "id,name,mimeType,size,md5Checksum,modifiedTime,parents", "supportsAllDrives": "true"}
        )
        item = self._api_json(f"{DRIVE_API_BASE}/files/{urllib.parse.quote(file_id)}?{qs}")
        return {
            "id": str(item.get("id") or ""),
            "name": str(item.get("name") or ""),
            "mimeType": str(item.get("mimeType") or ""),
            "size": int(item["size"]) if item.get("size") is not None else None,
            "md5Checksum": item.get("md5Checksum"),
            "modifiedTime": str(item.get("modifiedTime") or ""),
            "parents": list(item.get("parents") or []),
        }

    def mkdir(self, name: str, parent_id: str = "root") -> Dict[str, Any]:
        qs = urllib.parse.urlencode({"fields": "id,name,mimeType,parents", "supportsAllDrives": "true"})
        return self._api_json(
            f"{DRIVE_API_BASE}/files?{qs}",
            method="POST",
            json_body={"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]},
        )

    def find_or_create_folder(self, name: str, parent_id: str = "root") -> Dict[str, Any]:
        entries = self.list_files(parent_id, extra_query=f"mimeType = '{FOLDER_MIME}'")
        for entry in entries:
            if entry["name"].lower() == name.lower():
                return entry
        return self.mkdir(name, parent_id)

    def upload_file(self, local_path: Path, parent_id: str = "root", chunk_size: int = DEFAULT_CHUNK_SIZE) -> Dict[str, Any]:
        local_path = Path(local_path).resolve()
        if not local_path.is_file():
            raise DriveApiError(f"待上传文件不存在: {local_path}")
        total_size = local_path.stat().st_size
        mime_type = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"

        qs = urllib.parse.urlencode(
            {
                "uploadType": "resumable",
                "fields": "id,name,mimeType,size,md5Checksum,parents",
                "supportsAllDrives": "true",
            }
        )
        init_headers = {
            "Authorization": f"Bearer {self._bearer()}",
            "Content-Type": "application/json; charset=utf-8",
            "X-Upload-Content-Type": mime_type,
            "X-Upload-Content-Length": str(total_size),
        }
        meta_bytes = json.dumps({"name": local_path.name, "parents": [parent_id]}).encode("utf-8")
        _, resp_headers, _ = _http_json(
            f"{DRIVE_UPLOAD_BASE}/files?{qs}",
            method="POST",
            headers=init_headers,
            body=meta_bytes,
            timeout=30,
        )
        upload_url = resp_headers.get("location")
        if not upload_url:
            raise DriveApiError("Google Drive 未返回 resumable upload Location。")

        if total_size == 0:
            _, _, data = _http_json(
                upload_url,
                method="PUT",
                headers={"Authorization": f"Bearer {self._bearer()}", "Content-Type": mime_type, "Content-Length": "0"},
                body=b"",
                timeout=60,
            )
            return data

        with local_path.open("rb") as fh:
            offset = 0
            while offset < total_size:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                end = offset + len(chunk) - 1
                put_headers = {
                    "Authorization": f"Bearer {self._bearer()}",
                    "Content-Type": mime_type,
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {offset}-{end}/{total_size}",
                }
                req = urllib.request.Request(upload_url, data=chunk, method="PUT", headers=put_headers)
                try:
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        raw = resp.read()
                        if resp.status in (200, 201):
                            return json.loads(raw.decode("utf-8")) if raw else {}
                except urllib.error.HTTPError as exc:
                    if exc.code == 308:
                        offset += len(chunk)
                        continue
                    text = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
                    raise DriveApiError(f"上传分片失败 (HTTP {exc.code}): {text}", status=exc.code) from exc
                offset += len(chunk)
        raise DriveApiError("resumable upload 结束但未收到 Drive 返回的完成元数据。")

    def download_file(self, file_id: str, local_path: Path, chunk_size: int = 4 * 1024 * 1024) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        qs = urllib.parse.urlencode({"alt": "media", "supportsAllDrives": "true"})
        req = urllib.request.Request(
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(file_id)}?{qs}",
            method="GET",
            headers={"Authorization": f"Bearer {self._bearer()}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp, local_path.open("wb") as out:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
        except urllib.error.HTTPError as exc:
            text = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise DriveApiError(f"下载文件失败 (HTTP {exc.code}): {text}", status=exc.code) from exc
        return local_path

    def share_file(self, file_id: str, target_email: str, role: str = "reader") -> str:
        qs = urllib.parse.urlencode({"sendNotificationEmail": "false", "supportsAllDrives": "true"})
        data = self._api_json(
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(file_id)}/permissions?{qs}",
            method="POST",
            json_body={"type": "user", "role": role, "emailAddress": target_email},
        )
        perm_id = str(data.get("id") or "")
        if not perm_id:
            raise DriveApiError(f"共享文件 {file_id} 给 {target_email} 未返回 permission id。")
        return perm_id

    def delete_permission(self, file_id: str, permission_id: str) -> None:
        qs = urllib.parse.urlencode({"supportsAllDrives": "true"})
        self._api_json(
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(file_id)}/permissions/{urllib.parse.quote(permission_id)}?{qs}",
            method="DELETE",
        )

    def list_permissions(self, file_id: str) -> List[Dict[str, Any]]:
        qs = urllib.parse.urlencode(
            {"fields": "permissions(id,type,role,emailAddress)", "supportsAllDrives": "true"}
        )
        data = self._api_json(
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(file_id)}/permissions?{qs}"
        )
        return list(data.get("permissions") or [])

    def ensure_shared(self, file_id: str, target_email: str, role: str = "writer") -> Dict[str, Any]:
        role_rank = {"reader": 1, "commenter": 2, "writer": 3, "fileOrganizer": 4, "organizer": 5, "owner": 6}
        want_rank = role_rank.get(role, 1)
        try:
            existing = self.list_permissions(file_id)
        except Exception:
            existing = []
        for perm in existing:
            if str(perm.get("emailAddress") or "").lower() == target_email.lower():
                cur_role = str(perm.get("role") or "")
                if role_rank.get(cur_role, 0) >= want_rank:
                    return {
                        "permissionId": str(perm.get("id") or ""),
                        "role": cur_role,
                        "alreadyShared": True,
                    }
                # Upgrade role if existing permission is weaker
                perm_id = str(perm.get("id") or "")
                if perm_id:
                    qs = urllib.parse.urlencode({"supportsAllDrives": "true"})
                    updated = self._api_json(
                        f"{DRIVE_API_BASE}/files/{urllib.parse.quote(file_id)}/permissions/{urllib.parse.quote(perm_id)}?{qs}",
                        method="PATCH",
                        json_body={"role": role},
                    )
                    return {
                        "permissionId": str(updated.get("id") or perm_id),
                        "role": str(updated.get("role") or role),
                        "alreadyShared": False,
                        "upgraded": True,
                    }
        perm_id = self.share_file(file_id, target_email, role=role)
        return {"permissionId": perm_id, "role": role, "alreadyShared": False}

    def find_shortcut(self, target_id: str, parent_id: str = "root") -> Optional[Dict[str, Any]]:
        entries = self.list_files(parent_id, max_items=500)
        for item in entries:
            if item.get("mimeType") == SHORTCUT_MIME:
                details = item.get("shortcutDetails") or {}
                if str(details.get("targetId") or "") == str(target_id):
                    return item
        return None

    def create_shortcut(
        self,
        target_id: str,
        name: str,
        parent_id: str = "root",
        target_mime: str = FOLDER_MIME,
    ) -> Dict[str, Any]:
        qs = urllib.parse.urlencode(
            {"fields": "id,name,mimeType,parents,shortcutDetails", "supportsAllDrives": "true"}
        )
        return self._api_json(
            f"{DRIVE_API_BASE}/files?{qs}",
            method="POST",
            json_body={
                "name": name,
                "mimeType": SHORTCUT_MIME,
                "parents": [parent_id],
                "shortcutDetails": {"targetId": target_id, "targetMimeType": target_mime},
            },
        )

    def find_or_create_shortcut(
        self,
        target_id: str,
        name: str,
        parent_id: str = "root",
        target_mime: str = FOLDER_MIME,
    ) -> Dict[str, Any]:
        existing = self.find_shortcut(target_id=target_id, parent_id=parent_id)
        if existing:
            return {"created": False, **existing}
        created = self.create_shortcut(target_id=target_id, name=name, parent_id=parent_id, target_mime=target_mime)
        return {"created": True, **created}

    def copy_file(self, file_id: str, name: str, parent_id: str) -> Dict[str, Any]:
        qs = urllib.parse.urlencode(
            {"fields": "id,name,mimeType,size,md5Checksum,parents", "supportsAllDrives": "true"}
        )
        return self._api_json(
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(file_id)}/copy?{qs}",
            method="POST",
            json_body={"name": name, "parents": [parent_id]},
            timeout=120,
        )

    def trash_file(self, file_id: str) -> Dict[str, Any]:
        qs = urllib.parse.urlencode({"fields": "id,trashed", "supportsAllDrives": "true"})
        return self._api_json(
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(file_id)}?{qs}",
            method="PATCH",
            json_body={"trashed": True},
        )

    def delete_file(self, file_id: str) -> None:
        qs = urllib.parse.urlencode({"supportsAllDrives": "true"})
        self._api_json(
            f"{DRIVE_API_BASE}/files/{urllib.parse.quote(file_id)}?{qs}",
            method="DELETE",
        )

    def walk_tree(self, folder_id: str = "root", max_files: Optional[int] = None) -> Dict[str, Any]:
        folders: List[Dict[str, Any]] = []
        files: List[Dict[str, Any]] = []
        shortcuts: List[Dict[str, Any]] = []
        visited = set()

        def _walk(curr_id: str, rel_prefix: str) -> None:
            if curr_id in visited:
                return
            visited.add(curr_id)
            entries = self.list_files(curr_id)
            for entry in entries:
                name = entry["name"]
                rel = f"{rel_prefix}/{name}" if rel_prefix else name
                mime = entry["mimeType"]
                if mime == FOLDER_MIME:
                    folders.append({"id": entry["id"], "name": name, "relPath": rel, "parentRelPath": rel_prefix})
                    _walk(entry["id"], rel)
                elif mime == SHORTCUT_MIME:
                    shortcuts.append({"id": entry["id"], "name": name, "relPath": rel, "shortcutDetails": entry.get("shortcutDetails")})
                else:
                    if max_files is not None and len(files) >= max_files:
                        return
                    files.append(
                        {
                            "id": entry["id"],
                            "name": name,
                            "mimeType": mime,
                            "size": entry["size"] if entry["size"] is not None else 0,
                            "md5Checksum": entry.get("md5Checksum"),
                            "modifiedTime": entry.get("modifiedTime") or "",
                            "relPath": rel,
                            "parentRelPath": rel_prefix,
                        }
                    )

        _walk(folder_id, "")
        total_bytes = sum(int(f.get("size") or 0) for f in files)
        return {
            "rootFolderId": folder_id,
            "folders": folders,
            "files": files,
            "shortcuts": shortcuts,
            "folderCount": len(folders),
            "fileCount": len(files),
            "shortcutCount": len(shortcuts),
            "totalBytes": total_bytes,
        }

    def gmail_list_messages(self, query: str, max_results: int = 15) -> List[Dict[str, Any]]:
        qs = urllib.parse.urlencode({"q": query, "maxResults": max(1, min(50, max_results))})
        data = self._api_json(f"{GMAIL_API_BASE}/users/me/messages?{qs}")
        return list(data.get("messages") or [])

    def gmail_get_message(self, message_id: str) -> Dict[str, Any]:
        qs = urllib.parse.urlencode({"format": "full"})
        return self._api_json(f"{GMAIL_API_BASE}/users/me/messages/{urllib.parse.quote(message_id)}?{qs}")

def _decode_base64url(data: str) -> str:
    if not data:
        return ""
    padded = data + "=" * (-len(data) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")
    except Exception:
        return ""


def _extract_gmail_text(payload: Dict[str, Any]) -> str:
    parts_text: List[str] = []

    def _collect(part: Dict[str, Any]) -> None:
        mime = str(part.get("mimeType") or "").lower()
        body = part.get("body") or {}
        if body.get("data") and (mime in ("text/plain", "text/html") or not part.get("parts")):
            decoded = _decode_base64url(str(body["data"]))
            if mime == "text/html":
                decoded = re.sub(r"<[^>]+>", " ", decoded)
            parts_text.append(decoded)
        for sub in part.get("parts") or []:
            _collect(sub)

    _collect(payload)
    return "\n".join(parts_text)


def parse_date_string(raw: str) -> Optional[dt.date]:
    text = raw.strip()
    if not text:
        return None
    m = re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T\s].*)?$", text)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.match(r"^(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?$", text)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.match(r"^([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})$", text)
    if m:
        month = MONTH_MAP.get(m.group(1).lower())
        if month:
            try:
                return dt.date(int(m.group(3)), month, int(m.group(2)))
            except ValueError:
                return None
    m = re.match(r"^(\d{1,2})\s+([A-Za-z]+)\.?,?\s+(\d{4})$", text)
    if m:
        month = MONTH_MAP.get(m.group(2).lower())
        if month:
            try:
                return dt.date(int(m.group(3)), month, int(m.group(1)))
            except ValueError:
                return None
    return None


_DATE_TOKEN = (
    r"(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日?"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?,?\s+\d{4}"
    r")"
)

_EXPIRY_PATTERNS = [
    (
        re.compile(
            rf"(?:expires?|will expire|ends?|will end|valid until|active until|access until|benefits? until|trial ends?|membership ends?|subscription ends?|cancelled?[^.\n]{{0,40}}?(?:on|until))\s*(?:on|:)?\s*({_DATE_TOKEN})",
            re.IGNORECASE,
        ),
        False,
        "high",
    ),
    (
        re.compile(
            rf"(?:到期(?:时间|日期)?|有效期至|截止(?:日期|至)?|试用期(?:将于|结束于)|会员(?:将于|有效期至)|将于|保留至|终止于)\s*[:：]?\s*({_DATE_TOKEN})(?:\s*(?:到期|结束|终止|失效))?",
            re.IGNORECASE,
        ),
        False,
        "high",
    ),
    (
        re.compile(
            rf"(?:renews?(?:\s+automatically)?|auto-?renews?|next billing(?:\s+date)?|next payment(?:\s+date)?|renewal date)\s*(?:on|:)?\s*({_DATE_TOKEN})",
            re.IGNORECASE,
        ),
        True,
        "medium",
    ),
    (
        re.compile(
            rf"(?:自动续订|下次(?:续订|扣费|账单)(?:日期)?|续订日期|续费日期)\s*(?:为|[:：])?\s*({_DATE_TOKEN})",
            re.IGNORECASE,
        ),
        True,
        "medium",
    ),
]

_PLAN_PATTERNS = [
    (re.compile(r"Google\s+AI\s+Ultra", re.IGNORECASE), "Google AI Ultra"),
    (re.compile(r"Google\s+AI\s+Pro|Google\s+One\s+AI\s+Premium", re.IGNORECASE), "Google AI Pro"),
    (re.compile(r"Colab\s+Pro\+", re.IGNORECASE), "Colab Pro+"),
    (re.compile(r"Colab\s+Pro", re.IGNORECASE), "Colab Pro"),
    (re.compile(r"Google\s+One\s*\(?(\d+\s*(?:GB|TB))\)?", re.IGNORECASE), None),
    (re.compile(r"Google\s+One", re.IGNORECASE), "Google One"),
    (re.compile(r"Google\s+Workspace", re.IGNORECASE), "Google Workspace"),
]


def parse_membership_expiry_from_text(subject: str, body: str) -> Optional[Dict[str, Any]]:
    combined = re.sub(r"\s+", " ", f"{subject}\n{body}").strip()
    if not combined:
        return None

    plan = ""
    for pat, label in _PLAN_PATTERNS:
        m = pat.search(combined)
        if m:
            plan = label if label else f"Google One ({m.group(1).upper()})"
            break

    cancelled_hint = bool(
        re.search(r"cancel(?:led|ed|lation)|will not renew|won't renew|已取消|不再续订|取消订阅|停止续费", combined, re.IGNORECASE)
    )

    for pattern, auto_renew, confidence in _EXPIRY_PATTERNS:
        m = pattern.search(combined)
        if m:
            parsed = parse_date_string(m.group(1))
            if parsed:
                return {
                    "expiresAt": parsed.isoformat(),
                    "plan": plan or "Google Membership",
                    "autoRenew": False if cancelled_hint else auto_renew,
                    "confidence": confidence,
                    "matchedSnippet": m.group(0)[:140],
                }
    return None


def fetch_membership_from_gmail(client: DriveClient, max_messages: int = 15) -> Optional[Dict[str, Any]]:
    query = (
        '(from:googleone-noreply@google.com OR from:googleplay-noreply@google.com '
        'OR from:payments-noreply@google.com OR subject:"Google One" OR subject:"Colab Pro" '
        'OR subject:"Google AI Pro" OR subject:"会员" OR subject:"存储空间")'
    )
    messages = client.gmail_list_messages(query=query, max_results=max_messages)
    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for item in messages:
        msg_id = str(item.get("id") or "")
        if not msg_id:
            continue
        msg = client.gmail_get_message(msg_id)
        payload = msg.get("payload") or {}
        headers = {str(h.get("name") or "").lower(): str(h.get("value") or "") for h in (payload.get("headers") or [])}
        subject = headers.get("subject", "")
        date_header = headers.get("date", "")
        ts = 0.0
        if msg.get("internalDate"):
            try:
                ts = float(msg["internalDate"]) / 1000.0
            except Exception:
                ts = 0.0
        elif date_header:
            try:
                ts = email.utils.parsedate_to_datetime(date_header).timestamp()
            except Exception:
                ts = 0.0
        body = _extract_gmail_text(payload) or str(msg.get("snippet") or "")
        parsed = parse_membership_expiry_from_text(subject, body)
        if parsed:
            parsed["source"] = "gmail"
            parsed["emailSubject"] = subject
            parsed["emailDate"] = date_header
            candidates.append((ts, parsed))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def _run_subprocess(cmd: List[str], timeout: int = 60) -> Tuple[int, str, str]:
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


def rclone_about(remote: str, rclone_path: str = "rclone") -> Dict[str, Any]:
    remote_ref = remote if remote.endswith(":") else f"{remote}:"
    rc, out, err = _run_subprocess([rclone_path, "about", remote_ref, "--json"], timeout=30)
    if rc != 0:
        raise DriveApiError((err or out or f"rclone about {remote_ref} 失败").strip())
    data = json.loads(out.lstrip("\ufeff").strip())
    limit = int(data["total"]) if data.get("total") is not None else None
    usage = int(data["used"]) if data.get("used") is not None else 0
    free = int(data["free"]) if data.get("free") is not None else (max(0, limit - usage) if limit is not None else None)
    trash = int(data["trashed"]) if data.get("trashed") is not None else None
    return {
        "limit": limit,
        "usage": usage,
        "usageInDrive": usage,
        "usageInDriveTrash": trash,
        "freeBytes": free,
        "isPaidStorage": bool(limit is not None and limit > FREE_DRIVE_THRESHOLD_BYTES),
        "source": "rclone",
    }


def _parse_human_bytes(text: str, base: int = 1024) -> Optional[int]:
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|TB|KiB|MiB|GiB|TiB)\s*$", text, re.IGNORECASE)
    if not m:
        return None
    unit = m.group(2).lower()
    units = ["b", "kb", "mb", "gb", "tb"]
    idx = units.index(unit.replace("i", ""))
    factor = 1024 if "i" in unit else base
    return int(float(m.group(1)) * (factor ** idx))


def parse_gdrive_quota_output(stdout: str) -> Dict[str, Any]:
    text = stdout.lstrip("\ufeff").strip()
    if text.startswith("{"):
        data = json.loads(text)
        q = data.get("storageQuota") or data.get("storage_quota") or data.get("quota") or data
        usage = int(q.get("usage") or q.get("used") or 0)
        limit = int(q["limit"]) if q.get("limit") is not None else None
        trash = int(q["usageInDriveTrash"]) if q.get("usageInDriveTrash") is not None else None
        return {
            "email": str((data.get("user") or {}).get("emailAddress") or data.get("account") or ""),
            "limit": limit,
            "usage": usage,
            "usageInDrive": int(q["usageInDrive"]) if q.get("usageInDrive") is not None else None,
            "usageInDriveTrash": trash,
            "freeBytes": max(0, limit - usage) if limit is not None else None,
            "isPaidStorage": bool(limit is not None and limit > FREE_DRIVE_THRESHOLD_BYTES),
            "source": "gdrive",
        }
    fields: Dict[str, str] = {}
    for line in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip().lower()] = v.strip()
    usage = _parse_human_bytes(fields.get("used", ""), 1024)
    limit = _parse_human_bytes(fields.get("limit", ""), 1024)
    trash = _parse_human_bytes(fields.get("trash", ""), 1024)
    if usage is None:
        raise DriveApiError("未识别的 gdrive 配额输出。")
    return {
        "email": "",
        "limit": limit,
        "usage": usage,
        "usageInDrive": None,
        "usageInDriveTrash": trash,
        "freeBytes": max(0, limit - usage) if limit is not None else None,
        "isPaidStorage": bool(limit is not None and limit > FREE_DRIVE_THRESHOLD_BYTES),
        "source": "gdrive",
    }

def _normalize_accounts(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = cfg.get("accounts") or []
    result: List[Dict[str, Any]] = []
    seen = set()
    for item in raw:
        if isinstance(item, str) and item.strip():
            alias = item.strip()
            if alias.lower() in seen:
                continue
            seen.add(alias.lower())
            result.append({"alias": alias, "enabled": True})
        elif isinstance(item, dict) and str(item.get("alias") or "").strip():
            alias = str(item["alias"]).strip()
            if alias.lower() in seen:
                continue
            seen.add(alias.lower())
            entry = dict(item)
            entry["alias"] = alias
            entry.setdefault("enabled", True)
            result.append(entry)
    return result


def evaluate_account_membership(
    account_cfg: Dict[str, Any],
    cfg: Dict[str, Any],
    warn_days: int = 7,
    refresh_gmail: bool = False,
    client_factory: Optional[Callable[[str, Dict[str, Any]], DriveClient]] = None,
    now_date: Optional[dt.date] = None,
) -> Dict[str, Any]:
    today = now_date or dt.date.today()
    alias = str(account_cfg["alias"])
    factory = client_factory or (lambda a, c: DriveClient(alias=a, cfg=c))
    rclone_path = str(cfg.get("rclonePath") or "rclone")
    rclone_remote = str(account_cfg.get("rcloneRemote") or "").strip()

    quota: Optional[Dict[str, Any]] = None
    quota_error: Optional[str] = None
    gmail_info: Optional[Dict[str, Any]] = None
    gmail_error: Optional[str] = None
    backend = "none"

    client: Optional[DriveClient] = None
    if client_factory is not None or has_account_token(alias, cfg):
        backend = "drive-api-v3"
        try:
            client = factory(alias, cfg)
            quota = client.about()
        except Exception as exc:
            quota_error = str(exc)
    elif rclone_remote:
        backend = "rclone"
        try:
            quota = rclone_about(rclone_remote, rclone_path=rclone_path)
        except Exception as exc:
            quota_error = str(exc)

    configured_expiry_str = str(account_cfg.get("membershipExpiresAt") or "").strip()
    manual_override = bool(account_cfg.get("membershipManualOverride"))
    should_query_gmail = client is not None and (
        refresh_gmail or (not configured_expiry_str and (client_factory is not None or client.has_gmail_scope()))
    )
    if should_query_gmail and client is not None:
        try:
            gmail_info = fetch_membership_from_gmail(client)
        except Exception as exc:
            gmail_error = str(exc)

    expires_at_str = ""
    expiry_source = "none"
    plan = str(account_cfg.get("membershipPlan") or "")
    auto_renew = account_cfg.get("membershipAutoRenew")
    permanent = bool(account_cfg.get("membershipPermanent"))

    if permanent:
        expiry_source = "config-permanent"
    elif manual_override and configured_expiry_str:
        expires_at_str = configured_expiry_str
        expiry_source = "config-manual"
    elif gmail_info and gmail_info.get("expiresAt"):
        expires_at_str = str(gmail_info["expiresAt"])
        expiry_source = "gmail"
        plan = str(gmail_info.get("plan") or plan)
        if gmail_info.get("autoRenew") is not None:
            auto_renew = gmail_info["autoRenew"]
    elif configured_expiry_str:
        expires_at_str = configured_expiry_str
        expiry_source = "config"

    parsed_expiry = parse_date_string(expires_at_str) if expires_at_str else None
    days_remaining: Optional[int] = (parsed_expiry - today).days if parsed_expiry else None

    if permanent:
        status = "active"
    elif parsed_expiry is None:
        status = "unknown"
    elif days_remaining is not None and days_remaining < 0:
        status = "expired"
    elif days_remaining is not None and days_remaining <= warn_days:
        status = "expiring_soon"
    else:
        status = "active"

    email_addr = str((quota or {}).get("email") or account_cfg.get("email") or "")
    drive_folder_id = str(account_cfg.get("driveFolderId") or "")
    if not drive_folder_id and str(cfg.get("driveAccount") or "").lower() == alias.lower():
        drive_folder_id = str(cfg.get("driveFolderId") or "")

    return {
        "alias": alias,
        "label": str(account_cfg.get("label") or alias),
        "enabled": bool(account_cfg.get("enabled", True)),
        "email": email_addr,
        "backend": backend,
        "rcloneRemote": rclone_remote or None,
        "driveFolderId": drive_folder_id or None,
        "membership": {
            "status": status,
            "expiresAt": parsed_expiry.isoformat() if parsed_expiry else None,
            "daysRemaining": days_remaining,
            "permanent": permanent,
            "plan": plan or None,
            "autoRenew": auto_renew,
            "source": expiry_source,
            "gmailDetail": gmail_info,
            "gmailError": gmail_error,
        },
        "quota": quota,
        "quotaError": quota_error,
        "needsMigration": status in ("expired", "expiring_soon"),
    }


def check_drive_renewal(
    cfg: Dict[str, Any],
    warn_days: int = 7,
    refresh_gmail: bool = False,
    include_disabled: bool = False,
    client_factory: Optional[Callable[[str, Dict[str, Any]], DriveClient]] = None,
    now_date: Optional[dt.date] = None,
) -> Dict[str, Any]:
    today = now_date or dt.date.today()
    accounts = _normalize_accounts(cfg)
    if not include_disabled:
        accounts = [a for a in accounts if a.get("enabled", True)]

    evaluated = [
        evaluate_account_membership(
            acc,
            cfg,
            warn_days=warn_days,
            refresh_gmail=refresh_gmail,
            client_factory=client_factory,
            now_date=today,
        )
        for acc in accounts
    ]

    expiring = [a for a in evaluated if a["membership"]["status"] in ("expired", "expiring_soon")]
    healthy_targets = [
        a for a in evaluated
        if a["enabled"]
        and a["membership"]["status"] == "active"
        and (a["membership"]["permanent"] or (a["membership"]["daysRemaining"] or 0) > warn_days)
    ]
    unknown = [a for a in evaluated if a["membership"]["status"] == "unknown"]

    def _target_sort_key(a: Dict[str, Any]) -> Tuple[int, int, int]:
        m = a["membership"]
        q = a.get("quota") or {}
        perm = 1 if m.get("permanent") else 0
        days = int(m.get("daysRemaining") or 0)
        free_b = int(q.get("freeBytes") or 0)
        return (perm, days, free_b)

    healthy_targets.sort(key=_target_sort_key, reverse=True)

    recommendations: List[Dict[str, Any]] = []
    for src in expiring:
        src_q = src.get("quota") or {}
        needed_bytes = int(src_q.get("usageInDrive") if src_q.get("usageInDrive") is not None else (src_q.get("usage") or 0))
        required_with_margin = int(needed_bytes * 1.05)

        chosen: Optional[Dict[str, Any]] = None
        for cand in healthy_targets:
            if cand["alias"].lower() == src["alias"].lower():
                continue
            cand_q = cand.get("quota") or {}
            cand_free = cand_q.get("freeBytes")
            if cand_free is None or int(cand_free) >= required_with_margin:
                chosen = cand
                break

        recommendations.append(
            {
                "sourceAccount": src["alias"],
                "sourceEmail": src["email"],
                "sourceStatus": src["membership"]["status"],
                "sourceExpiresAt": src["membership"]["expiresAt"],
                "sourceDaysRemaining": src["membership"]["daysRemaining"],
                "estimatedBytesToMove": needed_bytes,
                "recommendedTarget": chosen["alias"] if chosen else None,
                "targetEmail": chosen["email"] if chosen else None,
                "targetExpiresAt": chosen["membership"]["expiresAt"] if chosen else None,
                "targetDaysRemaining": chosen["membership"]["daysRemaining"] if chosen else None,
                "targetFreeBytes": (chosen.get("quota") or {}).get("freeBytes") if chosen else None,
                "canMigrate": chosen is not None,
                "reason": (
                    f"目标账号 {chosen['alias']} 会员未过期且空间充足，可迁移。"
                    if chosen
                    else "未找到会员未过期且剩余空间足够的目标账号，请新增或配置长期有效账号。"
                ),
            }
        )

    return {
        "ok": True,
        "checkedDate": today.isoformat(),
        "warnDays": warn_days,
        "accountCount": len(evaluated),
        "expiringCount": len(expiring),
        "healthyTargetCount": len(healthy_targets),
        "unknownCount": len(unknown),
        "accounts": evaluated,
        "recommendations": recommendations,
        "note": (
            "Google Drive API 本身不返回会员到期时间；系统会按优先级综合 Gmail 账单/订阅邮件（需 gmail.readonly 授权）、"
            "账号配置中的 membershipExpiresAt 与实时 Drive 存储配额进行判断。"
        ),
    }


def _pick_migration_pair(
    cfg: Dict[str, Any],
    source_account: Optional[str],
    target_account: Optional[str],
    warn_days: int,
    allow_expiring_target: bool,
    refresh_gmail: bool,
    client_factory: Optional[Callable[[str, Dict[str, Any]], DriveClient]],
    now_date: Optional[dt.date],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    report = check_drive_renewal(
        cfg,
        warn_days=warn_days,
        refresh_gmail=refresh_gmail,
        include_disabled=True,
        client_factory=client_factory,
        now_date=now_date,
    )
    by_alias = {a["alias"].lower(): a for a in report["accounts"]}

    if source_account:
        src = by_alias.get(source_account.lower())
        if not src:
            raise DriveApiError(f"未在配置中找到源账号 '{source_account}'。")
    else:
        expiring = [a for a in report["accounts"] if a["membership"]["status"] in ("expired", "expiring_soon")]
        if not expiring:
            raise DriveApiError(f"当前没有已过期或在 {warn_days} 天内即将过期的账号，无需迁移。")
        expiring.sort(key=lambda a: int(a["membership"]["daysRemaining"] or 0))
        src = expiring[0]

    if target_account:
        dst = by_alias.get(target_account.lower())
        if not dst:
            raise DriveApiError(f"未在配置中找到目标账号 '{target_account}'。")
        if dst["alias"].lower() == src["alias"].lower():
            raise DriveApiError("源账号与目标账号不能相同。")
        dst_status = dst["membership"]["status"]
        if not allow_expiring_target and dst_status in ("expired", "expiring_soon"):
            raise DriveApiError(
                f"目标账号 '{dst['alias']}' 本身处于 {dst_status} 状态（到期日 {dst['membership']['expiresAt']}），"
                "拒绝向即将过期账号迁移。如确需覆盖，请显式传入 allow_expiring_target=true。"
            )
    else:
        rec = next((r for r in report["recommendations"] if r["sourceAccount"].lower() == src["alias"].lower()), None)
        if rec and rec.get("recommendedTarget"):
            dst = by_alias[str(rec["recommendedTarget"]).lower()]
        else:
            candidates = [
                a for a in report["accounts"]
                if a["enabled"]
                and a["alias"].lower() != src["alias"].lower()
                and a["membership"]["status"] == "active"
            ]
            if not candidates:
                raise DriveApiError("未找到可用的未过期目标账号。请先配置至少一个会员有效且空间充足的账号。")
            candidates.sort(
                key=lambda a: (
                    1 if a["membership"].get("permanent") else 0,
                    int(a["membership"].get("daysRemaining") or 0),
                    int((a.get("quota") or {}).get("freeBytes") or 0),
                ),
                reverse=True,
            )
            dst = candidates[0]

    return src, dst, report


def _migrate_via_rclone(
    src: Dict[str, Any],
    dst: Dict[str, Any],
    cfg: Dict[str, Any],
    source_path: str,
    target_path: str,
    mode: str,
    dry_run: bool,
) -> Dict[str, Any]:
    rclone = str(cfg.get("rclonePath") or "rclone")
    src_remote = str(src.get("rcloneRemote") or "").rstrip(":")
    dst_remote = str(dst.get("rcloneRemote") or "").rstrip(":")
    src_spec = f"{src_remote}:{source_path.lstrip('/')}"
    dst_spec = f"{dst_remote}:{target_path.lstrip('/')}"
    action = "move" if mode == "move" else "copy"
    cmd = [rclone, action, src_spec, dst_spec, "--drive-server-side-across-configs", "--stats-one-line", "-v"]
    if dry_run:
        cmd.append("--dry-run")
    rc, out, err = _run_subprocess(cmd, timeout=3600)
    if rc != 0:
        raise DriveApiError(f"rclone {action} 失败: {(err or out).strip()}")
    return {
        "ok": True,
        "engine": "rclone",
        "dryRun": dry_run,
        "mode": mode,
        "sourceAccount": src["alias"],
        "targetAccount": dst["alias"],
        "sourceSpec": src_spec,
        "targetSpec": dst_spec,
        "output": (out or err).strip()[-4000:],
    }


def migrate_drive_storage(
    cfg: Dict[str, Any],
    source_account: Optional[str] = None,
    target_account: Optional[str] = None,
    source_folder_id: Optional[str] = None,
    target_folder_id: Optional[str] = None,
    target_folder_name: Optional[str] = None,
    mode: str = "move",
    warn_days: int = 7,
    dry_run: bool = True,
    permanent_delete: bool = False,
    skip_existing: bool = True,
    allow_expiring_target: bool = False,
    refresh_gmail: bool = False,
    max_files: Optional[int] = None,
    client_factory: Optional[Callable[[str, Dict[str, Any]], DriveClient]] = None,
    now_date: Optional[dt.date] = None,
) -> Dict[str, Any]:
    if mode not in ("move", "copy"):
        raise DriveApiError(f"不支持的迁移模式: {mode}（仅支持 move 或 copy）")

    today = now_date or dt.date.today()
    src_info, dst_info, _ = _pick_migration_pair(
        cfg=cfg,
        source_account=source_account,
        target_account=target_account,
        warn_days=warn_days,
        allow_expiring_target=allow_expiring_target,
        refresh_gmail=refresh_gmail,
        client_factory=client_factory,
        now_date=today,
    )

    if src_info["backend"] == "rclone" and dst_info["backend"] == "rclone" and client_factory is None:
        src_path = source_folder_id or ""
        dst_path = target_folder_id or target_folder_name or f"migrated-from-{src_info['alias']}-{today.isoformat()}"
        return _migrate_via_rclone(src_info, dst_info, cfg, src_path, dst_path, mode=mode, dry_run=dry_run)

    factory = client_factory or (lambda a, c: DriveClient(alias=a, cfg=c))
    src_client = factory(src_info["alias"], cfg)
    dst_client = factory(dst_info["alias"], cfg)

    src_about = src_client.about()
    dst_about = dst_client.about()
    dst_email = str(dst_about.get("email") or dst_info.get("email") or "").strip()
    if not dst_email:
        raise DriveApiError(f"无法获取目标账号 '{dst_info['alias']}' 的邮箱地址，无法执行跨账号服务端复制。")

    resolved_src_folder = (
        str(source_folder_id or "").strip()
        or str(src_info.get("driveFolderId") or "").strip()
        or "root"
    )
    tree = src_client.walk_tree(resolved_src_folder, max_files=max_files)
    total_bytes = int(tree["totalBytes"])
    dst_free = dst_about.get("freeBytes")
    required_bytes = int(total_bytes * 1.05)

    if dst_free is not None and int(dst_free) < required_bytes:
        raise DriveApiError(
            f"目标账号 '{dst_info['alias']}' 剩余空间不足：需要约 {required_bytes} bytes（含 5% 余量），"
            f"但目标仅剩 {dst_free} bytes。"
        )

    dest_root_name = (
        str(target_folder_name or "").strip()
        or (str(cfg.get("driveFolderName") or "").strip() if resolved_src_folder != "root" else "")
        or f"migrated-from-{src_info['alias']}-{today.isoformat()}"
    )

    plan_summary: Dict[str, Any] = {
        "ok": True,
        "engine": "drive-api-v3",
        "dryRun": dry_run,
        "mode": mode,
        "permanentDelete": bool(permanent_delete) if mode == "move" else False,
        "sourceAccount": src_info["alias"],
        "sourceEmail": src_about.get("email") or src_info.get("email"),
        "sourceMembership": src_info["membership"],
        "sourceFolderId": resolved_src_folder,
        "targetAccount": dst_info["alias"],
        "targetEmail": dst_email,
        "targetMembership": dst_info["membership"],
        "targetFolderId": target_folder_id,
        "targetFolderName": dest_root_name,
        "folderCount": tree["folderCount"],
        "fileCount": tree["fileCount"],
        "shortcutCount": tree["shortcutCount"],
        "totalBytes": total_bytes,
        "targetFreeBytesBefore": dst_free,
        "targetFreeBytesAfterEstimate": (int(dst_free) - total_bytes) if dst_free is not None else None,
    }

    if dry_run:
        plan_summary["sampleFiles"] = [
            {"relPath": f["relPath"], "size": f["size"], "mimeType": f["mimeType"]}
            for f in tree["files"][:25]
        ]
        return plan_summary

    if target_folder_id:
        dest_root_id = str(target_folder_id).strip()
    else:
        dest_root_folder = dst_client.find_or_create_folder(dest_root_name, "root")
        dest_root_id = str(dest_root_folder["id"])

    folder_id_map: Dict[str, str] = {"": dest_root_id}
    for folder in tree["folders"]:
        parent_id = folder_id_map.get(folder["parentRelPath"], dest_root_id)
        created = dst_client.find_or_create_folder(folder["name"], parent_id)
        folder_id_map[folder["relPath"]] = str(created["id"])

    existing_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def _get_existing(parent_id: str) -> Dict[str, Dict[str, Any]]:
        if parent_id not in existing_cache:
            items = dst_client.list_files(parent_id)
            existing_cache[parent_id] = {it["name"]: it for it in items if it["mimeType"] != FOLDER_MIME}
        return existing_cache[parent_id]

    transferred: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    cleaned_source_files = 0
    bytes_transferred = 0

    for f in tree["files"]:
        parent_dest_id = folder_id_map.get(f["parentRelPath"], dest_root_id)
        name = f["name"]
        src_size = int(f.get("size") or 0)
        src_md5 = f.get("md5Checksum")

        try:
            if skip_existing:
                existing_map = _get_existing(parent_dest_id)
                ex = existing_map.get(name)
                if ex is not None:
                    ex_size = int(ex.get("size") or 0)
                    ex_md5 = ex.get("md5Checksum")
                    same = (bool(src_md5 and ex_md5) and src_md5 == ex_md5) or (not src_md5 and ex_size == src_size)
                    if same:
                        cleaned = False
                        if mode == "move":
                            if permanent_delete:
                                src_client.delete_file(f["id"])
                            else:
                                src_client.trash_file(f["id"])
                            cleaned = True
                            cleaned_source_files += 1
                        skipped.append(
                            {
                                "relPath": f["relPath"],
                                "sourceId": f["id"],
                                "targetId": ex["id"],
                                "size": src_size,
                                "sourceCleaned": cleaned,
                                "reason": "already_exists_verified",
                            }
                        )
                        continue

            method_used = "server-side-copy"
            copied: Optional[Dict[str, Any]] = None
            perm_id: Optional[str] = None
            try:
                perm_id = src_client.share_file(f["id"], dst_email, role="reader")
                copied = dst_client.copy_file(f["id"], name, parent_dest_id)
            except Exception as copy_exc:
                if str(f.get("mimeType") or "").startswith("application/vnd.google-apps."):
                    raise copy_exc
                method_used = "download-upload-fallback"
                with tempfile.TemporaryDirectory(prefix="colab-cowork-mig-") as tmp:
                    local_tmp = Path(tmp) / name
                    src_client.download_file(f["id"], local_tmp)
                    copied = dst_client.upload_file(local_tmp, parent_dest_id)
            finally:
                if perm_id:
                    try:
                        src_client.delete_permission(f["id"], perm_id)
                    except Exception:
                        pass

            if not copied or not copied.get("id"):
                raise DriveApiError("复制后未返回目标文件 ID。")

            dst_size = int(copied["size"]) if copied.get("size") is not None else src_size
            dst_md5 = copied.get("md5Checksum")
            if src_size > 0 and dst_size != src_size:
                raise DriveApiError(f"完整性校验失败: 源文件 {src_size} bytes != 目标文件 {dst_size} bytes")
            if src_md5 and dst_md5 and src_md5 != dst_md5:
                raise DriveApiError(f"MD5 校验失败: {src_md5} != {dst_md5}")

            cleaned = False
            if mode == "move":
                if permanent_delete:
                    src_client.delete_file(f["id"])
                else:
                    src_client.trash_file(f["id"])
                cleaned = True
                cleaned_source_files += 1

            bytes_transferred += src_size
            transferred.append(
                {
                    "relPath": f["relPath"],
                    "sourceId": f["id"],
                    "targetId": str(copied["id"]),
                    "size": src_size,
                    "method": method_used,
                    "verified": True,
                    "sourceCleaned": cleaned,
                }
            )
        except Exception as exc:
            failed.append({"relPath": f["relPath"], "sourceId": f["id"], "error": str(exc)})

    cleaned_folders = 0
    if mode == "move" and not failed and not tree["shortcuts"]:
        for folder in sorted(tree["folders"], key=lambda x: x["relPath"].count("/"), reverse=True):
            try:
                remaining = src_client.list_files(folder["id"], max_items=1)
                if not remaining:
                    if permanent_delete:
                        src_client.delete_file(folder["id"])
                    else:
                        src_client.trash_file(folder["id"])
                    cleaned_folders += 1
            except Exception:
                pass

    plan_summary.update(
        {
            "ok": len(failed) == 0,
            "targetFolderId": dest_root_id,
            "transferredCount": len(transferred),
            "skippedCount": len(skipped),
            "failedCount": len(failed),
            "bytesTransferred": bytes_transferred,
            "cleanedSourceFiles": cleaned_source_files,
            "cleanedSourceFolders": cleaned_folders,
            "transferred": transferred[:50],
            "skipped": skipped[:50],
            "failed": failed,
        }
    )
    return plan_summary


def build_oauth_authorize_url(
    alias: str,
    cfg: Optional[Dict[str, Any]] = None,
    include_gmail: bool = True,
    redirect_uri: str = "http://127.0.0.1:8765/callback",
) -> Dict[str, Any]:
    """Build a Google OAuth2 authorization URL for non-blocking 2-step MCP login."""
    client_id, _ = load_oauth_client_config(cfg)
    scopes = [SCOPE_DRIVE]
    if include_gmail:
        scopes.append(SCOPE_GMAIL_READONLY)
    state = secrets.token_urlsafe(24)
    params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": " ".join(scopes),
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
    )
    return {
        "ok": True,
        "alias": alias,
        "authUrl": f"{OAUTH_AUTH_URL}?{params}",
        "redirectUri": redirect_uri,
        "state": state,
        "scopes": scopes,
        "instructions": (
            "请在浏览器打开 authUrl 并登录目标 Google 账号完成授权；浏览器跳转后（即使页面提示无法连接 localhost），"
            "复制地址栏完整 URL 或其中的 code 参数，传给 cowork_drive_auth_complete 完成令牌保存。"
        ),
    }


def _extract_oauth_code(code_or_url: str) -> str:
    raw = str(code_or_url or "").strip()
    if not raw:
        raise DriveApiError("缺少授权码 code 或回调 URL。")
    if raw.startswith("http://") or raw.startswith("https://") or "code=" in raw:
        parsed = urllib.parse.urlparse(raw)
        qs = urllib.parse.parse_qs(parsed.query)
        if qs.get("error"):
            raise DriveApiError(f"OAuth 授权失败: {qs['error'][0]}")
        code = (qs.get("code") or [""])[0].strip()
        if not code:
            raise DriveApiError("未能从回调 URL 中解析出 code 参数。")
        return code
    return raw


def exchange_oauth_code(
    alias: str,
    code_or_url: str,
    redirect_uri: str = "http://127.0.0.1:8765/callback",
    cfg: Optional[Dict[str, Any]] = None,
    include_gmail: bool = True,
    client_factory: Optional[Callable[[str, Dict[str, Any]], DriveClient]] = None,
) -> Dict[str, Any]:
    """Exchange an authorization code (or full redirect URL) for Google OAuth2 tokens and store them."""
    client_id, client_secret = load_oauth_client_config(cfg)
    code = _extract_oauth_code(code_or_url)
    scopes = [SCOPE_DRIVE]
    if include_gmail:
        scopes.append(SCOPE_GMAIL_READONLY)
    form = urllib.parse.urlencode(
        {
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
    ).encode("utf-8")
    _, _, payload = _http_json(
        OAUTH_TOKEN_URL,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=form,
        timeout=30,
    )
    expires_in = int(payload.get("expires_in") or 3600)
    token_data = {
        "access_token": payload.get("access_token"),
        "refresh_token": payload.get("refresh_token"),
        "expires_at": int(time.time()) + max(60, expires_in - 60),
        "scope": payload.get("scope") or " ".join(scopes),
        "client_id": client_id,
        "client_secret": client_secret,
    }
    storage = save_account_token(alias, token_data, cfg)
    client = client_factory(alias, cfg or {}) if client_factory else DriveClient(alias=alias, cfg=cfg)
    about = client.about()
    return {
        "ok": True,
        "alias": alias,
        "email": about.get("email") or "",
        "scopes": str(token_data.get("scope") or "").split(),
        "storage": storage,
        "quota": about,
    }


def share_library_with_accounts(
    cfg: Dict[str, Any],
    source_alias: str,
    target_aliases: List[str],
    role: str = "writer",
    folder_id: Optional[str] = None,
    shortcut_name: Optional[str] = None,
    client_factory: Optional[Callable[[str, Dict[str, Any]], DriveClient]] = None,
) -> Dict[str, Any]:
    """Share source account's Drive library folder with target compute accounts and create MyDrive shortcuts.

    This enables ANY Colab compute account to natively mount source_alias's Google Drive folder at:
        /content/drive/MyDrive/<shortcut_name>
    without duplicating files or uploading source_alias OAuth tokens into another account's Colab container.
    """
    if role not in ("reader", "writer"):
        raise DriveApiError(f"不支持的共享角色: {role}（可选 reader 或 writer）")
    accounts = _normalize_accounts(cfg)
    acc_map = {a["alias"].lower(): a for a in accounts}
    src_entry = acc_map.get(source_alias.lower()) or {"alias": source_alias}
    factory = client_factory or (lambda a, c: DriveClient(alias=a, cfg=c))

    src_client = factory(source_alias, cfg)
    src_about = src_client.about()
    folder_name_default = str(cfg.get("driveFolderName") or "模型库")

    resolved_folder_id = (
        (folder_id or "").strip()
        or str(src_entry.get("driveFolderId") or "").strip()
        or str(cfg.get("driveFolderId") or "").strip()
    )
    if resolved_folder_id and resolved_folder_id != "root":
        meta = src_client.get_file(resolved_folder_id)
        resolved_folder_name = str(meta.get("name") or folder_name_default)
    else:
        folder_obj = src_client.find_or_create_folder(folder_name_default, "root")
        resolved_folder_id = str(folder_obj["id"])
        resolved_folder_name = str(folder_obj.get("name") or folder_name_default)

    effective_shortcut_name = (shortcut_name or "").strip() or resolved_folder_name
    results: List[Dict[str, Any]] = []

    for tgt_alias in target_aliases:
        if tgt_alias.lower() == source_alias.lower():
            results.append(
                {
                    "targetAlias": tgt_alias,
                    "ok": True,
                    "sameAccount": True,
                    "mountPath": f"/content/drive/MyDrive/{resolved_folder_name}",
                    "shortcutCreated": False,
                    "note": "与源账号相同，原生挂载即可直接访问。",
                }
            )
            continue

        tgt_entry = acc_map.get(tgt_alias.lower()) or {"alias": tgt_alias}
        tgt_email = str(tgt_entry.get("email") or "").strip()
        tgt_client: Optional[DriveClient] = None
        if client_factory is not None or has_account_token(tgt_alias, cfg):
            try:
                tgt_client = factory(tgt_alias, cfg)
                if not tgt_email:
                    tgt_email = str((tgt_client.about() or {}).get("email") or "").strip()
            except Exception:
                tgt_client = None

        if not tgt_email:
            results.append(
                {
                    "targetAlias": tgt_alias,
                    "ok": False,
                    "error": f"目标账号 '{tgt_alias}' 缺少邮箱且未授权 Drive OAuth，请先设置 email 或执行 drive-auth。",
                }
            )
            continue

        try:
            perm_info = src_client.ensure_shared(resolved_folder_id, tgt_email, role=role)
            shortcut_info: Optional[Dict[str, Any]] = None
            shortcut_error: Optional[str] = None
            if tgt_client is not None:
                try:
                    shortcut_info = tgt_client.find_or_create_shortcut(
                        target_id=resolved_folder_id,
                        name=effective_shortcut_name,
                        parent_id="root",
                    )
                except Exception as exc:
                    shortcut_error = str(exc)

            mount_path = (
                f"/content/drive/MyDrive/{shortcut_info.get('name', effective_shortcut_name)}"
                if shortcut_info
                else f"/content/drive/MyDrive/{effective_shortcut_name}"
            )
            results.append(
                {
                    "targetAlias": tgt_alias,
                    "targetEmail": tgt_email,
                    "ok": True,
                    "role": perm_info.get("role", role),
                    "alreadyShared": bool(perm_info.get("alreadyShared")),
                    "permissionId": perm_info.get("permissionId"),
                    "shortcutId": shortcut_info.get("id") if shortcut_info else None,
                    "shortcutName": shortcut_info.get("name") if shortcut_info else effective_shortcut_name,
                    "shortcutCreated": bool(shortcut_info and shortcut_info.get("created")),
                    "shortcutReady": bool(shortcut_info),
                    "shortcutError": shortcut_error,
                    "mountPath": mount_path,
                    "note": (
                        f"已共享并在 {tgt_alias} 的 MyDrive 就绪快捷方式，Colab 开启 --mount-drive 后路径为 {mount_path}"
                        if shortcut_info
                        else f"已共享给 {tgt_email}；因 {tgt_alias} 未授权 Drive OAuth，请在网页 Drive 将该共享文件夹添加到 MyDrive 快捷方式 '{effective_shortcut_name}'，或先对其执行 drive-auth。"
                    ),
                }
            )
        except Exception as exc:
            results.append({"targetAlias": tgt_alias, "targetEmail": tgt_email, "ok": False, "error": str(exc)})

    return {
        "ok": all(r.get("ok") for r in results),
        "sourceAlias": source_alias,
        "sourceEmail": src_about.get("email") or "",
        "folderId": resolved_folder_id,
        "folderName": resolved_folder_name,
        "shortcutName": effective_shortcut_name,
        "role": role,
        "targets": results,
    }


def build_rclone_drive_config(
    alias: str,
    cfg: Optional[Dict[str, Any]] = None,
    remote_name: Optional[str] = None,
    root_folder_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an rclone.conf stanza for Google Drive using alias's stored OAuth2 token.

    Used for cross-account Colab Drive mounting via `rclone mount` when the user explicitly
    wants to mount another account's full Drive directly inside a Colab container.
    """
    tok = get_valid_token(alias, cfg)
    client_id = str(tok.get("client_id") or "")
    client_secret = str(tok.get("client_secret") or "")
    if not client_id or not client_secret:
        client_id, client_secret = load_oauth_client_config(cfg)
    exp_ts = int(tok.get("expires_at") or (time.time() + 3000))
    expiry_iso = dt.datetime.fromtimestamp(exp_ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rclone_token = json.dumps(
        {
            "access_token": str(tok.get("access_token") or ""),
            "token_type": "Bearer",
            "refresh_token": str(tok.get("refresh_token") or ""),
            "expiry": expiry_iso,
        },
        separators=(",", ":"),
    )
    sec_name = re.sub(r"[^A-Za-z0-9_-]", "_", remote_name or f"gdrive_{alias}")
    lines = [
        f"[{sec_name}]",
        "type = drive",
        f"client_id = {client_id}",
        f"client_secret = {client_secret}",
        "scope = drive",
        f"token = {rclone_token}",
    ]
    if root_folder_id and root_folder_id != "root":
        lines.append(f"root_folder_id = {root_folder_id}")
    return {
        "remoteName": sec_name,
        "configText": "\n".join(lines) + "\n",
    }
