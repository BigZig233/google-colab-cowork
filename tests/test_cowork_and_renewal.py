import base64
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import cowork  # noqa: E402
import drive_api  # noqa: E402


class FakeDriveWorld:
    """In-memory two-account Google Drive + Gmail simulation for end-to-end migration tests."""

    def __init__(self):
        self.counter = 100
        self.accounts = {}

    def add_account(self, alias: str, email: str, limit: int, usage: int = 0, gmail_messages=None):
        self.accounts[alias] = {
            "email": email,
            "limit": limit,
            "usage": usage,
            "files": {
                "root": {
                    "id": "root",
                    "name": "My Drive",
                    "mimeType": drive_api.FOLDER_MIME,
                    "parents": [],
                    "trashed": False,
                }
            },
            "blobs": {},
            "permissions": {},
            "gmail_messages": list(gmail_messages or []),
            "fail_copy_for": set(),
        }

    def next_id(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}_{self.counter}"

    def add_folder(self, alias: str, name: str, parent_id: str = "root") -> str:
        fid = self.next_id("fld")
        self.accounts[alias]["files"][fid] = {
            "id": fid,
            "name": name,
            "mimeType": drive_api.FOLDER_MIME,
            "parents": [parent_id],
            "trashed": False,
        }
        return fid

    def add_file(self, alias: str, name: str, content: bytes, parent_id: str = "root", mime: str = "application/octet-stream") -> str:
        fid = self.next_id("file")
        md5 = hashlib.md5(content).hexdigest()
        self.accounts[alias]["files"][fid] = {
            "id": fid,
            "name": name,
            "mimeType": mime,
            "size": len(content),
            "md5Checksum": md5,
            "modifiedTime": "2026-12-20T00:00:00Z",
            "parents": [parent_id],
            "trashed": False,
        }
        self.accounts[alias]["blobs"][fid] = content
        self.accounts[alias]["usage"] += len(content)
        return fid

    def find_shared_file(self, file_id: str, reader_email: str):
        for alias, acc in self.accounts.items():
            if file_id in acc["files"]:
                perms = acc["permissions"].get(file_id, {})
                for p in perms.values():
                    if p["email"].lower() == reader_email.lower():
                        return alias, acc["files"][file_id], acc["blobs"].get(file_id, b"")
        return None, None, None


class MockDriveClient(drive_api.DriveClient):
    def __init__(self, alias: str, world: FakeDriveWorld):
        super().__init__(alias=alias, cfg={})
        self.world = world

    def _acc(self):
        return self.world.accounts[self.alias]

    def has_gmail_scope(self) -> bool:
        return True

    def about(self):
        acc = self._acc()
        limit = acc["limit"]
        usage = acc["usage"]
        return {
            "alias": self.alias,
            "email": acc["email"],
            "displayName": self.alias,
            "limit": limit,
            "usage": usage,
            "usageInDrive": usage,
            "usageInDriveTrash": 0,
            "freeBytes": max(0, limit - usage),
            "isPaidStorage": limit > drive_api.FREE_DRIVE_THRESHOLD_BYTES,
            "source": "mock-drive-api-v3",
        }

    def list_files(self, folder_id="root", page_size=100, include_trashed=False, extra_query=None, max_items=None):
        acc = self._acc()
        out = []
        for f in acc["files"].values():
            if folder_id not in f.get("parents", []):
                continue
            if not include_trashed and f.get("trashed"):
                continue
            if extra_query and drive_api.FOLDER_MIME in extra_query and f["mimeType"] != drive_api.FOLDER_MIME:
                continue
            out.append(dict(f))
        if max_items is not None:
            return out[:max_items]
        return out

    def mkdir(self, name, parent_id="root"):
        fid = self.world.add_folder(self.alias, name, parent_id)
        return dict(self._acc()["files"][fid])

    def share_file(self, file_id, target_email, role="reader"):
        acc = self._acc()
        pid = self.world.next_id("perm")
        acc["permissions"].setdefault(file_id, {})[pid] = {"email": target_email, "role": role}
        return pid

    def delete_permission(self, file_id, permission_id):
        self._acc()["permissions"].get(file_id, {}).pop(permission_id, None)

    def copy_file(self, file_id, name, parent_id):
        if file_id in self._acc()["fail_copy_for"]:
            raise drive_api.DriveApiError("Simulated server-side copy restriction", status=403)
        my_email = self._acc()["email"]
        _, src_meta, blob = self.world.find_shared_file(file_id, my_email)
        if src_meta is None:
            raise drive_api.DriveApiError(f"No read permission on {file_id}", status=404)
        new_id = self.world.add_file(self.alias, name, blob, parent_id=parent_id, mime=src_meta["mimeType"])
        return dict(self._acc()["files"][new_id])

    def download_file(self, file_id, local_path, chunk_size=4 * 1024 * 1024):
        blob = self._acc()["blobs"][file_id]
        Path(local_path).write_bytes(blob)
        return Path(local_path)

    def upload_file(self, local_path, parent_id="root", chunk_size=8 * 1024 * 1024):
        p = Path(local_path)
        new_id = self.world.add_file(self.alias, p.name, p.read_bytes(), parent_id=parent_id)
        return dict(self._acc()["files"][new_id])

    def trash_file(self, file_id):
        self._acc()["files"][file_id]["trashed"] = True
        return {"id": file_id, "trashed": True}

    def delete_file(self, file_id):
        meta = self._acc()["files"].pop(file_id)
        self._acc()["usage"] = max(0, self._acc()["usage"] - int(meta.get("size") or 0))

    def gmail_list_messages(self, query, max_results=15):
        return [{"id": m["id"]} for m in self._acc()["gmail_messages"][:max_results]]

    def gmail_get_message(self, message_id):
        for m in self._acc()["gmail_messages"]:
            if m["id"] == message_id:
                return m
        raise drive_api.DriveApiError("message not found", status=404)


def make_gmail_msg(msg_id: str, subject: str, body: str, internal_ms: int) -> dict:
    b64 = base64.urlsafe_b64encode(body.encode("utf-8")).decode("ascii").rstrip("=")
    return {
        "id": msg_id,
        "internalDate": str(internal_ms),
        "payload": {
            "headers": [
                {"name": "Subject", "value": subject},
                {"name": "From", "value": "googleone-noreply@google.com"},
                {"name": "Date", "value": "Fri, 25 Dec 2026 10:00:00 +0000"},
            ],
            "mimeType": "text/plain",
            "body": {"data": b64},
        },
    }


class MembershipParsingTests(unittest.TestCase):
    def test_parse_english_cancellation_and_renewal_emails(self):
        res = drive_api.parse_membership_expiry_from_text(
            "Your Google One 2 TB membership has been cancelled",
            "You will retain your Google One 2 TB benefits until Jan 2, 2027. Your plan will not renew.",
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["expiresAt"], "2027-01-02")
        self.assertEqual(res["plan"], "Google One (2 TB)")
        self.assertFalse(res["autoRenew"])

        res2 = drive_api.parse_membership_expiry_from_text(
            "Google AI Pro subscription receipt",
            "Your subscription renews automatically on 2027-08-15.",
        )
        self.assertIsNotNone(res2)
        self.assertEqual(res2["expiresAt"], "2027-08-15")
        self.assertEqual(res2["plan"], "Google AI Pro")
        self.assertTrue(res2["autoRenew"])

    def test_parse_chinese_expiry_email(self):
        res = drive_api.parse_membership_expiry_from_text(
            "Google One 会员到期提醒",
            "您的 Google One 2TB 会员已取消自动续订，有效期至 2026年12月29日，到期后存储空间将恢复为 15 GB。",
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["expiresAt"], "2026-12-29")
        self.assertFalse(res["autoRenew"])
        self.assertIn("Google One", res["plan"])


class DriveRenewalAndMigrationTests(unittest.TestCase):
    def _build_world_and_cfg(self):
        world = FakeDriveWorld()
        gmail_expiring = [
            make_gmail_msg(
                "m1",
                "Google One 2 TB membership cancelled",
                "Your Google One 2 TB plan ends on 2026-12-28. You will not be charged again.",
                internal_ms=1798100000000,
            )
        ]
        world.add_account("acc_old", "old@example.com", limit=2 * 1024**4, gmail_messages=gmail_expiring)
        world.add_account("acc_small", "small@example.com", limit=1024, usage=900)
        world.add_account("acc_new", "new@example.com", limit=2 * 1024**4, usage=0)

        model_root = world.add_folder("acc_old", "AIGC_Models", "root")
        loras = world.add_folder("acc_old", "loras", model_root)
        world.add_file("acc_old", "style_v1.safetensors", b"A" * 4096, parent_id=loras)
        world.add_file("acc_old", "readme.txt", b"model notes", parent_id=model_root, mime="text/plain")

        cfg = {
            "driveAccount": "acc_old",
            "driveFolderId": model_root,
            "driveFolderName": "AIGC_Models",
            "accounts": [
                {"alias": "acc_old", "enabled": True, "driveFolderId": model_root},
                {"alias": "acc_small", "enabled": True, "membershipExpiresAt": "2027-12-31"},
                {"alias": "acc_new", "enabled": True, "membershipExpiresAt": "2027-11-30"},
            ],
        }
        factory = lambda alias, _c: MockDriveClient(alias, world)
        return world, cfg, factory, model_root

    def test_renewal_check_discovers_gmail_expiry_and_picks_target_with_space(self):
        _, cfg, factory, _ = self._build_world_and_cfg()
        report = drive_api.check_drive_renewal(
            cfg,
            warn_days=7,
            refresh_gmail=True,
            client_factory=factory,
            now_date=dt.date(2026, 12, 25),
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["expiringCount"], 1)
        self.assertEqual(report["healthyTargetCount"], 2)
        rec = report["recommendations"][0]
        self.assertEqual(rec["sourceAccount"], "acc_old")
        self.assertEqual(rec["sourceStatus"], "expiring_soon")
        self.assertEqual(rec["sourceExpiresAt"], "2026-12-28")
        self.assertEqual(rec["sourceDaysRemaining"], 3)
        # acc_small has longer validity (2027-12-31) but only 124 bytes free; must pick acc_new!
        self.assertEqual(rec["recommendedTarget"], "acc_new")
        self.assertTrue(rec["canMigrate"])

    def test_dry_run_then_execute_server_side_move_and_resume(self):
        world, cfg, factory, _ = self._build_world_and_cfg()
        today = dt.date(2026, 12, 25)

        plan = drive_api.migrate_drive_storage(
            cfg,
            mode="move",
            warn_days=7,
            dry_run=True,
            refresh_gmail=True,
            client_factory=factory,
            now_date=today,
        )
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["dryRun"])
        self.assertEqual(plan["sourceAccount"], "acc_old")
        self.assertEqual(plan["targetAccount"], "acc_new")
        self.assertEqual(plan["fileCount"], 2)
        self.assertEqual(plan["totalBytes"], 4096 + len(b"model notes"))
        # Nothing mutated during dry_run
        self.assertEqual(len(world.accounts["acc_new"]["files"]), 1)

        # Execute actual move
        res = drive_api.migrate_drive_storage(
            cfg,
            mode="move",
            warn_days=7,
            dry_run=False,
            refresh_gmail=True,
            client_factory=factory,
            now_date=today,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["transferredCount"], 2)
        self.assertEqual(res["failedCount"], 0)
        self.assertEqual(res["cleanedSourceFiles"], 2)
        # Temporary share permissions must be revoked
        for perms in world.accounts["acc_old"]["permissions"].values():
            self.assertEqual(len(perms), 0)
        # Verify files exist in acc_new with exact contents
        new_blobs = set(world.accounts["acc_new"]["blobs"].values())
        self.assertIn(b"A" * 4096, new_blobs)
        self.assertIn(b"model notes", new_blobs)
        # Verify source files were trashed (not permanently deleted)
        src_files = [f for f in world.accounts["acc_old"]["files"].values() if f["mimeType"] != drive_api.FOLDER_MIME]
        self.assertTrue(all(f["trashed"] for f in src_files))

    def test_fallback_download_upload_when_copy_fails(self):
        world, cfg, factory, _ = self._build_world_and_cfg()
        # Force copy_file failure for all source files on target
        src_file_ids = [fid for fid, meta in world.accounts["acc_old"]["files"].items() if meta["mimeType"] != drive_api.FOLDER_MIME]
        world.accounts["acc_new"]["fail_copy_for"].update(src_file_ids)

        res = drive_api.migrate_drive_storage(
            cfg,
            source_account="acc_old",
            target_account="acc_new",
            mode="copy",
            dry_run=False,
            refresh_gmail=True,
            client_factory=factory,
            now_date=dt.date(2026, 12, 25),
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["transferredCount"], 2)
        self.assertTrue(all(t["method"] == "download-upload-fallback" for t in res["transferred"]))
        self.assertEqual(res["cleanedSourceFiles"], 0)

    def test_refuses_migrating_to_expiring_target_or_insufficient_quota(self):
        world, cfg, factory, _ = self._build_world_and_cfg()
        cfg["accounts"][2]["membershipExpiresAt"] = "2026-12-27"
        with self.assertRaises(drive_api.DriveApiError) as ctx:
            drive_api.migrate_drive_storage(
                cfg,
                source_account="acc_old",
                target_account="acc_new",
                dry_run=True,
                refresh_gmail=True,
                client_factory=factory,
                now_date=dt.date(2026, 12, 25),
            )
        self.assertIn("拒绝向即将过期账号迁移", str(ctx.exception))

        # Insufficient free space on acc_small
        with self.assertRaises(drive_api.DriveApiError) as ctx2:
            drive_api.migrate_drive_storage(
                cfg,
                source_account="acc_old",
                target_account="acc_small",
                dry_run=True,
                refresh_gmail=True,
                client_factory=factory,
                now_date=dt.date(2026, 12, 25),
            )
        self.assertIn("剩余空间不足", str(ctx2.exception))


class CoworkCliTests(unittest.TestCase):
    def test_config_membership_and_local_list_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_file = tmp_path / "runtime-config.json"
            out_dir = tmp_path / "outputs"
            out_dir.mkdir()
            # Create 10 images + 1 video + 1 document to test category floor
            for i in range(10):
                (out_dir / f"img_{i}.png").write_bytes(b"png")
            (out_dir / "render.mp4").write_bytes(b"mp4")
            (out_dir / "notes.md").write_text("# report\n", encoding="utf-8")

            env = os.environ.copy()
            env["COLAB_COWORK_CONFIG"] = str(cfg_file)
            env["COLAB_COWORK_NO_KEYRING"] = "1"
            env["COLAB_COWORK_TOKEN_DIR"] = str(tmp_path / "tokens")

            def run_cli(*args):
                proc = subprocess.run(
                    [sys.executable, "-B", str(TOOLS / "cowork.py"), *args],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    env=env,
                    check=False,
                )
                return proc.returncode, json.loads(proc.stdout)

            rc, data = run_cli(
                "config-set",
                "--patch-json",
                json.dumps({"localRoots": [str(out_dir)], "googleClientSecret": "SHOULD_NOT_SAVE", "orcaCommand": "orca"}),
                "--json",
            )
            self.assertEqual(rc, 0)
            self.assertNotIn("googleClientSecret", data["config"])
            self.assertNotIn("orcaCommand", data["config"])

            rc, m1 = run_cli(
                "account-set-membership",
                "--account", "acc1",
                "--expires-at", "2026-12-27",
                "--plan", "Google One 2TB",
                "--email", "acc1@example.com",
                "--json",
            )
            self.assertEqual(rc, 0)
            self.assertEqual(m1["account"]["membershipExpiresAt"], "2026-12-27")

            rc, m2 = run_cli(
                "account-set-membership",
                "--account", "acc2",
                "--expires-at", "2028-01-01",
                "--email", "acc2@example.com",
                "--json",
            )
            self.assertEqual(rc, 0)

            rc, ren = run_cli("drive-renewal-check", "--warn-days", "7", "--json")
            self.assertEqual(rc, 0)
            self.assertEqual(ren["expiringCount"], 1)
            self.assertEqual(ren["recommendations"][0]["recommendedTarget"], "acc2")

            rc, loc = run_cli("local-list", "--limit", "5", "--json")
            self.assertEqual(rc, 0)
            kinds = {e["kind"] for e in loc["entries"]}
            self.assertIn("video", kinds)
            self.assertIn("document", kinds)
            self.assertIn("image", kinds)


if __name__ == "__main__":
    unittest.main()
