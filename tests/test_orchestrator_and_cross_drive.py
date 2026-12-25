import datetime as dt
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import drive_api  # noqa: E402
import orchestrator  # noqa: E402
from test_cowork_and_renewal import FakeDriveWorld, MockDriveClient  # noqa: E402


class ExtendedMockDriveClient(MockDriveClient):
    """Extends MockDriveClient with list_permissions & shortcut creation for cross-account Drive mount tests."""

    def get_file(self, file_id: str):
        f = self._acc()["files"].get(file_id)
        if not f:
            raise drive_api.DriveApiError(f"not found: {file_id}", status=404)
        return dict(f)

    def list_permissions(self, file_id: str):
        perms = self._acc()["permissions"].get(file_id, {})
        return [
            {"id": pid, "type": "user", "role": info["role"], "emailAddress": info["email"]}
            for pid, info in perms.items()
        ]

    def create_shortcut(self, target_id: str, name: str, parent_id: str = "root", target_mime: str = drive_api.FOLDER_MIME):
        sid = self.world.next_id("sc")
        entry = {
            "id": sid,
            "name": name,
            "mimeType": drive_api.SHORTCUT_MIME,
            "parents": [parent_id],
            "shortcutDetails": {"targetId": target_id, "targetMimeType": target_mime},
            "trashed": False,
        }
        self._acc()["files"][sid] = entry
        return entry


class SmartRoutingAndHardwareTests(unittest.TestCase):
    def test_expiring_first_burns_expiring_cu_before_permanent_account(self):
        cfg = {
            "enabledAccounts": ["perm_rich", "expiring_soon", "already_expired"],
            "renewalWarnDays": 7,
            "accounts": [
                {"alias": "perm_rich", "enabled": True, "membershipPermanent": True},
                {"alias": "expiring_soon", "enabled": True, "membershipExpiresAt": "2026-12-28", "membershipAutoRenew": False},
                {"alias": "already_expired", "enabled": True, "membershipExpiresAt": "2026-12-20", "membershipAutoRenew": False},
            ],
        }
        live = [
            {"alias": "perm_rich", "balance": 200.0, "active": 0, "unauthenticated": False},
            {"alias": "expiring_soon", "balance": 40.0, "active": 0, "unauthenticated": False},
            {"alias": "already_expired", "balance": 50.0, "active": 0, "unauthenticated": False},
        ]
        ranked_exp = orchestrator.rank_accounts_for_compute(
            cfg, live, strategy="expiring_first", now_date=dt.date(2026, 12, 25)
        )
        self.assertEqual([a["alias"] for a in ranked_exp], ["expiring_soon", "perm_rich", "already_expired"])
        self.assertTrue(ranked_exp[0]["expiringBurnPriority"])

        ranked_bal = orchestrator.rank_accounts_for_compute(
            cfg, live, strategy="highest_balance", now_date=dt.date(2026, 12, 25)
        )
        self.assertEqual([a["alias"] for a in ranked_bal], ["perm_rich", "already_expired", "expiring_soon"])

    def test_nvidia_smi_parser_and_mismatch_detection(self):
        info = orchestrator.parse_nvidia_smi_output("NVIDIA A100-SXM4-40GB, 40960, 40100, 12\n")
        self.assertIsNotNone(info)
        self.assertEqual(info["memoryTotalGb"], 40.0)
        self.assertEqual(info["utilizationGpuPct"], 12.0)

        ok_a100, _ = orchestrator.gpu_matches_requirement(info, "A100", min_vram_gb=32)
        self.assertTrue(ok_a100)
        ok_h100, msg = orchestrator.gpu_matches_requirement(info, "H100")
        self.assertFalse(ok_h100)
        self.assertIn("不匹配", msg)


class GpuSnipeAndCrossDriveTests(unittest.TestCase):
    def test_snipe_handles_fatal_account_mismatch_autostop_and_fallback_gpu(self):
        cfg = {
            "enabledAccounts": ["dead_acc", "acc_a", "acc_b"],
            "accounts": [
                {"alias": "dead_acc", "enabled": True},
                {"alias": "acc_a", "enabled": True},
                {"alias": "acc_b", "enabled": True},
            ],
        }
        calls = []
        stopped_sessions = []

        def fake_runner(cmd, timeout):
            calls.append(cmd)
            if "usage" in cmd:
                return 0, (
                    "=== dead_acc (d@example.com) ===\nBalance: 90.0 CU\nActive: 0\n"
                    "=== acc_a (a@example.com) ===\nBalance: 80.0 CU\nActive: 0\n"
                    "=== acc_b (b@example.com) ===\nBalance: 50.0 CU\nActive: 0\n"
                ), ""
            if "start" in cmd:
                alias = cmd[cmd.index("run") + 1]
                gpu = cmd[cmd.index("--gpu") + 1]
                if alias == "dead_acc":
                    return 1, "", "Account 'dead_acc' is not logged in. Run: colabx login dead_acc"
                if alias == "acc_a" and gpu == "A100":
                    # Succeeds start, but nvidia-smi will show a silent downgrade to T4!
                    return 0, "started", ""
                if alias == "acc_b" and gpu == "A100":
                    return 1, "", "Cannot connect to GPU backend (unavailable)"
                if alias == "acc_a" and gpu == "L4":
                    return 0, "started", ""
            if "exec" in cmd and "nvidia-smi" in cmd[-1]:
                alias = cmd[cmd.index("run") + 1]
                sess = cmd[cmd.index("-s") + 1]
                if alias == "acc_a" and sess.endswith("-2"):
                    return 0, "Tesla T4, 15360, 15000, 0\n", ""
                return 0, "NVIDIA L4, 23034, 22800, 0\n", ""
            if "stop" in cmd:
                stopped_sessions.append((cmd[cmd.index("run") + 1], cmd[cmd.index("-s") + 1]))
                return 0, "stopped", ""
            return 1, "", "unexpected cmd"

        res = orchestrator.snipe_gpu(
            cfg=cfg,
            gpu_priority=["A100", "L4"],
            strategy="highest_balance",
            verify_gpu=True,
            min_vram_gb=20,
            poll_interval=1,
            max_wait_seconds=60,
            runner=fake_runner,
            sleep_fn=lambda _: None,
            now_fn=lambda: 1700000000.0,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["account"], "acc_a")
        self.assertEqual(res["accelerator"], "L4")
        self.assertEqual(res["gpuInfo"]["name"], "NVIDIA L4")
        # Mismatched T4 session on acc_a must have been auto-stopped immediately!
        self.assertEqual(len(stopped_sessions), 1)
        self.assertEqual(stopped_sessions[0][0], "acc_a")
        # dead_acc was marked fatal on attempt 1 and skipped in L4 tier
        dead_starts = [c for c in calls if "start" in c and "dead_acc" in c]
        self.assertEqual(len(dead_starts), 1)

    def test_cross_account_drive_mount_shortcut_and_rclone_modes(self):
        world = FakeDriveWorld()
        world.add_account("storage_acc", "storage@example.com", limit=2000 * 1024**3)
        world.add_account("compute_acc", "compute@example.com", limit=15 * 1024**3)
        lib_id = world.add_folder("storage_acc", "AIGC_Models")

        cfg = {
            "driveAccount": "storage_acc",
            "driveFolderName": "AIGC_Models",
            "driveFolderId": lib_id,
            "accounts": [
                {"alias": "storage_acc", "email": "storage@example.com", "enabled": True},
                {"alias": "compute_acc", "email": "compute@example.com", "enabled": True},
            ],
        }
        factory = lambda a, _c: ExtendedMockDriveClient(a, world)

        # 1) Shortcut mode (recommended native FUSE cross-account mount)
        plan1 = orchestrator.prepare_cross_account_drive(
            cfg=cfg,
            compute_alias="compute_acc",
            drive_alias="storage_acc",
            mode="shortcut",
            role="writer",
            client_factory=factory,
        )
        self.assertTrue(plan1["ok"])
        self.assertEqual(plan1["modeUsed"], "shortcut")
        self.assertTrue(plan1["mountNativeDrive"])
        self.assertTrue(plan1["shortcutReady"])
        self.assertEqual(plan1["effectiveModelDir"], "/content/drive/MyDrive/AIGC_Models")

        # Idempotent re-run does not create duplicate shortcut
        plan2 = orchestrator.prepare_cross_account_drive(
            cfg=cfg,
            compute_alias="compute_acc",
            drive_alias="storage_acc",
            mode="shortcut",
            role="writer",
            client_factory=factory,
        )
        self.assertFalse(plan2["shareResult"]["targets"][0]["shortcutCreated"])
        self.assertTrue(plan2["shareResult"]["targets"][0]["alreadyShared"])

        # 2) rclone mount mode (directly mounts another account's Drive via token)
        with tempfile.TemporaryDirectory() as td:
            os.environ["COLAB_COWORK_NO_KEYRING"] = "1"
            os.environ["COLAB_COWORK_TOKEN_DIR"] = td
            try:
                drive_api.save_account_token(
                    "storage_acc",
                    {
                        "access_token": "ya29.fake",
                        "refresh_token": "1//fake",
                        "expires_at": 4000000000,
                        "client_id": "cid.apps.googleusercontent.com",
                        "client_secret": "csec",
                    },
                    cfg,
                )
                rc_plan = orchestrator.prepare_cross_account_drive(
                    cfg=cfg,
                    compute_alias="compute_acc",
                    drive_alias="storage_acc",
                    mode="rclone",
                )
                self.assertEqual(rc_plan["modeUsed"], "rclone")
                self.assertFalse(rc_plan["mountNativeDrive"])
                self.assertEqual(rc_plan["rcloneMountPoint"], "/content/drive_storage_acc")
                self.assertIn("type = drive", rc_plan["rcloneConfigText"])
                self.assertIn(f"root_folder_id = {lib_id}", rc_plan["rcloneConfigText"])

                launcher = orchestrator.build_remote_launcher_script(
                    remote_script="/content/train.py",
                    drive_model_dir=rc_plan["effectiveModelDir"],
                    job_id="job-test-1",
                    ckpt_dir=f"{rc_plan['effectiveModelDir']}/_checkpoints/job-test-1",
                    resume_arg="--resume",
                    enable_cache=True,
                    rclone_mount_point=rc_plan["rcloneMountPoint"],
                    rclone_remote=rc_plan["rcloneRemote"],
                    rclone_conf_remote="/tmp/.cowork_rclone_s1.conf",
                )
                self.assertIn("rclone mount", launcher)
                self.assertIn("trap _cowork_cleanup EXIT", launcher)
                self.assertIn("export HF_HOME=", launcher)
                self.assertIn("COLAB_RESUME_FROM", launcher)
                self.assertIn("--resume", launcher)
            finally:
                os.environ.pop("COLAB_COWORK_TOKEN_DIR", None)


class AutoResumeRelayAndReaperTests(unittest.TestCase):
    def test_auto_resume_cross_account_relay_and_budget_guard(self):
        world = FakeDriveWorld()
        world.add_account("storage_acc", "storage@example.com", limit=2000 * 1024**3)
        world.add_account("acc1", "acc1@example.com", limit=15 * 1024**3)
        world.add_account("acc2", "acc2@example.com", limit=15 * 1024**3)
        lib_id = world.add_folder("storage_acc", "Models")
        factory = lambda a, _c: ExtendedMockDriveClient(a, world)

        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "train.py"
            script.write_text("print('training')\n", encoding="utf-8")
            out_dir = Path(td) / "outputs"
            jobs_root = Path(td) / "jobs"

            cfg = {
                "jobsDir": str(jobs_root),
                "driveAccount": "storage_acc",
                "driveFolderName": "Models",
                "driveFolderId": lib_id,
                "enabledAccounts": ["acc1", "acc2"],
                "accounts": [
                    {"alias": "storage_acc", "email": "storage@example.com", "enabled": False},
                    {"alias": "acc1", "email": "acc1@example.com", "enabled": True, "membershipExpiresAt": "2026-12-27", "membershipAutoRenew": False},
                    {"alias": "acc2", "email": "acc2@example.com", "enabled": True, "membershipPermanent": True},
                ],
            }

            balances = {"acc1": 10.0, "acc2": 100.0}
            exec_round = {"n": 0}
            uploaded_launchers = []

            def fake_runner(cmd, timeout):
                if "usage" in cmd:
                    targets = cmd[cmd.index("usage") + 1 :] or ["acc1", "acc2"]
                    lines = []
                    for a in targets:
                        if a in balances:
                            lines.append(f"=== {a} ({a}@example.com) ===\nBalance: {balances[a]:.2f} CU\nActive: 0")
                    return 0, "\n".join(lines), ""
                if "start" in cmd:
                    return 0, "started", ""
                if "upload" in cmd:
                    if cmd[-1].endswith(".sh"):
                        uploaded_launchers.append(Path(cmd[-2]).read_text(encoding="utf-8"))
                    return 0, "uploaded", ""
                if "exec" in cmd and "nvidia-smi" in cmd[-1]:
                    return 0, "NVIDIA A100-SXM4-40GB, 40960, 40000, 80\n", ""
                if "exec" in cmd and "test -f" in cmd[-1]:
                    return 1, "", ""
                if "exec" in cmd and "bash " in cmd[-1]:
                    exec_round["n"] += 1
                    alias = cmd[cmd.index("run") + 1]
                    if exec_round["n"] == 1:
                        # Relay 0 on expiring acc1 gets preempted & burns acc1 down to 0.1 CU
                        balances[alias] = 0.1
                        return 137, "step=500 saved checkpoint-500.pt", "preempted"
                    # Relay 1 on acc2 finishes cleanly!
                    balances[alias] = 94.5
                    return 0, "resumed checkpoint-500.pt -> step=1000 DONE", ""
                if "download" in cmd:
                    Path(cmd[-1]).write_text("final-artifact", encoding="utf-8")
                    return 0, "downloaded", ""
                if "stop" in cmd:
                    return 0, "stopped", ""
                return 0, "", ""

            job = orchestrator.submit_job(
                cfg=cfg,
                spec={
                    "jobId": "job-relay-demo",
                    "script": str(script),
                    "gpuPriority": ["A100"],
                    "driveAccount": "storage_acc",
                    "crossDriveMode": "shortcut",
                    "autoResume": True,
                    "maxRelays": 3,
                    "relayDelaySeconds": 0,
                    "resumeArg": "--resume",
                    "downloads": ["/content/final.txt"],
                    "outDir": str(out_dir),
                },
                sync=True,
                runner=fake_runner,
                sleep_fn=lambda _: None,
                client_factory=factory,
            )

            self.assertEqual(job["status"], "completed")
            self.assertEqual(len(job["relays"]), 2)
            # Relay 0 ran on expiring acc1, drained balance, then Relay 1 seamlessly switched to acc2!
            self.assertEqual(job["relays"][0]["account"], "acc1")
            self.assertFalse(job["relays"][0]["completed"])
            self.assertTrue(job["relays"][0]["autoStopped"])
            self.assertEqual(job["relays"][1]["account"], "acc2")
            self.assertTrue(job["relays"][1]["completed"])
            self.assertEqual(job["relays"][1]["driveMountMode"], "shortcut")
            self.assertAlmostEqual(job["cuConsumedTotal"], 9.9 + 5.5, places=2)
            self.assertEqual(len(job["downloadedFiles"]), 1)
            self.assertTrue(Path(job["downloadedFiles"][0]).is_file())
            self.assertIn("COLAB_RESUME_FROM", uploaded_launchers[1])
            self.assertIn("--resume", uploaded_launchers[1])

            logs_info = orchestrator.read_job_logs("job-relay-demo", cfg=cfg)
            self.assertIn("step=1000 DONE", logs_info["logs"])

    def test_reap_orphans_preserves_tracked_jobs_and_stops_idle_orphans(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {"jobsDir": td, "enabledAccounts": ["acc1"]}
            # Record one actively tracked job session
            orchestrator.save_job_state(
                {
                    "jobId": "job-active-1",
                    "status": "running",
                    "currentAccount": "acc1",
                    "currentSession": "sess-tracked",
                },
                cfg,
            )
            stopped = []

            def fake_runner(cmd, timeout):
                if "usage" in cmd:
                    return 0, "=== acc1 (a@example.com) ===\nBalance: 50.0 CU\nActive: 2\n", ""
                if "list" in cmd:
                    return 0, "sess-tracked  running  A100\nsess-idle-orphan  running  T4\n", ""
                if "exec" in cmd and "nvidia-smi" in cmd[-1]:
                    sess = cmd[cmd.index("-s") + 1]
                    if sess == "sess-tracked":
                        return 0, "NVIDIA A100, 40960, 10000, 95\n", ""
                    return 0, "Tesla T4, 15360, 15000, 0\n", ""
                if "stop" in cmd:
                    stopped.append(cmd[cmd.index("-s") + 1])
                    return 0, "stopped", ""
                return 0, "", ""

            dry = orchestrator.reap_orphans(cfg, dry_run=True, runner=fake_runner)
            self.assertEqual(dry["candidatesCount"], 1)
            self.assertEqual(stopped, [])

            exe = orchestrator.reap_orphans(cfg, dry_run=False, runner=fake_runner)
            self.assertEqual(exe["stoppedCount"], 1)
            self.assertEqual(stopped, ["sess-idle-orphan"])

    def test_oauth_url_and_webhook_formatters(self):
        with tempfile.TemporaryDirectory() as td:
            cred = Path(td) / "client.json"
            cred.write_text(json.dumps({"installed": {"client_id": "cid123", "client_secret": "sec456"}}), encoding="utf-8")
            url_info = drive_api.build_oauth_authorize_url("acc1", cfg={"googleOAuthClientPath": str(cred)})
            self.assertTrue(url_info["ok"])
            self.assertIn("client_id=cid123", url_info["authUrl"])
            self.assertEqual(
                drive_api._extract_oauth_code("http://127.0.0.1:8765/callback?state=xyz&code=4/ABC123"),
                "4/ABC123",
            )

        sent = []
        res = orchestrator.dispatch_webhooks(
            cfg={"webhooks": [{"name": "fs", "type": "feishu", "url": "https://example.invalid/hook"}]},
            event="job_completed",
            title="Done",
            message="All good",
            http_post_fn=lambda url, body, timeout: (sent.append((url, body)) or (200, "ok")),
        )
        self.assertTrue(res[0]["ok"])
        self.assertEqual(sent[0][1]["msg_type"], "text")


if __name__ == "__main__":
    unittest.main()
