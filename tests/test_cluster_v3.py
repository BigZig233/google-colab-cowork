import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import cluster_hub
import cluster_manager
import cluster_worker


class LiveHubTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.token = "test-secret-hub-token-v3"
        os.environ["COLAB_HUB_QUIET"] = "1"
        self.server = cluster_hub.create_hub_server(
            host="127.0.0.1",
            port=0,
            data_dir=self.tmp_path / "hub-data",
            auth_token=self.token,
            heartbeat_timeout_s=1.0,
            relay_max_ram_gb=0.25,
        )
        self.port = self.server.server_address[1]
        self.hub_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = cluster_worker.HubWorkerClient(self.hub_url, token=self.token)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()


class LlmPlannerTests(unittest.TestCase):
    def test_7b_qlora_vs_700b_pipeline_heterogeneous_plan(self):
        # 1. 7B QLoRA fits single A100-40GB -> diloco_lora
        plan_7b = cluster_hub.estimate_llm_cluster_plan(
            params_b=7.0,
            method="qlora",
            workers=[
                {"worker_id": "w1", "gpu_name": "A100-40GB", "vram_gb": 40},
                {"worker_id": "w2", "gpu_name": "A100-40GB", "vram_gb": 40},
            ],
        )
        self.assertEqual(plan_7b["recommendedMode"], "diloco_lora")
        self.assertTrue(plan_7b["fitsSingleGpu"])
        self.assertTrue(plan_7b["feasibleWithCurrentWorkers"])

        # 2. 700B QLoRA across 10 heterogeneous Colab GPUs (6x A100-80GB + 4x A100-40GB) -> pipeline_shard
        workers_700b = (
            [{"worker_id": f"a80-{i}", "gpu_name": "A100-80GB", "vram_gb": 80} for i in range(6)]
            + [{"worker_id": f"a40-{i}", "gpu_name": "A100-40GB", "vram_gb": 40} for i in range(4)]
        )
        plan_700b = cluster_hub.estimate_llm_cluster_plan(
            params_b=700.0,
            method="qlora",
            quantization="nf4",
            workers=workers_700b,
            hub_ram_gb=200.0,
        )
        self.assertEqual(plan_700b["recommendedMode"], "pipeline_shard")
        self.assertFalse(plan_700b["fitsSingleGpu"])
        self.assertTrue(plan_700b["feasibleWithCurrentWorkers"])
        stages = plan_700b["stages"]
        self.assertEqual(len(stages), 10)
        self.assertEqual(stages[0]["start_layer"], 0)
        self.assertTrue(stages[0]["has_embedding"])
        self.assertEqual(stages[-1]["end_layer"], 126)
        self.assertTrue(stages[-1]["has_lm_head"])
        # Contiguous non-overlapping partition covering all 126 layers
        for i in range(len(stages) - 1):
            self.assertEqual(stages[i]["end_layer"], stages[i + 1]["start_layer"])
        # Larger GPUs get more layers than smaller GPUs
        self.assertGreater(stages[1]["num_layers"], stages[-2]["num_layers"])

        # 3. 700B with only 2x A100-40GB -> honestly flags infeasible with shortfall warning
        plan_small = cluster_hub.estimate_llm_cluster_plan(
            params_b=700.0,
            method="qlora",
            workers=[{"worker_id": "w1", "vram_gb": 40}, {"worker_id": "w2", "vram_gb": 40}],
        )
        self.assertFalse(plan_small["feasibleWithCurrentWorkers"])
        self.assertTrue(any("缺口" in w for w in plan_small["warnings"]))


class DiLoCoAndPipelineHubTests(LiveHubTestBase):
    def test_auth_enforcement_and_artifact_range_download(self):
        unauth = cluster_worker.HubWorkerClient(self.hub_url, token="wrong-token")
        resp = unauth.request_json("GET", "/api/v1/summary")
        self.assertFalse(resp.get("ok"))
        self.assertEqual(resp.get("httpStatus"), 401)

        src = self.tmp_path / "weights.bin"
        payload = b"0123456789abcdefghijklmnopqrstuvwxyz"
        src.write_bytes(payload)
        up = self.client.upload_artifact("models/test/weights.bin", src)
        self.assertTrue(up["ok"])
        self.assertEqual(up["sizeBytes"], len(payload))

        # Test HTTP Range partial download
        code, part, hdrs = self.client.request_bytes(
            "GET", "/api/v1/artifacts/models/test/weights.bin", headers={"Range": "bytes=10-19"}
        )
        self.assertEqual(code, 206)
        self.assertEqual(part, b"abcdefghij")

    def test_diloco_nesterov_aggregation_int8_and_worker_loop(self):
        run = self.client.request_json(
            "POST",
            "/api/v1/diloco/runs",
            {
                "run_id": "diloco-lora-1",
                "mode": "diloco_lora",
                "quorum": 2,
                "outer_lr": 0.5,
                "outer_momentum": 0.9,
                "nesterov": True,
                "compression": "int8_quant",
                "shards": ["lora_adapter"],
            },
        )
        self.assertTrue(run["ok"])
        init_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        code, _, _ = self.client.request_bytes("PUT", "/api/v1/diloco/runs/diloco-lora-1/global/lora_adapter", data=init_bytes)
        self.assertEqual(code, 200)

        # Write a tiny inner-step script that subtracts 0.2 from each parameter (pseudo_grad = +0.2)
        inner_script = self.tmp_path / "inner_step.py"
        inner_script.write_text(
            "import os, struct\n"
            "from pathlib import Path\n"
            "g = Path(os.environ['COWORK_DILOCO_GLOBAL_DIR']) / 'lora_adapter.f32'\n"
            "l = Path(os.environ['COWORK_DILOCO_LOCAL_DIR']) / 'lora_adapter.f32'\n"
            "vals = struct.unpack('<4f', g.read_bytes())\n"
            "new_vals = [v - 0.2 for v in vals]\n"
            "l.write_bytes(struct.pack('<4f', *new_vals))\n"
            "print('__COWORK_METRIC__ {\"loss\": 0.42}')\n",
            encoding="utf-8",
        )

        hb1 = cluster_worker.HeartbeatLoop(self.client, "dw-1", interval_s=60)
        hb2 = cluster_worker.HeartbeatLoop(self.client, "dw-2", interval_s=60)
        r1 = cluster_worker.run_diloco_worker(self.client, hb1, run_id="diloco-lora-1", worker_id="dw-1", script_path=str(inner_script), max_rounds=1)
        r2 = cluster_worker.run_diloco_worker(self.client, hb2, run_id="diloco-lora-1", worker_id="dw-2", script_path=str(inner_script), max_rounds=1)
        self.assertTrue(r1["ok"] and r2["ok"])

        status = self.client.request_json("GET", "/api/v1/diloco/runs/diloco-lora-1")
        self.assertEqual(status["roundId"], 1)
        self.assertEqual(status["recentRounds"][-1]["avgLoss"], 0.42)

        # Download updated global weights: theta_new = theta - lr * (g + mu * g) = theta - 0.5 * (0.2 + 0.18) = theta - 0.19
        code, raw, hdrs = self.client.request_bytes("GET", "/api/v1/diloco/runs/diloco-lora-1/global/lora_adapter")
        self.assertEqual(code, 200)
        updated = struct.unpack("<4f", raw)
        for init_v, new_v in zip((1.0, 2.0, 3.0, 4.0), updated):
            self.assertAlmostEqual(new_v, init_v - 0.19, places=2)

    def test_700b_pipeline_relay_and_preemption_stage_hotswap(self):
        for i in range(3):
            self.client.request_json(
                "POST",
                "/api/v1/workers/register",
                {"worker_id": f"pp-w{i}", "role": "pipeline_stage", "gpu_name": "A100-80GB", "vram_gb": 80.0},
            )
        prun = self.client.request_json(
            "POST",
            "/api/v1/pipeline/runs",
            {"run_id": "llm-700b-pp", "params_b": 700.0, "method": "qlora", "num_layers": 126, "micro_batches": 4},
        )
        self.assertTrue(prun["ok"])
        self.assertEqual(len(prun["stages"]), 3)

        # Test concurrent long-poll activation relay (Stage 0 -> Stage 1)
        received = {}
        def stage1_pull():
            received["res"] = self.client.get_relay("llm-700b-pp", "fwd/step1/mb0/s0_to_s1", wait_s=5.0, consume=True)

        t = threading.Thread(target=stage1_pull)
        t.start()
        time.sleep(0.15)
        self.client.put_relay("llm-700b-pp", "fwd/step1/mb0/s0_to_s1", b"ACT_TENSOR_BYTES", meta={"dtype": "int8_quant", "shape": "1x2048x16384"})
        t.join(timeout=5.0)
        self.assertIsNotNone(received.get("res"))
        data, hdrs = received["res"]
        self.assertEqual(data, b"ACT_TENSOR_BYTES")
        self.assertEqual(hdrs.get("x-meta-shape"), "1x2048x16384")

        # Stage 1 saves checkpoint
        self.client.request_json(
            "POST",
            "/api/v1/pipeline/runs/llm-700b-pp/step",
            {"step": 5, "stage_id": 1, "checkpoint_artifact_key": "pp/llm-700b-pp/stage1_step5.pt", "loss": 1.85},
        )

        # Simulate Stage 1 worker preemption (heartbeat expires > 1.0s)
        time.sleep(1.15)
        # Keep w0 and w2 alive while w1 is lost
        self.client.request_json("POST", "/api/v1/workers/heartbeat", {"worker_id": "pp-w0"})
        self.client.request_json("POST", "/api/v1/workers/heartbeat", {"worker_id": "pp-w2"})
        # Replacement Colab GPU registers and claims the orphaned Stage 1
        self.client.request_json(
            "POST",
            "/api/v1/workers/register",
            {"worker_id": "pp-w1-replacement", "role": "pipeline_stage", "gpu_name": "H100-80GB", "vram_gb": 80.0},
        )
        claimed = self.client.request_json(
            "POST",
            "/api/v1/pipeline/runs/llm-700b-pp/claim_stage",
            {"worker_id": "pp-w1-replacement"},
        )
        self.assertTrue(claimed["ok"])
        self.assertEqual(claimed["stage"]["stage_id"], 1)
        self.assertEqual(claimed["stage"]["checkpoint_artifact_key"], "pp/llm-700b-pp/stage1_step5.pt")
        self.assertEqual(claimed["upstreamStageId"], 0)
        self.assertEqual(claimed["downstreamStageId"], 2)

class SweepAndDualModeRlTests(LiveHubTestBase):
    def test_sweep_tpe_asha_live_pruning_and_worker_execution(self):
        sw = self.client.request_json(
            "POST",
            "/api/v1/sweeps",
            {
                "sweep_id": "sw-lora-lr",
                "strategy": "tpe",
                "metric_name": "val_loss",
                "goal": "minimize",
                "max_trials": 6,
                "startup_trials": 3,
                "search_space": {
                    "lr": {"type": "log_uniform", "low": 1e-5, "high": 1e-2},
                    "rank": [8, 16, 32],
                },
                "asha": {"enabled": True, "min_rung": 10, "reduction_factor": 2, "min_trials_at_rung": 3},
            },
        )
        self.assertTrue(sw["ok"])

        # Seed 3 completed trials directly at step 10 with good losses (0.5, 0.6, 0.7)
        for loss in (0.5, 0.6, 0.7):
            c = self.client.request_json("POST", "/api/v1/sweeps/sw-lora-lr/claim", {"worker_id": "seed-w"})
            self.assertTrue(c["hasTrial"])
            rep = self.client.request_json(
                "POST", f"/api/v1/sweeps/sw-lora-lr/trials/{c['trialId']}/report", {"step": 10, "metric": loss}
            )
            self.client.request_json(
                "POST", f"/api/v1/sweeps/sw-lora-lr/trials/{c['trialId']}/complete", {"status": "completed", "metric": loss}
            )

        # Now run real sweep worker with a script that reports a terrible loss (5.0) at step 10 -> should be pruned!
        bad_script = self.tmp_path / "sweep_trial.py"
        bad_script.write_text(
            "import json, os, sys, time\n"
            "params = json.loads(os.environ['COWORK_TRIAL_PARAMS_JSON'])\n"
            "print('__COWORK_METRIC__ ' + json.dumps({'step': 10, 'val_loss': 5.0}), flush=True)\n"
            "time.sleep(2.0)\n"
            "print('__COWORK_METRIC__ ' + json.dumps({'step': 20, 'val_loss': 4.8}), flush=True)\n",
            encoding="utf-8",
        )
        hb = cluster_worker.HeartbeatLoop(self.client, "sw-worker", interval_s=60)
        res = cluster_worker.run_sweep_worker(
            self.client, hb, sweep_id="sw-lora-lr", worker_id="sw-worker", script_path=str(bad_script), max_trials=1
        )
        self.assertEqual(res["pruned"], 1)
        status = self.client.request_json("GET", "/api/v1/sweeps/sw-lora-lr")
        self.assertEqual(status["counts"]["pruned"], 1)
        self.assertEqual(status["counts"]["completed"], 3)
        self.assertEqual(status["bestTrial"]["metric"], 0.5)

    def test_dual_mode_rl_llm_grpo_and_sim_rl_replay(self):
        # 1. LLM RL (GRPO) end-to-end with verifiable math reward & group advantage + learner policy bump
        rl = self.client.request_json(
            "POST",
            "/api/v1/rl/runs",
            {
                "run_id": "llm-grpo-math",
                "mode": "llm_rl",
                "algorithm": "grpo",
                "group_size": 4,
                "max_policy_lag": 1,
                "reward_spec": {"type": "numeric"},
                "prompts": [
                    {"prompt": "What is 6 * 7?", "answer": "42"},
                    {"prompt": "What is 10 + 5?", "answer": "15"},
                ],
            },
        )
        self.assertTrue(rl["ok"])
        self.assertEqual(rl["tasks"]["pending"], 2)

        rollout_script = self.tmp_path / "llm_rollout.py"
        rollout_script.write_text(
            "import json, os\n"
            "from pathlib import Path\n"
            "tasks = json.loads(Path(os.environ['COWORK_RL_TASKS_FILE']).read_text('utf-8'))['tasks']\n"
            "trajs = []\n"
            "for t in tasks:\n"
            "    ans = t['answer']\n"
            "    trajs.append({\n"
            "        'prompt': t['prompt'],\n"
            "        'answer': ans,\n"
            "        'completions': [f'Step by step \\\\boxed{{{ans}}}', 'wrong \\\\boxed{999}', f'Ans \\\\boxed{{{ans}}}', 'bad \\\\boxed{0}']\n"
            "    })\n"
            "Path(os.environ['COWORK_RL_OUTPUT_FILE']).write_text(json.dumps({'trajectories': trajs}), 'utf-8')\n",
            encoding="utf-8",
        )
        learner_script = self.tmp_path / "llm_learner.py"
        learner_script.write_text(
            "import json, os\n"
            "from pathlib import Path\n"
            "batch = json.loads(Path(os.environ['COWORK_RL_BATCH_FILE']).read_text('utf-8'))\n"
            "t0 = batch['batch'][0]['trajectories'][0]\n"
            "assert t0['rewards'] == [1.0, 0.0, 1.0, 0.0], t0\n"
            "assert abs(sum(t0['advantages'])) < 1e-4, t0['advantages']\n"
            "Path(os.environ['COWORK_RL_NEW_POLICY_FILE']).write_bytes(b'NEW_LORA_POLICY_V1')\n"
            "Path(os.environ['COWORK_RL_TRAIN_META_FILE']).write_text(json.dumps({'loss': 0.31, 'kl': 0.02, 'mean_reward': 0.5}), 'utf-8')\n",
            encoding="utf-8",
        )

        hb_r = cluster_worker.HeartbeatLoop(self.client, "rl-actor-1", interval_s=60)
        hb_l = cluster_worker.HeartbeatLoop(self.client, "rl-learner-1", interval_s=60)
        r_out = cluster_worker.run_rl_rollout_worker(
            self.client, hb_r, run_id="llm-grpo-math", worker_id="rl-actor-1", script_path=str(rollout_script), batch_size=2, max_iters=1
        )
        self.assertEqual(r_out["iterations"], 1)

        l_out = cluster_worker.run_rl_learner_worker(
            self.client, hb_l, run_id="llm-grpo-math", worker_id="rl-learner-1", script_path=str(learner_script), batch_size=4, max_updates=1
        )
        self.assertEqual(l_out["updates"], 1)

        st = self.client.request_json("GET", "/api/v1/rl/runs/llm-grpo-math")
        self.assertEqual(st["policyVersion"], 1)
        self.assertEqual(st["policyArtifactKey"], "rl/llm-grpo-math/policy_v1.bin")
        self.assertAlmostEqual(st["metrics"]["rollingMeanReward"], 0.5, places=4)

        # Bump policy again to v2 -> pushing v0 rollout exceeds max_policy_lag=1 and gets stale-dropped!
        self.client.request_json("POST", "/api/v1/rl/runs/llm-grpo-math/policy/publish", {"loss": 0.25})
        stale = self.client.request_json(
            "POST",
            "/api/v1/rl/runs/llm-grpo-math/trajectories",
            {"worker_id": "slow-actor", "policy_version": 0, "trajectories": [{"prompt": "p", "completions": ["1"], "rewards": [1.0]}]},
        )
        self.assertTrue(stale["staleDropped"])

        # 2. Simulation RL (SAC off-policy) with non-consuming replay sampling
        sim = self.client.request_json(
            "POST",
            "/api/v1/rl/runs",
            {"run_id": "sim-mujoco-sac", "mode": "sim_rl", "algorithm": "sac", "env_name": "HalfCheetah-v5"},
        )
        self.assertTrue(sim["ok"])
        for ep in range(3):
            self.client.request_json(
                "POST",
                "/api/v1/rl/runs/sim-mujoco-sac/trajectories",
                {
                    "worker_id": "cpu-sim-server",
                    "policy_version": 0,
                    "trajectories": [{"episode_return": 120.0 + ep * 10, "steps": 1000}],
                },
            )
        b1 = self.client.request_json("POST", "/api/v1/rl/runs/sim-mujoco-sac/batches/sample", {"batch_size": 2})
        b2 = self.client.request_json("POST", "/api/v1/rl/runs/sim-mujoco-sac/batches/sample", {"batch_size": 2})
        self.assertEqual(b1["consumed"], False)
        self.assertEqual(b1["count"], 2)
        self.assertEqual(b2["count"], 2)


class ClusterOrchestrationAndDeployTests(LiveHubTestBase):
    def test_deploy_bundle_cluster_up_autoheal_and_down(self):
        prev_cdir = os.environ.get("COLAB_COWORK_CLUSTERS_DIR")
        os.environ["COLAB_COWORK_CLUSTERS_DIR"] = str(self.tmp_path / "clusters")
        try:
            # 1. Generate Hub deployment bundle
            bundle = cluster_manager.generate_hub_deploy_bundle(
                self.tmp_path / "deploy-out",
                public_host="1.2.3.4",
                port=8765,
                relay_max_ram_gb=64,
                enable_tls_domain="hub.example.com",
            )
            self.assertTrue(bundle["ok"])
            self.assertEqual(len(bundle["files"]), 6)
            self.assertTrue((self.tmp_path / "deploy-out" / "Caddyfile").is_file())
            self.assertIn("--relay-max-ram-gb 64", (self.tmp_path / "deploy-out" / "hub-start.sh").read_text("utf-8"))

            # 2. Provision a 2-worker cluster across 3 accounts (mocked colabx)
            cfg = {
                "colabxPath": "colabx.py",
                "hubUrl": self.hub_url,
                "hubToken": self.token,
                "accounts": [
                    {"alias": "acc_a", "enabled": True},
                    {"alias": "acc_b", "enabled": True},
                    {"alias": "acc_c", "enabled": True},
                ],
                "enabledAccounts": ["acc_a", "acc_b", "acc_c"],
            }
            stopped_accounts = []

            def fake_runner(cmd, timeout=120):
                s = " ".join(cmd)
                if " usage " in f" {s} " or cmd[-1] == "usage":
                    return (
                        0,
                        "=== acc_a (a@test.io) ===\nBalance: 90.0\nActive assignments: 0\n=== acc_b (b@test.io) ===\nBalance: 80.0\nActive assignments: 0\n=== acc_c (c@test.io) ===\nBalance: 70.0\nActive assignments: 0\n",
                        "",
                    )
                if "nvidia-smi" in s:
                    return 0, "NVIDIA A100-SXM4-40GB, 40960, 0", ""
                if " stop" in s:
                    for a in ("acc_a", "acc_b", "acc_c"):
                        if a in cmd:
                            stopped_accounts.append(a)
                    return 0, "stopped", ""
                if " start " in f" {s} " or " upload " in f" {s} " or " exec " in f" {s} ":
                    return 0, "WORKER_STARTED pid=1234", ""
                return 0, "ok", ""

            up = cluster_manager.cluster_up(
                cfg,
                name="test-pool",
                roles=[{"role": "sweep", "run_id": "sw-1", "count": 2, "gpu_priority": ["A100", "L4"], "command": "echo hi"}],
                runner=fake_runner,
            )
            self.assertTrue(up["ok"])
            cid = up["cluster"]["clusterId"]
            workers = up["cluster"]["workers"]
            self.assertEqual(len(workers), 2)
            self.assertEqual({w["account"] for w in workers}, {"acc_a", "acc_b"})

            # Register both workers on live Hub, then let worker 0 expire (preempted!)
            for w in workers:
                self.client.request_json(
                    "POST",
                    "/api/v1/workers/register",
                    {"worker_id": w["workerId"], "account": w["account"], "role": "sweep", "run_id": "sw-1", "gpu_name": "A100", "vram_gb": 40},
                )
            time.sleep(1.15)
            # Only worker 1 heartbeats -> worker 0 becomes 'lost'
            self.client.request_json("POST", "/api/v1/workers/heartbeat", {"worker_id": workers[1]["workerId"]})

            st = cluster_manager.cluster_status(cfg, cid)
            self.assertEqual(st["roleHealth"][0]["onlineOnHub"], 1)
            self.assertEqual(st["roleHealth"][0]["needsAutoHeal"], 1)

            # Auto-heal replaces lost worker on acc_c!
            healed = cluster_manager.cluster_scale_or_heal(cfg, cid, action="autoheal", runner=fake_runner)
            self.assertTrue(healed["ok"])
            events = [a["event"] for a in healed["actionsTaken"]]
            self.assertIn("reaped_lost_worker", events)
            self.assertIn("provisioned_replacement", events)
            replacement = [a["worker"] for a in healed["actionsTaken"] if a["event"] == "provisioned_replacement"][0]
            self.assertEqual(replacement["account"], "acc_c")

            # Clean cluster teardown stops remaining active Colab sessions
            down = cluster_manager.cluster_scale_or_heal(cfg, cid, action="down", runner=fake_runner)
            self.assertTrue(down["ok"])
            self.assertIn("acc_b", stopped_accounts)
            self.assertIn("acc_c", stopped_accounts)
        finally:
            if prev_cdir is None:
                os.environ.pop("COLAB_COWORK_CLUSTERS_DIR", None)
            else:
                os.environ["COLAB_COWORK_CLUSTERS_DIR"] = prev_cdir


if __name__ == "__main__":
    unittest.main()