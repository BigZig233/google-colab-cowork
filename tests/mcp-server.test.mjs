import assert from "node:assert/strict"
import { spawn } from "node:child_process"
import { mkdtemp, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import test from "node:test"
import { fileURLToPath } from "node:url"
import { handleRpcMessage, TOOLS } from "../tools/mcp-server.mjs"

const MCP_SERVER_PATH = fileURLToPath(new URL("../tools/mcp-server.mjs", import.meta.url))

test("MCP server exposes all 25 universal tools with zero Orca branding", async () => {
  const initResp = await handleRpcMessage({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} })
  assert.equal(initResp.result.serverInfo.name, "colab-cowork")
  assert.equal(initResp.result.serverInfo.version, "2.1.0")

  const pingResp = await handleRpcMessage({ jsonrpc: "2.0", id: 2, method: "ping", params: {} })
  assert.deepEqual(pingResp.result, {})

  const listResp = await handleRpcMessage({ jsonrpc: "2.0", id: 3, method: "tools/list", params: {} })
  const names = listResp.result.tools.map(t => t.name)
  assert.equal(names.length, 25)
  for (const expected of [
    "cowork_doctor",
    "cowork_config_get",
    "cowork_config_update",
    "cowork_account_set_membership",
    "cowork_colab_usage",
    "cowork_colab_run",
    "cowork_colab_stop",
    "cowork_drive_quota",
    "cowork_drive_list",
    "cowork_drive_init",
    "cowork_drive_upload",
    "cowork_drive_renewal_check",
    "cowork_drive_migrate",
    "cowork_local_outputs",
    "cowork_gpu_snipe",
    "cowork_job_submit",
    "cowork_job_status",
    "cowork_job_logs",
    "cowork_job_cancel",
    "cowork_colab_exec",
    "cowork_reap_orphans",
    "cowork_drive_share_library",
    "cowork_drive_auth_start",
    "cowork_drive_auth_complete",
    "cowork_webhook_test"
  ]) {
    assert.ok(names.includes(expected), "Missing tool: " + expected)
  }

  for (const tool of TOOLS) {
    assert.doesNotMatch(tool.description, /\borca\b/i, "Tool still references Orca: " + tool.name)
  }
})

test("MCP tools execute config, membership, renewal, GPU snipe dry-run, async job dry-run, and OAuth URL end-to-end", async () => {
  const tempDir = await mkdtemp(join(tmpdir(), "colab-cowork-mcp-test-"))
  const prevCfg = process.env.COLAB_COWORK_CONFIG
  const prevNoKeyring = process.env.COLAB_COWORK_NO_KEYRING
  const prevTokDir = process.env.COLAB_COWORK_TOKEN_DIR
  const prevJobsDir = process.env.COLAB_COWORK_JOBS_DIR

  try {
    const cfgPath = join(tempDir, "runtime-config.json")
    const credPath = join(tempDir, "oauth_client.json")
    const scriptFile = join(tempDir, "train.py")
    const sampleVideo = join(tempDir, "demo.mp4")
    await writeFile(scriptFile, "print(123)\n")
    await writeFile(sampleVideo, "fake-mp4")
    await writeFile(credPath, JSON.stringify({ installed: { client_id: "test-cid.apps.googleusercontent.com", client_secret: "test-sec" } }))

    process.env.COLAB_COWORK_CONFIG = cfgPath
    process.env.COLAB_COWORK_NO_KEYRING = "1"
    process.env.COLAB_COWORK_TOKEN_DIR = join(tempDir, "tokens")
    process.env.COLAB_COWORK_JOBS_DIR = join(tempDir, "jobs")

    // 1. Update config
    const updResp = await handleRpcMessage({
      jsonrpc: "2.0",
      id: 10,
      method: "tools/call",
      params: {
        name: "cowork_config_update",
        arguments: {
          patch: {
            driveFolderName: "AIGC_Models",
            googleOAuthClientPath: credPath,
            localRoots: [tempDir]
          }
        }
      }
    })
    assert.equal(updResp.result.isError, false)
    const updData = JSON.parse(updResp.result.content[0].text)
    assert.equal(updData.ok, true)
    assert.equal(updData.config.driveFolderName, "AIGC_Models")

    // 2. Register one expiring account and one healthy account
    const expDate = new Date(Date.now() + 2 * 86400_000).toISOString().slice(0, 10)
    const safeDate = new Date(Date.now() + 180 * 86400_000).toISOString().slice(0, 10)

    const m1 = await handleRpcMessage({
      jsonrpc: "2.0",
      id: 11,
      method: "tools/call",
      params: {
        name: "cowork_account_set_membership",
        arguments: { account: "expiring_acc", expires_at: expDate, plan: "Google One 2TB", email: "old@example.com", auto_renew: false }
      }
    })
    assert.equal(m1.result.isError, false)

    const m2 = await handleRpcMessage({
      jsonrpc: "2.0",
      id: 12,
      method: "tools/call",
      params: {
        name: "cowork_account_set_membership",
        arguments: { account: "safe_acc", expires_at: safeDate, plan: "Google One 2TB", email: "new@example.com" }
      }
    })
    assert.equal(m2.result.isError, false)

    // 3. Renewal check
    const ren = await handleRpcMessage({
      jsonrpc: "2.0",
      id: 13,
      method: "tools/call",
      params: { name: "cowork_drive_renewal_check", arguments: { warn_days: 7 } }
    })
    assert.equal(ren.result.isError, false)
    const renData = JSON.parse(ren.result.content[0].text)
    assert.equal(renData.expiringCount, 1)
    assert.equal(renData.recommendations[0].recommendedTarget, "safe_acc")

    // 4. GPU Snipe dry-run verifies expiring_first ordering & attempt matrix
    const snipe = await handleRpcMessage({
      jsonrpc: "2.0",
      id: 14,
      method: "tools/call",
      params: {
        name: "cowork_gpu_snipe",
        arguments: {
          gpu_priority: ["A100", "L4"],
          strategy: "expiring_first",
          mount_drive: true,
          drive_account: "safe_acc",
          cross_drive_mode: "shortcut",
          dry_run: true
        }
      }
    })
    assert.equal(snipe.result.isError, false)
    const snipeData = JSON.parse(snipe.result.content[0].text)
    assert.equal(snipeData.dryRun, true)
    assert.equal(snipeData.rankedAccounts[0].alias, "expiring_acc")
    assert.equal(snipeData.attemptMatrix.length, 4)

    // 5. Managed auto-resume job dry-run
    const jobDry = await handleRpcMessage({
      jsonrpc: "2.0",
      id: 15,
      method: "tools/call",
      params: {
        name: "cowork_job_submit",
        arguments: {
          script: scriptFile,
          gpu_priority: ["A100", "L4"],
          drive_account: "safe_acc",
          cross_drive_mode: "auto",
          auto_resume: true,
          max_relays: 4,
          resume_arg: "--resume",
          max_cu_budget: 25,
          dry_run: true
        }
      }
    })
    assert.equal(jobDry.result.isError, false)
    const jobDryData = JSON.parse(jobDry.result.content[0].text)
    assert.equal(jobDryData.dryRun, true)
    assert.equal(jobDryData.spec.autoResume, true)
    assert.equal(jobDryData.spec.maxRelays, 4)
    assert.equal(jobDryData.spec.resumeArg, "--resume")
    assert.equal(jobDryData.spec.maxCuBudget, 25)

    // 6. Job list (empty initially)
    const jobList = await handleRpcMessage({
      jsonrpc: "2.0",
      id: 16,
      method: "tools/call",
      params: { name: "cowork_job_status", arguments: { limit: 10 } }
    })
    assert.equal(jobList.result.isError, false)
    assert.equal(JSON.parse(jobList.result.content[0].text).count, 0)

    // 7. 2-step OAuth URL generation
    const authUrl = await handleRpcMessage({
      jsonrpc: "2.0",
      id: 17,
      method: "tools/call",
      params: { name: "cowork_drive_auth_start", arguments: { account: "safe_acc" } }
    })
    assert.equal(authUrl.result.isError, false)
    const authData = JSON.parse(authUrl.result.content[0].text)
    assert.ok(authData.authUrl.includes("test-cid.apps.googleusercontent.com"))

    // 8. Local outputs
    const localResp = await handleRpcMessage({
      jsonrpc: "2.0",
      id: 18,
      method: "tools/call",
      params: { name: "cowork_local_outputs", arguments: { limit: 10 } }
    })
    assert.equal(localResp.result.isError, false)
    assert.ok(JSON.parse(localResp.result.content[0].text).entries.some(e => e.name === "demo.mp4"))
  } finally {
    if (prevCfg === undefined) delete process.env.COLAB_COWORK_CONFIG
    else process.env.COLAB_COWORK_CONFIG = prevCfg
    if (prevNoKeyring === undefined) delete process.env.COLAB_COWORK_NO_KEYRING
    else process.env.COLAB_COWORK_NO_KEYRING = prevNoKeyring
    if (prevTokDir === undefined) delete process.env.COLAB_COWORK_TOKEN_DIR
    else process.env.COLAB_COWORK_TOKEN_DIR = prevTokDir
    if (prevJobsDir === undefined) delete process.env.COLAB_COWORK_JOBS_DIR
    else process.env.COLAB_COWORK_JOBS_DIR = prevJobsDir
    await rm(tempDir, { recursive: true, force: true })
  }
})

test("MCP stdio process responds to both newline-delimited JSON and Content-Length framing", async () => {
  await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [MCP_SERVER_PATH], { stdio: ["pipe", "pipe", "pipe"] })
    let out = ""
    child.stdout.on("data", chunk => {
      out += chunk.toString("utf8")
      if (out.includes("\n")) {
        const msg = JSON.parse(out.trim())
        try {
          assert.equal(msg.id, 42)
          assert.equal(msg.result.serverInfo.version, "2.1.0")
          child.kill()
          resolve()
        } catch (err) {
          child.kill()
          reject(err)
        }
      }
    })
    child.on("error", reject)
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: 42, method: "initialize", params: {} }) + "\n")
  })

  await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [MCP_SERVER_PATH], { stdio: ["pipe", "pipe", "pipe"] })
    let out = ""
    child.stdout.on("data", chunk => {
      out += chunk.toString("utf8")
      const sep = out.indexOf("\r\n\r\n")
      if (sep >= 0) {
        const body = out.slice(sep + 4)
        const match = out.slice(0, sep).match(/Content-Length:\s*(\d+)/i)
        if (match && Buffer.byteLength(body, "utf8") >= Number(match[1])) {
          try {
            const msg = JSON.parse(body)
            assert.equal(msg.id, 99)
            assert.equal(msg.result.tools.length, 25)
            child.kill()
            resolve()
          } catch (err) {
            child.kill()
            reject(err)
          }
        }
      }
    })
    child.on("error", reject)
    const req = JSON.stringify({ jsonrpc: "2.0", id: 99, method: "tools/list", params: {} })
    child.stdin.write("Content-Length: " + Buffer.byteLength(req, "utf8") + "\r\n\r\n" + req)
  })
})
