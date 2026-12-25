import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { fileURLToPath } from 'node:url'
import { handleRpcMessage, TOOLS } from '../tools/mcp-server.mjs'

const MCP_SERVER_PATH = fileURLToPath(new URL('../tools/mcp-server.mjs', import.meta.url))

test('MCP server exposes all 14 universal tools with zero Orca branding', async () => {
  const initResp = await handleRpcMessage({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} })
  assert.equal(initResp.result.serverInfo.name, 'colab-cowork')
  assert.equal(initResp.result.serverInfo.version, '2.0.0')

  const pingResp = await handleRpcMessage({ jsonrpc: '2.0', id: 2, method: 'ping', params: {} })
  assert.deepEqual(pingResp.result, {})

  const listResp = await handleRpcMessage({ jsonrpc: '2.0', id: 3, method: 'tools/list', params: {} })
  const names = listResp.result.tools.map(t => t.name)
  assert.equal(names.length, 14)
  for (const expected of [
    'cowork_doctor',
    'cowork_config_get',
    'cowork_config_update',
    'cowork_account_set_membership',
    'cowork_colab_usage',
    'cowork_colab_run',
    'cowork_colab_stop',
    'cowork_drive_quota',
    'cowork_drive_list',
    'cowork_drive_init',
    'cowork_drive_upload',
    'cowork_drive_renewal_check',
    'cowork_drive_migrate',
    'cowork_local_outputs'
  ]) {
    assert.ok(names.includes(expected), `Missing tool: ${expected}`)
  }

  for (const tool of TOOLS) {
    assert.doesNotMatch(tool.description, /\borca\b/i, `Tool ${tool.name} still references Orca`)
  }
})

test('MCP tools execute config, membership, renewal check, local outputs, and colab dry-run end-to-end', async () => {
  const tempDir = await mkdtemp(join(tmpdir(), 'colab-cowork-mcp-test-'))
  const prevCfg = process.env.COLAB_COWORK_CONFIG
  const prevNoKeyring = process.env.COLAB_COWORK_NO_KEYRING
  const prevTokDir = process.env.COLAB_COWORK_TOKEN_DIR

  try {
    const cfgPath = join(tempDir, 'runtime-config.json')
    const scriptFile = join(tempDir, 'train.py')
    const sampleVideo = join(tempDir, 'demo.mp4')
    await writeFile(scriptFile, 'print("train ok")\n')
    await writeFile(sampleVideo, 'fake-mp4')

    process.env.COLAB_COWORK_CONFIG = cfgPath
    process.env.COLAB_COWORK_NO_KEYRING = '1'
    process.env.COLAB_COWORK_TOKEN_DIR = join(tempDir, 'tokens')

    // 1. Update config via MCP
    const updResp = await handleRpcMessage({
      jsonrpc: '2.0',
      id: 10,
      method: 'tools/call',
      params: {
        name: 'cowork_config_update',
        arguments: {
          patch: {
            driveFolderName: 'AIGC_Models',
            localRoots: [tempDir]
          }
        }
      }
    })
    assert.equal(updResp.result.isError, false)
    const updData = JSON.parse(updResp.result.content[0].text)
    assert.equal(updData.ok, true)
    assert.equal(updData.config.driveFolderName, 'AIGC_Models')

    // 2. Register one expiring account and one healthy account
    const expDate = new Date(Date.now() + 2 * 86400_000).toISOString().slice(0, 10)
    const safeDate = new Date(Date.now() + 180 * 86400_000).toISOString().slice(0, 10)

    const m1 = await handleRpcMessage({
      jsonrpc: '2.0',
      id: 11,
      method: 'tools/call',
      params: {
        name: 'cowork_account_set_membership',
        arguments: { account: 'expiring_acc', expires_at: expDate, plan: 'Google One 2TB', email: 'old@example.com' }
      }
    })
    assert.equal(m1.result.isError, false)

    const m2 = await handleRpcMessage({
      jsonrpc: '2.0',
      id: 12,
      method: 'tools/call',
      params: {
        name: 'cowork_account_set_membership',
        arguments: { account: 'healthy_acc', expires_at: safeDate, plan: 'Google One 2TB', email: 'new@example.com' }
      }
    })
    assert.equal(m2.result.isError, false)

    // 3. Renewal check via MCP
    const renResp = await handleRpcMessage({
      jsonrpc: '2.0',
      id: 13,
      method: 'tools/call',
      params: { name: 'cowork_drive_renewal_check', arguments: { warn_days: 7 } }
    })
    assert.equal(renResp.result.isError, false)
    const renData = JSON.parse(renResp.result.content[0].text)
    assert.equal(renData.ok, true)
    assert.equal(renData.expiringCount, 1)
    assert.equal(renData.recommendations[0].sourceAccount, 'expiring_acc')
    assert.equal(renData.recommendations[0].recommendedTarget, 'healthy_acc')

    // 4. Colab dry-run via MCP
    const runResp = await handleRpcMessage({
      jsonrpc: '2.0',
      id: 14,
      method: 'tools/call',
      params: {
        name: 'cowork_colab_run',
        arguments: {
          account: 'healthy_acc',
          script: scriptFile,
          gpu: 'T4',
          mount_drive: true,
          download: ['/content/out.mp4'],
          dry_run: true
        }
      }
    })
    assert.equal(runResp.result.isError, false)
    const runData = JSON.parse(runResp.result.content[0].text)
    assert.equal(runData.dryRun, true)
    assert.equal(runData.account, 'healthy_acc')
    assert.equal(runData.driveModelDir, '/content/drive/MyDrive/AIGC_Models')
    assert.equal(runData.autoStop, true)

    // 5. Local outputs listing via MCP
    const locResp = await handleRpcMessage({
      jsonrpc: '2.0',
      id: 15,
      method: 'tools/call',
      params: { name: 'cowork_local_outputs', arguments: { limit: 10 } }
    })
    assert.equal(locResp.result.isError, false)
    const locData = JSON.parse(locResp.result.content[0].text)
    assert.equal(locData.ok, true)
    assert.ok(locData.entries.some(e => e.name === 'demo.mp4' && e.kind === 'video'))
  } finally {
    if (prevCfg === undefined) delete process.env.COLAB_COWORK_CONFIG
    else process.env.COLAB_COWORK_CONFIG = prevCfg
    if (prevNoKeyring === undefined) delete process.env.COLAB_COWORK_NO_KEYRING
    else process.env.COLAB_COWORK_NO_KEYRING = prevNoKeyring
    if (prevTokDir === undefined) delete process.env.COLAB_COWORK_TOKEN_DIR
    else process.env.COLAB_COWORK_TOKEN_DIR = prevTokDir
    await rm(tempDir, { recursive: true, force: true })
  }
})

test('MCP stdio process responds to both newline-delimited JSON and Content-Length framing', async () => {
  // 1) Newline-delimited JSON-RPC
  await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [MCP_SERVER_PATH], { stdio: ['pipe', 'pipe', 'pipe'] })
    let out = ''
    child.stdout.on('data', chunk => {
      out += chunk.toString('utf8')
      if (out.includes('\n')) {
        const msg = JSON.parse(out.trim())
        try {
          assert.equal(msg.id, 42)
          assert.equal(msg.result.serverInfo.name, 'colab-cowork')
          child.kill()
          resolve()
        } catch (err) {
          child.kill()
          reject(err)
        }
      }
    })
    child.on('error', reject)
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 42, method: 'initialize', params: {} }) + '\n')
  })

  // 2) Content-Length framed JSON-RPC
  await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [MCP_SERVER_PATH], { stdio: ['pipe', 'pipe', 'pipe'] })
    let out = ''
    child.stdout.on('data', chunk => {
      out += chunk.toString('utf8')
      const sep = out.indexOf('\r\n\r\n')
      if (sep >= 0) {
        const body = out.slice(sep + 4)
        const match = out.slice(0, sep).match(/Content-Length:\s*(\d+)/i)
        if (match && Buffer.byteLength(body, 'utf8') >= Number(match[1])) {
          try {
            const msg = JSON.parse(body)
            assert.equal(msg.id, 99)
            assert.equal(msg.result.tools.length, 14)
            child.kill()
            resolve()
          } catch (err) {
            child.kill()
            reject(err)
          }
        }
      }
    })
    child.on('error', reject)
    const req = JSON.stringify({ jsonrpc: '2.0', id: 99, method: 'tools/list', params: {} })
    child.stdin.write(`Content-Length: ${Buffer.byteLength(req, 'utf8')}\r\n\r\n${req}`)
  })
})
