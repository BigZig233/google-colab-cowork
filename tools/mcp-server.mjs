#!/usr/bin/env node
/**
 * Google Colab Cowork — Universal zero-dependency MCP stdio server for any AI agent.
 * Works with Codex, Claude Code, Cursor, Windsurf, Cline, Antigravity, or any MCP client.
 * Reads non-secret runtime-config.json outside the repo and delegates compute / Drive /
 * renewal-migration logic to sibling tools/cowork.py.
 */
import { execFile } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { EXTENDED_TOOLS, invokeExtendedTool } from './mcp-tools-extended.mjs'
import { CLUSTER_TOOLS, invokeClusterTool } from './mcp-tools-cluster.mjs'

const SERVER_INFO = { name: 'colab-cowork', version: '3.0.0' }
const PROTOCOL_VERSION = '2024-11-05'
const TOOLS_DIR = dirname(fileURLToPath(import.meta.url))
const COWORK_PY = join(TOOLS_DIR, 'cowork.py')

export function runtimeConfigPath() {
  if (process.env.COLAB_COWORK_CONFIG) return process.env.COLAB_COWORK_CONFIG
  const base = process.platform === 'win32'
    ? process.env.LOCALAPPDATA || join(homedir(), 'AppData', 'Local')
    : process.platform === 'darwin' ? join(homedir(), 'Library', 'Caches')
      : process.env.XDG_CACHE_HOME || join(homedir(), '.cache')
  return join(base, 'google-colab-cowork', 'runtime-config.json')
}

function resolvePython() {
  if (process.env.COLAB_COWORK_PYTHON && process.env.COLAB_COWORK_PYTHON.trim()) {
    return process.env.COLAB_COWORK_PYTHON.trim()
  }
  try {
    const cfgPath = runtimeConfigPath()
    if (existsSync(cfgPath)) {
      const cfg = JSON.parse(readFileSync(cfgPath, 'utf8'))
      if (typeof cfg.pythonCommand === 'string' && cfg.pythonCommand.trim()) return cfg.pythonCommand.trim()
    }
  } catch { /* fallback to python */ }
  return 'python'
}

export const TOOLS = [
  {
    name: 'cowork_doctor',
    description: 'Check Google Colab Cowork readiness: Python, google-colab-cli, keyring, colabx, enabled accounts, Google Drive OAuth / rclone / gdrive backend, Drive folder, and local output folders.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false }
  },
  {
    name: 'cowork_config_get',
    description: 'Read the current non-secret runtime configuration (accounts, membership metadata, Drive model library settings, local output roots, config path).',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false }
  },
  {
    name: 'cowork_config_update',
    description: 'Merge a non-secret JSON patch into runtime-config.json (e.g. accounts, driveAccount, driveFolderId, driveFolderName, driveSubfolders, googleOAuthClientPath, rclonePath, gdrivePath, localRoots, renewalWarnDays). Never stores OAuth client secrets.',
    inputSchema: {
      type: 'object',
      required: ['patch'],
      properties: {
        patch: { type: 'object', description: 'Key-value object to merge into runtime-config.json.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_account_set_membership',
    description: 'Set or update a Google account membership expiration date, plan, auto-renew flag, email, Drive folder ID, rclone remote, or enabled status for Drive renewal tracking.',
    inputSchema: {
      type: 'object',
      required: ['account'],
      properties: {
        account: { type: 'string', description: 'Account alias (e.g. acc1).' },
        expires_at: { type: 'string', description: 'Membership expiration date in YYYY-MM-DD format.' },
        permanent: { type: 'boolean', description: 'Mark this account as permanent / non-expiring.' },
        plan: { type: 'string', description: 'Membership plan name (e.g. Google One 2TB, Google AI Pro, Colab Pro).' },
        auto_renew: { type: 'boolean', description: 'Whether the subscription auto-renews.' },
        email: { type: 'string', description: 'Google account email address.' },
        drive_folder_id: { type: 'string', description: 'Optional Google Drive folder ID bound to this account.' },
        rclone_remote: { type: 'string', description: 'Optional rclone remote name for this account.' },
        enabled: { type: 'boolean', description: 'Enable or disable this account.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_colab_usage',
    description: 'Check compute unit (CU) balance, burn rate, and active instances for all enabled Colab accounts (skips disabled accounts).',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false }
  },
  {
    name: 'cowork_colab_run',
    description: 'Run a local Python training/inference script on an enabled Colab account. IMPORTANT: Colab local disk (/content) is EPHEMERAL and wiped on shutdown — store models/LoRAs/checkpoints in Google Drive (mount_drive=true -> COLAB_DRIVE_MODEL_DIR) and download final outputs to local workspace (download=[...]) BEFORE teardown. ALWAYS auto-stops the VM and reports CU consumed + remaining balance unless keep=true.',
    inputSchema: {
      type: 'object',
      required: ['script'],
      properties: {
        script: { type: 'string', description: 'Local path to the Python script to run on Colab.' },
        account: { type: 'string', description: 'Optional enabled Colab account alias. If omitted, picks the enabled account with the highest CU balance and fewest active sessions.' },
        gpu: { type: 'string', enum: ['T4', 'L4', 'G4', 'A100', 'H100'], description: 'Optional GPU accelerator (omit for CPU).' },
        tpu: { type: 'string', enum: ['V5E1', 'V6E1'], description: 'Optional TPU accelerator.' },
        high_mem: { type: 'boolean', description: 'Request high-RAM machine shape.' },
        mount_drive: { type: 'boolean', description: 'Mount Google Drive at /content/drive and expose COLAB_DRIVE_MODEL_DIR to the script.' },
        upload: { type: 'array', items: { type: 'string' }, description: 'Extra local files to upload before running (LOCAL or LOCAL:/remote/path).' },
        download: { type: 'array', items: { type: 'string' }, description: 'Remote Colab output paths to download to the local output folder BEFORE auto-stopping.' },
        out_dir: { type: 'string', description: 'Optional override for local download folder.' },
        session: { type: 'string', description: 'Optional custom Colab session name.' },
        keep: { type: 'boolean', description: 'Keep VM running after script finishes. Default false (auto-stop enforced).' },
        dry_run: { type: 'boolean', description: 'Preview execution plan without starting a VM or spending CU.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_colab_stop',
    description: 'Stop a specific Colab session or all active sessions on an account and immediately return updated CU balance.',
    inputSchema: {
      type: 'object',
      required: ['account'],
      properties: {
        account: { type: 'string', description: 'Colab account alias.' },
        session: { type: 'string', description: 'Specific session name to stop (omit when all=true).' },
        all: { type: 'boolean', description: 'Stop all active sessions on this account.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_drive_quota',
    description: 'Query Google Drive storage quota (limit, usage, trash, free bytes, paid storage detection) for one or all enabled accounts.',
    inputSchema: {
      type: 'object',
      properties: {
        account: { type: 'string', description: 'Optional account alias; omit to query all enabled accounts.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_drive_list',
    description: 'List files and folders inside the configured Google Drive model library or a specified folder/subfolder via Google Drive API v3.',
    inputSchema: {
      type: 'object',
      properties: {
        account: { type: 'string', description: 'Optional Google account alias.' },
        folder_id: { type: 'string', description: 'Optional Drive folder ID (defaults to configured driveFolderId or root).' },
        subfolder: { type: 'string', description: 'Optional subfolder name (e.g. loras, checkpoints, diffusion_models, vae, text_encoders).' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_drive_init',
    description: 'Initialize standard model-library subfolders (diffusion_models, text_encoders, loras, vae, checkpoints) inside the configured Google Drive folder.',
    inputSchema: {
      type: 'object',
      properties: {
        account: { type: 'string', description: 'Optional Google account alias.' },
        folder_id: { type: 'string', description: 'Optional Drive folder ID.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_drive_upload',
    description: 'Upload a local model/LoRA/checkpoint/file to Google Drive using native Drive v3 resumable upload (with gdrive/rclone fallback).',
    inputSchema: {
      type: 'object',
      required: ['file'],
      properties: {
        file: { type: 'string', description: 'Local file path to upload.' },
        account: { type: 'string', description: 'Optional Google account alias.' },
        folder_id: { type: 'string', description: 'Optional target Drive folder ID.' },
        subfolder: { type: 'string', description: 'Optional target subfolder name inside the Drive folder.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_drive_renewal_check',
    description: 'Check Google account membership expiration dates (combining Gmail billing/subscription emails when authorized, configured membershipExpiresAt, and live Drive storage quota) to detect expired or expiring-soon accounts and recommend healthy non-expiring migration targets with sufficient free space.',
    inputSchema: {
      type: 'object',
      properties: {
        warn_days: { type: 'integer', minimum: 1, maximum: 365, description: 'Days before expiration to trigger renewal warning (default 7).' },
        refresh_gmail: { type: 'boolean', description: 'Force re-scanning Gmail billing/subscription emails to refresh expiration dates.' },
        include_disabled: { type: 'boolean', description: 'Include disabled accounts in the renewal report.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_drive_migrate',
    description: 'Migrate (move or copy) Google Drive storage from an expiring/expired Google account to a non-expiring healthy account with enough free space. Uses zero-bandwidth server-side cross-account copy (share -> target copy -> size/MD5 verify -> unshare -> optional source cleanup) with streaming download+upload fallback and optional rclone engine. Defaults to dry_run=true for safety.',
    inputSchema: {
      type: 'object',
      properties: {
        source_account: { type: 'string', description: 'Optional expiring source account alias. If omitted, automatically picks the most urgent expiring account.' },
        target_account: { type: 'string', description: 'Optional non-expiring target account alias. If omitted, automatically selects the healthy account with longest validity and sufficient free quota.' },
        source_folder_id: { type: 'string', description: 'Optional source Drive folder ID (omit to migrate source account driveFolderId or entire My Drive root).' },
        target_folder_id: { type: 'string', description: 'Optional destination Drive folder ID (omit to create a folder in target root).' },
        target_folder_name: { type: 'string', description: 'Optional name for the newly created destination folder.' },
        mode: { type: 'string', enum: ['move', 'copy'], description: 'move (trash/delete source after verified transfer) or copy (preserve source). Default move.' },
        warn_days: { type: 'integer', minimum: 1, maximum: 365, description: 'Expiration warning window in days (default 7).' },
        dry_run: { type: 'boolean', description: 'Preview migration plan & quota check without modifying files. Default true; set false to execute.' },
        permanent_delete: { type: 'boolean', description: 'In move mode, permanently delete verified source files instead of moving to trash. Default false.' },
        skip_existing: { type: 'boolean', description: 'Skip files already present in target with identical size/MD5 (resumable). Default true.' },
        allow_expiring_target: { type: 'boolean', description: 'Allow explicitly migrating to a target account that is itself expiring soon. Default false.' },
        refresh_gmail: { type: 'boolean', description: 'Refresh Gmail membership expiry dates before selecting accounts.' },
        update_active_drive: { type: 'boolean', description: 'After successful execution, switch default driveAccount/driveFolderId in config to the target account. Default true.' },
        max_files: { type: 'integer', minimum: 1, description: 'Optional cap on number of files to migrate in one batch.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'cowork_local_outputs',
    description: 'List recent local output artifacts across configured local output directories with category balancing (video, audio, image, record, document).',
    inputSchema: {
      type: 'object',
      properties: {
        limit: { type: 'integer', minimum: 1, maximum: 200, description: 'Maximum entries to return (default from config or 24).' }
      },
      additionalProperties: false
    }
  },
  ...EXTENDED_TOOLS,
  ...CLUSTER_TOOLS
]

function runCowork(cliArgs, timeoutMs = 120_000) {
  return new Promise(resolvePromise => {
    const py = resolvePython()
    execFile(py, ['-B', COWORK_PY, ...cliArgs], {
      timeout: timeoutMs,
      maxBuffer: 16 * 1024 * 1024,
      env: { ...process.env, PYTHONUTF8: '1' }
    }, (error, stdout, stderr) => {
      const text = (stdout || '').trim() || (stderr || '').trim() || (error ? error.message : '')
      resolvePromise({ ok: !error, text: text || JSON.stringify({ ok: !error }) })
    })
  })
}

export async function invokeTool(name, rawArgs) {
  const args = rawArgs && typeof rawArgs === 'object' ? rawArgs : {}

  if (name === 'cowork_doctor') return runCowork(['doctor', '--json'], 30_000)
  if (name === 'cowork_config_get') return runCowork(['config-show', '--json'], 15_000)
  if (name === 'cowork_config_update') {
    if (!args.patch || typeof args.patch !== 'object' || Array.isArray(args.patch)) {
      return { ok: false, text: JSON.stringify({ ok: false, error: 'Missing required object argument: patch' }) }
    }
    return runCowork(['config-set', '--patch-json', JSON.stringify(args.patch), '--json'], 15_000)
  }
  if (name === 'cowork_account_set_membership') {
    if (typeof args.account !== 'string' || !args.account.trim()) {
      return { ok: false, text: JSON.stringify({ ok: false, error: 'Missing required argument: account' }) }
    }
    const cli = ['account-set-membership', '--account', args.account.trim(), '--json']
    if (args.expires_at) cli.push('--expires-at', String(args.expires_at))
    if (args.permanent) cli.push('--permanent')
    if (args.plan !== undefined) cli.push('--plan', String(args.plan))
    if (args.auto_renew !== undefined) cli.push('--auto-renew', String(Boolean(args.auto_renew)))
    if (args.email !== undefined) cli.push('--email', String(args.email))
    if (args.drive_folder_id !== undefined) cli.push('--drive-folder-id', String(args.drive_folder_id))
    if (args.rclone_remote !== undefined) cli.push('--rclone-remote', String(args.rclone_remote))
    if (args.enabled !== undefined) cli.push('--enabled', String(Boolean(args.enabled)))
    return runCowork(cli, 15_000)
  }
  if (name === 'cowork_colab_usage') return runCowork(['status', '--json'], 60_000)
  if (name === 'cowork_colab_run') {
    if (typeof args.script !== 'string' || !args.script.trim()) {
      return { ok: false, text: JSON.stringify({ ok: false, error: 'Missing required argument: script' }) }
    }
    const cli = ['run-job', args.script.trim(), '--json']
    if (args.account) cli.push('--account', String(args.account))
    if (args.gpu) cli.push('--gpu', String(args.gpu))
    if (args.tpu) cli.push('--tpu', String(args.tpu))
    if (args.high_mem) cli.push('--high-mem')
    if (args.mount_drive) cli.push('--mount-drive')
    if (Array.isArray(args.upload)) for (const u of args.upload) cli.push('--upload', String(u))
    if (Array.isArray(args.download)) for (const d of args.download) cli.push('--download', String(d))
    if (args.out_dir) cli.push('--out-dir', String(args.out_dir))
    if (args.session) cli.push('--session', String(args.session))
    if (args.keep) cli.push('--keep')
    if (args.dry_run) cli.push('--dry-run')
    return runCowork(cli, args.dry_run ? 45_000 : 7_200_000)
  }
  if (name === 'cowork_colab_stop') {
    if (typeof args.account !== 'string' || !args.account.trim()) {
      return { ok: false, text: JSON.stringify({ ok: false, error: 'Missing required argument: account' }) }
    }
    const cli = ['stop', '--account', args.account.trim(), '--json']
    if (args.all) cli.push('--all')
    else if (args.session) cli.push('--session', String(args.session))
    else return { ok: false, text: JSON.stringify({ ok: false, error: 'Provide either session or all=true' }) }
    return runCowork(cli, 90_000)
  }
  if (name === 'cowork_drive_quota') {
    const cli = ['drive-quota', '--json']
    if (args.account) cli.push('--account', String(args.account))
    return runCowork(cli, 60_000)
  }
  if (name === 'cowork_drive_list') {
    const cli = ['drive-list', '--json']
    if (args.account) cli.push('--account', String(args.account))
    if (args.folder_id) cli.push('--folder-id', String(args.folder_id))
    if (args.subfolder) cli.push('--subfolder', String(args.subfolder))
    return runCowork(cli, 45_000)
  }
  if (name === 'cowork_drive_init') {
    const cli = ['drive-init', '--json']
    if (args.account) cli.push('--account', String(args.account))
    if (args.folder_id) cli.push('--folder-id', String(args.folder_id))
    return runCowork(cli, 60_000)
  }
  if (name === 'cowork_drive_upload') {
    if (typeof args.file !== 'string' || !args.file.trim()) {
      return { ok: false, text: JSON.stringify({ ok: false, error: 'Missing required argument: file' }) }
    }
    const cli = ['drive-upload', args.file.trim(), '--json']
    if (args.account) cli.push('--account', String(args.account))
    if (args.folder_id) cli.push('--folder-id', String(args.folder_id))
    if (args.subfolder) cli.push('--subfolder', String(args.subfolder))
    return runCowork(cli, 3_600_000)
  }
  if (name === 'cowork_drive_renewal_check') {
    const cli = ['drive-renewal-check', '--json']
    if (args.warn_days !== undefined) cli.push('--warn-days', String(args.warn_days))
    if (args.refresh_gmail) cli.push('--refresh-gmail')
    if (args.include_disabled) cli.push('--include-disabled')
    return runCowork(cli, 120_000)
  }
  if (name === 'cowork_drive_migrate') {
    const cli = ['drive-migrate', '--json']
    if (args.source_account) cli.push('--source', String(args.source_account))
    if (args.target_account) cli.push('--target', String(args.target_account))
    if (args.source_folder_id) cli.push('--source-folder', String(args.source_folder_id))
    if (args.target_folder_id) cli.push('--target-folder', String(args.target_folder_id))
    if (args.target_folder_name) cli.push('--target-name', String(args.target_folder_name))
    if (args.mode) cli.push('--mode', String(args.mode))
    if (args.warn_days !== undefined) cli.push('--warn-days', String(args.warn_days))
    const dryRun = args.dry_run === undefined ? true : Boolean(args.dry_run)
    cli.push(dryRun ? '--dry-run' : '--execute')
    if (args.permanent_delete) cli.push('--permanent-delete')
    if (args.skip_existing === false) cli.push('--no-skip-existing')
    if (args.allow_expiring_target) cli.push('--allow-expiring-target')
    if (args.refresh_gmail) cli.push('--refresh-gmail')
    if (args.update_active_drive === false) cli.push('--no-update-config')
    if (args.max_files !== undefined) cli.push('--max-files', String(args.max_files))
    return runCowork(cli, dryRun ? 120_000 : 7_200_000)
  }
  if (name === 'cowork_local_outputs') {
    const cli = ['local-list', '--json']
    if (args.limit !== undefined) cli.push('--limit', String(args.limit))
    return runCowork(cli, 30_000)
  }
  const extRes = await invokeExtendedTool(name, args, runCowork)
  if (extRes !== null) return extRes
  const clusterRes = await invokeClusterTool(name, args, runCowork)
  if (clusterRes !== null) return clusterRes
  return { ok: false, text: JSON.stringify({ ok: false, error: `Unknown tool: ${name}` }) }
}

export async function handleRpcMessage(message) {
  if (!message || typeof message !== 'object') return null
  const { id, method, params } = message
  if (method === 'notifications/initialized' || method === 'notifications/cancelled') return null
  if (method === 'initialize') {
    return {
      jsonrpc: '2.0',
      id,
      result: {
        protocolVersion: PROTOCOL_VERSION,
        capabilities: { tools: {} },
        serverInfo: SERVER_INFO
      }
    }
  }
  if (method === 'ping') return { jsonrpc: '2.0', id, result: {} }
  if (method === 'tools/list') return { jsonrpc: '2.0', id, result: { tools: TOOLS } }
  if (method === 'tools/call') {
    const toolName = params?.name
    const result = await invokeTool(toolName, params?.arguments)
    return {
      jsonrpc: '2.0',
      id,
      result: {
        content: [{ type: 'text', text: result.text }],
        isError: !result.ok
      }
    }
  }
  if (id === undefined) return null
  return {
    jsonrpc: '2.0',
    id,
    error: { code: -32601, message: `Method not found: ${method}` }
  }
}

function startStdioServer() {
  let buffer = Buffer.alloc(0)
  let useContentLength = false

  function writeMessage(payload) {
    const json = JSON.stringify(payload)
    if (useContentLength) {
      const bytes = Buffer.byteLength(json, 'utf8')
      process.stdout.write(`Content-Length: ${bytes}\r\n\r\n${json}`)
    } else {
      process.stdout.write(`${json}\n`)
    }
  }

  async function processMessage(raw) {
    try {
      const parsed = JSON.parse(raw)
      const response = await handleRpcMessage(parsed)
      if (response) writeMessage(response)
    } catch (error) {
      writeMessage({ jsonrpc: '2.0', id: null, error: { code: -32700, message: error instanceof Error ? error.message : 'Parse error' } })
    }
  }

  process.stdin.on('data', chunk => {
    buffer = Buffer.concat([buffer, chunk])
    for (;;) {
      const asText = buffer.toString('utf8')
      if (/^Content-Length:/i.test(asText)) {
        useContentLength = true
        const headerEnd = buffer.indexOf('\r\n\r\n')
        if (headerEnd < 0) break
        const header = buffer.subarray(0, headerEnd).toString('utf8')
        const match = header.match(/Content-Length:\s*(\d+)/i)
        if (!match) { buffer = buffer.subarray(headerEnd + 4); continue }
        const length = Number(match[1])
        const bodyStart = headerEnd + 4
        if (buffer.length < bodyStart + length) break
        const body = buffer.subarray(bodyStart, bodyStart + length).toString('utf8')
        buffer = buffer.subarray(bodyStart + length)
        void processMessage(body)
      } else {
        const nl = buffer.indexOf('\n')
        if (nl < 0) break
        const line = buffer.subarray(0, nl).toString('utf8').trim()
        buffer = buffer.subarray(nl + 1)
        if (line) void processMessage(line)
      }
    }
  })
}

function isMainModule() {
  if (!process.argv[1]) return false
  const entry = resolve(process.argv[1])
  const self = resolve(fileURLToPath(import.meta.url))
  return process.platform === 'win32' ? entry.toLowerCase() === self.toLowerCase() : entry === self
}

if (isMainModule()) startStdioServer()
