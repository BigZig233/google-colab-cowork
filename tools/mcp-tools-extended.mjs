/**
 * Extended MCP tool definitions & dispatchers for Google Colab Cowork v2.1+:
 * - One-click GPU sniping (multi-account x GPU priority + nvidia-smi verify)
 * - Async long-running jobs with auto-resume checkpoint relay & budget guards
 * - Cross-account Google Drive mounting (Shortcut sharing & rclone mount)
 * - Remote interactive exec, orphan session reaper, 2-step MCP OAuth, webhooks
 */

export const EXTENDED_TOOLS = [
  {
    name: "cowork_gpu_snipe",
    description: "One-click multi-account GPU/TPU sniping with priority fallback (e.g. H100 -> A100 -> L4), expiring-CU-first routing, cross-account Drive mounting, and nvidia-smi hardware verification (auto-stops mismatched GPUs).",
    inputSchema: {
      type: "object",
      properties: {
        gpu_priority: { type: "array", items: { type: "string", enum: ["T4", "L4", "G4", "A100", "H100"] }, description: "Ordered GPU preference list (e.g. [A100, L4, T4])." },
        tpu_priority: { type: "array", items: { type: "string", enum: ["V5E1", "V6E1"] }, description: "Ordered TPU preference list." },
        accounts: { type: "array", items: { type: "string" }, description: "Optional subset of account aliases to snipe across." },
        strategy: { type: "string", enum: ["expiring_first", "highest_balance", "round_robin"], description: "Account ranking strategy. Default expiring_first (burns expiring membership CU first)." },
        min_cu: { type: "number", minimum: 0, description: "Minimum CU balance required to attempt an account (default 0.5)." },
        min_vram_gb: { type: "number", minimum: 1, description: "Optional minimum GPU VRAM in GB verified via nvidia-smi." },
        high_mem: { type: "boolean", description: "Request High-RAM runtime." },
        mount_drive: { type: "boolean", description: "Mount Google Drive on the acquired session." },
        drive_account: { type: "string", description: "Google Drive account alias to mount (can differ from compute account)." },
        cross_drive_mode: { type: "string", enum: ["auto", "shortcut", "rclone", "none"], description: "Cross-account Drive mount mode when compute account differs from drive_account. Default auto." },
        cross_drive_role: { type: "string", enum: ["reader", "writer"], description: "Share permission role in shortcut mode. Default writer." },
        session_prefix: { type: "string", description: "Prefix for the created session name (default snipe)." },
        max_wait_seconds: { type: "integer", minimum: 5, maximum: 3600, description: "Max seconds to keep polling (default 300)." },
        poll_interval: { type: "integer", minimum: 2, maximum: 300, description: "Base seconds between polling rounds (default 15)." },
        max_attempts: { type: "integer", minimum: 1, maximum: 200, description: "Max start attempts (default 20)." },
        verify_gpu: { type: "boolean", description: "Verify actual GPU model and VRAM via nvidia-smi after start (default true)." },
        dry_run: { type: "boolean", description: "Preview ranked accounts and attempt matrix without launching any runtime." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_job_submit",
    description: "Submit an async (or sync) managed Colab training/inference job with one-click GPU sniping, cross-account Drive mount, fast HF/Torch/Pip cache bootstrap, automatic checkpoint discovery & cross-account auto-resume relay, and CU/runtime/idle-GPU budget guards.",
    inputSchema: {
      type: "object",
      required: ["script"],
      properties: {
        script: { type: "string", description: "Local path to the Python script to run." },
        job_id: { type: "string", description: "Optional custom job ID (reusing an existing ID reuses its Drive checkpoint folder)." },
        script_args: { type: "array", items: { type: "string" }, description: "Extra CLI arguments forwarded to the Python script." },
        accounts: { type: "array", items: { type: "string" }, description: "Optional account allowlist." },
        strategy: { type: "string", enum: ["expiring_first", "highest_balance", "round_robin"], description: "Account selection strategy (default expiring_first)." },
        gpu_priority: { type: "array", items: { type: "string", enum: ["T4", "L4", "G4", "A100", "H100"] }, description: "GPU priority fallback order." },
        tpu_priority: { type: "array", items: { type: "string", enum: ["V5E1", "V6E1"] }, description: "TPU priority fallback order." },
        high_mem: { type: "boolean" },
        min_cu: { type: "number", minimum: 0 },
        min_vram_gb: { type: "number", minimum: 1 },
        verify_gpu: { type: "boolean", description: "Verify GPU hardware via nvidia-smi (default true)." },
        mount_drive: { type: "boolean", description: "Mount Drive model library & checkpoints (default true)." },
        drive_account: { type: "string", description: "Drive storage account alias (supports cross-account mounting)." },
        cross_drive_mode: { type: "string", enum: ["auto", "shortcut", "rclone", "none"], description: "Cross-account Drive mount mode (default auto)." },
        cross_drive_role: { type: "string", enum: ["reader", "writer"], description: "Shortcut sharing role (default writer)." },
        auto_resume: { type: "boolean", description: "Automatically detect latest checkpoint and relay across accounts on disconnect/timeout/low-CU (default true)." },
        max_relays: { type: "integer", minimum: 0, maximum: 50, description: "Maximum auto-resume relays (default 5)." },
        relay_delay: { type: "integer", minimum: 0, maximum: 600, description: "Delay in seconds before next relay (default 10)." },
        checkpoint_dir: { type: "string", description: "Optional custom remote checkpoint directory." },
        checkpoint_patterns: { type: "array", items: { type: "string" }, description: "Glob patterns for latest checkpoint discovery." },
        resume_arg: { type: "string", description: "Optional script flag automatically appended with the latest checkpoint path when resuming (e.g. --resume)." },
        enable_cache: { type: "boolean", description: "Persist HF_HOME, TORCH_HOME, PIP_CACHE_DIR on Drive for fast cold starts (default true)." },
        cache_archive: { type: "string", description: "Optional prebuilt venv archive inside <drive>/.cowork_cache/ (e.g. venv.tar.zst)." },
        upload: { type: "array", items: { type: "string" }, description: "Extra local files to upload (LOCAL or LOCAL:REMOTE)." },
        download: { type: "array", items: { type: "string" }, description: "Remote output files to download on completion." },
        out_dir: { type: "string", description: "Local output directory for downloads." },
        keep_on_success: { type: "boolean", description: "Keep Colab session alive after successful completion (default false)." },
        max_cu_budget: { type: "number", minimum: 0.1, description: "Hard CU budget cap across all relays." },
        max_runtime_min: { type: "number", minimum: 1, description: "Hard wall-clock runtime cap in minutes." },
        idle_gpu_min: { type: "number", minimum: 1, description: "Auto-stop if GPU stays <=2% utilization for this many minutes." },
        sync: { type: "boolean", description: "Run synchronously instead of detached async background worker (default false)." },
        dry_run: { type: "boolean", description: "Preview job spec and snipe matrix without running." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_job_status",
    description: "Get full status of a managed async job (current account, GPU, Drive mount mode, relay count, CU consumed) or list recent jobs when job_id is omitted.",
    inputSchema: {
      type: "object",
      properties: {
        job_id: { type: "string", description: "Specific job ID to inspect; omit to list recent jobs." },
        limit: { type: "integer", minimum: 1, maximum: 100, description: "Max jobs to list when job_id is omitted (default 20)." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_job_logs",
    description: "Tail recent real-time stdout/stderr and orchestration logs of a managed async job.",
    inputSchema: {
      type: "object",
      required: ["job_id"],
      properties: {
        job_id: { type: "string", description: "Target job ID." },
        tail: { type: "integer", minimum: 1, maximum: 2000, description: "Number of trailing log lines to return (default 120)." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_job_cancel",
    description: "Cancel a running/queued managed async job and immediately stop its active Colab session to halt CU billing.",
    inputSchema: {
      type: "object",
      required: ["job_id"],
      properties: {
        job_id: { type: "string", description: "Job ID to cancel." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_colab_exec",
    description: "Execute an interactive shell command (e.g. nvidia-smi, df -h, quick debug script) inside an existing kept-alive Colab session without restarting.",
    inputSchema: {
      type: "object",
      required: ["account", "session", "command"],
      properties: {
        account: { type: "string", description: "Colab account alias." },
        session: { type: "string", description: "Active session name." },
        command: { type: "string", description: "Shell command to execute remotely." },
        timeout: { type: "integer", minimum: 5, maximum: 3600, description: "Timeout in seconds (default 300)." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_reap_orphans",
    description: "Audit all enabled Colab accounts for untracked or GPU-idle orphan sessions and stop them to prevent silent CU burn (defaults to dry_run=true).",
    inputSchema: {
      type: "object",
      properties: {
        accounts: { type: "array", items: { type: "string" }, description: "Optional subset of accounts to audit." },
        check_gpu_idle: { type: "boolean", description: "Probe nvidia-smi utilization on active sessions (default true)." },
        idle_threshold: { type: "number", minimum: 0, maximum: 100, description: "GPU utilization % at or below which a session is considered idle (default 5)." },
        stop_all: { type: "boolean", description: "Flag all active sessions regardless of job tracking or GPU utilization." },
        dry_run: { type: "boolean", description: "Audit only without stopping sessions (default true). Set false to stop flagged sessions." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_drive_share_library",
    description: "Share one Google account Drive model library folder with other compute accounts (reader or writer) and auto-create MyDrive shortcuts so ANY Colab compute account can natively mount another account Drive via --mount-drive.",
    inputSchema: {
      type: "object",
      properties: {
        source: { type: "string", description: "Source Drive storage account alias (defaults to configured driveAccount)." },
        targets: { type: "array", items: { type: "string" }, description: "Target compute account aliases (defaults to all other enabled accounts)." },
        role: { type: "string", enum: ["reader", "writer"], description: "Drive sharing role (default writer so checkpoints can be written back)." },
        folder_id: { type: "string", description: "Optional explicit Drive folder ID to share." },
        shortcut_name: { type: "string", description: "Shortcut folder name created in each target MyDrive." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_drive_auth_start",
    description: "Start non-blocking 2-step Google Drive/Gmail OAuth2 login from inside MCP chat by generating the authorization URL for an account alias.",
    inputSchema: {
      type: "object",
      required: ["account"],
      properties: {
        account: { type: "string", description: "Account alias to authorize (e.g. acc1)." },
        include_gmail: { type: "boolean", description: "Include gmail.readonly scope for automatic membership expiration detection (default true)." },
        redirect_uri: { type: "string", description: "Optional loopback redirect URI (default http://127.0.0.1:8765/callback)." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_drive_auth_complete",
    description: "Complete 2-step Google OAuth2 login by exchanging the browser callback URL or authorization code for tokens and saving them securely.",
    inputSchema: {
      type: "object",
      required: ["account", "code_or_url"],
      properties: {
        account: { type: "string", description: "Account alias being authorized." },
        code_or_url: { type: "string", description: "Full callback URL from the browser address bar or the raw authorization code." },
        include_gmail: { type: "boolean", description: "Matches include_gmail from cowork_drive_auth_start (default true)." },
        redirect_uri: { type: "string", description: "Must match redirect_uri used in cowork_drive_auth_start." }
      },
      additionalProperties: false
    }
  },
  {
    name: "cowork_webhook_test",
    description: "Send a test notification to configured webhooks (Feishu, DingTalk, WeCom, Telegram, or generic JSON) or an inline test URL.",
    inputSchema: {
      type: "object",
      properties: {
        url: { type: "string", description: "Optional inline webhook URL to test." },
        type: { type: "string", enum: ["generic", "feishu", "dingtalk", "wecom", "telegram"], description: "Webhook payload format." },
        chat_id: { type: "string", description: "Required for Telegram webhooks." },
        title: { type: "string", description: "Custom test notification title." },
        message: { type: "string", description: "Custom test notification message." }
      },
      additionalProperties: false
    }
  }
]

export async function invokeExtendedTool(name, args, runCowork) {
  if (name === "cowork_gpu_snipe") {
    const cli = ["gpu-snipe", "--json"]
    if (Array.isArray(args.gpu_priority)) for (const g of args.gpu_priority) cli.push("--gpu-priority", String(g))
    if (Array.isArray(args.tpu_priority)) for (const t of args.tpu_priority) cli.push("--tpu-priority", String(t))
    if (Array.isArray(args.accounts)) for (const a of args.accounts) cli.push("--accounts", String(a))
    if (args.strategy) cli.push("--strategy", String(args.strategy))
    if (args.min_cu !== undefined) cli.push("--min-cu", String(args.min_cu))
    if (args.min_vram_gb !== undefined) cli.push("--min-vram-gb", String(args.min_vram_gb))
    if (args.high_mem) cli.push("--high-mem")
    if (args.mount_drive) cli.push("--mount-drive")
    if (args.drive_account) cli.push("--drive-account", String(args.drive_account))
    if (args.cross_drive_mode) cli.push("--cross-drive-mode", String(args.cross_drive_mode))
    if (args.cross_drive_role) cli.push("--cross-drive-role", String(args.cross_drive_role))
    if (args.session_prefix) cli.push("--session-prefix", String(args.session_prefix))
    if (args.max_wait_seconds !== undefined) cli.push("--max-wait-seconds", String(args.max_wait_seconds))
    if (args.poll_interval !== undefined) cli.push("--poll-interval", String(args.poll_interval))
    if (args.max_attempts !== undefined) cli.push("--max-attempts", String(args.max_attempts))
    if (args.verify_gpu === false) cli.push("--no-verify-gpu")
    if (args.dry_run) cli.push("--dry-run")
    const waitMs = args.dry_run ? 45_000 : Math.min(3_700_000, ((Number(args.max_wait_seconds) || 300) + 120) * 1000)
    return runCowork(cli, waitMs)
  }

  if (name === "cowork_job_submit") {
    if (typeof args.script !== "string" || !args.script.trim()) {
      return { ok: false, text: JSON.stringify({ ok: false, error: "Missing required argument: script" }) }
    }
    const cli = ["job-submit", args.script.trim(), "--json"]
    if (args.job_id) cli.push("--job-id", String(args.job_id))
    if (Array.isArray(args.script_args)) for (const a of args.script_args) cli.push(`--script-arg=${String(a)}`)
    if (Array.isArray(args.accounts)) for (const a of args.accounts) cli.push("--accounts", String(a))
    if (args.strategy) cli.push("--strategy", String(args.strategy))
    if (Array.isArray(args.gpu_priority)) for (const g of args.gpu_priority) cli.push("--gpu-priority", String(g))
    if (Array.isArray(args.tpu_priority)) for (const t of args.tpu_priority) cli.push("--tpu-priority", String(t))
    if (args.high_mem) cli.push("--high-mem")
    if (args.min_cu !== undefined) cli.push("--min-cu", String(args.min_cu))
    if (args.min_vram_gb !== undefined) cli.push("--min-vram-gb", String(args.min_vram_gb))
    if (args.verify_gpu === false) cli.push("--no-verify-gpu")
    if (args.mount_drive === false) cli.push("--no-mount-drive")
    if (args.drive_account) cli.push("--drive-account", String(args.drive_account))
    if (args.cross_drive_mode) cli.push("--cross-drive-mode", String(args.cross_drive_mode))
    if (args.cross_drive_role) cli.push("--cross-drive-role", String(args.cross_drive_role))
    if (args.auto_resume === false) cli.push("--no-auto-resume")
    if (args.max_relays !== undefined) cli.push("--max-relays", String(args.max_relays))
    if (args.relay_delay !== undefined) cli.push("--relay-delay", String(args.relay_delay))
    if (args.checkpoint_dir) cli.push("--checkpoint-dir", String(args.checkpoint_dir))
    if (Array.isArray(args.checkpoint_patterns)) for (const p of args.checkpoint_patterns) cli.push("--checkpoint-pattern", String(p))
    if (args.resume_arg) cli.push(`--resume-arg=${String(args.resume_arg)}`)
    if (args.enable_cache === false) cli.push("--no-cache")
    if (args.cache_archive) cli.push("--cache-archive", String(args.cache_archive))
    if (Array.isArray(args.upload)) for (const u of args.upload) cli.push("--upload", String(u))
    if (Array.isArray(args.download)) for (const d of args.download) cli.push("--download", String(d))
    if (args.out_dir) cli.push("--out-dir", String(args.out_dir))
    if (args.keep_on_success) cli.push("--keep-on-success")
    if (args.max_cu_budget !== undefined) cli.push("--max-cu-budget", String(args.max_cu_budget))
    if (args.max_runtime_min !== undefined) cli.push("--max-runtime-min", String(args.max_runtime_min))
    if (args.idle_gpu_min !== undefined) cli.push("--idle-gpu-min", String(args.idle_gpu_min))
    if (args.sync) cli.push("--sync")
    if (args.dry_run) cli.push("--dry-run")
    return runCowork(cli, args.sync && !args.dry_run ? 7_200_000 : 45_000)
  }

  if (name === "cowork_job_status") {
    const cli = ["job-status", "--json"]
    if (args.job_id) cli.push("--job-id", String(args.job_id))
    if (args.limit !== undefined) cli.push("--limit", String(args.limit))
    return runCowork(cli, 15_000)
  }

  if (name === "cowork_job_logs") {
    if (typeof args.job_id !== "string" || !args.job_id.trim()) {
      return { ok: false, text: JSON.stringify({ ok: false, error: "Missing required argument: job_id" }) }
    }
    const cli = ["job-logs", "--job-id", args.job_id.trim(), "--json"]
    if (args.tail !== undefined) cli.push("--tail", String(args.tail))
    return runCowork(cli, 15_000)
  }

  if (name === "cowork_job_cancel") {
    if (typeof args.job_id !== "string" || !args.job_id.trim()) {
      return { ok: false, text: JSON.stringify({ ok: false, error: "Missing required argument: job_id" }) }
    }
    return runCowork(["job-cancel", "--job-id", args.job_id.trim(), "--json"], 90_000)
  }

  if (name === "cowork_colab_exec") {
    if (!args.account || !args.session || !args.command) {
      return { ok: false, text: JSON.stringify({ ok: false, error: "Missing required arguments: account, session, command" }) }
    }
    const cli = ["colab-exec", "--account", String(args.account), "--session", String(args.session), "--command", String(args.command), "--json"]
    if (args.timeout !== undefined) cli.push("--timeout", String(args.timeout))
    return runCowork(cli, ((Number(args.timeout) || 300) + 30) * 1000)
  }

  if (name === "cowork_reap_orphans") {
    const cli = ["reap-orphans", "--json"]
    if (Array.isArray(args.accounts)) for (const a of args.accounts) cli.push("--accounts", String(a))
    if (args.check_gpu_idle === false) cli.push("--no-gpu-check")
    if (args.idle_threshold !== undefined) cli.push("--idle-threshold", String(args.idle_threshold))
    if (args.stop_all) cli.push("--stop-all")
    if (args.dry_run === false) cli.push("--execute")
    else cli.push("--dry-run")
    return runCowork(cli, 120_000)
  }

  if (name === "cowork_drive_share_library") {
    const cli = ["drive-share-library", "--json"]
    if (args.source) cli.push("--source", String(args.source))
    if (Array.isArray(args.targets)) for (const t of args.targets) cli.push("--targets", String(t))
    if (args.role) cli.push("--role", String(args.role))
    if (args.folder_id) cli.push("--folder-id", String(args.folder_id))
    if (args.shortcut_name) cli.push("--shortcut-name", String(args.shortcut_name))
    return runCowork(cli, 90_000)
  }

  if (name === "cowork_drive_auth_start") {
    if (!args.account) {
      return { ok: false, text: JSON.stringify({ ok: false, error: "Missing required argument: account" }) }
    }
    const cli = ["drive-auth-url", String(args.account).trim(), "--json"]
    if (args.include_gmail === false) cli.push("--no-gmail")
    if (args.redirect_uri) cli.push("--redirect-uri", String(args.redirect_uri))
    return runCowork(cli, 15_000)
  }

  if (name === "cowork_drive_auth_complete") {
    if (!args.account || !args.code_or_url) {
      return { ok: false, text: JSON.stringify({ ok: false, error: "Missing required arguments: account, code_or_url" }) }
    }
    const cli = ["drive-auth-complete", String(args.account).trim(), "--code", String(args.code_or_url), "--json"]
    if (args.include_gmail === false) cli.push("--no-gmail")
    if (args.redirect_uri) cli.push("--redirect-uri", String(args.redirect_uri))
    return runCowork(cli, 45_000)
  }

  if (name === "cowork_webhook_test") {
    const cli = ["webhook-test", "--json"]
    if (args.url) cli.push("--url", String(args.url))
    if (args.type) cli.push("--type", String(args.type))
    if (args.chat_id) cli.push("--chat-id", String(args.chat_id))
    if (args.title) cli.push("--title", String(args.title))
    if (args.message) cli.push("--message", String(args.message))
    return runCowork(cli, 30_000)
  }

  return null
}
