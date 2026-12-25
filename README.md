# Google Colab Cowork MCP

**面向所有 AI Agent 的通用、零依赖 MCP 服务器与 CLI 工具集** — 整合多账号 Google Colab 算力调度、Google Drive API v3 模型库管理，以及 **Google 账号会员到期检测与 Drive 跨账号自动续约迁移**。

适用于 **Codex、Claude Code、Cursor、Windsurf、Cline、Antigravity** 或任何支持 stdio Model Context Protocol (MCP) 的客户端。无前端代码、无特定宿主耦合、零第三方 npm/pip 强依赖（Colab 多账号可选 `google-colab-cli` + `keyring`）。

---

## 核心能力

1. **通用 MCP Stdio 服务器（`tools/mcp-server.mjs`，14 个工具）**：
   - 兼容标准换行分隔 JSON-RPC 与 `Content-Length` 帧格式，Node.js >= 18 开箱即用。
2. **多账号 Google Colab 算力编排（`tools/colabx.py` + `tools/cowork.py`）**：
   - 实时查多账号 CU 余额、消耗速率与活跃实例；自动选余额最高且空闲的启用账号；支持挂载 Drive、上传脚本与数据、下载产出到本地、强制 `finally` 自动停机与 CU 核账。
3. **原生 Google Drive API v3 模型库管理（`tools/drive_api.py`）**：
   - 彻底脱离特定桌面客户端 CLI，原生支持多账号 OAuth2、配额查询、目录列表、子目录初始化与大文件 resumable upload（无小文件体积限制）；并可选回退 `rclone` 或 `gdrive`。
4. **Drive 续约：会员到期时间检测 + 跨账号存储自动迁移**：
   - **三层会员过期时间获取**：
     1. 自动扫描 Gmail 账单/订阅/取消/试用期邮件（中英文支持，需授权 `gmail.readonly`）；
     2. 账号元数据登记/覆盖（`cowork_account_set_membership`）；
     3. 实时读取 Drive `storageQuota` 识别付费容量与目标剩余空间。
   - **安全跨账号搬家（零本地流量优先）**：
     - 自动识别已过期或在预警天数（默认 7 天）内即将过期的账号，挑选有效期最长且剩余空间 >= 1.05× 待迁移大小的不过期账号作为目标；
     - 采用 **Drive API v3 服务端跨账号复制**（临时共享只读 -> 目标账号 `files.copy` -> 大小/MD5 校验 -> 撤销共享 -> 校验通过后才移入回收站或删除源文件），遇到受限二进制文件自动回退流式下载+续传上传；亦支持 `rclone --drive-server-side-across-configs`；
     - 支持 `dry_run` 预演、断点跳过已存在文件、以及迁移成功后自动切换默认 `driveAccount` / `driveFolderId`。

---

## 项目结构

```text
google-colab-cowork/
├── package.json                       # 零依赖 Node 入口与测试脚本
├── tools/
│   ├── mcp-server.mjs                 # 通用 MCP stdio 服务器（14 个工具）
│   ├── cowork.py                      # 核心编排 CLI（配置/Colab/Drive/续约迁移/本地产出）
│   ├── drive_api.py                   # Google Drive v3 & Gmail OAuth2 客户端 + 续约迁移引擎
│   └── colabx.py                      # 多账号 google-colab-cli 凭证切换包装器
├── skills/
│   ├── colab-training-cowork/SKILL.md # Agent 技能：Colab 训练闭环
│   ├── drive-model-library/SKILL.md   # Agent 技能：Drive 模型库管理
│   └── drive-renewal-migration/SKILL.md # Agent 技能：Drive 会员到期续约迁移
└── tests/
    ├── test_cowork_and_renewal.py     # Python 单元测试（邮件解析/续约/跨账号迁移/CLI）
    └── mcp-server.test.mjs            # MCP 协议与全链路集成测试
```

---

## 快速接入任意 AI Agent（MCP 配置）

### 通用 JSON 配置（Claude Code / Cursor / Windsurf / Cline 等）

```json
{
  "mcpServers": {
    "colab-cowork": {
      "command": "node",
      "args": ["/绝对路径/google-colab-cowork/tools/mcp-server.mjs"],
      "env": {
        "COLAB_COWORK_PYTHON": "python"
      }
    }
  }
}
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.colab-cowork]
command = "node"
args = ["E:/WorkSpace/code/Project/google-colab-cowork/tools/mcp-server.mjs"]
```

可选环境变量：
- `COLAB_COWORK_CONFIG`：自定义 `runtime-config.json` 路径（默认在用户缓存目录，永不写入仓库内）。
- `COLAB_COWORK_PYTHON`：指定运行 `tools/cowork.py` 的 Python 可执行文件。
- `GOOGLE_OAUTH_CLIENT_PATH`（或 `GOOGLE_CLIENT_ID` + `GOOGLE_CLIENT_SECRET`）：Google Cloud Desktop OAuth2 凭证路径（用于原生 Drive API v3 与 Gmail 会员邮件检测）。

---

## 首次初始化（CLI）

```bash
# 1. 环境自检
python -B tools/cowork.py doctor

# 2. 登录 Colab 账号（如需使用 Colab 算力）
pip install google-colab-cli keyring
python -B tools/colabx.py login acc1

# 3. 为 Google 账号授权 Drive v3 + Gmail 只读（用于模型库管理与会员到期检测）
python -B tools/cowork.py config-set --patch-json '{"googleOAuthClientPath": "/path/to/client_secret.json"}'
python -B tools/cowork.py drive-auth acc1
python -B tools/cowork.py drive-auth acc2

# 4. 如未授权 Gmail，也可手动登记或覆盖会员过期时间
python -B tools/cowork.py account-set-membership --account acc1 --expires-at 2026-12-30 --plan "Google One 2TB"
python -B tools/cowork.py account-set-membership --account acc2 --expires-at 2027-12-31 --plan "Google One 2TB"

# 5. 检查会员过期状态并预演跨账号迁移
python -B tools/cowork.py drive-renewal-check --warn-days 7 --json
python -B tools/cowork.py drive-migrate --dry-run --json

# 6. 确认无误后正式执行迁移（自动移至未过期账号并切换默认 Drive 配置）
python -B tools/cowork.py drive-migrate --execute --mode move --json
```

---

## 内置 MCP 工具一览（14 个）

| 工具名 | 说明 |
| :--- | :--- |
| `cowork_doctor` | 检查 Python、`colab`、`keyring`、`colabx`、Drive OAuth/`rclone` 与本地配置就绪状态 |
| `cowork_config_get` | 读取当前非敏感 `runtime-config.json` 配置 |
| `cowork_config_update` | 以 JSON patch 合并更新运行配置（自动过滤敏感字段） |
| `cowork_account_set_membership` | 设置/更新账号会员过期日期、套餐名、自动续订、邮箱、Drive 文件夹或 `rclone` remote |
| `cowork_colab_usage` | 查询已启用 Colab 账号的 CU 余额、费率与活跃实例 |
| `cowork_colab_run` | 在启用 Colab 账号上运行脚本（支持挂载 Drive、传文件、下载产出、自动停机核账与 `dry_run`） |
| `cowork_colab_stop` | 停止指定或全部 Colab 会话并核对余额 |
| `cowork_drive_quota` | 查询一个或多个账号的 Google Drive 总容量、已用、回收站与剩余字节 |
| `cowork_drive_list` | 列出指定账号与文件夹/模型库子目录文件清单 |
| `cowork_drive_init` | 一键初始化模型库标准子目录（`diffusion_models / text_encoders / loras / vae / checkpoints`） |
| `cowork_drive_upload` | 通过 Drive v3 resumable upload 上传任意大小的本地模型/文件（支持 `gdrive`/`rclone` 回退） |
| `cowork_drive_renewal_check` | 综合 Gmail 订阅邮件、账号配置与 Drive 配额检查会员过期时间，输出即将过期账号与推荐迁移目标 |
| `cowork_drive_migrate` | 将即将过期账号的 Drive 存储安全移动/复制到未过期账号（默认 `dry_run: true`，校验通过后才清理源） |
| `cowork_local_outputs` | 扫描本地产出目录，按 video/audio/image/record/document 五类保底返回最近产出 |

---

## 运行测试

```bash
npm test
# 或分别运行：
python -B -m unittest discover -s tests -p "test_*.py" -v
node --test tests/mcp-server.test.mjs
```
