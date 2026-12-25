---
name: drive-renewal-migration
description: Use when the user asks an AI agent to check Google account membership expiration dates, detect expiring Google One / Colab Pro / Google AI Pro accounts, or migrate/move Google Drive storage from an expiring account to a healthy non-expiring account via the colab-cowork MCP server.
---

# Google Drive 会员到期续约与跨账号迁移（Google Colab Cowork MCP）

本 Skill 配套 **Google Colab Cowork MCP 服务器**（`colab-cowork`）的 Drive 续约功能使用：监控各 Google 账号的会员到期时间与 Drive 存储配额；当某个账号即将过期时，自动将其 Drive 存储安全迁移至未过期且剩余空间充足的健康账号。

## 会员过期时间获取机制（透明说明）

Google Drive API v3 的 `about.storageQuota` 本身仅返回容量上限与已用空间，不直接返回会员到期日期。因此系统按三层信号融合判定：
1. **Gmail 账单/订阅邮件自动识别**（推荐，需在 `drive-auth` 时保留 `gmail.readonly` 权限）：自动检索 Google One / Google Play / Google Payments / Google AI Pro / Colab Pro 的中英文订阅、续订、试用期或取消邮件，解析到期时间与自动续订状态。
2. **账号元数据登记/覆盖**（`cowork_account_set_membership`）：显式设置 `expires_at`（`YYYY-MM-DD`）或 `permanent: true`，适合家庭组、教育版、兑换码或未授权 Gmail 的账号。
3. **实时 Drive 配额校验**：实时查询每个账号的 `limit / usage / freeBytes`，确保目标账号不仅会员未过期，且剩余空间满足 `待迁移大小 × 1.05` 的安全余量。

## 标准续约迁移工作流（安全第一）

1. **检查会员状态与推荐目标**：
   - 调用 `cowork_drive_renewal_check`（可传 `warn_days: 7`、`refresh_gmail: true`）。
   - 若某账号 `status` 为 `unknown`，先提示用户授权 Gmail 只读或通过 `cowork_account_set_membership` 补充到期日期。
2. **先预演迁移计划（Dry-Run）**：
   - 调用 `cowork_drive_migrate`（默认 `dry_run: true`），核对源账号、目标未过期账号、文件数、总字节数与目标剩余空间。
3. **正式执行跨账号迁移**：
   - 确认计划无误后调用 `cowork_drive_migrate` 并传 `dry_run: false`、`mode: "move"`（或 `"copy"` 保留源文件）。
   - 默认采用 **Drive API v3 服务端零本地流量复制**：临时共享只读权限 -> 目标账号 `files.copy` -> 校验文件大小与 MD5 -> 撤销临时共享 -> 校验通过后才清理源文件（默认移入回收站，传 `permanent_delete: true` 才永久删除）；若遇到无法服务端复制的二进制文件，自动回退流式下载+续传上传；也支持 `rclone` 跨 remote 引擎。
   - 迁移全部成功后，默认自动将 `runtime-config.json` 的默认 `driveAccount` 与 `driveFolderId` 切换至目标账号，完成无缝续约交接。
