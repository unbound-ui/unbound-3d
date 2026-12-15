# 联邦跨仓拓扑与级联直合协议（Autopilot 参考文档）

将当前凭证可访问的个人账号及全部组织下的关联仓库视为**同一个完整工程整体**。

## 1. 全账号动态仓库发现（零手工清单）

每当上游仓库合入默认分支（包括 `pengj-templates` 模板变更、公共基础库/子仓 API 破坏性变更、或共享 CI/工具链升级）：
1. 以最低 REST 额度消耗获取可访问仓库列表：优先读取已挂载的私有中枢清单（如私有中枢的 `config/repos.yaml`）或使用单次 GraphQL 查询（独立 5,000 点/小时桶），仅在缺失时才完整分页调用 `GET /user/repos?affiliation=owner,organization_member&per_page=100`（单会话复用结果，不重复拉取）。
2. **自动排除规则**：
   - 排除已归档仓库（`archived == true`）；
   - 排除 Fork 仓库（`fork == true`）及 `ci-worker*` CI 代理仓；
   - 排除可选忽略清单中明确跳过的实验性仓库。
3. **构建实时依赖拓扑图**：
   - 轻量探测候选仓库默认分支的声明文件：
     - 含 `.pengj-templates/manifest.json` → 依赖 `pengj-templates`；
     - 含 `.pengj-templates/subrepo.toml` / `.gitmodules` → 依赖对应子仓库；
     - 含 `Cargo.toml` / `package.json` 等构建清单 → 匹配同账号/组织内的 git/path 上游库依赖。
   - 按**拓扑序**分层排列（例如：`pengj-templates` → 共享基础库/框架仓 → 终端业务宿主仓）。

## 2. 级联更新与破坏性适配规则

- **上游先行、零下游兼容债**：上游先验绿合入默认分支；绝不在上游为了照顾下游而写临时兼容壳。
- **跨仓流水线预热（Interface-Ready Pre-warm）**：当上游核心公开接口/Schema 已在集成分支稳定（例如上游仅剩独立 UI 尾单或远程收尾阶段）时，允许提前拉起下游仓库的隔离分支与只读适配调研准备；上游默认分支一推进，立即 bump submodule/依赖并直接运行适配实现与验收，消除纯粹的跨仓串行等待窗口。
- **单仓独立有界子 Agent**：
  - 同一拓扑层的多个下游仓并行派发独立的 **下游传播子 Agent（Downstream Propagator）**（涉及 Dagu 本机节点时遵守串行排队）。
  - **模板级联（`pengj-templates` 变更）**：执行 `pengj-templates-cli update --sync-skills`（或等价同步），自动裁决 `needs_review` / `conflicted` 与破坏性模板变更，精准暂存（严禁 `git add .`），按目标仓 `manifest.json` 的 `commit_zh` 语言提交。
  - **上游 `pengjiaxusz/ci-worker` 合入即自动同步下游 Fork**：每当 `pengjiaxusz/ci-worker` 的 `main` 分支有新合入时，无需等待用户提醒，Agent 必须立即通过 `gh api repos/pengjiaxusz/ci-worker/forks --jq '.[].full_name'` 动态枚举全部下游 Fork，并调用 `gh api -X POST repos/<fork>/merge-upstream -f branch=main` 将其 100% fast-forward 同步至与上游 `main` 完全一致。
  - **基础库 / 子仓级联**：按 `subrepo-sync` 规范升级子模块指针或依赖版本，干净重构所有受破坏调用点（不留兼容壳），顺手清理旧临时规避代码。

## 3. 合入硬门禁与强制直合默认分支

无论是上游还是下游，每个仓库都必须通过同等硬门禁并**实际合并进各自默认分支**：
1. **独立 Code Review**：无阻断缺陷、无架构妥协补丁。
2. **远程验证全绿（`verify-routing`）**：
   - 已配置高性能 PC Dagu 节点（默认首选）→ 直接在 Dagu 跑完 Windows + 同机 WSL2 Linux 双环境全绿（见 `dagu` 技能），跳过慢速云端 CI（仅当仓库有 GitHub 硬分支保护要求 `ci/*` 时，才在 Dagu 绿灯后临合并前触发一次云端 CI）；
   - 未配置 Dagu（回落）→ 公开仓走原生 GitHub Actions CI，私有仓走同组织 `ci-worker` 回写的全部 `ci/*` Commit Status。
   - **严禁带红灯强行合并**。
3. **默认分支自适应、强制执行合并与合后核验**：
   - 通过 GitHub API 动态探测目标仓默认分支（如 `main`、`dev`，不写死 `main`）；
   - 优先使用仓库允许的线性合并方式（`rebase` 或 `squash`，仅当仓库仅允许 merge commit 时回退）；
   - **严禁止步于“已开 PR”或“CI 绿灯”**：必须实际调用合并接口 / `gh pr merge`，并**二次查询 PR 状态确认 `merged == true`**（默认分支 HEAD 已推进）且关联主 Issue 已 `CLOSED`（若未自动关闭则显式关闭）。
4. **故障隔离**：
   - 单个下游仓适配失败时，仅该仓子 Agent 进入有界修错与接力闭环，**不阻塞其他无关下游仓**；
   - 仅当某仓触发需要外部人工审批的 GitHub 硬分支保护错误或重试封顶仍未收敛时，才允许保留未合 PR 并在最终总结中明确列出。

## 4. 单向隐私隔离

当某个**私有**业务仓的痛点触发了**公开**上游库或 `pengj-templates` 的改造时：
- 发往**公开**上游仓库的 Issue、PR、Commit、ADR 与评论中，**严禁**泄漏任何私有业务仓的名称、业务细节、内部路径或凭据；
- 先将通用抽象落地至公开上游主分支，再切回私有下游仓完成消费与适配。