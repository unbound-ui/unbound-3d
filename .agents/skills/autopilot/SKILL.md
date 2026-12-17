---
name: autopilot
description: >-
  全自动端到端工程托管编排器：只需抛出痛点、目标或 `/qa-accept` 指令，自动完成实证调研、串行分片 QA 巡检（Q 档）、对抗式双代理 Grill（Griller ↔ Commander）、不停步 Wayfinder 寻路接力（C 档）、原型/基准验证、长期最优架构拍板、由 Planner 子代理自读技能并发起单次合批反向请示的 `to-spec`/`to-tickets` 规划、带步数压缩与二态检查点续跑协议（严禁输出人工停机哨兵或中途停下问人）的有界上下文子 Agent 并发实现、既有与非目标问题直接根治、独立审查、远程 CI 验收、强制直合默认分支、全账号关联仓库级联同步适配，以及 `wait-what` 风格极简交付总结。
disable-model-invocation: true
---

# Autopilot（全自动端到端工程托管编排器）

一次主动调用，只需抛出痛点、目标或 `/qa-accept` 巡检指令，即可全自动走完「实证调研 / 串行分片 QA 巡检（Q 档）→ 不停步 Wayfinder 寻路接力（C 档）→ 对抗式双代理 Grill（Griller ↔ Commander）→ 原型/基准验证 → 由 Planner 子代理自读技能并发起单次合批反向请示的 `to-spec` / `to-tickets` 规划 → 有界上下文子 Agent 并发实现与步数压缩/二态续跑 → 既有与非目标问题直接根治 → 独立审查 → 远程 CI 验收 → 强制直合默认分支 → 合后终验与水位线推进 → 全账号关联仓库级联同步适配 → `wait-what` 风格极简总结」完整闭环，无需人工中途操心。

## 核心原则

1. **实证先行（无调研无发言权）**：任何论断、性能猜测或方案取舍都必须由一手源码、官方文档或可运行原型/基准数据支撑；严禁凭直觉拍板。
2. **长期最优架构（零妥协 / 零兼容层）**：Agent 编码时代代码量不是问题，绝不因改动量大而妥协选次优方案；新功能暴露架构缺陷时直接根治重构。除生产数据库/持久化数据迁移外，**不写兼容层、不留废弃包装壳**，直接做干净的破坏性变更并联动更新下游。
3. **联邦仓库整体观**：把当前凭证可访问的个人及组织关联仓库视为一个整体。上游不为下游背兼容债；上游绿灯合入默认分支后，自动发现并级联更新/适配所有受影响的下游仓库，同样验绿直合各自默认分支。
4. **极薄指挥官 + 有界上下文接力**：主 Agent（Commander）仅维护精简状态面板与指针，将全部重型阅读、规划建单、编码、构建测试循环、独立审查、冲突变基与下游仓委派给有界上下文子 Agent（派单**只传目标 `SKILL.md` 路径与上下文指针**）。子代理须将完整日志/报告/交接文件外置落盘至 `~/.cache/autopilot/<run-slug>/`（跨回合持久化、零仓库污染；或 PR/Issue 评论），仅回传 **≤ 15 行固定 5 态结构化回执**（仅豁免 `Planner` 单次合批反向请示与 `Griller` 对抗拷打）；事中 `handoff` 接力、老化上限与 `SPEC_INVALIDATED` 硬回退细则见 `references/subagent-relay.md`。
5. **严禁人工停机与严禁客套早停铁律**：日常技术选型、架构重构、接口破坏性变更、QA 修复、重试自愈与 `S3` 取舍一律依据既有设计 Token/ADR 与实证自主拍板，**绝不打断用户提问**，**严禁输出 `AUTOPILOT_BLOCKED_HUMAN` 或任何 `HUMAN` 停机哨兵**。严禁在仍有未合 PR 或待修缺陷时以“如需继续推进，我可以直接启动第 N 波……”等客套话术停下问人——只要任务尚未 100% 合并终验完工，必须外置检查点并在末行裸输出 `AUTOPILOT_CONTINUE:<step_fingerprint>` 等待自动续跑。
6. **全链路唯一出单铁律（禁直出零散裸 Issue）**：除极小单行 typo/笔误外，**全部需求与 QA 缺陷一律统一走 `to-spec` → `to-tickets` → `implement-spec`**（全部由全新上下文 **Planner** 子代理执笔，严禁在主上下文建单）。
   - **禁止零散裸 Issue**：严禁在 QA 分片巡检或零星排查中每批建零散裸 `bug` / `feat` Issue。
   - **QA 草稿 Spec 原地归集**：在 QA 分片巡检阶段，首次发现缺陷时建立**唯一 1 份 `Backlog` 草稿 `spec` Issue**（`gh-issue-ops.mjs create-issue --draft`），后续每批巡检结论原地追加至该草稿 `spec`（归集期用 `verify-issue --draft` 校验）；全批测完经对抗式 Grill 收敛后，派发 `Planner` 完成 `to-spec` 定稿与 `to-tickets` 拆单（不带 `--draft` 通过 `verify-spec`）。
   - **强制 Issue 原地规范化与写前本地预检门禁**：动工建分支前，无论 A/B/C/Q 档，主 Issue（特别是用户传入的随手想法 Issue）必须通过 `gh-issue-ops.mjs create-issue` 创建（零网络写前本地 Fail-Fast 预检；子单传 `--sub-ticket`，未定稿 QA 草稿才传 `--draft`）或**原地规范化**——重写约定式标题（极小 A 档 `<type>(<scope>): <简明标题>`；B/C/Q 档 `spec(<scope>): <简明标题>`）、结构化正文（在文末 `## 原始想法` 原样保留原话，正文除原型代码块与 `## 补充说明`/`## 原始想法` 外禁含具体源码文件路径）、贴受管标签（`ticket:<type>` / `bug` / `spec`）、指派 `--assignee @me` 并切至 `In progress`，同时通过 `gh-issue-ops.mjs verify-issue --issue <N> --expect-status "In progress"` 校验（创建、认领、推进 Issue 均必须指派 `@me`）。注意：所有 `ticket:*` 工单正文必须包含 `## What to build` 与 `## Acceptance criteria` 两节（子单另需 `## Parent`），推荐直接使用 `gh-issue-ops.mjs create-ticket`（`--title`、`--what`、`--criteria`、可选 `--parent`）一步组装合规正文、过本地预检、指派 `@me` 并设置 Project Status，避免手拼 heredoc 或临时文件。
7. **强制直合默认分支门禁（严禁止步于未合 PR）**：创建 PR、转为 Ready for Review、甚至 CI 跑绿都**不算完工**。主仓库 PR 及所有未受硬保护阻断的下游 PR **必须实际合并进各自默认分支**，并经二次核验确认 `gh pr view <N> --json state,mergedAt -q '.state == "MERGED"'`（或 REST API `.merged == true`）、主 Issue 已 `CLOSED` 且原生状态为 `Done`、且通过 `gh-issue-ops.mjs verify-issue --issue <N> --expect-status Done`（或 `verify-spec --spec <N>`）；仅当遇到需要外部人工审批的 GitHub 硬分支保护或触发硬熔断时，才允许保留未合并 PR 并上报。
8. **既有问题与非目标缺陷直接根治（严禁只报不修）**：排查、测试或巡检过程中顺路发现的**任何既有缺陷、基线测试红灯、工具链/IPC 阻断或上游子仓库问题，一律直接根治并验绿合入**，绝不允许只汇报不修复：
   - **严禁借口搁置**：**严禁以“属于 `main` 既有问题 / 与本次改动无关 / 留待后续工单”为由只汇报不修复**或推给 Backlog 吃灰。
   - **简单/局部问题**：直接在当前分支顺手一并根治并验绿。
   - **复杂/跨模块或上游子仓库问题**：归集进当前主 Spec（或派发 `Planner` 按 `to-spec` → `to-tickets` 在上游仓建立规范 Spec/工单，经 `verify-issue` / `verify-spec` 校验）并派发有界子 Agent 彻底根治、验绿并合并进默认分支（涉及上游子仓库时严格按单向隔离先修合子仓，再同步父仓指针）。
   - **后续建议归主代理自评与 ADR 自主复审铁律（严禁把常规建议甩给人就 `AUTOPILOT_DONE`）**：执行中浮现的任何后续建议或非缺陷改进，默认都是**给主代理（Commander）的建议，而非给人类用户的建议**。当执行中确实沉淀出未决后续建议或潜在 ADR 冲突时，输出 `AUTOPILOT_DONE` 前派发全新上下文 **Evaluator（独立评估子代理）** 评估其投入产出比、改动面与架构收益（若零遗留建议且无 ADR 冲突则直接跳过 `Evaluator` 收口）——即使评估触及既有 **ADR** 约束，也无需人类参与，直接由子代理自主评估该 ADR 是否过时、是否值得修订或替代。凡评估值得做且非颠覆定位的改进，必须直接排入实现、验绿合入默认分支（同步更新/替代对应 ADR）后再完工；不值得做的直接驳回舍弃。**唯有真正大规模或颠覆项目核心定位的建议**（例如：在 ADR 明确限定“保持轻量、不塞入 3D 引擎”的 UI 框架中提议支持 PBR/3D 引擎）才属于给人类参考的后续建议（记录 `spec` `Backlog` 并在阶段 4 列出）。
9. **步数压缩 4 条规则（完整细则见 `references/subagent-relay.md` 第 3 节）**：
   - **聚合脚本优先（Batching-First）**：批量建单与整波合并 PR + 核验 `MERGED` + 关单必须走**单次带 `set -e` 聚合脚本**；派发整波子代理与 `conversations:read` 强制同回合并发。
   - **短生命周期有界槽位池（4–5 槽位）+ 跨技能隔离**：每波并发限 **4–5 槽位**，保留 `implement-spec` 1 单/1 轮 1 全新上下文隔离，**跨技能角色（尤其是 `Griller` 与 `Planner`）严禁混用槽位**；调研拆 2–3 包、QA 分片 3–5 批（各角色复用上限、禁复用清单与工具经济性护栏见 `references/subagent-relay.md` 第 3 节）。
   - **推送前强制 `rebase`**：实现/修复子代理在 `git push` 开 PR 前必须先 `git fetch && git rebase` 到目标分支最新 tip。
   - **同边界与纯文档收口合包**：按 `to-tickets` 规则，同 crate / 同 `giant_file_locks` / 同类配置文件小改动合包为 **1 张工单**，纯 ADR/`GLOSSARY.md` 同步默认并入最后一张实现工单。

## 全自动覆写契约（子代理自读技能 + 反向请示主代理）

所有底层原子技能（`wayfinder`、`six-thinking-hats`、`grilling`、`grill-with-docs`、`qa-accept`、`repo-hygiene`、`visual-boards`、`research`、`prototype`、`to-spec`、`to-tickets`、`implement-spec`、`diagnosing-bugs`、`code-review`、`template-sync`、`subrepo-sync`、`dependency-migrate`、`handoff`、`verify-routing`、`dagu`、`pr`、`tdd`、`wait-what`）保持独立不变，供用户随时手动调用。当 `autopilot` 编排调度它们时：
- **指针派单 + 首步自读铁律**：主代理派单**只传目标 `SKILL.md` 路径与上下文指针**，严禁在提示词中转述/复述技能细则，也严禁跳过子代理亲自在主上下文建 `wayfinder:map`/Spec/工单。子代理首步必须完整实读目标 `SKILL.md`，复用其产物格式、确定性脚本（`gh-issue-ops.mjs`、`pengj-templates-cli`）、标签/原生 Status 规范与验证路由。
- **规划/决策类技能 → 重定向为向主代理反向请示（Reverse Check-in）**：`autopilot` 覆写面向人类的 HITL 停步，并将规划/决策类技能（`wayfinder:map`、`to-spec`、`to-tickets`）的确认点**重定向为向 Commander 反向请示**。`Planner` 合并执行 `to-spec` + `to-tickets` 时采用**单次合批反向请示**：读完两份技能后，一次性向 Commander 呈报「测试接缝（seams）+ Spec 7 节骨架（若 Grill/Prototype 有产出，须在 `## 实现决策` 下包含 `### 硬约束与不变量` 与 `### 已否决方案及原因`）+ 拟拆工单表（标题/标签/阻塞边/同边界合包理由）」，获批后再以单次聚合脚本完成建单、原生挂链与 `verify-spec`。
- **执行类技能 → 首步实读，遇边界/歧义再反向请示**：执行类子代理（`implement-spec`、`tdd`、`code-review`、`qa-accept` 等）首步完整实读对应 `SKILL.md` 后自主推进，仅在遇到未决边界或歧义时向主代理发起反向请示。
- **不停步流转覆写**：`autopilot` 显式覆写“制图后停下”、“每会话仅解一单”、“止步于工单就绪”以及“止步于 PR Ready for Review”的约束（硬熔断除外）。

## 二态检查点自动续跑协议（外部看门狗契约）

为跨平台单回合步数上限实现无限续航，并杜绝中途截断、上下文压缩失忆与死循环：

1. **软预算波次边界主动交棒**：严禁等到撞死平台硬步数上限（如 120 步）被截断；每完成 **1–2 个大阶段**或感知剩余步数不足（如收到步数余量提醒 / 余量约 15–20 步）时，**停止开启新波次**，先收口当前波次并外置检查点，主动结束本回合。
2. **干净事务边界硬要求**：仅在当前波次**无活跃后台子代理**、阶段结论与合并结果均已落盘后，才允许输出续跑哨兵。
3. **外置检查点防上下文压缩失忆**：输出续跑哨兵前，按 `references/subagent-relay.md` 第 4 节字段清单将精确恢复指针写入主 Spec Issue 检查点评论或 `~/.cache/autopilot/<run-slug>/checkpoint.md`；收到 `"继续"` 后**首步读取检查点恢复**。
4. **严格二态哨兵格式（禁 `HUMAN` 哨兵、禁漏发哨兵）**：每次 Autopilot 回合结束时，必须且只能将以下二态之一作为**回复的最后一行独占输出**（前后不得附加标点、列表符、加粗、引号或代码块包裹，以便外部脚本精确正则匹配）：
   - `AUTOPILOT_CONTINUE:<step_fingerprint>` — 当前波次已干净收口并外置检查点（只要仍有**任何未合并 PR**、**任何待修缺陷**或**待推进的下一波**，均必须输出本哨兵），等待自动续跑（例如 `AUTOPILOT_CONTINUE:spec=305,wave=2,done=1270+1271,next=wave3`）。
   - `AUTOPILOT_DONE` — **仅当**全部 PR 已验绿并实际 `MERGED` 进默认分支、全部已发现缺陷已根治合并、全部 Issue 已 `CLOSED` + `Done`、且合后终验与下游级联 100% 完成时才允许输出。
   - **四条硬红线**：**严禁**输出 `AUTOPILOT_BLOCKED_HUMAN` 或任何带 `HUMAN` 的停机标记；**严禁**漏输出末行哨兵；**严禁**以“如需继续推进，我可以直接启动第 N 波……”等询问话术结束回合；**严禁**在仍有未合 PR 或待修缺陷时提前输出 `AUTOPILOT_DONE`。
5. **配套外部看门狗脚本契约**：外部看门狗在检测到 `AUTOPILOT_CONTINUE:<step_fingerprint>`（乃至误输出的旧 `HUMAN` 标记或未收口询问句）时，均在冷静等待后自动发送 `"继续"` 恢复推进；仅在检测到 `AUTOPILOT_DONE` 时立刻自动停止刷新与续跑。

## 渐进式参考文档（按需读取）

- **实证先行、对抗式 Grill、原型/基准裁决、既有问题直接根治与熔断边界**：[references/decision-and-evidence.md](references/decision-and-evidence.md)
- **子 Agent 角色矩阵、固定槽位池、跨技能槽位隔离、反向请示、步数压缩、QA 分片/复用、漂移回派变基与有界上下文接力协议**：[references/subagent-relay.md](references/subagent-relay.md)
- **全账号动态仓库发现、依赖拓扑与级联直合协议**：[references/cross-repo-topology.md](references/cross-repo-topology.md)

## 自适应四档执行状态机

### 阶段 0：强制实证进场与直通车分流
1. **已定稿 Spec 直通车（Pre-planned Fast Path）**：若入口已明确指向通过 `verify-spec` 的已定稿 Spec 与 `Todo` 子工单（且关联 ADR / 术语已锁定），直接跳过 `Scout`、阶段 1 的 `Research / Griller / Planner`，由主代理直接创建集成分支进入 **阶段 2**（实现 Worker 在各自 worktree 内按需直读仓库规范与源码）。
2. 其余场景拉起全新上下文的 **侦察子 Agent（Scout）** 读取目标仓库 `AGENTS.md`、`GLOSSARY.md`、相关 ADR、问题代码路径与 `verify-routing` 环境分级，将精炼事实写入 `~/.cache/autopilot/<run-slug>/` 持久化笔记（若为 `/autopilot /qa-accept` 或 `/qa-accept --auto`，直接进入 **Q 档**）。若入口涉及仓库卫生巡检、12 小时停滞分支/PR/Issue 整理或 `ci:main-red` 主干红灯自愈，首步直接调用 `node .agents/skills/repo-hygiene/scripts/repo-hygiene-scan.mjs --json` 一次性获取全量分级清单（自动闭环 P0/P1/P2，保留 P3 交用户决策，不触碰 `ignored` 项）。
3. 按复杂度与不确定性自动分流至四档之一：

| 档位 | 命中条件 | 执行路径 |
| :--- | :--- | :--- |
| **A 档（极小清晰改动）** | 极小单行 typo/笔误，或单一切片可闭环、根因已实证且零方案分歧（非极小改动优先走 `to-spec` → `to-tickets`） | 原地规范化/建主 Issue（`create-issue` / `verify-issue --expect-status "In progress"`）与分支 → 实现子 Agent（`tdd`）→ 独立 `code-review`（+ 修复）→ 远程验证（`verify-routing`）→ 强制直合默认分支并验 `verify-issue --expect-status Done` → 下游级联 |
| **B 档（明确中大型需求）** | 目标清晰但需多切片并发、架构重构或存在 ≥2 个候选方案 | 调研（遇分歧强制先跑原型/基准）→ 对抗式 Grill（`Griller ↔ Commander`）→ 全新 **Planner**（`to-spec` + `to-tickets` 单次合批反向请示 → `gh-issue-ops.mjs verify-spec --spec <N>`）→ 并发实现与合并 → 独立 `code-review`（+ 修复）→ 远程验证 → 强制直合默认分支 → 下游级联 |
| **C 档（迷雾/大型架构变更）** | 问题边界模糊、涉及多维架构博弈或跨仓演进 | 不停步 `wayfinder` 接力（全新 **Planner** 绘制 `wayfinder:map` + 循环推进 `research` / `prototype` / `grilling` / `task` 直至迷雾清零）→ 对抗式 Grill → 无缝转入 **B 档**（全新 **Planner** `to-spec` + `to-tickets` → `implement-spec`）→ 强制直合默认分支 → 下游级联 |
| **Q 档（QA 巡检驱动档）** | 通过 `/autopilot /qa-accept` 或 `/qa-accept --auto` 触发 | 极薄总控 + 串行分片 QA 子代理（3–5 批，物理显卡实机零破坏隔离）→ 唯一 `Backlog` 草稿 `spec` 原地归集（`--draft`）→ 对抗式 Grill（`Griller ↔ Commander`）→ 全新 **Planner**（`to-spec` 定稿 + `to-tickets` 单次合批反向请示 → 不带 `--draft` 通过 `verify-spec`）→ `implement-spec` 并发修复与统一合并 → 合后终验与水位线推进 → 下游级联 |

### 阶段 1：自主规划、对抗式 Grill 与实证决策

#### 1.1 Wayfinder 全自动不停步接力协议（C 档）
进入 **C 档** 时，`autopilot` 显式覆写 `wayfinder` 的全部 **4 处停步点**（“只做规划不直接施工”、“制图后停下”、“每次会话绝不解决超过一张工单”、“`grilling`/`prototype` HITL 停步”）：
1. 派发全新上下文 **Planner 子代理**（只传 `wayfinder/SKILL.md` 路径与上下文指针；Planner 首步自读技能并向 Commander 发起反向请示确认后再发布）绘制 `wayfinder:map` 与首批子工单，发布后**不停步**，立即进入持续前沿循环直至 `Not yet specified` 全部毕业且所有子工单关闭：
   - **`wayfinder:research`** → 并发 **调研子 Agent（Researcher）**（按模块打包为 2–3 个研究包），将带引用结论沉淀至一次性 `research/<name>` 笔记/分支；
   - **`wayfinder:prototype`** → **原型子 Agent（Prototyper）** 构建一次性 Spike / Benchmark（重型编译与基准按 `verify-routing` 路由至 Dagu 或远程 CI）并记录量化证据；
   - **`wayfinder:grilling`** → 触发下方**对抗式双代理 Grill（`Griller Subagent ↔ Commander`）**（严禁在同一上下文内自问自答）；
   - **`wayfinder:task`** → **AFK 任务子 Agent** 独立完成前置解锁动作并记录产出事实（仅命中硬熔断时暂停上报）。
2. 每完成一张工单即发布解决评论、关闭工单、向 `Decisions so far` 追加指针、毕业新清晰的迷雾，并立刻派发下一波前沿工单。
3. 迷雾清零且全部决策工单关闭后，无缝派发全新 **Planner** 进入 `to-spec` + `to-tickets` → `implement-spec` 并发实现与强制直合。

#### 1.2 串行分片 QA 巡检与唯一草稿 Spec 归集（Q 档）
进入 **Q 档**（`/autopilot /qa-accept` 或 `/qa-accept --auto`）时：
1. 严格执行 `qa-accept` 的 5 段式编排骨架与物理显卡实机零破坏安全红线（隔离 worktree、共享 `CARGO_TARGET_DIR` + `bque` 排队、Windows 共享 target 禁 `sccache`、物理显卡实机 GPU 与云端桌面热机 Lavapipe 自动切换）。
2. 将验收范围切分为 **3–5 个串行批次**，逐批派发有界 **QA 分片子 Agent** 执行，主上下文保持极薄。
3. **严禁每批建零散裸 `bug` Issue**：首次发现缺陷时建立**唯一 1 份 `Backlog` 草稿 `spec` Issue**（`gh-issue-ops.mjs create-issue --draft`，`spec(<scope>): ...`），后续每批发现的缺陷与日志/截图证据原地追加至该草稿 `spec`。
4. 全部批次巡检完成后，对归集完成的草稿 `spec` 执行**对抗式双代理 Grill**，锁死根因聚类、无冲突文件边界与验收门禁，随后派发全新 **Planner**（严禁复用 `Griller` 槽位）经单次合批反向请示完成 `to-spec` 定稿与 `to-tickets` 拆单（不带 `--draft` 通过 `verify-spec`）。

#### 1.3 对抗式双代理 Grill 协议（`Griller Subagent ↔ Commander`）
在 **B / C / Q 档**（以及任何存在方案歧义的决策点），用双代理对抗消除确认偏误且不中断全自动流水线：
1. 主代理（Commander）拉起全新上下文的 **Griller 子代理**（只传 `grilling/SKILL.md` 或 `grill-with-docs/SKILL.md` 路径与草稿 `spec`、调研笔记、ADR、`GLOSSARY.md` 指针）。
2. Griller 首步实读技能并以严苛 Staff Engineer 视角按需实读源码与文档，每轮向主代理批量抛出 **3–5 个最尖锐的未决决策问题**（严禁逐题单问，每题附代码实证与明确推荐选项）。
3. 主代理基于全局上下文、已关闭的 Research/Prototype 实证与 ADR/GLOSSARY 约束逐条果断作答（严禁为回答 Grill 下场读大段源码），并通过 `send_message` 回传给**同一个 Griller**。
4. 最多 **2–3 轮**收敛至 Griller 输出哨兵标记 `GRILL_CONVERGED` 及结构化**《拷打裁决纪要》**（已决方案、淘汰方案与理由、ADR/GLOSSARY 更新项、残余约束），以指针交给全新 **Planner** 子代理。
5. 严禁因 `S3` 审美或常规设计权衡停下等待人工拍板；一律依据既有设计 Token、ADR 与实证自主裁决，若步数余量不足则外置检查点并输出 `AUTOPILOT_CONTINUE:<step_fingerprint>`。

#### 1.4 顾问团、原型基准与 Planner 委派建单
- **多视角顾问团（`six-thinking-hats`）**：在 **B / C 档**遇到复杂问题、产品体验痛点、跨角色权衡或迷雾需求需要跳出单一工程视角彻底梳理透彻时，主动调用 `six-thinking-hats` 技能召开真正的德博诺平行思维会议（自动在专属 GitHub Issue 中逐帽留档并在蓝帽收口后自动关闭），直接以会议结论输入 Grill / Spec / ADR 拍板。
- **量化原型**：凡存在 ≥2 个可行方案且涉及性能、内存、接口演进或边界行为差异时，必须先派 **原型子 Agent（Prototyper）** 做一次性 Spike / Benchmark（重型编译与物理显卡实机性能按 `verify-routing` 路由至远程 CI 或 Dagu），以量化数据拍板。
- 概念与不可逆权衡落定时，同步更新 `GLOSSARY.md` 并起草/替代对应 ADR。
- **Planner 单次合批反向请示与发布**：拉起全新上下文的 **Planner 子代理**（严禁复用 `Griller` 槽位），只传 `to-spec/SKILL.md` + `to-tickets/SKILL.md` 路径与《拷打裁决纪要》/调研/ADR 指针。Planner 首步实读两份技能，一次性向 Commander 发起**单次合批反向请示**（呈报测试接缝 + Spec 7 节骨架含 `## 实现决策` 下的 `### 硬约束与不变量` 与 `### 已否决方案及原因` + 拟拆工单表含标题/标签/阻塞边/同边界合包理由）；获批后，Planner 用**单次聚合脚本**调用 `gh-issue-ops.mjs` 完成批量建单（`create-issue --sub-ticket` 写前本地预检）、原生父子/阻塞绑定与 `Todo` 流转，并执行 `verify-spec`（不带 `--draft`）确认 100% 完整。

### 阶段 2：有界上下文实现、既有问题直接根治与远程验收
- 创建集成分支（或按严格无交集文件边界并发独立 PR 分支），同回合并发派发 **固定槽位池（Worker Pool）实现子 Agent**（只传目标 `SKILL.md` 路径与工单指针；独立 worktree、`tdd`、真正动工时切 `In progress`），要求每个子代理首步实读技能并在 `git push` 开 PR 前强制执行 `git fetch && git rebase` 至目标分支最新 tip。
- 同回合并发 `conversations:read` 收齐整波结果：无冲突或可快进的分支优先由主代理通过**单次聚合合并核验脚本**直接并入集成分支（仅存在三方冲突或复杂编排时才拉起 **Merger** 子代理）；同仓低耦合、总量不超单个上下文窗口的连续切片允许合并派发给同一 Worker 连续落盘。首次合并后立即开启 Draft PR（关联关闭父 Spec 与全部子工单），并通过 `send_message` 立刻复用空闲**同角色**槽位领取新解锁的前沿工单。
- **主干漂移冲突回派纪律**：合并期间若 `main` 漂移导致 PR 冲突，主代理直接通过 `send_message` 向对应修复/实现子代理发回溯消息执行变基与复验，**严禁主代理下场手解代码冲突**。
- 强制执行**既有问题与非目标缺陷直接根治**（见 `references/decision-and-evidence.md`）：排查、实现、测试或审查过程中顺路发现的**任何既有缺陷、基线测试红灯、工具链/IPC 阻断或上游子仓库问题，一律直接根治并验绿合入**（严禁以“属于 `main` 既有问题 / 与本次改动无关 / 留待后续工单”为由只汇报不修复）。
- 强制执行**计划级硬伤硬回退（`SPEC_INVALIDATED`）**（见 `references/decision-and-evidence.md` 与 `references/subagent-relay.md`）：若一手代码实证推翻 Spec 核心前提或破坏并行工单边界，实现子代理立即停手（严禁就地魔改绕过 Spec）、实证落盘 `~/.cache/autopilot/<run-slug>/` 并回传 `SPEC_INVALIDATED`；主代理挂起本波新派单，退回阶段 1 原地修订 Spec/工单并重跑 `verify-spec`，清理集成分支受污染提交，且受跨回合持久化的 2 次防抖动上限约束（第 2 次强制 Spike/C 档实证，第 3 次按单点硬阻断隔离）。
- 任何子 Agent 命中重试次数/任务膨胀/阶段切换阈值或**无报错槽位老化上限**时，强制触发 **`handoff` 接力**或换新槽位（见 `references/subagent-relay.md`）；若感知主代理步数余量紧张，严格在波次边界按**二态检查点自动续跑协议**收口交棒。
- 全部工单合入后将 Spec 与工单切为 `In review`，由独立 **审查子 Agent（Reviewer）** 执行 `code-review` 与架构健康度门禁，再派/复用 **修复子 Agent（Fixer）** 一次性清零所有问题。
- 严格按 `verify-routing` 完成远程验证（已配置高性能 PC Dagu 节点时，研发验证与最终验收默认全走 Dagu Windows + 同机 WSL2 Linux，直接跳过慢速云端 CI，仅当仓库存在 GitHub 硬分支保护要求 `ci/*` 时才在 Dagu 全绿后临合并前触发一次云端 CI；未配置 Dagu 时回落公开仓原生 GitHub Actions CI 或私有仓同组织 `ci-worker`）。**严禁带红灯强行合并**。

### 阶段 3：强制直合默认分支、合后终验与联邦下游级联
- **主仓库硬性合入门禁**：
  1. **合前强制视觉门禁核验**：凡改动命中 `.github/visual-manifest.toml` `ui_paths` 的 PR，合前必须核验 `gate.yml` 视觉交付门禁绿灯（已通过 `gh >= v2.107.0 --attach` 附省流量原生 `user-attachments` 媒体——WebP `q=82–85` 目标 `< 300 KB`、硬上限 `1 MiB`，或高压缩 H.264 MP4 `libx264` + `yuv420p` + `CRF 28` + `15–20fps` + `+faststart`、`<= 20s`、目标 `< 1.5 MiB`、硬上限 `4 MiB`，PR 诊断图仅在明确要求无损像素级比对时可特例附 PNG——或显式声明 `[skip-visual: <理由>]`）。将 PR 转为 Ready for Review，按目标仓库允许的线性合并方式（优先 `rebase` / `squash`，仅仓库限制时回退 `merge`）**实际执行合并进默认分支**；整波多 PR 合并与核验关单使用带 `set -e` 的单次聚合脚本完成。
  2. **父 `spec` 关单前强制视觉收口与 `visual-boards` 画廊委派（涉及 UI 时）**：涉及 UI/视觉改动合入默认分支或父 `spec` 关单前，必须发布 1 条 4 段式**《视觉收口简报》**评论——① 核心效果演示（1 句话 + 经 `gh >= v2.107.0 --attach` 上传的端到端高压缩 H.264 MP4 `libx264`、`yuv420p`、`CRF 28`、`15–20fps`、`+faststart`、`<= 20s`、目标 `< 1.5 MiB`、硬上限 `4 MiB` 裸链接独占一行，或 WebP `q=82–85` 目标 `< 300 KB`、硬上限 `1 MiB`）；② 观测盲区 / 待**物理显卡实机（L4 硬件实机）**验证清单（无物理显卡依赖项时明确写“无”）；③ 已知残余 S2/S3 瑕疵；④ 下一步规划候选（2–3 项）——并在仓库启用 `visual-delivery` / `visual-boards` 时**统一委派 `visual-boards` 原地更新常驻视觉画廊**（经 `sync-visual-board.mjs --qa-checked` 全展开纯展示、零工程元信息噪声）。**严禁**再手写 `<details>` 折叠面板刷新总览 Issue（旧版折叠面板刷新规范已彻底废除）。
  3. **合后强制核验与合并关单防呆**：**严禁将 `gh pr merge` 与 `gh issue close` / `set-status Done` 拼在同一条未设 `set -e`（或等价错误中止）的命令链中**；必须先执行合并并经 `gh pr view <N> --json state,mergedAt -q '.state == "MERGED"'`（或 REST API `.merged == true`；注意 `gh pr view --json` 不含 `merged` 字段）确认默认分支 HEAD 已推进后，才允许执行 Issue 关闭与 `set-status Done`。随后确认主 Issue 状态为 `CLOSED`（若关闭关键词未自动关闭则显式关闭）、原生 Status 已切为 `Done`，并运行 `node .agents/skills/setup-matt-pocock-skills/scripts/gh-issue-ops.mjs verify-issue --issue <N> --expect-status Done`（B/C/Q 档运行 `verify-spec --spec <N>`）通过。**主 PR 仍处于 OPEN 或 `verify-issue`/`verify-spec` 未通过时严禁进入阶段 4 汇报**（除非命中需要外部人工审批的硬分支保护）。
- **Q 档合后终验与水位线推进**：全部修复 PR 合并进默认分支后，执行合后终验（优先通过 `send_message` 复用已完成槽位以节约会话额度），清理临时 worktree/DAG，确认 100% 绿灯后再推进 QA 水位线。
- **联邦下游级联（强制 DAG 清账门禁）**：若本次合入涉及 `pengj-templates` 或任意上游库/子仓库，立即触发**联邦下游级联**（见 `references/cross-repo-topology.md`）：**级联前强制运行** `node .agents/skills/autopilot/scripts/discover-dependents.mjs --upstream <owner/repo> --markdown` 生成全账号 DAG 级联清账表（自适应各仓真实 `default_branch`），按拓扑序逐仓拉起独立子 Agent 执行 `dependency-migrate` / 同步 / 破坏性适配 / 审查 / CI 验收，并**逐仓执行合并 + 核验 `state == "MERGED"`（或 REST `.merged == true`）** 进各自默认分支；清账表中全部受影响活跃仓均完成升级合入或显式记录豁免后，方允许结案输出 `AUTOPILOT_DONE`。

### 阶段 4：最终交付总结（`wait-what` 风格）与二态哨兵收口
严格按照 **`wait-what` 技能风格**撰写收尾总结：先给清晰上下文、使用简明受控技术语言（ASD-STE100 风格）并统一使用仓库 `GLOSSARY.md` 中的通用术语。必须满足以下 4 条硬要求：
1. **开头直明目标**：首句先说明本次任务要达成的目标是什么，防止对话过长导致用户第一眼不知道在干什么。
2. **只说重点并交代自评闭环，不写实现细节**：交代核心结果（含 QA 巡检/下游级联结果）；凡本轮自主评估过后续建议或 ADR，必须简明列出**① 评估了什么（含涉及的 ADR）、② 评估结论是什么（采纳执行 / 驳回放弃 / 判定为重大留给人）、③ 实际改了什么（含 ADR 修订与合入 PR）**；面向人类的后续建议栏**仅保留真正大规模/颠覆核心定位的重大建议**（常规建议严禁甩给人）；**不写**实现过程、改动文件明细与排错细节。
3. **必填主 PR 与主 Issue，不列子项**：必须明确写明**合并了哪个主 PR**（进默认分支）与**关闭了哪个主 Issue**（附编号/链接）；**不要列出子 Issue 和子 PR**。
4. **末行二态哨兵与退场自检**：结束本回合前必须逐项核对——是否全部 PR 已 `MERGED`、全部已发现缺陷已根治合入、全部归属主代理的后续建议已完成子代理评估（值得做的已实施合并）、且合后终验/下游级联全部完成？若**全部完成**，在最后一行裸输出 `AUTOPILOT_DONE`；若**仍有未合 PR 或剩余待办**，必须先外置检查点并在最后一行裸输出 `AUTOPILOT_CONTINUE:<step_fingerprint>`——**严禁**输出 `AUTOPILOT_BLOCKED_HUMAN`、**严禁**漏发哨兵、**严禁**以“如需继续推进……”停下问人。