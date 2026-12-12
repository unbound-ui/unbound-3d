---
name: qa-accept
description: >-

  通用 Agent 自动化验收与自愈工作流：串联 L1/L2 单元测试、L3 无头/GPU 渲染回归与 L3.5 云端 Windows 2025 双屏真桌面验收（Lavapipe + VDD 1080p 副屏 + live-desktop 实时 /screenshot、/uia 控件树、/burst-shot 连拍与热工作区增量重编），支持单独手动模式（分片巡检 → 唯一草稿 Spec 归集 → 拆单停在人工审阅）与 `/autopilot /qa-accept`（或 `/qa-accept --auto`）Q 档全自动闭环，内置真机零破坏安全红线与防假绿铁律。
  Triggers: /qa-accept, qa-accept, 自动化验收, 桌面验收, 视觉验收, 批量自愈.

---

<!-- PENGJ_TEMPLATE_START -->

# QA Accept — 通用四级验收、分片编排与真机安全红线

面向所有桌面 GUI、图形渲染、安装器与系统工具项目，在物理真机（Dagu）或云端 CI 中完成从逻辑单测到离屏/真桌面交互的端到端验收，杜绝假绿与工作区误伤。

## 1. 调用模式与正交职责

- **单独调用 `/qa-accept`（默认手动模式）**：执行「极薄总控 + 串行分片 QA 子代理（3–5 批）+ 唯一 `Backlog` 草稿 Spec 原地归集 + `to-spec` / `to-tickets` 拆单」，随后**停在工单就绪供人工审阅**（不擅自开工修复与合入）。
- **组合调用 `/autopilot /qa-accept`（或 `/qa-accept --auto`）**：自动激活 **`autopilot` Q 档**全自动闭环——在上述分片巡检归集完成后，自动衔接对抗式 Grill（`Griller ↔ Commander`）、`implement-spec` 并发修复、统一合入默认分支、合后终验与 QA 水位线推进。

## 2. 通用 5 段式 QA 编排骨架

1. **第 1 段 — 水位线与分片规划**：读取 QA 水位线与变更范围，将巡检任务切分为 **3–5 个串行批次**（既隔离上下文，又防止触及子代理会话上限）。
2. **第 2 段 — 串行分片 QA 子代理巡检**：按批次依次拉起全新上下文的 QA 分片子代理覆盖 L1/L2、L3 与 L3.5/L4 目标，每批仅向极薄总控回传结构化缺陷实证与工件指针。
3. **第 3 段 — 唯一草稿 `spec` 原地归集（禁建零散裸 Issue）**：**严禁**每批建零散裸 `bug` Issue；首次发现缺陷时建立**唯一 1 份 `Backlog` 草稿 `spec` Issue**（`spec(<scope>): ...`），后续每批发现的缺陷、复现命令与截图证据原地追加至该草稿 `spec`。
4. **第 4 段 — `to-spec` / `to-tickets` 规划拆单**：将草稿 `spec` 定稿并拆分为文件边界无交集的垂直修复工单（通过 `verify-spec`）。**单独调用 `/qa-accept` 止步于此**供人工审阅。
5. **第 5 段 — 全自动闭环（仅 `autopilot` Q 档）**：在 `to-tickets` 前执行对抗式 Grill（`Griller ↔ Commander`）→ 派发 `implement-spec` 并发修复子代理 → 统一合入默认分支（若 `main` 漂移导致 PR 冲突，主代理通过 `send_message` 回派对应修复子代理变基复验，严禁主代理手解冲突）→ 合后终验（优先复用已完成子代理节约额度）→ 清理临时 worktree/DAG 并推进 QA 水位线。

## 3. 真机零破坏安全红线

在物理真机（如 PC Dagu 节点）与云端 CI 间切换执行 QA 时，必须严格遵守以下安全红线：
1. **隔离 worktree 作业**：所有检出与测试一律在独立临时 worktree（如 `<verify-root>\worktrees\<task>`）内执行；**绝对禁止**修改、重置、切换或清理用户主工作树及任何个人目录文件。
2. **共享 `CARGO_TARGET_DIR` + `bque` 排队**：统一复用独立共享 `CARGO_TARGET_DIR`（如 `<verify-root>\target\<repo>`），且所有重型编译、测试与探针命令必须经 `bque run --` 排队执行，避免 CPU 与磁盘锁争用。
3. **Windows 共享 target 禁 `sccache`**：在 Windows 共享 `CARGO_TARGET_DIR` 下显式清除 `RUSTC_WRAPPER`（不设 `sccache`），防止触发 `os error 206`（命令行/路径超长）与缓存锁冲突。
4. **真机硬件 GPU 与云端软光栅自动切换**：在物理显卡真机默认启用硬件 GPU 离屏（`UNBOUND_TEST_GPU=gpu`、`UNBOUND_L3_REQUIRED=1`）；在无独显云端 CI Runner 自动切换为 Mesa Lavapipe 软光栅（`UNBOUND_TEST_GPU=cpu`）。
5. **用完即清**：验证全部结束后立即删除临时 DAG 并清理临时 QA worktree 与临时工件目录。

## 4. 四级验收金字塔

1. **L1 / L2（确定性逻辑与契约）**：按 `verify-routing` 执行单测、集成测试与静态门禁（`nextest`、`clippy`、`gate`）。
2. **L3（批处理无头渲染回归）**：运行项目既有的离屏/无头测试（如真机硬件 GPU 或 Linux Mesa Lavapipe、`offscreen-test`、`--headless-smoke`、`parity-smoke`），低成本拦截布局、几何与状态机回归。
3. **L3.5（云端 Windows 2025 双屏真桌面验收）**：凡涉及真实 Win32 窗口协议（无边框最大化/还原/最小尺寸/DWM 边界/跨屏 1080p 移动）、焦点与浮层 Z-Order、GUI 安装器静默安装卸载、全局热键/窗口自动化，或 L3 出现难以靠静态图定位的复杂 `S0`/`S1` 缺陷，直接升级至 `live-desktop.yml`（私有仓走 `<org>/<worker>`，公开仓走本仓调用壳 → `live-desktop-reusable.yml`）。
4. **L4（物理真机不可约简硬边界）**：仅保留软光栅与虚拟化 Runner 确实无法观测的物理项——物理显卡厂商驱动特异 Bug、硬件视频解码（DXVA2/D3D11VA/NVDEC）、120Hz/VRR/HDR 手感与真实普通用户 UAC/Defender 拦截。

## 5. L3.5 云端常驻真桌面验收规程（`live-desktop`）

1. **薄入口秒启、热机常驻**：按需以薄入口触发 `live-desktop.yml`（`runner=windows-2025`、`enable_lavapipe=true`、`enable_vdd=true` 扩展 `1920x1080@60Hz` 副屏 `\\.\DISPLAY2`，默认 `transport=auto`（优先 `cloudflared` 零 GitHub API，失败回退带 ETag 的 `github-relay`））；热机启动期不跑编译，待 `Session READY` 后通过控制桥 `acquire` + `exec` 在热机内部完成首次构建与后续增量重编。
2. **使用 `live_desktop_client.py --repo <owner/repo> --run-id <RUN_ID>` 步进验收与排障**：
   - `wait` → `status`（确认双屏就绪）→ `app start` 拉起真实 GUI 程序；
   - `window list/focus/maximize/restore/move` 实测真实 Win32 窗口协议与跨屏 1080p 布局；
   - 优先调用 `uia` 导出窗口 UI Automation 控件树（`name`、`automation_id`、`rect`、`enabled`、`focused`）获取精确控件坐标，避免盲估像素；
   - 使用 `input click/double_click/right_click/wheel/keys` 驱动真实交互；
   - 使用 `screenshot --mode display2|window` 抓单帧 PNG 视觉验收，或 `burst-shot --count 5 --interval-ms 250` 连续抓帧检测闪烁、动画卡顿与大分辨率重绘收敛；
   - **热工作区增量重编**：推送修复提交后，直接执行 `git-sync --ref <branch>` + `exec "<增量构建命令>"` 原地复验，避免反复冷启动 Runner。
3. **归还优先退场**：验收完毕优先调用 `release --owner <agent-id>` 归还热机复用（仅在主动缩容时调用 `shutdown` 优雅退出并自动销毁 `ci-live-sessions` 握手资产）；**严禁**直接 `gh run cancel` 强杀工作流。

## 6. 缺陷分级（S0–S3）与防假绿铁律

- **`S0` / `S1`（崩溃、窗口/焦点异常、目标控件缺失、状态错误、严重视觉裁切/遮挡）**：必须修复并补充回归测试（Q 档自动闭环，单轮最多连续自愈 **3 波**）。
- **`S2`（局部观感瑕疵）**：归集进草稿 `spec` 并给出明确改进建议，不擅自扩大改动面。
- **`S3`（主观审美取舍）**：严禁自动改代码，产出简明选项交由人类拍板。
- **防假绿铁律**：
  1. 严禁只凭进程 `exit_code == 0` 判绿——必须结合真实像素截图（`screenshot`/`burst-shot`）与非空窗口/UIA 状态核验；
  2. 严禁静默跳过找不到的窗口或控件——预期元素缺失一律判 `S1` 阻断（显式 `optional_when_absent: false`）；
  3. 正反例双验：除验证正向交互生效外，必须验证关闭、还原、移出悬停、静置自动隐藏或卸载清理后的状态回收。

## 7. PR 视觉交付规范（`gh pr comment --attach`）

- **按改动类型触发**：仅当 PR 包含 UI、布局、窗口或交互改动时，使用 `gh pr comment <PR> --attach <文件>` 附带 **1–4 个精选成品视觉文件**（改前/改后对比图、1080p 真桌面截图或 `<= 10s` H.264 MP4/GIF，单文件 `< 10 MB`），方便在手机 GitHub App 直接看图验收；纯后端/重构/文档 PR 跳过。
- **过程帧与成品分离、禁止盖楼**：高频调试帧（`burst-shot` 原始帧、日志包）继续走私有草稿 Release（`ci-artifacts` / `ci-live-sessions`）自动清理；同一 PR 多轮迭代时编辑更新同一条视觉验收评论（`--edit-last`），不重复盖楼。
- **私有仓零泄漏**：私有项目的截图与录屏只允许贴在目标私有仓 PR 下，严禁贴到公开 `ci-worker` 代理仓或公开仓库。
- **云端实操避坑铁律（源自真机替代实测）**：
  1. **分段短步执行，禁单条长阻塞**：不要把 `live-desktop` 派发 + 等待握手 + 启动程序 + 截屏 + 关机塞进一条 3 分钟同步命令（易触发云端沙盒超时停机），拆成“派发 → 握手启动 → 抓图关机”短步执行。
  2. **`gh --attach` 视频严禁带 `#alt`**：图片支持 `--attach a.png#说明`，但视频（`.mp4`/`.mov`/`.webm`）带 `#alt` 会报错 `cannot set alt text on video`；视频须裸传 `--attach demo.mp4` 且正文不用 `![...](demo.mp4)` 图片语法。
  3. **Lavapipe 软光栅收敛等待**：在 Windows Lavapipe 下启动程序或缩放窗口后，预留 3–6 秒（或配合 `focus` + `burst-shot` 观察 `changed_from_prev`）再抓成品图，避免截到未绘制完的深灰过渡帧。
  4. **`shutdown` 幂等容忍 `404`**：若会话已因空闲超时自动退出并清理握手文件，`shutdown` 返回 `404` 视为已安全关闭，不判失败。

<!-- PENGJ_TEMPLATE_END -->