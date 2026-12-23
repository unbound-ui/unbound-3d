//! 有界 Undo/Redo 历史栈与连续编辑手势基线快照子状态机（纯 CPU）。
//!
//! 使用 [`VecDeque`] 实现 O(1) 队首淘汰，避免达到历史上限时 `Vec::drain(0..)` 的 O(N) 内存搬移。

use std::collections::VecDeque;

use crate::state::Viewport3DSnapshot;

/// 管理有界 Undo/Redo 历史栈与当前未提交连续手势快照的纯状态机。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Viewport3DHistory {
    undo_stack: VecDeque<Viewport3DSnapshot>,
    redo_stack: VecDeque<Viewport3DSnapshot>,
    limit: usize,
    active_edit_snapshot: Option<Viewport3DSnapshot>,
}

impl Viewport3DHistory {
    /// 创建指定容量上限的历史管理器（至少保留 `1` 条）。
    #[must_use]
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            undo_stack: VecDeque::new(),
            redo_stack: VecDeque::new(),
            limit: limit.max(1),
            active_edit_snapshot: None,
        }
    }

    /// 调整历史栈最大容量（至少保留 `1` 条），超出部分从最旧记录 O(1) 弹出。
    pub(crate) fn set_limit(&mut self, limit: usize) {
        let clamped = limit.max(1);
        self.limit = clamped;
        while self.undo_stack.len() > clamped {
            self.undo_stack.pop_front();
        }
        while self.redo_stack.len() > clamped {
            self.redo_stack.pop_front();
        }
    }

    /// 开始连续编辑手势并捕获基线快照（若已在手势中则保持首个基线）。
    pub(crate) fn begin_edit(&mut self, baseline: Viewport3DSnapshot) {
        if self.active_edit_snapshot.is_none() {
            self.active_edit_snapshot = Some(baseline);
        }
    }

    /// 提交当前连续编辑手势；仅当最终状态与基线不同时合并入栈并返回 `true`。
    pub(crate) fn commit_edit(&mut self, current: &Viewport3DSnapshot) -> bool {
        let Some(before) = self.active_edit_snapshot.take() else {
            return false;
        };
        if &before != current {
            self.push_undo(before);
            true
        } else {
            false
        }
    }

    /// 取出并清空当前活动编辑基线快照（供 `Esc` 回滚使用）。
    pub(crate) fn take_active_edit(&mut self) -> Option<Viewport3DSnapshot> {
        self.active_edit_snapshot.take()
    }

    /// 当前是否存在未提交的活动编辑基线快照。
    #[must_use]
    pub(crate) const fn has_active_edit(&self) -> bool {
        self.active_edit_snapshot.is_some()
    }

    /// 将快照压入有界 Undo 栈并清空 Redo 栈。
    pub(crate) fn push_undo(&mut self, snapshot: Viewport3DSnapshot) {
        if self.limit == 0 {
            return;
        }
        while self.undo_stack.len() >= self.limit {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(snapshot);
        self.redo_stack.clear();
    }

    /// 弹出最新一条 Undo 记录，并将当前快照压入 Redo 栈。
    pub(crate) fn undo(&mut self, current: Viewport3DSnapshot) -> Option<Viewport3DSnapshot> {
        let prev = self.undo_stack.pop_back()?;
        self.active_edit_snapshot = None;
        while self.redo_stack.len() >= self.limit {
            self.redo_stack.pop_front();
        }
        self.redo_stack.push_back(current);
        Some(prev)
    }

    /// 弹出最新一条 Redo 记录，并将当前快照压回 Undo 栈。
    pub(crate) fn redo(&mut self, current: Viewport3DSnapshot) -> Option<Viewport3DSnapshot> {
        let next = self.redo_stack.pop_back()?;
        self.active_edit_snapshot = None;
        while self.undo_stack.len() >= self.limit {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(current);
        Some(next)
    }

    #[must_use]
    pub(crate) fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    #[must_use]
    pub(crate) fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    #[must_use]
    pub(crate) fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    #[must_use]
    pub(crate) fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// 清空全部 Undo/Redo 记录与暂存编辑基线。
    pub(crate) fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.active_edit_snapshot = None;
    }
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::{DebugShadingMode, LightingConfig, OrbitCamera};

    use super::*;
    use crate::state::Viewport3DDisplaySettings;
    use crate::viewport_3d::Viewport3DNavigationConfig;

    fn sample_snapshot(yaw: f32) -> Viewport3DSnapshot {
        let camera = OrbitCamera {
            orbit_yaw: yaw,
            ..OrbitCamera::default()
        };
        Viewport3DSnapshot {
            camera,
            shading_mode: DebugShadingMode::SolidLit,
            lighting: LightingConfig::default(),
            display: Viewport3DDisplaySettings::default(),
            navigation: Viewport3DNavigationConfig::default(),
            turntable_enabled: false,
            base_render_scale: 1.0,
        }
    }

    #[test]
    fn bounded_eviction_keeps_newest_entries_and_supports_undo_redo_cycle() {
        let mut history = Viewport3DHistory::new(2);
        history.push_undo(sample_snapshot(1.0));
        history.push_undo(sample_snapshot(2.0));
        history.push_undo(sample_snapshot(3.0));

        assert_eq!(history.undo_len(), 2);
        let first = history.undo(sample_snapshot(4.0)).expect("undo 3.0");
        assert!((first.camera.orbit_yaw - 3.0).abs() < 1e-6);
        let second = history.undo(first.clone()).expect("undo 2.0");
        assert!((second.camera.orbit_yaw - 2.0).abs() < 1e-6);
        assert!(history.undo(second.clone()).is_none());

        let redone = history.redo(second).expect("redo 3.0");
        assert!((redone.camera.orbit_yaw - 3.0).abs() < 1e-6);
    }

    #[test]
    fn gesture_coalescing_ignores_noop_and_preserves_first_baseline() {
        let mut history = Viewport3DHistory::new(4);
        let base = sample_snapshot(0.5);
        history.begin_edit(base.clone());
        // 重复 begin_edit 不覆盖首个基线。
        history.begin_edit(sample_snapshot(9.0));
        assert!(history.has_active_edit());

        // 未改变状态时提交不入栈。
        assert!(!history.commit_edit(&base));
        assert_eq!(history.undo_len(), 0);

        // 发生实际变更后合并为单条 Undo 记录。
        history.begin_edit(base.clone());
        assert!(history.commit_edit(&sample_snapshot(1.5)));
        assert_eq!(history.undo_len(), 1);
    }
}
