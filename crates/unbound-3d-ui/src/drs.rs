//! 稳帧自适应分辨率缩放（DRS）纯状态机（零 `Instant` 依赖，纯确定性帧耗时累计）。

use unbound_widgets::clamp_render_scale;

use crate::viewport_3d::{
    ADAPTIVE_DEGRADE_BUDGET_RATIO, ADAPTIVE_RECOVER_BUDGET_RATIO, ADAPTIVE_RESOLUTION_STEPS,
    AdaptiveResolutionConfig,
};

/// 单帧性能耗时采样输入，用于驱动 [`AdaptiveResolutionState`]。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FrameTimingSample {
    pub(crate) frame_ms: f32,
    pub(crate) budget_ms: f32,
    pub(crate) is_idle: bool,
}

/// 跟踪 DRS 降档/升档连续帧计数与确定性冷却累计时长。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct AdaptiveResolutionState {
    degrade_streak: u32,
    recover_streak: u32,
    cooldown_elapsed_secs: f64,
}

impl AdaptiveResolutionState {
    /// 重置升降档连击计数与冷却计时器。
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.degrade_streak = 0;
        self.recover_streak = 0;
        self.cooldown_elapsed_secs = 0.0;
    }

    /// 静止态或关闭 DRS 时尝试将 `active_scale` 恢复至 `base_scale`；实际变更返回 `true`。
    pub(crate) fn restore_if_idle(
        &mut self,
        base_scale: f32,
        active_scale: &mut f32,
        cfg: AdaptiveResolutionConfig,
        is_continuous: bool,
    ) -> bool {
        if !is_continuous || !cfg.enabled {
            self.reset();
            let target = clamp_render_scale(base_scale);
            if (*active_scale - target).abs() > f32::EPSILON {
                *active_scale = target;
                return true;
            }
        }
        false
    }

    /// 记录单帧耗时样本并按阈值与冷却推进 DRS 档位；若 `active_scale` 发生切换返回 `true`。
    pub(crate) fn record_frame_timing(
        &mut self,
        base_scale: f32,
        active_scale: &mut f32,
        cfg: AdaptiveResolutionConfig,
        is_continuous: bool,
        sample: FrameTimingSample,
    ) -> bool {
        let FrameTimingSample {
            frame_ms,
            budget_ms,
            is_idle,
        } = sample;
        if !cfg.enabled || !is_continuous {
            return self.restore_if_idle(base_scale, active_scale, cfg, is_continuous);
        }
        if is_idle
            || !frame_ms.is_finite()
            || frame_ms <= 0.0
            || !budget_ms.is_finite()
            || budget_ms <= 0.0
        {
            return false;
        }

        self.cooldown_elapsed_secs += f64::from(frame_ms) * 1e-3;

        let degrade_threshold_ms = budget_ms * ADAPTIVE_DEGRADE_BUDGET_RATIO;
        let recover_threshold_ms = budget_ms * ADAPTIVE_RECOVER_BUDGET_RATIO;

        if frame_ms > degrade_threshold_ms {
            self.degrade_streak = self.degrade_streak.saturating_add(1);
            self.recover_streak = 0;
            if self.degrade_streak >= cfg.degrade_frame_threshold.max(1)
                && let Some(lower) = next_lower_scale(base_scale, *active_scale, cfg)
            {
                *active_scale = lower;
                self.reset();
                return true;
            }
            return false;
        }

        if frame_ms < recover_threshold_ms {
            self.degrade_streak = 0;
            let base = clamp_render_scale(base_scale);
            if *active_scale < base - 1e-4 {
                self.recover_streak = self.recover_streak.saturating_add(1);
                let cooldown_secs = if cfg.cooldown_secs.is_finite() && cfg.cooldown_secs >= 0.0 {
                    f64::from(cfg.cooldown_secs)
                } else {
                    0.6
                };
                if self.recover_streak >= cfg.recover_frame_threshold.max(1)
                    && self.cooldown_elapsed_secs + 1e-6 >= cooldown_secs
                    && let Some(higher) = next_higher_scale(base_scale, *active_scale, cfg)
                {
                    *active_scale = higher;
                    self.reset();
                    return true;
                }
            } else {
                self.recover_streak = 0;
            }
            return false;
        }

        // 稳帧带内重置连击计数，维持当前清晰度不变。
        self.degrade_streak = 0;
        self.recover_streak = 0;
        false
    }
}

fn next_lower_scale(
    base_scale: f32,
    active_scale: f32,
    cfg: AdaptiveResolutionConfig,
) -> Option<f32> {
    let base = clamp_render_scale(base_scale);
    let min_scale = clamp_render_scale(cfg.min_scale).min(base);
    for step in ADAPTIVE_RESOLUTION_STEPS {
        let clamped = step.clamp(min_scale, base);
        if clamped < active_scale - 1e-4 {
            return Some(clamped);
        }
    }
    None
}

fn next_higher_scale(
    base_scale: f32,
    active_scale: f32,
    cfg: AdaptiveResolutionConfig,
) -> Option<f32> {
    let base = clamp_render_scale(base_scale);
    let min_scale = clamp_render_scale(cfg.min_scale).min(base);
    for step in ADAPTIVE_RESOLUTION_STEPS.into_iter().rev() {
        let clamped = step.clamp(min_scale, base);
        if clamped > active_scale + 1e-4 {
            return Some(clamped);
        }
    }
    None
}
