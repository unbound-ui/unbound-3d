//! 基于距离与对称滞回带的防闪烁 LOD（Level-of-Detail）选择器。

/// 基于距离的 LOD 选择器，在每个切换阈值两侧维护对称滞回带以消除边界抖动。
///
/// 给定按升序排列的正数距离阈值 `[t_0, t_1, ..., t_{n-1}]`，本选择器管理 `n + 1` 级
/// LOD（`0` 为最高细节，`n` 为最低细节）。
///
/// 对于阈值 `t` 与滞回比例 `hysteresis_ratio = r`，状态迁移规则为：
/// - 降细节（`lod -> lod + 1`，物体远离相机）：需要 `distance >= t * (1.0 + r)`；
/// - 升细节（`lod -> lod - 1`，物体靠近相机）：需要 `distance < t * (1.0 - r)`。
///
/// 位于 `[t * (1.0 - r), t * (1.0 + r))` 滞回带内往复波动的物体将保持当前 LOD 等级不变。
#[derive(Debug, Clone, PartialEq)]
pub struct LodHysteresisSelector {
    thresholds: Vec<f32>,
    hysteresis_ratio: f32,
}

impl Default for LodHysteresisSelector {
    fn default() -> Self {
        Self::new(vec![15.0, 40.0, 90.0], 0.10)
    }
}

impl LodHysteresisSelector {
    /// 允许的最大滞回比例（`0.45`），防止相邻滞回带发生重叠。
    pub const MAX_HYSTERESIS_RATIO: f32 = 0.45;

    /// 根据距离阈值列表与滞回比例构造新的 LOD 选择器。
    ///
    /// 非有限或非正数阈值会被自动丢弃，剩余阈值按升序排序并去重；
    /// `hysteresis_ratio` 会钳制至 `[0.0, Self::MAX_HYSTERESIS_RATIO]`（非有限值回退为 `0.0`）。
    #[must_use]
    pub fn new(thresholds: impl Into<Vec<f32>>, hysteresis_ratio: f32) -> Self {
        let mut clean: Vec<f32> = thresholds
            .into()
            .into_iter()
            .filter(|t| t.is_finite() && *t > 0.0)
            .collect();
        clean.sort_by(f32::total_cmp);
        clean.dedup();

        let safe_ratio = if hysteresis_ratio.is_finite() {
            hysteresis_ratio.clamp(0.0, Self::MAX_HYSTERESIS_RATIO)
        } else {
            0.0
        };

        Self {
            thresholds: clean,
            hysteresis_ratio: safe_ratio,
        }
    }

    /// 返回按升序排列的正数距离阈值切片。
    #[inline]
    #[must_use]
    pub fn thresholds(&self) -> &[f32] {
        &self.thresholds
    }

    /// 返回生效的滞回比例（位于 `[0.0, Self::MAX_HYSTERESIS_RATIO]`）。
    #[inline]
    #[must_use]
    pub const fn hysteresis_ratio(&self) -> f32 {
        self.hysteresis_ratio
    }

    /// 返回 LOD 总档位数（`thresholds.len() + 1`）。
    #[inline]
    #[must_use]
    pub fn lod_count(&self) -> usize {
        self.thresholds.len() + 1
    }

    /// 返回最粗糙（最大）的 LOD 索引（`thresholds.len()`）。
    #[inline]
    #[must_use]
    pub fn max_lod(&self) -> usize {
        self.thresholds.len()
    }

    /// 为新生成的物体选择初始 LOD 等级（不施加滞回）。
    ///
    /// 非有限距离安全回退至 `0`；负距离钳制为 `0.0`。
    #[must_use]
    pub fn select_initial(&self, distance: f32) -> usize {
        if !distance.is_finite() {
            return 0;
        }
        let dist = distance.max(0.0);
        for (idx, &threshold) in self.thresholds.iter().enumerate() {
            if dist < threshold {
                return idx;
            }
        }
        self.thresholds.len()
    }

    /// 基于上一帧的 `current_lod` 与当前 `distance` 更新 LOD 等级。
    ///
    /// - 越界的 `current_lod` 会钳制至 `self.max_lod()`；
    /// - 非有限 `distance` 安全保留钳制后的 `current_lod`；
    /// - 相机瞬移或跨多档跳变可在单次调用内收敛。
    #[must_use]
    pub fn select(&self, current_lod: usize, distance: f32) -> usize {
        let mut lod = current_lod.min(self.thresholds.len());
        if !distance.is_finite() {
            return lod;
        }
        let dist = distance.max(0.0);
        let up_scale = 1.0 + self.hysteresis_ratio;
        let down_scale = 1.0 - self.hysteresis_ratio;

        while lod < self.thresholds.len() && dist >= self.thresholds[lod] * up_scale {
            lod += 1;
        }
        while lod > 0 && dist < self.thresholds[lod - 1] * down_scale {
            lod -= 1;
        }

        lod
    }

    /// 便捷入口：`current_lod` 为 `None` 时执行初始选择，否则执行滞回更新。
    #[inline]
    #[must_use]
    pub fn select_or_init(&self, current_lod: Option<usize>, distance: f32) -> usize {
        match current_lod {
            Some(lod) => self.select(lod, distance),
            None => self.select_initial(distance),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::LodHysteresisSelector;

    #[test]
    fn lod_selector_sanitizes_thresholds_and_prevents_boundary_flicker() {
        let selector =
            LodHysteresisSelector::new(vec![60.0, 10.0, -5.0, f32::NAN, 25.0, 10.0], 0.10);
        assert_eq!(selector.thresholds(), &[10.0, 25.0, 60.0]);
        assert_eq!(selector.lod_count(), 4);
        assert_eq!(selector.max_lod(), 3);
        assert!((selector.hysteresis_ratio() - 0.10).abs() < 1e-6);

        assert_eq!(selector.select_initial(5.0), 0);
        assert_eq!(selector.select_initial(10.0), 1);
        assert_eq!(selector.select_initial(80.0), 3);
        assert_eq!(selector.select_initial(f32::NAN), 0);

        // 在 10.0 的 10% 滞回带 [9.0, 11.0) 内往复摆动不应触发切换。
        assert_eq!(selector.select(0, 10.5), 0);
        assert_eq!(selector.select(0, 11.0), 1);
        assert_eq!(selector.select(1, 9.5), 1);
        assert_eq!(selector.select(1, 8.99), 0);

        // 跨档瞬移在单次调用内收敛。
        assert_eq!(selector.select(0, 100.0), 3);
        assert_eq!(selector.select(3, 2.0), 0);
        assert_eq!(selector.select(2, f32::INFINITY), 2);
    }
}
