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
    pub const MAX_HYSTERESIS_RATIO: f32 = 0.45;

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

    #[inline]
    #[must_use]
    pub fn thresholds(&self) -> &[f32] {
        &self.thresholds
    }

    #[inline]
    #[must_use]
    pub const fn hysteresis_ratio(&self) -> f32 {
        self.hysteresis_ratio
    }

    #[inline]
    #[must_use]
    pub fn lod_count(&self) -> usize {
        self.thresholds.len() + 1
    }

    #[inline]
    #[must_use]
    pub fn max_lod(&self) -> usize {
        self.thresholds.len()
    }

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

        assert_eq!(selector.select(0, 10.5), 0);
        assert_eq!(selector.select(0, 11.0), 1);
        assert_eq!(selector.select(1, 9.5), 1);
        assert_eq!(selector.select(1, 8.99), 0);

        assert_eq!(selector.select(0, 100.0), 3);
        assert_eq!(selector.select(3, 2.0), 0);
        assert_eq!(selector.select(2, f32::INFINITY), 2);
    }
}
