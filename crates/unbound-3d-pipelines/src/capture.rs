use serde::{Deserialize, Serialize};
use unbound_3d_core::PbrVertex;
use unbound_3d_render::{
    CapturedCanvas, CapturedFrameReport, MeshId, OffscreenGraphSession, PassCaptureTarget,
    RenderDiagnosticsSnapshot, RenderResult, RenderStrategy, RenderableInstanceEntry,
    StrategyFrameInput, StrategyFramePlan,
};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassCaptureRequestSet {
    targets: Vec<PassCaptureTarget>,
}

impl PassCaptureRequestSet {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            targets: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_primary(mut self, pass_name: impl Into<String>) -> Self {
        self.targets
            .push(PassCaptureTarget::primary_output(pass_name));
        self
    }

    #[must_use]
    pub fn with_canvas(
        mut self,
        pass_name: impl Into<String>,
        canvas_name: impl Into<String>,
    ) -> Self {
        self.targets
            .push(PassCaptureTarget::pass_canvas(pass_name, canvas_name));
        self
    }

    #[must_use]
    pub fn with_canvas_layer(
        mut self,
        pass_name: impl Into<String>,
        canvas_name: impl Into<String>,
        array_layer: u32,
    ) -> Self {
        self.targets.push(
            PassCaptureTarget::pass_canvas(pass_name, canvas_name).with_array_layer(array_layer),
        );
        self
    }

    #[must_use]
    pub fn as_slice(&self) -> &[PassCaptureTarget] {
        &self.targets
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CaptureChannelStats {
    pub total_pixels: usize,
    pub non_zero_rgb_pixels: usize,
    pub min_rgba: [u8; 4],
    pub max_rgba: [u8; 4],
    pub mean_rgba: [f32; 4],
}

#[must_use]
pub fn compute_rgba8_channel_stats(capture: &CapturedCanvas) -> CaptureChannelStats {
    let rgba = capture.to_debug_rgba8();
    let total_pixels = rgba.len() / 4;
    if total_pixels == 0 {
        return CaptureChannelStats {
            total_pixels: 0,
            non_zero_rgb_pixels: 0,
            min_rgba: [0; 4],
            max_rgba: [0; 4],
            mean_rgba: [0.0; 4],
        };
    }

    let mut min_rgba = [255_u8; 4];
    let mut max_rgba = [0_u8; 4];
    let mut sums = [0_u64; 4];
    let mut non_zero_rgb_pixels = 0_usize;

    for px in rgba.as_chunks::<4>().0 {
        if px[0] != 0 || px[1] != 0 || px[2] != 0 {
            non_zero_rgb_pixels += 1;
        }
        for c in 0..4 {
            min_rgba[c] = min_rgba[c].min(px[c]);
            max_rgba[c] = max_rgba[c].max(px[c]);
            sums[c] += u64::from(px[c]);
        }
    }

    let denom = total_pixels as f32;
    CaptureChannelStats {
        total_pixels,
        non_zero_rgb_pixels,
        min_rgba,
        max_rgba,
        mean_rgba: [
            sums[0] as f32 / denom,
            sums[1] as f32 / denom,
            sums[2] as f32 / denom,
            sums[3] as f32 / denom,
        ],
    }
}

pub struct IntermediateCaptureInspector {
    session: OffscreenGraphSession,
}

impl IntermediateCaptureInspector {
    pub fn new() -> RenderResult<Self> {
        Ok(Self {
            session: OffscreenGraphSession::new()?,
        })
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        self.session.device_name()
    }

    #[must_use]
    pub const fn diagnostics_snapshot(&self) -> &RenderDiagnosticsSnapshot {
        self.session.diagnostics_snapshot()
    }

    pub fn upload_mesh(
        &mut self,
        mesh_id: MeshId,
        vertices: &[PbrVertex],
        indices: &[u32],
    ) -> RenderResult<()> {
        self.session.upload_mesh_data(mesh_id, vertices, indices)
    }

    pub fn set_instances(&mut self, instances: Vec<RenderableInstanceEntry>) {
        self.session.set_instances(instances);
    }

    pub fn capture_strategy<S: RenderStrategy>(
        &mut self,
        strategy: &mut S,
        input: &StrategyFrameInput,
        requests: &PassCaptureRequestSet,
    ) -> RenderResult<CapturedFrameReport> {
        self.session
            .execute_strategy_with_captures(strategy, input, requests.as_slice())
    }

    pub fn capture_plan(
        &mut self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        requests: &PassCaptureRequestSet,
    ) -> RenderResult<CapturedFrameReport> {
        self.session.execute_plan_with_captures(
            plan,
            viewport_width,
            viewport_height,
            requests.as_slice(),
        )
    }
}

#[cfg(test)]
mod tests {
    use unbound_3d_render::{CanvasFormat, CapturedCanvas};

    use super::{PassCaptureRequestSet, compute_rgba8_channel_stats};

    #[test]
    fn channel_stats_and_request_set_behave_deterministically() {
        let reqs = PassCaptureRequestSet::new()
            .with_canvas("depth_normal_prepass", "prepass_depth")
            .with_canvas("depth_normal_prepass", "prepass_normal")
            .with_primary("post_tonemap");
        assert_eq!(reqs.as_slice().len(), 3);
        assert_eq!(reqs.as_slice()[0].pass_name, "depth_normal_prepass");
        assert_eq!(
            reqs.as_slice()[0].canvas_name.as_deref(),
            Some("prepass_depth")
        );
        assert_eq!(reqs.as_slice()[2].canvas_name, None);

        let cap = CapturedCanvas {
            pass_name: "post_tonemap".to_owned(),
            canvas_name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            width: 2,
            height: 1,
            array_layer: 0,
            bytes_per_pixel: 4,
            raw_bytes: vec![0, 0, 0, 255, 100, 200, 50, 255],
        };
        let stats = compute_rgba8_channel_stats(&cap);
        assert_eq!(stats.total_pixels, 2);
        assert_eq!(stats.non_zero_rgb_pixels, 1);
        assert_eq!(stats.min_rgba, [0, 0, 0, 255]);
        assert_eq!(stats.max_rgba, [100, 200, 50, 255]);
        assert!((stats.mean_rgba[0] - 50.0).abs() < 1e-4);
        assert!((stats.mean_rgba[1] - 100.0).abs() < 1e-4);
    }
}
