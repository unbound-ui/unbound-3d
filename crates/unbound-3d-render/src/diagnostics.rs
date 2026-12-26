use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CullingDiagnostics {
    pub total_batches: u32,
    pub total_instances: u32,
    pub visible_instances: u32,
    pub main_view_culled_instances: u32,
    pub shadow_view_culled_instances: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RenderPassStatus {
    Executed,
    Culled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderPassDiagnostics {
    pub name: String,
    pub execution_order: Option<u32>,
    pub status: RenderPassStatus,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
    pub draw_calls: u32,
    pub triangles: u64,
    pub cpu_record_time_us: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderResourceDiagnostics {
    pub name: String,
    pub imported: bool,
    pub first_pass: Option<u32>,
    pub last_pass: Option<u32>,
    pub aliased: bool,
    pub culled: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderDiagnosticsSnapshot {
    pub passes: Vec<RenderPassDiagnostics>,
    pub resources: Vec<RenderResourceDiagnostics>,
    pub executed_pass_count: u32,
    pub culled_pass_count: u32,
    pub draw_calls: u32,
    pub triangles: u64,
    pub culling: CullingDiagnostics,
    pub vram_bytes: u64,
    pub shadow_resolution: u32,
    pub hdr_extent: Option<(u32, u32)>,
    pub target_extent: Option<(u32, u32)>,
    pub msaa_samples: u32,
    pub cpu_record_time_us: u64,
}

impl RenderPassDiagnostics {
    #[must_use]
    pub fn without_timings(&self) -> Self {
        let mut normalized = self.clone();
        normalized.cpu_record_time_us = 0;
        normalized
    }
}

impl RenderDiagnosticsSnapshot {
    #[must_use]
    pub const fn total_pass_count(&self) -> usize {
        self.passes.len()
    }

    #[must_use]
    pub fn find_pass(&self, name: &str) -> Option<&RenderPassDiagnostics> {
        self.passes.iter().find(|p| p.name == name)
    }

    #[must_use]
    pub fn find_resource(&self, name: &str) -> Option<&RenderResourceDiagnostics> {
        self.resources.iter().find(|r| r.name == name)
    }

    #[must_use]
    pub fn without_timings(&self) -> Self {
        let mut normalized = self.clone();
        normalized.cpu_record_time_us = 0;
        for pass in &mut normalized.passes {
            pass.cpu_record_time_us = 0;
        }
        normalized
    }

    #[must_use]
    pub fn eq_deterministic(&self, other: &Self) -> bool {
        self.without_timings() == other.without_timings()
    }
}

#[cfg(test)]
mod tests {
    use crate::diagnostics::{
        CullingDiagnostics, RenderDiagnosticsSnapshot, RenderPassDiagnostics, RenderPassStatus,
        RenderResourceDiagnostics,
    };

    #[test]
    fn render_diagnostics_snapshot_roundtrips_json_deterministically() {
        let snap = RenderDiagnosticsSnapshot {
            passes: vec![
                RenderPassDiagnostics {
                    name: "shadow_depth".to_owned(),
                    execution_order: Some(0),
                    status: RenderPassStatus::Executed,
                    reads: Vec::new(),
                    writes: vec!["shadow_depth".to_owned()],
                    draw_calls: 2,
                    triangles: 120,
                    cpu_record_time_us: 35,
                },
                RenderPassDiagnostics {
                    name: "main_hdr_pbr".to_owned(),
                    execution_order: Some(1),
                    status: RenderPassStatus::Executed,
                    reads: vec!["shadow_depth".to_owned()],
                    writes: vec!["hdr_color".to_owned(), "hdr_depth".to_owned()],
                    draw_calls: 3,
                    triangles: 120,
                    cpu_record_time_us: 80,
                },
                RenderPassDiagnostics {
                    name: "tonemap".to_owned(),
                    execution_order: Some(2),
                    status: RenderPassStatus::Executed,
                    reads: vec!["hdr_color".to_owned()],
                    writes: vec!["output_color".to_owned()],
                    draw_calls: 1,
                    triangles: 1,
                    cpu_record_time_us: 15,
                },
            ],
            resources: vec![RenderResourceDiagnostics {
                name: "hdr_color".to_owned(),
                imported: true,
                first_pass: Some(1),
                last_pass: Some(2),
                aliased: false,
                culled: false,
            }],
            executed_pass_count: 3,
            culled_pass_count: 0,
            draw_calls: 6,
            triangles: 241,
            culling: CullingDiagnostics {
                total_batches: 1,
                total_instances: 1,
                visible_instances: 1,
                main_view_culled_instances: 0,
                shadow_view_culled_instances: 0,
            },
            vram_bytes: 1_048_576,
            shadow_resolution: 1024,
            hdr_extent: Some((1280, 720)),
            target_extent: Some((1280, 720)),
            msaa_samples: 4,
            cpu_record_time_us: 130,
        };

        let json = serde_json::to_string(&snap).expect("snapshot must serialize to JSON");
        let decoded: RenderDiagnosticsSnapshot =
            serde_json::from_str(&json).expect("snapshot must deserialize from JSON");
        assert_eq!(decoded, snap);
        assert_eq!(decoded.total_pass_count(), 3);
        assert_eq!(
            decoded.find_pass("main_hdr_pbr").map(|p| p.draw_calls),
            Some(3)
        );
        assert_eq!(
            decoded.find_resource("hdr_color").and_then(|r| r.last_pass),
            Some(2)
        );

        let mut different_timing = snap.clone();
        different_timing.cpu_record_time_us = 9999;
        different_timing.passes[0].cpu_record_time_us = 777;
        assert_ne!(snap, different_timing);
        assert!(snap.eq_deterministic(&different_timing));
        assert_eq!(
            serde_json::to_string(&snap.without_timings()).expect("serialize normalized"),
            serde_json::to_string(&different_timing.without_timings())
                .expect("serialize normalized")
        );

        let mut different_draws = different_timing;
        different_draws.draw_calls += 1;
        assert!(!snap.eq_deterministic(&different_draws));
    }
}
