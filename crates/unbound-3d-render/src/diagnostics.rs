//! 渲染管线纯数据可序列化诊断快照（供 `debug-overlay`、宿主桥接与无头回归测试消费）。

use serde::{Deserialize, Serialize};

/// 视锥剔除与实例化统计（为后续多物体 Instancing / BVH 预留并保持零破坏扩展）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CullingDiagnostics {
    /// 本帧提交的实例化批次总数。
    pub total_batches: u32,
    /// 本帧提交的场景实例总数。
    pub total_instances: u32,
    /// 主视口通过视锥剔除后的可见实例数。
    pub visible_instances: u32,
    /// 主视口被视锥/BVH 剔除的实例数。
    pub main_view_culled_instances: u32,
    /// 阴影视口被视锥/BVH 剔除的实例数。
    pub shadow_view_culled_instances: u32,
}

/// 单个 Render Graph Pass 的编译与执行状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RenderPassStatus {
    /// 位于可达依赖链中并实际执行录制。
    Executed,
    /// 无下游有效消费者且未标记副作用，已被死 Pass 剔除跳过。
    Culled,
}

/// 单个 Render Graph Pass 的诊断记录。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderPassDiagnostics {
    /// Pass 唯一名称（如 `"shadow_depth"`、`"main_hdr_pbr"`、`"tonemap"`）。
    pub name: String,
    /// 活跃 Pass 在拓扑执行序列中的序号（被剔除时为 `None`）。
    pub execution_order: Option<u32>,
    /// 当前帧该 Pass 的执行状态。
    pub status: RenderPassStatus,
    /// 该 Pass 读取的逻辑资源名称列表。
    pub reads: Vec<String>,
    /// 该 Pass 写入的逻辑资源名称列表。
    pub writes: Vec<String>,
    /// 该 Pass 录制的 DrawCall 次数。
    pub draw_calls: u32,
    /// 该 Pass 提交的三角形总数。
    pub triangles: u64,
    /// 该 Pass 的 CPU 命令录制耗时（微秒）。
    pub cpu_record_time_us: u64,
}

/// 单个 Render Graph 逻辑资源的生命周期与复用诊断记录。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderResourceDiagnostics {
    /// 逻辑资源名称。
    pub name: String,
    /// 是否为外部导入或持久化资源（`false` 表示图内临时资源）。
    pub imported: bool,
    /// 首次被引用的活跃 Pass 执行序号。
    pub first_pass: Option<u32>,
    /// 最后被引用的活跃 Pass 执行序号。
    pub last_pass: Option<u32>,
    /// 临时资源是否与同类型无重叠生命周期资源共享别名槽位。
    pub aliased: bool,
    /// 是否因所有关联 Pass 被剔除而未参与本帧执行。
    pub culled: bool,
}

/// 单帧渲染管线完整诊断快照（纯数据且可序列化）。
///
/// 拓扑顺序、剔除状态、DrawCall/三角形计数与资源生命周期字段严格确定；
/// `cpu_record_time_us` 为本机墙钟录制耗时，跨帧或跨平台回归比对请使用
/// [`Self::without_timings`] 或 [`Self::eq_deterministic`]。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderDiagnosticsSnapshot {
    /// Render Graph 声明的全部 Pass 诊断条目（含执行与被剔除状态）。
    pub passes: Vec<RenderPassDiagnostics>,
    /// Render Graph 声明的全部逻辑资源生命周期与别名信息。
    pub resources: Vec<RenderResourceDiagnostics>,
    /// 本帧实际执行的 Pass 数量。
    pub executed_pass_count: u32,
    /// 本帧被死 Pass 剔除的 Pass 数量。
    pub culled_pass_count: u32,
    /// 本帧累计 DrawCall 次数。
    pub draw_calls: u32,
    /// 本帧累计提交三角形总数。
    pub triangles: u64,
    /// 视锥/BVH 剔除统计（单物体路径保持确定性占位，多物体路径实时回填）。
    pub culling: CullingDiagnostics,
    /// 当前渲染器持有的总 GPU 显存占用（字节）。
    pub vram_bytes: u64,
    /// 实际生效的主光阴影贴图分辨率（阴影关闭时为 `0`）。
    pub shadow_resolution: u32,
    /// 内部 HDR 渲染目标实际像素尺寸 `(width, height)`。
    pub hdr_extent: Option<(u32, u32)>,
    /// 最终输出目标像素尺寸 `(width, height)`。
    pub target_extent: Option<(u32, u32)>,
    /// 实际生效的 MSAA 采样数（`1` 或 `4`）。
    pub msaa_samples: u32,
    /// 本帧单线程 Render Graph 编译与 CPU 命令录制总耗时（微秒）。
    pub cpu_record_time_us: u64,
}

impl RenderPassDiagnostics {
    /// 返回剥离墙钟耗时（`cpu_record_time_us = 0`）的确定性副本。
    #[must_use]
    pub fn without_timings(&self) -> Self {
        let mut normalized = self.clone();
        normalized.cpu_record_time_us = 0;
        normalized
    }
}

impl RenderDiagnosticsSnapshot {
    /// 返回 Render Graph 声明的 Pass 总数（含已执行与已剔除）。
    #[must_use]
    pub const fn total_pass_count(&self) -> usize {
        self.passes.len()
    }

    /// 按名称查询指定 Pass 的诊断条目。
    #[must_use]
    pub fn find_pass(&self, name: &str) -> Option<&RenderPassDiagnostics> {
        self.passes.iter().find(|p| p.name == name)
    }

    /// 按名称查询指定资源的诊断条目。
    #[must_use]
    pub fn find_resource(&self, name: &str) -> Option<&RenderResourceDiagnostics> {
        self.resources.iter().find(|r| r.name == name)
    }

    /// 返回剥离快照级与各 Pass 墙钟耗时（`cpu_record_time_us = 0`）的确定性副本，
    /// 便于无头回归测试执行跨帧/跨机器 JSON 或结构比对。
    #[must_use]
    pub fn without_timings(&self) -> Self {
        let mut normalized = self.clone();
        normalized.cpu_record_time_us = 0;
        for pass in &mut normalized.passes {
            pass.cpu_record_time_us = 0;
        }
        normalized
    }

    /// 忽略墙钟录制耗时（`cpu_record_time_us`），判断两份诊断快照的确定性字段是否完全一致。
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
