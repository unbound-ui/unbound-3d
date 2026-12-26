//! Mesa Lavapipe 无头端到端集成测试：验证三队列半透明排序、场景背景快照与基础折射 Pass（Issue #222）。
//!
//! 全程仅依赖 `unbound-3d-core`、`unbound-3d-render` 公开 API 与 `unbound-3d-pipelines`，零 `ash` 依赖。
//! 定量验证以下核心契约：
//! 1. 三队列筛选与 Back-to-Front 排序：远红 + 近蓝两层 50% 半透明叠加准确产出 `(0.25, 0.0, 0.50)`，
//!    且半透明绘制严格保持只读深度（`depth_write = false`），不破坏不透明深度缓冲；
//! 2. 场景背景快照：支持 `FULL_VIEWPORT` / `HALF_VIEWPORT` HDR 拷贝与可选 `R32Float` 深度快照；
//! 3. 基础屏幕空间折射与零前景渗色：法线倾斜玻璃对背景产生可量化 UV 偏移；当折射偏移落入前景
//!    不透明遮挡物时，基于 Reverse-Z 深度对比自动回退原始屏幕 UV，前景颜色渗漏严格 `< 0.05`；
//! 4. 零开销跳过与片元级高度雾挂点：无半透明实例时自动跳过快照与半透明 Pass；启用高度雾挂点时
//!    半透明片元按预期叠加雾色。

use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, FrontFace, HeightFogConfig, MaterialHandle, PbrVertex,
    RenderLayerMask,
};
use unbound_3d_pipelines::{
    IntermediateCaptureInspector, PassCaptureRequestSet, SceneSnapshotConfig, SceneSnapshotPart,
    TransparentDrawInput, TransparentHeightFogHook, TransparentRefractionConfig,
    TransparentRefractionMaterialParams, TransparentRefractionPart, transparent_pbr_vertex_layout,
};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, DepthState, DepthStencilAttachmentDesc, DrawCommand,
    DrawPrimitive, DrawSortMode, GraphicsPipelineDesc, LoadOp, MeshId, OutputColorContract,
    PassCommand, PassDesc, PassKind, PassResourceAccess, PassResourceBinding, PolygonMode,
    PrimitiveTopology, RenderPassBucket, RenderResult, RenderStrategy, RenderableInstanceEntry,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderReflectionDesc, ShaderStage,
    SortedInstanceMetadata, StencilState, StoreOp, StrategyFrameInput, StrategyFramePlan,
    filter_and_sort_instances, look_at_rh_glam, perspective_rh_zo_reverse_z_glam,
};

/// 最小不透明顶点色顶点着色器（仅用于构造测试不透明背景与前景遮挡物）。
#[rustfmt::skip]
const OPAQUE_COLOR_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000028, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x000b000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000013, 0x00000019,
    0x00000024, 0x00000025, 0x00000027, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004,
    0x6e69616d, 0x00000000, 0x00060005, 0x0000000b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000,
    0x00060006, 0x0000000b, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000000b,
    0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x0000000b, 0x00000002,
    0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x0000000b, 0x00000003, 0x435f6c67,
    0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x0000000d, 0x00000000, 0x00050005, 0x00000011,
    0x7161704f, 0x63506575, 0x00000000, 0x00040006, 0x00000011, 0x00000000, 0x0070766d, 0x00030005,
    0x00000013, 0x00006370, 0x00040005, 0x00000019, 0x705f6e69, 0x0000736f, 0x00050005, 0x00000024,
    0x5f74756f, 0x6f6c6f63, 0x00000072, 0x00050005, 0x00000025, 0x635f6e69, 0x726f6c6f, 0x00000000,
    0x00050005, 0x00000027, 0x6e5f6e69, 0x616d726f, 0x0000006c, 0x00030047, 0x0000000b, 0x00000002,
    0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000b, 0x00000001,
    0x0000000b, 0x00000001, 0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
    0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x00000011, 0x00000002, 0x00040048,
    0x00000011, 0x00000000, 0x00000005, 0x00050048, 0x00000011, 0x00000000, 0x00000007, 0x00000010,
    0x00050048, 0x00000011, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000019, 0x0000001e,
    0x00000000, 0x00040047, 0x00000024, 0x0000001e, 0x00000000, 0x00040047, 0x00000025, 0x0000001e,
    0x00000002, 0x00040047, 0x00000027, 0x0000001e, 0x00000001, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000004, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009,
    0x00000001, 0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007,
    0x00000006, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b, 0x0004003b,
    0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000e, 0x0000000f, 0x00000000, 0x00040018, 0x00000010, 0x00000007, 0x00000004, 0x0003001e,
    0x00000011, 0x00000010, 0x00040020, 0x00000012, 0x00000009, 0x00000011, 0x0004003b, 0x00000012,
    0x00000013, 0x00000009, 0x00040020, 0x00000014, 0x00000009, 0x00000010, 0x00040017, 0x00000017,
    0x00000006, 0x00000003, 0x00040020, 0x00000018, 0x00000001, 0x00000017, 0x0004003b, 0x00000018,
    0x00000019, 0x00000001, 0x0004002b, 0x00000006, 0x0000001b, 0x3f800000, 0x00040020, 0x00000021,
    0x00000003, 0x00000007, 0x00040020, 0x00000023, 0x00000003, 0x00000017, 0x0004003b, 0x00000023,
    0x00000024, 0x00000003, 0x0004003b, 0x00000018, 0x00000025, 0x00000001, 0x0004003b, 0x00000018,
    0x00000027, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x00050041, 0x00000014, 0x00000015, 0x00000013, 0x0000000f, 0x0004003d, 0x00000010,
    0x00000016, 0x00000015, 0x0004003d, 0x00000017, 0x0000001a, 0x00000019, 0x00050051, 0x00000006,
    0x0000001c, 0x0000001a, 0x00000000, 0x00050051, 0x00000006, 0x0000001d, 0x0000001a, 0x00000001,
    0x00050051, 0x00000006, 0x0000001e, 0x0000001a, 0x00000002, 0x00070050, 0x00000007, 0x0000001f,
    0x0000001c, 0x0000001d, 0x0000001e, 0x0000001b, 0x00050091, 0x00000007, 0x00000020, 0x00000016,
    0x0000001f, 0x00050041, 0x00000021, 0x00000022, 0x0000000d, 0x0000000f, 0x0003003e, 0x00000022,
    0x00000020, 0x0004003d, 0x00000017, 0x00000026, 0x00000025, 0x0003003e, 0x00000024, 0x00000026,
    0x000100fd, 0x00010038,
];

/// 最小不透明顶点色片元着色器。
#[rustfmt::skip]
const OPAQUE_COLOR_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000013, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
    0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00050005, 0x00000009, 0x5f74756f, 0x6f6c6f63, 0x00000072, 0x00050005, 0x0000000c,
    0x635f6e69, 0x726f6c6f, 0x00000000, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047,
    0x0000000c, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020,
    0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040017,
    0x0000000a, 0x00000006, 0x00000003, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b,
    0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x00000006, 0x0000000e, 0x3f800000, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000a,
    0x0000000d, 0x0000000c, 0x00050051, 0x00000006, 0x0000000f, 0x0000000d, 0x00000000, 0x00050051,
    0x00000006, 0x00000010, 0x0000000d, 0x00000001, 0x00050051, 0x00000006, 0x00000011, 0x0000000d,
    0x00000002, 0x00070050, 0x00000007, 0x00000012, 0x0000000f, 0x00000010, 0x00000011, 0x0000000e,
    0x0003003e, 0x00000009, 0x00000012, 0x000100fd, 0x00010038,
];

/// 构造矩形平面网格（指定 `[x_min, x_max] x [y_min, y_max]`、深度 `z`、法线与顶点 RGB 色）。
fn colored_quad_mesh(
    x_min: f32,
    x_max: f32,
    y_min: f32,
    y_max: f32,
    z: f32,
    normal: [f32; 3],
    color: [f32; 3],
) -> (Vec<PbrVertex>, Vec<u32>) {
    let tangent = [1.0, 0.0, 0.0, 1.0];
    let vertices = vec![
        PbrVertex {
            position: [x_min, y_min, z],
            normal,
            tangent,
            uv0: [0.0, 1.0],
            color,
            pad: 0.0,
        },
        PbrVertex {
            position: [x_max, y_min, z],
            normal,
            tangent,
            uv0: [1.0, 1.0],
            color,
            pad: 0.0,
        },
        PbrVertex {
            position: [x_max, y_max, z],
            normal,
            tangent,
            uv0: [1.0, 0.0],
            color,
            pad: 0.0,
        },
        PbrVertex {
            position: [x_min, y_max, z],
            normal,
            tangent,
            uv0: [0.0, 0.0],
            color,
            pad: 0.0,
        },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    (vertices, indices)
}

/// 构造位于 `+Z` 轴看向原点的标准 Reverse-Z 测试相机与视图投影矩阵。
fn front_camera_and_vp(width: u32, height: u32) -> (CameraState, [[f32; 4]; 4]) {
    let fov_y_rad = 60.0_f32.to_radians();
    let camera = CameraState {
        position: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjection::Perspective { fov_y_rad },
    };
    let aspect = width as f32 / height as f32;
    let view = look_at_rh_glam(
        glam::Vec3::from_array(camera.position),
        glam::Vec3::from_array(camera.target),
        glam::Vec3::from_array(camera.up),
    );
    let proj = perspective_rh_zo_reverse_z_glam(fov_y_rad, aspect, camera.near, camera.far);
    (camera, (proj * view).to_cols_array_2d())
}

/// 测试用自定义策略：不透明 Pass -> 场景快照 -> 半透明折射 Pass。
struct TransparentTestStrategy {
    opaque_clear: [f32; 4],
    opaque_layer_mask: RenderLayerMask,
    opaque_mvp: [[f32; 4]; 4],
    snapshot_part: SceneSnapshotPart,
    transparent_part: TransparentRefractionPart,
    transparent_draws: Vec<TransparentDrawInput>,
    height_fog: TransparentHeightFogHook,
}

impl RenderStrategy for TransparentTestStrategy {
    fn name(&self) -> &'static str {
        "transparent_refraction_test_strategy"
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::default()
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "scene_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let scene_hdr = CanvasId::new(0);
        let scene_depth = plan.add_canvas(CanvasDesc {
            name: "scene_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT
                | CanvasUsage::SAMPLED
                | CanvasUsage::TRANSFER_SRC,
        });

        let opaque_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
                vertex_shader: ShaderModuleDesc {
                    stage: ShaderStage::Vertex,
                    entry_point: "main".to_owned(),
                    spirv_words: OPAQUE_COLOR_VERT_SPV.to_vec(),
                    source_label: "test_opaque_color.vert".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: 64,
                        workgroup_size: [0, 0, 0],
                        bindings: Vec::new(),
                    },
                },
                fragment_shader: Some(ShaderModuleDesc {
                    stage: ShaderStage::Fragment,
                    entry_point: "main".to_owned(),
                    spirv_words: OPAQUE_COLOR_FRAG_SPV.to_vec(),
                    source_label: "test_opaque_color.frag".to_owned(),
                    reflection: ShaderReflectionDesc::default(),
                }),
                vertex_layout: transparent_pbr_vertex_layout(),
                topology: PrimitiveTopology::TriangleList,
                polygon_mode: PolygonMode::Fill,
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                depth_state: DepthState::REVERSE_Z_READ_WRITE,
                stencil_state: StencilState::default(),
                blend_states: vec![BlendState::OPAQUE],
                color_formats: vec![CanvasFormat::Rgba16Float],
                depth_stencil_format: Some(CanvasFormat::D32Float),
                msaa_samples: 1,
                push_constant_size: 64,
            }));

        let opaque_cmds = if self.opaque_layer_mask.is_empty() {
            Vec::new()
        } else {
            vec![PassCommand::Draw(DrawCommand {
                pipeline: opaque_pipeline,
                push_constants: bytemuck::bytes_of(&self.opaque_mvp).to_vec(),
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: self.opaque_layer_mask,
                    material_override: None,
                },
            })]
        };

        plan.add_pass(PassDesc {
            name: "opaque_scene".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: scene_hdr,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: scene_depth,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: scene_hdr,
                load_op: LoadOp::Clear(self.opaque_clear),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: scene_depth,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::Clear(0),
                stencil_store_op: StoreOp::Store,
                read_only: false,
            }),
            side_effect: true,
            capture_output: true,
            commands: opaque_cmds,
        });

        let has_transparent = !self.transparent_draws.is_empty();
        if let Some(snap_out) = self.snapshot_part.attach_if_needed(
            &mut plan,
            scene_hdr,
            Some(scene_depth),
            has_transparent,
        )? {
            let sampled_depth = snap_out
                .depth_canvas
                .expect("test strategy enables depth snapshot");
            self.transparent_part.attach_with_draws(
                &mut plan,
                scene_hdr,
                scene_depth,
                snap_out.color_canvas,
                sampled_depth,
                input.camera.position,
                &self.transparent_draws,
                self.height_fog,
            )?;
        }

        Ok(plan)
    }
}

#[test]
fn lavapipe_three_queue_back_to_front_blending_order_and_readonly_depth() {
    // 1. 纯 CPU 三队列（Opaque / AlphaTest / Transparent）Back-to-Front 排序核验。
    let entries = [
        RenderableInstanceEntry {
            instance_id: 1,
            mesh_id: MeshId(1),
            layer_mask: RenderLayerMask::DEFAULT,
            material: MaterialHandle::new(0),
            visible: true,
            buffer_slot: 0,
        },
        RenderableInstanceEntry {
            instance_id: 2,
            mesh_id: MeshId(2),
            layer_mask: RenderLayerMask::DEFAULT,
            material: MaterialHandle::new(1),
            visible: true,
            buffer_slot: 1,
        },
        RenderableInstanceEntry {
            instance_id: 3,
            mesh_id: MeshId(3),
            layer_mask: RenderLayerMask::DEFAULT,
            material: MaterialHandle::new(2),
            visible: true,
            buffer_slot: 2,
        },
    ];
    // quantized_depth 越大表示越远；实例 3（40000）远于实例 2（10000）。
    let metadata = [
        SortedInstanceMetadata::new(RenderPassBucket::Opaque, 30_000),
        SortedInstanceMetadata::new(RenderPassBucket::Transparent, 10_000),
        SortedInstanceMetadata::new(RenderPassBucket::Transparent, 40_000),
    ];
    let sorted = filter_and_sort_instances(
        &entries,
        Some(&metadata),
        RenderLayerMask::DEFAULT,
        None,
        Some(RenderPassBucket::Transparent),
        DrawSortMode::BackToFront,
    );
    let ordered_ids: Vec<u32> = sorted
        .matched_entries
        .iter()
        .map(|e| e.instance_id)
        .collect();
    assert_eq!(
        ordered_ids,
        vec![3, 2],
        "Transparent bucket must sort far (depth=40000, id=3) before near (depth=10000, id=2)"
    );

    // 2. Lavapipe 真实 GPU 渲染验证：故意按近先远后输入两层 50% 半透明片元，验证按远先近后正确混合。
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe inspector must initialize");
    let width = 64_u32;
    let height = 64_u32;
    let (camera, vp) = front_camera_and_vp(width, height);

    let (near_verts, near_idx) =
        colored_quad_mesh(-1.2, 1.2, -1.2, 1.2, -1.0, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
    let (far_verts, far_idx) =
        colored_quad_mesh(-1.2, 1.2, -1.2, 1.2, -2.0, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    inspector
        .upload_mesh(MeshId(10), &near_verts, &near_idx)
        .expect("upload near quad");
    inspector
        .upload_mesh(MeshId(11), &far_verts, &far_idx)
        .expect("upload far quad");
    inspector.set_instances(vec![
        RenderableInstanceEntry {
            instance_id: 10,
            mesh_id: MeshId(10),
            layer_mask: RenderLayerMask::layer(1),
            material: MaterialHandle::new(0),
            visible: true,
            buffer_slot: 0,
        },
        RenderableInstanceEntry {
            instance_id: 11,
            mesh_id: MeshId(11),
            layer_mask: RenderLayerMask::layer(2),
            material: MaterialHandle::new(0),
            visible: true,
            buffer_slot: 1,
        },
    ]);

    let mut snap_cfg = SceneSnapshotConfig::full_resolution().with_depth_snapshot(true);
    snap_cfg.side_effect = true;
    let mut trans_cfg = TransparentRefractionConfig::standard(RenderLayerMask::ALL);
    trans_cfg.side_effect = true;

    let mut strategy = TransparentTestStrategy {
        opaque_clear: [0.0, 0.0, 0.0, 1.0],
        opaque_layer_mask: RenderLayerMask::EMPTY,
        opaque_mvp: vp,
        snapshot_part: SceneSnapshotPart::new(snap_cfg).expect("snapshot part"),
        transparent_part: TransparentRefractionPart::new(trans_cfg).expect("transparent part"),
        // 故意先传近处蓝色，再传远处红色，验证零件内部自动按 Back-to-Front 排成先红后蓝。
        transparent_draws: vec![
            TransparentDrawInput {
                layer_mask: RenderLayerMask::layer(1),
                world_position: [0.0, 0.0, -1.0],
                mvp: vp,
                material: TransparentRefractionMaterialParams {
                    base_color: [1.0, 1.0, 1.0, 0.5],
                    transmission: 0.0,
                    ior: 1.5,
                    thickness: 0.0,
                },
            },
            TransparentDrawInput {
                layer_mask: RenderLayerMask::layer(2),
                world_position: [0.0, 0.0, -2.0],
                mvp: vp,
                material: TransparentRefractionMaterialParams {
                    base_color: [1.0, 1.0, 1.0, 0.5],
                    transmission: 0.0,
                    ior: 1.5,
                    thickness: 0.0,
                },
            },
        ],
        height_fog: TransparentHeightFogHook::disabled(),
    };

    let mut input = StrategyFrameInput::new(width, height);
    input.camera = camera;
    let captures = PassCaptureRequestSet::new()
        .with_canvas("transparent_refraction", "scene_hdr")
        .with_canvas("opaque_scene", "scene_depth");
    let report = inspector
        .capture_strategy(&mut strategy, &input, &captures)
        .expect("execute transparent blending order pass");

    let hdr_cap = report
        .find_capture("transparent_refraction", Some("scene_hdr"))
        .expect("captured transparent scene_hdr");
    let pixels = hdr_cap
        .as_rgba16f_f32()
        .expect("decode Rgba16Float scene_hdr");
    let center = pixels[((height / 2) * width + (width / 2)) as usize];
    // 正确 Back-to-Front（先红后蓝，各 50% alpha）：R = 0.25, G = 0.0, B = 0.50。
    assert!(
        (center[0] - 0.25).abs() < 0.03
            && center[1].abs() < 0.02
            && (center[2] - 0.50).abs() < 0.03
            && center[2] > center[0] * 1.6,
        "Back-to-Front 50% far-red + 50% near-blue must produce ~(0.25, 0.0, 0.50), got {center:?}"
    );

    // 验证半透明 Pass 未覆写深度缓冲（中心深度仍保持清屏值 0.0）。
    let depth_cap = report
        .find_capture("opaque_scene", Some("scene_depth"))
        .expect("captured scene_depth");
    let depths = depth_cap
        .as_f32_samples()
        .expect("decode D32Float scene_depth");
    let center_depth = depths[((height / 2) * width + (width / 2)) as usize];
    assert!(
        center_depth.abs() < 1e-5,
        "transparent pass must keep depth_write=false; expected background clear depth 0.0, got {center_depth}"
    );
}

#[test]
fn lavapipe_refraction_uv_shift_and_zero_foreground_bleeding() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe inspector must initialize");
    let width = 64_u32;
    let height = 64_u32;
    let (camera, vp) = front_camera_and_vp(width, height);

    // 左红右绿不透明背景板（位于 z = -3.0）。
    let (bg_left_v, bg_left_i) =
        colored_quad_mesh(-6.0, 0.0, -4.0, 4.0, -3.0, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let (bg_right_v, bg_right_i) =
        colored_quad_mesh(0.0, 6.0, -4.0, 4.0, -3.0, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
    // 蓝色不透明前景遮挡物（位于 z = +0.5，在玻璃前方，覆盖右半屏 x >= 0）。
    let (fg_right_v, fg_right_i) =
        colored_quad_mesh(0.0, 4.0, -4.0, 4.0, 0.5, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
    // 法线向 +X 倾斜的折射玻璃板（位于 z = -1.0，覆盖画面中心）。
    let tilted_normal = [0.65, 0.0, 0.76];
    let (glass_v, glass_i) =
        colored_quad_mesh(-2.0, 2.0, -2.0, 2.0, -1.0, tilted_normal, [1.0, 1.0, 1.0]);

    inspector
        .upload_mesh(MeshId(20), &bg_left_v, &bg_left_i)
        .expect("upload bg left");
    inspector
        .upload_mesh(MeshId(21), &bg_right_v, &bg_right_i)
        .expect("upload bg right");
    inspector
        .upload_mesh(MeshId(22), &fg_right_v, &fg_right_i)
        .expect("upload fg right");
    inspector
        .upload_mesh(MeshId(23), &glass_v, &glass_i)
        .expect("upload glass");

    let layer_bg = RenderLayerMask::layer(0);
    let layer_fg = RenderLayerMask::layer(1);
    let layer_glass = RenderLayerMask::layer(2);

    inspector.set_instances(vec![
        RenderableInstanceEntry {
            instance_id: 20,
            mesh_id: MeshId(20),
            layer_mask: layer_bg,
            material: MaterialHandle::new(0),
            visible: true,
            buffer_slot: 0,
        },
        RenderableInstanceEntry {
            instance_id: 21,
            mesh_id: MeshId(21),
            layer_mask: layer_bg,
            material: MaterialHandle::new(0),
            visible: true,
            buffer_slot: 1,
        },
        RenderableInstanceEntry {
            instance_id: 22,
            mesh_id: MeshId(22),
            layer_mask: layer_fg,
            material: MaterialHandle::new(0),
            visible: true,
            buffer_slot: 2,
        },
        RenderableInstanceEntry {
            instance_id: 23,
            mesh_id: MeshId(23),
            layer_mask: layer_glass,
            material: MaterialHandle::new(0),
            visible: true,
            buffer_slot: 3,
        },
    ]);

    let mut input = StrategyFrameInput::new(width, height);
    input.camera = camera;
    let probe_idx = ((height / 2) * width + (width / 2 - 3)) as usize;

    // 子用例 A：无前景遮挡，验证折射使中心偏左 3px 的像素向右偏移采样到右半屏绿色背景。
    let mut snap_cfg = SceneSnapshotConfig::full_resolution().with_depth_snapshot(true);
    snap_cfg.side_effect = true;
    let mut trans_cfg = TransparentRefractionConfig::standard(RenderLayerMask::ALL);
    trans_cfg.side_effect = true;

    let mut refract_strategy = TransparentTestStrategy {
        opaque_clear: [0.0, 0.0, 0.0, 1.0],
        opaque_layer_mask: layer_bg,
        opaque_mvp: vp,
        snapshot_part: SceneSnapshotPart::new(snap_cfg.clone()).expect("snapshot part"),
        transparent_part: TransparentRefractionPart::new(trans_cfg.clone())
            .expect("transparent part"),
        transparent_draws: vec![TransparentDrawInput {
            layer_mask: layer_glass,
            world_position: [0.0, 0.0, -1.0],
            mvp: vp,
            material: TransparentRefractionMaterialParams {
                base_color: [1.0, 1.0, 1.0, 0.0],
                transmission: 1.0,
                ior: 1.6,
                thickness: 1.5,
            },
        }],
        height_fog: TransparentHeightFogHook::disabled(),
    };
    let captures = PassCaptureRequestSet::new().with_canvas("transparent_refraction", "scene_hdr");
    let refract_report = inspector
        .capture_strategy(&mut refract_strategy, &input, &captures)
        .expect("execute refraction uv shift");
    let refract_pixels = refract_report
        .find_capture("transparent_refraction", Some("scene_hdr"))
        .expect("refract hdr")
        .as_rgba16f_f32()
        .expect("decode refract hdr");
    let probe_refract = refract_pixels[probe_idx];
    assert!(
        probe_refract[1] > 0.7 && probe_refract[0] < 0.3,
        "tilted refractive glass just left of center must shift UV into right green backdrop, got {probe_refract:?}"
    );

    // 对照组：thickness = 0.0（零折射偏移）时同一像素应直接透出左半屏红色背景。
    refract_strategy.transparent_draws[0].material.thickness = 0.0;
    let unshifted_report = inspector
        .capture_strategy(&mut refract_strategy, &input, &captures)
        .expect("execute zero-thickness reference");
    let unshifted_pixels = unshifted_report
        .find_capture("transparent_refraction", Some("scene_hdr"))
        .expect("unshifted hdr")
        .as_rgba16f_f32()
        .expect("decode unshifted hdr");
    let probe_unshifted = unshifted_pixels[probe_idx];
    assert!(
        probe_unshifted[0] > 0.7 && probe_unshifted[1] < 0.3,
        "zero-thickness glass just left of center must stay on left red backdrop, got {probe_unshifted:?}"
    );

    // 子用例 B：在右半屏玻璃前方放置蓝色不透明前景遮挡物，验证零前景渗色（自动回退原屏幕 UV）。
    let mut fg_strategy = TransparentTestStrategy {
        opaque_clear: [0.0, 0.0, 0.0, 1.0],
        opaque_layer_mask: layer_bg | layer_fg,
        opaque_mvp: vp,
        snapshot_part: SceneSnapshotPart::new(snap_cfg).expect("snapshot part"),
        transparent_part: TransparentRefractionPart::new(trans_cfg).expect("transparent part"),
        transparent_draws: vec![TransparentDrawInput {
            layer_mask: layer_glass,
            world_position: [0.0, 0.0, -1.0],
            mvp: vp,
            material: TransparentRefractionMaterialParams {
                base_color: [1.0, 1.0, 1.0, 0.0],
                transmission: 1.0,
                ior: 1.6,
                thickness: 1.5,
            },
        }],
        height_fog: TransparentHeightFogHook::disabled(),
    };
    let fg_report = inspector
        .capture_strategy(&mut fg_strategy, &input, &captures)
        .expect("execute foreground bleeding guard");
    let fg_pixels = fg_report
        .find_capture("transparent_refraction", Some("scene_hdr"))
        .expect("fg hdr")
        .as_rgba16f_f32()
        .expect("decode fg hdr");
    let probe_fg = fg_pixels[probe_idx];
    assert!(
        probe_fg[2] < 0.05 && probe_fg[0] > 0.7,
        "foreground blue occluder must NOT bleed into refracted glass (fallback to red screen UV), got {probe_fg:?}"
    );
    // 右半屏前景不透明物体自身必须通过硬件深度测试完全遮挡后方玻璃。
    let right_fg_pixel = fg_pixels[((height / 2) * width + (width * 3 / 4)) as usize];
    assert!(
        right_fg_pixel[2] > 0.8 && right_fg_pixel[0] < 0.1 && right_fg_pixel[1] < 0.1,
        "opaque foreground blue occluder must occlude transparent glass behind it, got {right_fg_pixel:?}"
    );
}

#[test]
fn lavapipe_half_res_snapshot_auto_skip_and_height_fog_hook() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe inspector must initialize");
    let width = 64_u32;
    let height = 64_u32;
    let (camera, vp) = front_camera_and_vp(width, height);

    let (quad_v, quad_i) =
        colored_quad_mesh(-1.5, 1.5, -1.5, 1.5, -1.5, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    inspector
        .upload_mesh(MeshId(30), &quad_v, &quad_i)
        .expect("upload quad");
    let layer_quad = RenderLayerMask::layer(3);
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 30,
        mesh_id: MeshId(30),
        layer_mask: layer_quad,
        material: MaterialHandle::new(0),
        visible: true,
        buffer_slot: 0,
    }]);

    let mut input = StrategyFrameInput::new(width, height);
    input.camera = camera;

    // 1. 场景无半透明实例时自动跳过快照与半透明 Pass。
    let mut skip_strategy = TransparentTestStrategy {
        opaque_clear: [0.2, 0.4, 0.6, 1.0],
        opaque_layer_mask: RenderLayerMask::EMPTY,
        opaque_mvp: vp,
        snapshot_part: SceneSnapshotPart::new(
            SceneSnapshotConfig::half_resolution().with_depth_snapshot(true),
        )
        .expect("half-res snapshot"),
        transparent_part: TransparentRefractionPart::new(TransparentRefractionConfig::standard(
            RenderLayerMask::ALL,
        ))
        .expect("transparent part"),
        transparent_draws: Vec::new(),
        height_fog: TransparentHeightFogHook::disabled(),
    };
    let skip_captures = PassCaptureRequestSet::new().with_canvas("opaque_scene", "scene_hdr");
    let skip_report = inspector
        .capture_strategy(&mut skip_strategy, &input, &skip_captures)
        .expect("execute skipped transparent pipeline");
    let executed_names: Vec<&str> = skip_report
        .diagnostics
        .passes
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(
        executed_names,
        vec!["opaque_scene"],
        "when no transparent instances exist, snapshot and transparent passes must be skipped"
    );

    // 2. HALF_VIEWPORT 快照分辨率 + 片元级高度雾挂点核验。
    let mut half_cfg = SceneSnapshotConfig::half_resolution().with_depth_snapshot(true);
    half_cfg.side_effect = true;
    let mut trans_cfg = TransparentRefractionConfig::standard(RenderLayerMask::ALL);
    trans_cfg.side_effect = true;

    let fog_cfg = HeightFogConfig {
        enabled: true,
        fog_color: [0.0, 1.0, 1.0],
        density: 0.5,
        height_falloff: 0.0,
        base_height: 0.0,
        start_distance: 0.0,
        max_opacity: 1.0,
        ..HeightFogConfig::default()
    };

    let mut fog_strategy = TransparentTestStrategy {
        opaque_clear: [0.2, 0.4, 0.6, 1.0],
        opaque_layer_mask: RenderLayerMask::EMPTY,
        opaque_mvp: vp,
        snapshot_part: SceneSnapshotPart::new(half_cfg).expect("half snapshot"),
        transparent_part: TransparentRefractionPart::new(trans_cfg).expect("transparent part"),
        transparent_draws: vec![TransparentDrawInput {
            layer_mask: layer_quad,
            world_position: [0.0, 0.0, -1.5],
            mvp: vp,
            material: TransparentRefractionMaterialParams {
                base_color: [1.0, 1.0, 1.0, 1.0],
                transmission: 0.0,
                ior: 1.5,
                thickness: 0.0,
            },
        }],
        height_fog: TransparentHeightFogHook::from_height_fog_config(&fog_cfg),
    };
    let fog_captures = PassCaptureRequestSet::new()
        .with_canvas("scene_color_snapshot", "scene_color_opaque_copy")
        .with_canvas("transparent_refraction", "scene_hdr");
    let fog_report = inspector
        .capture_strategy(&mut fog_strategy, &input, &fog_captures)
        .expect("execute half-res snapshot + fog hook");

    let snap_cap = fog_report
        .find_capture("scene_color_snapshot", Some("scene_color_opaque_copy"))
        .expect("half-res snapshot capture");
    assert_eq!(snap_cap.width, width / 2);
    assert_eq!(snap_cap.height, height / 2);
    let snap_pixels = snap_cap
        .as_rgba16f_f32()
        .expect("decode half-res Rgba16Float snapshot");
    let snap_center =
        snap_pixels[((snap_cap.height / 2) * snap_cap.width + snap_cap.width / 2) as usize];
    assert!(
        (snap_center[0] - 0.2).abs() < 0.02
            && (snap_center[1] - 0.4).abs() < 0.02
            && (snap_center[2] - 0.6).abs() < 0.02,
        "half-res snapshot must accurately copy opaque HDR color (0.2, 0.4, 0.6), got {snap_center:?}"
    );

    let fogged_cap = fog_report
        .find_capture("transparent_refraction", Some("scene_hdr"))
        .expect("fogged transparent hdr");
    let fogged_pixels = fogged_cap
        .as_rgba16f_f32()
        .expect("decode fogged transparent hdr");
    let fog_center = fogged_pixels[((height / 2) * width + (width / 2)) as usize];
    // 纯红片元在强青色高度雾（density=0.5, dist~4.5）作用下，G/B 通道显著抬升、R 通道显著衰减。
    assert!(
        fog_center[1] > 0.6 && fog_center[2] > 0.6 && fog_center[0] < 0.4,
        "height fog hook must blend cyan fog onto distant red transparent quad, got {fog_center:?}"
    );
}
