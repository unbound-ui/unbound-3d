//! 端到端 Lavapipe 验收回归测试（Issue #178 / ADR-0003）：
//!
//! 1. 严格仅通过 `unbound-3d-render` 公开底座 API（零 `ash::vk` 导入、零私有 Vulkan 代码）
//!    拼装一套最小自定义风格化 [`RenderStrategy`]（`StylizedToonStrategy`），完整覆盖：
//!    - Graphics + Compute 多 Pass 混排与自动 `Synchronization2` 同步屏障；
//!    - 自定义 Slang 着色器（`.slang` 源码 + 预编译 `.spv` 与 `.refl.json`）；
//!    - 8 位硬件 Stencil 遮罩写入/比对与 `BlendState::ALPHA_BLEND` 混合配置；
//!    - 64 位 `RenderLayerMask` 按位实例过滤（命中渲染 + 未命中彻底剔除）；
//!    - 死 Pass 自动裁剪与确定性 [`RenderDiagnosticsSnapshot`] 校验。
//! 2. 在同进程双视口中分别挂载 `StylizedToonStrategy` 与官方 [`DefaultPbrStrategy`]，
//!    通过 [`SharedHostAssetPool`] 验证资产显存共享、两视口离屏像素各自准确、
//!    运行期热修改互不串帧、`SrgbEncodedUnorm8` 出口契约与 `DeviceLost` 恢复一致性。

use std::f32::consts::PI;
use std::path::PathBuf;

use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, DebugShadingMode, FrontFace, Mat4, MaterialHandle,
    MeshData, PbrMaterial, PbrVertex, RenderLayerMask, RenderQualityTier, Submesh, TextureSlot,
    Vec3, generate_tangents,
};
use unbound_3d_host::{
    DEFAULT_PBR_STRATEGY_NAME, MeshId, OutputColorContract, RenderStrategy, SceneInstance,
    SharedHostAssetPool, StrategyFrameInput, StrategyFramePlan, Viewport3DHostController,
};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, CompareOp, ComputePipelineDesc, DepthState,
    DepthStencilAttachmentDesc, DispatchComputeCommand, DrawCommand, DrawPrimitive,
    GraphicsPipelineDesc, LoadOp, OffscreenGraphSession, PassCaptureTarget, PassCommand, PassDesc,
    PassKind, PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology,
    RenderPassStatus, RenderResult, RenderableInstanceEntry, ShaderModuleDesc, ShaderPipelineDesc,
    ShaderStage, SlangOptimizationLevel, SlangcCompileRequest, SlangcToolchain, StencilFaceState,
    StencilOp, StencilState, StoreOp, TextureRgba8, VertexAttributeDesc, VertexAttributeFormat,
    VertexBindingDesc, VertexInputLayout, load_spirv_module_from_files, look_at_rh_glam,
    orthographic_rh_zo_reverse_z_glam,
};
use unbound_app::testing::{OffscreenInitError, OffscreenTestHarness};
use unbound_gpu::{Camera, PassLayer, SceneUpload, ViewportId, ViewportRenderPassDesc};
use unbound_ui::canvas::UiCanvas;
use unbound_ui::desktop::{
    AppConfig, AppContext, FacadeAppAdapter, UnboundApp, ViewportPassRegistrar,
};

/// 角色主几何图层（写入 Stencil = 1 并接受 Stencil 遮罩染色）。
const LAYER_CHARACTER: RenderLayerMask = RenderLayerMask::layer(0);

/// 半透明叠加层图层（仅在 Stencil != 1 区域进行 Alpha Blend）。
const LAYER_OVERLAY: RenderLayerMask = RenderLayerMask::layer(1);

/// 策略未订阅的隐藏调试图层（用于验证 `RenderLayerMask` 按位过滤完全剔除）。
const LAYER_HIDDEN: RenderLayerMask = RenderLayerMask::layer(2);

#[derive(Debug, Clone, Copy)]
struct StylizedMeshPush {
    view_proj: [[f32; 4]; 4],
    base_color: [f32; 4],
}

impl StylizedMeshPush {
    fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(80);
        for col in self.view_proj {
            for v in col {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for v in self.base_color {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
struct StylizedTintPush {
    tint_rgba: [f32; 4],
}

impl StylizedTintPush {
    fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        for v in self.tint_rgba {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
struct StylizedPostPush {
    width: u32,
    height: u32,
    outline_threshold: f32,
    cel_steps: f32,
}

impl StylizedPostPush {
    fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.extend_from_slice(&self.outline_threshold.to_le_bytes());
        out.extend_from_slice(&self.cel_steps.to_le_bytes());
        out
    }
}

/// 仅通过 `unbound-3d-render` 公开 API 拼装的最小自定义风格化 [`RenderStrategy`]。
#[derive(Clone)]
struct StylizedToonStrategy {
    mesh_vert: ShaderModuleDesc,
    mesh_frag: ShaderModuleDesc,
    fullscreen_vert: ShaderModuleDesc,
    tint_frag: ShaderModuleDesc,
    post_comp: ShaderModuleDesc,
    tint_rgba: [f32; 4],
    include_dead_pass: bool,
}

impl StylizedToonStrategy {
    fn load(tint_rgba: [f32; 4], include_dead_pass: bool) -> Self {
        let spv_dir = shader_root().join("spv");
        let load_mod = |name: &str, stage: ShaderStage| {
            load_spirv_module_from_files(
                stage,
                "main",
                name,
                &spv_dir.join(format!("{name}.spv")),
                &spv_dir.join(format!("{name}.refl.json")),
            )
            .unwrap_or_else(|err| panic!("failed to load prebuilt shader {name}: {err}"))
        };
        Self {
            mesh_vert: load_mod("stylized_mesh.vert", ShaderStage::Vertex),
            mesh_frag: load_mod("stylized_mesh.frag", ShaderStage::Fragment),
            fullscreen_vert: load_mod("stylized_fullscreen.vert", ShaderStage::Vertex),
            tint_frag: load_mod("stylized_tint.frag", ShaderStage::Fragment),
            post_comp: load_mod("stylized_post.comp", ShaderStage::Compute),
            tint_rgba,
            include_dead_pass,
        }
    }

    fn pbr_vertex_layout() -> VertexInputLayout {
        let stride = u32::try_from(core::mem::size_of::<PbrVertex>()).expect("PbrVertex stride");
        VertexInputLayout {
            bindings: vec![VertexBindingDesc {
                binding: 0,
                stride,
                per_instance: false,
            }],
            attributes: vec![
                VertexAttributeDesc {
                    location: 0,
                    binding: 0,
                    format: VertexAttributeFormat::Float3,
                    offset: 0,
                },
                VertexAttributeDesc {
                    location: 1,
                    binding: 0,
                    format: VertexAttributeFormat::Float3,
                    offset: 12,
                },
            ],
        }
    }

    fn ortho_view_proj(width: u32, height: u32) -> [[f32; 4]; 4] {
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let half_h = 2.0_f32;
        let view = look_at_rh_glam(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, Vec3::Y);
        let proj = orthographic_rh_zo_reverse_z_glam(half_h, aspect, 0.1, 20.0);
        (proj * view).to_cols_array_2d()
    }
}

impl RenderStrategy for StylizedToonStrategy {
    fn name(&self) -> &'static str {
        "custom_stylized_toon_v1"
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: input.output_format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let output_canvas = plan.output_canvas;

        let scene_color = plan.add_canvas(CanvasDesc {
            name: "stylized_scene_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::STORAGE | CanvasUsage::TRANSFER_SRC,
        });
        let scene_depth_stencil = plan.add_canvas(CanvasDesc {
            name: "stylized_depth_stencil".to_owned(),
            format: CanvasFormat::D32FloatS8Uint,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT,
        });

        let stencil_write_face = StencilFaceState {
            fail_op: StencilOp::Keep,
            pass_op: StencilOp::Replace,
            depth_fail_op: StencilOp::Keep,
            compare_op: CompareOp::Always,
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 1,
        };
        let stencil_equal_face = StencilFaceState {
            fail_op: StencilOp::Keep,
            pass_op: StencilOp::Keep,
            depth_fail_op: StencilOp::Keep,
            compare_op: CompareOp::Equal,
            compare_mask: 0xFF,
            write_mask: 0x00,
            reference: 1,
        };
        let stencil_not_equal_face = StencilFaceState {
            fail_op: StencilOp::Keep,
            pass_op: StencilOp::Keep,
            depth_fail_op: StencilOp::Keep,
            compare_op: CompareOp::NotEqual,
            compare_mask: 0xFF,
            write_mask: 0x00,
            reference: 1,
        };

        // 管线 0：主角色卡通渲染 + 写入硬件 8 位 Stencil = 1。
        let p_character = plan.add_pipeline(ShaderPipelineDesc::Graphics(Box::new(
            GraphicsPipelineDesc {
                vertex_shader: self.mesh_vert.clone(),
                fragment_shader: Some(self.mesh_frag.clone()),
                vertex_layout: Self::pbr_vertex_layout(),
                topology: PrimitiveTopology::TriangleList,
                polygon_mode: PolygonMode::Fill,
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                depth_state: DepthState::REVERSE_Z_READ_WRITE,
                stencil_state: StencilState {
                    enabled: true,
                    front: stencil_write_face,
                    back: stencil_write_face,
                },
                blend_states: vec![BlendState::OPAQUE],
                color_formats: vec![CanvasFormat::Rgba8Unorm],
                depth_stencil_format: Some(CanvasFormat::D32FloatS8Uint),
                msaa_samples: 1,
                push_constant_size: 80,
            },
        )));

        // 管线 1：全屏三角形 + Stencil == 1 + Alpha Blend 风格化染色。
        let p_stencil_tint = plan.add_pipeline(ShaderPipelineDesc::Graphics(Box::new(
            GraphicsPipelineDesc {
                vertex_shader: self.fullscreen_vert.clone(),
                fragment_shader: Some(self.tint_frag.clone()),
                vertex_layout: VertexInputLayout::default(),
                topology: PrimitiveTopology::TriangleList,
                polygon_mode: PolygonMode::Fill,
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                depth_state: DepthState::DISABLED,
                stencil_state: StencilState {
                    enabled: true,
                    front: stencil_equal_face,
                    back: stencil_equal_face,
                },
                blend_states: vec![BlendState::ALPHA_BLEND],
                color_formats: vec![CanvasFormat::Rgba8Unorm],
                depth_stencil_format: Some(CanvasFormat::D32FloatS8Uint),
                msaa_samples: 1,
                push_constant_size: 16,
            },
        )));

        // 管线 2：叠加层网格 + Stencil != 1 + Alpha Blend。
        let p_overlay = plan.add_pipeline(ShaderPipelineDesc::Graphics(Box::new(
            GraphicsPipelineDesc {
                vertex_shader: self.mesh_vert.clone(),
                fragment_shader: Some(self.mesh_frag.clone()),
                vertex_layout: Self::pbr_vertex_layout(),
                topology: PrimitiveTopology::TriangleList,
                polygon_mode: PolygonMode::Fill,
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                depth_state: DepthState::DISABLED,
                stencil_state: StencilState {
                    enabled: true,
                    front: stencil_not_equal_face,
                    back: stencil_not_equal_face,
                },
                blend_states: vec![BlendState::ALPHA_BLEND],
                color_formats: vec![CanvasFormat::Rgba8Unorm],
                depth_stencil_format: Some(CanvasFormat::D32FloatS8Uint),
                msaa_samples: 1,
                push_constant_size: 80,
            },
        )));

        // 管线 3：Compute 后处理（卡通色阶量化 + 邻域描边 + sRGB 编码输出）。
        let p_compute_post = plan.add_pipeline(ShaderPipelineDesc::Compute(ComputePipelineDesc {
            compute_shader: self.post_comp.clone(),
            workgroup_size: [8, 8, 1],
            push_constant_size: 16,
        }));

        let view_proj = Self::ortho_view_proj(input.viewport_width, input.viewport_height);
        let char_push = StylizedMeshPush {
            view_proj,
            base_color: [0.08, 0.48, 0.92, 1.0],
        };
        let overlay_push = StylizedMeshPush {
            view_proj,
            base_color: [0.06, 0.88, 0.20, 0.72],
        };
        let tint_push = StylizedTintPush {
            tint_rgba: self.tint_rgba,
        };
        let post_push = StylizedPostPush {
            width: input.viewport_width,
            height: input.viewport_height,
            outline_threshold: 0.14,
            cel_steps: 4.0,
        };

        // Pass 1：仅过滤 LAYER_CHARACTER 绘制角色并写入 Stencil = 1。
        plan.add_pass(PassDesc {
            name: "stylized_character_stencil".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: scene_color,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: scene_depth_stencil,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: scene_color,
                load_op: LoadOp::Clear([0.04, 0.06, 0.12, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: scene_depth_stencil,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::Clear(0),
                stencil_store_op: StoreOp::Store,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: p_character,
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: LAYER_CHARACTER,
                    material_override: None,
                },
                push_constants: char_push.to_bytes(),
            })],
        });

        // Pass 2：Stencil == 1 全屏染色混合 + LAYER_OVERLAY 半透明叠加（Stencil != 1）。
        plan.add_pass(PassDesc {
            name: "stylized_stencil_blend_and_overlay".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: scene_color,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: scene_depth_stencil,
                    access: PassResourceAccess::DepthStencilRead,
                },
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: scene_color,
                load_op: LoadOp::Load,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: scene_depth_stencil,
                depth_load_op: LoadOp::Load,
                depth_store_op: StoreOp::DontCare,
                stencil_load_op: LoadOp::Load,
                stencil_store_op: StoreOp::DontCare,
                read_only: true,
            }),
            side_effect: false,
            capture_output: true,
            commands: vec![
                PassCommand::Draw(DrawCommand {
                    pipeline: p_stencil_tint,
                    primitive: DrawPrimitive::FullscreenTriangle,
                    push_constants: tint_push.to_bytes(),
                }),
                PassCommand::Draw(DrawCommand {
                    pipeline: p_overlay,
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: LAYER_OVERLAY,
                        material_override: None,
                    },
                    push_constants: overlay_push.to_bytes(),
                }),
            ],
        });

        // Pass 3：Compute 后处理（Graphics -> Compute 自动 Synchronization2 屏障）。
        plan.add_pass(PassDesc {
            name: "stylized_compute_cel_outline".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: scene_color,
                    access: PassResourceAccess::StorageRead,
                },
                PassResourceBinding {
                    canvas: output_canvas,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: true,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: p_compute_post,
                group_count: [
                    input.viewport_width.div_ceil(8),
                    input.viewport_height.div_ceil(8),
                    1,
                ],
                push_constants: post_push.to_bytes(),
            })],
        });

        if self.include_dead_pass {
            let dead_canvas = plan.add_canvas(CanvasDesc {
                name: "unused_stylized_scratch".to_owned(),
                format: CanvasFormat::Rgba8Unorm,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT,
            });
            plan.add_pass(PassDesc {
                name: "dead_unused_stylized_pass".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: dead_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                }],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: dead_canvas,
                    load_op: LoadOp::Clear([1.0, 0.0, 1.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: false,
                capture_output: false,
                commands: Vec::new(),
            });
        }

        plan.validate()?;
        Ok(plan)
    }
}

fn shader_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("shaders")
}

fn build_rect_mesh(x_min: f32, x_max: f32, y_min: f32, y_max: f32, z: f32) -> MeshData {
    let normal = [0.0, 0.0, 1.0];
    let tangent = [1.0, 0.0, 0.0, 1.0];
    let vertices = vec![
        PbrVertex {
            position: [x_min, y_min, z],
            normal,
            uv0: [0.0, 1.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [x_max, y_min, z],
            normal,
            uv0: [1.0, 1.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [x_max, y_max, z],
            normal,
            uv0: [1.0, 0.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [x_min, y_max, z],
            normal,
            uv0: [0.0, 0.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, 6, 0)],
        vec![PbrMaterial::default()],
    )
}

fn build_uv_sphere(radius: f32, stacks: u32, slices: u32, tex_id: Option<u32>) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for i in 0..=stacks {
        let v = (i as f32) / (stacks as f32);
        let phi = v * PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for j in 0..=slices {
            let u = (j as f32) / (slices as f32);
            let theta = u * 2.0 * PI;
            let nx = sin_phi * theta.cos();
            let ny = cos_phi;
            let nz = sin_phi * theta.sin();
            vertices.push(
                PbrVertex::new([nx * radius, ny * radius, nz * radius], [nx, ny, nz])
                    .with_uv0([u, v])
                    .with_color([0.95, 0.72, 0.38]),
            );
        }
    }
    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + (j + 1);
            let d = i * stride + (j + 1);
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }
    generate_tangents(&mut vertices, &indices);
    let mut mat = PbrMaterial::default()
        .with_base_color([0.92, 0.65, 0.35, 1.0])
        .with_metallic(0.20)
        .with_roughness(0.35);
    if let Some(id) = tex_id {
        mat = mat.with_base_color_texture(TextureSlot::srgb(id));
    }
    let idx_len = u32::try_from(indices.len()).expect("sphere index count");
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, idx_len, 0)],
        vec![mat],
    )
}

fn build_checker_rgba8(size: u32) -> TextureRgba8 {
    let mut pixels = vec![0_u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let dark = ((x / 4) + (y / 4)) % 2 == 0;
            if dark {
                pixels[idx..idx + 4].copy_from_slice(&[48, 120, 220, 255]);
            } else {
                pixels[idx..idx + 4].copy_from_slice(&[240, 210, 95, 255]);
            }
        }
    }
    TextureRgba8::new(size, size, pixels).expect("valid checker texture")
}

fn sample_rgba(rgba8: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba8[idx], rgba8[idx + 1], rgba8[idx + 2], rgba8[idx + 3]]
}

fn mean_abs_pixel_diff(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len());
    let total: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    (total as f32) / (a.len().max(1) as f32)
}

fn count_non_dark_pixels(rgba8: &[u8]) -> usize {
    rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 28 || px[1] > 28 || px[2] > 28)
        .count()
}

fn empty_scene(generation: u64) -> SceneUpload<'static> {
    SceneUpload {
        primitives: &[],
        transforms: &[],
        clips: &[],
        payloads: &[],
        generation,
        camera: Camera::ui((160.0, 120.0), 1.0),
        key_prefix: (PassLayer::Ui as u64) << 56,
        dirty_ranges: &[],
        aux_changed: false,
        backdrops: &[],
        canvas_camera: None,
        canvas_primitive_count: 0,
    }
}

struct DualViewportApp {
    controllers: Vec<Viewport3DHostController>,
}

impl UnboundApp for DualViewportApp {
    fn title(&self) -> &str {
        "Unbound 3D Stylized Dual Viewport E2E"
    }

    fn draw(&mut self, _ctx: &AppContext, _canvas: &mut UiCanvas<'_>) {}

    fn register_viewport_pass_factory(&mut self, registrar: &mut ViewportPassRegistrar) {
        for controller in &self.controllers {
            controller.register_with_registrar(registrar);
        }
    }
}

#[test]
fn e2e_custom_stylized_strategy_graphics_compute_stencil_blend_layer_mask_on_lavapipe() {
    let mut session =
        OffscreenGraphSession::new().expect("Mesa Lavapipe headless graph session must init");

    let width = 96_u32;
    let height = 96_u32;

    // 三个在水平方向互不重叠的区域：
    // - 中心 [-0.65, 0.65]：LAYER_CHARACTER（写入 Stencil = 1 + 暖红 Alpha Blend + Compute 描边）
    // - 右侧 [ 1.15, 1.85]：LAYER_OVERLAY（Stencil != 1 + 翠绿 Alpha Blend）
    // - 左侧 [-1.85,-1.15]：LAYER_HIDDEN（策略不订阅该位，必须被 RenderLayerMask 完全过滤）
    let char_mesh = build_rect_mesh(-0.65, 0.65, -0.65, 0.65, 0.0);
    let overlay_mesh = build_rect_mesh(1.15, 1.85, -0.55, 0.55, 0.0);
    let hidden_mesh = build_rect_mesh(-1.85, -1.15, -0.55, 0.55, 0.0);

    session
        .upload_mesh_data(MeshId::new(1), &char_mesh.vertices, &char_mesh.indices)
        .expect("upload character mesh");
    session
        .upload_mesh_data(
            MeshId::new(2),
            &overlay_mesh.vertices,
            &overlay_mesh.indices,
        )
        .expect("upload overlay mesh");
    session
        .upload_mesh_data(MeshId::new(3), &hidden_mesh.vertices, &hidden_mesh.indices)
        .expect("upload hidden mesh");

    session.set_instances(vec![
        RenderableInstanceEntry {
            instance_id: 1,
            mesh_id: MeshId::new(1),
            layer_mask: LAYER_CHARACTER,
            material: MaterialHandle::default(),
            visible: true,
            buffer_slot: 0,
        },
        RenderableInstanceEntry {
            instance_id: 2,
            mesh_id: MeshId::new(2),
            layer_mask: LAYER_OVERLAY,
            material: MaterialHandle::default(),
            visible: true,
            buffer_slot: 1,
        },
        RenderableInstanceEntry {
            instance_id: 3,
            mesh_id: MeshId::new(3),
            layer_mask: LAYER_HIDDEN,
            material: MaterialHandle::default(),
            visible: true,
            buffer_slot: 2,
        },
    ]);

    let mut strategy = StylizedToonStrategy::load([0.96, 0.12, 0.08, 0.60], true);
    let input = StrategyFrameInput::new(width, height);
    let captures = [
        PassCaptureTarget::pass_canvas(
            "stylized_stencil_blend_and_overlay",
            "stylized_scene_color",
        ),
        PassCaptureTarget::pass_canvas("stylized_compute_cel_outline", "output_color"),
    ];

    let report_a = session
        .execute_strategy_with_captures(&mut strategy, &input, &captures)
        .expect("first stylized frame on Lavapipe must succeed");
    let report_b = session
        .execute_strategy_with_captures(&mut strategy, &input, &captures)
        .expect("second stylized frame on Lavapipe must succeed");

    // 1. 确定性诊断快照、死 Pass 自动裁剪与抓图摘要哈希逐位一致。
    assert_eq!(report_a.diagnostics.executed_pass_count, 3);
    assert_eq!(report_a.diagnostics.culled_pass_count, 1);
    assert_eq!(
        report_a
            .diagnostics
            .find_pass("dead_unused_stylized_pass")
            .map(|p| p.status),
        Some(RenderPassStatus::Culled)
    );
    assert!(
        report_a.diagnostics.eq_deterministic(&report_b.diagnostics),
        "RenderDiagnosticsSnapshot must be deterministic across identical frames"
    );
    assert_eq!(
        report_a.deterministic_summary(),
        report_b.deterministic_summary(),
        "CapturedFrameSummary hashes must be deterministic across identical frames"
    );

    let out_cap = report_a
        .find_capture("stylized_compute_cel_outline", Some("output_color"))
        .expect("final compute output capture present");
    assert_eq!(out_cap.format, CanvasFormat::Rgba8Unorm);
    assert_eq!(out_cap.width, width);
    assert_eq!(out_cap.height, height);
    let pixels = &out_cap.raw_bytes;

    // 2. 采样角落背景像素（Stencil == 0，未命中任何物体；清屏色 [0.04, 0.06, 0.12] 经 4-step 量化归零）。
    let bg_px = sample_rgba(pixels, width, 2, 2);
    assert_eq!(
        bg_px,
        [0, 0, 0, 255],
        "stylized background corner must quantize cleanly to opaque black, got {bg_px:?}"
    );

    // 3. 采样左侧 LAYER_HIDDEN 所在区域（x ≈ 12, y = 48）：必须被 RenderLayerMask 完全剔除，等于背景色。
    let hidden_px = sample_rgba(pixels, width, 12, height / 2);
    assert_eq!(
        hidden_px, bg_px,
        "LAYER_HIDDEN instance must be filtered out by RenderLayerMask, got {hidden_px:?} vs bg {bg_px:?}"
    );

    // 4. 采样中心 LAYER_CHARACTER 区域（x = 48, y = 48）：
    //    原角色为海蓝色 [0.08, 0.48, 0.92]，经 Stencil == 1 全屏暖红 Alpha Blend ([0.96, 0.12, 0.08, 0.60])
    //    混色后红色通道跃升至 ~0.60 线性（sRGB > 180），蓝色通道保留明显分量。
    let char_px = sample_rgba(pixels, width, width / 2, height / 2);
    assert!(
        char_px[0] > 170 && char_px[2] > 110 && char_px != bg_px,
        "character center must reflect stencil-masked red alpha blend over blue base, got {char_px:?}"
    );

    // 5. 采样右侧 LAYER_OVERLAY 区域（x ≈ 84, y = 48）：
    //    Stencil != 1 且绿色通道主导（线性混色 ~0.65 -> 4-step 量化至 0.75 -> sRGB 编码 ~225，显著高于线性值 191），
    //    定量验证第二图层过滤、Alpha Blend 与 SrgbEncodedUnorm8 编码曲线均生效且未受 Stencil == 1 染色污染。
    let overlay_px = sample_rgba(pixels, width, 84, height / 2);
    assert!(
        (220..=230).contains(&overlay_px[1]) && overlay_px[1] > overlay_px[0] + 100,
        "overlay region must render sRGB-encoded 0.75 green (~225, vs linear 191) without stencil tint spill, got {overlay_px:?}"
    );

    // 6. 验证 Compute Pass 邻域描边检测在中心角色边界多条扫描线上产出深色墨线像素。
    let mut outline_pixels = 0_usize;
    let mid_y = height / 2;
    for y in [mid_y.saturating_sub(4), mid_y, mid_y + 4] {
        for x in 20..(width - 20) {
            let px = sample_rgba(pixels, width, x, y);
            // 描边色线性 [0.02, 0.01, 0.05] -> sRGB 约 [38, 25, 63]，显著暗于角色与叠加层且不同于背景。
            if px[0] < 55 && px[1] < 45 && px[2] < 85 && px != bg_px {
                outline_pixels += 1;
            }
        }
    }
    assert!(
        outline_pixels >= 6,
        "compute outline pass must emit dark cel outline pixels along character silhouette, found {outline_pixels}"
    );
}

#[test]
fn e2e_dual_viewport_mixed_stylized_and_default_pbr_shares_vram_with_zero_cross_talk() {
    let shared_pool = SharedHostAssetPool::new();
    let vp_pbr_id = ViewportId::new(301);
    let vp_stylized_id = ViewportId::new(302);

    let vp_pbr = shared_pool
        .create_viewport_controller(vp_pbr_id)
        .with_debug_label("e2e-dual-vp-pbr");
    let vp_stylized =
        Viewport3DHostController::with_shared_assets(vp_stylized_id, shared_pool.clone())
            .with_debug_label("e2e-dual-vp-stylized");

    // 共享全局资产池：同一份球体网格（MeshId(1)）同时供 DefaultPbrStrategy 与 StylizedToonStrategy 复用。
    let shared_sphere_id = MeshId::new(1);
    let overlay_quad_id = MeshId::new(2);
    let hidden_quad_id = MeshId::new(3);

    shared_pool.upload_texture(11, build_checker_rgba8(32));
    shared_pool.set_pool_mesh(shared_sphere_id, build_uv_sphere(0.75, 14, 20, Some(11)));
    shared_pool.set_pool_mesh(
        overlay_quad_id,
        build_rect_mesh(1.15, 1.85, -0.55, 0.55, 0.0),
    );
    shared_pool.set_pool_mesh(
        hidden_quad_id,
        build_rect_mesh(-1.85, -1.15, -0.55, 0.55, 0.0),
    );
    shared_pool.set_material_bytes(MaterialHandle::new(1), vec![0x5A; 64]);
    shared_pool.set_skin_matrices(vec![unbound_3d_host::Mat3x4::IDENTITY; 2]);

    // 视口 A：官方 DefaultPbrStrategy。
    vp_pbr.set_quality_tier(RenderQualityTier::Studio);
    vp_pbr.set_shadows_enabled(true);
    vp_pbr.set_clear_color([0.01, 0.01, 0.02, 1.0]);
    vp_pbr.set_camera(Some(CameraState {
        position: [0.0, 0.3, 2.8],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }));
    vp_pbr.set_instances(vec![SceneInstance::new(
        1,
        shared_sphere_id,
        Mat4::IDENTITY,
    )]);

    // 视口 B：自定义 StylizedToonStrategy（复用同一 shared_sphere_id 显存 + 附加过滤图层实例）。
    vp_stylized.set_render_strategy(StylizedToonStrategy::load([0.96, 0.12, 0.08, 0.60], true));
    vp_stylized.set_instances(vec![
        SceneInstance::new(10, shared_sphere_id, Mat4::IDENTITY).with_layer_mask(LAYER_CHARACTER),
        SceneInstance::new(11, overlay_quad_id, Mat4::IDENTITY).with_layer_mask(LAYER_OVERLAY),
        SceneInstance::new(12, hidden_quad_id, Mat4::IDENTITY).with_layer_mask(LAYER_HIDDEN),
    ]);

    assert_eq!(vp_pbr.active_strategy_name(), DEFAULT_PBR_STRATEGY_NAME);
    assert_eq!(
        vp_stylized.active_strategy_name(),
        "custom_stylized_toon_v1"
    );
    assert_eq!(
        vp_pbr.output_color_contract(),
        OutputColorContract::SrgbEncodedUnorm8
    );
    assert_eq!(
        vp_stylized.output_color_contract(),
        OutputColorContract::SrgbEncodedUnorm8
    );

    let app = DualViewportApp {
        controllers: vec![vp_pbr.clone(), vp_stylized.clone()],
    };
    let mut adapter = FacadeAppAdapter::new(AppConfig::default(), app);
    let factories = adapter.collect_viewport_pass_factories();
    assert_eq!(factories.len(), 2);

    let mut harness = match OffscreenTestHarness::try_new(adapter, 160, 120) {
        Ok(h) => h,
        Err(OffscreenInitError::NoVulkanDevice(_)) => return,
        Err(err) => panic!("unexpected offscreen init error: {err}"),
    };
    harness
        .register_boxed_viewport_pass_factories(factories)
        .expect("register dual-viewport factories");

    // 1. 验证资产显存共享：同设备双视口仅初始化 1 份设备池，3 个网格各上传 1 次（零重复上传）。
    let shared_diag = shared_pool.diagnostics();
    assert_eq!(shared_diag.device_attach_count, 1);
    assert_eq!(shared_diag.attached_viewport_count, 2);
    assert_eq!(shared_diag.gpu_mesh_uploads, 3);
    assert_eq!(shared_diag.gpu_texture_uploads, 1);
    assert_eq!(shared_diag.gpu_material_uploads, 1);
    assert_eq!(shared_diag.gpu_skin_uploads, 1);
    assert!(shared_diag.shared_vram_bytes > 0);

    // 2. 渲染第 1 帧（两视口采用不同物理尺寸：128x96 vs 96x96）。
    let (pbr_frame1, stylized_frame1) = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(
                vp_pbr_id,
                ViewportRenderPassDesc::new(vp_pbr_id),
                Some((128, 96)),
            )
            .expect("sync pbr viewport");
        renderer
            .sync_viewport_target(
                vp_stylized_id,
                ViewportRenderPassDesc::new(vp_stylized_id),
                Some((96, 96)),
            )
            .expect("sync stylized viewport");
        renderer
            .render(&empty_scene(1))
            .expect("render dual-viewport frame 1");
        let a = renderer
            .readback_viewport_rgba8(vp_pbr_id)
            .expect("readback pbr frame 1")
            .rgba8;
        let b = renderer
            .readback_viewport_rgba8(vp_stylized_id)
            .expect("readback stylized frame 1")
            .rgba8;
        (a, b)
    };

    assert_eq!(vp_pbr.last_error(), None);
    assert_eq!(vp_stylized.last_error(), None);
    assert!(
        count_non_dark_pixels(&pbr_frame1) > 200,
        "DefaultPbrStrategy viewport must render lit PBR sphere"
    );

    // 验证风格化视口真实执行了 Graphics + Compute + Stencil + Blend + RenderLayerMask，
    // 且出口像素定量满足 SrgbEncodedUnorm8 编码（overlay 0.75 线性量化值 -> sRGB ~225，显著高于线性 191）。
    let st_bg = sample_rgba(&stylized_frame1, 96, 2, 2);
    assert_eq!(st_bg, [0, 0, 0, 255]);
    let st_hidden = sample_rgba(&stylized_frame1, 96, 12, 48);
    let st_center = sample_rgba(&stylized_frame1, 96, 48, 48);
    let st_overlay = sample_rgba(&stylized_frame1, 96, 84, 48);
    assert_eq!(
        st_hidden, st_bg,
        "stylized viewport must filter LAYER_HIDDEN out via RenderLayerMask"
    );
    assert!(
        st_center[0] > 165 && st_center[2] > 90 && st_center != st_bg,
        "stylized viewport center must show stencil-tinted sphere, got {st_center:?}"
    );
    assert!(
        (220..=230).contains(&st_overlay[1]) && st_overlay[1] > st_overlay[0] + 100,
        "stylized viewport right must show sRGB-encoded alpha-blended overlay (~225), got {st_overlay:?}"
    );
    assert_eq!(vp_stylized.render_diagnostics().executed_pass_count, 3);
    assert_eq!(vp_stylized.render_diagnostics().culled_pass_count, 1);

    // 3. 零串帧隔离测试 A：热更新风格化视口染色（暖红 -> 亮金黄），验证 PBR 视口零扰动。
    vp_stylized.set_render_strategy(StylizedToonStrategy::load([0.95, 0.92, 0.05, 0.65], true));
    let (pbr_frame2, stylized_frame2) = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .render(&empty_scene(2))
            .expect("render dual-viewport frame 2");
        let a = renderer
            .readback_viewport_rgba8(vp_pbr_id)
            .expect("readback pbr frame 2")
            .rgba8;
        let b = renderer
            .readback_viewport_rgba8(vp_stylized_id)
            .expect("readback stylized frame 2")
            .rgba8;
        (a, b)
    };
    assert_eq!(
        pbr_frame1, pbr_frame2,
        "updating stylized viewport strategy must produce zero cross-talk on PBR viewport"
    );
    let st_center_gold = sample_rgba(&stylized_frame2, 96, 48, 48);
    assert!(
        st_center_gold[1] > st_center[1] + 50,
        "hot-swapped stylized tint must raise green channel at character center: before={st_center:?}, after={st_center_gold:?}"
    );

    // 4. 零串帧隔离测试 B：切换 PBR 视口为 Normals 调试着色模式，验证风格化视口像素逐字节零漂移。
    vp_pbr.set_debug_mode(DebugShadingMode::Normals);
    let (pbr_frame3, stylized_frame3) = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .render(&empty_scene(3))
            .expect("render dual-viewport frame 3");
        let a = renderer
            .readback_viewport_rgba8(vp_pbr_id)
            .expect("readback pbr frame 3")
            .rgba8;
        let b = renderer
            .readback_viewport_rgba8(vp_stylized_id)
            .expect("readback stylized frame 3")
            .rgba8;
        (a, b)
    };
    assert!(
        mean_abs_pixel_diff(&pbr_frame2, &pbr_frame3) > 3.0,
        "switching PBR debug mode to Normals must visibly change PBR viewport output"
    );
    assert_eq!(
        stylized_frame2, stylized_frame3,
        "mutating PBR viewport state must produce zero cross-talk on stylized viewport"
    );

    // 5. DeviceLost 恢复：双视口与共享资产池重建后保持各自策略与精确像素输出。
    harness
        .simulate_device_lost_recovery()
        .expect("simulate DeviceLost on dual-viewport harness");
    assert_eq!(shared_pool.diagnostics().device_attach_count, 2);
    assert_eq!(shared_pool.diagnostics().attached_viewport_count, 2);

    let (pbr_after_lost, stylized_after_lost) = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(
                vp_pbr_id,
                ViewportRenderPassDesc::new(vp_pbr_id),
                Some((128, 96)),
            )
            .expect("sync pbr post-lost");
        renderer
            .sync_viewport_target(
                vp_stylized_id,
                ViewportRenderPassDesc::new(vp_stylized_id),
                Some((96, 96)),
            )
            .expect("sync stylized post-lost");
        renderer
            .render(&empty_scene(4))
            .expect("render dual-viewport post-lost");
        let a = renderer
            .readback_viewport_rgba8(vp_pbr_id)
            .expect("readback pbr post-lost")
            .rgba8;
        let b = renderer
            .readback_viewport_rgba8(vp_stylized_id)
            .expect("readback stylized post-lost")
            .rgba8;
        (a, b)
    };
    assert!(
        mean_abs_pixel_diff(&pbr_frame3, &pbr_after_lost) < 2.0,
        "PBR viewport output must match pre-DeviceLost frame"
    );
    assert!(
        mean_abs_pixel_diff(&stylized_frame3, &stylized_after_lost) < 2.0,
        "stylized viewport output must match pre-DeviceLost frame"
    );

    // 6. 销毁 harness 后全部视口卸载，共享 GPU 显存池归零且无残留。
    drop(harness);
    let final_diag = shared_pool.diagnostics();
    assert_eq!(final_diag.attached_viewport_count, 0);
    assert_eq!(final_diag.shared_vram_bytes, 0);
    assert_eq!(final_diag.device_detach_count, 2);
}

#[test]
fn e2e_slang_source_files_match_checked_in_spirv_and_reflection() {
    let root = shader_root();
    let spv_dir = root.join("spv");
    let specs = [
        ("stylized_mesh.vert", ShaderStage::Vertex, 80_u32, 0_usize),
        ("stylized_mesh.frag", ShaderStage::Fragment, 0_u32, 0_usize),
        (
            "stylized_fullscreen.vert",
            ShaderStage::Vertex,
            0_u32,
            0_usize,
        ),
        ("stylized_tint.frag", ShaderStage::Fragment, 16_u32, 0_usize),
        ("stylized_post.comp", ShaderStage::Compute, 16_u32, 2_usize),
    ];

    let toolchain = SlangcToolchain::discover().ok();
    for (name, stage, expected_pc, expected_bindings) in specs {
        let src_path = root.join(format!("{name}.slang"));
        let spv_path = spv_dir.join(format!("{name}.spv"));
        let refl_path = spv_dir.join(format!("{name}.refl.json"));
        assert!(
            src_path.is_file(),
            "missing Slang source {}",
            src_path.display()
        );

        let loaded = load_spirv_module_from_files(stage, "main", name, &spv_path, &refl_path)
            .unwrap_or_else(|err| panic!("failed to load {name}: {err}"));
        assert_eq!(loaded.reflection.push_constant_size, expected_pc);
        assert_eq!(loaded.reflection.bindings.len(), expected_bindings);

        // 若运行环境已安装 slangc，则同步执行现场编译校验，确保 .slang 源码与签入反射零漂移。
        if let Some(ref tc) = toolchain {
            let req = SlangcCompileRequest {
                source_path: src_path,
                stage,
                entry_point: "main".to_owned(),
                source_label: name.to_owned(),
                include_dirs: Vec::new(),
                defines: Vec::new(),
                optimization: SlangOptimizationLevel::Maximal,
                validate_spirv: tc.spirv_val_path().is_some(),
            };
            let artifact = tc
                .compile_to_module(&req)
                .unwrap_or_else(|err| panic!("live slangc compile failed for {name}: {err}"));
            assert_eq!(artifact.module.reflection.push_constant_size, expected_pc);
            assert_eq!(artifact.module.reflection.bindings.len(), expected_bindings);
        }
    }
}
