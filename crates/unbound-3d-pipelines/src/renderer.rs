use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use unbound_3d_core::{
    Aabb, AlphaMode, Bvh, CameraProjection, CameraState, CullMode, DebugShadingMode,
    EnvironmentSource, FrameVertexUpdate, FrontFace, Frustum, GpuLightBuffer, LightingConfig,
    Mat3x4, MeshData, PbrMaterial, PointLightDesc, RenderLayerMask, RenderQualityTier,
    SpotLightDesc,
};

use unbound_3d_render::diagnostics::{
    CullingDiagnostics, RenderDiagnosticsSnapshot, RenderPassDiagnostics, RenderPassStatus,
};
use unbound_3d_render::error::{RenderError, RenderResult};
use unbound_3d_render::helpers::{
    GroundGridConfig, LineVertex, UpAxis, append_aabb_wireframe, append_ground_grid,
};
use unbound_3d_render::instancing::{
    GpuInstanceData, InstanceBatch, MeshId, ResolvedInstance, SceneInstance, build_scene_bvh,
    cull_and_batch_view,
};
use unbound_3d_render::math::{
    Mat4Array, camera_view_and_proj, canonicalize_mat4, canonicalize_zero, look_at_rh, mul_mat4,
    normalize3, orthographic_rh_zo, sanitize_clip_range,
};
use unbound_3d_render::mesh_gpu::GpuMesh;
use unbound_3d_render::render_graph::{
    CompiledRenderGraph, PassExecutionStats, PassId, RenderGraphBuilder, RenderGraphExecutor,
    ResolvedCanvas, ResourceId, ResourceState,
};
use unbound_3d_render::skinning::SkinningPalettePool;
use unbound_3d_render::texture::{TextureRgba8, TextureStore};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    create_shader_module, submit_one_time,
};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, BindlessPoolStats, BindlessReclaimStats, CanvasDesc,
    CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    FrameGeneration, LoadOp, PassCommand, PassResourceAccess, PassResourceBinding, RenderStrategy,
    ShaderPipelineCache, ShaderPipelineDesc, StoreOp, StrategyFrameInput, StrategyFramePlan,
    VulkanBindlessPool, cache_store,
};

use crate::hdri::HdriImage;
use crate::ibl_bake::{EnvironmentConstants, GiProbeBindings, IblBakeConfig, IblRuntime};
use crate::passes::anti_aliasing::AntiAliasingPassConfig;
use crate::passes::bloom_tonemap::{BloomTonemapConfig, BloomTonemapPart, MAX_BLOOM_MIP_LEVELS};
use crate::passes::csm_shadow::{
    CsmAtlasTile, CsmPcfKernel, CsmShadowConfig, CsmShadowUniform, compute_csm_atlas_tiles,
    compute_csm_cascades_with_aspect,
};
use crate::passes::gtao::GtaoPassConfig;
use crate::passes::height_fog::HeightFogPassConfig;
use crate::passes::sky_atmosphere::{
    SkyAtmosphereConfig, SkyAtmosphereCouplingParams, SkyAtmospherePart,
};
use crate::passes::visibility_buffer::VisibilityBufferPart;
use crate::pipeline::{
    PbrPipelineSet, TonemapPipelineKey, build_shadow_pipeline, build_skinned_shadow_pipeline,
    build_tonemap_pipeline,
};
use crate::shadow_cascades::vsm::VsmPart;
use crate::strategy::{DefaultPbrConfig, DefaultPbrStrategy, PbrGeometryPath, PbrShadowPath};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PbrExecutionBackend {
    DirectLegacy,
    #[default]
    RenderGraphUnified,
}

const PBR_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pbr.vert.spv"));
const PBR_SKINNED_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/pbr_skinned.vert.spv"));
const PBR_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pbr.frag.spv"));
const LINE_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/line.vert.spv"));
const LINE_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/line.frag.spv"));
const TONEMAP_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.vert.spv"));
const TONEMAP_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.frag.spv"));

#[derive(Debug, Clone)]
pub struct RenderPassInput {
    pub camera: CameraState,

    pub lighting: LightingConfig,

    pub quality_tier: RenderQualityTier,

    pub shadows_enabled: bool,

    pub debug_mode: DebugShadingMode,

    pub cull_mode: CullMode,

    pub front_face: FrontFace,

    pub matcap_texture_id: Option<u32>,

    pub show_ground_grid: bool,

    pub show_aabb_bounds: bool,

    pub up_axis: UpAxis,

    pub ground_elevation: f32,

    pub clear_color: [f32; 4],

    pub target_width: u32,

    pub target_height: u32,

    pub render_scale: f32,

    pub requested_msaa: u32,

    pub roughness_override: Option<f32>,

    pub metallic_override: Option<f32>,

    pub wireframe_color: [f32; 4],

    pub wireframe_opacity: f32,
}

impl RenderPassInput {
    #[must_use]
    pub fn new(target_width: u32, target_height: u32) -> Self {
        Self {
            camera: CameraState::default(),
            lighting: LightingConfig::default(),
            quality_tier: RenderQualityTier::Studio,
            shadows_enabled: true,
            debug_mode: DebugShadingMode::SolidLit,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            matcap_texture_id: None,
            show_ground_grid: false,
            show_aabb_bounds: false,
            up_axis: UpAxis::YUp,
            ground_elevation: 0.0,
            clear_color: [0.02, 0.02, 0.03, 1.0],
            target_width,
            target_height,
            render_scale: 1.0,
            requested_msaa: 4,
            roughness_override: None,
            metallic_override: None,
            wireframe_color: [0.10, 0.85, 0.95, 1.0],
            wireframe_opacity: 0.75,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct FrameUniform {
    pub view_proj: [[f32; 4]; 4],

    pub view: [[f32; 4]; 4],

    pub light_view_proj: [[f32; 4]; 4],

    pub camera_pos_exposure: [f32; 4],

    pub light_dir_intensity: [f32; 4],

    pub light_color_env_intensity: [f32; 4],

    pub env_params: [f32; 4],

    pub shadow_params: [f32; 4],

    pub debug_params: [f32; 4],

    pub wireframe_color_opacity: [f32; 4],

    pub material_override_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<FrameUniform>() == 320);
    assert!(core::mem::size_of::<FrameUniform>().is_multiple_of(16));
    assert!(core::mem::align_of::<FrameUniform>() == 4);
    assert!(core::mem::offset_of!(FrameUniform, view_proj) == 0);
    assert!(core::mem::offset_of!(FrameUniform, view) == 64);
    assert!(core::mem::offset_of!(FrameUniform, light_view_proj) == 128);
    assert!(core::mem::offset_of!(FrameUniform, camera_pos_exposure) == 192);
    assert!(core::mem::offset_of!(FrameUniform, light_dir_intensity) == 208);
    assert!(core::mem::offset_of!(FrameUniform, light_color_env_intensity) == 224);
    assert!(core::mem::offset_of!(FrameUniform, env_params) == 240);
    assert!(core::mem::offset_of!(FrameUniform, shadow_params) == 256);
    assert!(core::mem::offset_of!(FrameUniform, debug_params) == 272);
    assert!(core::mem::offset_of!(FrameUniform, wireframe_color_opacity) == 288);
    assert!(core::mem::offset_of!(FrameUniform, material_override_params) == 304);
};

impl FrameUniform {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_render_input(
        input: &RenderPassInput,
        view: Mat4Array,
        view_proj: Mat4Array,
        light_view_proj: Mat4Array,
        light_dir: [f32; 3],
        scene_aabb: Aabb,
        shadow_active: bool,
        large_points: bool,
    ) -> Self {
        let shadow_cfg = input.quality_tier.shadow_settings();
        let (raw_env_intensity, raw_env_rotation) = match input.lighting.environment {
            EnvironmentSource::ProceduralStudio {
                intensity,
                rotation_rad,
            }
            | EnvironmentSource::ExternalCubemap {
                intensity,
                rotation_rad,
                ..
            } => (intensity, rotation_rad),
        };
        let env_intensity = sanitize_non_negative(raw_env_intensity, 1.0);
        let env_rotation = sanitize_finite(raw_env_rotation, 0.0);
        let exposure = sanitize_non_negative(input.lighting.exposure, 1.0);
        let key_light_intensity = sanitize_non_negative(input.lighting.key_light_intensity, 0.0);
        let key_light_color = [
            sanitize_non_negative(input.lighting.key_light_color[0], 1.0),
            sanitize_non_negative(input.lighting.key_light_color[1], 1.0),
            sanitize_non_negative(input.lighting.key_light_color[2], 1.0),
        ];
        let camera_pos = [
            sanitize_finite(input.camera.position[0], 0.0),
            sanitize_finite(input.camera.position[1], 0.0),
            sanitize_finite(input.camera.position[2], 3.0),
        ];
        let safe_light_dir = normalize3(light_dir, [0.55, 0.78, 0.55]);
        let (safe_near, safe_far) = sanitize_clip_range(input.camera.near, input.camera.far);
        let is_ortho = matches!(
            input.camera.projection,
            CameraProjection::Orthographic { .. }
        );
        let point_size = if large_points { 4.0 } else { 1.0 };
        let normal_bias = compute_shadow_normal_bias(scene_aabb);
        let texel_step = if shadow_active && shadow_cfg.resolution > 0 {
            sanitize_non_negative(shadow_cfg.pcf_radius / (shadow_cfg.resolution as f32), 0.0)
        } else {
            0.0
        };
        let depth_bias = sanitize_non_negative(shadow_cfg.depth_bias, 0.0);

        let wire_opacity = sanitize_unit(input.wireframe_opacity, 1.0);
        let wire_alpha =
            canonicalize_zero(sanitize_unit(input.wireframe_color[3], 1.0) * wire_opacity);
        let wireframe_color_opacity = [
            sanitize_unit(input.wireframe_color[0], 0.10),
            sanitize_unit(input.wireframe_color[1], 0.85),
            sanitize_unit(input.wireframe_color[2], 0.95),
            wire_alpha,
        ];
        let roughness_override = input
            .roughness_override
            .filter(|v| v.is_finite())
            .map_or(-1.0, |v| canonicalize_zero(v.clamp(0.04, 1.0)));
        let metallic_override = input
            .metallic_override
            .filter(|v| v.is_finite())
            .map_or(-1.0, |v| canonicalize_zero(v.clamp(0.0, 1.0)));

        Self {
            view_proj: sanitize_mat4_or_identity(view_proj),
            view: sanitize_mat4_or_identity(view),
            light_view_proj: sanitize_mat4_or_identity(light_view_proj),
            camera_pos_exposure: [camera_pos[0], camera_pos[1], camera_pos[2], exposure],
            light_dir_intensity: [
                safe_light_dir[0],
                safe_light_dir[1],
                safe_light_dir[2],
                key_light_intensity,
            ],
            light_color_env_intensity: [
                key_light_color[0],
                key_light_color[1],
                key_light_color[2],
                env_intensity,
            ],
            env_params: [
                env_rotation,
                input.debug_mode.shader_mode_id() as f32,
                canonicalize_zero(safe_near),
                canonicalize_zero(safe_far),
            ],
            shadow_params: [
                if shadow_active { 1.0 } else { 0.0 },
                texel_step,
                depth_bias,
                normal_bias,
            ],
            debug_params: [point_size, 0.0, if is_ortho { 1.0 } else { 0.0 }, 0.0],
            wireframe_color_opacity,
            material_override_params: [roughness_override, metallic_override, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MaterialUniform {
    pub base_color: [f32; 4],

    pub emissive_strength: [f32; 4],

    pub pbr_params: [f32; 4],

    pub alpha_flags: [f32; 4],

    pub extra_flags: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<MaterialUniform>() == 80);
    assert!(core::mem::size_of::<MaterialUniform>().is_multiple_of(16));
    assert!(core::mem::align_of::<MaterialUniform>() == 4);
    assert!(core::mem::offset_of!(MaterialUniform, base_color) == 0);
    assert!(core::mem::offset_of!(MaterialUniform, emissive_strength) == 16);
    assert!(core::mem::offset_of!(MaterialUniform, pbr_params) == 32);
    assert!(core::mem::offset_of!(MaterialUniform, alpha_flags) == 48);
    assert!(core::mem::offset_of!(MaterialUniform, extra_flags) == 64);
};

impl MaterialUniform {
    #[must_use]
    pub fn from_pbr_material(
        mat: &PbrMaterial,
        has_base_color: bool,
        has_normal: bool,
        has_orm: bool,
        has_emissive: bool,
    ) -> Self {
        let alpha_cutoff = match mat.alpha_mode {
            AlphaMode::Mask { cutoff } => sanitize_unit(cutoff, 0.5),
            AlphaMode::Opaque | AlphaMode::Blend => -1.0,
        };
        Self {
            base_color: [
                sanitize_non_negative(mat.base_color[0], 1.0),
                sanitize_non_negative(mat.base_color[1], 1.0),
                sanitize_non_negative(mat.base_color[2], 1.0),
                sanitize_unit(mat.base_color[3], 1.0),
            ],
            emissive_strength: [
                sanitize_non_negative(mat.emissive[0], 0.0),
                sanitize_non_negative(mat.emissive[1], 0.0),
                sanitize_non_negative(mat.emissive[2], 0.0),
                sanitize_non_negative(mat.emissive_strength, 1.0),
            ],
            pbr_params: [
                canonicalize_zero(mat.clamped_metallic()),
                canonicalize_zero(mat.clamped_roughness()),
                sanitize_finite(mat.normal_scale, 1.0),
                sanitize_unit(mat.occlusion_strength, 1.0),
            ],
            alpha_flags: [
                alpha_cutoff,
                if has_base_color { 1.0 } else { 0.0 },
                if has_normal { 1.0 } else { 0.0 },
                if has_orm { 1.0 } else { 0.0 },
            ],
            extra_flags: [if has_emissive { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct PbrPushConstants {
    pub debug_mode: u32,
}

const _: () = {
    assert!(core::mem::size_of::<PbrPushConstants>() == 4);
    assert!(core::mem::align_of::<PbrPushConstants>() == 4);
    assert!(core::mem::offset_of!(PbrPushConstants, debug_mode) == 0);
};

impl PbrPushConstants {
    #[inline]
    #[must_use]
    pub const fn new(debug_mode: u32) -> Self {
        Self { debug_mode }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct TonemapPushConstants {
    pub exposure: f32,
}

const _: () = {
    assert!(core::mem::size_of::<TonemapPushConstants>() == 4);
    assert!(core::mem::align_of::<TonemapPushConstants>() == 4);
    assert!(core::mem::offset_of!(TonemapPushConstants, exposure) == 0);
};

impl TonemapPushConstants {
    #[inline]
    #[must_use]
    pub fn from_exposure(exposure: f32) -> Self {
        Self {
            exposure: sanitize_non_negative(exposure, 1.0),
        }
    }
}

struct HdrTargets {
    width: u32,
    height: u32,
    samples: vk::SampleCountFlags,
    msaa_color: Option<GpuImage>,
    resolved_color: GpuImage,
    depth: GpuImage,
}

impl HdrTargets {
    fn create(
        ctx: &DeviceContext,
        width: u32,
        height: u32,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<Self> {
        let msaa_color = if samples != vk::SampleCountFlags::TYPE_1 {
            Some(GpuImage::new(
                ctx,
                ImageDesc {
                    width,
                    height,
                    mip_levels: 1,
                    array_layers: 1,
                    samples,
                    format: vk::Format::R16G16B16A16_SFLOAT,
                    usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    view_type: vk::ImageViewType::TYPE_2D,
                    flags: vk::ImageCreateFlags::empty(),
                    aspect: vk::ImageAspectFlags::COLOR,
                },
            )?)
        } else {
            None
        };

        let resolved_color = GpuImage::new(
            ctx,
            ImageDesc {
                width,
                height,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R16G16B16A16_SFLOAT,
                usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?;

        let depth = GpuImage::new(
            ctx,
            ImageDesc {
                width,
                height,
                mip_levels: 1,
                array_layers: 1,
                samples,
                format: vk::Format::D32_SFLOAT,
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::DEPTH,
            },
        )?;

        Ok(Self {
            width,
            height,
            samples,
            msaa_color,
            resolved_color,
            depth,
        })
    }

    fn vram_bytes(&self) -> u64 {
        let msaa = self.msaa_color.as_ref().map_or(0, |img| img.size);
        msaa + self.resolved_color.size + self.depth.size
    }

    fn destroy(&mut self, device: &ash::Device) {
        if let Some(mut img) = self.msaa_color.take() {
            img.destroy(device);
        }
        self.resolved_color.destroy(device);
        self.depth.destroy(device);
    }
}

struct ShadowTarget {
    resolution: u32,
    depth: GpuImage,
    initialized: bool,
}

impl ShadowTarget {
    fn create(ctx: &DeviceContext, resolution: u32) -> RenderResult<Self> {
        let dim = resolution.max(1);
        let depth = GpuImage::new(
            ctx,
            ImageDesc {
                width: dim,
                height: dim,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::D32_SFLOAT,
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::DEPTH,
            },
        )?;
        Ok(Self {
            resolution: dim,
            depth,
            initialized: false,
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        self.depth.destroy(device);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HelperLinesKey {
    pub show_ground_grid: bool,

    pub show_aabb_bounds: bool,

    pub up_axis_code: u8,

    pub ground_elevation_bits: u32,

    pub bounds_bits: Option<([u32; 3], [u32; 3])>,
}

impl HelperLinesKey {
    #[must_use]
    pub fn from_input(input: &RenderPassInput, bounds: Option<Aabb>) -> Self {
        let bounds_bits = if input.show_aabb_bounds {
            bounds.filter(Aabb::is_valid).map(|b| {
                (
                    [
                        canonicalize_zero(b.min[0]).to_bits(),
                        canonicalize_zero(b.min[1]).to_bits(),
                        canonicalize_zero(b.min[2]).to_bits(),
                    ],
                    [
                        canonicalize_zero(b.max[0]).to_bits(),
                        canonicalize_zero(b.max[1]).to_bits(),
                        canonicalize_zero(b.max[2]).to_bits(),
                    ],
                )
            })
        } else {
            None
        };
        let up_axis_code = match input.up_axis {
            UpAxis::YUp => 0,
            UpAxis::ZUp => 1,
        };
        Self {
            show_ground_grid: input.show_ground_grid,
            show_aabb_bounds: input.show_aabb_bounds,
            up_axis_code,
            ground_elevation_bits: if input.show_ground_grid {
                sanitize_finite(input.ground_elevation, 0.0).to_bits()
            } else {
                0
            },
            bounds_bits,
        }
    }
}

struct MaterialGpuTable {
    pool: vk::DescriptorPool,
    ubo_buffer: GpuBuffer,
    sets: Vec<vk::DescriptorSet>,
}

struct PoolMeshEntry {
    gpu_mesh: GpuMesh,
    material_table: Option<MaterialGpuTable>,
    materials_dirty: bool,
}

impl MaterialGpuTable {
    fn destroy(&mut self, device: &ash::Device) {
        if self.pool != vk::DescriptorPool::null() {
            unsafe { device.destroy_descriptor_pool(self.pool, None) };
            self.pool = vk::DescriptorPool::null();
        }
        self.sets.clear();
        self.ubo_buffer.destroy(device);
    }
}

struct BloomTargets {
    hdr_width: u32,
    hdr_height: u32,
    mip_levels: u32,
    extents: Vec<(u32, u32)>,
    down_mips: Vec<GpuImage>,
    up_mips: Vec<GpuImage>,
    pool: vk::DescriptorPool,
    extract_set: vk::DescriptorSet,
    down_sets: Vec<vk::DescriptorSet>,
    up_sets: Vec<vk::DescriptorSet>,
    composite_set: vk::DescriptorSet,
}

impl BloomTargets {
    #[allow(clippy::too_many_arguments)]
    fn create(
        ctx: &DeviceContext,
        hdr_width: u32,
        hdr_height: u32,
        requested_mip_levels: u32,
        hdr_view: vk::ImageView,
        hdr_sampler: vk::Sampler,
        layout_1: vk::DescriptorSetLayout,
        layout_2: vk::DescriptorSetLayout,
    ) -> RenderResult<Self> {
        let extents =
            BloomTonemapPart::compute_mip_extents(hdr_width, hdr_height, requested_mip_levels);
        let level_count = extents.len();
        let mut down_mips = Vec::with_capacity(level_count);
        for &(w, h) in &extents {
            down_mips.push(GpuImage::new(
                ctx,
                ImageDesc {
                    width: w,
                    height: h,
                    mip_levels: 1,
                    array_layers: 1,
                    format: vk::Format::R16G16B16A16_SFLOAT,
                    samples: vk::SampleCountFlags::TYPE_1,
                    usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                    view_type: vk::ImageViewType::TYPE_2D,
                    flags: vk::ImageCreateFlags::empty(),
                    aspect: vk::ImageAspectFlags::COLOR,
                },
            )?);
        }

        let up_count = level_count.saturating_sub(1);
        let mut up_mips = Vec::with_capacity(up_count);
        for &(w, h) in extents.iter().take(up_count) {
            up_mips.push(GpuImage::new(
                ctx,
                ImageDesc {
                    width: w,
                    height: h,
                    mip_levels: 1,
                    array_layers: 1,
                    format: vk::Format::R16G16B16A16_SFLOAT,
                    samples: vk::SampleCountFlags::TYPE_1,
                    usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                    view_type: vk::ImageViewType::TYPE_2D,
                    flags: vk::ImageCreateFlags::empty(),
                    aspect: vk::ImageAspectFlags::COLOR,
                },
            )?);
        }

        let single_sets_count = level_count;
        let dual_sets_count = up_count + 1;
        let total_sets = (single_sets_count + dual_sets_count) as u32;
        let total_sampled_images = (single_sets_count + dual_sets_count * 2) as u32;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(total_sampled_images),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(total_sets),
        ];
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(total_sets)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let mut layouts = Vec::with_capacity(total_sets as usize);
        layouts.resize(single_sets_count, layout_1);
        layouts.resize(total_sets as usize, layout_2);
        let sets = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?
        };

        let extract_set = sets[0];
        let down_sets = sets[1..single_sets_count].to_vec();
        let up_sets = sets[single_sets_count..single_sets_count + up_count].to_vec();
        let composite_set = sets[single_sets_count + up_count];

        let img_info = |view: vk::ImageView| {
            vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        };
        let sampler_info = vk::DescriptorImageInfo::default().sampler(hdr_sampler);

        let extract_info = img_info(hdr_view);
        let extract_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(extract_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&extract_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(extract_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&sampler_info)),
        ];
        unsafe { ctx.device.update_descriptor_sets(&extract_writes, &[]) };

        for (i, &set) in down_sets.iter().enumerate() {
            let src_info = img_info(down_mips[i].view);
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&src_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&sampler_info)),
            ];
            unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        }

        for i in (0..up_count).rev() {
            let cur_info = img_info(down_mips[i].view);
            let lower_view = if i + 1 == up_count {
                down_mips[level_count - 1].view
            } else {
                up_mips[i + 1].view
            };
            let lower_info = img_info(lower_view);
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(up_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&cur_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(up_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&lower_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(up_sets[i])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&sampler_info)),
            ];
            unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        }

        let blurred_view = if up_count > 0 {
            up_mips[0].view
        } else {
            down_mips[0].view
        };
        let comp_hdr = img_info(hdr_view);
        let comp_bloom = img_info(blurred_view);
        let comp_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(composite_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&comp_hdr)),
            vk::WriteDescriptorSet::default()
                .dst_set(composite_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&comp_bloom)),
            vk::WriteDescriptorSet::default()
                .dst_set(composite_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&sampler_info)),
        ];
        unsafe { ctx.device.update_descriptor_sets(&comp_writes, &[]) };

        Ok(Self {
            hdr_width,
            hdr_height,
            mip_levels: requested_mip_levels,
            extents,
            down_mips,
            up_mips,
            pool,
            extract_set,
            down_sets,
            up_sets,
            composite_set,
        })
    }

    fn vram_bytes(&self) -> u64 {
        let down: u64 = self.down_mips.iter().map(|img| img.size).sum();
        let up: u64 = self.up_mips.iter().map(|img| img.size).sum();
        down + up
    }

    fn destroy(&mut self, device: &ash::Device) {
        if self.pool != vk::DescriptorPool::null() {
            unsafe { device.destroy_descriptor_pool(self.pool, None) };
            self.pool = vk::DescriptorPool::null();
        }
        for mut img in self.down_mips.drain(..) {
            img.destroy(device);
        }
        for mut img in self.up_mips.drain(..) {
            img.destroy(device);
        }
    }
}

enum RetiredGpuResource {
    Buffer(GpuBuffer),
    Image(GpuImage),
    Mesh(GpuMesh),
    MaterialTable(MaterialGpuTable),
    HdrTargets(HdrTargets),
    ShadowTarget(ShadowTarget),
    BloomTargets(BloomTargets),
}

impl RetiredGpuResource {
    fn destroy(&mut self, device: &ash::Device) {
        match self {
            Self::Buffer(b) => b.destroy(device),
            Self::Image(img) => img.destroy(device),
            Self::Mesh(m) => m.destroy(device),
            Self::MaterialTable(t) => t.destroy(device),
            Self::HdrTargets(h) => h.destroy(device),
            Self::ShadowTarget(s) => s.destroy(device),
            Self::BloomTargets(bt) => bt.destroy(device),
        }
    }
}

struct PendingGraphFrame {
    compiled: CompiledRenderGraph,
    tonemap_pass: PassId,
    stats: Vec<(PassId, PassExecutionStats)>,
    pre_render_elapsed_us: u64,
    culling: CullingDiagnostics,
}

pub struct PbrRenderer {
    ctx: DeviceContext,
    upload_pool: vk::CommandPool,
    pipeline_cache: ShaderPipelineCache,
    bindless_pool: VulkanBindlessPool,
    ibl: IblRuntime,
    gi_probe_bindings: GiProbeBindings,
    env_ubo: GpuBuffer,
    textures: TextureStore,
    mesh: Option<GpuMesh>,
    hdr_targets: Option<HdrTargets>,
    hdr_sampler: vk::Sampler,

    shadow_target: ShadowTarget,
    shadow_sampler: vk::Sampler,
    shadow_active_resolution: u32,
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,
    shadow_skinned_pipeline: vk::Pipeline,

    line_pipeline_layout: vk::PipelineLayout,
    line_vert_module: vk::ShaderModule,
    line_frag_module: vk::ShaderModule,
    line_vbo: Option<GpuBuffer>,
    helper_lines_key: Option<HelperLinesKey>,
    helper_lines_scratch: Vec<LineVertex>,
    helper_line_vertex_count: u32,
    helper_lines_upload_count: u64,

    frame_ubo: GpuBuffer,
    csm_ubo: GpuBuffer,
    light_ubo: GpuBuffer,
    csm_shadow_frame_ubo: GpuBuffer,
    csm_shadow_frame_stride: usize,
    static_pool: vk::DescriptorPool,
    frame_set_layout: vk::DescriptorSetLayout,
    frame_set: vk::DescriptorSet,
    csm_shadow_sets: [vk::DescriptorSet; 4],
    material_set_layout: vk::DescriptorSetLayout,
    tonemap_set_layout: vk::DescriptorSetLayout,
    tonemap_set: vk::DescriptorSet,
    bound_matcap_id: Option<u32>,

    csm_config: CsmShadowConfig,
    light_buffer: GpuLightBuffer,
    csm_atlas_tiles_this_frame: Vec<CsmAtlasTile>,
    sky_config: Option<SkyAtmosphereConfig>,
    sky_pipeline_layout: vk::PipelineLayout,
    sky_vert_module: vk::ShaderModule,
    sky_frag_module: vk::ShaderModule,
    sky_pipelines: Vec<(vk::SampleCountFlags, vk::Pipeline)>,

    bloom_config: BloomTonemapConfig,
    gtao_config: unbound_3d_core::GtaoConfig,
    height_fog_config: unbound_3d_core::HeightFogConfig,
    anti_aliasing_config: unbound_3d_core::AntiAliasingConfig,
    transparent_refraction_enabled: bool,
    motion_vectors_enabled: bool,
    bloom_active_this_frame: bool,
    bloom_sampler_layout_1: vk::DescriptorSetLayout,
    bloom_sampler_layout_2: vk::DescriptorSetLayout,
    bloom_single_pipeline_layout: vk::PipelineLayout,
    bloom_dual_pipeline_layout: vk::PipelineLayout,
    bloom_vert_module: vk::ShaderModule,
    bloom_extract_frag_module: vk::ShaderModule,
    bloom_downsample_frag_module: vk::ShaderModule,
    bloom_upsample_frag_module: vk::ShaderModule,
    bloom_composite_frag_module: vk::ShaderModule,
    bloom_extract_pipeline: vk::Pipeline,
    bloom_downsample_pipeline: vk::Pipeline,
    bloom_upsample_pipeline: vk::Pipeline,
    bloom_composite_pipeline: vk::Pipeline,
    bloom_composite_pipelines: Vec<(TonemapPipelineKey, vk::Pipeline)>,
    bloom_targets: Option<BloomTargets>,

    pbr_pipeline_layout: vk::PipelineLayout,
    pbr_vert_module: vk::ShaderModule,
    pbr_skinned_vert_module: vk::ShaderModule,
    pbr_frag_module: vk::ShaderModule,

    pbr_pipelines: Vec<PbrPipelineSet>,

    tonemap_pipeline_layout: vk::PipelineLayout,
    tonemap_vert_module: vk::ShaderModule,
    tonemap_frag_module: vk::ShaderModule,
    tonemap_pipeline: vk::Pipeline,
    tonemap_pipelines: Vec<(TonemapPipelineKey, vk::Pipeline)>,

    submesh_order_scratch: Vec<usize>,
    material_table: Option<MaterialGpuTable>,
    materials_dirty: bool,

    mesh_pool: BTreeMap<MeshId, PoolMeshEntry>,
    scene_instances: Vec<SceneInstance>,
    resolved_instances: Vec<ResolvedInstance>,
    unbounded_instance_slots: Vec<u32>,
    scene_bvh: Bvh,
    bvh_dirty: bool,

    skin_palette_pool: SkinningPalettePool,
    skin_matrices_cpu: Vec<Mat3x4>,
    skin_matrices_dirty: bool,
    bound_skin_buffer: vk::Buffer,

    identity_instance_buffer: GpuBuffer,

    main_instance_buffer: Option<GpuBuffer>,

    shadow_instance_buffer: Option<GpuBuffer>,
    cull_slot_scratch: Vec<u32>,
    main_gpu_instances_scratch: Vec<GpuInstanceData>,
    shadow_gpu_instances_scratch: Vec<GpuInstanceData>,
    current_generation: u64,
    retired: Vec<(u64, RetiredGpuResource)>,
    execution_backend: PbrExecutionBackend,
    unified_strategy: DefaultPbrStrategy,
    unified_executor: Option<RenderGraphExecutor>,
    visibility_buffer_part: Option<VisibilityBufferPart>,
    vsm_part: Option<VsmPart>,
    pending_graph_frame: Option<PendingGraphFrame>,
    last_diagnostics: RenderDiagnosticsSnapshot,
    destroyed: bool,
}

impl PbrRenderer {
    pub fn new(ctx: DeviceContext, output_format: vk::Format) -> RenderResult<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.graphics_queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        let upload_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };
        Self::new_internal(
            ctx,
            upload_pool,
            output_format,
            None,
            &mut |ctx_ref, record| {
                submit_one_time(ctx_ref, upload_pool, |cmd| {
                    record(cmd);
                    Ok(())
                })
            },
        )
    }

    pub fn new_with_persisted_pipeline_cache(
        ctx: DeviceContext,
        output_format: vk::Format,
        persisted_bytes: &[u8],
    ) -> RenderResult<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.graphics_queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        let upload_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };
        Self::new_internal(
            ctx,
            upload_pool,
            output_format,
            Some(persisted_bytes),
            &mut |ctx_ref, record| {
                submit_one_time(ctx_ref, upload_pool, |cmd| {
                    record(cmd);
                    Ok(())
                })
            },
        )
    }

    pub fn new_with_pipeline_cache_path(
        ctx: DeviceContext,
        output_format: vk::Format,
        path: &Path,
    ) -> RenderResult<Self> {
        let persisted_bytes = std::fs::read(path).unwrap_or_default();
        Self::new_with_persisted_pipeline_cache(ctx, output_format, &persisted_bytes)
    }

    pub fn new_with_submit<F>(
        ctx: DeviceContext,
        output_format: vk::Format,
        submit: &mut F,
    ) -> RenderResult<Self>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        Self::new_internal(
            ctx,
            vk::CommandPool::null(),
            output_format,
            None,
            &mut |_c, record| submit(record),
        )
    }

    pub fn new_with_submit_and_pipeline_cache<F>(
        ctx: DeviceContext,
        output_format: vk::Format,
        persisted_bytes: &[u8],
        submit: &mut F,
    ) -> RenderResult<Self>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        Self::new_internal(
            ctx,
            vk::CommandPool::null(),
            output_format,
            Some(persisted_bytes),
            &mut |_c, record| submit(record),
        )
    }

    pub fn new_with_submit_and_pipeline_cache_path<F>(
        ctx: DeviceContext,
        output_format: vk::Format,
        path: &Path,
        submit: &mut F,
    ) -> RenderResult<Self>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        let persisted_bytes = std::fs::read(path).unwrap_or_default();
        Self::new_with_submit_and_pipeline_cache(ctx, output_format, &persisted_bytes, submit)
    }

    fn new_internal<F>(
        ctx: DeviceContext,
        upload_pool: vk::CommandPool,
        output_format: vk::Format,
        persisted_pipeline_cache_bytes: Option<&[u8]>,
        submit: &mut F,
    ) -> RenderResult<Self>
    where
        F: FnMut(&DeviceContext, &mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        let mut bindless_pool =
            VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())?;
        let ibl = IblRuntime::new_with_submit(
            ctx.clone(),
            upload_pool,
            &mut bindless_pool,
            IblBakeConfig::default(),
            &mut |record| submit(&ctx, record),
        )?;
        let env_ubo = GpuBuffer::new(
            &ctx,
            core::mem::size_of::<EnvironmentConstants>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        env_ubo.write_bytes(
            &ctx.device,
            bytemuck::bytes_of(&ibl.environment_constants()),
        )?;
        let textures = TextureStore::create_with_submit(&ctx, &mut |record| submit(&ctx, record))?;

        let frame_ubo = GpuBuffer::new(
            &ctx,
            core::mem::size_of::<FrameUniform>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let csm_ubo = GpuBuffer::new(
            &ctx,
            core::mem::size_of::<CsmShadowUniform>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        csm_ubo.write_bytes(&ctx.device, bytemuck::bytes_of(&CsmShadowUniform::zeroed()))?;
        let light_ubo = GpuBuffer::new(
            &ctx,
            core::mem::size_of::<GpuLightBuffer>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        light_ubo.write_bytes(&ctx.device, bytemuck::bytes_of(&GpuLightBuffer::default()))?;
        let min_ubo_align = ctx
            .device_properties
            .limits
            .min_uniform_buffer_offset_alignment
            .max(16) as usize;
        let csm_shadow_frame_stride =
            core::mem::size_of::<FrameUniform>().div_ceil(min_ubo_align) * min_ubo_align;
        let csm_shadow_frame_ubo = GpuBuffer::new(
            &ctx,
            (csm_shadow_frame_stride * 4) as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        let identity_instance = GpuInstanceData::identity();
        let identity_instance_buffer = GpuBuffer::new(
            &ctx,
            core::mem::size_of::<GpuInstanceData>() as vk::DeviceSize,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        identity_instance_buffer
            .write_bytes(&ctx.device, bytemuck::bytes_of(&identity_instance))?;
        let skin_palette_pool = SkinningPalettePool::new(&ctx)?;
        let bound_skin_buffer = skin_palette_pool.active_buffer();

        let hdr_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let hdr_sampler = unsafe { ctx.device.create_sampler(&hdr_sampler_info, None)? };

        let shadow_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE);
        let shadow_sampler = unsafe { ctx.device.create_sampler(&shadow_sampler_info, None)? };
        let shadow_target = ShadowTarget::create(&ctx, 1)?;

        let frame_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(6)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(7)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(8)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let frame_set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&frame_bindings),
                None,
            )?
        };

        let material_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let material_set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&material_bindings),
                None,
            )?
        };

        let tonemap_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let tonemap_set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&tonemap_bindings),
                None,
            )?
        };

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(24),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(6),
        ];
        let static_pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(6)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let set_layouts = [
            frame_set_layout,
            tonemap_set_layout,
            frame_set_layout,
            frame_set_layout,
            frame_set_layout,
            frame_set_layout,
        ];
        let static_sets = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(static_pool)
                    .set_layouts(&set_layouts),
            )?
        };
        let frame_set = static_sets[0];
        let tonemap_set = static_sets[1];
        let csm_shadow_sets = [
            static_sets[2],
            static_sets[3],
            static_sets[4],
            static_sets[5],
        ];

        let (matcap_view, matcap_sampler) = textures.resolve_matcap(None);
        write_frame_descriptor_set(
            &ctx.device,
            frame_set,
            frame_ubo.buffer,
            0,
            shadow_target.depth.view,
            shadow_sampler,
            matcap_view,
            matcap_sampler,
            bound_skin_buffer,
            csm_ubo.buffer,
            light_ubo.buffer,
            env_ubo.buffer,
        );
        for (i, &csm_set) in csm_shadow_sets.iter().enumerate() {
            write_frame_descriptor_set(
                &ctx.device,
                csm_set,
                csm_shadow_frame_ubo.buffer,
                (i * csm_shadow_frame_stride) as vk::DeviceSize,
                shadow_target.depth.view,
                shadow_sampler,
                matcap_view,
                matcap_sampler,
                bound_skin_buffer,
                csm_ubo.buffer,
                light_ubo.buffer,
                env_ubo.buffer,
            );
        }

        let pbr_push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(core::mem::size_of::<u32>() as u32);
        let pbr_layouts = [
            frame_set_layout,
            material_set_layout,
            bindless_pool.descriptor_set_layout(),
        ];
        let pbr_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&pbr_layouts)
                    .push_constant_ranges(std::slice::from_ref(&pbr_push_range)),
                None,
            )?
        };
        let pipeline_cache = match persisted_pipeline_cache_bytes {
            Some(bytes) => ShaderPipelineCache::new_with_persisted_bytes(&ctx, bytes)?,
            None => ShaderPipelineCache::new(&ctx.device)?,
        };
        let vk_pipeline_cache = pipeline_cache.vk_pipeline_cache();
        let pbr_vert_module = create_shader_module(&ctx.device, PBR_VERT_SPV)?;
        let pbr_skinned_vert_module = create_shader_module(&ctx.device, PBR_SKINNED_VERT_SPV)?;
        let pbr_frag_module = create_shader_module(&ctx.device, PBR_FRAG_SPV)?;

        let shadow_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&frame_set_layout)),
                None,
            )?
        };
        let shadow_pipeline =
            build_shadow_pipeline(&ctx.device, vk_pipeline_cache, shadow_pipeline_layout)?;
        let shadow_skinned_pipeline =
            build_skinned_shadow_pipeline(&ctx.device, vk_pipeline_cache, shadow_pipeline_layout)?;

        let line_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&frame_set_layout)),
                None,
            )?
        };
        let line_vert_module = create_shader_module(&ctx.device, LINE_VERT_SPV)?;
        let line_frag_module = create_shader_module(&ctx.device, LINE_FRAG_SPV)?;

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(core::mem::size_of::<f32>() as u32);
        let tonemap_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&tonemap_set_layout))
                    .push_constant_ranges(std::slice::from_ref(&push_range)),
                None,
            )?
        };
        let tonemap_vert_module = create_shader_module(&ctx.device, TONEMAP_VERT_SPV)?;
        let tonemap_frag_module = create_shader_module(&ctx.device, TONEMAP_FRAG_SPV)?;
        let tonemap_pipeline = build_tonemap_pipeline(
            &ctx.device,
            vk_pipeline_cache,
            tonemap_pipeline_layout,
            tonemap_vert_module,
            tonemap_frag_module,
            output_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        )?;

        let (
            sky_vert_words,
            sky_frag_words,
            bloom_vert_words,
            bloom_extract_words,
            bloom_down_words,
            bloom_up_words,
            bloom_comp_words,
        ) = extract_r1_part_spirv_words()?;

        let sky_push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(128);
        let sky_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .push_constant_ranges(std::slice::from_ref(&sky_push_range)),
                None,
            )?
        };
        let sky_vert_module =
            create_shader_module(&ctx.device, bytemuck::cast_slice(&sky_vert_words))?;
        let sky_frag_module =
            create_shader_module(&ctx.device, bytemuck::cast_slice(&sky_frag_words))?;

        let bloom_b1 = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let bloom_sampler_layout_1 = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bloom_b1),
                None,
            )?
        };
        let bloom_b2 = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let bloom_sampler_layout_2 = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bloom_b2),
                None,
            )?
        };
        let bloom_push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(16);
        let bloom_single_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&bloom_sampler_layout_1))
                    .push_constant_ranges(std::slice::from_ref(&bloom_push_range)),
                None,
            )?
        };
        let bloom_dual_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&bloom_sampler_layout_2))
                    .push_constant_ranges(std::slice::from_ref(&bloom_push_range)),
                None,
            )?
        };
        let bloom_vert_module =
            create_shader_module(&ctx.device, bytemuck::cast_slice(&bloom_vert_words))?;
        let bloom_extract_frag_module =
            create_shader_module(&ctx.device, bytemuck::cast_slice(&bloom_extract_words))?;
        let bloom_downsample_frag_module =
            create_shader_module(&ctx.device, bytemuck::cast_slice(&bloom_down_words))?;
        let bloom_upsample_frag_module =
            create_shader_module(&ctx.device, bytemuck::cast_slice(&bloom_up_words))?;
        let bloom_composite_frag_module =
            create_shader_module(&ctx.device, bytemuck::cast_slice(&bloom_comp_words))?;

        let bloom_extract_pipeline = build_tonemap_pipeline(
            &ctx.device,
            vk_pipeline_cache,
            bloom_single_pipeline_layout,
            bloom_vert_module,
            bloom_extract_frag_module,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        )?;
        let bloom_downsample_pipeline = build_tonemap_pipeline(
            &ctx.device,
            vk_pipeline_cache,
            bloom_single_pipeline_layout,
            bloom_vert_module,
            bloom_downsample_frag_module,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        )?;
        let bloom_upsample_pipeline = build_tonemap_pipeline(
            &ctx.device,
            vk_pipeline_cache,
            bloom_dual_pipeline_layout,
            bloom_vert_module,
            bloom_upsample_frag_module,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        )?;
        let bloom_composite_pipeline = build_tonemap_pipeline(
            &ctx.device,
            vk_pipeline_cache,
            bloom_dual_pipeline_layout,
            bloom_vert_module,
            bloom_composite_frag_module,
            output_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        )?;

        let mut default_csm_config =
            CsmShadowConfig::standard([-0.35, -0.82, -0.45], RenderLayerMask::ALL);
        default_csm_config.atlas_layout = true;
        let mut unified_executor = RenderGraphExecutor::new(ctx.clone());
        unified_executor.set_pipeline_cache(vk_pipeline_cache);

        Ok(Self {
            ctx,
            upload_pool,
            pipeline_cache,
            bindless_pool,
            ibl,
            gi_probe_bindings: GiProbeBindings::disabled(),
            env_ubo,
            textures,
            mesh: None,
            hdr_targets: None,
            hdr_sampler,
            shadow_target,
            shadow_sampler,
            shadow_active_resolution: 0,
            shadow_pipeline_layout,
            shadow_pipeline,
            shadow_skinned_pipeline,
            line_pipeline_layout,
            line_vert_module,
            line_frag_module,
            line_vbo: None,
            helper_lines_key: None,
            helper_lines_scratch: Vec::new(),
            helper_line_vertex_count: 0,
            helper_lines_upload_count: 0,
            frame_ubo,
            csm_ubo,
            light_ubo,
            csm_shadow_frame_ubo,
            csm_shadow_frame_stride,
            static_pool,
            frame_set_layout,
            frame_set,
            csm_shadow_sets,
            material_set_layout,
            tonemap_set_layout,
            tonemap_set,
            bound_matcap_id: None,
            csm_config: default_csm_config,
            light_buffer: GpuLightBuffer::default(),
            csm_atlas_tiles_this_frame: Vec::new(),
            sky_config: None,
            sky_pipeline_layout,
            sky_vert_module,
            sky_frag_module,
            sky_pipelines: Vec::new(),
            bloom_config: BloomTonemapConfig::tonemap_only(1.0),
            gtao_config: unbound_3d_core::GtaoConfig::default(),
            height_fog_config: unbound_3d_core::HeightFogConfig::default(),
            anti_aliasing_config: unbound_3d_core::AntiAliasingConfig::default(),
            transparent_refraction_enabled: false,
            motion_vectors_enabled: false,
            bloom_active_this_frame: false,
            bloom_sampler_layout_1,
            bloom_sampler_layout_2,
            bloom_single_pipeline_layout,
            bloom_dual_pipeline_layout,
            bloom_vert_module,
            bloom_extract_frag_module,
            bloom_downsample_frag_module,
            bloom_upsample_frag_module,
            bloom_composite_frag_module,
            bloom_extract_pipeline,
            bloom_downsample_pipeline,
            bloom_upsample_pipeline,
            bloom_composite_pipeline,
            bloom_composite_pipelines: Vec::new(),
            bloom_targets: None,
            pbr_pipeline_layout,
            pbr_vert_module,
            pbr_skinned_vert_module,
            pbr_frag_module,
            pbr_pipelines: Vec::new(),
            tonemap_pipeline_layout,
            tonemap_vert_module,
            tonemap_frag_module,
            tonemap_pipeline,
            tonemap_pipelines: Vec::new(),
            submesh_order_scratch: Vec::new(),
            material_table: None,
            materials_dirty: false,
            mesh_pool: BTreeMap::new(),
            scene_instances: Vec::new(),
            resolved_instances: Vec::new(),
            unbounded_instance_slots: Vec::new(),
            scene_bvh: Bvh::new(),
            bvh_dirty: false,
            skin_palette_pool,
            skin_matrices_cpu: Vec::new(),
            skin_matrices_dirty: false,
            bound_skin_buffer,
            identity_instance_buffer,
            main_instance_buffer: None,
            shadow_instance_buffer: None,
            cull_slot_scratch: Vec::new(),
            main_gpu_instances_scratch: Vec::new(),
            shadow_gpu_instances_scratch: Vec::new(),
            current_generation: 0,
            retired: Vec::new(),
            execution_backend: PbrExecutionBackend::RenderGraphUnified,
            unified_strategy: DefaultPbrStrategy::new(),
            unified_executor: Some(unified_executor),
            visibility_buffer_part: None,
            vsm_part: None,
            pending_graph_frame: None,
            last_diagnostics: RenderDiagnosticsSnapshot::default(),
            destroyed: false,
        })
    }

    #[must_use]
    pub const fn pipeline_cache_load_outcome(&self) -> cache_store::PipelineCacheLoadOutcome {
        self.pipeline_cache.load_outcome()
    }

    pub fn export_pipeline_cache_bytes(&self) -> RenderResult<Vec<u8>> {
        self.pipeline_cache.export_persisted_bytes(&self.ctx)
    }

    pub fn save_pipeline_cache_to_path(&self, path: &Path) -> RenderResult<()> {
        let bytes = self.export_pipeline_cache_bytes()?;
        cache_store::save_pipeline_cache_atomic(path, &bytes).map_err(|err| {
            RenderError::InvalidInput(format!(
                "failed to save pipeline cache to {}: {err}",
                path.display()
            ))
        })
    }

    #[must_use]
    pub const fn execution_backend(&self) -> PbrExecutionBackend {
        self.execution_backend
    }

    pub fn set_execution_backend(&mut self, backend: PbrExecutionBackend) {
        self.execution_backend = backend;
    }

    #[must_use]
    pub fn async_compute_diagnostics(&self) -> unbound_3d_render::AsyncComputeDiagnostics {
        if let Some(executor) = self.unified_executor.as_ref() {
            executor.async_compute_diagnostics(true)
        } else {
            self.ctx.resolve_async_compute_mode(true)
        }
    }

    #[must_use]
    pub const fn geometry_path(&self) -> PbrGeometryPath {
        self.unified_strategy.geometry_path()
    }

    pub fn set_geometry_path(&mut self, path: PbrGeometryPath) {
        self.unified_strategy.set_geometry_path(path);
    }

    #[must_use]
    pub const fn shadow_path(&self) -> PbrShadowPath {
        self.unified_strategy.shadow_path()
    }

    pub fn set_shadow_path(&mut self, path: PbrShadowPath) {
        self.unified_strategy.set_shadow_path(path);
    }

    pub fn attach_visibility_buffer_part(&mut self, part: VisibilityBufferPart) {
        if let Some(mut old) = self.visibility_buffer_part.replace(part) {
            old.destroy(&self.ctx.device, &mut self.bindless_pool);
        }
        self.unified_strategy
            .set_geometry_path(PbrGeometryPath::VisibilityBuffer);
    }

    #[must_use]
    pub fn visibility_buffer_part(&self) -> Option<&VisibilityBufferPart> {
        self.visibility_buffer_part.as_ref()
    }

    pub fn visibility_buffer_part_mut(&mut self) -> Option<&mut VisibilityBufferPart> {
        self.visibility_buffer_part.as_mut()
    }

    pub fn attach_vsm_part(&mut self, part: VsmPart) {
        if let Some(mut old) = self.vsm_part.replace(part) {
            old.destroy(&self.ctx.device);
        }
        self.unified_strategy.set_shadow_path(PbrShadowPath::Vsm);
    }

    #[must_use]
    pub fn vsm_part(&self) -> Option<&VsmPart> {
        self.vsm_part.as_ref()
    }

    pub fn vsm_part_mut(&mut self) -> Option<&mut VsmPart> {
        self.vsm_part.as_mut()
    }

    #[must_use]
    pub const fn unified_strategy(&self) -> &DefaultPbrStrategy {
        &self.unified_strategy
    }

    pub fn unified_strategy_mut(&mut self) -> &mut DefaultPbrStrategy {
        &mut self.unified_strategy
    }

    #[must_use]
    pub fn unified_executor(&self) -> Option<&RenderGraphExecutor> {
        self.unified_executor.as_ref()
    }

    #[must_use]
    pub fn unified_frame_count(&self) -> u64 {
        self.unified_executor
            .as_ref()
            .map_or(0, RenderGraphExecutor::frame_count)
    }

    #[must_use]
    pub fn unified_transient_slot_count(&self) -> usize {
        self.unified_executor
            .as_ref()
            .map_or(0, RenderGraphExecutor::transient_slot_count)
    }

    #[must_use]
    pub fn unified_transient_heap_count(&self) -> usize {
        self.unified_executor
            .as_ref()
            .map_or(0, RenderGraphExecutor::transient_heap_count)
    }

    pub fn set_frame_generation(&mut self, current_generation: u64, completed_generation: u64) {
        self.current_generation = current_generation;
        let device = &self.ctx.device;
        let mut idx = 0;
        while idx < self.retired.len() {
            if self.retired[idx].0 <= completed_generation {
                let (_, mut res) = self.retired.swap_remove(idx);
                res.destroy(device);
            } else {
                idx += 1;
            }
        }
        while self.bindless_pool.completed_generation().raw() < completed_generation {
            let next_gen = self.bindless_pool.advance_generation();
            let target = FrameGeneration::new(completed_generation.min(next_gen.raw()));
            let _ = self.bindless_pool.reclaim(target);
            if next_gen.raw() >= completed_generation {
                break;
            }
        }
    }

    pub fn load_hdri_bytes(&mut self, bytes: &[u8]) -> RenderResult<HdriImage> {
        let hdri = self
            .ibl
            .bake_and_switch_hdri_bytes(&mut self.bindless_pool, bytes)?;
        self.sync_env_ubo()?;
        Ok(hdri)
    }

    pub fn load_hdri_image(&mut self, hdri: &HdriImage) -> RenderResult<()> {
        self.ibl
            .bake_and_switch_hdri(&mut self.bindless_pool, hdri)?;
        self.sync_env_ubo()
    }

    pub fn stage_pending_hdri_image(
        &mut self,
        hdri: &HdriImage,
        initial_blend: f32,
    ) -> RenderResult<()> {
        let baked = self.ibl.bake_from_hdri(&mut self.bindless_pool, hdri)?;
        self.ibl
            .stage_pending_environment(&mut self.bindless_pool, baked, initial_blend)?;
        self.sync_env_ubo()
    }

    pub fn set_ibl_blend(&mut self, blend: f32) -> RenderResult<()> {
        self.ibl.set_blend(blend);
        self.sync_env_ubo()
    }

    pub fn commit_pending_ibl(&mut self) -> RenderResult<()> {
        self.ibl.commit_pending(&mut self.bindless_pool)?;
        self.sync_env_ubo()
    }

    pub fn reclaim_bindless(&mut self) -> RenderResult<BindlessReclaimStats> {
        let next_gen = self.bindless_pool.advance_generation();
        self.bindless_pool.reclaim(next_gen)
    }

    #[must_use]
    pub const fn ibl_runtime(&self) -> &IblRuntime {
        &self.ibl
    }

    #[must_use]
    pub fn bindless_pool_stats(&self) -> BindlessPoolStats {
        self.bindless_pool.stats()
    }

    #[must_use]
    pub const fn bindless_pool(&self) -> &VulkanBindlessPool {
        &self.bindless_pool
    }

    pub fn bindless_pool_mut(&mut self) -> &mut VulkanBindlessPool {
        &mut self.bindless_pool
    }

    #[must_use]
    pub const fn gi_probe_bindings(&self) -> GiProbeBindings {
        self.gi_probe_bindings
    }

    pub fn set_gi_probe_bindings(&mut self, bindings: GiProbeBindings) -> RenderResult<()> {
        self.gi_probe_bindings = bindings;
        self.sync_env_ubo()
    }

    pub fn set_reflection_probe_buffer(
        &mut self,
        handle: unbound_3d_render::BindlessBufferHandle,
        probe_count: u32,
    ) -> RenderResult<()> {
        self.gi_probe_bindings.reflection_probe_buffer = handle.raw();
        self.gi_probe_bindings.reflection_probe_count = probe_count;
        self.sync_env_ubo()
    }

    pub fn set_sh9_volume_buffer(
        &mut self,
        handle: unbound_3d_render::BindlessBufferHandle,
        volume_count: u32,
    ) -> RenderResult<()> {
        self.gi_probe_bindings.sh9_volume_buffer = handle.raw();
        self.gi_probe_bindings.sh9_volume_count = volume_count;
        self.sync_env_ubo()
    }

    pub fn clear_gi_probe_bindings(&mut self) -> RenderResult<()> {
        self.gi_probe_bindings = GiProbeBindings::disabled();
        self.sync_env_ubo()
    }

    #[must_use]
    pub fn hdr_resolved_color_image(&self) -> Option<(vk::Image, u32, u32)> {
        self.hdr_targets
            .as_ref()
            .map(|t| (t.resolved_color.image, t.width, t.height))
    }

    fn sync_env_ubo(&self) -> RenderResult<()> {
        let constants = self
            .ibl
            .environment_constants_with_probes(self.gi_probe_bindings);
        self.env_ubo
            .write_bytes(&self.ctx.device, bytemuck::bytes_of(&constants))
    }

    #[must_use]
    pub const fn csm_config(&self) -> &CsmShadowConfig {
        &self.csm_config
    }

    pub fn set_csm_config(&mut self, mut config: CsmShadowConfig) -> RenderResult<()> {
        config.validate()?;
        config.atlas_layout = true;
        self.csm_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn light_buffer(&self) -> &GpuLightBuffer {
        &self.light_buffer
    }

    pub fn set_light_buffer(&mut self, light_buffer: GpuLightBuffer) {
        self.light_buffer = light_buffer;
    }

    pub fn set_local_lights(
        &mut self,
        point_lights: &[PointLightDesc],
        spot_lights: &[SpotLightDesc],
    ) -> RenderResult<()> {
        let mut buffer = GpuLightBuffer::default();
        for light in point_lights {
            light
                .validate()
                .map_err(|err| RenderError::InvalidInput(err.to_string()))?;
            if let Some(gpu) = light.to_gpu()
                && !buffer.push_point(gpu)
            {
                return Err(RenderError::InvalidInput(
                    "point light count exceeds GPU light buffer capacity".to_owned(),
                ));
            }
        }
        for light in spot_lights {
            light
                .validate()
                .map_err(|err| RenderError::InvalidInput(err.to_string()))?;
            if let Some(gpu) = light.to_gpu()
                && !buffer.push_spot(gpu)
            {
                return Err(RenderError::InvalidInput(
                    "spot light count exceeds GPU light buffer capacity".to_owned(),
                ));
            }
        }
        self.light_buffer = buffer;
        Ok(())
    }

    pub fn clear_local_lights(&mut self) {
        self.light_buffer = GpuLightBuffer::default();
    }

    #[must_use]
    pub const fn sky_atmosphere(&self) -> Option<&SkyAtmosphereConfig> {
        self.sky_config.as_ref()
    }

    #[must_use]
    pub fn sky_coupling_params(&self) -> Option<SkyAtmosphereCouplingParams> {
        self.sky_config
            .as_ref()
            .map(SkyAtmosphereConfig::to_coupling_params)
    }

    pub fn set_sky_atmosphere(&mut self, config: Option<SkyAtmosphereConfig>) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
            if self.upload_pool != vk::CommandPool::null() {
                let ibl_params = cfg.to_ibl_params();
                self.ibl
                    .bake_and_switch_sky(&mut self.bindless_pool, &ibl_params)?;
                self.sync_env_ubo()?;
            }
        }
        self.sky_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn bloom_config(&self) -> &BloomTonemapConfig {
        &self.bloom_config
    }

    pub fn set_bloom_config(&mut self, config: BloomTonemapConfig) -> RenderResult<()> {
        config.validate()?;
        self.bloom_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn gtao_config(&self) -> unbound_3d_core::GtaoConfig {
        self.gtao_config
    }

    pub fn set_gtao_config(&mut self, config: unbound_3d_core::GtaoConfig) -> RenderResult<()> {
        GtaoPassConfig::standard(config).validate()?;
        self.gtao_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn height_fog_config(&self) -> unbound_3d_core::HeightFogConfig {
        self.height_fog_config
    }

    pub fn set_height_fog_config(
        &mut self,
        config: unbound_3d_core::HeightFogConfig,
    ) -> RenderResult<()> {
        HeightFogPassConfig::new(config).validate()?;
        self.height_fog_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn anti_aliasing_config(&self) -> unbound_3d_core::AntiAliasingConfig {
        self.anti_aliasing_config
    }

    pub fn set_anti_aliasing_config(
        &mut self,
        config: unbound_3d_core::AntiAliasingConfig,
    ) -> RenderResult<()> {
        AntiAliasingPassConfig::from_aa_config(config).validate()?;
        self.anti_aliasing_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn transparent_refraction_enabled(&self) -> bool {
        self.transparent_refraction_enabled
    }

    pub fn set_transparent_refraction_enabled(&mut self, enabled: bool) {
        self.transparent_refraction_enabled = enabled;
    }

    #[must_use]
    pub const fn motion_vectors_enabled(&self) -> bool {
        self.motion_vectors_enabled
    }

    pub fn set_motion_vectors_enabled(&mut self, enabled: bool) {
        self.motion_vectors_enabled = enabled;
    }

    #[must_use]
    pub const fn default_pbr_config(
        &self,
        quality_tier: RenderQualityTier,
        shadows_enabled: bool,
        debug_mode: DebugShadingMode,
    ) -> DefaultPbrConfig {
        DefaultPbrConfig {
            quality_tier,
            shadows_enabled,
            debug_mode,
            gtao: self.gtao_config,
            height_fog: self.height_fog_config,
            anti_aliasing: self.anti_aliasing_config,
            transparent_refraction_enabled: self.transparent_refraction_enabled,
            motion_vectors_enabled: self.motion_vectors_enabled,
        }
    }

    pub fn apply_default_pbr_config(&mut self, config: &DefaultPbrConfig) -> RenderResult<()> {
        self.set_gtao_config(config.gtao)?;
        self.set_height_fog_config(config.height_fog)?;
        self.set_anti_aliasing_config(config.anti_aliasing)?;
        self.set_transparent_refraction_enabled(config.transparent_refraction_enabled);
        self.set_motion_vectors_enabled(config.motion_vectors_enabled);
        Ok(())
    }

    fn retire_or_destroy(&mut self, mut resource: RetiredGpuResource) {
        if self.upload_pool == vk::CommandPool::null() {
            self.retired.push((self.current_generation, resource));
        } else {
            resource.destroy(&self.ctx.device);
        }
    }

    fn mark_all_materials_dirty(&mut self) {
        self.materials_dirty = true;
        for entry in self.mesh_pool.values_mut() {
            entry.materials_dirty = true;
        }
    }

    pub fn upload_texture(&mut self, texture_id: u32, tex: &TextureRgba8) -> RenderResult<()> {
        self.textures
            .upload_rgba8(&self.ctx, self.upload_pool, texture_id, tex)?;
        self.mark_all_materials_dirty();
        if self.bound_matcap_id == Some(texture_id) {
            self.refresh_matcap_binding(self.bound_matcap_id);
        }
        Ok(())
    }

    pub fn upload_texture_with_submit<F>(
        &mut self,
        texture_id: u32,
        tex: &TextureRgba8,
        submit: &mut F,
    ) -> RenderResult<()>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        self.textures
            .upload_rgba8_with_submit(&self.ctx, submit, texture_id, tex)?;
        self.mark_all_materials_dirty();
        if self.bound_matcap_id == Some(texture_id) {
            self.refresh_matcap_binding(self.bound_matcap_id);
        }
        Ok(())
    }

    pub fn upload_texture_on_cmd(
        &mut self,
        cmd: vk::CommandBuffer,
        texture_id: u32,
        tex: &TextureRgba8,
    ) -> RenderResult<()> {
        let (staging, old_img) = self
            .textures
            .upload_rgba8_on_cmd(&self.ctx, cmd, texture_id, tex)?;
        self.retired
            .push((self.current_generation, RetiredGpuResource::Buffer(staging)));
        if let Some(old) = old_img {
            self.retire_or_destroy(RetiredGpuResource::Image(old));
        }
        self.mark_all_materials_dirty();
        if self.bound_matcap_id == Some(texture_id) {
            self.refresh_matcap_binding(self.bound_matcap_id);
        }
        Ok(())
    }

    pub fn upload_mesh(&mut self, mesh: MeshData) -> RenderResult<()> {
        let gpu_mesh = GpuMesh::upload(&self.ctx, mesh)?;
        if let Some(old) = self.mesh.replace(gpu_mesh) {
            self.retire_or_destroy(RetiredGpuResource::Mesh(old));
        }
        self.materials_dirty = true;
        Ok(())
    }

    pub fn clear_mesh(&mut self) {
        if let Some(old) = self.mesh.take() {
            self.retire_or_destroy(RetiredGpuResource::Mesh(old));
        }
        self.materials_dirty = true;
    }

    pub fn update_frame_vertices(&mut self, update: &FrameVertexUpdate) -> RenderResult<usize> {
        let mesh = self
            .mesh
            .as_mut()
            .ok_or_else(|| RenderError::InvalidInput("no mesh uploaded".to_owned()))?;
        mesh.update_frame_vertices(&self.ctx.device, update)
    }

    #[must_use]
    pub fn mesh_ring_stats(&self) -> Option<(u64, u64, usize)> {
        self.mesh.as_ref().map(|m| {
            (
                m.ibo_rebuild_count(),
                m.vbo_hot_update_count(),
                m.active_vbo_slot(),
            )
        })
    }

    pub fn upload_pool_mesh(&mut self, mesh_id: MeshId, mesh: MeshData) -> RenderResult<()> {
        let gpu_mesh = GpuMesh::upload(&self.ctx, mesh)?;
        let new_entry = PoolMeshEntry {
            gpu_mesh,
            material_table: None,
            materials_dirty: true,
        };
        if let Some(old) = self.mesh_pool.insert(mesh_id, new_entry) {
            self.retire_or_destroy(RetiredGpuResource::Mesh(old.gpu_mesh));
            if let Some(table) = old.material_table {
                self.retire_or_destroy(RetiredGpuResource::MaterialTable(table));
            }
        }
        self.bvh_dirty = true;
        Ok(())
    }

    pub fn remove_pool_mesh(&mut self, mesh_id: MeshId) -> bool {
        let Some(old) = self.mesh_pool.remove(&mesh_id) else {
            return false;
        };
        self.retire_or_destroy(RetiredGpuResource::Mesh(old.gpu_mesh));
        if let Some(table) = old.material_table {
            self.retire_or_destroy(RetiredGpuResource::MaterialTable(table));
        }
        self.bvh_dirty = true;
        true
    }

    pub fn clear_pool_meshes(&mut self) {
        let entries: Vec<_> = core::mem::take(&mut self.mesh_pool).into_values().collect();
        for old in entries {
            self.retire_or_destroy(RetiredGpuResource::Mesh(old.gpu_mesh));
            if let Some(table) = old.material_table {
                self.retire_or_destroy(RetiredGpuResource::MaterialTable(table));
            }
        }
        self.bvh_dirty = true;
    }

    pub fn update_pool_mesh_vertices(
        &mut self,
        mesh_id: MeshId,
        update: &FrameVertexUpdate,
    ) -> RenderResult<usize> {
        let entry = self.mesh_pool.get_mut(&mesh_id).ok_or_else(|| {
            RenderError::InvalidInput(format!("pool mesh {} not found", mesh_id.raw()))
        })?;
        let slot = entry
            .gpu_mesh
            .update_frame_vertices(&self.ctx.device, update)?;
        self.bvh_dirty = true;
        Ok(slot)
    }

    #[must_use]
    pub fn pool_mesh_count(&self) -> usize {
        self.mesh_pool.len()
    }

    pub fn set_instances(&mut self, instances: &[SceneInstance]) {
        self.scene_instances.clear();
        self.scene_instances.extend_from_slice(instances);
        self.bvh_dirty = true;
    }

    pub fn clear_instances(&mut self) {
        self.scene_instances.clear();
        self.resolved_instances.clear();
        self.unbounded_instance_slots.clear();
        self.scene_bvh.clear();
        self.bvh_dirty = false;
    }

    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.scene_instances.len()
    }

    pub fn set_skin_matrices(&mut self, matrices: &[Mat3x4]) {
        self.skin_matrices_cpu.clear();
        self.skin_matrices_cpu
            .extend(matrices.iter().copied().map(Mat3x4::sanitized));
        self.skin_matrices_dirty = true;
    }

    pub fn clear_skin_matrices(&mut self) {
        self.skin_matrices_cpu.clear();
        self.skin_matrices_dirty = true;
    }

    #[must_use]
    pub fn skin_matrix_count(&self) -> usize {
        self.skin_matrices_cpu.len()
    }

    #[must_use]
    pub fn skin_palette_vram_bytes(&self) -> u64 {
        self.skin_palette_pool.vram_bytes()
    }

    #[must_use]
    pub fn effective_msaa_samples(&self) -> u32 {
        match self.hdr_targets.as_ref().map(|t| t.samples) {
            Some(vk::SampleCountFlags::TYPE_4) => 4,
            _ => 1,
        }
    }

    #[must_use]
    pub fn hdr_extent(&self) -> Option<(u32, u32)> {
        self.hdr_targets.as_ref().map(|t| (t.width, t.height))
    }

    #[must_use]
    pub const fn shadow_map_resolution(&self) -> u32 {
        self.shadow_active_resolution
    }

    #[must_use]
    pub const fn helper_lines_upload_count(&self) -> u64 {
        self.helper_lines_upload_count
    }

    #[must_use]
    pub fn cached_pbr_pipeline_set_count(&self) -> usize {
        self.pbr_pipelines.len()
    }

    #[must_use]
    pub const fn diagnostics_snapshot(&self) -> &RenderDiagnosticsSnapshot {
        &self.last_diagnostics
    }

    pub fn pre_render(
        &mut self,
        cmd: vk::CommandBuffer,
        input: &RenderPassInput,
    ) -> RenderResult<()> {
        let frame_start = Instant::now();
        self.pending_graph_frame = None;
        if input.target_width == 0 || input.target_height == 0 {
            return Err(RenderError::InvalidInput(
                "render target dimensions must be non-zero".to_owned(),
            ));
        }

        let scale = sanitize_render_scale(input.render_scale);
        let max_dim = self
            .ctx
            .device_properties
            .limits
            .max_image_dimension2_d
            .max(1);
        let hdr_w = (((input.target_width as f64) * (scale as f64)).round() as u64)
            .clamp(1, max_dim as u64) as u32;
        let hdr_h = (((input.target_height as f64) * (scale as f64)).round() as u64)
            .clamp(1, max_dim as u64) as u32;
        let samples = self.ctx.resolve_msaa_samples(input.requested_msaa);

        let shadow_cfg = input.quality_tier.shadow_settings();
        let shadow_active =
            input.shadows_enabled && shadow_cfg.enabled && shadow_cfg.resolution > 0;
        let desired_shadow_res = if shadow_active {
            shadow_cfg.resolution
        } else {
            1
        };
        self.shadow_active_resolution = if shadow_active {
            shadow_cfg.resolution
        } else {
            0
        };

        self.ensure_hdr_targets(hdr_w, hdr_h, samples)?;
        self.ensure_shadow_target(desired_shadow_res)?;
        let pipeline_set_idx = self.ensure_pbr_pipelines(samples)?;
        if self.bound_matcap_id != input.matcap_texture_id {
            self.refresh_matcap_binding(input.matcap_texture_id);
        }
        if self.materials_dirty {
            self.rebuild_material_table()?;
            self.materials_dirty = false;
        }
        self.rebuild_dirty_pool_material_tables()?;
        if self.skin_matrices_dirty {
            self.sync_skin_palette_ssbo()?;
        }

        let multi_instance_mode = !self.scene_instances.is_empty();
        if multi_instance_mode && self.bvh_dirty {
            self.sync_scene_bvh();
        }

        let line_vertex_count = self.ensure_helper_lines(input)?;

        let aspect = (hdr_w as f32) / (hdr_h as f32);
        let (view, view_proj) = camera_view_and_proj(&input.camera, aspect);
        let main_frustum = Frustum::from_cols_array_2d_reverse_z(&view_proj);
        let light_dir = normalize3(input.lighting.key_light_direction, [0.55, 0.78, 0.55]);

        let mut main_batches: Vec<InstanceBatch> = Vec::new();
        let mut shadow_batches: Vec<InstanceBatch> = Vec::new();
        let mut single_main_visible = false;
        let mut single_shadow_visible = false;

        let (scene_aabb, light_view_proj, culling) = if multi_instance_mode {
            let (batches, main_visible, main_visible_bounds) = cull_and_batch_view(
                &self.resolved_instances,
                &self.scene_bvh,
                &self.unbounded_instance_slots,
                &main_frustum,
                false,
                &mut self.cull_slot_scratch,
                &mut self.main_gpu_instances_scratch,
            );
            main_batches = batches;
            self.upload_main_instance_buffer()?;

            let shadow_bounds = main_visible_bounds
                .or_else(|| self.scene_bvh.root_bounds())
                .filter(Aabb::is_valid)
                .unwrap_or_else(|| Aabb::new([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]));
            let lvp = compute_light_view_proj(shadow_bounds, light_dir);

            let total_instances = self.resolved_instances.len() as u32;
            let main_culled = total_instances.saturating_sub(main_visible);
            let shadow_eligible = self
                .resolved_instances
                .iter()
                .filter(|r| r.instance.cast_shadow)
                .count() as u32;
            let shadow_culled = if shadow_active {
                let shadow_frustum = Frustum::from_cols_array_2d(&lvp);
                let (s_batches, shadow_visible, _) = cull_and_batch_view(
                    &self.resolved_instances,
                    &self.scene_bvh,
                    &self.unbounded_instance_slots,
                    &shadow_frustum,
                    true,
                    &mut self.cull_slot_scratch,
                    &mut self.shadow_gpu_instances_scratch,
                );
                shadow_batches = s_batches;
                self.upload_shadow_instance_buffer()?;
                shadow_eligible.saturating_sub(shadow_visible)
            } else {
                0
            };

            let diag = CullingDiagnostics {
                total_batches: main_batches.len() as u32,
                total_instances,
                visible_instances: main_visible,
                main_view_culled_instances: main_culled,
                shadow_view_culled_instances: shadow_culled,
            };
            (shadow_bounds, lvp, diag)
        } else {
            let single_bounds = self.mesh.as_ref().and_then(GpuMesh::bounds);
            let fallback_aabb = single_bounds
                .filter(Aabb::is_valid)
                .unwrap_or_else(|| Aabb::new([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]));
            let lvp = compute_light_view_proj(fallback_aabb, light_dir);
            let diag = if self.mesh.is_some() {
                single_main_visible = single_bounds
                    .filter(Aabb::is_valid)
                    .is_none_or(|b| main_frustum.intersects_aabb(b));
                let shadow_frustum = Frustum::from_cols_array_2d(&lvp);
                single_shadow_visible = shadow_active
                    && single_bounds
                        .filter(Aabb::is_valid)
                        .is_none_or(|b| shadow_frustum.intersects_aabb(b));
                CullingDiagnostics {
                    total_batches: u32::from(single_main_visible),
                    total_instances: 1,
                    visible_instances: u32::from(single_main_visible),
                    main_view_culled_instances: u32::from(!single_main_visible),
                    shadow_view_culled_instances: u32::from(
                        shadow_active && !single_shadow_visible,
                    ),
                }
            } else {
                CullingDiagnostics::default()
            };
            (fallback_aabb, lvp, diag)
        };

        let frame_ubo_data = FrameUniform::from_render_input(
            input,
            view,
            view_proj,
            light_view_proj,
            light_dir,
            scene_aabb,
            shadow_active,
            self.ctx.device_features.large_points == vk::TRUE,
        );
        self.frame_ubo
            .write_bytes(&self.ctx.device, bytemuck::bytes_of(&frame_ubo_data))?;

        self.csm_atlas_tiles_this_frame.clear();
        let csm_uniform = if shadow_active {
            if matches!(
                input.camera.projection,
                CameraProjection::Perspective { .. }
            ) {
                let mut effective_csm = self.csm_config.clone();
                let cascade_count = match input.quality_tier {
                    RenderQualityTier::Ultra => 4,
                    RenderQualityTier::Studio | RenderQualityTier::Preview => {
                        self.csm_config.cascade_count.clamp(1, 3)
                    }
                };
                effective_csm.cascade_count = cascade_count;

                effective_csm.resolution = if cascade_count > 1 {
                    (shadow_cfg.resolution / 2).max(1)
                } else {
                    shadow_cfg.resolution.max(1)
                };
                effective_csm.pcf_kernel = match input.quality_tier {
                    RenderQualityTier::Ultra => CsmPcfKernel::Pcf5x5,
                    RenderQualityTier::Studio | RenderQualityTier::Preview => {
                        self.csm_config.pcf_kernel
                    }
                };
                effective_csm.light_direction = [-light_dir[0], -light_dir[1], -light_dir[2]];
                effective_csm.near_plane = input.camera.near.max(0.01);
                effective_csm.far_plane = effective_csm
                    .far_plane
                    .max(effective_csm.near_plane + 1.0)
                    .min(input.camera.far.max(effective_csm.near_plane + 1.0));
                effective_csm.atlas_layout = true;
                let cascade_plan =
                    compute_csm_cascades_with_aspect(&effective_csm, &input.camera, aspect)?;
                let uniform = cascade_plan.pack_uniform(&effective_csm);
                let count = cascade_plan.cascades.len().clamp(1, 4);
                let tiles = compute_csm_atlas_tiles(count as u32, effective_csm.resolution, true);
                let mut staging = vec![0_u8; self.csm_shadow_frame_stride * 4];
                for (i, cascade) in cascade_plan.cascades.iter().take(count).enumerate() {
                    let mut cascade_frame = frame_ubo_data;
                    cascade_frame.light_view_proj =
                        sanitize_mat4_or_identity(cascade.light_view_proj);
                    let dst_off = i * self.csm_shadow_frame_stride;
                    let bytes = bytemuck::bytes_of(&cascade_frame);
                    staging[dst_off..dst_off + bytes.len()].copy_from_slice(bytes);
                }
                self.csm_shadow_frame_ubo
                    .write_bytes(&self.ctx.device, &staging)?;
                self.csm_atlas_tiles_this_frame = tiles;
                uniform
            } else {
                let mut staging = vec![0_u8; self.csm_shadow_frame_stride * 4];
                let bytes = bytemuck::bytes_of(&frame_ubo_data);
                staging[..bytes.len()].copy_from_slice(bytes);
                self.csm_shadow_frame_ubo
                    .write_bytes(&self.ctx.device, &staging)?;
                self.csm_atlas_tiles_this_frame =
                    compute_csm_atlas_tiles(1, shadow_cfg.resolution, false);
                CsmShadowUniform::zeroed()
            }
        } else {
            CsmShadowUniform::zeroed()
        };
        self.csm_ubo
            .write_bytes(&self.ctx.device, bytemuck::bytes_of(&csm_uniform))?;
        self.light_ubo
            .write_bytes(&self.ctx.device, bytemuck::bytes_of(&self.light_buffer))?;

        if self.sky_config.is_some() && input.debug_mode == DebugShadingMode::SolidLit {
            self.ensure_sky_pipeline(samples)?;
        }

        self.bloom_active_this_frame = self.bloom_config.bloom_enabled
            && input.quality_tier != RenderQualityTier::Preview
            && input.debug_mode == DebugShadingMode::SolidLit;
        if self.bloom_active_this_frame {
            let requested_mips = if input.quality_tier == RenderQualityTier::Ultra {
                self.bloom_config.mip_levels.clamp(5, MAX_BLOOM_MIP_LEVELS)
            } else {
                self.bloom_config.mip_levels
            };
            self.ensure_bloom_targets(hdr_w, hdr_h, requested_mips)?;
        }

        let need_shadow_pass = shadow_active || !self.shadow_target.initialized;
        let safe_clear_color = [
            sanitize_non_negative(input.clear_color[0], 0.0),
            sanitize_non_negative(input.clear_color[1], 0.0),
            sanitize_non_negative(input.clear_color[2], 0.0),
            sanitize_unit(input.clear_color[3], 1.0),
        ];

        if self.execution_backend == PbrExecutionBackend::RenderGraphUnified {
            return self.pre_render_unified(
                cmd,
                input,
                frame_start,
                hdr_w,
                hdr_h,
                samples,
                pipeline_set_idx,
                line_vertex_count,
                safe_clear_color,
                shadow_active,
                need_shadow_pass,
                multi_instance_mode,
                single_main_visible,
                single_shadow_visible,
                &main_batches,
                &shadow_batches,
                culling,
            );
        }

        let has_msaa = self
            .hdr_targets
            .as_ref()
            .is_some_and(|t| t.msaa_color.is_some());

        let mut graph = RenderGraphBuilder::new();
        let shadow_res = graph.import_image(
            "shadow_depth",
            vk::ImageAspectFlags::DEPTH,
            if need_shadow_pass {
                ResourceState::Undefined
            } else {
                ResourceState::FragmentShaderRead
            },
        );
        let hdr_color_res = graph.import_image(
            "hdr_color",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );
        let hdr_depth_res = graph.import_image(
            "hdr_depth",
            vk::ImageAspectFlags::DEPTH,
            ResourceState::Undefined,
        );
        let hdr_msaa_res = has_msaa.then(|| {
            graph.import_image(
                "hdr_msaa_color",
                vk::ImageAspectFlags::COLOR,
                ResourceState::Undefined,
            )
        });
        let output_color_res = graph.import_externally_managed_image(
            "output_color",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );

        let shadow_pass_id = if need_shadow_pass {
            graph
                .add_pass("shadow_depth")
                .write(shadow_res, ResourceState::DepthAttachmentWrite)
                .build()
        } else {
            let unused_shadow =
                graph.create_transient_image("shadow_depth_unused", vk::ImageAspectFlags::DEPTH);
            graph
                .add_pass("shadow_depth")
                .write(unused_shadow, ResourceState::DepthAttachmentWrite)
                .build()
        };

        let mut pbr_builder = graph
            .add_pass("main_hdr_pbr")
            .read(shadow_res, ResourceState::FragmentShaderRead)
            .write(hdr_color_res, ResourceState::ColorAttachmentWrite)
            .write(hdr_depth_res, ResourceState::DepthAttachmentWrite);
        if let Some(msaa_res) = hdr_msaa_res {
            pbr_builder = pbr_builder.write(msaa_res, ResourceState::ColorAttachmentWrite);
        }
        let pbr_pass_id = pbr_builder.build();

        let tonemap_pass_id = graph
            .add_pass("tonemap")
            .read(hdr_color_res, ResourceState::FragmentShaderRead)
            .write(output_color_res, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();

        let compiled = graph.compile()?;

        let (hdr_resolved_img, hdr_depth_img, hdr_msaa_img) = {
            let targets = self.hdr_targets.as_ref().ok_or_else(|| {
                RenderError::InvalidInput("HDR render targets failed to initialize".to_owned())
            })?;
            (
                targets.resolved_color.image,
                targets.depth.image,
                targets.msaa_color.as_ref().map(|img| img.image),
            )
        };
        let mut bindings: Vec<(ResourceId, vk::Image)> = vec![
            (shadow_res, self.shadow_target.depth.image),
            (hdr_color_res, hdr_resolved_img),
            (hdr_depth_res, hdr_depth_img),
        ];
        if let (Some(msaa_res), Some(msaa_img)) = (hdr_msaa_res, hdr_msaa_img) {
            bindings.push((msaa_res, msaa_img));
        }

        let mut pass_stats: Vec<(PassId, PassExecutionStats)> =
            Vec::with_capacity(compiled.execution_order().len());

        for &pass_id in compiled.execution_order() {
            if pass_id == shadow_pass_id {
                let t0 = Instant::now();
                compiled.emit_barriers_for_pass(&self.ctx.device, cmd, pass_id, &bindings)?;
                let (draw_calls, triangles) = self.record_shadow_pass_body(
                    cmd,
                    shadow_active,
                    multi_instance_mode,
                    single_shadow_visible,
                    &shadow_batches,
                );
                pass_stats.push((
                    pass_id,
                    PassExecutionStats {
                        draw_calls,
                        triangles,
                        cpu_record_time_us: t0.elapsed().as_micros() as u64,
                    },
                ));
            } else if pass_id == pbr_pass_id {
                let t0 = Instant::now();
                compiled.emit_barriers_for_pass(&self.ctx.device, cmd, pass_id, &bindings)?;
                let (draw_calls, triangles) = self.record_main_pbr_pass_body(
                    cmd,
                    input,
                    pipeline_set_idx,
                    line_vertex_count,
                    safe_clear_color,
                    multi_instance_mode,
                    single_main_visible,
                    &main_batches,
                )?;
                pass_stats.push((
                    pass_id,
                    PassExecutionStats {
                        draw_calls,
                        triangles,
                        cpu_record_time_us: t0.elapsed().as_micros() as u64,
                    },
                ));
            } else if pass_id == tonemap_pass_id {
                compiled.emit_barriers_for_pass(&self.ctx.device, cmd, pass_id, &bindings)?;
                if self.bloom_active_this_frame {
                    self.record_bloom_passes(cmd);
                }
            }
        }
        let pre_render_elapsed_us = frame_start.elapsed().as_micros() as u64;
        self.last_diagnostics = compiled.build_diagnostics_snapshot(
            &pass_stats,
            self.vram_bytes(),
            self.shadow_active_resolution,
            self.hdr_extent(),
            Some((input.target_width, input.target_height)),
            self.effective_msaa_samples(),
            culling,
            pre_render_elapsed_us,
        );
        self.pending_graph_frame = Some(PendingGraphFrame {
            compiled,
            tonemap_pass: tonemap_pass_id,
            stats: pass_stats,
            pre_render_elapsed_us,
            culling,
        });

        Ok(())
    }

    pub fn record_tonemap_pass(
        &mut self,
        cmd: vk::CommandBuffer,
        target_view: vk::ImageView,
        target_extent: vk::Extent2D,
        exposure: f32,
    ) -> RenderResult<()> {
        let t0 = Instant::now();
        if self.hdr_targets.is_none() {
            return Err(RenderError::InvalidInput(
                "pre_render must be called before record_tonemap_pass".to_owned(),
            ));
        }
        if target_extent.width == 0 || target_extent.height == 0 {
            return Err(RenderError::InvalidInput(
                "tonemap target extent must be non-zero".to_owned(),
            ));
        }
        let safe_exposure = sanitize_non_negative(exposure, 1.0);

        let color_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(target_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE);

        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: target_extent,
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_attachment));

        unsafe {
            self.ctx.device.cmd_begin_rendering(cmd, &rendering_info);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: target_extent.width as f32,
                height: target_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.ctx.device.cmd_set_scissor(cmd, 0, &[render_area]);
            if self.bloom_active_this_frame
                && let Some(bt) = &self.bloom_targets
            {
                let pc = [
                    safe_exposure,
                    self.bloom_config.bloom_intensity,
                    if self.bloom_config.apply_srgb_encoding {
                        1.0_f32
                    } else {
                        0.0_f32
                    },
                    1.0_f32,
                ];
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.bloom_composite_pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.bloom_dual_pipeline_layout,
                    0,
                    &[bt.composite_set],
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.bloom_dual_pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pc),
                );
            } else {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.tonemap_pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.tonemap_pipeline_layout,
                    0,
                    &[self.tonemap_set],
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.tonemap_pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&safe_exposure),
                );
            }
            self.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
            self.ctx.device.cmd_end_rendering(cmd);
        }

        self.finalize_tonemap_diagnostics(
            t0.elapsed().as_micros() as u64,
            (target_extent.width, target_extent.height),
        );
        Ok(())
    }

    pub fn record_tonemap_draw_in_active_pass(
        &mut self,
        cmd: vk::CommandBuffer,
        color_format: vk::Format,
        depth_format: vk::Format,
        samples: vk::SampleCountFlags,
        target_extent: vk::Extent2D,
        exposure: f32,
    ) -> RenderResult<()> {
        let t0 = Instant::now();
        if self.hdr_targets.is_none() {
            return Err(RenderError::InvalidInput(
                "pre_render must be called before record_tonemap_draw_in_active_pass".to_owned(),
            ));
        }
        if target_extent.width == 0 || target_extent.height == 0 {
            return Err(RenderError::InvalidInput(
                "tonemap target extent must be non-zero".to_owned(),
            ));
        }
        let safe_exposure = sanitize_non_negative(exposure, 1.0);
        let use_bloom = self.bloom_active_this_frame && self.bloom_targets.is_some();
        let pipeline = if use_bloom {
            self.ensure_host_bloom_composite_pipeline(color_format, depth_format, samples)?
        } else {
            self.ensure_host_tonemap_pipeline(color_format, depth_format, samples)?
        };
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: target_extent,
        };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: target_extent.width as f32,
            height: target_extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        unsafe {
            self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.ctx.device.cmd_set_scissor(cmd, 0, &[render_area]);
            self.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            if use_bloom && let Some(bt) = &self.bloom_targets {
                let pc = [
                    safe_exposure,
                    self.bloom_config.bloom_intensity,
                    if self.bloom_config.apply_srgb_encoding {
                        1.0_f32
                    } else {
                        0.0_f32
                    },
                    1.0_f32,
                ];
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.bloom_dual_pipeline_layout,
                    0,
                    &[bt.composite_set],
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.bloom_dual_pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pc),
                );
            } else {
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.tonemap_pipeline_layout,
                    0,
                    &[self.tonemap_set],
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.tonemap_pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&safe_exposure),
                );
            }
            self.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
        }
        self.finalize_tonemap_diagnostics(
            t0.elapsed().as_micros() as u64,
            (target_extent.width, target_extent.height),
        );
        Ok(())
    }

    fn finalize_tonemap_diagnostics(&mut self, tonemap_elapsed_us: u64, target_extent: (u32, u32)) {
        let Some(pending) = &self.pending_graph_frame else {
            if self.execution_backend == PbrExecutionBackend::RenderGraphUnified {
                self.last_diagnostics.target_extent = Some(target_extent);
                self.last_diagnostics.cpu_record_time_us = self
                    .last_diagnostics
                    .cpu_record_time_us
                    .saturating_add(tonemap_elapsed_us);
                self.last_diagnostics.draw_calls =
                    self.last_diagnostics.draw_calls.saturating_add(1);
                self.last_diagnostics.triangles = self.last_diagnostics.triangles.saturating_add(1);
                if let Some(tone_pass) = self
                    .last_diagnostics
                    .passes
                    .iter_mut()
                    .find(|p| p.name == "tonemap" || p.name == "bloom_tonemap")
                {
                    tone_pass.draw_calls = tone_pass.draw_calls.saturating_add(1);
                    tone_pass.triangles = tone_pass.triangles.saturating_add(1);
                    tone_pass.cpu_record_time_us = tone_pass
                        .cpu_record_time_us
                        .saturating_add(tonemap_elapsed_us);
                } else {
                    let next_order = self.last_diagnostics.executed_pass_count;
                    self.last_diagnostics.passes.push(RenderPassDiagnostics {
                        name: "tonemap".to_owned(),
                        execution_order: Some(next_order),
                        status: RenderPassStatus::Executed,
                        reads: vec!["hdr_color".to_owned()],
                        writes: vec!["output".to_owned()],
                        draw_calls: 1,
                        triangles: 1,
                        cpu_record_time_us: tonemap_elapsed_us,
                    });
                    self.last_diagnostics.executed_pass_count =
                        self.last_diagnostics.executed_pass_count.saturating_add(1);
                }
            }
            return;
        };
        let mut all_stats = pending.stats.clone();
        all_stats.push((
            pending.tonemap_pass,
            PassExecutionStats {
                draw_calls: 1,
                triangles: 1,
                cpu_record_time_us: tonemap_elapsed_us,
            },
        ));
        let total_cpu_us = pending
            .pre_render_elapsed_us
            .saturating_add(tonemap_elapsed_us);
        self.last_diagnostics = pending.compiled.build_diagnostics_snapshot(
            &all_stats,
            self.vram_bytes(),
            self.shadow_active_resolution,
            self.hdr_extent(),
            Some(target_extent),
            self.effective_msaa_samples(),
            pending.culling,
            total_cpu_us,
        );
    }

    fn ensure_host_tonemap_pipeline(
        &mut self,
        color_format: vk::Format,
        depth_format: vk::Format,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<vk::Pipeline> {
        let key = (color_format, depth_format, samples);
        if let Some((_, pipe)) = self.tonemap_pipelines.iter().find(|(k, _)| *k == key) {
            return Ok(*pipe);
        }
        let pipe = build_tonemap_pipeline(
            &self.ctx.device,
            self.pipeline_cache.vk_pipeline_cache(),
            self.tonemap_pipeline_layout,
            self.tonemap_vert_module,
            self.tonemap_frag_module,
            color_format,
            depth_format,
            samples,
        )?;
        self.tonemap_pipelines.push((key, pipe));
        Ok(pipe)
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        if self.destroyed {
            return 0;
        }
        let mesh_bytes = self.mesh.as_ref().map_or(0, GpuMesh::vram_bytes);
        let pool_bytes: u64 = self
            .mesh_pool
            .values()
            .map(|entry| {
                entry.gpu_mesh.vram_bytes()
                    + entry
                        .material_table
                        .as_ref()
                        .map_or(0, |t| t.ubo_buffer.size)
            })
            .sum();
        let inst_bytes = self.identity_instance_buffer.size
            + self.main_instance_buffer.as_ref().map_or(0, |b| b.size)
            + self.shadow_instance_buffer.as_ref().map_or(0, |b| b.size)
            + self.skin_palette_pool.vram_bytes();
        let hdr_bytes = self.hdr_targets.as_ref().map_or(0, HdrTargets::vram_bytes);
        let bloom_bytes = self
            .bloom_targets
            .as_ref()
            .map_or(0, BloomTargets::vram_bytes);
        let mat_bytes = self
            .material_table
            .as_ref()
            .map_or(0, |t| t.ubo_buffer.size);
        let line_bytes = self.line_vbo.as_ref().map_or(0, |b| b.size);
        let unified_bytes = self
            .unified_executor
            .as_ref()
            .map_or(0, RenderGraphExecutor::vram_bytes);
        self.ibl.vram_bytes()
            + self.textures.vram_bytes()
            + mesh_bytes
            + pool_bytes
            + inst_bytes
            + hdr_bytes
            + bloom_bytes
            + unified_bytes
            + self.shadow_target.depth.size
            + line_bytes
            + self.frame_ubo.size
            + self.csm_ubo.size
            + self.light_ubo.size
            + self.csm_shadow_frame_ubo.size
            + mat_bytes
    }

    pub fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        self.pending_graph_frame = None;
        if let Some(mut visbuf) = self.visibility_buffer_part.take() {
            visbuf.destroy(&self.ctx.device, &mut self.bindless_pool);
        }
        if let Some(mut vsm) = self.vsm_part.take() {
            vsm.destroy(&self.ctx.device);
        }
        if let Some(mut executor) = self.unified_executor.take() {
            executor.destroy();
        }
        let device = &self.ctx.device;

        if let Some(mut mat_table) = self.material_table.take() {
            mat_table.destroy(device);
        }
        if let Some(mut mesh) = self.mesh.take() {
            mesh.destroy(device);
        }
        for mut entry in core::mem::take(&mut self.mesh_pool).into_values() {
            if let Some(mut mat_table) = entry.material_table.take() {
                mat_table.destroy(device);
            }
            entry.gpu_mesh.destroy(device);
        }
        if let Some(mut buf) = self.main_instance_buffer.take() {
            buf.destroy(device);
        }
        if let Some(mut buf) = self.shadow_instance_buffer.take() {
            buf.destroy(device);
        }
        self.identity_instance_buffer.destroy(device);
        self.skin_palette_pool.destroy(device);
        if let Some(mut hdr) = self.hdr_targets.take() {
            hdr.destroy(device);
        }
        if let Some(mut bloom) = self.bloom_targets.take() {
            bloom.destroy(device);
        }
        for mut pipes in self.pbr_pipelines.drain(..) {
            pipes.destroy(device);
        }
        if let Some(mut line_vbo) = self.line_vbo.take() {
            line_vbo.destroy(device);
        }
        for (_, mut res) in self.retired.drain(..) {
            res.destroy(device);
        }

        self.shadow_target.destroy(device);
        self.textures.destroy(device);
        self.ibl.destroy(&mut self.bindless_pool);
        self.env_ubo.destroy(device);
        self.frame_ubo.destroy(device);
        self.csm_ubo.destroy(device);
        self.light_ubo.destroy(device);
        self.csm_shadow_frame_ubo.destroy(device);

        unsafe {
            for (_, pipe) in self.sky_pipelines.drain(..) {
                device.destroy_pipeline(pipe, None);
            }
            device.destroy_shader_module(self.sky_vert_module, None);
            device.destroy_shader_module(self.sky_frag_module, None);
            device.destroy_pipeline_layout(self.sky_pipeline_layout, None);
            for (_, pipe) in self.bloom_composite_pipelines.drain(..) {
                device.destroy_pipeline(pipe, None);
            }
            device.destroy_pipeline(self.bloom_extract_pipeline, None);
            device.destroy_pipeline(self.bloom_downsample_pipeline, None);
            device.destroy_pipeline(self.bloom_upsample_pipeline, None);
            device.destroy_pipeline(self.bloom_composite_pipeline, None);
            device.destroy_shader_module(self.bloom_vert_module, None);
            device.destroy_shader_module(self.bloom_extract_frag_module, None);
            device.destroy_shader_module(self.bloom_downsample_frag_module, None);
            device.destroy_shader_module(self.bloom_upsample_frag_module, None);
            device.destroy_shader_module(self.bloom_composite_frag_module, None);
            device.destroy_pipeline_layout(self.bloom_single_pipeline_layout, None);
            device.destroy_pipeline_layout(self.bloom_dual_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.bloom_sampler_layout_1, None);
            device.destroy_descriptor_set_layout(self.bloom_sampler_layout_2, None);
            for (_, pipe) in self.tonemap_pipelines.drain(..) {
                device.destroy_pipeline(pipe, None);
            }
            device.destroy_pipeline(self.shadow_pipeline, None);
            device.destroy_pipeline(self.shadow_skinned_pipeline, None);
            device.destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            device.destroy_shader_module(self.line_vert_module, None);
            device.destroy_shader_module(self.line_frag_module, None);
            device.destroy_pipeline_layout(self.line_pipeline_layout, None);
            device.destroy_pipeline(self.tonemap_pipeline, None);
            device.destroy_shader_module(self.tonemap_vert_module, None);
            device.destroy_shader_module(self.tonemap_frag_module, None);
            device.destroy_pipeline_layout(self.tonemap_pipeline_layout, None);
            device.destroy_shader_module(self.pbr_vert_module, None);
            device.destroy_shader_module(self.pbr_skinned_vert_module, None);
            device.destroy_shader_module(self.pbr_frag_module, None);
            device.destroy_pipeline_layout(self.pbr_pipeline_layout, None);
            self.bindless_pool.destroy();
            self.pipeline_cache.destroy(device);
            device.destroy_descriptor_pool(self.static_pool, None);
            device.destroy_descriptor_set_layout(self.tonemap_set_layout, None);
            device.destroy_descriptor_set_layout(self.material_set_layout, None);
            device.destroy_descriptor_set_layout(self.frame_set_layout, None);
            device.destroy_sampler(self.shadow_sampler, None);
            device.destroy_sampler(self.hdr_sampler, None);
            if self.upload_pool != vk::CommandPool::null() {
                device.destroy_command_pool(self.upload_pool, None);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pre_render_unified(
        &mut self,
        cmd: vk::CommandBuffer,
        input: &RenderPassInput,
        frame_start: Instant,
        hdr_w: u32,
        hdr_h: u32,
        samples: vk::SampleCountFlags,
        pipeline_set_idx: usize,
        line_vertex_count: u32,
        safe_clear_color: [f32; 4],
        shadow_active: bool,
        need_shadow_pass: bool,
        multi_instance_mode: bool,
        single_main_visible: bool,
        single_shadow_visible: bool,
        main_batches: &[InstanceBatch],
        shadow_batches: &[InstanceBatch],
        culling: CullingDiagnostics,
    ) -> RenderResult<()> {
        self.sync_unified_strategy(input, safe_clear_color, hdr_w, hdr_h)?;

        let mut shadow_draw_calls = 0_u32;
        let mut shadow_triangles = 0_u64;
        let mut shadow_cpu_us = 0_u64;
        if need_shadow_pass {
            let shadow_t0 = Instant::now();
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: self.shadow_target.depth.image,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    dst_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            let (s_dc, s_tri) = self.record_shadow_pass_body(
                cmd,
                shadow_active,
                multi_instance_mode,
                single_shadow_visible,
                shadow_batches,
            );
            shadow_draw_calls = s_dc;
            shadow_triangles = s_tri;
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: self.shadow_target.depth.image,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    src_stage: vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    src_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    old_layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            shadow_cpu_us = shadow_t0.elapsed().as_micros() as u64;
        }

        let mut strategy_input = StrategyFrameInput::new(hdr_w, hdr_h);
        strategy_input.camera = input.camera;
        strategy_input.output_format = CanvasFormat::Rgba8Unorm;
        let mut plan = self.unified_strategy.build_frame_plan(&strategy_input)?;

        let hdr_color_id = plan
            .canvases
            .iter()
            .position(|c| c.name == "hdr_color")
            .map(|idx| CanvasId::new(idx as u32))
            .ok_or_else(|| {
                RenderError::InvalidInput(
                    "DefaultPbrStrategy plan is missing required 'hdr_color' canvas".to_owned(),
                )
            })?;
        let sky_pass_in_plan = plan.passes.iter().any(|p| p.name == "sky_atmosphere");

        let (
            hdr_resolved_image,
            hdr_resolved_view,
            hdr_msaa_opt,
            hdr_depth_image,
            hdr_depth_view,
            hdr_extent_w,
            hdr_extent_h,
        ) = {
            let targets = self.hdr_targets.as_ref().ok_or_else(|| {
                RenderError::InvalidInput("HDR render targets failed to initialize".to_owned())
            })?;
            (
                targets.resolved_color.image,
                targets.resolved_color.view,
                targets.msaa_color.as_ref().map(|m| (m.image, m.view)),
                targets.depth.image,
                targets.depth.view,
                targets.width,
                targets.height,
            )
        };
        let hdr_resolved_canvas = ResolvedCanvas {
            image: hdr_resolved_image,
            view: hdr_resolved_view,
            sampled_view: hdr_resolved_view,
            format: vk::Format::R16G16B16A16_SFLOAT,
            extent: (hdr_extent_w, hdr_extent_h, 1),
            mip_levels: 1,
            array_layers: 1,
            aspect: vk::ImageAspectFlags::COLOR,
        };
        let mut external_bindings = vec![(hdr_color_id, hdr_resolved_canvas)];

        if samples != vk::SampleCountFlags::TYPE_1
            && let Some((msaa_image, msaa_view)) = hdr_msaa_opt
        {
            let msaa_count = samples.as_raw().min(u32::from(u8::MAX)) as u8;
            let hdr_msaa_id = plan.add_canvas(CanvasDesc {
                name: "hdr_msaa_color".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: msaa_count,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT,
            });
            external_bindings.push((
                hdr_msaa_id,
                ResolvedCanvas {
                    image: msaa_image,
                    view: msaa_view,
                    sampled_view: msaa_view,
                    format: vk::Format::R16G16B16A16_SFLOAT,
                    extent: (hdr_extent_w, hdr_extent_h, 1),
                    mip_levels: 1,
                    array_layers: 1,
                    aspect: vk::ImageAspectFlags::COLOR,
                },
            ));

            let main_depth_id = plan
                .passes
                .iter()
                .find(|p| p.name == "main_hdr_pbr")
                .and_then(|p| p.depth_stencil_attachment.as_ref().map(|ds| ds.canvas));
            let hdr_msaa_depth_id = if let Some(depth_id) = main_depth_id
                && plan
                    .canvases
                    .get(depth_id.raw() as usize)
                    .is_some_and(|d| d.format == CanvasFormat::D32Float)
            {
                let msaa_depth_id = plan.add_canvas(CanvasDesc {
                    name: "hdr_msaa_depth".to_owned(),
                    format: CanvasFormat::D32Float,
                    dimension: CanvasDimension::D2,
                    extent: CanvasExtent::FULL_VIEWPORT,
                    msaa_samples: msaa_count,
                    mip_levels: 1,
                    lifetime: CanvasLifetime::Transient,
                    usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT,
                });
                external_bindings.push((
                    msaa_depth_id,
                    ResolvedCanvas {
                        image: hdr_depth_image,
                        view: hdr_depth_view,
                        sampled_view: hdr_depth_view,
                        format: vk::Format::D32_SFLOAT,
                        extent: (hdr_extent_w, hdr_extent_h, 1),
                        mip_levels: 1,
                        array_layers: 1,
                        aspect: vk::ImageAspectFlags::DEPTH,
                    },
                ));
                Some((depth_id, msaa_depth_id))
            } else {
                None
            };

            if let Some(main_pass) = plan.passes.iter_mut().find(|p| p.name == "main_hdr_pbr") {
                if let Some(att) = main_pass
                    .color_attachments
                    .iter_mut()
                    .find(|a| a.canvas == hdr_color_id)
                {
                    att.canvas = hdr_msaa_id;
                    if sky_pass_in_plan {
                        att.store_op = StoreOp::Store;
                        att.resolve_target = None;
                    } else {
                        att.store_op = StoreOp::DontCare;
                        att.resolve_target = Some(hdr_color_id);
                    }
                }
                if sky_pass_in_plan {
                    main_pass.accesses.retain(|b| b.canvas != hdr_color_id);
                }
                if !main_pass.accesses.iter().any(|b| b.canvas == hdr_msaa_id) {
                    main_pass.accesses.push(PassResourceBinding::new(
                        hdr_msaa_id,
                        PassResourceAccess::ColorAttachmentWrite,
                    ));
                }
                if let Some((orig_depth_id, msaa_depth_id)) = hdr_msaa_depth_id {
                    if let Some(ds) = &mut main_pass.depth_stencil_attachment
                        && ds.canvas == orig_depth_id
                    {
                        ds.canvas = msaa_depth_id;
                    }
                    for binding in &mut main_pass.accesses {
                        if binding.canvas == orig_depth_id {
                            binding.canvas = msaa_depth_id;
                        }
                    }
                }
            }

            if sky_pass_in_plan
                && let Some(sky_pass) = plan.passes.iter_mut().find(|p| p.name == "sky_atmosphere")
            {
                if let Some(att) = sky_pass
                    .color_attachments
                    .iter_mut()
                    .find(|a| a.canvas == hdr_color_id)
                {
                    att.canvas = hdr_msaa_id;
                    att.load_op = LoadOp::Load;
                    att.store_op = StoreOp::DontCare;
                    att.resolve_target = Some(hdr_color_id);
                }
                if !sky_pass.accesses.iter().any(|b| b.canvas == hdr_msaa_id) {
                    sky_pass.accesses.push(PassResourceBinding::new(
                        hdr_msaa_id,
                        PassResourceAccess::ColorAttachmentWrite,
                    ));
                }
                if let Some((orig_depth_id, msaa_depth_id)) = hdr_msaa_depth_id {
                    if let Some(ds) = &mut sky_pass.depth_stencil_attachment
                        && ds.canvas == orig_depth_id
                    {
                        ds.canvas = msaa_depth_id;
                    }
                    for binding in &mut sky_pass.accesses {
                        if binding.canvas == orig_depth_id {
                            binding.canvas = msaa_depth_id;
                        }
                    }
                }
            }

            if let Some((orig_depth_id, _)) = hdr_msaa_depth_id {
                let orig_depth_written_elsewhere = plan.passes.iter().any(|p| {
                    p.name != "main_hdr_pbr"
                        && p.name != "sky_atmosphere"
                        && p.accesses
                            .iter()
                            .any(|b| b.canvas == orig_depth_id && b.access.is_write())
                });
                if !orig_depth_written_elsewhere {
                    for pass in &mut plan.passes {
                        if pass.name == "main_hdr_pbr" || pass.name == "sky_atmosphere" {
                            continue;
                        }
                        if pass
                            .depth_stencil_attachment
                            .as_ref()
                            .is_some_and(|ds| ds.canvas == orig_depth_id)
                        {
                            pass.depth_stencil_attachment = None;
                        }
                        pass.accesses.retain(|b| b.canvas != orig_depth_id);
                    }
                }
            }
        }

        let mut unique_bufs = BTreeSet::new();
        let mut buffer_bindings: Vec<(BindlessBufferHandle, vk::Buffer)> = Vec::new();
        for pass in &plan.passes {
            for binding in &pass.buffer_accesses {
                if unique_bufs.insert(binding.buffer)
                    && let Some(vk_buf) = self.bindless_pool.storage_buffer_vk(binding.buffer)
                {
                    buffer_bindings.push((binding.buffer, vk_buf));
                }
            }
        }

        let mut executor = self.unified_executor.take().ok_or_else(|| {
            RenderError::InvalidInput("unified render graph executor is unavailable".to_owned())
        })?;
        let exec_res = executor.execute_plan_with_buffers(
            cmd,
            &plan,
            hdr_w,
            hdr_h,
            &external_bindings,
            &buffer_bindings,
            |pass_ctx| match pass_ctx.pass_name {
                "main_hdr_pbr" => {
                    let t0 = Instant::now();
                    let (mut draw_calls, mut triangles) = self.record_main_pbr_meshes(
                        pass_ctx.cmd,
                        input,
                        pipeline_set_idx,
                        pass_ctx.viewport_extent,
                        multi_instance_mode,
                        single_main_visible,
                        main_batches,
                    );
                    if !sky_pass_in_plan {
                        let (line_dc, line_tri) = self.record_helper_lines_draw(
                            pass_ctx.cmd,
                            pipeline_set_idx,
                            line_vertex_count,
                            pass_ctx.viewport_extent,
                        );
                        draw_calls = draw_calls.saturating_add(line_dc);
                        triangles = triangles.saturating_add(line_tri);
                    }
                    Ok(PassExecutionStats {
                        draw_calls,
                        triangles,
                        cpu_record_time_us: t0.elapsed().as_micros() as u64,
                    })
                }
                "sky_atmosphere" => {
                    let t0 = Instant::now();
                    let (mut draw_calls, mut triangles) = self.record_sky_pass_draw(
                        pass_ctx.cmd,
                        input,
                        samples,
                        pass_ctx.viewport_extent,
                    );
                    let (line_dc, line_tri) = self.record_helper_lines_draw(
                        pass_ctx.cmd,
                        pipeline_set_idx,
                        line_vertex_count,
                        pass_ctx.viewport_extent,
                    );
                    draw_calls = draw_calls.saturating_add(line_dc);
                    triangles = triangles.saturating_add(line_tri);
                    Ok(PassExecutionStats {
                        draw_calls,
                        triangles,
                        cpu_record_time_us: t0.elapsed().as_micros() as u64,
                    })
                }
                _ => Ok(PassExecutionStats::default()),
            },
        );
        let hdr_final_state = executor.last_canvas_final_state(hdr_color_id);
        self.unified_executor = Some(executor);
        let mut snapshot = exec_res?;

        if hdr_final_state != Some(ResourceState::FragmentShaderRead) {
            let (old_layout, src_stage, src_access) = hdr_final_state
                .unwrap_or(ResourceState::ColorAttachmentWrite)
                .to_vk_sync();
            transition_color_image_layout(
                &self.ctx.device,
                cmd,
                hdr_resolved_image,
                old_layout,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                src_stage,
                src_access,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        }

        if self.bloom_active_this_frame {
            self.record_bloom_passes(cmd);
        }

        if need_shadow_pass {
            for pass in &mut snapshot.passes {
                if let Some(order) = pass.execution_order {
                    pass.execution_order = Some(order.saturating_add(1));
                }
            }
            snapshot.passes.insert(
                0,
                RenderPassDiagnostics {
                    name: "shadow_depth".to_owned(),
                    execution_order: Some(0),
                    status: RenderPassStatus::Executed,
                    reads: Vec::new(),
                    writes: vec!["shadow_depth".to_owned()],
                    draw_calls: shadow_draw_calls,
                    triangles: shadow_triangles,
                    cpu_record_time_us: shadow_cpu_us,
                },
            );
            snapshot.executed_pass_count = snapshot.executed_pass_count.saturating_add(1);
            snapshot.draw_calls = snapshot.draw_calls.saturating_add(shadow_draw_calls);
            snapshot.triangles = snapshot.triangles.saturating_add(shadow_triangles);
        } else {
            snapshot.passes.insert(
                0,
                RenderPassDiagnostics {
                    name: "shadow_depth".to_owned(),
                    execution_order: None,
                    status: RenderPassStatus::Culled,
                    reads: Vec::new(),
                    writes: vec!["shadow_depth".to_owned()],
                    draw_calls: 0,
                    triangles: 0,
                    cpu_record_time_us: 0,
                },
            );
            snapshot.culled_pass_count = snapshot.culled_pass_count.saturating_add(1);
        }

        snapshot.shadow_resolution = self.shadow_active_resolution;
        snapshot.vram_bytes = self.vram_bytes();
        snapshot.hdr_extent = Some((hdr_w, hdr_h));
        snapshot.target_extent = Some((input.target_width, input.target_height));
        snapshot.msaa_samples = self.effective_msaa_samples();
        snapshot.culling = culling;
        snapshot.cpu_record_time_us = frame_start.elapsed().as_micros() as u64;
        self.last_diagnostics = snapshot;
        Ok(())
    }

    fn sync_unified_strategy(
        &mut self,
        input: &RenderPassInput,
        safe_clear_color: [f32; 4],
        hdr_w: u32,
        hdr_h: u32,
    ) -> RenderResult<()> {
        self.unified_strategy.set_quality_tier(input.quality_tier);
        self.unified_strategy
            .set_shadows_enabled(input.shadows_enabled);
        self.unified_strategy.set_debug_mode(input.debug_mode);
        self.unified_strategy.set_gtao_config(self.gtao_config)?;
        self.unified_strategy
            .set_height_fog_config(self.height_fog_config)?;
        self.unified_strategy
            .set_anti_aliasing_config(self.anti_aliasing_config)?;
        self.unified_strategy
            .set_transparent_refraction_enabled(self.transparent_refraction_enabled);
        self.unified_strategy
            .set_motion_vectors_enabled(self.motion_vectors_enabled);
        self.unified_strategy
            .set_csm_config(self.csm_config.clone())?;
        self.unified_strategy.set_light_buffer(self.light_buffer);
        self.unified_strategy
            .set_gi_probe_bindings(self.gi_probe_bindings);
        self.unified_strategy
            .set_sky_atmosphere(self.sky_config.clone())?;
        self.unified_strategy
            .set_bloom_config(self.bloom_config.clone())?;
        self.unified_strategy.set_clear_color(safe_clear_color);
        self.unified_strategy.on_resize(hdr_w, hdr_h);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_main_pbr_meshes(
        &mut self,
        cmd: vk::CommandBuffer,
        input: &RenderPassInput,
        pipeline_set_idx: usize,
        extent: (u32, u32),
        multi_instance_mode: bool,
        single_main_visible: bool,
        main_batches: &[InstanceBatch],
    ) -> (u32, u64) {
        let (viewport, render_area) = build_main_viewport_and_scissor(extent.0, extent.1);
        let mut draw_calls = 0_u32;
        let mut triangles = 0_u64;
        unsafe {
            let pipelines = &self.pbr_pipelines[pipeline_set_idx];
            self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.ctx.device.cmd_set_scissor(cmd, 0, &[render_area]);

            let base_front = map_front_face(input.front_face);
            let primary_mode_id = match input.debug_mode {
                DebugShadingMode::SolidWithWireframe => DebugShadingMode::SolidLit.shader_mode_id(),
                other => other.shader_mode_id(),
            };

            if multi_instance_mode {
                if !main_batches.is_empty()
                    && let Some(inst_buf) = &self.main_instance_buffer
                {
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pbr_pipeline_layout,
                        0,
                        &[self.frame_set],
                        &[],
                    );
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pbr_pipeline_layout,
                        2,
                        &[self.bindless_pool.descriptor_set()],
                        &[],
                    );
                    self.ctx.device.cmd_set_front_face(cmd, base_front);

                    for batch in main_batches {
                        let Some(entry) = self.mesh_pool.get(&batch.mesh_id) else {
                            continue;
                        };
                        let Some(mat_table) = &entry.material_table else {
                            continue;
                        };
                        let mesh = &entry.gpu_mesh;
                        let vbo = mesh.active_vbo();
                        if let Some(skin_vbo) = mesh.skin_vbo() {
                            self.ctx.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[vbo, skin_vbo, inst_buf.buffer],
                                &[0, 0, 0],
                            );
                        } else {
                            self.ctx.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[vbo, inst_buf.buffer],
                                &[0, 0],
                            );
                        }
                        self.ctx.device.cmd_bind_index_buffer(
                            cmd,
                            mesh.ibo(),
                            0,
                            vk::IndexType::UINT32,
                        );
                        let order = mesh.submesh_draw_order(
                            input.camera.position,
                            &mut self.submesh_order_scratch,
                        );
                        let (dc1, tri1) = draw_submeshes(
                            &self.ctx.device,
                            self.pbr_pipeline_layout,
                            cmd,
                            mesh,
                            mat_table,
                            pipelines,
                            order,
                            input.debug_mode,
                            primary_mode_id,
                            input.cull_mode,
                            batch.first_instance,
                            batch.instance_count,
                        );
                        draw_calls = draw_calls.saturating_add(dc1);
                        triangles = triangles.saturating_add(tri1);

                        if input.debug_mode == DebugShadingMode::SolidWithWireframe {
                            let (dc2, tri2) = draw_submeshes(
                                &self.ctx.device,
                                self.pbr_pipeline_layout,
                                cmd,
                                mesh,
                                mat_table,
                                pipelines,
                                order,
                                DebugShadingMode::Wireframe,
                                DebugShadingMode::Wireframe.shader_mode_id(),
                                CullMode::None,
                                batch.first_instance,
                                batch.instance_count,
                            );
                            draw_calls = draw_calls.saturating_add(dc2);
                            triangles = triangles.saturating_add(tri2);
                        }
                    }
                }
            } else if single_main_visible
                && let (Some(mesh), Some(mat_table)) = (&self.mesh, &self.material_table)
            {
                let vbo = mesh.active_vbo();
                if let Some(skin_vbo) = mesh.skin_vbo() {
                    self.ctx.device.cmd_bind_vertex_buffers(
                        cmd,
                        0,
                        &[vbo, skin_vbo, self.identity_instance_buffer.buffer],
                        &[0, 0, 0],
                    );
                } else {
                    self.ctx.device.cmd_bind_vertex_buffers(
                        cmd,
                        0,
                        &[vbo, self.identity_instance_buffer.buffer],
                        &[0, 0],
                    );
                }
                self.ctx
                    .device
                    .cmd_bind_index_buffer(cmd, mesh.ibo(), 0, vk::IndexType::UINT32);
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pbr_pipeline_layout,
                    0,
                    &[self.frame_set],
                    &[],
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pbr_pipeline_layout,
                    2,
                    &[self.bindless_pool.descriptor_set()],
                    &[],
                );

                let order =
                    mesh.submesh_draw_order(input.camera.position, &mut self.submesh_order_scratch);
                self.ctx.device.cmd_set_front_face(cmd, base_front);

                let (dc1, tri1) = draw_submeshes(
                    &self.ctx.device,
                    self.pbr_pipeline_layout,
                    cmd,
                    mesh,
                    mat_table,
                    pipelines,
                    order,
                    input.debug_mode,
                    primary_mode_id,
                    input.cull_mode,
                    0,
                    1,
                );
                draw_calls = draw_calls.saturating_add(dc1);
                triangles = triangles.saturating_add(tri1);

                if input.debug_mode == DebugShadingMode::SolidWithWireframe {
                    let (dc2, tri2) = draw_submeshes(
                        &self.ctx.device,
                        self.pbr_pipeline_layout,
                        cmd,
                        mesh,
                        mat_table,
                        pipelines,
                        order,
                        DebugShadingMode::Wireframe,
                        DebugShadingMode::Wireframe.shader_mode_id(),
                        CullMode::None,
                        0,
                        1,
                    );
                    draw_calls = draw_calls.saturating_add(dc2);
                    triangles = triangles.saturating_add(tri2);
                }
            }
        }
        (draw_calls, triangles)
    }

    fn record_sky_pass_draw(
        &self,
        cmd: vk::CommandBuffer,
        input: &RenderPassInput,
        samples: vk::SampleCountFlags,
        extent: (u32, u32),
    ) -> (u32, u64) {
        if input.debug_mode == DebugShadingMode::SolidLit
            && let Some(sky_cfg) = &self.sky_config
            && let Some((_, sky_pipe)) = self.sky_pipelines.iter().find(|(s, _)| *s == samples)
            && let Ok(sky_pc_bytes) =
                build_sky_push_constants_bytes(sky_cfg, &input.camera, extent.0, extent.1)
        {
            let (sky_viewport, scissor) = build_standard_viewport_and_scissor(extent.0, extent.1);
            unsafe {
                self.ctx.device.cmd_set_viewport(cmd, 0, &[sky_viewport]);
                self.ctx.device.cmd_set_scissor(cmd, 0, &[scissor]);
                self.ctx
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *sky_pipe);
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.sky_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &sky_pc_bytes,
                );
                self.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
            }
            return (1, 1);
        }
        (0, 0)
    }

    fn record_helper_lines_draw(
        &self,
        cmd: vk::CommandBuffer,
        pipeline_set_idx: usize,
        line_vertex_count: u32,
        extent: (u32, u32),
    ) -> (u32, u64) {
        if line_vertex_count > 0
            && let Some(line_vbo) = &self.line_vbo
        {
            let (viewport, scissor) = build_main_viewport_and_scissor(extent.0, extent.1);
            let pipelines = &self.pbr_pipelines[pipeline_set_idx];
            unsafe {
                self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
                self.ctx.device.cmd_set_scissor(cmd, 0, &[scissor]);
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipelines.line_overlay,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.line_pipeline_layout,
                    0,
                    &[self.frame_set],
                    &[],
                );
                self.ctx
                    .device
                    .cmd_bind_vertex_buffers(cmd, 0, &[line_vbo.buffer], &[0]);
                self.ctx.device.cmd_draw(cmd, line_vertex_count, 1, 0, 0);
            }
            return (1, 0);
        }
        (0, 0)
    }

    fn record_shadow_pass_body(
        &mut self,
        cmd: vk::CommandBuffer,
        shadow_active: bool,
        multi_instance_mode: bool,
        single_shadow_visible: bool,
        shadow_batches: &[InstanceBatch],
    ) -> (u32, u64) {
        let res = self.shadow_target.resolution;
        let clear_depth = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        };
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.shadow_target.depth.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_depth);
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: res,
                height: res,
            },
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .depth_attachment(&depth_attachment);

        let mut draw_calls = 0_u32;
        let mut triangles = 0_u64;
        unsafe {
            self.ctx.device.cmd_begin_rendering(cmd, &rendering_info);
            let has_shadow_draws = shadow_active
                && ((multi_instance_mode
                    && !shadow_batches.is_empty()
                    && self.shadow_instance_buffer.is_some())
                    || (!multi_instance_mode && single_shadow_visible && self.mesh.is_some()));

            if has_shadow_draws {
                let fallback_tiles = [CsmAtlasTile {
                    cascade_index: 0,
                    pixel_viewport: [0, 0, res, res],
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    ndc_transform: [1.0, 1.0, 0.0, 0.0],
                }];
                let tiles: &[CsmAtlasTile] = if self.csm_atlas_tiles_this_frame.is_empty() {
                    &fallback_tiles
                } else {
                    &self.csm_atlas_tiles_this_frame
                };
                let mut bound_shadow_pipeline = vk::Pipeline::null();

                for tile in tiles {
                    let cascade_idx = (tile.cascade_index as usize).min(3);
                    let [vx, vy, vw, vh] = tile.pixel_viewport;
                    let clamped_x = vx.min(res.saturating_sub(1));
                    let clamped_y = vy.min(res.saturating_sub(1));
                    let clamped_w = vw.max(1).min(res.saturating_sub(clamped_x)).max(1);
                    let clamped_h = vh.max(1).min(res.saturating_sub(clamped_y)).max(1);
                    let viewport = vk::Viewport {
                        x: clamped_x as f32,
                        y: clamped_y as f32,
                        width: clamped_w as f32,
                        height: clamped_h as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    };
                    let scissor = vk::Rect2D {
                        offset: vk::Offset2D {
                            x: clamped_x as i32,
                            y: clamped_y as i32,
                        },
                        extent: vk::Extent2D {
                            width: clamped_w,
                            height: clamped_h,
                        },
                    };
                    self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
                    self.ctx.device.cmd_set_scissor(cmd, 0, &[scissor]);
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.shadow_pipeline_layout,
                        0,
                        &[self.csm_shadow_sets[cascade_idx]],
                        &[],
                    );

                    if multi_instance_mode {
                        if let Some(inst_buf) = &self.shadow_instance_buffer {
                            for batch in shadow_batches {
                                let Some(entry) = self.mesh_pool.get(&batch.mesh_id) else {
                                    continue;
                                };
                                let mesh = &entry.gpu_mesh;
                                let vbo = mesh.active_vbo();
                                let target_pipe = if let Some(skin_vbo) = mesh.skin_vbo() {
                                    self.ctx.device.cmd_bind_vertex_buffers(
                                        cmd,
                                        0,
                                        &[vbo, skin_vbo, inst_buf.buffer],
                                        &[0, 0, 0],
                                    );
                                    self.shadow_skinned_pipeline
                                } else {
                                    self.ctx.device.cmd_bind_vertex_buffers(
                                        cmd,
                                        0,
                                        &[vbo, inst_buf.buffer],
                                        &[0, 0],
                                    );
                                    self.shadow_pipeline
                                };
                                if target_pipe != bound_shadow_pipeline {
                                    self.ctx.device.cmd_bind_pipeline(
                                        cmd,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        target_pipe,
                                    );
                                    bound_shadow_pipeline = target_pipe;
                                }
                                self.ctx.device.cmd_bind_index_buffer(
                                    cmd,
                                    mesh.ibo(),
                                    0,
                                    vk::IndexType::UINT32,
                                );
                                for sub in mesh.submeshes() {
                                    if sub.index_count == 0 {
                                        continue;
                                    }
                                    let mat = mesh
                                        .materials()
                                        .get(sub.material_index)
                                        .copied()
                                        .unwrap_or_default();
                                    if matches!(mat.alpha_mode, AlphaMode::Blend) {
                                        continue;
                                    }
                                    self.ctx.device.cmd_draw_indexed(
                                        cmd,
                                        sub.index_count,
                                        batch.instance_count,
                                        sub.index_offset,
                                        0,
                                        batch.first_instance,
                                    );
                                    draw_calls = draw_calls.saturating_add(1);
                                    triangles = triangles.saturating_add(
                                        u64::from(sub.index_count / 3)
                                            .saturating_mul(u64::from(batch.instance_count)),
                                    );
                                }
                            }
                        }
                    } else if let Some(mesh) = &self.mesh {
                        let vbo = mesh.active_vbo();
                        let target_pipe = if let Some(skin_vbo) = mesh.skin_vbo() {
                            self.ctx.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[vbo, skin_vbo, self.identity_instance_buffer.buffer],
                                &[0, 0, 0],
                            );
                            self.shadow_skinned_pipeline
                        } else {
                            self.ctx.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[vbo, self.identity_instance_buffer.buffer],
                                &[0, 0],
                            );
                            self.shadow_pipeline
                        };
                        if target_pipe != bound_shadow_pipeline {
                            self.ctx.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                target_pipe,
                            );
                            bound_shadow_pipeline = target_pipe;
                        }
                        self.ctx.device.cmd_bind_index_buffer(
                            cmd,
                            mesh.ibo(),
                            0,
                            vk::IndexType::UINT32,
                        );

                        for sub in mesh.submeshes() {
                            if sub.index_count == 0 {
                                continue;
                            }
                            let mat = mesh
                                .materials()
                                .get(sub.material_index)
                                .copied()
                                .unwrap_or_default();
                            if matches!(mat.alpha_mode, AlphaMode::Blend) {
                                continue;
                            }
                            self.ctx.device.cmd_draw_indexed(
                                cmd,
                                sub.index_count,
                                1,
                                sub.index_offset,
                                0,
                                0,
                            );
                            draw_calls = draw_calls.saturating_add(1);
                            triangles = triangles.saturating_add(u64::from(sub.index_count / 3));
                        }
                    }
                }
            }
            self.ctx.device.cmd_end_rendering(cmd);
        }

        self.shadow_target.initialized = true;
        (draw_calls, triangles)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_main_pbr_pass_body(
        &mut self,
        cmd: vk::CommandBuffer,
        input: &RenderPassInput,
        pipeline_set_idx: usize,
        line_vertex_count: u32,
        safe_clear_color: [f32; 4],
        multi_instance_mode: bool,
        single_main_visible: bool,
        main_batches: &[InstanceBatch],
    ) -> RenderResult<(u32, u64)> {
        let targets = self.hdr_targets.as_ref().ok_or_else(|| {
            RenderError::InvalidInput("HDR render targets failed to initialize".to_owned())
        })?;

        let clear_color = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: safe_clear_color,
            },
        };
        let clear_depth = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: 0,
            },
        };

        let color_attachment = if let Some(msaa) = &targets.msaa_color {
            vk::RenderingAttachmentInfo::default()
                .image_view(msaa.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                .resolve_image_view(targets.resolved_color.view)
                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(clear_color)
        } else {
            vk::RenderingAttachmentInfo::default()
                .image_view(targets.resolved_color.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_color)
        };

        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(targets.depth.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(clear_depth);

        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: targets.width,
                height: targets.height,
            },
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_attachment))
            .depth_attachment(&depth_attachment);

        let mut draw_calls = 0_u32;
        let mut triangles = 0_u64;
        unsafe {
            let pipelines = &self.pbr_pipelines[pipeline_set_idx];
            self.ctx.device.cmd_begin_rendering(cmd, &rendering_info);

            let viewport = vk::Viewport {
                x: 0.0,
                y: targets.height as f32,
                width: targets.width as f32,
                height: -(targets.height as f32),
                min_depth: 0.0,
                max_depth: 1.0,
            };
            self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.ctx.device.cmd_set_scissor(cmd, 0, &[render_area]);

            let base_front = map_front_face(input.front_face);
            let primary_mode_id = match input.debug_mode {
                DebugShadingMode::SolidWithWireframe => DebugShadingMode::SolidLit.shader_mode_id(),
                other => other.shader_mode_id(),
            };

            if multi_instance_mode {
                if !main_batches.is_empty()
                    && let Some(inst_buf) = &self.main_instance_buffer
                {
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pbr_pipeline_layout,
                        0,
                        &[self.frame_set],
                        &[],
                    );
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pbr_pipeline_layout,
                        2,
                        &[self.bindless_pool.descriptor_set()],
                        &[],
                    );
                    self.ctx.device.cmd_set_front_face(cmd, base_front);

                    for batch in main_batches {
                        let Some(entry) = self.mesh_pool.get(&batch.mesh_id) else {
                            continue;
                        };
                        let Some(mat_table) = &entry.material_table else {
                            continue;
                        };
                        let mesh = &entry.gpu_mesh;
                        let vbo = mesh.active_vbo();
                        if let Some(skin_vbo) = mesh.skin_vbo() {
                            self.ctx.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[vbo, skin_vbo, inst_buf.buffer],
                                &[0, 0, 0],
                            );
                        } else {
                            self.ctx.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[vbo, inst_buf.buffer],
                                &[0, 0],
                            );
                        }
                        self.ctx.device.cmd_bind_index_buffer(
                            cmd,
                            mesh.ibo(),
                            0,
                            vk::IndexType::UINT32,
                        );
                        let order = mesh.submesh_draw_order(
                            input.camera.position,
                            &mut self.submesh_order_scratch,
                        );
                        let (dc1, tri1) = draw_submeshes(
                            &self.ctx.device,
                            self.pbr_pipeline_layout,
                            cmd,
                            mesh,
                            mat_table,
                            pipelines,
                            order,
                            input.debug_mode,
                            primary_mode_id,
                            input.cull_mode,
                            batch.first_instance,
                            batch.instance_count,
                        );
                        draw_calls = draw_calls.saturating_add(dc1);
                        triangles = triangles.saturating_add(tri1);

                        if input.debug_mode == DebugShadingMode::SolidWithWireframe {
                            let (dc2, tri2) = draw_submeshes(
                                &self.ctx.device,
                                self.pbr_pipeline_layout,
                                cmd,
                                mesh,
                                mat_table,
                                pipelines,
                                order,
                                DebugShadingMode::Wireframe,
                                DebugShadingMode::Wireframe.shader_mode_id(),
                                CullMode::None,
                                batch.first_instance,
                                batch.instance_count,
                            );
                            draw_calls = draw_calls.saturating_add(dc2);
                            triangles = triangles.saturating_add(tri2);
                        }
                    }
                }
            } else if single_main_visible
                && let (Some(mesh), Some(mat_table)) = (&self.mesh, &self.material_table)
            {
                let vbo = mesh.active_vbo();
                if let Some(skin_vbo) = mesh.skin_vbo() {
                    self.ctx.device.cmd_bind_vertex_buffers(
                        cmd,
                        0,
                        &[vbo, skin_vbo, self.identity_instance_buffer.buffer],
                        &[0, 0, 0],
                    );
                } else {
                    self.ctx.device.cmd_bind_vertex_buffers(
                        cmd,
                        0,
                        &[vbo, self.identity_instance_buffer.buffer],
                        &[0, 0],
                    );
                }
                self.ctx
                    .device
                    .cmd_bind_index_buffer(cmd, mesh.ibo(), 0, vk::IndexType::UINT32);
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pbr_pipeline_layout,
                    0,
                    &[self.frame_set],
                    &[],
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pbr_pipeline_layout,
                    2,
                    &[self.bindless_pool.descriptor_set()],
                    &[],
                );

                let order =
                    mesh.submesh_draw_order(input.camera.position, &mut self.submesh_order_scratch);
                self.ctx.device.cmd_set_front_face(cmd, base_front);

                let (dc1, tri1) = draw_submeshes(
                    &self.ctx.device,
                    self.pbr_pipeline_layout,
                    cmd,
                    mesh,
                    mat_table,
                    pipelines,
                    order,
                    input.debug_mode,
                    primary_mode_id,
                    input.cull_mode,
                    0,
                    1,
                );
                draw_calls = draw_calls.saturating_add(dc1);
                triangles = triangles.saturating_add(tri1);

                if input.debug_mode == DebugShadingMode::SolidWithWireframe {
                    let (dc2, tri2) = draw_submeshes(
                        &self.ctx.device,
                        self.pbr_pipeline_layout,
                        cmd,
                        mesh,
                        mat_table,
                        pipelines,
                        order,
                        DebugShadingMode::Wireframe,
                        DebugShadingMode::Wireframe.shader_mode_id(),
                        CullMode::None,
                        0,
                        1,
                    );
                    draw_calls = draw_calls.saturating_add(dc2);
                    triangles = triangles.saturating_add(tri2);
                }
            }

            if input.debug_mode == DebugShadingMode::SolidLit
                && let Some(sky_cfg) = &self.sky_config
                && let Some((_, sky_pipe)) = self
                    .sky_pipelines
                    .iter()
                    .find(|(s, _)| *s == targets.samples)
                && let Ok(sky_pc_bytes) = build_sky_push_constants_bytes(
                    sky_cfg,
                    &input.camera,
                    targets.width,
                    targets.height,
                )
            {
                let sky_viewport = vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: targets.width as f32,
                    height: targets.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                self.ctx.device.cmd_set_viewport(cmd, 0, &[sky_viewport]);
                self.ctx
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *sky_pipe);
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.sky_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &sky_pc_bytes,
                );
                self.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
                draw_calls = draw_calls.saturating_add(1);
                triangles = triangles.saturating_add(1);

                self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            }

            if line_vertex_count > 0
                && let Some(line_vbo) = &self.line_vbo
            {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipelines.line_overlay,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.line_pipeline_layout,
                    0,
                    &[self.frame_set],
                    &[],
                );
                self.ctx
                    .device
                    .cmd_bind_vertex_buffers(cmd, 0, &[line_vbo.buffer], &[0]);
                self.ctx.device.cmd_draw(cmd, line_vertex_count, 1, 0, 0);
                draw_calls = draw_calls.saturating_add(1);
            }

            self.ctx.device.cmd_end_rendering(cmd);
        }

        Ok((draw_calls, triangles))
    }

    fn ensure_helper_lines(&mut self, input: &RenderPassInput) -> RenderResult<u32> {
        let bounds = if !self.scene_instances.is_empty() {
            self.scene_bvh.root_bounds()
        } else {
            self.mesh.as_ref().and_then(GpuMesh::bounds)
        };
        let key = HelperLinesKey::from_input(input, bounds);
        if self.helper_lines_key == Some(key) {
            return Ok(self.helper_line_vertex_count);
        }

        self.helper_lines_scratch.clear();
        if input.show_ground_grid {
            let cfg = GroundGridConfig {
                up_axis: input.up_axis,
                elevation: input.ground_elevation,
                ..GroundGridConfig::default()
            };
            append_ground_grid(&mut self.helper_lines_scratch, &cfg);
        }
        if input.show_aabb_bounds
            && let Some(aabb) = bounds
        {
            append_aabb_wireframe(&mut self.helper_lines_scratch, aabb, [1.0, 0.82, 0.12, 1.0]);
        }

        let vertex_count = u32::try_from(self.helper_lines_scratch.len()).map_err(|_| {
            RenderError::InvalidInput("helper line vertex count exceeds u32::MAX".to_owned())
        })?;
        if vertex_count > 0 {
            let needed =
                std::mem::size_of_val(self.helper_lines_scratch.as_slice()) as vk::DeviceSize;
            let needs_alloc = self.line_vbo.as_ref().is_none_or(|b| b.size < needed);
            if needs_alloc {
                let buf = GpuBuffer::new(
                    &self.ctx,
                    needed.max(1024),
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?;
                if let Some(old) = self.line_vbo.replace(buf) {
                    self.retire_or_destroy(RetiredGpuResource::Buffer(old));
                }
            }
            let bytes: &[u8] = bytemuck::cast_slice(&self.helper_lines_scratch);
            if let Some(line_vbo) = self.line_vbo.as_ref() {
                line_vbo.write_bytes(&self.ctx.device, bytes)?;
            }
            self.helper_lines_upload_count = self.helper_lines_upload_count.saturating_add(1);
        }

        self.helper_lines_key = Some(key);
        self.helper_line_vertex_count = vertex_count;
        Ok(vertex_count)
    }

    fn ensure_shadow_target(&mut self, resolution: u32) -> RenderResult<()> {
        if self.shadow_target.resolution == resolution {
            return Ok(());
        }
        let mut new_target = ShadowTarget::create(&self.ctx, resolution)?;
        core::mem::swap(&mut self.shadow_target, &mut new_target);
        self.retire_or_destroy(RetiredGpuResource::ShadowTarget(new_target));

        let shadow_info = vk::DescriptorImageInfo::default()
            .sampler(self.shadow_sampler)
            .image_view(self.shadow_target.depth.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.frame_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&shadow_info));
        unsafe { self.ctx.device.update_descriptor_sets(&[write], &[]) };
        Ok(())
    }

    fn refresh_matcap_binding(&mut self, texture_id: Option<u32>) {
        self.bound_matcap_id = texture_id;
        let (view, sampler) = self.textures.resolve_matcap(texture_id);
        let info = vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.frame_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&info));
        unsafe { self.ctx.device.update_descriptor_sets(&[write], &[]) };
    }

    fn ensure_hdr_targets(
        &mut self,
        width: u32,
        height: u32,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<()> {
        let needs_rebuild = match &self.hdr_targets {
            Some(t) => t.width != width || t.height != height || t.samples != samples,
            None => true,
        };
        if !needs_rebuild {
            return Ok(());
        }

        let new_targets = HdrTargets::create(&self.ctx, width, height, samples)?;
        let resolved_view = new_targets.resolved_color.view;
        if let Some(old) = self.hdr_targets.replace(new_targets) {
            self.retire_or_destroy(RetiredGpuResource::HdrTargets(old));
        }

        let img_info = vk::DescriptorImageInfo::default()
            .sampler(self.hdr_sampler)
            .image_view(resolved_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.tonemap_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_info));
        unsafe { self.ctx.device.update_descriptor_sets(&[write], &[]) };
        Ok(())
    }

    fn ensure_sky_pipeline(&mut self, samples: vk::SampleCountFlags) -> RenderResult<vk::Pipeline> {
        if let Some((_, pipe)) = self.sky_pipelines.iter().find(|(s, _)| *s == samples) {
            return Ok(*pipe);
        }
        let pipe = build_sky_pipeline(
            &self.ctx.device,
            self.pipeline_cache.vk_pipeline_cache(),
            self.sky_pipeline_layout,
            self.sky_vert_module,
            self.sky_frag_module,
            samples,
        )?;
        self.sky_pipelines.push((samples, pipe));
        Ok(pipe)
    }

    fn ensure_host_bloom_composite_pipeline(
        &mut self,
        color_format: vk::Format,
        depth_format: vk::Format,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<vk::Pipeline> {
        let key = (color_format, depth_format, samples);
        if let Some((_, pipe)) = self
            .bloom_composite_pipelines
            .iter()
            .find(|(k, _)| *k == key)
        {
            return Ok(*pipe);
        }
        let pipe = build_tonemap_pipeline(
            &self.ctx.device,
            self.pipeline_cache.vk_pipeline_cache(),
            self.bloom_dual_pipeline_layout,
            self.bloom_vert_module,
            self.bloom_composite_frag_module,
            color_format,
            depth_format,
            samples,
        )?;
        self.bloom_composite_pipelines.push((key, pipe));
        Ok(pipe)
    }

    fn ensure_bloom_targets(
        &mut self,
        hdr_w: u32,
        hdr_h: u32,
        mip_levels: u32,
    ) -> RenderResult<()> {
        let hdr_view = self
            .hdr_targets
            .as_ref()
            .ok_or_else(|| {
                RenderError::InvalidInput("HDR targets must exist before Bloom".to_owned())
            })?
            .resolved_color
            .view;
        let needs_rebuild = match &self.bloom_targets {
            Some(bt) => {
                bt.hdr_width != hdr_w || bt.hdr_height != hdr_h || bt.mip_levels != mip_levels
            }
            None => true,
        };
        if !needs_rebuild {
            if let Some(bt) = &self.bloom_targets {
                let hdr_info = vk::DescriptorImageInfo::default()
                    .image_view(hdr_view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(bt.extract_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(&hdr_info)),
                    vk::WriteDescriptorSet::default()
                        .dst_set(bt.composite_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(&hdr_info)),
                ];
                unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
            }
            return Ok(());
        }
        let new_bt = BloomTargets::create(
            &self.ctx,
            hdr_w,
            hdr_h,
            mip_levels,
            hdr_view,
            self.hdr_sampler,
            self.bloom_sampler_layout_1,
            self.bloom_sampler_layout_2,
        )?;
        if let Some(old) = self.bloom_targets.replace(new_bt) {
            self.retire_or_destroy(RetiredGpuResource::BloomTargets(old));
        }
        Ok(())
    }

    fn record_bloom_passes(&self, cmd: vk::CommandBuffer) {
        let Some(bt) = &self.bloom_targets else {
            return;
        };
        let level_count = bt.extents.len();
        if level_count == 0 {
            return;
        }
        let device = &self.ctx.device;

        let run_fullscreen = |target_img: vk::Image,
                              target_view: vk::ImageView,
                              w: u32,
                              h: u32,
                              pipeline: vk::Pipeline,
                              layout: vk::PipelineLayout,
                              set: vk::DescriptorSet,
                              pc: [f32; 4]| {
            transition_color_image_layout(
                device,
                cmd,
                target_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            let color_att = vk::RenderingAttachmentInfo::default()
                .image_view(target_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE);
            let render_area = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            };
            let info = vk::RenderingInfo::default()
                .render_area(render_area)
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color_att));
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: w as f32,
                height: h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            unsafe {
                device.cmd_begin_rendering(cmd, &info);
                device.cmd_set_viewport(cmd, 0, &[viewport]);
                device.cmd_set_scissor(cmd, 0, &[render_area]);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[set],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                device.cmd_draw(cmd, 3, 1, 0, 0);
                device.cmd_end_rendering(cmd);
            }
            transition_color_image_layout(
                device,
                cmd,
                target_img,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
        };

        let (w0, h0) = bt.extents[0];
        run_fullscreen(
            bt.down_mips[0].image,
            bt.down_mips[0].view,
            w0,
            h0,
            self.bloom_extract_pipeline,
            self.bloom_single_pipeline_layout,
            bt.extract_set,
            [
                self.bloom_config.bloom_threshold,
                self.bloom_config.bloom_knee,
                1.0 / (bt.hdr_width.max(1) as f32),
                1.0 / (bt.hdr_height.max(1) as f32),
            ],
        );

        for i in 1..level_count {
            let (pw, ph) = bt.extents[i - 1];
            let (w, h) = bt.extents[i];
            run_fullscreen(
                bt.down_mips[i].image,
                bt.down_mips[i].view,
                w,
                h,
                self.bloom_downsample_pipeline,
                self.bloom_single_pipeline_layout,
                bt.down_sets[i - 1],
                [1.0 / (pw.max(1) as f32), 1.0 / (ph.max(1) as f32), 0.0, 0.0],
            );
        }

        let up_count = bt.up_mips.len();
        for i in (0..up_count).rev() {
            let (lw, lh) = bt.extents[i + 1];
            let (w, h) = bt.extents[i];
            run_fullscreen(
                bt.up_mips[i].image,
                bt.up_mips[i].view,
                w,
                h,
                self.bloom_upsample_pipeline,
                self.bloom_dual_pipeline_layout,
                bt.up_sets[i],
                [1.0 / (lw.max(1) as f32), 1.0 / (lh.max(1) as f32), 1.0, 0.5],
            );
        }
    }

    fn ensure_pbr_pipelines(&mut self, samples: vk::SampleCountFlags) -> RenderResult<usize> {
        if let Some(idx) = self.pbr_pipelines.iter().position(|p| p.samples == samples) {
            return Ok(idx);
        }

        let new_pipes = PbrPipelineSet::create(
            &self.ctx,
            self.pipeline_cache.vk_pipeline_cache(),
            self.pbr_pipeline_layout,
            self.line_pipeline_layout,
            self.pbr_vert_module,
            self.pbr_skinned_vert_module,
            self.pbr_frag_module,
            self.line_vert_module,
            self.line_frag_module,
            samples,
        )?;
        let idx = self.pbr_pipelines.len();
        self.pbr_pipelines.push(new_pipes);
        Ok(idx)
    }

    fn sync_scene_bvh(&mut self) {
        let mut local_bounds = BTreeMap::new();
        for (&mesh_id, entry) in &self.mesh_pool {
            if let Some(aabb) = entry.gpu_mesh.bounds().filter(Aabb::is_valid) {
                local_bounds.insert(mesh_id, aabb);
            }
        }
        let (resolved, bvh, unbounded) = build_scene_bvh(&self.scene_instances, &local_bounds);
        self.resolved_instances = resolved;
        self.unbounded_instance_slots = unbounded;
        self.scene_bvh = bvh;
        self.bvh_dirty = false;
    }

    fn sync_skin_palette_ssbo(&mut self) -> RenderResult<()> {
        let (buf, retired) = self
            .skin_palette_pool
            .upload_frame(&self.ctx, &self.skin_matrices_cpu)?;
        if let Some(old_buf) = retired {
            self.retire_or_destroy(RetiredGpuResource::Buffer(old_buf));
        }
        if buf != self.bound_skin_buffer {
            self.bound_skin_buffer = buf;
            let ssbo_info = vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(0)
                .range(vk::WHOLE_SIZE);
            let mut writes = Vec::with_capacity(5);
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.frame_set)
                    .dst_binding(5)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&ssbo_info)),
            );
            for &csm_set in &self.csm_shadow_sets {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(csm_set)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&ssbo_info)),
                );
            }
            unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        }
        self.skin_matrices_dirty = false;
        Ok(())
    }

    fn upload_main_instance_buffer(&mut self) -> RenderResult<()> {
        if self.main_gpu_instances_scratch.is_empty() {
            return Ok(());
        }
        let stride = core::mem::size_of::<GpuInstanceData>();
        let needed = (self.main_gpu_instances_scratch.len() * stride) as vk::DeviceSize;
        let needs_alloc = self
            .main_instance_buffer
            .as_ref()
            .is_none_or(|b| b.size < needed);
        if needs_alloc {
            let cap = needed.max((stride * 64) as vk::DeviceSize);
            let buf = GpuBuffer::new(
                &self.ctx,
                cap,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            if let Some(old) = self.main_instance_buffer.replace(buf) {
                self.retire_or_destroy(RetiredGpuResource::Buffer(old));
            }
        }
        if let Some(buf) = self.main_instance_buffer.as_ref() {
            let bytes: &[u8] = bytemuck::cast_slice(&self.main_gpu_instances_scratch);
            buf.write_bytes(&self.ctx.device, bytes)?;
        }
        Ok(())
    }

    fn upload_shadow_instance_buffer(&mut self) -> RenderResult<()> {
        if self.shadow_gpu_instances_scratch.is_empty() {
            return Ok(());
        }
        let stride = core::mem::size_of::<GpuInstanceData>();
        let needed = (self.shadow_gpu_instances_scratch.len() * stride) as vk::DeviceSize;
        let needs_alloc = self
            .shadow_instance_buffer
            .as_ref()
            .is_none_or(|b| b.size < needed);
        if needs_alloc {
            let cap = needed.max((stride * 64) as vk::DeviceSize);
            let buf = GpuBuffer::new(
                &self.ctx,
                cap,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            if let Some(old) = self.shadow_instance_buffer.replace(buf) {
                self.retire_or_destroy(RetiredGpuResource::Buffer(old));
            }
        }
        if let Some(buf) = self.shadow_instance_buffer.as_ref() {
            let bytes: &[u8] = bytemuck::cast_slice(&self.shadow_gpu_instances_scratch);
            buf.write_bytes(&self.ctx.device, bytes)?;
        }
        Ok(())
    }

    fn rebuild_dirty_pool_material_tables(&mut self) -> RenderResult<()> {
        let dirty_ids: Vec<MeshId> = self
            .mesh_pool
            .iter()
            .filter_map(|(&id, entry)| entry.materials_dirty.then_some(id))
            .collect();
        for mesh_id in dirty_ids {
            let new_table = {
                let Some(entry) = self.mesh_pool.get(&mesh_id) else {
                    continue;
                };
                self.build_material_table_for_materials(entry.gpu_mesh.materials())?
            };
            let old_table = if let Some(entry) = self.mesh_pool.get_mut(&mesh_id) {
                entry.materials_dirty = false;
                entry.material_table.replace(new_table)
            } else {
                None
            };
            if let Some(old) = old_table {
                self.retire_or_destroy(RetiredGpuResource::MaterialTable(old));
            }
        }
        Ok(())
    }

    fn rebuild_material_table(&mut self) -> RenderResult<()> {
        if let Some(old) = self.material_table.take() {
            self.retire_or_destroy(RetiredGpuResource::MaterialTable(old));
        }
        let Some(mesh) = &self.mesh else {
            return Ok(());
        };
        let table = self.build_material_table_for_materials(mesh.materials())?;
        self.material_table = Some(table);
        Ok(())
    }

    fn build_material_table_for_materials(
        &self,
        raw_materials: &[PbrMaterial],
    ) -> RenderResult<MaterialGpuTable> {
        let materials: Vec<PbrMaterial> = if raw_materials.is_empty() {
            vec![PbrMaterial::default()]
        } else {
            raw_materials.to_vec()
        };
        let count = materials.len();

        let min_align = self
            .ctx
            .device_properties
            .limits
            .min_uniform_buffer_offset_alignment
            .max(16) as usize;
        let mat_size = core::mem::size_of::<unbound_3d_render::PbrMaterialSlot>();
        let stride = mat_size
            .div_ceil(min_align)
            .checked_mul(min_align)
            .ok_or_else(|| RenderError::InvalidInput("material UBO stride overflow".to_owned()))?;
        let cpu_byte_len = stride.checked_mul(count).ok_or_else(|| {
            RenderError::InvalidInput("material UBO buffer size overflow".to_owned())
        })?;
        let total_bytes = cpu_byte_len as vk::DeviceSize;
        let count_u32 = u32::try_from(count)
            .map_err(|_| RenderError::InvalidInput("material count exceeds u32::MAX".to_owned()))?;
        let sampler_desc_count = count_u32.checked_mul(4).ok_or_else(|| {
            RenderError::InvalidInput("material sampler descriptor count overflow".to_owned())
        })?;

        let ubo_buffer = GpuBuffer::new(
            &self.ctx,
            total_bytes,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        let mut cpu_ubo = vec![0_u8; cpu_byte_len];

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(count_u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(sampler_desc_count),
        ];
        let pool = unsafe {
            self.ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(count_u32)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let layouts = vec![self.material_set_layout; count];
        let sets = unsafe {
            self.ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?
        };

        for (idx, mat) in materials.iter().enumerate() {
            let (bc_view, bc_sampler, has_bc) =
                self.textures.resolve_slot(mat.base_color_texture, false);
            let (nm_view, nm_sampler, has_nm) =
                self.textures.resolve_slot(mat.normal_texture, true);
            let (orm_view, orm_sampler, has_orm) =
                self.textures.resolve_slot(mat.orm_texture, false);
            let (em_view, em_sampler, has_em) =
                self.textures.resolve_slot(mat.emissive_texture, false);

            let slot = unbound_3d_render::PbrMaterialSlot::from_pbr_material(
                mat, has_bc, has_nm, has_orm, has_em,
            );
            let dst_offset = idx * stride;
            cpu_ubo[dst_offset..dst_offset + mat_size].copy_from_slice(bytemuck::bytes_of(&slot));

            let buf_info = vk::DescriptorBufferInfo::default()
                .buffer(ubo_buffer.buffer)
                .offset(dst_offset as vk::DeviceSize)
                .range(mat_size as vk::DeviceSize);
            let bc_info = vk::DescriptorImageInfo::default()
                .sampler(bc_sampler)
                .image_view(bc_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let nm_info = vk::DescriptorImageInfo::default()
                .sampler(nm_sampler)
                .image_view(nm_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let orm_info = vk::DescriptorImageInfo::default()
                .sampler(orm_sampler)
                .image_view(orm_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let em_info = vk::DescriptorImageInfo::default()
                .sampler(em_sampler)
                .image_view(em_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(std::slice::from_ref(&buf_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&bc_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&nm_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&orm_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&em_info)),
            ];
            unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        }

        ubo_buffer.write_bytes(&self.ctx.device, &cpu_ubo)?;
        Ok(MaterialGpuTable {
            pool,
            ubo_buffer,
            sets,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn write_frame_descriptor_set(
    device: &ash::Device,
    frame_set: vk::DescriptorSet,
    frame_ubo: vk::Buffer,
    frame_ubo_offset: vk::DeviceSize,
    shadow_view: vk::ImageView,
    shadow_sampler: vk::Sampler,
    matcap_view: vk::ImageView,
    matcap_sampler: vk::Sampler,
    skin_ssbo: vk::Buffer,
    csm_ubo: vk::Buffer,
    light_ubo: vk::Buffer,
    env_ubo: vk::Buffer,
) {
    let frame_buf_info = vk::DescriptorBufferInfo::default()
        .buffer(frame_ubo)
        .offset(frame_ubo_offset)
        .range(core::mem::size_of::<FrameUniform>() as vk::DeviceSize);
    let skin_buf_info = vk::DescriptorBufferInfo::default()
        .buffer(skin_ssbo)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let csm_buf_info = vk::DescriptorBufferInfo::default()
        .buffer(csm_ubo)
        .offset(0)
        .range(core::mem::size_of::<CsmShadowUniform>() as vk::DeviceSize);
    let light_buf_info = vk::DescriptorBufferInfo::default()
        .buffer(light_ubo)
        .offset(0)
        .range(core::mem::size_of::<GpuLightBuffer>() as vk::DeviceSize);
    let env_buf_info = vk::DescriptorBufferInfo::default()
        .buffer(env_ubo)
        .offset(0)
        .range(core::mem::size_of::<EnvironmentConstants>() as vk::DeviceSize);
    let shadow_img_info = vk::DescriptorImageInfo::default()
        .sampler(shadow_sampler)
        .image_view(shadow_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let matcap_img_info = vk::DescriptorImageInfo::default()
        .sampler(matcap_sampler)
        .image_view(matcap_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(std::slice::from_ref(&frame_buf_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&shadow_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&matcap_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(5)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&skin_buf_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(6)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(std::slice::from_ref(&csm_buf_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(7)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(std::slice::from_ref(&light_buf_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(8)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(std::slice::from_ref(&env_buf_info)),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

type R1PartSpirvBundle = (
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
);

fn extract_r1_part_spirv_words() -> RenderResult<R1PartSpirvBundle> {
    let out_desc = CanvasDesc {
        name: "scratch_out".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    };
    let mut plan = StrategyFramePlan::new(out_desc);
    let out_id = plan.output_canvas;
    let hdr_id = plan.add_canvas(CanvasDesc {
        name: "scratch_hdr".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let sky_part = SkyAtmospherePart::new(SkyAtmosphereConfig::noon())?;
    let sky_out = sky_part.attach(&mut plan, hdr_id, None, &CameraState::default(), 64, 64)?;
    let bloom_part = BloomTonemapPart::new(BloomTonemapConfig::with_bloom(1.0, 0.25, 1.0))?;
    let _bloom_out = bloom_part.attach(&mut plan, hdr_id, out_id, 64, 64)?;

    let mut sky_vert = None;
    let mut sky_frag = None;
    let mut bloom_vert = None;
    let mut bloom_extract = None;
    let mut bloom_down = None;
    let mut bloom_up = None;
    let mut bloom_comp = None;

    for (idx, pipe) in plan.pipelines.iter().enumerate() {
        let ShaderPipelineDesc::Graphics(g) = pipe else {
            continue;
        };
        if idx == sky_out.pipeline.raw() as usize {
            sky_vert = Some(g.vertex_shader.spirv_words.clone());
            if let Some(frag) = &g.fragment_shader {
                sky_frag = Some(frag.spirv_words.clone());
            }
            continue;
        }
        if bloom_vert.is_none() {
            bloom_vert = Some(g.vertex_shader.spirv_words.clone());
        }
        if let Some(frag) = &g.fragment_shader {
            match frag.source_label.as_str() {
                "pluggable_bloom_extract.frag" => bloom_extract = Some(frag.spirv_words.clone()),
                "pluggable_bloom_downsample.frag" => bloom_down = Some(frag.spirv_words.clone()),
                "pluggable_bloom_upsample.frag" => bloom_up = Some(frag.spirv_words.clone()),
                "pluggable_tonemap_composite.frag" => bloom_comp = Some(frag.spirv_words.clone()),
                _ => {}
            }
        }
    }

    Ok((
        sky_vert
            .ok_or_else(|| RenderError::InvalidInput("missing sky vertex SPIR-V".to_owned()))?,
        sky_frag
            .ok_or_else(|| RenderError::InvalidInput("missing sky fragment SPIR-V".to_owned()))?,
        bloom_vert
            .ok_or_else(|| RenderError::InvalidInput("missing bloom vertex SPIR-V".to_owned()))?,
        bloom_extract
            .ok_or_else(|| RenderError::InvalidInput("missing bloom extract SPIR-V".to_owned()))?,
        bloom_down.ok_or_else(|| {
            RenderError::InvalidInput("missing bloom downsample SPIR-V".to_owned())
        })?,
        bloom_up
            .ok_or_else(|| RenderError::InvalidInput("missing bloom upsample SPIR-V".to_owned()))?,
        bloom_comp.ok_or_else(|| {
            RenderError::InvalidInput("missing bloom composite SPIR-V".to_owned())
        })?,
    ))
}

fn build_sky_push_constants_bytes(
    config: &SkyAtmosphereConfig,
    camera: &CameraState,
    width: u32,
    height: u32,
) -> RenderResult<Vec<u8>> {
    let out_desc = CanvasDesc {
        name: "sky_pc_hdr".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT,
    };
    let mut plan = StrategyFramePlan::new(out_desc);
    let hdr_id = plan.output_canvas;
    let mut cfg = config.clone();
    cfg.reverse_z = true;
    cfg.load_existing_color = true;
    let part = SkyAtmospherePart::new(cfg)?;
    let _out = part.attach(&mut plan, hdr_id, None, camera, width.max(1), height.max(1))?;
    if let Some(PassCommand::Draw(draw)) = plan.passes.first().and_then(|p| p.commands.first()) {
        Ok(draw.push_constants.clone())
    } else {
        Err(RenderError::InvalidInput(
            "sky atmosphere part produced no draw command".to_owned(),
        ))
    }
}

fn build_sky_pipeline(
    device: &ash::Device,
    pipeline_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    vert_module: vk::ShaderModule,
    frag_module: vk::ShaderModule,
    samples: vk::SampleCountFlags,
) -> RenderResult<vk::Pipeline> {
    let entry = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_module)
            .name(entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_module)
            .name(entry),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [vk::Format::R16G16B16A16_SFLOAT];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(pipeline_cache, &[info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))?
    };
    Ok(pipelines[0])
}

#[allow(clippy::too_many_arguments)]
fn transition_color_image_layout(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_zero(v)
    } else {
        canonicalize_zero(fallback)
    }
}

#[inline]
fn sanitize_non_negative(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_zero(v.max(0.0))
    } else {
        canonicalize_zero(fallback)
    }
}

#[inline]
fn sanitize_unit(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_zero(v.clamp(0.0, 1.0))
    } else {
        canonicalize_zero(fallback)
    }
}

#[inline]
fn sanitize_mat4_or_identity(m: Mat4Array) -> Mat4Array {
    if m.iter().flatten().all(|v| v.is_finite()) {
        canonicalize_mat4(m)
    } else {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }
}

#[inline]
fn sanitize_render_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(0.25, 2.0)
    } else {
        1.0
    }
}

#[must_use]
pub fn sanitize_clear_color(color: [f32; 4]) -> [f32; 4] {
    [
        sanitize_non_negative(color[0], 0.0),
        sanitize_non_negative(color[1], 0.0),
        sanitize_non_negative(color[2], 0.0),
        sanitize_unit(color[3], 1.0),
    ]
}

#[must_use]
pub fn resolve_hdr_extent(
    target_width: u32,
    target_height: u32,
    render_scale: f32,
    max_image_dim: u32,
) -> Option<(u32, u32)> {
    if target_width == 0 || target_height == 0 {
        return None;
    }
    let scale = sanitize_render_scale(render_scale);
    let cap = max_image_dim.max(1) as u64;
    let hdr_w = (((target_width as f64) * (scale as f64)).round() as u64).clamp(1, cap) as u32;
    let hdr_h = (((target_height as f64) * (scale as f64)).round() as u64).clamp(1, cap) as u32;
    Some((hdr_w, hdr_h))
}

pub fn build_main_viewport_and_scissor(width: u32, height: u32) -> (vk::Viewport, vk::Rect2D) {
    let w = width.max(1);
    let h = height.max(1);
    let viewport = vk::Viewport {
        x: 0.0,
        y: h as f32,
        width: w as f32,
        height: -(h as f32),
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: w,
            height: h,
        },
    };
    (viewport, scissor)
}

pub fn build_standard_viewport_and_scissor(width: u32, height: u32) -> (vk::Viewport, vk::Rect2D) {
    let w = width.max(1);
    let h = height.max(1);
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: w as f32,
        height: h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: w,
            height: h,
        },
    };
    (viewport, scissor)
}

#[must_use]
pub fn compute_shadow_normal_bias(bounds: Aabb) -> f32 {
    let raw_radius = if bounds.is_valid() {
        bounds.radius()
    } else {
        1.5
    };
    let radius = sanitize_finite(raw_radius, 1.5).max(1e-5);
    canonicalize_zero((radius * 0.008).clamp(1e-6, 0.05))
}

#[must_use]
pub fn compute_light_view_proj(bounds: Aabb, light_dir: [f32; 3]) -> Mat4Array {
    let safe_bounds = if bounds.is_valid() {
        bounds
    } else {
        Aabb::new([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5])
    };
    let center = safe_bounds.center();
    let radius = sanitize_finite(safe_bounds.radius(), 1.5).max(1e-5);
    let dir = normalize3(light_dir, [0.55, 0.78, 0.55]);
    let eye = [
        center[0] + dir[0] * radius * 2.5,
        center[1] + dir[1] * radius * 2.5,
        center[2] + dir[2] * radius * 2.5,
    ];
    let up = if dir[1].abs() > 0.98 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let view = look_at_rh(eye, center, up);
    let shadow_near = (radius * 0.05).max(1e-6);
    let shadow_far = (radius * 6.0).max(shadow_near * 1.001 + 1e-6);
    let proj = orthographic_rh_zo(radius * 1.35, 1.0, shadow_near, shadow_far);
    mul_mat4(proj, view)
}

const fn map_cull_mode(mode: CullMode) -> vk::CullModeFlags {
    match mode {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
    }
}

const fn map_front_face(face: FrontFace) -> vk::FrontFace {
    match face {
        FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
        FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_submeshes(
    device: &ash::Device,
    pbr_pipeline_layout: vk::PipelineLayout,
    cmd: vk::CommandBuffer,
    mesh: &GpuMesh,
    mat_table: &MaterialGpuTable,
    pipelines: &PbrPipelineSet,
    order: &[usize],
    mode: DebugShadingMode,
    push_mode_id: u32,
    cull_mode: CullMode,
    first_instance: u32,
    instance_count: u32,
) -> (u32, u64) {
    unsafe {
        device.cmd_push_constants(
            cmd,
            pbr_pipeline_layout,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            0,
            bytemuck::bytes_of(&push_mode_id),
        );
    }

    let mut bound_pipeline = vk::Pipeline::null();
    let mut bound_cull: Option<vk::CullModeFlags> = None;
    let mut bound_material_idx: Option<usize> = None;

    let Some(max_mat_idx) = mat_table.sets.len().checked_sub(1) else {
        return (0, 0);
    };
    let mut draw_calls = 0_u32;
    let mut triangles = 0_u64;

    for &sub_idx in order {
        let Some(sub) = mesh.submeshes().get(sub_idx) else {
            continue;
        };
        if sub.index_count == 0 {
            continue;
        }
        let mat_idx = sub.material_index.min(max_mat_idx);
        let mat = mesh.materials().get(mat_idx).copied().unwrap_or_default();
        let is_blend = matches!(mat.alpha_mode, AlphaMode::Blend);

        let skinned = mesh.is_skinned();
        let pipeline = if skinned {
            match mode {
                DebugShadingMode::Wireframe => pipelines.skinned_wireframe,
                DebugShadingMode::PointCloud => pipelines.skinned_point_cloud,
                DebugShadingMode::Overdraw => pipelines.skinned_overdraw,
                _ if is_blend => pipelines.skinned_blend_fill,
                _ => pipelines.skinned_opaque_fill,
            }
        } else {
            match mode {
                DebugShadingMode::Wireframe => pipelines.wireframe,
                DebugShadingMode::PointCloud => pipelines.point_cloud,
                DebugShadingMode::Overdraw => pipelines.overdraw,
                _ if is_blend => pipelines.blend_fill,
                _ => pipelines.opaque_fill,
            }
        };
        if pipeline != bound_pipeline {
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            }
            bound_pipeline = pipeline;
        }

        let effective_cull = if mat.double_sided
            || matches!(
                mode,
                DebugShadingMode::Overdraw | DebugShadingMode::Wireframe
            ) {
            vk::CullModeFlags::NONE
        } else {
            map_cull_mode(cull_mode)
        };
        if bound_cull != Some(effective_cull) {
            unsafe {
                device.cmd_set_cull_mode(cmd, effective_cull);
            }
            bound_cull = Some(effective_cull);
        }

        if bound_material_idx != Some(mat_idx) {
            unsafe {
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pbr_pipeline_layout,
                    1,
                    &[mat_table.sets[mat_idx]],
                    &[],
                );
            }
            bound_material_idx = Some(mat_idx);
        }

        unsafe {
            device.cmd_draw_indexed(
                cmd,
                sub.index_count,
                instance_count,
                sub.index_offset,
                0,
                first_instance,
            );
        }
        draw_calls = draw_calls.saturating_add(1);
        if mode != DebugShadingMode::PointCloud {
            triangles = triangles.saturating_add(
                u64::from(sub.index_count / 3).saturating_mul(u64::from(instance_count)),
            );
        }
    }
    (draw_calls, triangles)
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::Aabb;

    use super::{compute_light_view_proj, compute_shadow_normal_bias};

    fn transform_point(m: [[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
        let x = m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0];
        let y = m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1];
        let z = m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2];
        let w = m[0][3] * p[0] + m[1][3] * p[1] + m[2][3] * p[2] + m[3][3];
        [x / w, y / w, z / w]
    }

    #[test]
    fn micro_scale_shadow_frustum_frames_bounds_without_clipping() {
        let scales = [1e-4_f32, 0.01_f32, 1.0_f32, 1e5_f32];
        let light_dir = [0.55_f32, 0.78, 0.55];

        for r in scales {
            let aabb = Aabb::new([-r, -r, -r], [r, r, r]);
            let light_vp = compute_light_view_proj(aabb, light_dir);
            let center_ndc = transform_point(light_vp, [0.0, 0.0, 0.0]);
            let corner_ndc = transform_point(light_vp, [r, r, r]);

            assert!(
                center_ndc[0].abs() < 1e-4 && center_ndc[1].abs() < 1e-4,
                "scale={r} center should project near origin, got {center_ndc:?}"
            );
            assert!(
                center_ndc[2] > 0.1 && center_ndc[2] < 0.9,
                "scale={r} center depth must stay well inside [0, 1], got {}",
                center_ndc[2]
            );
            assert!(
                corner_ndc[0].abs() < 1.0
                    && corner_ndc[1].abs() < 1.0
                    && corner_ndc[2] > 0.0
                    && corner_ndc[2] < 1.0,
                "scale={r} corner must stay inside shadow frustum, got {corner_ndc:?}"
            );
        }
    }

    #[test]
    fn shadow_normal_bias_scales_proportionally_with_scene_radius() {
        let micro = Aabb::new([-1e-4, -1e-4, -1e-4], [1e-4, 1e-4, 1e-4]);
        let cm = Aabb::new([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]);
        let unit = Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let huge = Aabb::new([-1e5, -1e5, -1e5], [1e5, 1e5, 1e5]);

        let b_micro = compute_shadow_normal_bias(micro);
        let b_cm = compute_shadow_normal_bias(cm);
        let b_unit = compute_shadow_normal_bias(unit);
        let b_huge = compute_shadow_normal_bias(huge);

        assert!(
            b_micro >= 1e-6 && b_micro < micro.radius(),
            "micro normal_bias must stay below micro radius: bias={b_micro} radius={}",
            micro.radius()
        );
        assert!(
            b_cm < 0.004 && b_cm < cm.radius(),
            "cm normal_bias must drop below legacy 0.004 floor: bias={b_cm}"
        );
        assert!(
            b_unit > b_cm && b_unit <= 0.05,
            "unit normal_bias expected in (b_cm, 0.05], got {b_unit}"
        );
        assert!(
            (b_huge - 0.05).abs() < 1e-6,
            "huge normal_bias expected clamped at 0.05, got {b_huge}"
        );
    }

    #[test]
    fn compute_shadow_helpers_recover_from_non_finite_aabb() {
        let bad = Aabb::new([f32::NAN, -1.0, 0.0], [1.0, f32::INFINITY, 1.0]);
        let bias = compute_shadow_normal_bias(bad);
        assert!(bias.is_finite() && (1e-6..=0.05).contains(&bias));

        let light_vp = compute_light_view_proj(bad, [f32::NAN, f32::INFINITY, 0.0]);
        assert!(light_vp.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn sanitize_render_scale_and_non_negative_reject_nan_and_inf() {
        assert_eq!(super::sanitize_render_scale(f32::NAN), 1.0);
        assert_eq!(super::sanitize_render_scale(f32::INFINITY), 1.0);
        assert_eq!(super::sanitize_render_scale(0.1), 0.25);
        assert_eq!(super::sanitize_render_scale(4.0), 2.0);
        assert_eq!(super::sanitize_non_negative(f32::NAN, 1.0), 1.0);
        assert_eq!(super::sanitize_non_negative(-3.0, 1.0), 0.0);
    }
}
