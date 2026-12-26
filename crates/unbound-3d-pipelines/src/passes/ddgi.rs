use core::mem::{offset_of, size_of};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessStorageImage2dHandle, BindlessTextureHandle, CanvasId,
    ComputePipelineDesc, DeviceContext, DispatchComputeCommand, DispatchComputeIndirectCommand,
    PassBufferAccess, PassBufferBinding, PassCommand, PassDesc, PassKind, PassResourceAccess,
    PassResourceBinding, RenderError, RenderResult, ShaderBindingDesc, ShaderBindingKind,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage,
    StrategyFramePlan, VulkanBindlessPool,
};

use crate::passes::ddgi_bvh::DdgiBvhFrameHandles;
use crate::passes::ddgi_spv::{
    DDGI_ATLAS_UPDATE_COMP_SPV, DDGI_CLASSIFY_COMP_SPV, DDGI_CLEAR_ARGS_COMP_SPV,
    DDGI_EVAL_SAMPLE_COMP_SPV, DDGI_RELOCATE_COMP_SPV, DDGI_TRACE_SHADE_COMP_SPV,
};

pub const DDGI_CLASSIFY_WORKGROUP_SIZE: [u32; 3] = [64, 1, 1];
pub const DDGI_TRACE_WORKGROUP_SIZE: [u32; 3] = [32, 1, 1];
pub const DDGI_ATLAS_UPDATE_WORKGROUP_SIZE: [u32; 3] = [16, 16, 1];
pub const DDGI_RELOCATE_WORKGROUP_SIZE: [u32; 3] = [32, 1, 1];
pub const DDGI_EVAL_WORKGROUP_SIZE: [u32; 3] = [64, 1, 1];

pub const DDGI_IRRADIANCE_INNER_SIZE: u32 = 6;
pub const DDGI_IRRADIANCE_TILE_SIZE: u32 = 8;
pub const DDGI_VISIBILITY_INNER_SIZE: u32 = 14;
pub const DDGI_VISIBILITY_TILE_SIZE: u32 = 16;

pub const DDGI_INVALID_HANDLE: u32 = u32::MAX;

pub const DDGI_PROBE_STATE_ACTIVE: u32 = 1 << 0;
pub const DDGI_PROBE_STATE_SLEEPING: u32 = 1 << 1;
pub const DDGI_PROBE_STATE_NEWLY_SCROLLED: u32 = 1 << 2;

pub const DDGI_DEFAULT_HYSTERESIS: f32 = 0.90;
pub const DDGI_SUDDEN_HYSTERESIS: f32 = 0.75;
pub const DDGI_DEFAULT_MULTI_BOUNCE_WEIGHT: f32 = 0.85;
pub const DDGI_DEFAULT_BACKFACE_SLEEP_RATIO: f32 = 0.25;

/// 64-byte GPU uniform/storage block describing a single DDGI probe cascade.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuDdgiVolumeParams {
    pub origin_ws: [f32; 3],
    pub max_ray_distance: f32,
    pub probe_spacing_ws: [f32; 3],
    pub hysteresis: f32,
    /// Bits `0..10: cx`, `10..20: cy`, `20..30: cz`, `30..32: cascade_idx`.
    pub probe_counts_packed: u32,
    /// Bits `0..10: sx`, `10..20: sy`, `20..30: sz`, `30: reset_all`, `31: history_valid`.
    pub scroll_offset_packed: u32,
    /// Bits `0..16: rays_per_probe`, `16..24: update_stride`, `24..32: update_slot`.
    pub dispatch_config_packed: u32,
    /// Bits `0..16: frame_index`, `16..32: flags`.
    pub frame_seed_and_flags: u32,
    pub normal_bias: f32,
    pub view_bias: f32,
    pub multi_bounce_weight: f32,
    pub backface_sleep_ratio: f32,
}

const _: () = {
    assert!(size_of::<GpuDdgiVolumeParams>() == 64);
    assert!(offset_of!(GpuDdgiVolumeParams, origin_ws) == 0);
    assert!(offset_of!(GpuDdgiVolumeParams, max_ray_distance) == 12);
    assert!(offset_of!(GpuDdgiVolumeParams, probe_spacing_ws) == 16);
    assert!(offset_of!(GpuDdgiVolumeParams, hysteresis) == 28);
    assert!(offset_of!(GpuDdgiVolumeParams, probe_counts_packed) == 32);
    assert!(offset_of!(GpuDdgiVolumeParams, scroll_offset_packed) == 36);
    assert!(offset_of!(GpuDdgiVolumeParams, dispatch_config_packed) == 40);
    assert!(offset_of!(GpuDdgiVolumeParams, frame_seed_and_flags) == 44);
    assert!(offset_of!(GpuDdgiVolumeParams, normal_bias) == 48);
    assert!(offset_of!(GpuDdgiVolumeParams, view_bias) == 52);
    assert!(offset_of!(GpuDdgiVolumeParams, multi_bounce_weight) == 56);
    assert!(offset_of!(GpuDdgiVolumeParams, backface_sleep_ratio) == 60);
};

/// 64-byte shared shading parameter block matching `unbound/ddgi_shade.slang::DdgiShadeParams`.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuDdgiShadeParams {
    pub sun_dir: [f32; 3],
    pub sun_intensity: f32,
    pub sun_color: [f32; 3],
    pub sky_intensity: f32,
    pub sky_zenith: [f32; 3],
    pub _pad0: f32,
    pub sky_horizon: [f32; 3],
    pub back_face_weight: f32,
}

const _: () = {
    assert!(size_of::<GpuDdgiShadeParams>() == 64);
    assert!(offset_of!(GpuDdgiShadeParams, sun_dir) == 0);
    assert!(offset_of!(GpuDdgiShadeParams, sun_intensity) == 12);
    assert!(offset_of!(GpuDdgiShadeParams, sun_color) == 16);
    assert!(offset_of!(GpuDdgiShadeParams, sky_intensity) == 28);
    assert!(offset_of!(GpuDdgiShadeParams, sky_zenith) == 32);
    assert!(offset_of!(GpuDdgiShadeParams, _pad0) == 44);
    assert!(offset_of!(GpuDdgiShadeParams, sky_horizon) == 48);
    assert!(offset_of!(GpuDdgiShadeParams, back_face_weight) == 60);
};

impl Default for GpuDdgiShadeParams {
    fn default() -> Self {
        Self {
            sun_dir: [0.0, 1.0, 0.0],
            sun_intensity: 0.0,
            sun_color: [1.0, 1.0, 1.0],
            sky_intensity: 0.0,
            sky_zenith: [0.0, 0.0, 0.0],
            _pad0: 0.0,
            sky_horizon: [0.0, 0.0, 0.0],
            back_face_weight: 1.0,
        }
    }
}

/// 16-byte per-probe relocation offset and classification state flags (`binding = 2`).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DdgiProbeMetadata {
    pub offset_ws: [f32; 3],
    pub state_flags: u32,
}

const _: () = {
    assert!(size_of::<DdgiProbeMetadata>() == 16);
    assert!(offset_of!(DdgiProbeMetadata, offset_ws) == 0);
    assert!(offset_of!(DdgiProbeMetadata, state_flags) == 12);
};

/// 16-byte per-ray shaded radiance and signed hit distance (`< 0.0` encodes backface hit).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DdgiRayPayload {
    pub radiance_rgb: [f32; 3],
    pub hit_distance: f32,
}

const _: () = {
    assert!(size_of::<DdgiRayPayload>() == 16);
    assert!(offset_of!(DdgiRayPayload, radiance_rgb) == 0);
    assert!(offset_of!(DdgiRayPayload, hit_distance) == 12);
};

/// 12-byte Vulkan `VkDispatchIndirectCommand` payload.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DdgiDispatchIndirectArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

const _: () = {
    assert!(size_of::<DdgiDispatchIndirectArgs>() == 12);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DdgiClearArgsPushConstants {
    pub trace_args_buf_handle: u32,
    pub update_args_buf_handle: u32,
    pub ray_groups_y: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DdgiClassifyPushConstants {
    pub volume_params_buf_handle: u32,
    pub probe_meta_buf_handle: u32,
    pub prev_ray_payload_buf_handle: u32,
    pub active_list_buf_handle: u32,
    pub trace_args_buf_handle: u32,
    pub update_args_buf_handle: u32,
    pub total_probes: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DdgiTraceShadePushConstants {
    pub volume_params_buf_handle: u32,
    pub shade_params_buf_handle: u32,
    pub probe_meta_buf_handle: u32,
    pub active_list_buf_handle: u32,
    pub ray_payload_buf_handle: u32,
    pub tlas_nodes_handle: u32,
    pub tlas_instances_handle: u32,
    pub blas_nodes_handle: u32,
    pub blas_prims_handle: u32,
    pub tlas_node_count: u32,
    pub irr_prev_tex_handle: u32,
    pub vis_prev_tex_handle: u32,
    pub linear_sampler_handle: u32,
    pub sky_cube_tex_handle: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DdgiAtlasUpdatePushConstants {
    pub volume_params_buf_handle: u32,
    pub probe_meta_buf_handle: u32,
    pub active_list_buf_handle: u32,
    pub ray_payload_buf_handle: u32,
    pub irr_prev_tex_handle: u32,
    pub vis_prev_tex_handle: u32,
    pub irr_curr_rw_handle: u32,
    pub vis_curr_rw_handle: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DdgiRelocatePushConstants {
    pub volume_params_buf_handle: u32,
    pub probe_meta_buf_handle: u32,
    pub active_list_buf_handle: u32,
    pub ray_payload_buf_handle: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DdgiEvalSamplePushConstants {
    pub volume_params_buf_handle: u32,
    pub probe_meta_buf_handle: u32,
    pub query_buf_handle: u32,
    pub output_buf_handle: u32,
    pub irr_tex_handle: u32,
    pub vis_tex_handle: u32,
    pub linear_sampler_handle: u32,
    pub query_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DdgiEvalQueryGpu {
    pub world_pos: [f32; 3],
    pub _pad0: f32,
    pub world_normal: [f32; 3],
    pub _pad1: f32,
    pub view_dir: [f32; 3],
    pub _pad2: f32,
}

const _: () = {
    assert!(size_of::<DdgiEvalQueryGpu>() == 48);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct DdgiEvalResultGpu {
    pub irradiance: [f32; 3],
    pub confidence: f32,
    pub dominant_dir: [f32; 3],
    pub source_kind: u32,
}

const _: () = {
    assert!(size_of::<DdgiEvalResultGpu>() == 32);
};

/// Configuration for a single DDGI probe cascade.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DdgiCascadeConfig {
    pub probe_counts: [u32; 3],
    pub probe_spacing_ws: [f32; 3],
    pub origin_ws: [f32; 3],
    pub rays_per_probe: u32,
    pub max_ray_distance: f32,
    pub hysteresis: f32,
    pub multi_bounce_weight: f32,
    pub backface_sleep_ratio: f32,
    pub update_stride: u32,
}

impl DdgiCascadeConfig {
    /// Production standard preset: `16x8x16 = 2,048` probes, 64 rays/probe (~12.04 MiB/cascade).
    #[must_use]
    pub fn standard_preset() -> Self {
        Self {
            probe_counts: [16, 8, 16],
            probe_spacing_ws: [1.0, 1.0, 1.0],
            origin_ws: [-7.5, 0.0, -7.5],
            rays_per_probe: 64,
            max_ray_distance: 20.0,
            hysteresis: DDGI_DEFAULT_HYSTERESIS,
            multi_bounce_weight: DDGI_DEFAULT_MULTI_BOUNCE_WEIGHT,
            backface_sleep_ratio: DDGI_DEFAULT_BACKFACE_SLEEP_RATIO,
            update_stride: 1,
        }
    }

    /// Headless Mesa Lavapipe CI preset: `8x4x8 = 256` probes, 32 rays/probe (~1.38 MiB/cascade).
    #[must_use]
    pub fn lavapipe_ci_preset() -> Self {
        Self {
            probe_counts: [8, 4, 8],
            probe_spacing_ws: [0.6, 0.6, 0.6],
            origin_ws: [-2.1, 0.2, -2.1],
            rays_per_probe: 32,
            max_ray_distance: 16.0,
            hysteresis: DDGI_DEFAULT_HYSTERESIS,
            multi_bounce_weight: DDGI_DEFAULT_MULTI_BOUNCE_WEIGHT,
            backface_sleep_ratio: DDGI_DEFAULT_BACKFACE_SLEEP_RATIO,
            update_stride: 1,
        }
    }

    #[must_use]
    pub fn total_probes(&self) -> u32 {
        self.probe_counts[0]
            .saturating_mul(self.probe_counts[1])
            .saturating_mul(self.probe_counts[2])
    }

    #[must_use]
    pub fn irradiance_atlas_extent(&self) -> [u32; 2] {
        [
            self.probe_counts[0] * self.probe_counts[2] * DDGI_IRRADIANCE_TILE_SIZE,
            self.probe_counts[1] * DDGI_IRRADIANCE_TILE_SIZE,
        ]
    }

    #[must_use]
    pub fn visibility_atlas_extent(&self) -> [u32; 2] {
        [
            self.probe_counts[0] * self.probe_counts[2] * DDGI_VISIBILITY_TILE_SIZE,
            self.probe_counts[1] * DDGI_VISIBILITY_TILE_SIZE,
        ]
    }

    /// Estimated GPU memory footprint in bytes (ping-pong Rgba16Float atlases + metadata + rays + active list).
    #[must_use]
    pub fn vram_budget_bytes(&self) -> u64 {
        let irr = self.irradiance_atlas_extent();
        let vis = self.visibility_atlas_extent();
        let bytes_per_rgba16f = 8u64;
        let irr_bytes = u64::from(irr[0]) * u64::from(irr[1]) * bytes_per_rgba16f * 2;
        let vis_bytes = u64::from(vis[0]) * u64::from(vis[1]) * bytes_per_rgba16f * 2;
        let probes = u64::from(self.total_probes());
        let meta_bytes = probes * size_of::<DdgiProbeMetadata>() as u64;
        let ray_bytes =
            probes * u64::from(self.rays_per_probe) * size_of::<DdgiRayPayload>() as u64;
        let active_bytes = probes * size_of::<u32>() as u64;
        irr_bytes + vis_bytes + meta_bytes + ray_bytes + active_bytes
    }

    #[must_use]
    pub fn min_spacing(&self) -> f32 {
        self.probe_spacing_ws[0]
            .min(self.probe_spacing_ws[1])
            .min(self.probe_spacing_ws[2])
            .max(1e-4)
    }

    /// Packs `GpuDdgiVolumeParams` with toroidal scroll offsets and history flags.
    #[must_use]
    pub fn build_volume_params(
        &self,
        cascade_idx: u32,
        scroll_offset: [u32; 3],
        frame_index: u32,
        history_valid: bool,
        reset_all: bool,
    ) -> GpuDdgiVolumeParams {
        let cx = self.probe_counts[0].min(1023);
        let cy = self.probe_counts[1].min(1023);
        let cz = self.probe_counts[2].min(1023);
        let sx = scroll_offset[0] % cx.max(1);
        let sy = scroll_offset[1] % cy.max(1);
        let sz = scroll_offset[2] % cz.max(1);

        let probe_counts_packed = cx | (cy << 10) | (cz << 20) | ((cascade_idx & 0x3) << 30);
        let scroll_offset_packed = sx
            | (sy << 10)
            | (sz << 20)
            | (u32::from(reset_all) << 30)
            | (u32::from(history_valid) << 31);
        let stride = self.update_stride.clamp(1, 255);
        let slot = frame_index % stride;
        let dispatch_config_packed =
            (self.rays_per_probe.min(65535)) | (stride << 16) | (slot << 24);
        let frame_seed_and_flags = frame_index & 0xFFFF;
        let min_sp = self.min_spacing();

        GpuDdgiVolumeParams {
            origin_ws: self.origin_ws,
            max_ray_distance: self.max_ray_distance,
            probe_spacing_ws: self.probe_spacing_ws,
            hysteresis: self.hysteresis,
            probe_counts_packed,
            scroll_offset_packed,
            dispatch_config_packed,
            frame_seed_and_flags,
            normal_bias: 0.1 * min_sp,
            view_bias: 0.15 * min_sp,
            multi_bounce_weight: self.multi_bounce_weight,
            backface_sleep_ratio: self.backface_sleep_ratio,
        }
    }
}

/// Top-level DDGI pass configuration supporting 1..=2 cascades.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DdgiPassConfig {
    pub enabled: bool,
    pub cascades: Vec<DdgiCascadeConfig>,
}

impl Default for DdgiPassConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            cascades: vec![DdgiCascadeConfig::standard_preset()],
        }
    }
}

/// Computes new toroidal scroll offsets `[sx, sy, sz]` when the cascade integer origin moves.
#[must_use]
pub fn compute_toroidal_scroll(
    prev_scroll: [u32; 3],
    delta_cells: [i32; 3],
    probe_counts: [u32; 3],
) -> [u32; 3] {
    [
        (prev_scroll[0] as i64 + i64::from(delta_cells[0])).rem_euclid(i64::from(probe_counts[0]))
            as u32,
        (prev_scroll[1] as i64 + i64::from(delta_cells[1])).rem_euclid(i64::from(probe_counts[1]))
            as u32,
        (prev_scroll[2] as i64 + i64::from(delta_cells[2])).rem_euclid(i64::from(probe_counts[2]))
            as u32,
    ]
}

/// Marks newly scrolled-in probe slices with `DDGI_PROBE_STATE_NEWLY_SCROLLED` so the GPU
/// forces `hysteresis = 0.0` for 1-frame cold initialization without stale history bleed.
pub fn mark_newly_scrolled_probes(
    metadata: &mut [DdgiProbeMetadata],
    new_scroll: [u32; 3],
    delta_cells: [i32; 3],
    probe_counts: [u32; 3],
) {
    let [cx, cy, cz] = probe_counts;
    for y in 0..cy {
        for z in 0..cz {
            for x in 0..cx {
                let logical_x = (x + cx - (new_scroll[0] % cx)) % cx;
                let logical_y = (y + cy - (new_scroll[1] % cy)) % cy;
                let logical_z = (z + cz - (new_scroll[2] % cz)) % cz;

                let fresh_x = (delta_cells[0] > 0
                    && logical_x >= cx.saturating_sub(delta_cells[0] as u32))
                    || (delta_cells[0] < 0 && logical_x < (-delta_cells[0]) as u32);
                let fresh_y = (delta_cells[1] > 0
                    && logical_y >= cy.saturating_sub(delta_cells[1] as u32))
                    || (delta_cells[1] < 0 && logical_y < (-delta_cells[1]) as u32);
                let fresh_z = (delta_cells[2] > 0
                    && logical_z >= cz.saturating_sub(delta_cells[2] as u32))
                    || (delta_cells[2] < 0 && logical_z < (-delta_cells[2]) as u32);

                if fresh_x || fresh_y || fresh_z {
                    let idx = (x + z * cx + y * cx * cz) as usize;
                    if let Some(m) = metadata.get_mut(idx) {
                        m.offset_ws = [0.0; 3];
                        m.state_flags = DDGI_PROBE_STATE_ACTIVE | DDGI_PROBE_STATE_NEWLY_SCROLLED;
                    }
                }
            }
        }
    }
}

/// CPU reference of Cigolle octahedral projection (mirrors `unbound/gi.slang::ddgi_oct_encode`).
#[must_use]
pub fn ddgi_oct_encode_cpu(dir: Vec3) -> [f32; 2] {
    let l1 = dir.x.abs() + dir.y.abs() + dir.z.abs();
    if l1 <= 1e-12 || !l1.is_finite() {
        return [0.0, 0.0];
    }
    let mut px = dir.x / l1;
    let mut py = dir.y / l1;
    if dir.z <= 0.0 {
        let sx = if px >= 0.0 { 1.0 } else { -1.0 };
        let sy = if py >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - py.abs()) * sx;
        let ny = (1.0 - px.abs()) * sy;
        px = nx;
        py = ny;
    }
    [px.clamp(-1.0, 1.0), py.clamp(-1.0, 1.0)]
}

/// CPU reference of inverse Cigolle octahedral projection (mirrors `unbound/gi.slang::ddgi_oct_decode`).
#[must_use]
pub fn ddgi_oct_decode_cpu(e: [f32; 2]) -> Vec3 {
    let mut v = Vec3::new(e[0], e[1], 1.0 - e[0].abs() - e[1].abs());
    if v.z < 0.0 {
        let sx = if v.x >= 0.0 { 1.0 } else { -1.0 };
        let sy = if v.y >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - v.y.abs()) * sx;
        let ny = (1.0 - v.x.abs()) * sy;
        v.x = nx;
        v.y = ny;
    }
    v.normalize_or(Vec3::Y)
}

/// Returns the precompiled SPIR-V bytes for all 6 DDGI compute shaders.
#[must_use]
pub fn ddgi_clear_args_comp_spv() -> &'static [u8] {
    DDGI_CLEAR_ARGS_COMP_SPV
}
#[must_use]
pub fn ddgi_classify_comp_spv() -> &'static [u8] {
    DDGI_CLASSIFY_COMP_SPV
}
#[must_use]
pub fn ddgi_trace_shade_comp_spv() -> &'static [u8] {
    DDGI_TRACE_SHADE_COMP_SPV
}
#[must_use]
pub fn ddgi_atlas_update_comp_spv() -> &'static [u8] {
    DDGI_ATLAS_UPDATE_COMP_SPV
}
#[must_use]
pub fn ddgi_relocate_comp_spv() -> &'static [u8] {
    DDGI_RELOCATE_COMP_SPV
}
#[must_use]
pub fn ddgi_eval_sample_comp_spv() -> &'static [u8] {
    DDGI_EVAL_SAMPLE_COMP_SPV
}

struct OwnedBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    handle: BindlessBufferHandle,
    mapped: Option<*mut u8>,
}

struct OwnedAtlasImage {
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    sampled_handle: BindlessTextureHandle,
    storage_handle: BindlessStorageImage2dHandle,
    layout: vk::ImageLayout,
}

fn find_memory_type(
    ctx: &DeviceContext,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> RenderResult<u32> {
    let mem_props = ctx.memory_properties;
    for i in 0..mem_props.memory_type_count {
        let supported = (type_bits & (1 << i)) != 0;
        let has_flags = mem_props.memory_types[i as usize]
            .property_flags
            .contains(required);
        if supported && has_flags {
            return Ok(i);
        }
    }
    Err(RenderError::NoSuitableDevice(
        "failed to find suitable Vulkan memory type for DDGI resource".to_owned(),
    ))
}

fn create_ssbo(
    ctx: &DeviceContext,
    pool: &mut VulkanBindlessPool,
    size: vk::DeviceSize,
    extra_usage: vk::BufferUsageFlags,
    host_visible: bool,
) -> RenderResult<OwnedBuffer> {
    let aligned_size = size.max(16);
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC
        | extra_usage;
    let info = vk::BufferCreateInfo::default()
        .size(aligned_size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: device is valid and info is initialized.
    let buffer = unsafe { ctx.device.create_buffer(&info, None) }?;
    // SAFETY: buffer was just created on ctx.device.
    let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
    let mem_flags = if host_visible {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    } else {
        vk::MemoryPropertyFlags::DEVICE_LOCAL
    };
    let mem_type = find_memory_type(ctx, req.memory_type_bits, mem_flags).or_else(|_| {
        find_memory_type(
            ctx,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    })?;
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    // SAFETY: alloc_info is valid.
    let memory = unsafe { ctx.device.allocate_memory(&alloc_info, None) }?;
    // SAFETY: buffer and memory are valid and non-overlapping.
    unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) }?;
    let mapped = if host_visible {
        // SAFETY: memory was allocated with HOST_VISIBLE | HOST_COHERENT.
        let ptr = unsafe {
            ctx.device
                .map_memory(memory, 0, aligned_size, vk::MemoryMapFlags::empty())
        }?;
        Some(ptr.cast::<u8>())
    } else {
        None
    };
    let handle = pool.register_external_storage_buffer(buffer, aligned_size)?;
    Ok(OwnedBuffer {
        buffer,
        memory,
        size: aligned_size,
        handle,
        mapped,
    })
}

fn create_atlas_image(
    ctx: &DeviceContext,
    pool: &mut VulkanBindlessPool,
    extent: [u32; 2],
) -> RenderResult<OwnedAtlasImage> {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R16G16B16A16_SFLOAT)
        .extent(vk::Extent3D {
            width: extent[0],
            height: extent[1],
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: device and info are valid.
    let image = unsafe { ctx.device.create_image(&info, None) }?;
    // SAFETY: image was just created.
    let req = unsafe { ctx.device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        ctx,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    // SAFETY: alloc is valid.
    let memory = unsafe { ctx.device.allocate_memory(&alloc, None) }?;
    // SAFETY: image and memory are valid.
    unsafe { ctx.device.bind_image_memory(image, memory, 0) }?;

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk::Format::R16G16B16A16_SFLOAT)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: image is bound and view_info is valid.
    let view = unsafe { ctx.device.create_image_view(&view_info, None) }?;

    let sampled_handle = pool.register_external_texture_2d(view)?;
    let storage_handle = pool.register_external_storage_image_2d(view)?;

    Ok(OwnedAtlasImage {
        image,
        view,
        memory,
        sampled_handle,
        storage_handle,
        layout: vk::ImageLayout::UNDEFINED,
    })
}

/// GPU resources for a single DDGI cascade (Ping-Pong Rgba16Float atlases + SSBOs).
pub struct DdgiCascadeResources {
    pub config: DdgiCascadeConfig,
    pub cascade_idx: u32,
    pub scroll_offset: [u32; 3],
    pub frame_index: u32,
    pub history_valid: bool,
    ping: usize,
    irr_atlases: [OwnedAtlasImage; 2],
    vis_atlases: [OwnedAtlasImage; 2],
    volume_params_buf: OwnedBuffer,
    shade_params_buf: OwnedBuffer,
    probe_meta_buf: OwnedBuffer,
    ray_payload_buf: OwnedBuffer,
    active_list_buf: OwnedBuffer,
    trace_args_buf: OwnedBuffer,
    update_args_buf: OwnedBuffer,
}

impl DdgiCascadeResources {
    /// Allocates Ping-Pong `Rgba16Float` atlases and SSBOs and registers them in `pool`.
    pub fn new(
        ctx: &DeviceContext,
        pool: &mut VulkanBindlessPool,
        config: DdgiCascadeConfig,
        cascade_idx: u32,
    ) -> RenderResult<Self> {
        let irr_ext = config.irradiance_atlas_extent();
        let vis_ext = config.visibility_atlas_extent();
        let probes = config.total_probes() as u64;

        let irr0 = create_atlas_image(ctx, pool, irr_ext)?;
        let irr1 = create_atlas_image(ctx, pool, irr_ext)?;
        let vis0 = create_atlas_image(ctx, pool, vis_ext)?;
        let vis1 = create_atlas_image(ctx, pool, vis_ext)?;

        let volume_params_buf = create_ssbo(
            ctx,
            pool,
            size_of::<GpuDdgiVolumeParams>() as u64,
            vk::BufferUsageFlags::empty(),
            true,
        )?;
        let shade_params_buf = create_ssbo(
            ctx,
            pool,
            size_of::<GpuDdgiShadeParams>() as u64,
            vk::BufferUsageFlags::empty(),
            true,
        )?;
        let probe_meta_buf = create_ssbo(
            ctx,
            pool,
            probes * size_of::<DdgiProbeMetadata>() as u64,
            vk::BufferUsageFlags::empty(),
            true,
        )?;
        let ray_payload_buf = create_ssbo(
            ctx,
            pool,
            probes * u64::from(config.rays_per_probe) * size_of::<DdgiRayPayload>() as u64,
            vk::BufferUsageFlags::empty(),
            false,
        )?;
        let active_list_buf = create_ssbo(
            ctx,
            pool,
            probes * size_of::<u32>() as u64,
            vk::BufferUsageFlags::empty(),
            false,
        )?;
        let trace_args_buf = create_ssbo(
            ctx,
            pool,
            size_of::<DdgiDispatchIndirectArgs>() as u64,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
            false,
        )?;
        let update_args_buf = create_ssbo(
            ctx,
            pool,
            size_of::<DdgiDispatchIndirectArgs>() as u64,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
            false,
        )?;

        // Zero-initialize probe metadata on CPU.
        if let Some(ptr) = probe_meta_buf.mapped {
            // SAFETY: probe_meta_buf is host-visible and mapped for its full size.
            unsafe {
                std::ptr::write_bytes(ptr, 0, probe_meta_buf.size as usize);
            }
        }

        Ok(Self {
            config,
            cascade_idx,
            scroll_offset: [0, 0, 0],
            frame_index: 0,
            history_valid: false,
            ping: 0,
            irr_atlases: [irr0, irr1],
            vis_atlases: [vis0, vis1],
            volume_params_buf,
            shade_params_buf,
            probe_meta_buf,
            ray_payload_buf,
            active_list_buf,
            trace_args_buf,
            update_args_buf,
        })
    }

    /// Uploads current frame `GpuDdgiVolumeParams` and `GpuDdgiShadeParams` to host-visible SSBOs.
    pub fn upload_frame_params(
        &self,
        volume_params: &GpuDdgiVolumeParams,
        shade_params: &GpuDdgiShadeParams,
    ) {
        if let Some(ptr) = self.volume_params_buf.mapped {
            let bytes = bytemuck::bytes_of(volume_params);
            // SAFETY: mapped pointer covers size_of::<GpuDdgiVolumeParams>().
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            }
        }
        if let Some(ptr) = self.shade_params_buf.mapped {
            let bytes = bytemuck::bytes_of(shade_params);
            // SAFETY: mapped pointer covers size_of::<GpuDdgiShadeParams>().
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            }
        }
    }

    #[must_use]
    pub fn current_irr_sampled_handle(&self) -> u32 {
        self.irr_atlases[self.ping].sampled_handle.raw()
    }

    #[must_use]
    pub fn current_vis_sampled_handle(&self) -> u32 {
        self.vis_atlases[self.ping].sampled_handle.raw()
    }

    #[must_use]
    pub fn volume_params_handle(&self) -> u32 {
        self.volume_params_buf.handle.raw()
    }

    #[must_use]
    pub fn probe_meta_handle(&self) -> u32 {
        self.probe_meta_buf.handle.raw()
    }

    #[must_use]
    pub fn read_probe_metadata(&self) -> Vec<DdgiProbeMetadata> {
        let count = self.config.total_probes() as usize;
        let mut out = vec![
            DdgiProbeMetadata {
                offset_ws: [0.0; 3],
                state_flags: 0,
            };
            count
        ];
        if let Some(ptr) = self.probe_meta_buf.mapped {
            let bytes = bytemuck::cast_slice_mut::<DdgiProbeMetadata, u8>(&mut out);
            // SAFETY: probe_meta_buf is host-visible coherent and covers `bytes.len()`.
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, bytes.as_mut_ptr(), bytes.len());
            }
        }
        out
    }

    /// Destroys all Vulkan images, views, buffers, and allocations owned by this cascade.
    pub fn destroy(self, ctx: &DeviceContext) {
        let device = &ctx.device;
        for img in self.irr_atlases.into_iter().chain(self.vis_atlases) {
            // SAFETY: caller ensures GPU is idle before destroying cascade resources.
            unsafe {
                device.destroy_image_view(img.view, None);
                device.destroy_image(img.image, None);
                device.free_memory(img.memory, None);
            }
        }
        for buf in [
            self.volume_params_buf,
            self.shade_params_buf,
            self.probe_meta_buf,
            self.ray_payload_buf,
            self.active_list_buf,
            self.trace_args_buf,
            self.update_args_buf,
        ] {
            // SAFETY: caller ensures GPU is idle before destroying cascade resources.
            unsafe {
                if buf.mapped.is_some() {
                    device.unmap_memory(buf.memory);
                }
                device.destroy_buffer(buf.buffer, None);
                device.free_memory(buf.memory, None);
            }
        }
    }
}

/// StrategyFramePlan outputs registered by `DdgiPart::attach`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DdgiOutputs {
    pub clear_args_pass: String,
    pub classify_pass: String,
    pub trace_shade_pass: String,
    pub atlas_update_pass: String,
    pub relocate_pass: String,
    pub is_primary_viewport: bool,
}

/// Compiled Vulkan 1.3 compute pipelines for the 4-stage DDGI core loop (+ ClearArgs + Eval harness).
pub struct DdgiComputePipelines {
    pub pipeline_layout: vk::PipelineLayout,
    pub clear_args: vk::Pipeline,
    pub classify: vk::Pipeline,
    pub trace_shade: vk::Pipeline,
    pub atlas_update: vk::Pipeline,
    pub relocate: vk::Pipeline,
    pub eval_sample: vk::Pipeline,
}

fn create_compute_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spv_bytes: &[u8],
) -> RenderResult<vk::Pipeline> {
    assert!(
        spv_bytes.len().is_multiple_of(4),
        "DDGI SPIR-V binary length must be a multiple of 4"
    );
    let words: Vec<u32> = spv_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: words contains valid SPIR-V.
    let module = unsafe { device.create_shader_module(&mod_info, None) }?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        // [FOW-16]: slangc -entry cs_main emits SPIR-V OpEntryPoint "main".
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: layout and module are valid.
    let pipelines =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) }
            .map_err(|(_, e)| RenderError::Vulkan(e))?;
    // SAFETY: module is no longer needed once pipeline is created.
    unsafe { device.destroy_shader_module(module, None) };
    Ok(pipelines[0])
}

impl DdgiComputePipelines {
    /// Builds all DDGI compute pipelines sharing the global Bindless set 0 layout and 64-byte push constants.
    pub fn new(
        ctx: &DeviceContext,
        bindless_set_layout: vk::DescriptorSetLayout,
    ) -> RenderResult<Self> {
        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(64);
        let set_layouts = [bindless_set_layout];
        let pc_ranges = [pc_range];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&pc_ranges);
        // SAFETY: bindless_set_layout is valid.
        let pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }?;

        let device = &ctx.device;
        let clear_args =
            create_compute_pipeline(device, pipeline_layout, DDGI_CLEAR_ARGS_COMP_SPV)?;
        let classify = create_compute_pipeline(device, pipeline_layout, DDGI_CLASSIFY_COMP_SPV)?;
        let trace_shade =
            create_compute_pipeline(device, pipeline_layout, DDGI_TRACE_SHADE_COMP_SPV)?;
        let atlas_update =
            create_compute_pipeline(device, pipeline_layout, DDGI_ATLAS_UPDATE_COMP_SPV)?;
        let relocate = create_compute_pipeline(device, pipeline_layout, DDGI_RELOCATE_COMP_SPV)?;
        let eval_sample =
            create_compute_pipeline(device, pipeline_layout, DDGI_EVAL_SAMPLE_COMP_SPV)?;

        Ok(Self {
            pipeline_layout,
            clear_args,
            classify,
            trace_shade,
            atlas_update,
            relocate,
            eval_sample,
        })
    }

    pub fn destroy(self, ctx: &DeviceContext) {
        let device = &ctx.device;
        // SAFETY: caller guarantees GPU idle before pipeline destruction.
        unsafe {
            device.destroy_pipeline(self.clear_args, None);
            device.destroy_pipeline(self.classify, None);
            device.destroy_pipeline(self.trace_shade, None);
            device.destroy_pipeline(self.atlas_update, None);
            device.destroy_pipeline(self.relocate, None);
            device.destroy_pipeline(self.eval_sample, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
        }
    }
}

/// Pure Vulkan 1.3 Compute Dynamic Diffuse Global Illumination (DDGI) strategy part.
pub struct DdgiPart {
    pub config: DdgiPassConfig,
}

impl DdgiPart {
    #[must_use]
    pub fn new(config: DdgiPassConfig) -> Self {
        Self { config }
    }

    /// Registers the 5-stage DDGI compute topology (`ClearArgs -> Classify -> TraceAndShade ->
    /// AtlasUpdate -> Relocate`) into `StrategyFramePlan`.
    ///
    /// Multi-viewport protection: secondary viewports skip all update passes and consume the
    /// primary viewport's shared irradiance/visibility atlases read-only.
    #[expect(
        clippy::too_many_arguments,
        reason = "DDGI frame-graph attachment takes explicit ping-pong atlas canvases and compute SSBO handles"
    )]
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        cascade_idx: usize,
        is_primary_viewport: bool,
        irr_prev_canvas: CanvasId,
        vis_prev_canvas: CanvasId,
        irr_curr_canvas: CanvasId,
        vis_curr_canvas: CanvasId,
        probe_meta_buf: BindlessBufferHandle,
        ray_payload_buf: BindlessBufferHandle,
        active_list_buf: BindlessBufferHandle,
        trace_args_buf: BindlessBufferHandle,
        update_args_buf: BindlessBufferHandle,
    ) -> RenderResult<DdgiOutputs> {
        let prefix = format!("ddgi_c{cascade_idx}");
        let clear_name = format!("{prefix}_clear_args");
        let classify_name = format!("{prefix}_classify");
        let trace_name = format!("{prefix}_trace_shade");
        let update_name = format!("{prefix}_atlas_update");
        let relocate_name = format!("{prefix}_relocate");

        if !self.config.enabled || !is_primary_viewport {
            return Ok(DdgiOutputs {
                clear_args_pass: clear_name,
                classify_pass: classify_name,
                trace_shade_pass: trace_name,
                atlas_update_pass: update_name,
                relocate_pass: relocate_name,
                is_primary_viewport,
            });
        }

        let cascade = self.config.cascades.get(cascade_idx).ok_or_else(|| {
            RenderError::InvalidInput(format!("invalid DDGI cascade {cascade_idx}"))
        })?;

        let make_compute_pipeline = |plan: &mut StrategyFramePlan,
                                     name: &str,
                                     spv: &[u8],
                                     workgroup_size: [u32; 3],
                                     pc_size: u32|
         -> ShaderPipelineHandle {
            let spirv_words: Vec<u32> = spv
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            plan.add_pipeline(ShaderPipelineDesc::Compute(ComputePipelineDesc {
                compute_shader: ShaderModuleDesc {
                    stage: ShaderStage::Compute,
                    entry_point: "main".to_owned(),
                    spirv_words,
                    source_label: format!("{name}_cs"),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: pc_size,
                        workgroup_size,
                        bindings: vec![ShaderBindingDesc {
                            set: 0,
                            binding: 2,
                            kind: ShaderBindingKind::StorageBuffer,
                            count: 1,
                            stage_mask: vk::ShaderStageFlags::COMPUTE.as_raw(),
                        }],
                    },
                },
                workgroup_size,
                push_constant_size: pc_size,
            }))
        };

        let clear_pipe = make_compute_pipeline(
            plan,
            &clear_name,
            DDGI_CLEAR_ARGS_COMP_SPV,
            [1, 1, 1],
            size_of::<DdgiClearArgsPushConstants>() as u32,
        );
        let classify_pipe = make_compute_pipeline(
            plan,
            &classify_name,
            DDGI_CLASSIFY_COMP_SPV,
            DDGI_CLASSIFY_WORKGROUP_SIZE,
            size_of::<DdgiClassifyPushConstants>() as u32,
        );
        let trace_pipe = make_compute_pipeline(
            plan,
            &trace_name,
            DDGI_TRACE_SHADE_COMP_SPV,
            DDGI_TRACE_WORKGROUP_SIZE,
            size_of::<DdgiTraceShadePushConstants>() as u32,
        );
        let update_pipe = make_compute_pipeline(
            plan,
            &update_name,
            DDGI_ATLAS_UPDATE_COMP_SPV,
            DDGI_ATLAS_UPDATE_WORKGROUP_SIZE,
            size_of::<DdgiAtlasUpdatePushConstants>() as u32,
        );
        let relocate_pipe = make_compute_pipeline(
            plan,
            &relocate_name,
            DDGI_RELOCATE_COMP_SPV,
            DDGI_RELOCATE_WORKGROUP_SIZE,
            size_of::<DdgiRelocatePushConstants>() as u32,
        );

        let total_probes = cascade.total_probes();
        let classify_groups = total_probes.div_ceil(DDGI_CLASSIFY_WORKGROUP_SIZE[0]);

        // Pass 0: Clear indirect dispatch args.
        plan.add_pass(PassDesc {
            name: clear_name.clone(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(trace_args_buf, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(update_args_buf, PassBufferAccess::ShaderWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: clear_pipe,
                group_count: [1, 1, 1],
                push_constants: Vec::new(),
            })],
        });

        // Pass 1: Classify probes and compact active_list + indirect dispatch counts.
        plan.add_pass(PassDesc {
            name: classify_name.clone(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(probe_meta_buf, PassBufferAccess::ShaderReadWrite),
                PassBufferBinding::whole(ray_payload_buf, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(active_list_buf, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(trace_args_buf, PassBufferAccess::ShaderReadWrite),
                PassBufferBinding::whole(update_args_buf, PassBufferAccess::ShaderReadWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: classify_pipe,
                group_count: [classify_groups, 1, 1],
                push_constants: Vec::new(),
            })],
        });

        // Pass 2: TraceAndShade (Indirect).
        plan.add_pass(PassDesc {
            name: trace_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: irr_prev_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: vis_prev_canvas,
                    access: PassResourceAccess::SampledRead,
                },
            ],
            buffer_accesses: vec![
                PassBufferBinding::whole(trace_args_buf, PassBufferAccess::IndirectCommandRead),
                PassBufferBinding::whole(active_list_buf, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(probe_meta_buf, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(ray_payload_buf, PassBufferAccess::ShaderWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: vec![PassCommand::DispatchComputeIndirect(
                DispatchComputeIndirectCommand {
                    pipeline: trace_pipe,
                    indirect_buffer: trace_args_buf,
                    offset_bytes: 0,
                    push_constants: Vec::new(),
                },
            )],
        });

        // Pass 3: AtlasUpdate (Indirect).
        plan.add_pass(PassDesc {
            name: update_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: irr_prev_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: vis_prev_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: irr_curr_canvas,
                    access: PassResourceAccess::StorageWrite,
                },
                PassResourceBinding {
                    canvas: vis_curr_canvas,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses: vec![
                PassBufferBinding::whole(update_args_buf, PassBufferAccess::IndirectCommandRead),
                PassBufferBinding::whole(active_list_buf, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(ray_payload_buf, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(probe_meta_buf, PassBufferAccess::ShaderReadWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: vec![PassCommand::DispatchComputeIndirect(
                DispatchComputeIndirectCommand {
                    pipeline: update_pipe,
                    indirect_buffer: update_args_buf,
                    offset_bytes: 0,
                    push_constants: Vec::new(),
                },
            )],
        });

        // Pass 4: Relocate (Indirect).
        plan.add_pass(PassDesc {
            name: relocate_name.clone(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(update_args_buf, PassBufferAccess::IndirectCommandRead),
                PassBufferBinding::whole(active_list_buf, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(ray_payload_buf, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(probe_meta_buf, PassBufferAccess::ShaderReadWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: vec![PassCommand::DispatchComputeIndirect(
                DispatchComputeIndirectCommand {
                    pipeline: relocate_pipe,
                    indirect_buffer: update_args_buf,
                    offset_bytes: 0,
                    push_constants: Vec::new(),
                },
            )],
        });

        Ok(DdgiOutputs {
            clear_args_pass: clear_name,
            classify_pass: classify_name,
            trace_shade_pass: trace_name,
            atlas_update_pass: update_name,
            relocate_pass: relocate_name,
            is_primary_viewport,
        })
    }

    /// Records the complete 5-stage DDGI compute update for one cascade into `cmd` with
    /// Vulkan 1.3 `synchronization2` barriers (0 VVL sync hazards) and advances ping-pong state.
    #[expect(
        clippy::too_many_arguments,
        reason = "Direct Vulkan 1.3 compute recording takes explicit pipeline, bindless, cascade, BVH, and shading parameters"
    )]
    pub fn record_cascade_update(
        ctx: &DeviceContext,
        pipelines: &DdgiComputePipelines,
        bindless_set: vk::DescriptorSet,
        cmd: vk::CommandBuffer,
        cascade: &mut DdgiCascadeResources,
        bvh_handles: &DdgiBvhFrameHandles,
        shade_params: &GpuDdgiShadeParams,
        linear_sampler_handle: u32,
        sky_cube_tex_handle: u32,
        reset_all: bool,
    ) {
        let device = &ctx.device;
        let prev_idx = cascade.ping;
        let curr_idx = 1 - cascade.ping;

        let vol_params = cascade.config.build_volume_params(
            cascade.cascade_idx,
            cascade.scroll_offset,
            cascade.frame_index,
            cascade.history_valid && !reset_all,
            reset_all,
        );
        cascade.upload_frame_params(&vol_params, shade_params);

        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        // Transition prev atlases to SHADER_READ_ONLY_OPTIMAL and curr atlases to GENERAL.
        let mut img_barriers = Vec::with_capacity(4);
        for img in [
            &mut cascade.irr_atlases[prev_idx],
            &mut cascade.vis_atlases[prev_idx],
        ] {
            if img.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                img_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                        .old_layout(img.layout)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image(img.image)
                        .subresource_range(subresource),
                );
                img.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }
        }
        for img in [
            &mut cascade.irr_atlases[curr_idx],
            &mut cascade.vis_atlases[curr_idx],
        ] {
            img_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(
                        vk::AccessFlags2::SHADER_SAMPLED_READ
                            | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    )
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .old_layout(img.layout)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(img.image)
                    .subresource_range(subresource),
            );
            img.layout = vk::ImageLayout::GENERAL;
        }
        if !img_barriers.is_empty() {
            let dep = vk::DependencyInfo::default().image_memory_barriers(&img_barriers);
            // SAFETY: cmd is recording and all images are valid.
            unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
        }

        // Bind global Bindless set 0 once for all compute stages.
        // SAFETY: cmd is recording and bindless_set matches pipeline_layout.
        unsafe {
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.pipeline_layout,
                0,
                &[bindless_set],
                &[],
            );
        }

        let ray_groups_y = cascade
            .config
            .rays_per_probe
            .div_ceil(DDGI_TRACE_WORKGROUP_SIZE[0]);

        // Pass 0: ClearArgs.
        let clear_pc = DdgiClearArgsPushConstants {
            trace_args_buf_handle: cascade.trace_args_buf.handle.raw(),
            update_args_buf_handle: cascade.update_args_buf.handle.raw(),
            ray_groups_y,
            _pad0: 0,
        };
        // SAFETY: pipeline and push constant bytes are valid.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.clear_args);
            device.cmd_push_constants(
                cmd,
                pipelines.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&clear_pc),
            );
            device.cmd_dispatch(cmd, 1, 1, 1);
        }

        // Barrier: ClearArgs -> Classify.
        Self::record_compute_barrier(
            device,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        // Pass 1: Classify.
        let total_probes = cascade.config.total_probes();
        let classify_pc = DdgiClassifyPushConstants {
            volume_params_buf_handle: cascade.volume_params_buf.handle.raw(),
            probe_meta_buf_handle: cascade.probe_meta_buf.handle.raw(),
            prev_ray_payload_buf_handle: if cascade.history_valid && !reset_all {
                cascade.ray_payload_buf.handle.raw()
            } else {
                DDGI_INVALID_HANDLE
            },
            active_list_buf_handle: cascade.active_list_buf.handle.raw(),
            trace_args_buf_handle: cascade.trace_args_buf.handle.raw(),
            update_args_buf_handle: cascade.update_args_buf.handle.raw(),
            total_probes,
            _pad0: 0,
        };
        let classify_groups = total_probes.div_ceil(DDGI_CLASSIFY_WORKGROUP_SIZE[0]);
        // SAFETY: pipeline and push constant bytes are valid.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.classify);
            device.cmd_push_constants(
                cmd,
                pipelines.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&classify_pc),
            );
            device.cmd_dispatch(cmd, classify_groups, 1, 1);
        }

        // Barrier: Classify -> TraceAndShade (including DRAW_INDIRECT read of trace_args).
        Self::record_compute_barrier(
            device,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::INDIRECT_COMMAND_READ
                | vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        // Pass 2: TraceAndShade (Indirect).
        let trace_pc = DdgiTraceShadePushConstants {
            volume_params_buf_handle: cascade.volume_params_buf.handle.raw(),
            shade_params_buf_handle: cascade.shade_params_buf.handle.raw(),
            probe_meta_buf_handle: cascade.probe_meta_buf.handle.raw(),
            active_list_buf_handle: cascade.active_list_buf.handle.raw(),
            ray_payload_buf_handle: cascade.ray_payload_buf.handle.raw(),
            tlas_nodes_handle: bvh_handles.tlas_nodes_handle.raw(),
            tlas_instances_handle: bvh_handles.tlas_instances_handle.raw(),
            blas_nodes_handle: bvh_handles.blas_nodes_handle.raw(),
            blas_prims_handle: bvh_handles.blas_prims_handle.raw(),
            tlas_node_count: bvh_handles.tlas_node_count,
            irr_prev_tex_handle: cascade.irr_atlases[prev_idx].sampled_handle.raw(),
            vis_prev_tex_handle: cascade.vis_atlases[prev_idx].sampled_handle.raw(),
            linear_sampler_handle,
            sky_cube_tex_handle,
            _pad0: 0,
            _pad1: 0,
        };
        // SAFETY: pipeline, push constants, and trace_args_buf are valid.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.trace_shade);
            device.cmd_push_constants(
                cmd,
                pipelines.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&trace_pc),
            );
            device.cmd_dispatch_indirect(cmd, cascade.trace_args_buf.buffer, 0);
        }

        // Barrier: TraceAndShade -> AtlasUpdate.
        Self::record_compute_barrier(
            device,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::INDIRECT_COMMAND_READ
                | vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        // Pass 3: AtlasUpdate (Indirect).
        let update_pc = DdgiAtlasUpdatePushConstants {
            volume_params_buf_handle: cascade.volume_params_buf.handle.raw(),
            probe_meta_buf_handle: cascade.probe_meta_buf.handle.raw(),
            active_list_buf_handle: cascade.active_list_buf.handle.raw(),
            ray_payload_buf_handle: cascade.ray_payload_buf.handle.raw(),
            irr_prev_tex_handle: cascade.irr_atlases[prev_idx].sampled_handle.raw(),
            vis_prev_tex_handle: cascade.vis_atlases[prev_idx].sampled_handle.raw(),
            irr_curr_rw_handle: cascade.irr_atlases[curr_idx].storage_handle.raw(),
            vis_curr_rw_handle: cascade.vis_atlases[curr_idx].storage_handle.raw(),
        };
        // SAFETY: pipeline, push constants, and update_args_buf are valid.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.atlas_update);
            device.cmd_push_constants(
                cmd,
                pipelines.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&update_pc),
            );
            device.cmd_dispatch_indirect(cmd, cascade.update_args_buf.buffer, 0);
        }

        // Barrier: AtlasUpdate -> Relocate.
        Self::record_compute_barrier(
            device,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );

        // Pass 4: Relocate (Indirect).
        let relocate_pc = DdgiRelocatePushConstants {
            volume_params_buf_handle: cascade.volume_params_buf.handle.raw(),
            probe_meta_buf_handle: cascade.probe_meta_buf.handle.raw(),
            active_list_buf_handle: cascade.active_list_buf.handle.raw(),
            ray_payload_buf_handle: cascade.ray_payload_buf.handle.raw(),
        };
        // SAFETY: pipeline, push constants, and update_args_buf are valid.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.relocate);
            device.cmd_push_constants(
                cmd,
                pipelines.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&relocate_pc),
            );
            device.cmd_dispatch_indirect(cmd, cascade.update_args_buf.buffer, 0);
        }

        // Transition newly written curr atlases to SHADER_READ_ONLY_OPTIMAL for downstream consumers.
        let post_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                )
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(cascade.irr_atlases[curr_idx].image)
                .subresource_range(subresource),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                )
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(cascade.vis_atlases[curr_idx].image)
                .subresource_range(subresource),
        ];
        let mem_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::HOST,
            )
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::HOST_READ)];
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&mem_barrier)
            .image_memory_barriers(&post_barriers);
        // SAFETY: cmd is recording and images are valid.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };

        cascade.irr_atlases[curr_idx].layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        cascade.vis_atlases[curr_idx].layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        cascade.ping = curr_idx;
        cascade.history_valid = true;
        cascade.frame_index = cascade.frame_index.wrapping_add(1);
    }

    fn record_compute_barrier(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)];
        let dep = vk::DependencyInfo::default().memory_barriers(&barrier);
        // SAFETY: cmd is recording.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddgi_presets_match_vram_budget() {
        let std_cfg = DdgiCascadeConfig::standard_preset();
        assert_eq!(std_cfg.total_probes(), 2048);
        assert_eq!(std_cfg.irradiance_atlas_extent(), [2048, 64]);
        assert_eq!(std_cfg.visibility_atlas_extent(), [4096, 128]);
        let std_mib = std_cfg.vram_budget_bytes() as f64 / (1024.0 * 1024.0);
        assert!(
            (std_mib - 12.04).abs() < 0.15,
            "standard preset VRAM {std_mib:.2} MiB out of expected ~12.04 MiB"
        );

        let ci_cfg = DdgiCascadeConfig::lavapipe_ci_preset();
        assert_eq!(ci_cfg.total_probes(), 256);
        let ci_mib = ci_cfg.vram_budget_bytes() as f64 / (1024.0 * 1024.0);
        assert!(
            (ci_mib - 1.38).abs() < 0.05,
            "Lavapipe-CI preset VRAM {ci_mib:.2} MiB out of expected ~1.38 MiB"
        );
    }

    #[test]
    fn ddgi_toroidal_scroll_and_slice_marking() {
        let counts = [8, 4, 8];
        let next = compute_toroidal_scroll([0, 0, 0], [1, 0, -1], counts);
        assert_eq!(next, [1, 0, 7]);

        let mut meta = vec![
            DdgiProbeMetadata {
                offset_ws: [0.1, 0.2, 0.3],
                state_flags: DDGI_PROBE_STATE_ACTIVE,
            };
            256
        ];
        mark_newly_scrolled_probes(&mut meta, next, [1, 0, -1], counts);
        let newly_marked = meta
            .iter()
            .filter(|m| (m.state_flags & DDGI_PROBE_STATE_NEWLY_SCROLLED) != 0)
            .count();
        // Union of 1 slice in X (32 probes) and 1 slice in Z (32 probes) minus intersection (4 probes) = 60.
        assert_eq!(newly_marked, 60);
    }

    #[test]
    fn ddgi_octahedral_round_trip() {
        let dirs = [
            Vec3::X,
            -Vec3::X,
            Vec3::Y,
            -Vec3::Y,
            Vec3::Z,
            -Vec3::Z,
            Vec3::new(0.4, -0.7, 0.5).normalize(),
            Vec3::new(-0.8, 0.3, -0.5).normalize(),
        ];
        for d in dirs {
            let enc = ddgi_oct_encode_cpu(d);
            let dec = ddgi_oct_decode_cpu(enc);
            assert!(
                (dec - d).length() < 1e-4,
                "oct round-trip mismatch for {d:?}: got {dec:?}"
            );
        }
    }

    #[test]
    fn ddgi_part_attach_respects_primary_vs_secondary_viewport() {
        use unbound_3d_render::{
            CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        };
        let output_canvas = CanvasDesc {
            name: "output".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            lifetime: CanvasLifetime::Transient,
        };
        let part = DdgiPart::new(DdgiPassConfig {
            enabled: true,
            cascades: vec![DdgiCascadeConfig::lavapipe_ci_preset()],
        });
        let mut primary_plan = StrategyFramePlan::new(output_canvas.clone());
        let out_primary = part
            .attach(
                &mut primary_plan,
                0,
                true,
                CanvasId(0),
                CanvasId(1),
                CanvasId(2),
                CanvasId(3),
                BindlessBufferHandle::new(10),
                BindlessBufferHandle::new(11),
                BindlessBufferHandle::new(12),
                BindlessBufferHandle::new(13),
                BindlessBufferHandle::new(14),
            )
            .expect("attach primary");
        assert!(out_primary.is_primary_viewport);
        assert_eq!(primary_plan.passes.len(), 5);

        let mut secondary_plan = StrategyFramePlan::new(output_canvas);
        let out_secondary = part
            .attach(
                &mut secondary_plan,
                0,
                false,
                CanvasId(0),
                CanvasId(1),
                CanvasId(2),
                CanvasId(3),
                BindlessBufferHandle::new(10),
                BindlessBufferHandle::new(11),
                BindlessBufferHandle::new(12),
                BindlessBufferHandle::new(13),
                BindlessBufferHandle::new(14),
            )
            .expect("attach secondary");
        assert!(!out_secondary.is_primary_viewport);
        assert_eq!(secondary_plan.passes.len(), 0);
    }
}
