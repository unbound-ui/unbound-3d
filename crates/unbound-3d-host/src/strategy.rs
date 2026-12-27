use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ash::vk;
use ash::vk::Handle;
use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::render_graph::{InspectablePassEntry, PassInspectionTarget};
use unbound_3d_render::vk_helpers::{GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image};
use unbound_3d_render::{
    AsyncComputeDiagnostics, CanvasDimension, CanvasFormat, CanvasLifetime, CanvasUsage,
    CapturedCanvas, CompiledPipelineInfo, CompiledRenderGraph, CullingDiagnostics, DeviceContext,
    HistoryResetReason, LoadOp, OutputColorContract, PassCaptureTarget, PassCommand, PassDesc,
    PassExecutionContext, PassExecutionStats, PassKind, PassResourceAccess, PendingCaptureReadback,
    PipelineCacheLoadOutcome, RenderDiagnosticsSnapshot, RenderError, RenderGraphExecutor,
    RenderPassDiagnostics, RenderPassStatus, RenderResourceDiagnostics, RenderResult,
    RenderStrategy, ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineCache,
    ShaderPipelineCacheKey, ShaderPipelineDesc, ShaderPipelineHandle, SimpleDrawResourceTable,
    StrategyFramePlan, build_pipeline_layout, cache_store, record_dispatch_compute,
    record_draw_command, shader_binding_kind_to_vk,
};
use unbound_gpu::ViewportId;

pub use unbound_3d_pipelines::{
    DEFAULT_PBR_STRATEGY_NAME, DefaultPbrStrategy, PbrExecutionBackend,
};

use crate::shared_world_state::{ExternalCanvasBinding, SharedWorldStatePool};
use crate::{MAX_HOST_VIEWPORT_DIMENSION, sanitize_render_scale};

#[derive(Debug, Clone, Copy)]
pub struct StrategyExecutionRouting<'a> {
    pub viewport_id: ViewportId,
    pub viewport_role: ViewportRole,
    pub scene_domain_id: u64,
    pub world_state_pool: Option<&'a SharedWorldStatePool>,
}

impl<'a> StrategyExecutionRouting<'a> {
    #[must_use]
    pub const fn primary(
        viewport_id: ViewportId,
        scene_domain_id: u64,
        world_state_pool: Option<&'a SharedWorldStatePool>,
    ) -> Self {
        Self {
            viewport_id,
            viewport_role: ViewportRole::Primary,
            scene_domain_id,
            world_state_pool,
        }
    }

    #[must_use]
    pub const fn secondary(
        viewport_id: ViewportId,
        scene_domain_id: u64,
        world_state_pool: Option<&'a SharedWorldStatePool>,
    ) -> Self {
        Self {
            viewport_id,
            viewport_role: ViewportRole::Secondary,
            scene_domain_id,
            world_state_pool,
        }
    }

    #[must_use]
    pub const fn preview(
        viewport_id: ViewportId,
        scene_domain_id: u64,
        world_state_pool: Option<&'a SharedWorldStatePool>,
    ) -> Self {
        Self {
            viewport_id,
            viewport_role: ViewportRole::Preview,
            scene_domain_id,
            world_state_pool,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CanvasAllocKey {
    format: CanvasFormat,
    width: u32,
    height: u32,
    depth: u32,
    array_layers: u32,
    samples: u32,
    usage_bits: u32,
    lifetime: CanvasLifetime,
    is_cube: bool,
    is_3d: bool,
}

struct AllocatedViewportCanvas {
    key: CanvasAllocKey,
    image: GpuImage,
}

#[derive(Default)]
pub struct ViewportTransientCanvases {
    canvases: BTreeMap<String, AllocatedViewportCanvas>,
    retired_images: Vec<(u64, GpuImage)>,
}

impl ViewportTransientCanvases {
    pub fn reclaim_retired(&mut self, device: &ash::Device, completed_generation: u64) {
        let mut idx = 0;
        while idx < self.retired_images.len() {
            if self.retired_images[idx].0 <= completed_generation {
                let (_, mut img) = self.retired_images.swap_remove(idx);
                img.destroy(device);
            } else {
                idx += 1;
            }
        }
    }

    pub fn retire_all(&mut self, frame_index: u64) {
        for (_, entry) in core::mem::take(&mut self.canvases) {
            self.retired_images.push((frame_index, entry.image));
        }
    }

    pub fn sync_plan(
        &mut self,
        ctx: &DeviceContext,
        plan: &StrategyFramePlan,
        extent: (u32, u32),
        render_scale: f32,
        frame_index: u64,
        completed_generation: u64,
    ) -> RenderResult<()> {
        if extent.0 == 0
            || extent.1 == 0
            || extent.0 > MAX_HOST_VIEWPORT_DIMENSION
            || extent.1 > MAX_HOST_VIEWPORT_DIMENSION
        {
            return Err(RenderError::InvalidInput(format!(
                "viewport extent {}x{} out of valid bounds (1..={})",
                extent.0, extent.1, MAX_HOST_VIEWPORT_DIMENSION
            )));
        }
        self.reclaim_retired(&ctx.device, completed_generation);
        let scale = sanitize_render_scale(render_scale);
        let scaled_w =
            (((extent.0 as f64) * (scale as f64)).round() as u64).clamp(1, u32::MAX as u64) as u32;
        let scaled_h =
            (((extent.1 as f64) * (scale as f64)).round() as u64).clamp(1, u32::MAX as u64) as u32;

        let mut desired_names = BTreeMap::new();
        for (idx, desc) in plan.canvases.iter().enumerate() {
            if idx == plan.output_canvas.raw() as usize {
                continue;
            }
            let (width, height) = desc.extent.resolve(scaled_w, scaled_h);
            let (depth, array_layers, is_cube, is_3d) = match desc.dimension {
                CanvasDimension::D2 => (1, 1, false, false),
                CanvasDimension::D2Array { layers } => (1, layers.max(1), false, false),
                CanvasDimension::D3 { depth } => (depth.max(1), 1, false, true),
                CanvasDimension::Cube => (1, 6, true, false),
                CanvasDimension::CubeArray { layers } => {
                    let cube_faces = layers.max(1).saturating_mul(6);
                    (1, cube_faces, true, false)
                }
            };
            let key = CanvasAllocKey {
                format: desc.format,
                width,
                height,
                depth,
                array_layers,
                samples: u32::from(desc.msaa_samples.max(1)),
                usage_bits: desc.usage.0,
                lifetime: desc.lifetime,
                is_cube,
                is_3d,
            };
            desired_names.insert(desc.name.clone(), key);
        }

        let stale_names: Vec<String> = self
            .canvases
            .keys()
            .filter(|name| !desired_names.contains_key(*name))
            .cloned()
            .collect();
        for name in stale_names {
            if let Some(old) = self.canvases.remove(&name) {
                self.retired_images.push((frame_index, old.image));
            }
        }

        for (name, key) in desired_names {
            let needs_alloc = match self.canvases.get(&name) {
                Some(existing) => existing.key != key,
                None => true,
            };
            if needs_alloc {
                let image = allocate_canvas_image(ctx, &key)?;
                if let Some(old) = self
                    .canvases
                    .insert(name, AllocatedViewportCanvas { key, image })
                {
                    self.retired_images.push((frame_index, old.image));
                }
            }
        }

        Ok(())
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.canvases.values().map(|c| c.image.size).sum()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.canvases.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.canvases.is_empty()
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        for (_, mut entry) in core::mem::take(&mut self.canvases) {
            entry.image.destroy(device);
        }
        for (_, mut img) in core::mem::take(&mut self.retired_images) {
            img.destroy(device);
        }
    }
}

fn allocate_canvas_image(ctx: &DeviceContext, key: &CanvasAllocKey) -> RenderResult<GpuImage> {
    let vk_format = canvas_format_to_vk(key.format);
    let usage = canvas_usage_to_vk(CanvasUsage(key.usage_bits), key.format);
    if key.is_3d {
        return GpuImage::new_3d(ctx, key.width, key.height, key.depth, 1, vk_format, usage);
    }
    let samples = ctx.resolve_msaa_samples(key.samples);
    let aspect = if key.format.is_depth_stencil() {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    };
    let (view_type, flags) = if key.is_cube {
        if key.array_layers > 6 {
            (
                vk::ImageViewType::CUBE_ARRAY,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            )
        } else {
            (
                vk::ImageViewType::CUBE,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            )
        }
    } else if key.array_layers > 1 {
        (
            vk::ImageViewType::TYPE_2D_ARRAY,
            vk::ImageCreateFlags::empty(),
        )
    } else {
        (vk::ImageViewType::TYPE_2D, vk::ImageCreateFlags::empty())
    };
    GpuImage::new(
        ctx,
        ImageDesc {
            width: key.width,
            height: key.height,
            mip_levels: 1,
            array_layers: key.array_layers,
            samples,
            format: vk_format,
            usage,
            view_type,
            flags,
            aspect,
        },
    )
}

pub(crate) fn canvas_format_to_vk(format: CanvasFormat) -> vk::Format {
    match format {
        CanvasFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        CanvasFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        CanvasFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        CanvasFormat::Bgra8Srgb => vk::Format::B8G8R8A8_SRGB,
        CanvasFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        CanvasFormat::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
        CanvasFormat::R16Float => vk::Format::R16_SFLOAT,
        CanvasFormat::R32Float => vk::Format::R32_SFLOAT,
        CanvasFormat::Rg16Float => vk::Format::R16G16_SFLOAT,
        CanvasFormat::Rg32Float => vk::Format::R32G32_SFLOAT,
        CanvasFormat::R8Unorm => vk::Format::R8_UNORM,
        CanvasFormat::R32Uint => vk::Format::R32_UINT,
        CanvasFormat::D32Float => vk::Format::D32_SFLOAT,
        CanvasFormat::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        CanvasFormat::D32FloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
    }
}

fn canvas_usage_to_vk(usage: CanvasUsage, format: CanvasFormat) -> vk::ImageUsageFlags {
    let mut flags = vk::ImageUsageFlags::empty();
    if usage.contains(CanvasUsage::COLOR_ATTACHMENT) && !format.is_depth_stencil() {
        flags |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if usage.contains(CanvasUsage::DEPTH_STENCIL_ATTACHMENT) && format.is_depth_stencil() {
        flags |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if usage.contains(CanvasUsage::SAMPLED) {
        flags |= vk::ImageUsageFlags::SAMPLED;
    }
    if usage.contains(CanvasUsage::STORAGE) && !format.is_depth_stencil() {
        flags |= vk::ImageUsageFlags::STORAGE;
    }
    if usage.contains(CanvasUsage::TRANSFER_SRC) {
        flags |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if usage.contains(CanvasUsage::TRANSFER_DST) {
        flags |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    if flags.is_empty() {
        if format.is_depth_stencil() {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED
        }
    } else {
        flags
    }
}

pub(crate) fn validate_strategy_output_contract(
    strategy: &dyn RenderStrategy,
    plan: &StrategyFramePlan,
) -> RenderResult<()> {
    if strategy.output_color_contract() != OutputColorContract::SrgbEncodedUnorm8 {
        return Err(RenderError::InvalidInput(format!(
            "strategy '{}' violates host SrgbEncodedUnorm8 output color contract",
            strategy.name()
        )));
    }
    let Some(output_canvas) = plan.canvases.get(plan.output_canvas.raw() as usize) else {
        return Err(RenderError::InvalidInput(format!(
            "strategy '{}' output canvas {} is out of bounds",
            strategy.name(),
            plan.output_canvas.raw()
        )));
    };
    if output_canvas.format != CanvasFormat::Rgba8Unorm {
        return Err(RenderError::InvalidInput(format!(
            "strategy '{}' output canvas '{}' must use CanvasFormat::Rgba8Unorm for SrgbEncodedUnorm8 contract, got {:?}",
            strategy.name(),
            output_canvas.name,
            output_canvas.format
        )));
    }
    Ok(())
}

#[inline]
#[must_use]
pub(crate) fn linear_to_srgb_channel(linear: f32) -> f32 {
    if !linear.is_finite() {
        return 0.0;
    }
    let c = linear.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[must_use]
pub(crate) fn extract_output_clear_color_srgb(
    plan: &StrategyFramePlan,
    fallback_linear: [f32; 4],
) -> [f32; 4] {
    let mut chosen = fallback_linear;
    'passes: for pass in plan.passes.iter().rev() {
        for att in &pass.color_attachments {
            if att.canvas == plan.output_canvas
                && let LoadOp::Clear(rgba) = att.load_op
            {
                chosen = rgba;
                break 'passes;
            }
        }
    }
    [
        linear_to_srgb_channel(chosen[0]),
        linear_to_srgb_channel(chosen[1]),
        linear_to_srgb_channel(chosen[2]),
        if chosen[3].is_finite() {
            chosen[3].clamp(0.0, 1.0)
        } else {
            1.0
        },
    ]
}

#[must_use]
pub(crate) fn build_strategy_diagnostics(
    plan: &StrategyFramePlan,
    viewport_width: u32,
    viewport_height: u32,
    render_scale: f32,
    vram_bytes: u64,
) -> RenderDiagnosticsSnapshot {
    let scale = sanitize_render_scale(render_scale);
    let scaled_w = (((viewport_width as f64) * (scale as f64)).round() as u64)
        .clamp(1, u32::MAX as u64) as u32;
    let scaled_h = (((viewport_height as f64) * (scale as f64)).round() as u64)
        .clamp(1, u32::MAX as u64) as u32;

    let passes: Vec<RenderPassDiagnostics> = plan
        .passes
        .iter()
        .enumerate()
        .map(|(idx, pass)| {
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            for binding in &pass.accesses {
                let Some(canvas) = plan.canvases.get(binding.canvas.raw() as usize) else {
                    continue;
                };
                match binding.access {
                    PassResourceAccess::SampledRead
                    | PassResourceAccess::DepthStencilRead
                    | PassResourceAccess::StorageRead
                    | PassResourceAccess::TransferSrc
                    | PassResourceAccess::HistoryPreviousRead => {
                        reads.push(canvas.name.clone());
                    }
                    PassResourceAccess::ColorAttachmentWrite
                    | PassResourceAccess::DepthStencilWrite
                    | PassResourceAccess::StorageWrite
                    | PassResourceAccess::TransferDst => {
                        writes.push(canvas.name.clone());
                    }
                    PassResourceAccess::StorageReadWrite => {
                        reads.push(canvas.name.clone());
                        writes.push(canvas.name.clone());
                    }
                }
            }
            RenderPassDiagnostics {
                name: pass.name.clone(),
                execution_order: Some(idx as u32),
                status: RenderPassStatus::Executed,
                reads,
                writes,
                draw_calls: pass.commands.len() as u32,
                triangles: 0,
                cpu_record_time_us: 0,
            }
        })
        .collect();

    let resources: Vec<RenderResourceDiagnostics> = plan
        .canvases
        .iter()
        .enumerate()
        .map(|(idx, canvas)| {
            let mut first_pass: Option<u32> = None;
            let mut last_pass: Option<u32> = None;
            for (pass_idx, pass) in plan.passes.iter().enumerate() {
                if pass.accesses.iter().any(|b| b.canvas.raw() as usize == idx) {
                    let order = pass_idx as u32;
                    first_pass = Some(first_pass.map_or(order, |prev| prev.min(order)));
                    last_pass = Some(last_pass.map_or(order, |prev| prev.max(order)));
                }
            }
            RenderResourceDiagnostics {
                name: canvas.name.clone(),
                imported: idx == plan.output_canvas.raw() as usize
                    || canvas.lifetime == CanvasLifetime::History,
                first_pass,
                last_pass,
                aliased: false,
                culled: first_pass.is_none(),
            }
        })
        .collect();

    let executed_pass_count = passes.len() as u32;
    let draw_calls: u32 = passes.iter().map(|p| p.draw_calls).sum();
    let shadow_resolution = plan.infer_shadow_resolution(viewport_width, viewport_height);

    RenderDiagnosticsSnapshot {
        passes,
        resources,
        executed_pass_count,
        culled_pass_count: 0,
        draw_calls,
        triangles: 0,
        culling: CullingDiagnostics::default(),
        vram_bytes,
        shadow_resolution,
        hdr_extent: Some((scaled_w, scaled_h)),
        target_extent: Some((viewport_width, viewport_height)),
        msaa_samples: 1,
        cpu_record_time_us: 0,
    }
}

#[rustfmt::skip]
const BLIT_PRESENT_VERT_SPV: &[u32] = &[
    0x0723_0203, 0x0001_0600, 0x0028_0000, 0x0000_0026, 0x0000_0000, 0x0002_0011, 0x0000_114b, 0x0002_0011,
    0x0000_0001, 0x0003_000e, 0x0000_0000, 0x0000_0001, 0x0009_000f, 0x0000_0000, 0x0000_0001, 0x6e69_616d,
    0x0000_0000, 0x0000_0002, 0x0000_0003, 0x0000_0004, 0x0000_0005, 0x0003_0003, 0x0000_000b, 0x0000_0001,
    0x0003_0005, 0x0000_0006, 0x0000_0070, 0x0008_0005, 0x0000_0003, 0x7274_6e65, 0x696f_5079, 0x6150_746e,
    0x5f6d_6172, 0x6e69_616d, 0x0076_752e, 0x0004_0005, 0x0000_0001, 0x6e69_616d, 0x0000_0000, 0x0004_0047,
    0x0000_0005, 0x0000_000b, 0x0000_1148, 0x0004_0047, 0x0000_0004, 0x0000_000b, 0x0000_002a, 0x0004_0047,
    0x0000_0002, 0x0000_000b, 0x0000_0000, 0x0004_0047, 0x0000_0003, 0x0000_001e, 0x0000_0000, 0x0002_0013,
    0x0000_0007, 0x0003_0021, 0x0000_0008, 0x0000_0007, 0x0003_0016, 0x0000_0009, 0x0000_0020, 0x0004_0017,
    0x0000_000a, 0x0000_0009, 0x0000_0004, 0x0004_0017, 0x0000_000b, 0x0000_0009, 0x0000_0002, 0x0004_0015,
    0x0000_000c, 0x0000_0020, 0x0000_0001, 0x0004_0020, 0x0000_000d, 0x0000_0001, 0x0000_000c, 0x0004_0015,
    0x0000_000e, 0x0000_0020, 0x0000_0000, 0x0002_0014, 0x0000_000f, 0x0004_002b, 0x0000_000e, 0x0000_0010,
    0x0000_0001, 0x0004_002b, 0x0000_0009, 0x0000_0011, 0xbf80_0000, 0x0004_002b, 0x0000_0009, 0x0000_0012,
    0x4040_0000, 0x0004_002b, 0x0000_000e, 0x0000_0013, 0x0000_0002, 0x0004_002b, 0x0000_0009, 0x0000_0014,
    0x0000_0000, 0x0004_002b, 0x0000_0009, 0x0000_0015, 0x3f80_0000, 0x0004_002b, 0x0000_0009, 0x0000_0016,
    0x3f00_0000, 0x0004_0020, 0x0000_0017, 0x0000_0003, 0x0000_000a, 0x0004_0020, 0x0000_0018, 0x0000_0003,
    0x0000_000b, 0x0004_003b, 0x0000_000d, 0x0000_0005, 0x0000_0001, 0x0004_003b, 0x0000_000d, 0x0000_0004,
    0x0000_0001, 0x0004_003b, 0x0000_0017, 0x0000_0002, 0x0000_0003, 0x0004_003b, 0x0000_0018, 0x0000_0003,
    0x0000_0003, 0x0005_002c, 0x0000_000b, 0x0000_0019, 0x0000_0016, 0x0000_0016, 0x0005_0036, 0x0000_0007,
    0x0000_0001, 0x0000_0000, 0x0000_0008, 0x0002_00f8, 0x0000_001a, 0x0004_003d, 0x0000_000c, 0x0000_001b,
    0x0000_0005, 0x0004_003d, 0x0000_000c, 0x0000_001c, 0x0000_0004, 0x0005_0082, 0x0000_000c, 0x0000_001d,
    0x0000_001c, 0x0000_001b, 0x0004_007c, 0x0000_000e, 0x0000_001e, 0x0000_001d, 0x0005_00aa, 0x0000_000f,
    0x0000_001f, 0x0000_001e, 0x0000_0010, 0x0006_00a9, 0x0000_0009, 0x0000_0020, 0x0000_001f, 0x0000_0012,
    0x0000_0011, 0x0005_00aa, 0x0000_000f, 0x0000_0021, 0x0000_001e, 0x0000_0013, 0x0006_00a9, 0x0000_0009,
    0x0000_0022, 0x0000_0021, 0x0000_0012, 0x0000_0011, 0x0005_0050, 0x0000_000b, 0x0000_0006, 0x0000_0020,
    0x0000_0022, 0x0006_0050, 0x0000_000a, 0x0000_0023, 0x0000_0006, 0x0000_0014, 0x0000_0015, 0x0005_008e,
    0x0000_000b, 0x0000_0024, 0x0000_0006, 0x0000_0016, 0x0005_0081, 0x0000_000b, 0x0000_0025, 0x0000_0024,
    0x0000_0019, 0x0003_003e, 0x0000_0002, 0x0000_0023, 0x0003_003e, 0x0000_0003, 0x0000_0025, 0x0001_00fd,
    0x0001_0038,
];

#[rustfmt::skip]
const BLIT_PRESENT_FRAG_SPV: &[u32] = &[
    0x0723_0203, 0x0001_0600, 0x0028_0000, 0x0000_0018, 0x0000_0000, 0x0002_0011, 0x0000_0001, 0x0003_000e,
    0x0000_0000, 0x0000_0001, 0x0009_000f, 0x0000_0004, 0x0000_0001, 0x6e69_616d, 0x0000_0000, 0x0000_0002,
    0x0000_0003, 0x0000_0004, 0x0000_0005, 0x0003_0010, 0x0000_0001, 0x0000_0007, 0x0003_0003, 0x0000_000b,
    0x0000_0001, 0x0003_0005, 0x0000_0005, 0x0000_7675, 0x0004_0005, 0x0000_0002, 0x5f63_7273, 0x0078_6574,
    0x0005_0005, 0x0000_0003, 0x5f63_7273, 0x706d_6173, 0x0072_656c, 0x0005_0005, 0x0000_0006, 0x6173_5f5f,
    0x656c_706d, 0x0000_0064, 0x0008_0005, 0x0000_0004, 0x7274_6e65, 0x696f_5079, 0x6150_746e, 0x5f6d_6172,
    0x6e69_616d, 0x0000_0000, 0x0004_0005, 0x0000_0001, 0x6e69_616d, 0x0000_0000, 0x0004_0047, 0x0000_0005,
    0x0000_001e, 0x0000_0000, 0x0004_0047, 0x0000_0002, 0x0000_0021, 0x0000_0000, 0x0004_0047, 0x0000_0002,
    0x0000_0022, 0x0000_0000, 0x0004_0047, 0x0000_0003, 0x0000_0021, 0x0000_0001, 0x0004_0047, 0x0000_0003,
    0x0000_0022, 0x0000_0000, 0x0004_0047, 0x0000_0004, 0x0000_001e, 0x0000_0000, 0x0002_0013, 0x0000_0007,
    0x0003_0021, 0x0000_0008, 0x0000_0007, 0x0003_0016, 0x0000_0009, 0x0000_0020, 0x0004_0017, 0x0000_000a,
    0x0000_0009, 0x0000_0002, 0x0004_0020, 0x0000_000b, 0x0000_0001, 0x0000_000a, 0x0009_0019, 0x0000_000c,
    0x0000_0009, 0x0000_0001, 0x0000_0002, 0x0000_0000, 0x0000_0000, 0x0000_0001, 0x0000_0000, 0x0004_0020,
    0x0000_000d, 0x0000_0000, 0x0000_000c, 0x0002_001a, 0x0000_000e, 0x0004_0020, 0x0000_000f, 0x0000_0000,
    0x0000_000e, 0x0003_001b, 0x0000_0010, 0x0000_000c, 0x0004_0017, 0x0000_0011, 0x0000_0009, 0x0000_0004,
    0x0004_0020, 0x0000_0012, 0x0000_0003, 0x0000_0011, 0x0004_003b, 0x0000_000b, 0x0000_0005, 0x0000_0001,
    0x0004_003b, 0x0000_000d, 0x0000_0002, 0x0000_0000, 0x0004_003b, 0x0000_000f, 0x0000_0003, 0x0000_0000,
    0x0004_003b, 0x0000_0012, 0x0000_0004, 0x0000_0003, 0x0005_0036, 0x0000_0007, 0x0000_0001, 0x0000_0000,
    0x0000_0008, 0x0002_00f8, 0x0000_0013, 0x0004_003d, 0x0000_000a, 0x0000_0014, 0x0000_0005, 0x0004_003d,
    0x0000_000c, 0x0000_0015, 0x0000_0002, 0x0004_003d, 0x0000_000e, 0x0000_0016, 0x0000_0003, 0x0005_0056,
    0x0000_0010, 0x0000_0017, 0x0000_0015, 0x0000_0016, 0x0006_0057, 0x0000_0011, 0x0000_0006, 0x0000_0017,
    0x0000_0014, 0x0000_0000, 0x0003_003e, 0x0000_0004, 0x0000_0006, 0x0001_00fd, 0x0001_0038,
];

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CustomLayoutCacheKey {
    set0_bindings: Vec<(u32, u8, u32, u32)>,
    push_constant_size: u32,
    push_constant_stages_raw: u32,
}

struct CachedCustomLayout {
    set0_layout: Option<vk::DescriptorSetLayout>,
    pipeline_layout: vk::PipelineLayout,
    sorted_bindings: Vec<ShaderBindingDesc>,
}

pub(crate) fn enumerate_plan_inspectable_passes(
    plan: &StrategyFramePlan,
    extent: (u32, u32),
) -> RenderResult<Vec<InspectablePassEntry>> {
    let compiled = CompiledRenderGraph::from_strategy_plan(
        plan,
        extent.0.max(1),
        extent.1.max(1),
        &BTreeMap::new(),
    )?;
    Ok(compiled.enumerate_inspectable_passes(plan))
}

struct PendingHostCapture {
    request_id: u64,
    frame_index: u64,
    pending: PendingCaptureReadback,
}

#[derive(Debug, Clone)]
struct ActivePipelineEntry {
    cache_key: ShaderPipelineCacheKey,
    layout_key: CustomLayoutCacheKey,
}

pub struct CustomStrategyRunner {
    ctx: DeviceContext,
    executor: RenderGraphExecutor,
    pipeline_cache: ShaderPipelineCache,
    present_sampler: vk::Sampler,
    layouts: BTreeMap<CustomLayoutCacheKey, CachedCustomLayout>,
    retired_pools: Vec<(u64, vk::DescriptorPool)>,
    pending_captures: Vec<PendingHostCapture>,
    active_pipelines: BTreeMap<usize, ActivePipelineEntry>,
    present_set_layout: vk::DescriptorSetLayout,
    present_pipeline_layout: vk::PipelineLayout,
    present_pipelines: BTreeMap<(vk::Format, vk::Format, vk::SampleCountFlags), vk::Pipeline>,
    last_output_view: Option<vk::ImageView>,
}

impl CustomStrategyRunner {
    pub fn new(ctx: DeviceContext) -> RenderResult<Self> {
        Self::new_with_pipeline_cache_path(ctx, None)
    }

    pub fn new_with_pipeline_cache_path(
        ctx: DeviceContext,
        cache_path: Option<&Path>,
    ) -> RenderResult<Self> {
        let mut executor = RenderGraphExecutor::new(ctx.clone());
        let pipeline_cache = if let Some(path) = cache_path {
            let bytes = std::fs::read(path).unwrap_or_default();
            ShaderPipelineCache::new_with_persisted_bytes(&ctx, &bytes)?
        } else {
            ShaderPipelineCache::new(&ctx.device)?
        };
        executor.set_pipeline_cache(pipeline_cache.vk_pipeline_cache());

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod(1.0);
        let present_sampler = unsafe { ctx.device.create_sampler(&sampler_info, None)? };

        let present_bindings = [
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
        let set_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&present_bindings);
        let present_set_layout = match unsafe {
            ctx.device
                .create_descriptor_set_layout(&set_layout_info, None)
        } {
            Ok(layout) => layout,
            Err(err) => {
                unsafe {
                    ctx.device.destroy_sampler(present_sampler, None);
                }
                return Err(err.into());
            }
        };

        let present_pipeline_layout = match build_pipeline_layout(
            &ctx.device,
            std::slice::from_ref(&present_set_layout),
            0,
            vk::ShaderStageFlags::empty(),
        ) {
            Ok(layout) => layout,
            Err(err) => {
                unsafe {
                    ctx.device
                        .destroy_descriptor_set_layout(present_set_layout, None);
                    ctx.device.destroy_sampler(present_sampler, None);
                }
                return Err(err);
            }
        };

        Ok(Self {
            ctx,
            executor,
            pipeline_cache,
            present_sampler,
            layouts: BTreeMap::new(),
            retired_pools: Vec::new(),
            pending_captures: Vec::new(),
            active_pipelines: BTreeMap::new(),
            present_set_layout,
            present_pipeline_layout,
            present_pipelines: BTreeMap::new(),
            last_output_view: None,
        })
    }

    pub(crate) fn set_active_inspection(
        &mut self,
        target: Option<PassInspectionTarget>,
    ) -> RenderResult<()> {
        self.executor.set_active_inspection(target)
    }

    pub(crate) fn reclaim_retired(&mut self, completed_generation: u64) {
        let device = &self.ctx.device;
        let mut idx = 0;
        while idx < self.retired_pools.len() {
            if self.retired_pools[idx].0 <= completed_generation {
                let (_, pool) = self.retired_pools.swap_remove(idx);
                unsafe {
                    device.destroy_descriptor_pool(pool, None);
                }
            } else {
                idx += 1;
            }
        }
        let _ = self.pipeline_cache.reclaim_retired_pipelines(device);
    }

    pub(crate) fn drain_completed_captures(
        &mut self,
        completed_generation: u64,
    ) -> Vec<(u64, u64, RenderResult<CapturedCanvas>)> {
        let mut completed = Vec::new();
        let mut idx = 0;
        while idx < self.pending_captures.len() {
            if self.pending_captures[idx].frame_index <= completed_generation {
                let entry = self.pending_captures.remove(idx);
                let result = entry.pending.read_and_destroy(&self.ctx.device);
                completed.push((entry.request_id, entry.frame_index, result));
            } else {
                idx += 1;
            }
        }
        completed
    }

    pub fn drain_all_captures_idle(&mut self) -> Vec<(u64, u64, RenderResult<CapturedCanvas>)> {
        let drained = core::mem::take(&mut self.pending_captures);
        drained
            .into_iter()
            .map(|entry| {
                let result = entry.pending.read_and_destroy(&self.ctx.device);
                (entry.request_id, entry.frame_index, result)
            })
            .collect()
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.executor.vram_bytes()
    }

    #[must_use]
    pub const fn pipeline_cache_load_outcome(&self) -> PipelineCacheLoadOutcome {
        self.pipeline_cache.load_outcome()
    }

    pub fn save_pipeline_cache_to_path(&self, path: &Path) -> RenderResult<()> {
        let bytes = self.pipeline_cache.export_persisted_bytes(&self.ctx)?;
        cache_store::save_pipeline_cache_atomic(path, &bytes).map_err(|err| {
            RenderError::InvalidInput(format!(
                "failed to save pipeline cache to {}: {err}",
                path.display()
            ))
        })
    }

    #[must_use]
    pub const fn async_compute_diagnostics(&self) -> AsyncComputeDiagnostics {
        self.executor.async_compute_diagnostics(true)
    }

    pub(crate) fn clear_last_output(&mut self) {
        self.last_output_view = None;
    }

    #[must_use]
    pub(crate) const fn is_history_valid(&self) -> bool {
        self.executor.is_history_valid()
    }

    pub(crate) fn invalidate_history(&mut self, reason: HistoryResetReason) {
        self.executor.invalidate_history(reason);
    }

    pub(crate) fn reset_strategy_state(&mut self, reason: HistoryResetReason) {
        self.active_pipelines.clear();
        self.last_output_view = None;
        self.executor.invalidate_history(reason);
    }

    fn resolve_fallback_pipeline(
        &mut self,
        p_idx: usize,
        base_desc: &ShaderPipelineDesc,
    ) -> RenderResult<(CompiledPipelineInfo, CustomLayoutCacheKey)> {
        if let Some(prev) = self.active_pipelines.get(&p_idx).cloned()
            && let Some(prev_cached) = self.layouts.get(&prev.layout_key)
            && let Some(prev_info) = self
                .pipeline_cache
                .lookup(prev.cache_key, prev_cached.pipeline_layout)
        {
            return Ok((prev_info, prev.layout_key));
        }
        let base_key = self.ensure_layout(base_desc)?;
        let base_layout = self.layouts[&base_key].pipeline_layout;
        let fallback = self
            .pipeline_cache
            .get_or_create(&self.ctx, base_desc, base_layout)?;
        self.active_pipelines.insert(
            p_idx,
            ActivePipelineEntry {
                cache_key: base_desc.cache_key(),
                layout_key: base_key.clone(),
            },
        );
        Ok((fallback, base_key))
    }

    #[expect(clippy::too_many_arguments)]
    pub fn execute_plan(
        &mut self,
        cmd: vk::CommandBuffer,
        plan: &StrategyFramePlan,
        extent: (u32, u32),
        resource_table: &SimpleDrawResourceTable,
        captures: &[(u64, PassCaptureTarget)],
        shader_overrides: &BTreeMap<String, ShaderModuleDesc>,
        frame_index: u64,
        completed_generation: u64,
        routing: Option<StrategyExecutionRouting<'_>>,
    ) -> RenderResult<(RenderDiagnosticsSnapshot, Option<String>)> {
        self.reclaim_retired(completed_generation);
        self.last_output_view = None;

        if extent.0 == 0
            || extent.1 == 0
            || extent.0 > MAX_HOST_VIEWPORT_DIMENSION
            || extent.1 > MAX_HOST_VIEWPORT_DIMENSION
        {
            return Err(RenderError::InvalidInput(format!(
                "custom strategy extent {}x{} out of valid bounds (1..={})",
                extent.0, extent.1, MAX_HOST_VIEWPORT_DIMENSION
            )));
        }

        let output_desc = plan
            .canvases
            .get(plan.output_canvas.raw() as usize)
            .ok_or_else(|| {
                RenderError::InvalidInput("strategy output_canvas handle out of bounds".to_owned())
            })?;
        if !output_desc.usage.contains(CanvasUsage::SAMPLED) {
            return Err(RenderError::InvalidInput(format!(
                "custom strategy output canvas '{}' must include CanvasUsage::SAMPLED for host presentation",
                output_desc.name
            )));
        }

        self.active_pipelines
            .retain(|&idx, _| idx < plan.pipelines.len());

        let mut compiled_pipelines: Vec<CompiledPipelineInfo> =
            Vec::with_capacity(plan.pipelines.len());
        let mut layout_keys: Vec<CustomLayoutCacheKey> = Vec::with_capacity(plan.pipelines.len());
        let mut hot_swap_warnings: Vec<String> = Vec::new();

        for (p_idx, desc) in plan.pipelines.iter().enumerate() {
            let (effective_desc, had_override, override_warning) =
                apply_shader_overrides_checked(desc, shader_overrides);
            if let Some(warn) = override_warning {
                hot_swap_warnings.push(format!("pipeline #{p_idx} override rejected: {warn}"));
            }

            let prev_entry = self.active_pipelines.get(&p_idx).cloned();
            let (info, resolved_key) = match self.ensure_layout(&effective_desc) {
                Ok(key) => {
                    let layout = self.layouts[&key].pipeline_layout;
                    let desired_cache_key = effective_desc.cache_key();
                    if let Some(prev) = prev_entry
                        && prev.cache_key != desired_cache_key
                    {
                        match self.pipeline_cache.try_hot_swap_pipeline(
                            &self.ctx,
                            prev.cache_key,
                            layout,
                            &effective_desc,
                            None,
                        ) {
                            Ok(swapped) => {
                                self.active_pipelines.insert(
                                    p_idx,
                                    ActivePipelineEntry {
                                        cache_key: desired_cache_key,
                                        layout_key: key.clone(),
                                    },
                                );
                                (swapped.active, key)
                            }
                            Err(err) => {
                                hot_swap_warnings.push(format!(
                                    "pipeline #{p_idx} hot-swap failed (retained previous PSO): {err}"
                                ));
                                self.resolve_fallback_pipeline(p_idx, desc)?
                            }
                        }
                    } else {
                        match self
                            .pipeline_cache
                            .get_or_create(&self.ctx, &effective_desc, layout)
                        {
                            Ok(compiled) => {
                                self.active_pipelines.insert(
                                    p_idx,
                                    ActivePipelineEntry {
                                        cache_key: desired_cache_key,
                                        layout_key: key.clone(),
                                    },
                                );
                                (compiled, key)
                            }
                            Err(err) if had_override => {
                                hot_swap_warnings.push(format!(
                                    "pipeline #{p_idx} override compile failed (fell back to base PSO): {err}"
                                ));
                                self.resolve_fallback_pipeline(p_idx, desc)?
                            }
                            Err(err) => return Err(err),
                        }
                    }
                }
                Err(err) if had_override || prev_entry.is_some() => {
                    hot_swap_warnings.push(format!(
                        "pipeline #{p_idx} layout reflection failed (retained previous PSO): {err}"
                    ));
                    self.resolve_fallback_pipeline(p_idx, desc)?
                }
                Err(err) => return Err(err),
            };
            compiled_pipelines.push(info);
            layout_keys.push(resolved_key);
        }

        let hot_swap_warning = if hot_swap_warnings.is_empty() {
            None
        } else {
            Some(hot_swap_warnings.join("; "))
        };

        let present_sampler = self.present_sampler;
        let layouts_ref = &self.layouts;
        let output_id = plan.output_canvas;
        let device_raw = self.ctx.device.handle().as_raw();
        let external_bindings: Vec<(
            unbound_3d_render::CanvasId,
            unbound_3d_render::ResolvedCanvas,
        )> = routing
            .and_then(|r| {
                r.world_state_pool.map(|pool| {
                    pool.resolve_plan_external_bindings(
                        device_raw,
                        r.scene_domain_id,
                        r.viewport_role,
                        plan,
                    )
                    .into_iter()
                    .map(|(canvas_id, b)| (canvas_id, b.to_resolved_canvas()))
                    .collect()
                })
            })
            .unwrap_or_default();
        let should_publish_world_state =
            routing.is_some_and(|r| r.viewport_role.is_primary() && r.world_state_pool.is_some());
        let publisher_viewport_id = routing.map(|r| r.viewport_id);
        let mut published_bindings: BTreeMap<String, ExternalCanvasBinding> = BTreeMap::new();
        let mut frame_pools: Vec<vk::DescriptorPool> = Vec::new();
        let mut output_image: Option<(vk::Image, vk::ImageView, PassResourceAccess)> = None;
        let capture_targets: Vec<PassCaptureTarget> =
            captures.iter().map(|(_, target)| target.clone()).collect();
        let inspection_active = self.executor.active_inspection().is_some();

        let snap_res = self.executor.execute_plan_with_captures(
            cmd,
            plan,
            extent.0,
            extent.1,
            &external_bindings,
            &capture_targets,
            |pass_ctx| {
                let Some(pass_desc) = pass_ctx.pass_desc else {
                    return Ok(PassExecutionStats::default());
                };
                let stats = record_custom_pass_commands(
                    pass_ctx,
                    pass_desc,
                    &compiled_pipelines,
                    &layout_keys,
                    layouts_ref,
                    resource_table,
                    present_sampler,
                    &mut frame_pools,
                )?;
                for binding in &pass_desc.accesses {
                    if binding.canvas == output_id
                        && binding.access.is_write()
                        && let Some(resolved) = pass_ctx.canvas(output_id)
                    {
                        output_image =
                            Some((resolved.image, resolved.sampled_view, binding.access));
                    } else if should_publish_world_state
                        && binding.canvas != output_id
                        && binding.access.is_write()
                        && let Some(desc) = plan.canvases.get(binding.canvas.raw() as usize)
                        && let Some(resolved) = pass_ctx.canvas(binding.canvas)
                    {
                        published_bindings.insert(
                            desc.name.clone(),
                            ExternalCanvasBinding::from_resolved_canvas(
                                desc.name.clone(),
                                resolved,
                                frame_index,
                                publisher_viewport_id,
                            ),
                        );
                    }
                }
                Ok(stats)
            },
        );

        for pool in frame_pools {
            self.retired_pools.push((frame_index, pool));
        }

        let (snap, pending_readbacks) = match snap_res {
            Ok(result) => result,
            Err(err) => {
                if should_publish_world_state
                    && let Some(r) = routing
                    && let Some(pool) = r.world_state_pool
                {
                    let _ = pool.invalidate_publisher(device_raw, r.scene_domain_id, r.viewport_id);
                }
                return Err(err);
            }
        };
        if should_publish_world_state
            && let Some(r) = routing
            && let Some(pool) = r.world_state_pool
        {
            pool.replace_publisher_canvases(
                device_raw,
                r.scene_domain_id,
                r.viewport_id,
                published_bindings.into_values(),
            );
        }
        for ((request_id, _), pending) in captures.iter().zip(pending_readbacks) {
            self.pending_captures.push(PendingHostCapture {
                request_id: *request_id,
                frame_index,
                pending,
            });
        }

        if let Some((img, sampled_view, raw_last_write_access)) = output_image {
            let last_write_access = if inspection_active {
                PassResourceAccess::ColorAttachmentWrite
            } else {
                raw_last_write_access
            };
            let (src_stage, src_access, old_layout) = match last_write_access {
                PassResourceAccess::ColorAttachmentWrite => (
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                ),
                PassResourceAccess::StorageWrite | PassResourceAccess::StorageReadWrite => (
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::ImageLayout::GENERAL,
                ),
                PassResourceAccess::TransferDst => (
                    vk::PipelineStageFlags2::ALL_TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                ),
                _ => (
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_WRITE,
                    vk::ImageLayout::GENERAL,
                ),
            };
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage,
                    src_access,
                    dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    old_layout,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            self.last_output_view = Some(sampled_view);
        }

        Ok((snap, hot_swap_warning))
    }

    pub(crate) fn record_present(
        &mut self,
        cmd: vk::CommandBuffer,
        color_format: vk::Format,
        depth_format: vk::Format,
        samples: vk::SampleCountFlags,
        extent: (u32, u32),
        frame_index: u64,
    ) -> RenderResult<()> {
        if extent.0 == 0
            || extent.1 == 0
            || extent.0 > MAX_HOST_VIEWPORT_DIMENSION
            || extent.1 > MAX_HOST_VIEWPORT_DIMENSION
        {
            return Ok(());
        }
        let Some(output_view) = self.last_output_view else {
            return Ok(());
        };
        let pipeline = self.ensure_present_pipeline(color_format, depth_format, samples)?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 1,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 1,
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let pool = unsafe { self.ctx.device.create_descriptor_pool(&pool_info, None)? };
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(std::slice::from_ref(&self.present_set_layout));
        let set = match unsafe { self.ctx.device.allocate_descriptor_sets(&alloc_info) } {
            Ok(sets) => sets[0],
            Err(err) => {
                unsafe {
                    self.ctx.device.destroy_descriptor_pool(pool, None);
                }
                return Err(err.into());
            }
        };

        let tex_info = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: output_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let sampler_info = vk::DescriptorImageInfo {
            sampler: self.present_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&tex_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&sampler_info)),
        ];

        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.0 as f32,
            height: extent.1 as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: extent.0,
                height: extent.1,
            },
        };

        unsafe {
            self.ctx.device.update_descriptor_sets(&writes, &[]);
            self.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            self.ctx
                .device
                .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
            self.ctx
                .device
                .cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.present_pipeline_layout,
                0,
                std::slice::from_ref(&set),
                &[],
            );
            self.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
        }

        self.retired_pools.push((frame_index, pool));
        Ok(())
    }

    fn ensure_present_pipeline(
        &mut self,
        color_format: vk::Format,
        depth_format: vk::Format,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<vk::Pipeline> {
        let key = (color_format, depth_format, samples);
        if let Some(&existing) = self.present_pipelines.get(&key) {
            return Ok(existing);
        }

        let vert_info = vk::ShaderModuleCreateInfo::default().code(BLIT_PRESENT_VERT_SPV);
        let vert_mod = unsafe { self.ctx.device.create_shader_module(&vert_info, None)? };
        let frag_info = vk::ShaderModuleCreateInfo::default().code(BLIT_PRESENT_FRAG_SPV);
        let frag_mod = match unsafe { self.ctx.device.create_shader_module(&frag_info, None) } {
            Ok(m) => m,
            Err(err) => {
                unsafe { self.ctx.device.destroy_shader_module(vert_mod, None) };
                return Err(err.into());
            }
        };

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_mod)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_mod)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample =
            vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false);
        let blend_att = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false);
        let blend = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&blend_att));
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let color_formats = [color_format];
        let stencil_format = match depth_format {
            vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT => depth_format,
            _ => vk::Format::UNDEFINED,
        };
        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_format)
            .stencil_attachment_format(stencil_format);

        let pipe_info = vk::GraphicsPipelineCreateInfo::default()
            .push_next(&mut rendering_info)
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.present_pipeline_layout);

        let res = unsafe {
            self.ctx.device.create_graphics_pipelines(
                self.pipeline_cache.vk_pipeline_cache(),
                std::slice::from_ref(&pipe_info),
                None,
            )
        };
        unsafe {
            self.ctx.device.destroy_shader_module(vert_mod, None);
            self.ctx.device.destroy_shader_module(frag_mod, None);
        }
        let pipeline = res.map_err(|(_, e)| RenderError::Vulkan(e))?[0];
        self.present_pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    fn ensure_layout(&mut self, desc: &ShaderPipelineDesc) -> RenderResult<CustomLayoutCacheKey> {
        let mut bindings = collect_custom_set0_bindings(desc)?;
        bindings.sort_by_key(|b| b.binding);
        let push_constant_size = desc.push_constant_size();
        let push_constant_stages =
            unbound_3d_render::shader_pipeline::default_push_constant_stages(desc);
        let key = CustomLayoutCacheKey {
            set0_bindings: bindings
                .iter()
                .map(|b| {
                    (
                        b.binding,
                        custom_binding_kind_tag(b.kind),
                        b.count,
                        b.stage_mask,
                    )
                })
                .collect(),
            push_constant_size,
            push_constant_stages_raw: push_constant_stages.as_raw(),
        };
        if self.layouts.contains_key(&key) {
            return Ok(key);
        }
        let (set0_layout, set_layouts_slice) = if bindings.is_empty() {
            (None, Vec::new())
        } else {
            let vk_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = bindings
                .iter()
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b.binding)
                        .descriptor_type(shader_binding_kind_to_vk(b.kind))
                        .descriptor_count(b.count.max(1))
                        .stage_flags(custom_stage_mask_to_vk(b.stage_mask))
                })
                .collect();
            let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings);
            let layout = unsafe {
                self.ctx
                    .device
                    .create_descriptor_set_layout(&set_info, None)?
            };
            (Some(layout), vec![layout])
        };
        let pipeline_layout = match build_pipeline_layout(
            &self.ctx.device,
            &set_layouts_slice,
            push_constant_size,
            push_constant_stages,
        ) {
            Ok(layout) => layout,
            Err(err) => {
                if let Some(sl) = set0_layout {
                    unsafe {
                        self.ctx.device.destroy_descriptor_set_layout(sl, None);
                    }
                }
                return Err(err);
            }
        };
        self.layouts.insert(
            key.clone(),
            CachedCustomLayout {
                set0_layout,
                pipeline_layout,
                sorted_bindings: bindings,
            },
        );
        Ok(key)
    }

    pub fn destroy(&mut self) {
        let device = &self.ctx.device;
        self.last_output_view = None;
        for pending in core::mem::take(&mut self.pending_captures) {
            pending.pending.destroy(device);
        }
        self.active_pipelines.clear();
        for (_, pipeline) in core::mem::take(&mut self.present_pipelines) {
            unsafe {
                device.destroy_pipeline(pipeline, None);
            }
        }
        if self.present_pipeline_layout != vk::PipelineLayout::null() {
            unsafe {
                device.destroy_pipeline_layout(self.present_pipeline_layout, None);
            }
            self.present_pipeline_layout = vk::PipelineLayout::null();
        }
        if self.present_set_layout != vk::DescriptorSetLayout::null() {
            unsafe {
                device.destroy_descriptor_set_layout(self.present_set_layout, None);
            }
            self.present_set_layout = vk::DescriptorSetLayout::null();
        }
        for (_, pool) in core::mem::take(&mut self.retired_pools) {
            unsafe {
                device.destroy_descriptor_pool(pool, None);
            }
        }
        self.pipeline_cache.destroy(device);
        for (_, cached) in core::mem::take(&mut self.layouts) {
            unsafe {
                device.destroy_pipeline_layout(cached.pipeline_layout, None);
                if let Some(sl) = cached.set0_layout {
                    device.destroy_descriptor_set_layout(sl, None);
                }
            }
        }
        if self.present_sampler != vk::Sampler::null() {
            unsafe {
                device.destroy_sampler(self.present_sampler, None);
            }
            self.present_sampler = vk::Sampler::null();
        }
        self.executor.destroy();
    }
}

#[expect(clippy::too_many_arguments)]
fn record_custom_pass_commands(
    pass_ctx: &PassExecutionContext<'_>,
    pass_desc: &PassDesc,
    compiled_pipelines: &[CompiledPipelineInfo],
    layout_keys: &[CustomLayoutCacheKey],
    layouts: &BTreeMap<CustomLayoutCacheKey, CachedCustomLayout>,
    resource_table: &SimpleDrawResourceTable,
    present_sampler: vk::Sampler,
    frame_pools: &mut Vec<vk::DescriptorPool>,
) -> RenderResult<PassExecutionStats> {
    let mut total_draw_calls = 0_u32;
    for cmd in &pass_desc.commands {
        let pipeline_handle: ShaderPipelineHandle = match cmd {
            PassCommand::Draw(draw) => draw.pipeline,
            PassCommand::DispatchCompute(dispatch) => dispatch.pipeline,
            PassCommand::DispatchComputeIndirect(dispatch) => dispatch.pipeline,
        };
        let p_idx = pipeline_handle.raw() as usize;
        let p_info = compiled_pipelines.get(p_idx).ok_or_else(|| {
            RenderError::InvalidInput(format!(
                "pass '{}' pipeline handle {} out of bounds",
                pass_desc.name,
                pipeline_handle.raw()
            ))
        })?;
        let cached_layout = &layouts[&layout_keys[p_idx]];
        if let Some(set0_layout) = cached_layout.set0_layout {
            let (pool, set) = allocate_custom_pass_set0(
                pass_ctx,
                pass_desc,
                set0_layout,
                &cached_layout.sorted_bindings,
                present_sampler,
            )?;
            frame_pools.push(pool);
            let bind_point = match pass_desc.kind {
                PassKind::Graphics => vk::PipelineBindPoint::GRAPHICS,
                PassKind::Compute => vk::PipelineBindPoint::COMPUTE,
            };
            unsafe {
                pass_ctx.device.cmd_bind_descriptor_sets(
                    pass_ctx.cmd,
                    bind_point,
                    p_info.layout,
                    0,
                    std::slice::from_ref(&set),
                    &[],
                );
            }
        }
        match cmd {
            PassCommand::Draw(draw) => {
                let stats = record_draw_command(
                    pass_ctx.device,
                    pass_ctx.cmd,
                    p_info,
                    draw,
                    resource_table,
                )?;
                total_draw_calls = total_draw_calls.saturating_add(stats.draw_calls);
            }
            PassCommand::DispatchCompute(dispatch) => {
                record_dispatch_compute(pass_ctx.device, pass_ctx.cmd, p_info, dispatch)?;
                total_draw_calls = total_draw_calls.saturating_add(1);
            }
            PassCommand::DispatchComputeIndirect(dispatch) => {
                unbound_3d_render::record_dispatch_compute_indirect(
                    pass_ctx.device,
                    pass_ctx.cmd,
                    p_info,
                    dispatch,
                    resource_table,
                )?;
                total_draw_calls = total_draw_calls.saturating_add(1);
            }
        }
    }
    Ok(PassExecutionStats {
        draw_calls: total_draw_calls,
        triangles: 0,
        cpu_record_time_us: 0,
    })
}

fn allocate_custom_pass_set0(
    pass_ctx: &PassExecutionContext<'_>,
    pass_desc: &PassDesc,
    set0_layout: vk::DescriptorSetLayout,
    bindings: &[ShaderBindingDesc],
    present_sampler: vk::Sampler,
) -> RenderResult<(vk::DescriptorPool, vk::DescriptorSet)> {
    let mut sampled_views: Vec<vk::ImageView> = Vec::new();
    let mut storage_views: Vec<vk::ImageView> = Vec::new();
    for access in &pass_desc.accesses {
        match access.access {
            PassResourceAccess::SampledRead => {
                let resolved = pass_ctx.canvas(access.canvas).ok_or_else(|| {
                    RenderError::InvalidInput(format!(
                        "pass '{}' missing resolved sampled canvas {}",
                        pass_desc.name, access.canvas
                    ))
                })?;
                sampled_views.push(resolved.sampled_view);
            }
            PassResourceAccess::HistoryPreviousRead => {
                let resolved = pass_ctx.history_previous(access.canvas).ok_or_else(|| {
                    RenderError::InvalidInput(format!(
                        "pass '{}' missing resolved history-previous canvas {}",
                        pass_desc.name, access.canvas
                    ))
                })?;
                sampled_views.push(resolved.sampled_view);
            }
            PassResourceAccess::StorageRead
            | PassResourceAccess::StorageWrite
            | PassResourceAccess::StorageReadWrite => {
                let resolved = pass_ctx.canvas(access.canvas).ok_or_else(|| {
                    RenderError::InvalidInput(format!(
                        "pass '{}' missing resolved storage canvas {}",
                        pass_desc.name, access.canvas
                    ))
                })?;
                storage_views.push(resolved.view);
            }
            _ => {}
        }
    }

    let pool_sizes: Vec<vk::DescriptorPoolSize> = bindings
        .iter()
        .map(|b| vk::DescriptorPoolSize {
            ty: shader_binding_kind_to_vk(b.kind),
            descriptor_count: b.count.max(1),
        })
        .collect();
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(&pool_sizes);
    let pool = unsafe { pass_ctx.device.create_descriptor_pool(&pool_info, None)? };
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(std::slice::from_ref(&set0_layout));
    let set = match unsafe { pass_ctx.device.allocate_descriptor_sets(&alloc_info) } {
        Ok(sets) => sets[0],
        Err(err) => {
            unsafe { pass_ctx.device.destroy_descriptor_pool(pool, None) };
            return Err(err.into());
        }
    };

    let mut image_infos: Vec<vk::DescriptorImageInfo> = Vec::with_capacity(bindings.len());
    let mut sampled_cursor = 0_usize;
    let mut storage_cursor = 0_usize;
    for b in bindings {
        let info = match b.kind {
            ShaderBindingKind::SampledImage => {
                let Some(&view) = sampled_views.get(sampled_cursor) else {
                    unsafe { pass_ctx.device.destroy_descriptor_pool(pool, None) };
                    return Err(RenderError::InvalidInput(format!(
                        "pass '{}' shader expects SampledImage at binding {} but only {} SampledRead accesses were declared",
                        pass_desc.name,
                        b.binding,
                        sampled_views.len()
                    )));
                };
                sampled_cursor += 1;
                vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: view,
                    image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                }
            }
            ShaderBindingKind::StorageImage => {
                let Some(&view) = storage_views.get(storage_cursor) else {
                    unsafe { pass_ctx.device.destroy_descriptor_pool(pool, None) };
                    return Err(RenderError::InvalidInput(format!(
                        "pass '{}' shader expects StorageImage at binding {} but only {} Storage accesses were declared",
                        pass_desc.name,
                        b.binding,
                        storage_views.len()
                    )));
                };
                storage_cursor += 1;
                vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: view,
                    image_layout: vk::ImageLayout::GENERAL,
                }
            }
            ShaderBindingKind::Sampler => vk::DescriptorImageInfo {
                sampler: present_sampler,
                image_view: vk::ImageView::null(),
                image_layout: vk::ImageLayout::UNDEFINED,
            },
            ShaderBindingKind::UniformBuffer | ShaderBindingKind::StorageBuffer => {
                unsafe { pass_ctx.device.destroy_descriptor_pool(pool, None) };
                return Err(RenderError::InvalidInput(format!(
                    "pass '{}' unsupported auto-bound buffer descriptor kind {:?} at set 0 binding {}",
                    pass_desc.name, b.kind, b.binding
                )));
            }
        };
        image_infos.push(info);
    }

    let writes: Vec<vk::WriteDescriptorSet<'_>> = bindings
        .iter()
        .enumerate()
        .map(|(i, b)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(b.binding)
                .descriptor_type(shader_binding_kind_to_vk(b.kind))
                .image_info(std::slice::from_ref(&image_infos[i]))
        })
        .collect();
    unsafe {
        pass_ctx.device.update_descriptor_sets(&writes, &[]);
    }
    Ok((pool, set))
}

fn collect_custom_set0_bindings(desc: &ShaderPipelineDesc) -> RenderResult<Vec<ShaderBindingDesc>> {
    let mut merged: BTreeMap<u32, ShaderBindingDesc> = BTreeMap::new();
    let mut ingest = |bindings: &[ShaderBindingDesc]| -> RenderResult<()> {
        for b in bindings {
            if b.set != 0 {
                return Err(RenderError::InvalidInput(format!(
                    "CustomStrategyRunner currently auto-binds set 0 only, got set {}",
                    b.set
                )));
            }
            match merged.get_mut(&b.binding) {
                Some(existing) => {
                    if existing.kind != b.kind || existing.count != b.count {
                        return Err(RenderError::InvalidInput(format!(
                            "conflicting shader binding reflection at set 0 binding {}",
                            b.binding
                        )));
                    }
                    existing.stage_mask |= b.stage_mask;
                }
                None => {
                    merged.insert(b.binding, b.clone());
                }
            }
        }
        Ok(())
    };
    match desc {
        ShaderPipelineDesc::Graphics(g) => {
            ingest(&g.vertex_shader.reflection.bindings)?;
            if let Some(frag) = &g.fragment_shader {
                ingest(&frag.reflection.bindings)?;
            }
        }
        ShaderPipelineDesc::Compute(c) => {
            ingest(&c.compute_shader.reflection.bindings)?;
        }
    }
    Ok(merged.into_values().collect())
}

const fn custom_binding_kind_tag(kind: ShaderBindingKind) -> u8 {
    match kind {
        ShaderBindingKind::SampledImage => 0,
        ShaderBindingKind::StorageImage => 1,
        ShaderBindingKind::Sampler => 2,
        ShaderBindingKind::UniformBuffer => 3,
        ShaderBindingKind::StorageBuffer => 4,
    }
}

fn custom_stage_mask_to_vk(mask: u32) -> vk::ShaderStageFlags {
    let mut flags = vk::ShaderStageFlags::empty();
    if (mask & 0b001) != 0 {
        flags |= vk::ShaderStageFlags::VERTEX;
    }
    if (mask & 0b010) != 0 {
        flags |= vk::ShaderStageFlags::FRAGMENT;
    }
    if (mask & 0b100) != 0 {
        flags |= vk::ShaderStageFlags::COMPUTE;
    }
    if flags.is_empty() {
        vk::ShaderStageFlags::ALL
    } else {
        flags
    }
}

fn apply_shader_overrides_checked(
    desc: &ShaderPipelineDesc,
    overrides: &BTreeMap<String, ShaderModuleDesc>,
) -> (ShaderPipelineDesc, bool, Option<String>) {
    if overrides.is_empty() {
        return (desc.clone(), false, None);
    }
    let mut applied = false;
    let mut warnings = Vec::new();
    let updated_desc = match desc {
        ShaderPipelineDesc::Graphics(g) => {
            let mut next = g.clone();
            if let Some(updated) = overrides.get(&next.vertex_shader.source_label) {
                if updated.stage == next.vertex_shader.stage {
                    next.vertex_shader = updated.clone();
                    applied = true;
                } else {
                    warnings.push(format!(
                        "shader '{}' stage mismatch (expected {:?}, got {:?})",
                        next.vertex_shader.source_label, next.vertex_shader.stage, updated.stage
                    ));
                }
            }
            if let Some(ref mut frag) = next.fragment_shader
                && let Some(updated) = overrides.get(&frag.source_label)
            {
                if updated.stage == frag.stage {
                    *frag = updated.clone();
                    applied = true;
                } else {
                    warnings.push(format!(
                        "shader '{}' stage mismatch (expected {:?}, got {:?})",
                        frag.source_label, frag.stage, updated.stage
                    ));
                }
            }
            ShaderPipelineDesc::Graphics(next)
        }
        ShaderPipelineDesc::Compute(c) => {
            let mut next = c.clone();
            if let Some(updated) = overrides.get(&next.compute_shader.source_label) {
                if updated.stage == next.compute_shader.stage {
                    next.compute_shader = updated.clone();
                    applied = true;
                } else {
                    warnings.push(format!(
                        "shader '{}' stage mismatch (expected {:?}, got {:?})",
                        next.compute_shader.source_label, next.compute_shader.stage, updated.stage
                    ));
                }
            }
            ShaderPipelineDesc::Compute(next)
        }
    };
    let warning = if warnings.is_empty() {
        None
    } else {
        Some(warnings.join("; "))
    };
    (updated_desc, applied, warning)
}

impl crate::Viewport3DHostController {
    pub fn set_pipeline_cache_path(&self, path: Option<PathBuf>) {
        crate::lock_state(&self.state).pipeline_cache_path = path;
    }

    #[must_use]
    pub fn pipeline_cache_path(&self) -> Option<PathBuf> {
        crate::lock_state(&self.state).pipeline_cache_path.clone()
    }

    pub fn set_pbr_execution_backend(&self, backend: PbrExecutionBackend) {
        crate::lock_state(&self.state).pbr_execution_backend = backend;
    }

    #[must_use]
    pub fn pbr_execution_backend(&self) -> PbrExecutionBackend {
        crate::lock_state(&self.state).pbr_execution_backend
    }

    #[must_use]
    pub fn async_compute_diagnostics(&self) -> Option<AsyncComputeDiagnostics> {
        crate::lock_state(&self.state).last_async_compute_diagnostics
    }

    #[must_use]
    pub fn pipeline_cache_load_outcome(&self) -> Option<PipelineCacheLoadOutcome> {
        crate::lock_state(&self.state).last_pipeline_cache_load_outcome
    }
}

#[cfg(test)]
mod shadow_diagnostics_tests {
    use super::build_strategy_diagnostics;
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        PassDesc, PassKind, PassResourceAccess, PassResourceBinding, StrategyFramePlan,
    };

    #[test]
    fn build_strategy_diagnostics_reports_nonzero_shadow_resolution_from_plan() {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });

        let diag_no_shadow = build_strategy_diagnostics(&plan, 1280, 720, 1.0, 0);
        assert_eq!(diag_no_shadow.shadow_resolution, 0);

        let shadow_canvas = plan.add_canvas(CanvasDesc {
            name: "csm_shadow_depth_0".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::Absolute {
                width: 2048,
                height: 2048,
            },
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        plan.add_pass(PassDesc {
            name: "csm_shadow_0".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: shadow_canvas,
                access: PassResourceAccess::DepthStencilWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: true,
            commands: Vec::new(),
        });

        let diag_with_shadow = build_strategy_diagnostics(&plan, 1280, 720, 1.0, 0);
        assert_eq!(diag_with_shadow.shadow_resolution, 2048);
    }
}
