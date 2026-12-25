//! 按视口独立挂载的 [`RenderStrategy`] 管理、默认 [`DefaultPbrStrategy`] 与视口瞬态画布池。
//!
//! 本模块实现 ADR-0003 的视口策略隔离与出口色彩契约：
//! - 每个视口默认挂载 [`DefaultPbrStrategy`]，并支持运行期按视口动态热切换为任意自定义 [`RenderStrategy`]；
//! - 所有策略最终出口均强制遵守 `OutputColorContract::SrgbEncodedUnorm8` 与 `CanvasFormat::Rgba8Unorm` 契约；
//! - 每个视口独立管理匹配其物理尺寸的瞬态画布（`Transient`）与跨帧历史画布（`History`），互不串帧。

use std::collections::BTreeMap;

use ash::vk;
use unbound_3d_render::vk_helpers::{GpuImage, ImageDesc};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasFormat, CanvasLifetime, CanvasUsage, ColorAttachmentDesc,
    CullingDiagnostics, DepthStencilAttachmentDesc, DeviceContext, LoadOp, OutputColorContract,
    PassDesc, PassKind, PassResourceAccess, PassResourceBinding, RenderDiagnosticsSnapshot,
    RenderError, RenderPassDiagnostics, RenderPassStatus, RenderResourceDiagnostics, RenderResult,
    RenderStrategy, StoreOp, StrategyFrameInput, StrategyFramePlan,
};

use crate::sanitize_render_scale;

/// 官方默认前向 PBR 渲染策略的标准名称。
pub const DEFAULT_PBR_STRATEGY_NAME: &str = "default_pbr";

/// 官方默认 PBR 渲染策略（实现画风中立 [`RenderStrategy`] 契约）。
///
/// 在 `unbound-3d-pipelines` 平权拆出前，作为 `unbound-3d-host` 的默认挂载策略产出
/// 标准 `main_hdr_pbr -> tonemap` 声明式构图计划，并由宿主桥接至 `PbrRenderer` 执行。
#[derive(Debug, Default)]
pub struct DefaultPbrStrategy {
    last_extent: Option<(u32, u32)>,
    detach_count: u64,
}

impl DefaultPbrStrategy {
    /// 创建默认 PBR 渲染策略实例。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 返回最近一次通过 `on_resize` 接收到的视口物理尺寸。
    #[must_use]
    pub const fn last_extent(&self) -> Option<(u32, u32)> {
        self.last_extent
    }

    /// 返回累计触发 `on_detach` 的次数。
    #[must_use]
    pub const fn detach_count(&self) -> u64 {
        self.detach_count
    }
}

impl RenderStrategy for DefaultPbrStrategy {
    fn name(&self) -> &str {
        DEFAULT_PBR_STRATEGY_NAME
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn on_resize(&mut self, width: u32, height: u32) {
        self.last_extent = Some((width.max(1), height.max(1)));
    }

    fn on_detach(&mut self) {
        self.last_extent = None;
        self.detach_count = self.detach_count.saturating_add(1);
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let output_desc = CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: input.output_format,
            dimension: CanvasDimension::D2,
            extent: unbound_3d_render::CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        };
        let mut plan = StrategyFramePlan::new(output_desc);
        let output_id = plan.output_canvas;

        let hdr_color_id = plan.add_canvas(CanvasDesc {
            name: "hdr_color".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: unbound_3d_render::CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let hdr_depth_id = plan.add_canvas(CanvasDesc {
            name: "hdr_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: unbound_3d_render::CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT,
        });

        plan.add_pass(PassDesc {
            name: "main_hdr_pbr".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: hdr_color_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: hdr_depth_id,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: hdr_color_id,
                load_op: LoadOp::Clear([0.02, 0.02, 0.03, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: hdr_depth_id,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: StoreOp::DontCare,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "tonemap".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: hdr_color_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: output_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: output_id,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: true,
            commands: Vec::new(),
        });

        plan.validate()?;
        Ok(plan)
    }
}

/// 单个视口私有的瞬态/历史离屏画布分配键。
#[derive(Debug, Clone, PartialEq, Eq)]
struct CanvasAllocKey {
    format: CanvasFormat,
    width: u32,
    height: u32,
    array_layers: u32,
    samples: u32,
    usage_bits: u32,
    lifetime: CanvasLifetime,
    is_cube: bool,
}

struct AllocatedViewportCanvas {
    key: CanvasAllocKey,
    image: GpuImage,
}

/// 按视口隔离管理的离屏瞬态与跨帧历史画布池（仅在当前视口缩放、策略切换或卸载时变更，
/// 替换或剔除的旧画布按 `completed_generation` 延迟销毁以保障 GPU 在途安全）。
#[derive(Default)]
pub(crate) struct ViewportTransientCanvases {
    canvases: BTreeMap<String, AllocatedViewportCanvas>,
    retired_images: Vec<(u64, GpuImage)>,
}

impl ViewportTransientCanvases {
    /// 回收已完成帧代数 `<= completed_generation` 的退役瞬态画布。
    pub(crate) fn reclaim_retired(&mut self, device: &ash::Device, completed_generation: u64) {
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

    /// 将当前全部瞬态画布转入延迟销毁队列（用于运行期热切回默认策略时避免销毁在途图像）。
    pub(crate) fn retire_all(&mut self, frame_index: u64) {
        for (_, entry) in core::mem::take(&mut self.canvases) {
            self.retired_images.push((frame_index, entry.image));
        }
    }

    /// 按当前帧 [`StrategyFramePlan`] 与视口物理尺寸同步本视口的离屏画布（自动剔除未引用画布）。
    pub(crate) fn sync_plan(
        &mut self,
        ctx: &DeviceContext,
        plan: &StrategyFramePlan,
        extent: (u32, u32),
        render_scale: f32,
        frame_index: u64,
        completed_generation: u64,
    ) -> RenderResult<()> {
        self.reclaim_retired(&ctx.device, completed_generation);
        let scale = sanitize_render_scale(render_scale);
        let scaled_w =
            (((extent.0 as f64) * (scale as f64)).round() as u64).clamp(1, u32::MAX as u64) as u32;
        let scaled_h =
            (((extent.1 as f64) * (scale as f64)).round() as u64).clamp(1, u32::MAX as u64) as u32;

        let mut desired_names = BTreeMap::new();
        for (idx, desc) in plan.canvases.iter().enumerate() {
            // 宿主托管的最终输出画布由 `unbound-ui` 外部提供，不在本池重复分配。
            if idx == plan.output_canvas.raw() as usize {
                continue;
            }
            let (width, height) = desc.extent.resolve(scaled_w, scaled_h);
            let (array_layers, is_cube) = match desc.dimension {
                CanvasDimension::D2 => (1, false),
                CanvasDimension::D2Array { layers } => (layers.max(1), false),
                CanvasDimension::D3 { .. } => {
                    return Err(RenderError::InvalidInput(format!(
                        "transient 3D canvas '{}' is not yet supported by ViewportTransientCanvases",
                        desc.name
                    )));
                }
                CanvasDimension::Cube => (6, true),
            };
            let key = CanvasAllocKey {
                format: desc.format,
                width,
                height,
                array_layers,
                samples: u32::from(desc.msaa_samples.max(1)),
                usage_bits: desc.usage.0,
                lifetime: desc.lifetime,
                is_cube,
            };
            desired_names.insert(desc.name.clone(), key);
        }

        // 将不再被当前策略引用的旧画布转入延迟销毁队列，确保在途 GPU 命令安全。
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

        // 按需创建或重建尺寸/格式变化的视口私有画布，旧画布按帧代数延迟释放。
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

    /// 返回本视口私有瞬态与历史画布总显存占用（字节）。
    pub(crate) fn vram_bytes(&self) -> u64 {
        self.canvases.values().map(|c| c.image.size).sum()
    }

    /// 返回当前已分配画布数量。
    pub(crate) fn len(&self) -> usize {
        self.canvases.len()
    }

    /// 显式销毁本视口全部私有离屏画布及待回收队列（仅在设备空闲的 `on_detach` / 重建阶段调用）。
    pub(crate) fn destroy(&mut self, device: &ash::Device) {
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
    let samples = ctx.resolve_msaa_samples(key.samples);
    let usage = canvas_usage_to_vk(CanvasUsage(key.usage_bits), key.format);
    let aspect = if key.format.is_depth_stencil() {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    };
    let (view_type, flags) = if key.is_cube {
        (
            vk::ImageViewType::CUBE,
            vk::ImageCreateFlags::CUBE_COMPATIBLE,
        )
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

fn canvas_format_to_vk(format: CanvasFormat) -> vk::Format {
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

/// 校验策略出口契约：必须声明 `SrgbEncodedUnorm8` 且最终输出画布格式为 `Rgba8Unorm`。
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

/// 将单通道线性色值编码为 IEC 61966-2-1 sRGB 值（用于 `SrgbEncodedUnorm8` 输出契约）。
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

/// 从自定义策略构图计划的输出 Pass 提取清屏色并编码为 `SrgbEncodedUnorm8`。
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

/// 为自定义 `RenderStrategy` 构图计划生成确定性 [`RenderDiagnosticsSnapshot`]。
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

    RenderDiagnosticsSnapshot {
        passes,
        resources,
        executed_pass_count,
        culled_pass_count: 0,
        draw_calls,
        triangles: 0,
        culling: CullingDiagnostics::default(),
        vram_bytes,
        shadow_resolution: 0,
        hdr_extent: Some((scaled_w, scaled_h)),
        target_extent: Some((viewport_width, viewport_height)),
        msaa_samples: 1,
        cpu_record_time_us: 0,
    }
}
