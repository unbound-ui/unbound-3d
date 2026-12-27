use std::collections::BTreeMap;
use std::path::Path;

use ash::vk;
use unbound_3d_core::PbrVertex;

use crate::contract::pass_desc::{PassCommand, PassDesc, PassKind, PassResourceAccess};
use crate::contract::shader_pipeline::{
    ShaderBindingDesc, ShaderBindingKind, ShaderPipelineDesc, ShaderPipelineHandle,
};
use crate::contract::strategy::{RenderStrategy, StrategyFrameInput, StrategyFramePlan};
use crate::diagnostics::RenderDiagnosticsSnapshot;
use crate::draw_primitives::{
    MeshDrawBinding, RenderableInstanceEntry, SimpleDrawResourceTable, record_dispatch_compute,
    record_dispatch_compute_indirect, record_draw_command,
};
use crate::error::{RenderError, RenderResult};
use crate::headless::HeadlessDevice;
use crate::instancing::MeshId;
use crate::render_graph::PassExecutionStats;
use crate::render_graph::capture::{CapturedFrameReport, PassCaptureTarget};
use crate::render_graph::executor::{PassExecutionContext, RenderGraphExecutor};
use crate::shader_pipeline::{
    ShaderPipelineCache, build_pipeline_layout, cache_store, default_push_constant_stages,
    shader_binding_kind_to_vk,
};
use crate::vk_helpers::{GpuBuffer, ImageSubresourceBarrierDesc, cmd_transition_image_subresource};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct PipelineLayoutCacheKey {
    set0_bindings: Vec<(u32, u8, u32, u32)>,
    push_constant_size: u32,
    push_constant_stages_raw: u32,
}

struct CachedPipelineLayout {
    set0_layout: Option<vk::DescriptorSetLayout>,
    pipeline_layout: vk::PipelineLayout,
    sorted_bindings: Vec<ShaderBindingDesc>,
}

struct UploadedMeshBuffers {
    vertex_buffer: GpuBuffer,
    index_buffer: GpuBuffer,
}

pub struct OffscreenGraphSession {
    headless: HeadlessDevice,
    executor: RenderGraphExecutor,
    pipeline_cache: ShaderPipelineCache,
    linear_sampler: vk::Sampler,
    layouts: BTreeMap<PipelineLayoutCacheKey, CachedPipelineLayout>,
    meshes: BTreeMap<MeshId, UploadedMeshBuffers>,
    resource_table: SimpleDrawResourceTable,
}

impl OffscreenGraphSession {
    pub fn new() -> RenderResult<Self> {
        let headless = HeadlessDevice::new()?;
        let pipeline_cache = ShaderPipelineCache::new(&headless.device_context().device)?;
        Self::init_with_pipeline_cache(headless, pipeline_cache)
    }

    pub fn new_with_persisted_pipeline_cache(bytes: &[u8]) -> RenderResult<Self> {
        let headless = HeadlessDevice::new()?;
        let pipeline_cache =
            ShaderPipelineCache::new_with_persisted_bytes(headless.device_context(), bytes)?;
        Self::init_with_pipeline_cache(headless, pipeline_cache)
    }

    pub fn new_with_pipeline_cache_path(path: &Path) -> RenderResult<Self> {
        let persisted_bytes = std::fs::read(path).unwrap_or_default();
        Self::new_with_persisted_pipeline_cache(&persisted_bytes)
    }

    fn init_with_pipeline_cache(
        headless: HeadlessDevice,
        pipeline_cache: ShaderPipelineCache,
    ) -> RenderResult<Self> {
        let ctx = headless.device_context().clone();
        let mut executor = RenderGraphExecutor::new(ctx.clone());
        executor.set_pipeline_cache(pipeline_cache.vk_pipeline_cache());

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod(1.0);
        let linear_sampler = unsafe { ctx.device.create_sampler(&sampler_info, None)? };

        Ok(Self {
            headless,
            executor,
            pipeline_cache,
            linear_sampler,
            layouts: BTreeMap::new(),
            meshes: BTreeMap::new(),
            resource_table: SimpleDrawResourceTable::new(),
        })
    }

    #[must_use]
    pub const fn pipeline_cache_load_outcome(&self) -> cache_store::PipelineCacheLoadOutcome {
        self.pipeline_cache.load_outcome()
    }

    #[must_use]
    pub const fn pipeline_cache(&self) -> &ShaderPipelineCache {
        &self.pipeline_cache
    }

    pub fn export_pipeline_cache_bytes(&self) -> RenderResult<Vec<u8>> {
        self.pipeline_cache
            .export_persisted_bytes(self.headless.device_context())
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
    pub const fn executor(&self) -> &RenderGraphExecutor {
        &self.executor
    }

    pub fn executor_mut(&mut self) -> &mut RenderGraphExecutor {
        &mut self.executor
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        self.headless.device_name()
    }

    #[must_use]
    pub const fn diagnostics_snapshot(&self) -> &RenderDiagnosticsSnapshot {
        self.executor.diagnostics_snapshot()
    }

    pub fn upload_mesh_data(
        &mut self,
        mesh_id: MeshId,
        vertices: &[PbrVertex],
        indices: &[u32],
    ) -> RenderResult<()> {
        if vertices.is_empty() || indices.is_empty() {
            return Err(RenderError::InvalidInput(
                "mesh vertices and indices must not be empty".to_owned(),
            ));
        }
        let ctx = self.headless.device_context().clone();
        let vertex_bytes: &[u8] = bytemuck::cast_slice(vertices);
        let index_bytes: &[u8] = bytemuck::cast_slice(indices);

        let vertex_buffer = GpuBuffer::new(
            &ctx,
            vertex_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        if let Err(err) = vertex_buffer.write_bytes(&ctx.device, vertex_bytes) {
            let mut vb = vertex_buffer;
            vb.destroy(&ctx.device);
            return Err(err);
        }
        let index_buffer = match GpuBuffer::new(
            &ctx,
            index_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::INDEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            Ok(buf) => {
                if let Err(err) = buf.write_bytes(&ctx.device, index_bytes) {
                    let mut ib = buf;
                    ib.destroy(&ctx.device);
                    let mut vb = vertex_buffer;
                    vb.destroy(&ctx.device);
                    return Err(err);
                }
                buf
            }
            Err(err) => {
                let mut vb = vertex_buffer;
                vb.destroy(&ctx.device);
                return Err(err);
            }
        };
        let index_count = u32::try_from(indices.len()).map_err(|_| {
            RenderError::InvalidInput("mesh index count exceeds u32::MAX".to_owned())
        })?;

        self.resource_table.insert_mesh(
            mesh_id,
            MeshDrawBinding::indexed(Some(vertex_buffer.buffer), index_buffer.buffer, index_count),
        );
        if let Some(mut old) = self.meshes.insert(
            mesh_id,
            UploadedMeshBuffers {
                vertex_buffer,
                index_buffer,
            },
        ) {
            old.vertex_buffer.destroy(&ctx.device);
            old.index_buffer.destroy(&ctx.device);
        }
        Ok(())
    }

    pub fn set_instances(&mut self, instances: Vec<RenderableInstanceEntry>) {
        self.resource_table
            .set_filtered_instances(instances, None, 1);
    }

    #[must_use]
    pub const fn is_history_valid(&self) -> bool {
        self.executor.is_history_valid()
    }

    pub fn invalidate_history(&mut self, reason: crate::contract::pass_desc::HistoryResetReason) {
        self.executor.invalidate_history(reason);
    }

    pub fn execute_strategy_with_captures<S: RenderStrategy>(
        &mut self,
        strategy: &mut S,
        input: &StrategyFrameInput,
        captures: &[PassCaptureTarget],
    ) -> RenderResult<CapturedFrameReport> {
        let mut effective_input = input.clone();
        effective_input.history_valid = self.executor.is_history_valid();
        let plan = strategy.build_frame_plan(&effective_input)?;
        self.execute_plan_with_captures(
            &plan,
            effective_input.viewport_width,
            effective_input.viewport_height,
            captures,
        )
    }

    pub fn execute_plan_with_captures(
        &mut self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        captures: &[PassCaptureTarget],
    ) -> RenderResult<CapturedFrameReport> {
        plan.validate()?;

        let ctx = self.headless.device_context().clone();
        let command_pool = self.headless.command_pool();

        let mut compiled_pipelines = Vec::with_capacity(plan.pipelines.len());
        let mut pipeline_layout_keys = Vec::with_capacity(plan.pipelines.len());
        for desc in &plan.pipelines {
            let key = self.ensure_pipeline_layout(&ctx.device, desc)?;
            let layout = self.layouts[&key].pipeline_layout;
            let info = self.pipeline_cache.get_or_create(&ctx, desc, layout)?;
            compiled_pipelines.push(info);
            pipeline_layout_keys.push(key);
        }

        let mut transient_pools: Vec<vk::DescriptorPool> = Vec::new();
        let linear_sampler = self.linear_sampler;
        let layouts_ref = &self.layouts;
        let resource_table_ref = &self.resource_table;

        let report_result = self.executor.execute_plan_and_capture(
            command_pool,
            plan,
            viewport_width,
            viewport_height,
            &[],
            captures,
            |pass_ctx| {
                let Some(pass_desc) = pass_ctx.pass_desc else {
                    return Ok(PassExecutionStats::default());
                };
                record_pass_commands(
                    pass_ctx,
                    pass_desc,
                    &compiled_pipelines,
                    &pipeline_layout_keys,
                    layouts_ref,
                    resource_table_ref,
                    linear_sampler,
                    &mut transient_pools,
                )
            },
        );

        for pool in transient_pools {
            unsafe {
                ctx.device.destroy_descriptor_pool(pool, None);
            }
        }

        report_result
    }

    fn ensure_pipeline_layout(
        &mut self,
        device: &ash::Device,
        desc: &ShaderPipelineDesc,
    ) -> RenderResult<PipelineLayoutCacheKey> {
        let mut bindings = collect_set0_bindings(desc)?;
        bindings.sort_by_key(|b| b.binding);

        let push_constant_size = desc.push_constant_size();
        let push_constant_stages = default_push_constant_stages(desc);

        let key = PipelineLayoutCacheKey {
            set0_bindings: bindings
                .iter()
                .map(|b| {
                    (
                        b.binding,
                        binding_kind_discriminant(b.kind),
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
                        .stage_flags(stage_mask_to_vk(b.stage_mask))
                })
                .collect();
            let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings);
            let layout = unsafe { device.create_descriptor_set_layout(&set_info, None)? };
            (Some(layout), vec![layout])
        };

        let pipeline_layout = match build_pipeline_layout(
            device,
            &set_layouts_slice,
            push_constant_size,
            push_constant_stages,
        ) {
            Ok(layout) => layout,
            Err(err) => {
                if let Some(sl) = set0_layout {
                    unsafe { device.destroy_descriptor_set_layout(sl, None) };
                }
                return Err(err);
            }
        };

        self.layouts.insert(
            key.clone(),
            CachedPipelineLayout {
                set0_layout,
                pipeline_layout,
                sorted_bindings: bindings,
            },
        );
        Ok(key)
    }
}

impl Drop for OffscreenGraphSession {
    fn drop(&mut self) {
        let device = self.headless.device_context().device.clone();
        unsafe {
            let _ = device.device_wait_idle();
        }
        self.pipeline_cache.destroy(&device);
        for (_, cached) in std::mem::take(&mut self.layouts) {
            unsafe {
                device.destroy_pipeline_layout(cached.pipeline_layout, None);
                if let Some(sl) = cached.set0_layout {
                    device.destroy_descriptor_set_layout(sl, None);
                }
            }
        }
        for (_, mut mesh) in std::mem::take(&mut self.meshes) {
            mesh.vertex_buffer.destroy(&device);
            mesh.index_buffer.destroy(&device);
        }
        if self.linear_sampler != vk::Sampler::null() {
            unsafe {
                device.destroy_sampler(self.linear_sampler, None);
            }
            self.linear_sampler = vk::Sampler::null();
        }
        self.executor.destroy();
    }
}

#[expect(clippy::too_many_arguments)]
fn record_pass_commands(
    pass_ctx: &PassExecutionContext<'_>,
    pass_desc: &PassDesc,
    compiled_pipelines: &[crate::shader_pipeline::CompiledPipelineInfo],
    pipeline_layout_keys: &[PipelineLayoutCacheKey],
    layouts: &BTreeMap<PipelineLayoutCacheKey, CachedPipelineLayout>,
    resource_table: &SimpleDrawResourceTable,
    linear_sampler: vk::Sampler,
    transient_pools: &mut Vec<vk::DescriptorPool>,
) -> RenderResult<PassExecutionStats> {
    let mut total_draw_calls = 0_u32;

    for (cmd_index, cmd) in pass_desc.commands.iter().enumerate() {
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
        let layout_key = &pipeline_layout_keys[p_idx];
        let cached_layout = &layouts[layout_key];

        if let Some(set0_layout) = cached_layout.set0_layout {
            let (pool, set) = allocate_and_bind_pass_set0(
                pass_ctx,
                pass_desc,
                cmd_index,
                set0_layout,
                &cached_layout.sorted_bindings,
                linear_sampler,
            )?;
            transient_pools.push(pool);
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
                record_dispatch_compute_indirect(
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

fn allocate_and_bind_pass_set0(
    pass_ctx: &PassExecutionContext<'_>,
    pass_desc: &PassDesc,
    cmd_index: usize,
    set0_layout: vk::DescriptorSetLayout,
    bindings: &[ShaderBindingDesc],
    linear_sampler: vk::Sampler,
) -> RenderResult<(vk::DescriptorPool, vk::DescriptorSet)> {
    let mut sampled_views: Vec<vk::ImageView> = Vec::new();
    let mut storage_entries: Vec<(
        crate::contract::pass_desc::CanvasId,
        crate::render_graph::canvas_pool::ResolvedCanvas,
    )> = Vec::new();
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
                storage_entries.push((access.canvas, resolved));
            }
            _ => {}
        }
    }

    let expected_storage_bindings = bindings
        .iter()
        .filter(|b| b.kind == ShaderBindingKind::StorageImage)
        .count();

    let mut storage_views: Vec<vk::ImageView> =
        Vec::with_capacity(expected_storage_bindings.max(1));
    if expected_storage_bindings == 2
        && storage_entries.len() == 1
        && storage_entries[0].1.mip_levels > 1
        && ((cmd_index as u32) + 1) < storage_entries[0].1.mip_levels
    {
        let (canvas_id, resolved) = storage_entries[0];
        let src_mip = cmd_index as u32;
        let dst_mip = src_mip + 1;
        if cmd_index >= 1 {
            let subresource_barrier = ImageSubresourceBarrierDesc::single_mip(
                resolved.image,
                resolved.aspect,
                src_mip,
                resolved.array_layers,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
            cmd_transition_image_subresource(pass_ctx.device, pass_ctx.cmd, subresource_barrier);
        }

        let src_view = pass_ctx
            .canvas_mip_view(canvas_id, src_mip)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "pass '{}' missing mip {src_mip} storage view for canvas {}",
                    pass_desc.name, canvas_id
                ))
            })?;
        let dst_view = pass_ctx
            .canvas_mip_view(canvas_id, dst_mip)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "pass '{}' missing mip {dst_mip} storage view for canvas {}",
                    pass_desc.name, canvas_id
                ))
            })?;
        storage_views.push(src_view);
        storage_views.push(dst_view);
    } else {
        for (canvas_id, resolved) in storage_entries {
            let view = if resolved.mip_levels > 1 {
                pass_ctx.canvas_mip_view(canvas_id, 0).ok_or_else(|| {
                    RenderError::InvalidInput(format!(
                        "pass '{}' missing mip 0 storage view for multi-mip canvas {}",
                        pass_desc.name, canvas_id
                    ))
                })?
            } else {
                resolved.view
            };
            storage_views.push(view);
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
                sampler: linear_sampler,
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

fn collect_set0_bindings(desc: &ShaderPipelineDesc) -> RenderResult<Vec<ShaderBindingDesc>> {
    let mut merged: BTreeMap<u32, ShaderBindingDesc> = BTreeMap::new();
    let mut ingest = |bindings: &[ShaderBindingDesc]| -> RenderResult<()> {
        for b in bindings {
            if b.set != 0 {
                return Err(RenderError::InvalidInput(format!(
                    "OffscreenGraphSession currently auto-binds set 0 only, got set {}",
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

const fn binding_kind_discriminant(kind: ShaderBindingKind) -> u8 {
    match kind {
        ShaderBindingKind::SampledImage => 0,
        ShaderBindingKind::StorageImage => 1,
        ShaderBindingKind::Sampler => 2,
        ShaderBindingKind::UniformBuffer => 3,
        ShaderBindingKind::StorageBuffer => 4,
    }
}

fn stage_mask_to_vk(mask: u32) -> vk::ShaderStageFlags {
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
