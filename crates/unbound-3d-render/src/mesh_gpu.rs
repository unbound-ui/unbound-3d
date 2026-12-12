//! GPU 网格缓冲管理：持久化索引缓冲（IBO）+ 多帧环形顶点缓冲（`vbo_ring`）热更新。

use ash::vk;
use unbound_3d_core::{Aabb, FrameVertexUpdate, MeshData, PbrMaterial, PbrVertex, Submesh};

use crate::error::{RenderError, RenderResult};
use crate::vk_helpers::{DeviceContext, GpuBuffer};

/// 环形顶点缓冲默认槽位数（适配三帧在途不冲突热更）。
pub const DEFAULT_VBO_RING_LEN: usize = 3;

/// GPU 网格资源，支持动画逐帧零重建 IBO 的顶点环形热更新。
pub struct GpuMesh {
    mesh_data: MeshData,
    vbo_ring: Vec<GpuBuffer>,
    active_vbo_slot: usize,
    ibo: GpuBuffer,
    ibo_rebuild_count: u64,
    vbo_hot_update_count: u64,
}

impl GpuMesh {
    /// 上传 [`MeshData`] 至 GPU：初始化持久化 IBO 与 `DEFAULT_VBO_RING_LEN` 槽位 `vbo_ring`。
    pub fn upload(ctx: &DeviceContext, mesh_data: MeshData) -> RenderResult<Self> {
        if mesh_data.vertices.is_empty() || mesh_data.indices.is_empty() {
            return Err(RenderError::InvalidInput(
                "mesh upload requires non-empty vertices and indices".to_owned(),
            ));
        }

        let vbo_bytes: &[u8] = bytemuck::cast_slice(&mesh_data.vertices);
        let ibo_bytes: &[u8] = bytemuck::cast_slice(&mesh_data.indices);

        let host_props =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

        let mut vbo_ring = Vec::with_capacity(DEFAULT_VBO_RING_LEN);
        for _ in 0..DEFAULT_VBO_RING_LEN {
            let buf = GpuBuffer::new(
                ctx,
                vbo_bytes.len() as vk::DeviceSize,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                host_props,
            )?;
            buf.write_bytes(&ctx.device, vbo_bytes)?;
            vbo_ring.push(buf);
        }

        let ibo = GpuBuffer::new(
            ctx,
            ibo_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::INDEX_BUFFER,
            host_props,
        )?;
        ibo.write_bytes(&ctx.device, ibo_bytes)?;

        Ok(Self {
            mesh_data,
            vbo_ring,
            active_vbo_slot: 0,
            ibo,
            ibo_rebuild_count: 0,
            vbo_hot_update_count: 0,
        })
    }

    /// 帧间动画顶点热更新：轮转至下一 `vbo_ring` 槽位写入新顶点数据，全程零重建 IBO。
    pub fn update_frame_vertices(
        &mut self,
        device: &ash::Device,
        update: &FrameVertexUpdate,
    ) -> RenderResult<usize> {
        update.apply_to_vertices(&mut self.mesh_data.vertices)?;
        self.mesh_data.bounds = Aabb::from_vertices(&self.mesh_data.vertices);
        self.active_vbo_slot = (self.active_vbo_slot + 1) % self.vbo_ring.len();
        let bytes: &[u8] = bytemuck::cast_slice(&self.mesh_data.vertices);
        self.vbo_ring[self.active_vbo_slot].write_bytes(device, bytes)?;
        self.vbo_hot_update_count += 1;
        Ok(self.active_vbo_slot)
    }

    /// 返回网格的整体世界空间轴对齐包围盒（优先使用 `MeshData::bounds`，否则从顶点实时计算）。
    #[must_use]
    pub fn bounds(&self) -> Option<Aabb> {
        self.mesh_data
            .bounds
            .or_else(|| Aabb::from_vertices(&self.mesh_data.vertices))
    }

    /// 返回当前生效的 VBO 句柄。
    #[must_use]
    pub fn active_vbo(&self) -> vk::Buffer {
        self.vbo_ring[self.active_vbo_slot].buffer
    }

    /// 返回当前生效的 `vbo_ring` 槽位索引。
    #[must_use]
    pub const fn active_vbo_slot(&self) -> usize {
        self.active_vbo_slot
    }

    /// 返回持久化 IBO 句柄。
    #[must_use]
    pub const fn ibo(&self) -> vk::Buffer {
        self.ibo.buffer
    }

    /// 返回 IBO 重建次数（帧间顶点热更新期间恒为 `0`）。
    #[must_use]
    pub const fn ibo_rebuild_count(&self) -> u64 {
        self.ibo_rebuild_count
    }

    /// 返回累计 `vbo_ring` 热更新次数。
    #[must_use]
    pub const fn vbo_hot_update_count(&self) -> u64 {
        self.vbo_hot_update_count
    }

    /// 返回子网格列表。
    #[must_use]
    pub fn submeshes(&self) -> &[Submesh] {
        &self.mesh_data.submeshes
    }

    /// 返回材质列表。
    #[must_use]
    pub fn materials(&self) -> &[PbrMaterial] {
        &self.mesh_data.materials
    }

    /// 按 `Opaque -> Mask -> 从远到近 Blend` 阶段计算子网格绘制顺序。
    #[must_use]
    pub fn sorted_submesh_indices(&self, camera_pos: [f32; 3]) -> Vec<usize> {
        self.mesh_data.sorted_submesh_indices(camera_pos)
    }

    /// 返回当前 VBO 环与 IBO 占用的显存字节数。
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        let vbo_total: u64 = self.vbo_ring.iter().map(|b| b.size).sum();
        vbo_total + self.ibo.size
    }

    /// 返回顶点结构体的 Vulkan 顶点绑定与属性描述（严格对齐 64B [`PbrVertex`]）。
    pub fn vertex_input_descriptions() -> (
        vk::VertexInputBindingDescription,
        [vk::VertexInputAttributeDescription; 5],
    ) {
        let binding = vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(core::mem::size_of::<PbrVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX);

        let attrs = [
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(core::mem::offset_of!(PbrVertex, position) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(1)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(core::mem::offset_of!(PbrVertex, normal) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(2)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(PbrVertex, tangent) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(3)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(core::mem::offset_of!(PbrVertex, uv0) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(4)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(core::mem::offset_of!(PbrVertex, color) as u32),
        ];

        (binding, attrs)
    }

    /// 显式释放 VBO 环与 IBO。
    pub fn destroy(&mut self, device: &ash::Device) {
        for buf in &mut self.vbo_ring {
            buf.destroy(device);
        }
        self.vbo_ring.clear();
        self.ibo.destroy(device);
    }
}
