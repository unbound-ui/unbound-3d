use ash::vk;
use unbound_3d_core::{
    Aabb, AlphaMode, FrameVertexUpdate, MeshData, PbrMaterial, PbrVertex, Submesh,
};

use crate::bindless::VulkanBindlessPool;
use crate::contract::BindlessBufferHandle;
use crate::error::{RenderError, RenderResult};
use crate::vk_helpers::{DeviceContext, GpuBuffer};

pub const DEFAULT_VBO_RING_LEN: usize = 3;

pub struct GpuMesh {
    mesh_data: MeshData,
    vbo_ring: Vec<GpuBuffer>,
    skin_vbo: Option<GpuBuffer>,
    active_vbo_slot: usize,
    ibo: GpuBuffer,
    ibo_rebuild_count: u64,
    vbo_hot_update_count: u64,
    static_submesh_order: Vec<usize>,
    blend_start_index: usize,
    vbo_ssbo_handles: Vec<BindlessBufferHandle>,
    skin_vbo_ssbo_handle: Option<BindlessBufferHandle>,
    ibo_ssbo_handle: Option<BindlessBufferHandle>,
}

impl GpuMesh {
    pub fn upload(ctx: &DeviceContext, mut mesh_data: MeshData) -> RenderResult<Self> {
        validate_mesh_bounds(&mesh_data)?;

        for mat in &mut mesh_data.materials {
            *mat = mat.sanitized();
        }
        if mesh_data.bounds.is_none_or(|b| !b.is_valid()) {
            mesh_data.bounds = Aabb::from_vertices(&mesh_data.vertices);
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
                vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER,
                host_props,
            )?;
            buf.write_bytes(&ctx.device, vbo_bytes)?;
            vbo_ring.push(buf);
        }

        let skin_vbo = if let Some(skin_vertices) = &mesh_data.skin_vertices {
            let skin_bytes: &[u8] = bytemuck::cast_slice(skin_vertices);
            let buf = GpuBuffer::new(
                ctx,
                skin_bytes.len() as vk::DeviceSize,
                vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER,
                host_props,
            )?;
            buf.write_bytes(&ctx.device, skin_bytes)?;
            Some(buf)
        } else {
            None
        };

        let ibo = GpuBuffer::new(
            ctx,
            ibo_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER,
            host_props,
        )?;
        ibo.write_bytes(&ctx.device, ibo_bytes)?;

        let (static_submesh_order, blend_start_index) = compute_static_submesh_order(&mesh_data);

        Ok(Self {
            mesh_data,
            vbo_ring,
            skin_vbo,
            active_vbo_slot: 0,
            ibo,
            ibo_rebuild_count: 0,
            vbo_hot_update_count: 0,
            static_submesh_order,
            blend_start_index,
            vbo_ssbo_handles: Vec::new(),
            skin_vbo_ssbo_handle: None,
            ibo_ssbo_handle: None,
        })
    }

    pub fn update_frame_vertices(
        &mut self,
        device: &ash::Device,
        update: &FrameVertexUpdate,
    ) -> RenderResult<usize> {
        if self.vbo_ring.is_empty() {
            return Err(RenderError::InvalidInput(
                "cannot update vertices on a destroyed GpuMesh".to_owned(),
            ));
        }
        update.apply_to_vertices(&mut self.mesh_data.vertices)?;
        self.mesh_data.bounds = Aabb::from_vertices(&self.mesh_data.vertices);
        self.active_vbo_slot = (self.active_vbo_slot + 1) % self.vbo_ring.len();
        let bytes: &[u8] = bytemuck::cast_slice(&self.mesh_data.vertices);
        self.vbo_ring[self.active_vbo_slot].write_bytes(device, bytes)?;
        self.vbo_hot_update_count += 1;
        Ok(self.active_vbo_slot)
    }

    #[must_use]
    pub fn bounds(&self) -> Option<Aabb> {
        self.mesh_data
            .bounds
            .or_else(|| Aabb::from_vertices(&self.mesh_data.vertices))
    }

    #[must_use]
    pub fn active_vbo(&self) -> vk::Buffer {
        self.vbo_ring[self.active_vbo_slot].buffer
    }

    #[must_use]
    pub const fn active_vbo_slot(&self) -> usize {
        self.active_vbo_slot
    }

    #[must_use]
    pub fn skin_vbo(&self) -> Option<vk::Buffer> {
        self.skin_vbo.as_ref().map(|b| b.buffer)
    }

    #[must_use]
    pub const fn is_skinned(&self) -> bool {
        self.skin_vbo.is_some()
    }

    #[must_use]
    pub fn skin_vbo_bytes(&self) -> u64 {
        self.skin_vbo.as_ref().map_or(0, |b| b.size)
    }

    #[must_use]
    pub const fn ibo(&self) -> vk::Buffer {
        self.ibo.buffer
    }

    pub fn register_bindless_ssbos(&mut self, pool: &mut VulkanBindlessPool) -> RenderResult<()> {
        if self.vbo_ring.is_empty() {
            return Err(RenderError::InvalidInput(
                "cannot register bindless SSBOs on a destroyed GpuMesh".to_owned(),
            ));
        }
        if !self.vbo_ssbo_handles.is_empty() || self.ibo_ssbo_handle.is_some() {
            return Ok(());
        }

        let mut registered_vbos = Vec::with_capacity(self.vbo_ring.len());
        for buf in &self.vbo_ring {
            match pool.register_external_storage_buffer(buf.buffer, buf.size) {
                Ok(handle) => registered_vbos.push(handle),
                Err(err) => {
                    for handle in registered_vbos {
                        let _ = pool.unregister_storage_buffer(handle);
                    }
                    return Err(err);
                }
            }
        }

        let skin_handle = if let Some(skin) = &self.skin_vbo {
            match pool.register_external_storage_buffer(skin.buffer, skin.size) {
                Ok(handle) => Some(handle),
                Err(err) => {
                    for handle in registered_vbos {
                        let _ = pool.unregister_storage_buffer(handle);
                    }
                    return Err(err);
                }
            }
        } else {
            None
        };

        let ibo_handle = match pool.register_external_storage_buffer(self.ibo.buffer, self.ibo.size)
        {
            Ok(handle) => handle,
            Err(err) => {
                for handle in registered_vbos {
                    let _ = pool.unregister_storage_buffer(handle);
                }
                if let Some(handle) = skin_handle {
                    let _ = pool.unregister_storage_buffer(handle);
                }
                return Err(err);
            }
        };

        self.vbo_ssbo_handles = registered_vbos;
        self.skin_vbo_ssbo_handle = skin_handle;
        self.ibo_ssbo_handle = Some(ibo_handle);
        Ok(())
    }

    pub fn unregister_bindless_ssbos(&mut self, pool: &mut VulkanBindlessPool) -> RenderResult<()> {
        for handle in self.vbo_ssbo_handles.drain(..) {
            if handle.is_valid() {
                pool.unregister_storage_buffer(handle)?;
            }
        }
        if let Some(handle) = self.skin_vbo_ssbo_handle.take()
            && handle.is_valid()
        {
            pool.unregister_storage_buffer(handle)?;
        }
        if let Some(handle) = self.ibo_ssbo_handle.take()
            && handle.is_valid()
        {
            pool.unregister_storage_buffer(handle)?;
        }
        Ok(())
    }

    #[must_use]
    pub fn active_vbo_ssbo_handle(&self) -> BindlessBufferHandle {
        self.vbo_ssbo_handles
            .get(self.active_vbo_slot)
            .copied()
            .unwrap_or(BindlessBufferHandle::INVALID)
    }

    #[must_use]
    pub fn ibo_ssbo_handle(&self) -> BindlessBufferHandle {
        self.ibo_ssbo_handle
            .unwrap_or(BindlessBufferHandle::INVALID)
    }

    #[must_use]
    pub const fn skin_vbo_ssbo_handle(&self) -> Option<BindlessBufferHandle> {
        self.skin_vbo_ssbo_handle
    }

    #[must_use]
    pub fn active_vbo_byte_len(&self) -> u64 {
        self.vbo_ring
            .get(self.active_vbo_slot)
            .map_or(0, |b| b.size)
    }

    #[must_use]
    pub const fn ibo_byte_len(&self) -> u64 {
        self.ibo.size
    }

    #[must_use]
    pub const fn ibo_rebuild_count(&self) -> u64 {
        self.ibo_rebuild_count
    }

    #[must_use]
    pub const fn vbo_hot_update_count(&self) -> u64 {
        self.vbo_hot_update_count
    }

    #[must_use]
    pub fn submeshes(&self) -> &[Submesh] {
        &self.mesh_data.submeshes
    }

    #[must_use]
    pub fn materials(&self) -> &[PbrMaterial] {
        &self.mesh_data.materials
    }

    #[must_use]
    pub fn sorted_submesh_indices(&self, camera_pos: [f32; 3]) -> Vec<usize> {
        self.mesh_data.sorted_submesh_indices(camera_pos)
    }

    #[must_use]
    pub fn submesh_draw_order<'a>(
        &'a self,
        camera_pos: [f32; 3],
        scratch: &'a mut Vec<usize>,
    ) -> &'a [usize] {
        let total = self.static_submesh_order.len();
        if self.blend_start_index + 1 >= total {
            return &self.static_submesh_order;
        }
        scratch.clear();
        scratch.extend_from_slice(&self.static_submesh_order);
        sort_blend_submeshes_by_distance(
            &self.mesh_data,
            self.bounds(),
            camera_pos,
            &mut scratch[self.blend_start_index..],
        );
        scratch.as_slice()
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        let vbo_total: u64 = self.vbo_ring.iter().map(|b| b.size).sum();
        vbo_total + self.skin_vbo_bytes() + self.ibo.size
    }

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

    pub fn destroy(&mut self, device: &ash::Device) {
        for buf in &mut self.vbo_ring {
            buf.destroy(device);
        }
        self.vbo_ring.clear();
        if let Some(mut skin_vbo) = self.skin_vbo.take() {
            skin_vbo.destroy(device);
        }
        self.ibo.destroy(device);
    }
}

fn compute_static_submesh_order(mesh_data: &MeshData) -> (Vec<usize>, usize) {
    let mut order: Vec<usize> = (0..mesh_data.submeshes.len()).collect();
    order.sort_by(|&a, &b| {
        let rank_a = mesh_data
            .materials
            .get(mesh_data.submeshes[a].material_index)
            .map_or(AlphaMode::Opaque, |m| m.alpha_mode)
            .sort_rank();
        let rank_b = mesh_data
            .materials
            .get(mesh_data.submeshes[b].material_index)
            .map_or(AlphaMode::Opaque, |m| m.alpha_mode)
            .sort_rank();
        rank_a.cmp(&rank_b).then_with(|| a.cmp(&b))
    });
    let blend_start = order
        .iter()
        .position(|&idx| {
            matches!(
                mesh_data
                    .materials
                    .get(mesh_data.submeshes[idx].material_index)
                    .map_or(AlphaMode::Opaque, |m| m.alpha_mode),
                AlphaMode::Blend
            )
        })
        .unwrap_or(order.len());
    (order, blend_start)
}

#[must_use]
pub fn compute_submesh_draw_order(mesh_data: &MeshData, camera_pos: [f32; 3]) -> Vec<usize> {
    let (mut order, blend_start) = compute_static_submesh_order(mesh_data);
    if blend_start + 1 < order.len() {
        sort_blend_submeshes_by_distance(
            mesh_data,
            mesh_data.bounds,
            camera_pos,
            &mut order[blend_start..],
        );
    }
    order
}

fn sort_blend_submeshes_by_distance(
    mesh_data: &MeshData,
    mesh_bounds: Option<Aabb>,
    camera_pos: [f32; 3],
    blend_indices: &mut [usize],
) {
    let fallback_center = mesh_bounds
        .filter(Aabb::is_valid)
        .map_or([0.0, 0.0, 0.0], |b| b.center());
    let safe_cam = [
        if camera_pos[0].is_finite() {
            camera_pos[0]
        } else {
            0.0
        },
        if camera_pos[1].is_finite() {
            camera_pos[1]
        } else {
            0.0
        },
        if camera_pos[2].is_finite() {
            camera_pos[2]
        } else {
            0.0
        },
    ];
    blend_indices.sort_by(|&a, &b| {
        let center_a = mesh_data.submeshes[a]
            .bounds
            .filter(Aabb::is_valid)
            .map_or(fallback_center, |bb| bb.center());
        let center_b = mesh_data.submeshes[b]
            .bounds
            .filter(Aabb::is_valid)
            .map_or(fallback_center, |bb| bb.center());
        let dist_a = dist_sq_f64(safe_cam, center_a);
        let dist_b = dist_sq_f64(safe_cam, center_b);
        dist_b.total_cmp(&dist_a).then_with(|| a.cmp(&b))
    });
}

#[inline]
fn dist_sq_f64(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dx = f64::from(a[0]) - f64::from(b[0]);
    let dy = f64::from(a[1]) - f64::from(b[1]);
    let dz = f64::from(a[2]) - f64::from(b[2]);
    dx * dx + dy * dy + dz * dz
}

pub(crate) fn validate_mesh_bounds(mesh_data: &MeshData) -> RenderResult<()> {
    if mesh_data.vertices.is_empty() || mesh_data.indices.is_empty() {
        return Err(RenderError::InvalidInput(
            "mesh upload requires non-empty vertices and indices".to_owned(),
        ));
    }
    if !mesh_data.indices.len().is_multiple_of(3) {
        return Err(RenderError::InvalidInput(format!(
            "mesh index count {} is not a multiple of 3",
            mesh_data.indices.len()
        )));
    }

    let vertex_count = mesh_data.vertices.len();
    for (v_idx, vertex) in mesh_data.vertices.iter().enumerate() {
        if !vertex.is_finite() {
            return Err(RenderError::InvalidInput(format!(
                "mesh vertex[{v_idx}] contains non-finite attributes"
            )));
        }
    }
    if let Some(skin_vertices) = &mesh_data.skin_vertices
        && skin_vertices.len() != vertex_count
    {
        return Err(RenderError::InvalidInput(format!(
            "skin vertex stream length {} does not match vertex count {vertex_count}",
            skin_vertices.len()
        )));
    }
    for (pos, &idx) in mesh_data.indices.iter().enumerate() {
        if (idx as usize) >= vertex_count {
            return Err(RenderError::InvalidInput(format!(
                "mesh index[{pos}] = {idx} out of bounds for {vertex_count} vertices"
            )));
        }
    }

    let index_len = mesh_data.indices.len() as u64;
    for (sub_idx, sub) in mesh_data.submeshes.iter().enumerate() {
        let end = (sub.index_offset as u64)
            .checked_add(sub.index_count as u64)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!("submesh[{sub_idx}] index range overflow"))
            })?;
        if end > index_len {
            return Err(RenderError::InvalidInput(format!(
                "submesh[{sub_idx}] index range {}..{} exceeds index buffer length {}",
                sub.index_offset, end, index_len
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::{MeshData, PbrMaterial, PbrVertex, Submesh};

    use super::validate_mesh_bounds;

    #[test]
    fn validate_mesh_bounds_rejects_submesh_offset_overflow_and_oob() {
        let verts = vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ];
        let oob_submesh = MeshData::new(
            verts.clone(),
            vec![0, 1, 2],
            vec![Submesh::new(2, 3, 0)],
            vec![PbrMaterial::default()],
        );
        assert!(validate_mesh_bounds(&oob_submesh).is_err());

        let overflow_submesh = MeshData::new(
            verts,
            vec![0, 1, 2],
            vec![Submesh::new(u32::MAX, 3, 0)],
            vec![PbrMaterial::default()],
        );
        assert!(validate_mesh_bounds(&overflow_submesh).is_err());
    }

    #[test]
    fn validate_mesh_bounds_rejects_out_of_bounds_vertex_index() {
        let verts = vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ];
        let bad_idx = MeshData::new(
            verts,
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        );
        let err = validate_mesh_bounds(&bad_idx).expect_err("oob vertex index must fail");
        assert!(err.to_string().contains("out of bounds"));
    }

    #[test]
    fn validate_mesh_bounds_accepts_valid_mesh() {
        let verts = vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ];
        let ok = MeshData::new(
            verts,
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        );
        assert!(validate_mesh_bounds(&ok).is_ok());
    }

    #[test]
    fn validate_mesh_bounds_checks_skin_vertex_stream_length() {
        let verts = vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ];
        let bad = MeshData::new(
            verts.clone(),
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        )
        .with_skin_vertices(vec![unbound_3d_core::SkinVertex::rigid(0); 2]);
        assert!(validate_mesh_bounds(&bad).is_err());

        let good = MeshData::new(
            verts,
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        )
        .with_skin_vertices(vec![unbound_3d_core::SkinVertex::rigid(0); 3]);
        assert!(validate_mesh_bounds(&good).is_ok());
    }

    #[test]
    fn validate_mesh_bounds_rejects_non_finite_vertices_and_unaligned_indices() {
        let bad_pos = MeshData::new(
            vec![
                PbrVertex::new([f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]),
                PbrVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                PbrVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ],
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        );
        let err = validate_mesh_bounds(&bad_pos).expect_err("non-finite vertex must fail");
        assert!(err.to_string().contains("non-finite"));

        let bad_uv = MeshData::new(
            vec![
                PbrVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]).with_uv0([f32::INFINITY, 0.0]),
                PbrVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                PbrVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ],
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        );
        assert!(validate_mesh_bounds(&bad_uv).is_err());

        let unaligned = MeshData::new(
            vec![
                PbrVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                PbrVertex::new([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                PbrVertex::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ],
            vec![0, 1],
            vec![Submesh::new(0, 2, 0)],
            vec![PbrMaterial::default()],
        );
        assert!(validate_mesh_bounds(&unaligned).is_err());
    }
}
