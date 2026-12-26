use core::mem::{align_of, offset_of, size_of};
use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use unbound_3d_core::bvh::{Bvh, BvhFlatNode, BvhItem};
use unbound_3d_core::{Aabb, PbrVertex};
use unbound_3d_render::{BindlessBufferHandle, RenderError, RenderResult, VulkanBindlessPool};

use super::ddgi_bvh_spv::DDGI_BVH_TRACE_TEST_COMP_SPV;

pub const DDGI_BVH_INVALID_INDEX: u32 = u32::MAX;
pub const DDGI_BVH_MAX_LEAF_PRIMS: usize = 4;
pub const DDGI_BVH_FRAME_RING_LEN: usize = 3;
pub const DDGI_BVH_SAH_BUCKETS: usize = 12;
pub const DDGI_BVH_INSTANCE_FLAG_TWO_SIDED: u32 = 1 << 0;
pub const DDGI_BVH_INSTANCE_FLAG_NEGATIVE_SCALE: u32 = 1 << 1;
pub const DDGI_BVH_INSTANCE_FLAG_OPAQUE: u32 = 1 << 2;
pub const DDGI_BVH_HIT_FLAG_HIT: u32 = 1 << 0;
pub const DDGI_BVH_HIT_FLAG_BACKFACE: u32 = 1 << 1;
pub const DDGI_BVH_TRACE_WORKGROUP_SIZE: u32 = 64;

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub prim_count: u32,
}

impl From<BvhFlatNode> for GpuBvhNode {
    #[inline]
    fn from(node: BvhFlatNode) -> Self {
        Self {
            aabb_min: node.aabb_min,
            left_or_first: node.right_or_item_id,
            aabb_max: node.aabb_max,
            prim_count: node.prim_count,
        }
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBvhInstance {
    pub world_to_local: [[f32; 4]; 4],
    pub local_to_world: [[f32; 4]; 4],
    pub blas_root_node: u32,
    pub vbo_ssbo_handle: u32,
    pub ibo_ssbo_handle: u32,
    pub index_offset: u32,
    pub material_slot: u32,
    pub flags: u32,
    pub vertex_offset: u32,
    pub prim_count: u32,
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBlasDesc {
    pub root_node: u32,
    pub node_count: u32,
    pub prim_offset: u32,
    pub prim_count: u32,
    pub aabb_min: [f32; 3],
    pub _pad0: u32,
    pub aabb_max: [f32; 3],
    pub _pad1: u32,
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct SwBvhRay {
    pub origin: [f32; 3],
    pub t_min: f32,
    pub dir: [f32; 3],
    pub t_max: f32,
}

impl SwBvhRay {
    #[inline]
    #[must_use]
    pub const fn new(origin: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32) -> Self {
        Self {
            origin,
            t_min,
            dir,
            t_max,
        }
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct SwBvhGpuHitResult {
    pub t: f32,
    pub bary_u: f32,
    pub bary_v: f32,
    pub hit_flags: u32,
    pub world_pos: [f32; 3],
    pub material_slot: u32,
    pub world_normal: [f32; 3],
    pub instance_index: u32,
}

impl SwBvhGpuHitResult {
    #[inline]
    #[must_use]
    pub const fn is_hit(&self) -> bool {
        (self.hit_flags & DDGI_BVH_HIT_FLAG_HIT) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_backface(&self) -> bool {
        (self.hit_flags & DDGI_BVH_HIT_FLAG_BACKFACE) != 0
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct DdgiBvhTracePushConstants {
    pub tlas_nodes_handle: u32,
    pub tlas_instances_handle: u32,
    pub blas_nodes_handle: u32,
    pub blas_prims_handle: u32,
    pub tlas_node_count: u32,
    pub rays_handle: u32,
    pub hits_handle: u32,
    pub ray_count: u32,
}

const _: () = {
    assert!(size_of::<GpuBvhNode>() == 32);
    assert!(align_of::<GpuBvhNode>() == 16);
    assert!(offset_of!(GpuBvhNode, aabb_min) == 0);
    assert!(offset_of!(GpuBvhNode, left_or_first) == 12);
    assert!(offset_of!(GpuBvhNode, aabb_max) == 16);
    assert!(offset_of!(GpuBvhNode, prim_count) == 28);

    assert!(size_of::<GpuBvhInstance>() == 160);
    assert!(align_of::<GpuBvhInstance>() == 16);
    assert!(offset_of!(GpuBvhInstance, world_to_local) == 0);
    assert!(offset_of!(GpuBvhInstance, local_to_world) == 64);
    assert!(offset_of!(GpuBvhInstance, blas_root_node) == 128);
    assert!(offset_of!(GpuBvhInstance, vbo_ssbo_handle) == 132);
    assert!(offset_of!(GpuBvhInstance, ibo_ssbo_handle) == 136);
    assert!(offset_of!(GpuBvhInstance, index_offset) == 140);
    assert!(offset_of!(GpuBvhInstance, material_slot) == 144);
    assert!(offset_of!(GpuBvhInstance, flags) == 148);
    assert!(offset_of!(GpuBvhInstance, vertex_offset) == 152);
    assert!(offset_of!(GpuBvhInstance, prim_count) == 156);

    assert!(size_of::<GpuBlasDesc>() == 48);
    assert!(align_of::<GpuBlasDesc>() == 16);

    assert!(size_of::<SwBvhRay>() == 32);
    assert!(align_of::<SwBvhRay>() == 16);

    assert!(size_of::<SwBvhGpuHitResult>() == 48);
    assert!(align_of::<SwBvhGpuHitResult>() == 16);

    assert!(size_of::<DdgiBvhTracePushConstants>() == 32);
};

#[must_use]
pub const fn ddgi_bvh_trace_test_spv() -> &'static [u32] {
    DDGI_BVH_TRACE_TEST_COMP_SPV
}

#[derive(Debug, Clone, Copy)]
struct BlasPrimInfo {
    prim_idx: u32,
    bounds: Aabb,
    centroid: [f32; 3],
}

#[derive(Debug, Clone, Copy)]
struct SahBucket {
    count: usize,
    bounds: Option<Aabb>,
}

impl SahBucket {
    const fn empty() -> Self {
        Self {
            count: 0,
            bounds: None,
        }
    }

    fn add(&mut self, aabb: Aabb) {
        self.count += 1;
        self.bounds = Some(match self.bounds {
            Some(existing) => existing.union(aabb),
            None => aabb,
        });
    }
}

#[inline]
fn aabb_surface_area(aabb: Aabb) -> f32 {
    let e = aabb.extents();
    let dx = e[0].max(0.0);
    let dy = e[1].max(0.0);
    let dz = e[2].max(0.0);
    dx * dy + dy * dz + dz * dx
}

fn partition_in_place<T, F>(slice: &mut [T], mut pred: F) -> usize
where
    F: FnMut(&T) -> bool,
{
    let mut left = 0_usize;
    for i in 0..slice.len() {
        if pred(&slice[i]) {
            slice.swap(left, i);
            left += 1;
        }
    }
    left
}

fn choose_blas_split(
    prims: &mut [BlasPrimInfo],
    total_bounds: Aabb,
    centroid_bounds: Aabb,
) -> usize {
    let n = prims.len();
    let mid = n / 2;
    let c_extents = centroid_bounds.extents();
    let best_axis = if c_extents[0] >= c_extents[1] && c_extents[0] >= c_extents[2] {
        0
    } else if c_extents[1] >= c_extents[2] {
        1
    } else {
        2
    };

    if n <= DDGI_BVH_MAX_LEAF_PRIMS || c_extents[best_axis] <= 1e-6 {
        prims.select_nth_unstable_by(mid, |a, b| {
            a.centroid[best_axis]
                .total_cmp(&b.centroid[best_axis])
                .then_with(|| a.prim_idx.cmp(&b.prim_idx))
        });
        return mid;
    }

    let total_area = aabb_surface_area(total_bounds).max(1e-6);
    let mut best_cost = f32::INFINITY;
    let mut best_sah_axis = None;
    let mut best_sah_bucket = 0_usize;

    for axis in 0..3 {
        let span = c_extents[axis];
        if span <= 1e-6 {
            continue;
        }
        let min_c = centroid_bounds.min[axis];
        let inv_span = (DDGI_BVH_SAH_BUCKETS as f32) / span;
        let mut buckets = [SahBucket::empty(); DDGI_BVH_SAH_BUCKETS];

        for prim in prims.iter() {
            let raw = ((prim.centroid[axis] - min_c) * inv_span) as usize;
            let b = raw.min(DDGI_BVH_SAH_BUCKETS - 1);
            buckets[b].add(prim.bounds);
        }

        let mut prefix_bounds: [Option<Aabb>; DDGI_BVH_SAH_BUCKETS] = [None; DDGI_BVH_SAH_BUCKETS];
        let mut prefix_counts = [0_usize; DDGI_BVH_SAH_BUCKETS];
        let mut acc_bounds: Option<Aabb> = None;
        let mut acc_count = 0_usize;
        for i in 0..DDGI_BVH_SAH_BUCKETS {
            acc_count += buckets[i].count;
            if let Some(bb) = buckets[i].bounds {
                acc_bounds = Some(match acc_bounds {
                    Some(prev) => prev.union(bb),
                    None => bb,
                });
            }
            prefix_counts[i] = acc_count;
            prefix_bounds[i] = acc_bounds;
        }

        let mut suffix_bounds: Option<Aabb> = None;
        let mut suffix_count = 0_usize;
        for split_bucket in (1..DDGI_BVH_SAH_BUCKETS).rev() {
            suffix_count += buckets[split_bucket].count;
            if let Some(bb) = buckets[split_bucket].bounds {
                suffix_bounds = Some(match suffix_bounds {
                    Some(prev) => prev.union(bb),
                    None => bb,
                });
            }
            let left_count = prefix_counts[split_bucket - 1];
            if left_count == 0 || suffix_count == 0 {
                continue;
            }
            let left_area = prefix_bounds[split_bucket - 1].map_or(0.0, aabb_surface_area);
            let right_area = suffix_bounds.map_or(0.0, aabb_surface_area);
            let cost = 1.0
                + (left_area * (left_count as f32) + right_area * (suffix_count as f32))
                    / total_area;
            if cost < best_cost {
                best_cost = cost;
                best_sah_axis = Some(axis);
                best_sah_bucket = split_bucket;
            }
        }
    }

    if let Some(axis) = best_sah_axis {
        let min_c = centroid_bounds.min[axis];
        let inv_span = (DDGI_BVH_SAH_BUCKETS as f32) / c_extents[axis];
        let split_pos = partition_in_place(prims, |prim| {
            let b =
                (((prim.centroid[axis] - min_c) * inv_span) as usize).min(DDGI_BVH_SAH_BUCKETS - 1);
            b < best_sah_bucket
        });
        if split_pos > 0 && split_pos < n {
            return split_pos;
        }
    }

    prims.select_nth_unstable_by(mid, |a, b| {
        a.centroid[best_axis]
            .total_cmp(&b.centroid[best_axis])
            .then_with(|| a.prim_idx.cmp(&b.prim_idx))
    });
    mid
}

#[derive(Debug, Clone, Default)]
pub struct CpuBlasPool {
    nodes: Vec<GpuBvhNode>,
    prim_indices: Vec<u32>,
    descs: Vec<GpuBlasDesc>,
}

impl CpuBlasPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn nodes(&self) -> &[GpuBvhNode] {
        &self.nodes
    }

    #[must_use]
    pub fn prim_indices(&self) -> &[u32] {
        &self.prim_indices
    }

    #[must_use]
    pub fn descs(&self) -> &[GpuBlasDesc] {
        &self.descs
    }

    #[must_use]
    pub fn desc(&self, blas_id: u32) -> Option<GpuBlasDesc> {
        self.descs.get(blas_id as usize).copied()
    }

    pub fn build_submesh_blas(
        &mut self,
        vertices: &[PbrVertex],
        indices: &[u32],
        index_offset: u32,
        index_count: u32,
        vertex_offset: u32,
    ) -> Option<u32> {
        let tri_count = (index_count / 3) as usize;
        if tri_count == 0 {
            return None;
        }
        let start = index_offset as usize;
        let end = start.checked_add(tri_count * 3)?;
        if end > indices.len() {
            return None;
        }

        let mut prims = Vec::with_capacity(tri_count);
        for tri in 0..tri_count {
            let base = start + tri * 3;
            let i0 = vertex_offset.checked_add(indices[base])? as usize;
            let i1 = vertex_offset.checked_add(indices[base + 1])? as usize;
            let i2 = vertex_offset.checked_add(indices[base + 2])? as usize;
            let v0 = vertices.get(i0)?.position;
            let v1 = vertices.get(i1)?.position;
            let v2 = vertices.get(i2)?.position;
            let bmin = [
                v0[0].min(v1[0]).min(v2[0]),
                v0[1].min(v1[1]).min(v2[1]),
                v0[2].min(v1[2]).min(v2[2]),
            ];
            let bmax = [
                v0[0].max(v1[0]).max(v2[0]),
                v0[1].max(v1[1]).max(v2[1]),
                v0[2].max(v1[2]).max(v2[2]),
            ];
            let bounds = Aabb::new(bmin, bmax);
            if !bounds.is_valid() {
                continue;
            }
            let centroid = [
                (v0[0] + v1[0] + v2[0]) * (1.0 / 3.0),
                (v0[1] + v1[1] + v2[1]) * (1.0 / 3.0),
                (v0[2] + v1[2] + v2[2]) * (1.0 / 3.0),
            ];
            prims.push(BlasPrimInfo {
                prim_idx: tri as u32,
                bounds,
                centroid,
            });
        }

        if prims.is_empty() {
            return None;
        }

        let root_node = self.nodes.len() as u32;
        let prim_offset = self.prim_indices.len() as u32;
        self.build_blas_subtree(&mut prims);
        let node_count = (self.nodes.len() as u32).saturating_sub(root_node);
        let prim_count = (self.prim_indices.len() as u32).saturating_sub(prim_offset);
        let root_ref = self.nodes[root_node as usize];
        let blas_id = self.descs.len() as u32;
        self.descs.push(GpuBlasDesc {
            root_node,
            node_count,
            prim_offset,
            prim_count,
            aabb_min: root_ref.aabb_min,
            _pad0: 0,
            aabb_max: root_ref.aabb_max,
            _pad1: 0,
        });
        Some(blas_id)
    }

    fn build_blas_subtree(&mut self, prims: &mut [BlasPrimInfo]) {
        let mut total_bounds = prims[0].bounds;
        let mut centroid_bounds = Aabb::new(prims[0].centroid, prims[0].centroid);
        for p in &prims[1..] {
            total_bounds = total_bounds.union(p.bounds);
            centroid_bounds = centroid_bounds.union(Aabb::new(p.centroid, p.centroid));
        }

        if prims.len() <= DDGI_BVH_MAX_LEAF_PRIMS {
            let first = self.prim_indices.len() as u32;
            for p in prims.iter() {
                self.prim_indices.push(p.prim_idx);
            }
            self.nodes.push(GpuBvhNode {
                aabb_min: total_bounds.min,
                left_or_first: first,
                aabb_max: total_bounds.max,
                prim_count: prims.len() as u32,
            });
            return;
        }

        let split = choose_blas_split(prims, total_bounds, centroid_bounds);
        let node_idx = self.nodes.len();
        self.nodes.push(GpuBvhNode {
            aabb_min: total_bounds.min,
            left_or_first: DDGI_BVH_INVALID_INDEX,
            aabb_max: total_bounds.max,
            prim_count: 0,
        });

        let (left_slice, right_slice) = prims.split_at_mut(split);
        self.build_blas_subtree(left_slice);
        let right_idx = self.nodes.len() as u32;
        self.nodes[node_idx].left_or_first = right_idx;
        self.build_blas_subtree(right_slice);
    }
}

#[must_use]
pub fn transform_aabb(local_aabb: Aabb, local_to_world: Mat4) -> Aabb {
    let corners = [
        Vec3::new(local_aabb.min[0], local_aabb.min[1], local_aabb.min[2]),
        Vec3::new(local_aabb.max[0], local_aabb.min[1], local_aabb.min[2]),
        Vec3::new(local_aabb.min[0], local_aabb.max[1], local_aabb.min[2]),
        Vec3::new(local_aabb.max[0], local_aabb.max[1], local_aabb.min[2]),
        Vec3::new(local_aabb.min[0], local_aabb.min[1], local_aabb.max[2]),
        Vec3::new(local_aabb.max[0], local_aabb.min[1], local_aabb.max[2]),
        Vec3::new(local_aabb.min[0], local_aabb.max[1], local_aabb.max[2]),
        Vec3::new(local_aabb.max[0], local_aabb.max[1], local_aabb.max[2]),
    ];
    let mut wmin = Vec3::splat(f32::INFINITY);
    let mut wmax = Vec3::splat(f32::NEG_INFINITY);
    for c in corners {
        let wp = local_to_world.transform_point3(c);
        wmin = wmin.min(wp);
        wmax = wmax.max(wp);
    }
    Aabb::new(wmin.to_array(), wmax.to_array())
}

#[derive(Debug, Clone, Copy)]
pub struct DdgiBvhInstanceInput {
    pub id: u32,
    pub blas_id: u32,
    pub local_to_world: Mat4,
    pub vbo_ssbo_handle: BindlessBufferHandle,
    pub ibo_ssbo_handle: BindlessBufferHandle,
    pub index_offset: u32,
    pub vertex_offset: u32,
    pub material_slot: u32,
    pub two_sided: bool,
    pub opaque: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DdgiBvhFrameHandles {
    pub tlas_nodes_handle: BindlessBufferHandle,
    pub tlas_instances_handle: BindlessBufferHandle,
    pub blas_nodes_handle: BindlessBufferHandle,
    pub blas_prims_handle: BindlessBufferHandle,
    pub tlas_node_count: u32,
    pub instance_count: u32,
    pub ring_slot: usize,
}

#[derive(Debug, Clone, Copy)]
struct RingSlotBuffer {
    handle: BindlessBufferHandle,
    capacity_bytes: usize,
}

impl Default for RingSlotBuffer {
    fn default() -> Self {
        Self {
            handle: BindlessBufferHandle::INVALID,
            capacity_bytes: 0,
        }
    }
}

pub struct DdgiGpuBvh {
    blas_pool: CpuBlasPool,
    tlas_bvh: Bvh,
    cpu_tlas_nodes: Vec<GpuBvhNode>,
    cpu_instances: Vec<GpuBvhInstance>,
    instance_id_to_slot: BTreeMap<u32, u32>,
    blas_nodes_buf: RingSlotBuffer,
    blas_prims_buf: RingSlotBuffer,
    tlas_nodes_ring: [RingSlotBuffer; DDGI_BVH_FRAME_RING_LEN],
    tlas_instances_ring: [RingSlotBuffer; DDGI_BVH_FRAME_RING_LEN],
    active_ring_slot: usize,
}

impl Default for DdgiGpuBvh {
    fn default() -> Self {
        Self::new()
    }
}

impl DdgiGpuBvh {
    #[must_use]
    pub fn new() -> Self {
        Self {
            blas_pool: CpuBlasPool::new(),
            tlas_bvh: Bvh::new(),
            cpu_tlas_nodes: Vec::new(),
            cpu_instances: Vec::new(),
            instance_id_to_slot: BTreeMap::new(),
            blas_nodes_buf: RingSlotBuffer::default(),
            blas_prims_buf: RingSlotBuffer::default(),
            tlas_nodes_ring: [RingSlotBuffer::default(); DDGI_BVH_FRAME_RING_LEN],
            tlas_instances_ring: [RingSlotBuffer::default(); DDGI_BVH_FRAME_RING_LEN],
            active_ring_slot: 0,
        }
    }

    #[must_use]
    pub fn blas_pool(&self) -> &CpuBlasPool {
        &self.blas_pool
    }

    pub fn blas_pool_mut(&mut self) -> &mut CpuBlasPool {
        &mut self.blas_pool
    }

    #[must_use]
    pub fn cpu_tlas_nodes(&self) -> &[GpuBvhNode] {
        &self.cpu_tlas_nodes
    }

    #[must_use]
    pub fn cpu_instances(&self) -> &[GpuBvhInstance] {
        &self.cpu_instances
    }

    #[must_use]
    pub const fn active_ring_slot(&self) -> usize {
        self.active_ring_slot
    }

    pub fn upload_blas(&mut self, pool: &mut VulkanBindlessPool) -> RenderResult<()> {
        if self.blas_pool.nodes.is_empty() || self.blas_pool.prim_indices.is_empty() {
            return Err(RenderError::InvalidInput(
                "cannot upload empty BLAS pool".to_owned(),
            ));
        }
        upload_slice_into_slot(pool, &mut self.blas_nodes_buf, &self.blas_pool.nodes)?;
        upload_slice_into_slot(pool, &mut self.blas_prims_buf, &self.blas_pool.prim_indices)?;
        Ok(())
    }

    pub fn build_and_upload_tlas(
        &mut self,
        pool: &mut VulkanBindlessPool,
        inputs: &[DdgiBvhInstanceInput],
    ) -> RenderResult<DdgiBvhFrameHandles> {
        if !self.blas_nodes_buf.handle.is_valid() || !self.blas_prims_buf.handle.is_valid() {
            self.upload_blas(pool)?;
        }
        self.cpu_instances.clear();
        self.instance_id_to_slot.clear();

        let mut tlas_items = Vec::with_capacity(inputs.len());
        for input in inputs {
            let (gpu_inst, world_aabb) = self.pack_instance(*input)?;
            let slot = self.cpu_instances.len() as u32;
            self.cpu_instances.push(gpu_inst);
            self.instance_id_to_slot.insert(input.id, slot);
            tlas_items.push(BvhItem::new(slot, world_aabb));
        }

        self.tlas_bvh = Bvh::build(&tlas_items);
        self.flatten_and_upload_current_ring(pool)
    }

    pub fn refit_and_upload_tlas(
        &mut self,
        pool: &mut VulkanBindlessPool,
        inputs: &[DdgiBvhInstanceInput],
    ) -> RenderResult<DdgiBvhFrameHandles> {
        if self.cpu_instances.len() != inputs.len()
            || !inputs
                .iter()
                .all(|inp| self.instance_id_to_slot.contains_key(&inp.id))
        {
            self.active_ring_slot = (self.active_ring_slot + 1) % DDGI_BVH_FRAME_RING_LEN;
            return self.build_and_upload_tlas(pool, inputs);
        }

        self.active_ring_slot = (self.active_ring_slot + 1) % DDGI_BVH_FRAME_RING_LEN;
        for input in inputs {
            let slot = self.instance_id_to_slot[&input.id];
            let (gpu_inst, world_aabb) = self.pack_instance(*input)?;
            self.cpu_instances[slot as usize] = gpu_inst;
            self.tlas_bvh.update(slot, world_aabb);
        }
        self.tlas_bvh.refit();
        self.flatten_and_upload_current_ring(pool)
    }

    fn pack_instance(&self, input: DdgiBvhInstanceInput) -> RenderResult<(GpuBvhInstance, Aabb)> {
        let blas_desc = self.blas_pool.desc(input.blas_id).ok_or_else(|| {
            RenderError::InvalidInput(format!("invalid blas_id {}", input.blas_id))
        })?;
        let det = input.local_to_world.determinant();
        if !det.is_finite() || det.abs() < 1e-12 {
            return Err(RenderError::InvalidInput(format!(
                "instance {} has singular local_to_world matrix (det={det})",
                input.id
            )));
        }
        let world_to_local = input.local_to_world.inverse();
        let local_aabb = Aabb::new(blas_desc.aabb_min, blas_desc.aabb_max);
        let world_aabb = transform_aabb(local_aabb, input.local_to_world);

        let mut flags = 0_u32;
        if input.two_sided {
            flags |= DDGI_BVH_INSTANCE_FLAG_TWO_SIDED;
        }
        if det < 0.0 {
            flags |= DDGI_BVH_INSTANCE_FLAG_NEGATIVE_SCALE;
        }
        if input.opaque {
            flags |= DDGI_BVH_INSTANCE_FLAG_OPAQUE;
        }

        let gpu_inst = GpuBvhInstance {
            world_to_local: world_to_local.to_cols_array_2d(),
            local_to_world: input.local_to_world.to_cols_array_2d(),
            blas_root_node: blas_desc.root_node,
            vbo_ssbo_handle: input.vbo_ssbo_handle.raw(),
            ibo_ssbo_handle: input.ibo_ssbo_handle.raw(),
            index_offset: input.index_offset,
            material_slot: input.material_slot,
            flags,
            vertex_offset: input.vertex_offset,
            prim_count: blas_desc.prim_count,
        };
        Ok((gpu_inst, world_aabb))
    }

    fn flatten_and_upload_current_ring(
        &mut self,
        pool: &mut VulkanBindlessPool,
    ) -> RenderResult<DdgiBvhFrameHandles> {
        let flat = self.tlas_bvh.flatten_preorder();
        self.cpu_tlas_nodes.clear();
        self.cpu_tlas_nodes
            .extend(flat.into_iter().map(GpuBvhNode::from));

        let slot = self.active_ring_slot;
        let nodes_to_upload: &[GpuBvhNode] = if self.cpu_tlas_nodes.is_empty() {
            &[GpuBvhNode::default()]
        } else {
            &self.cpu_tlas_nodes
        };
        let insts_to_upload: &[GpuBvhInstance] = if self.cpu_instances.is_empty() {
            &[GpuBvhInstance::default()]
        } else {
            &self.cpu_instances
        };

        upload_slice_into_slot(pool, &mut self.tlas_nodes_ring[slot], nodes_to_upload)?;
        upload_slice_into_slot(pool, &mut self.tlas_instances_ring[slot], insts_to_upload)?;

        Ok(DdgiBvhFrameHandles {
            tlas_nodes_handle: self.tlas_nodes_ring[slot].handle,
            tlas_instances_handle: self.tlas_instances_ring[slot].handle,
            blas_nodes_handle: self.blas_nodes_buf.handle,
            blas_prims_handle: self.blas_prims_buf.handle,
            tlas_node_count: self.cpu_tlas_nodes.len() as u32,
            instance_count: self.cpu_instances.len() as u32,
            ring_slot: slot,
        })
    }

    pub fn destroy(&mut self, pool: &mut VulkanBindlessPool) {
        destroy_slot(pool, &mut self.blas_nodes_buf);
        destroy_slot(pool, &mut self.blas_prims_buf);
        for slot in &mut self.tlas_nodes_ring {
            destroy_slot(pool, slot);
        }
        for slot in &mut self.tlas_instances_ring {
            destroy_slot(pool, slot);
        }
    }
}

fn upload_slice_into_slot<T: Pod>(
    pool: &mut VulkanBindlessPool,
    slot: &mut RingSlotBuffer,
    items: &[T],
) -> RenderResult<()> {
    let bytes: &[u8] = bytemuck::cast_slice(items);
    if bytes.is_empty() {
        return Err(RenderError::InvalidInput(
            "cannot upload empty SSBO slice".to_owned(),
        ));
    }
    if slot.handle.is_valid() && slot.capacity_bytes >= bytes.len() {
        pool.update_storage_buffer(slot.handle, bytes)?;
        return Ok(());
    }
    if slot.handle.is_valid() {
        let _ = pool.destroy_storage_buffer(slot.handle);
        slot.handle = BindlessBufferHandle::INVALID;
        slot.capacity_bytes = 0;
    }
    let handle = pool.create_storage_buffer(bytes.len() as u64, Some(bytes))?;
    slot.handle = handle;
    slot.capacity_bytes = bytes.len();
    Ok(())
}

fn destroy_slot(pool: &mut VulkanBindlessPool, slot: &mut RingSlotBuffer) {
    if slot.handle.is_valid() {
        let _ = pool.destroy_storage_buffer(slot.handle);
        slot.handle = BindlessBufferHandle::INVALID;
        slot.capacity_bytes = 0;
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CpuBvhMeshRef<'a> {
    pub vertices: &'a [PbrVertex],
    pub indices: &'a [u32],
}

#[must_use]
pub fn trace_ray_cpu_reference(
    meshes_by_instance: &[CpuBvhMeshRef<'_>],
    instances: &[GpuBvhInstance],
    ray: SwBvhRay,
) -> SwBvhGpuHitResult {
    let miss = SwBvhGpuHitResult {
        t: ray.t_max.max(ray.t_min),
        bary_u: 0.0,
        bary_v: 0.0,
        hit_flags: 0,
        world_pos: [0.0, 0.0, 0.0],
        material_slot: DDGI_BVH_INVALID_INDEX,
        world_normal: [0.0, 1.0, 0.0],
        instance_index: DDGI_BVH_INVALID_INDEX,
    };

    let ro = Vec3::from_array(ray.origin);
    let rd = Vec3::from_array(ray.dir);
    if !ro.is_finite()
        || !rd.is_finite()
        || !ray.t_min.is_finite()
        || !ray.t_max.is_finite()
        || ray.t_max <= ray.t_min
        || rd.length_squared() < 1e-16
    {
        return miss;
    }

    let mut best_t = ray.t_max;
    let mut best = miss;

    for (inst_idx, (inst, mesh)) in instances.iter().zip(meshes_by_instance.iter()).enumerate() {
        let w2l = Mat4::from_cols_array_2d(&inst.world_to_local);
        let local_origin = w2l.transform_point3(ro);
        let local_dir = w2l.transform_vector3(rd);
        if local_dir.length_squared() < 1e-16 || !local_origin.is_finite() || !local_dir.is_finite()
        {
            continue;
        }

        let w2l_c0 = Vec3::new(
            inst.world_to_local[0][0],
            inst.world_to_local[0][1],
            inst.world_to_local[0][2],
        );
        let w2l_c1 = Vec3::new(
            inst.world_to_local[1][0],
            inst.world_to_local[1][1],
            inst.world_to_local[1][2],
        );
        let w2l_c2 = Vec3::new(
            inst.world_to_local[2][0],
            inst.world_to_local[2][1],
            inst.world_to_local[2][2],
        );

        let tri_count = inst.prim_count as usize;
        for tri in 0..tri_count {
            let ibo_base = (inst.index_offset as usize) + tri * 3;
            let i0 = (inst.vertex_offset as usize) + (mesh.indices[ibo_base] as usize);
            let i1 = (inst.vertex_offset as usize) + (mesh.indices[ibo_base + 1] as usize);
            let i2 = (inst.vertex_offset as usize) + (mesh.indices[ibo_base + 2] as usize);
            let v0 = Vec3::from_array(mesh.vertices[i0].position);
            let v1 = Vec3::from_array(mesh.vertices[i1].position);
            let v2 = Vec3::from_array(mesh.vertices[i2].position);

            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let pvec = local_dir.cross(e2);
            let det = e1.dot(pvec);
            if det.abs() < 1e-8 || !det.is_finite() {
                continue;
            }
            let inv_det = 1.0 / det;
            let tvec = local_origin - v0;
            let u = tvec.dot(pvec) * inv_det;
            if !(-1e-6..=1.0 + 1e-6).contains(&u) {
                continue;
            }
            let qvec = tvec.cross(e1);
            let v = local_dir.dot(qvec) * inv_det;
            if v < -1e-6 || (u + v) > 1.0 + 1e-6 {
                continue;
            }
            let t = e2.dot(qvec) * inv_det;
            if t < ray.t_min || t >= best_t || !t.is_finite() {
                continue;
            }

            best_t = t;
            let local_n = e1.cross(e2);
            let world_n = Vec3::new(
                w2l_c0.dot(local_n),
                w2l_c1.dot(local_n),
                w2l_c2.dot(local_n),
            );
            let world_n = if world_n.length_squared() > 1e-20 && world_n.is_finite() {
                world_n.normalize()
            } else {
                Vec3::Y
            };
            let is_backface = world_n.dot(rd) > 0.0;
            let hit_flags = DDGI_BVH_HIT_FLAG_HIT
                | if is_backface {
                    DDGI_BVH_HIT_FLAG_BACKFACE
                } else {
                    0
                };
            best = SwBvhGpuHitResult {
                t: best_t,
                bary_u: u.clamp(0.0, 1.0),
                bary_v: v.clamp(0.0, 1.0),
                hit_flags,
                world_pos: (ro + rd * best_t).to_array(),
                material_slot: inst.material_slot,
                world_normal: world_n.to_array(),
                instance_index: inst_idx as u32,
            };
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};
    use unbound_3d_core::PbrVertex;

    use super::{
        CpuBlasPool, CpuBvhMeshRef, DDGI_BVH_INSTANCE_FLAG_NEGATIVE_SCALE, GpuBvhInstance,
        SwBvhRay, trace_ray_cpu_reference,
    };

    #[test]
    fn cpu_blas_build_and_reference_ray_handles_non_uniform_and_negative_scale() {
        let vertices = vec![
            PbrVertex::new([-1.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([1.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];

        let mut blas = CpuBlasPool::new();
        let blas_id = blas
            .build_submesh_blas(&vertices, &indices, 0, indices.len() as u32, 0)
            .expect("build quad BLAS");
        let desc = blas.desc(blas_id).expect("BLAS desc");
        assert_eq!(desc.prim_count, 2);
        assert!(desc.node_count >= 1);

        let mat = Mat4::from_translation(Vec3::new(0.0, 0.0, -3.0))
            * Mat4::from_scale(Vec3::new(-2.0, 0.5, 1.0));
        let inst = GpuBvhInstance {
            world_to_local: mat.inverse().to_cols_array_2d(),
            local_to_world: mat.to_cols_array_2d(),
            blas_root_node: desc.root_node,
            vbo_ssbo_handle: 0,
            ibo_ssbo_handle: 0,
            index_offset: 0,
            material_slot: 7,
            flags: DDGI_BVH_INSTANCE_FLAG_NEGATIVE_SCALE,
            vertex_offset: 0,
            prim_count: desc.prim_count,
        };

        let hit = trace_ray_cpu_reference(
            &[CpuBvhMeshRef {
                vertices: &vertices,
                indices: &indices,
            }],
            &[inst],
            SwBvhRay::new([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0),
        );
        assert!(hit.is_hit());
        assert!((hit.t - 3.0).abs() < 1e-4);
        assert_eq!(hit.material_slot, 7);
        assert!(!hit.is_backface());
    }
}
