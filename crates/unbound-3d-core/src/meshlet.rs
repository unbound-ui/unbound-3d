use core::fmt;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::culling::BoundingSphere;
use crate::geometry::canonicalize_f32;
use crate::math::canonical_f32_bits;
use crate::mesh::MeshData;

pub const DEFAULT_MESHLET_MAX_VERTICES: u32 = 64;
pub const DEFAULT_MESHLET_MAX_TRIANGLES: u32 = 124;
pub const MIN_MESHLET_MAX_VERTICES: u32 = 3;
pub const MAX_MESHLET_MAX_VERTICES: u32 = 256;
pub const MIN_MESHLET_MAX_TRIANGLES: u32 = 1;
pub const MAX_MESHLET_MAX_TRIANGLES: u32 = 512;
pub const DEGENERATE_CONE_CUTOFF: f32 = 1.0;

const NORMAL_LEN_SQ_EPSILON: f64 = 1e-18;
const RADIUS_CONSERVATIVE_SCALE: f64 = 1.0 + 1e-6;
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshletBuildError {
    InvalidMaxVertices {
        max_vertices: u32,
        min: u32,
        max: u32,
    },
    InvalidMaxTriangles {
        max_triangles: u32,
        min: u32,
        max: u32,
    },
    InvalidIndexCount {
        count: usize,
    },
    IndexOutOfBounds {
        index_position: usize,
        index: u32,
        vertex_count: usize,
    },
    NonFiniteVertexPosition {
        vertex_index: usize,
    },
    IndexOverflow,
}

impl fmt::Display for MeshletBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMaxVertices {
                max_vertices,
                min,
                max,
            } => write!(
                f,
                "meshlet max_vertices ({max_vertices}) must be in range {min}..={max}"
            ),
            Self::InvalidMaxTriangles {
                max_triangles,
                min,
                max,
            } => write!(
                f,
                "meshlet max_triangles ({max_triangles}) must be in range {min}..={max}"
            ),
            Self::InvalidIndexCount { count } => write!(
                f,
                "mesh index count ({count}) must be a multiple of 3 for triangle lists"
            ),
            Self::IndexOutOfBounds {
                index_position,
                index,
                vertex_count,
            } => write!(
                f,
                "mesh index {index} at position {index_position} is out of bounds for {vertex_count} vertices"
            ),
            Self::NonFiniteVertexPosition { vertex_index } => {
                write!(f, "vertex {vertex_index} has non-finite position")
            }
            Self::IndexOverflow => f.write_str("meshlet index buffer exceeded u32 capacity"),
        }
    }
}

impl std::error::Error for MeshletBuildError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshletBuildConfig {
    pub max_vertices: u32,
    pub max_triangles: u32,
}

impl Default for MeshletBuildConfig {
    fn default() -> Self {
        Self {
            max_vertices: DEFAULT_MESHLET_MAX_VERTICES,
            max_triangles: DEFAULT_MESHLET_MAX_TRIANGLES,
        }
    }
}

impl MeshletBuildConfig {
    pub fn new(max_vertices: u32, max_triangles: u32) -> Result<Self, MeshletBuildError> {
        let cfg = Self {
            max_vertices,
            max_triangles,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), MeshletBuildError> {
        if !(MIN_MESHLET_MAX_VERTICES..=MAX_MESHLET_MAX_VERTICES).contains(&self.max_vertices) {
            return Err(MeshletBuildError::InvalidMaxVertices {
                max_vertices: self.max_vertices,
                min: MIN_MESHLET_MAX_VERTICES,
                max: MAX_MESHLET_MAX_VERTICES,
            });
        }
        if !(MIN_MESHLET_MAX_TRIANGLES..=MAX_MESHLET_MAX_TRIANGLES).contains(&self.max_triangles) {
            return Err(MeshletBuildError::InvalidMaxTriangles {
                max_triangles: self.max_triangles,
                min: MIN_MESHLET_MAX_TRIANGLES,
                max: MAX_MESHLET_MAX_TRIANGLES,
            });
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct GpuMeshletDesc {
    pub vertex_offset: u32,
    pub triangle_offset: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct GpuMeshletBounds {
    pub center: [f32; 3],
    pub radius: f32,
    pub cone_axis: [f32; 3],
    pub cone_cutoff: f32,
}

impl GpuMeshletBounds {
    #[must_use]
    pub const fn degenerate(center: [f32; 3], radius: f32) -> Self {
        Self {
            center,
            radius,
            cone_axis: [0.0, 0.0, 0.0],
            cone_cutoff: DEGENERATE_CONE_CUTOFF,
        }
    }

    #[must_use]
    pub const fn bounding_sphere(&self) -> BoundingSphere {
        BoundingSphere::new(Vec3::from_array(self.center), self.radius)
    }

    #[must_use]
    pub fn is_cone_degenerate(&self) -> bool {
        if !self.cone_cutoff.is_finite() || self.cone_cutoff >= DEGENERATE_CONE_CUTOFF {
            return true;
        }
        let len_sq = self.cone_axis[0] * self.cone_axis[0]
            + self.cone_axis[1] * self.cone_axis[1]
            + self.cone_axis[2] * self.cone_axis[2];
        !len_sq.is_finite() || len_sq <= 1e-12
    }

    #[must_use]
    pub fn is_backface_culled(&self, camera_position: [f32; 3]) -> bool {
        if self.is_cone_degenerate()
            || !self.radius.is_finite()
            || self.radius < 0.0
            || !self.center.iter().all(|v| v.is_finite())
            || !camera_position.iter().all(|v| v.is_finite())
        {
            return false;
        }
        let dx = self.center[0] - camera_position[0];
        let dy = self.center[1] - camera_position[1];
        let dz = self.center[2] - camera_position[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        if !dist_sq.is_finite() {
            return false;
        }
        let dist = dist_sq.sqrt();
        if dist <= self.radius {
            return false;
        }
        let dot = dx * self.cone_axis[0] + dy * self.cone_axis[1] + dz * self.cone_axis[2];
        dot > self.cone_cutoff * dist + self.radius
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeshletBuildOutput {
    pub meshlets: Vec<GpuMeshletDesc>,
    pub bounds: Vec<GpuMeshletBounds>,
    pub vertex_indices: Vec<u32>,
    pub primitive_indices: Vec<u8>,
    pub deterministic_hash: u64,
}

impl MeshletBuildOutput {
    #[must_use]
    pub fn empty() -> Self {
        let mut out = Self {
            meshlets: Vec::new(),
            bounds: Vec::new(),
            vertex_indices: Vec::new(),
            primitive_indices: Vec::new(),
            deterministic_hash: 0,
        };
        out.deterministic_hash = compute_output_hash(&out);
        out
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.meshlets.is_empty()
    }

    #[must_use]
    pub const fn meshlet_count(&self) -> usize {
        self.meshlets.len()
    }

    #[must_use]
    pub const fn triangle_count(&self) -> usize {
        self.primitive_indices.len() / 3
    }

    #[must_use]
    pub fn meshlet_vertex_indices(&self, meshlet_index: usize) -> Option<&[u32]> {
        let desc = self.meshlets.get(meshlet_index)?;
        let start = desc.vertex_offset as usize;
        let end = start.checked_add(desc.vertex_count as usize)?;
        self.vertex_indices.get(start..end)
    }

    #[must_use]
    pub fn meshlet_primitive_indices(&self, meshlet_index: usize) -> Option<&[u8]> {
        let desc = self.meshlets.get(meshlet_index)?;
        let start = desc.triangle_offset as usize;
        let byte_count = (desc.triangle_count as usize).checked_mul(3)?;
        let end = start.checked_add(byte_count)?;
        self.primitive_indices.get(start..end)
    }
}

pub fn build_meshlets(
    mesh: &MeshData,
    config: MeshletBuildConfig,
) -> Result<MeshletBuildOutput, MeshletBuildError> {
    config.validate()?;

    if !mesh.indices.len().is_multiple_of(3) {
        return Err(MeshletBuildError::InvalidIndexCount {
            count: mesh.indices.len(),
        });
    }

    if mesh.indices.is_empty() {
        return Ok(MeshletBuildOutput::empty());
    }

    let vertex_count = mesh.vertices.len();
    for (index_position, &index) in mesh.indices.iter().enumerate() {
        let idx = index as usize;
        if idx >= vertex_count {
            return Err(MeshletBuildError::IndexOutOfBounds {
                index_position,
                index,
                vertex_count,
            });
        }
        let pos = mesh.vertices[idx].position;
        if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
            return Err(MeshletBuildError::NonFiniteVertexPosition { vertex_index: idx });
        }
    }

    let triangles: &[[u32; 3]] = mesh.indices.as_chunks::<3>().0;
    let triangle_count = triangles.len();

    let mut vertex_tri_counts = vec![0u32; vertex_count];
    let mut tri_centroids = Vec::with_capacity(triangle_count);
    let mut tri_normals = Vec::with_capacity(triangle_count);

    for &tri in triangles {
        let (uniq, uniq_len) = unique_triangle_vertices(tri);
        for &v in &uniq[..uniq_len] {
            vertex_tri_counts[v as usize] += 1;
        }
        let p0 = mesh.vertices[tri[0] as usize].position;
        let p1 = mesh.vertices[tri[1] as usize].position;
        let p2 = mesh.vertices[tri[2] as usize].position;
        tri_centroids.push([
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ]);
        tri_normals.push(compute_triangle_unit_normal(p0, p1, p2));
    }

    let mut vertex_tri_offsets = Vec::with_capacity(vertex_count + 1);
    let mut running_offset = 0usize;
    for &count in &vertex_tri_counts {
        vertex_tri_offsets.push(running_offset);
        running_offset += count as usize;
    }
    vertex_tri_offsets.push(running_offset);

    let mut vertex_tri_data = vec![0u32; running_offset];
    let mut write_cursors = vertex_tri_offsets[..vertex_count].to_vec();
    for (tri_idx, &tri) in triangles.iter().enumerate() {
        let (uniq, uniq_len) = unique_triangle_vertices(tri);
        let tri_u32 = u32::try_from(tri_idx).map_err(|_| MeshletBuildError::IndexOverflow)?;
        for &v in &uniq[..uniq_len] {
            let slot = &mut write_cursors[v as usize];
            vertex_tri_data[*slot] = tri_u32;
            *slot += 1;
        }
    }

    let max_vertices = config.max_vertices as usize;
    let max_triangles = config.max_triangles as usize;

    let mut live_triangles = vertex_tri_counts;
    let mut emitted = vec![false; triangle_count];
    let mut used_vertex_slot = vec![u16::MAX; vertex_count];
    let mut candidate_stamp = vec![0u32; triangle_count];
    let mut current_stamp = 0u32;

    let mut current_vertices = Vec::with_capacity(max_vertices);
    let mut current_triangles = Vec::with_capacity(max_triangles);
    let mut candidates = Vec::new();

    let mut meshlets = Vec::new();
    let mut bounds = Vec::new();
    let mut vertex_indices = Vec::new();
    let mut primitive_indices = Vec::new();

    let mut next_seed = 0usize;
    let mut emitted_count = 0usize;

    while emitted_count < triangle_count {
        while next_seed < triangle_count && emitted[next_seed] {
            next_seed += 1;
        }
        if next_seed >= triangle_count {
            break;
        }

        current_vertices.clear();
        current_triangles.clear();
        let mut centroid_sum = [0.0_f64; 3];

        let push_triangle = |tri_idx: usize,
                             emitted: &mut [bool],
                             live_triangles: &mut [u32],
                             used_vertex_slot: &mut [u16],
                             current_vertices: &mut Vec<u32>,
                             current_triangles: &mut Vec<usize>,
                             centroid_sum: &mut [f64; 3]| {
            let tri = triangles[tri_idx];
            let (uniq, uniq_len) = unique_triangle_vertices(tri);
            for &v in &uniq[..uniq_len] {
                let v_usize = v as usize;
                if used_vertex_slot[v_usize] == u16::MAX {
                    let local_slot = current_vertices.len() as u16;
                    used_vertex_slot[v_usize] = local_slot;
                    current_vertices.push(v);
                }
                live_triangles[v_usize] = live_triangles[v_usize].saturating_sub(1);
            }
            emitted[tri_idx] = true;
            current_triangles.push(tri_idx);
            let c = tri_centroids[tri_idx];
            centroid_sum[0] += f64::from(c[0]);
            centroid_sum[1] += f64::from(c[1]);
            centroid_sum[2] += f64::from(c[2]);
        };

        push_triangle(
            next_seed,
            &mut emitted,
            &mut live_triangles,
            &mut used_vertex_slot,
            &mut current_vertices,
            &mut current_triangles,
            &mut centroid_sum,
        );
        emitted_count += 1;

        while current_triangles.len() < max_triangles {
            current_stamp = current_stamp.wrapping_add(1);
            if current_stamp == 0 {
                candidate_stamp.fill(0);
                current_stamp = 1;
            }
            candidates.clear();

            for &v in &current_vertices {
                let v_usize = v as usize;
                if live_triangles[v_usize] == 0 {
                    continue;
                }
                let start = vertex_tri_offsets[v_usize];
                let end = vertex_tri_offsets[v_usize + 1];
                for &adj_tri_u32 in &vertex_tri_data[start..end] {
                    let adj_tri = adj_tri_u32 as usize;
                    if emitted[adj_tri] || candidate_stamp[adj_tri] == current_stamp {
                        continue;
                    }
                    candidate_stamp[adj_tri] = current_stamp;
                    candidates.push(adj_tri);
                }
            }

            if candidates.is_empty() {
                break;
            }

            let inv_tri_count = (current_triangles.len() as f64).recip();
            let cluster_center = [
                (centroid_sum[0] * inv_tri_count) as f32,
                (centroid_sum[1] * inv_tri_count) as f32,
                (centroid_sum[2] * inv_tri_count) as f32,
            ];

            let mut best: Option<(usize, usize, usize, f32)> = None;
            for &cand_tri in &candidates {
                let tri = triangles[cand_tri];
                let (uniq, uniq_len) = unique_triangle_vertices(tri);
                let mut extra_verts = 0usize;
                let mut closing_verts = 0usize;
                for &v in &uniq[..uniq_len] {
                    let v_usize = v as usize;
                    if used_vertex_slot[v_usize] == u16::MAX {
                        extra_verts += 1;
                    }
                    if live_triangles[v_usize] == 1 {
                        closing_verts += 1;
                    }
                }
                if current_vertices.len() + extra_verts > max_vertices {
                    continue;
                }
                let c = tri_centroids[cand_tri];
                let dx = c[0] - cluster_center[0];
                let dy = c[1] - cluster_center[1];
                let dz = c[2] - cluster_center[2];
                let dist_sq = dx * dx + dy * dy + dz * dz;

                let is_better = match best {
                    None => true,
                    Some((best_tri, best_extra, best_closing, best_dist_sq)) => {
                        if extra_verts != best_extra {
                            extra_verts < best_extra
                        } else if closing_verts != best_closing {
                            closing_verts > best_closing
                        } else {
                            match dist_sq.total_cmp(&best_dist_sq) {
                                core::cmp::Ordering::Less => true,
                                core::cmp::Ordering::Greater => false,
                                core::cmp::Ordering::Equal => cand_tri < best_tri,
                            }
                        }
                    }
                };
                if is_better {
                    best = Some((cand_tri, extra_verts, closing_verts, dist_sq));
                }
            }

            let Some((chosen_tri, _, _, _)) = best else {
                break;
            };

            push_triangle(
                chosen_tri,
                &mut emitted,
                &mut live_triangles,
                &mut used_vertex_slot,
                &mut current_vertices,
                &mut current_triangles,
                &mut centroid_sum,
            );
            emitted_count += 1;
        }

        let vertex_offset =
            u32::try_from(vertex_indices.len()).map_err(|_| MeshletBuildError::IndexOverflow)?;
        let triangle_offset =
            u32::try_from(primitive_indices.len()).map_err(|_| MeshletBuildError::IndexOverflow)?;
        let vertex_count_u32 =
            u32::try_from(current_vertices.len()).map_err(|_| MeshletBuildError::IndexOverflow)?;
        let triangle_count_u32 =
            u32::try_from(current_triangles.len()).map_err(|_| MeshletBuildError::IndexOverflow)?;

        vertex_indices.extend_from_slice(&current_vertices);
        for &tri_idx in &current_triangles {
            let tri = triangles[tri_idx];
            primitive_indices.push(used_vertex_slot[tri[0] as usize] as u8);
            primitive_indices.push(used_vertex_slot[tri[1] as usize] as u8);
            primitive_indices.push(used_vertex_slot[tri[2] as usize] as u8);
        }

        meshlets.push(GpuMeshletDesc {
            vertex_offset,
            triangle_offset,
            vertex_count: vertex_count_u32,
            triangle_count: triangle_count_u32,
        });
        bounds.push(compute_meshlet_bounds(
            mesh,
            &current_vertices,
            &current_triangles,
            &tri_normals,
        ));

        for &v in &current_vertices {
            used_vertex_slot[v as usize] = u16::MAX;
        }
    }

    let mut output = MeshletBuildOutput {
        meshlets,
        bounds,
        vertex_indices,
        primitive_indices,
        deterministic_hash: 0,
    };
    output.deterministic_hash = compute_output_hash(&output);
    Ok(output)
}

#[inline]
fn unique_triangle_vertices(tri: [u32; 3]) -> ([u32; 3], usize) {
    let mut out = [tri[0], 0, 0];
    let mut len = 1usize;
    if tri[1] != tri[0] {
        out[len] = tri[1];
        len += 1;
    }
    if tri[2] != tri[0] && tri[2] != tri[1] {
        out[len] = tri[2];
        len += 1;
    }
    (out, len)
}

fn compute_triangle_unit_normal(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> Option<[f64; 3]> {
    let e1x = f64::from(p1[0]) - f64::from(p0[0]);
    let e1y = f64::from(p1[1]) - f64::from(p0[1]);
    let e1z = f64::from(p1[2]) - f64::from(p0[2]);

    let e2x = f64::from(p2[0]) - f64::from(p0[0]);
    let e2y = f64::from(p2[1]) - f64::from(p0[1]);
    let e2z = f64::from(p2[2]) - f64::from(p0[2]);

    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;

    let len_sq = nx * nx + ny * ny + nz * nz;
    if !len_sq.is_finite() || len_sq <= NORMAL_LEN_SQ_EPSILON {
        return None;
    }
    let inv_len = len_sq.sqrt().recip();
    Some([nx * inv_len, ny * inv_len, nz * inv_len])
}

fn compute_meshlet_bounds(
    mesh: &MeshData,
    cluster_vertices: &[u32],
    cluster_triangles: &[usize],
    tri_normals: &[Option<[f64; 3]>],
) -> GpuMeshletBounds {
    let (center, radius) = compute_ritter_bounding_sphere(mesh, cluster_vertices);
    let (cone_axis, cone_cutoff) = compute_normal_cone(cluster_triangles, tri_normals);

    GpuMeshletBounds {
        center: [
            canonicalize_f32(center[0]),
            canonicalize_f32(center[1]),
            canonicalize_f32(center[2]),
        ],
        radius: canonicalize_f32(radius),
        cone_axis: [
            canonicalize_f32(cone_axis[0]),
            canonicalize_f32(cone_axis[1]),
            canonicalize_f32(cone_axis[2]),
        ],
        cone_cutoff: canonicalize_f32(cone_cutoff),
    }
}

fn compute_ritter_bounding_sphere(mesh: &MeshData, cluster_vertices: &[u32]) -> ([f32; 3], f32) {
    if cluster_vertices.is_empty() {
        return ([0.0, 0.0, 0.0], 0.0);
    }

    let p_first = position_f64(mesh, cluster_vertices[0]);
    let mut min_idx = [0usize; 3];
    let mut max_idx = [0usize; 3];
    let mut min_val = p_first;
    let mut max_val = p_first;

    for (local_idx, &v) in cluster_vertices.iter().enumerate().skip(1) {
        let p = position_f64(mesh, v);
        for axis in 0..3 {
            if p[axis] < min_val[axis] {
                min_val[axis] = p[axis];
                min_idx[axis] = local_idx;
            }
            if p[axis] > max_val[axis] {
                max_val[axis] = p[axis];
                max_idx[axis] = local_idx;
            }
        }
    }

    let mut best_pair = (min_idx[0], max_idx[0]);
    let mut best_dist_sq = -1.0_f64;
    for axis in 0..3 {
        let pa = position_f64(mesh, cluster_vertices[min_idx[axis]]);
        let pb = position_f64(mesh, cluster_vertices[max_idx[axis]]);
        let d_sq = dist_sq_f64(pa, pb);
        if d_sq > best_dist_sq {
            best_dist_sq = d_sq;
            best_pair = (min_idx[axis], max_idx[axis]);
        }
    }

    let pa = position_f64(mesh, cluster_vertices[best_pair.0]);
    let pb = position_f64(mesh, cluster_vertices[best_pair.1]);
    let mut center = [
        0.5 * (pa[0] + pb[0]),
        0.5 * (pa[1] + pb[1]),
        0.5 * (pa[2] + pb[2]),
    ];
    let mut radius = 0.5 * best_dist_sq.max(0.0).sqrt();

    for &v in cluster_vertices {
        let p = position_f64(mesh, v);
        let d_sq = dist_sq_f64(p, center);
        if d_sq > radius * radius {
            let d = d_sq.sqrt();
            let new_radius = 0.5 * (radius + d);
            let k = (new_radius - radius) / d;
            center[0] += (p[0] - center[0]) * k;
            center[1] += (p[1] - center[1]) * k;
            center[2] += (p[2] - center[2]) * k;
            radius = new_radius;
        }
    }

    let center_f32 = [center[0] as f32, center[1] as f32, center[2] as f32];
    let center_f64 = [
        f64::from(center_f32[0]),
        f64::from(center_f32[1]),
        f64::from(center_f32[2]),
    ];

    let mut max_dist_sq = 0.0_f64;
    for &v in cluster_vertices {
        let p = position_f64(mesh, v);
        let d_sq = dist_sq_f64(p, center_f64);
        if d_sq > max_dist_sq {
            max_dist_sq = d_sq;
        }
    }

    let raw_radius = max_dist_sq.sqrt();
    let conservative_radius = if raw_radius > 0.0 {
        (raw_radius * RADIUS_CONSERVATIVE_SCALE) as f32
    } else {
        0.0
    };

    (center_f32, conservative_radius)
}

fn compute_normal_cone(
    cluster_triangles: &[usize],
    tri_normals: &[Option<[f64; 3]>],
) -> ([f32; 3], f32) {
    let mut sum = [0.0_f64; 3];
    let mut valid_count = 0usize;

    for &tri_idx in cluster_triangles {
        if let Some(n) = tri_normals[tri_idx] {
            sum[0] += n[0];
            sum[1] += n[1];
            sum[2] += n[2];
            valid_count += 1;
        }
    }

    if valid_count == 0 {
        return ([0.0, 0.0, 0.0], DEGENERATE_CONE_CUTOFF);
    }

    let len_sq = sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2];
    if !len_sq.is_finite() || len_sq <= NORMAL_LEN_SQ_EPSILON {
        return ([0.0, 0.0, 0.0], DEGENERATE_CONE_CUTOFF);
    }

    let inv_len = len_sq.sqrt().recip();
    let axis_f64 = [sum[0] * inv_len, sum[1] * inv_len, sum[2] * inv_len];

    let mut min_dot = 1.0_f64;
    for &tri_idx in cluster_triangles {
        if let Some(n) = tri_normals[tri_idx] {
            let dot = n[0] * axis_f64[0] + n[1] * axis_f64[1] + n[2] * axis_f64[2];
            if dot < min_dot {
                min_dot = dot;
            }
        }
    }

    if !min_dot.is_finite() || min_dot <= 0.0 {
        return ([0.0, 0.0, 0.0], DEGENERATE_CONE_CUTOFF);
    }

    let axis_f32_raw = [axis_f64[0] as f32, axis_f64[1] as f32, axis_f64[2] as f32];
    let axis_f32_len_sq = axis_f32_raw[0] * axis_f32_raw[0]
        + axis_f32_raw[1] * axis_f32_raw[1]
        + axis_f32_raw[2] * axis_f32_raw[2];
    if !axis_f32_len_sq.is_finite() || axis_f32_len_sq <= 1e-12 {
        return ([0.0, 0.0, 0.0], DEGENERATE_CONE_CUTOFF);
    }
    let axis_f32_inv = axis_f32_len_sq.sqrt().recip();
    let axis_f32 = [
        axis_f32_raw[0] * axis_f32_inv,
        axis_f32_raw[1] * axis_f32_inv,
        axis_f32_raw[2] * axis_f32_inv,
    ];

    let clamped_min_dot = min_dot.clamp(0.0, 1.0);
    let cutoff = (1.0 - clamped_min_dot * clamped_min_dot).max(0.0).sqrt() as f32;
    if !cutoff.is_finite() || cutoff >= DEGENERATE_CONE_CUTOFF {
        return ([0.0, 0.0, 0.0], DEGENERATE_CONE_CUTOFF);
    }

    (axis_f32, cutoff)
}

#[inline]
fn position_f64(mesh: &MeshData, vertex_index: u32) -> [f64; 3] {
    let p = mesh.vertices[vertex_index as usize].position;
    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
}

#[inline]
fn dist_sq_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

fn compute_output_hash(output: &MeshletBuildOutput) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;

    h = fnv1a_update(h, &(output.meshlets.len() as u64).to_le_bytes());
    for desc in &output.meshlets {
        h = fnv1a_update(h, &desc.vertex_offset.to_le_bytes());
        h = fnv1a_update(h, &desc.triangle_offset.to_le_bytes());
        h = fnv1a_update(h, &desc.vertex_count.to_le_bytes());
        h = fnv1a_update(h, &desc.triangle_count.to_le_bytes());
    }

    h = fnv1a_update(h, &(output.bounds.len() as u64).to_le_bytes());
    for bound in &output.bounds {
        for c in bound.center {
            h = fnv1a_update(h, &canonical_f32_bits(c).to_le_bytes());
        }
        h = fnv1a_update(h, &canonical_f32_bits(bound.radius).to_le_bytes());
        for c in bound.cone_axis {
            h = fnv1a_update(h, &canonical_f32_bits(c).to_le_bytes());
        }
        h = fnv1a_update(h, &canonical_f32_bits(bound.cone_cutoff).to_le_bytes());
    }

    h = fnv1a_update(h, &(output.vertex_indices.len() as u64).to_le_bytes());
    for &vi in &output.vertex_indices {
        h = fnv1a_update(h, &vi.to_le_bytes());
    }

    h = fnv1a_update(h, &(output.primitive_indices.len() as u64).to_le_bytes());
    h = fnv1a_update(h, &output.primitive_indices);

    h
}
