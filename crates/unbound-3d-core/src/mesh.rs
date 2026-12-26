use core::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::geometry::{GeometryError, canonicalize_f32, generate_tangents, is_degenerate_triangle};
use crate::material::{AlphaMode, PbrMaterial};
use crate::skinning::SkinVertex;
use crate::vertex::PbrVertex;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    #[must_use]
    pub const fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    #[must_use]
    pub fn from_positions(positions: &[[f32; 3]]) -> Option<Self> {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut found = false;

        for p in positions {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                continue;
            }
            found = true;
            for axis in 0..3 {
                let c = canonicalize_f32(p[axis]);
                min[axis] = min[axis].min(c);
                max[axis] = max[axis].max(c);
            }
        }

        found.then_some(Self {
            min: [
                canonicalize_f32(min[0]),
                canonicalize_f32(min[1]),
                canonicalize_f32(min[2]),
            ],
            max: [
                canonicalize_f32(max[0]),
                canonicalize_f32(max[1]),
                canonicalize_f32(max[2]),
            ],
        })
    }

    #[must_use]
    pub fn from_vertices(vertices: &[PbrVertex]) -> Option<Self> {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut found = false;

        for v in vertices {
            let p = v.position;
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                continue;
            }
            found = true;
            for axis in 0..3 {
                let c = canonicalize_f32(p[axis]);
                min[axis] = min[axis].min(c);
                max[axis] = max[axis].max(c);
            }
        }

        found.then_some(Self {
            min: [
                canonicalize_f32(min[0]),
                canonicalize_f32(min[1]),
                canonicalize_f32(min[2]),
            ],
            max: [
                canonicalize_f32(max[0]),
                canonicalize_f32(max[1]),
                canonicalize_f32(max[2]),
            ],
        })
    }

    #[must_use]
    pub fn from_indexed_vertices(vertices: &[PbrVertex], indices: &[u32]) -> Option<Self> {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut found = false;

        for &raw_idx in indices {
            let Some(v) = vertices.get(raw_idx as usize) else {
                continue;
            };
            let p = v.position;
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                continue;
            }
            found = true;
            for axis in 0..3 {
                let c = canonicalize_f32(p[axis]);
                min[axis] = min[axis].min(c);
                max[axis] = max[axis].max(c);
            }
        }

        found.then_some(Self {
            min: [
                canonicalize_f32(min[0]),
                canonicalize_f32(min[1]),
                canonicalize_f32(min[2]),
            ],
            max: [
                canonicalize_f32(max[0]),
                canonicalize_f32(max[1]),
                canonicalize_f32(max[2]),
            ],
        })
    }

    #[must_use]
    pub fn center(&self) -> [f32; 3] {
        let mid = |lo: f32, hi: f32| {
            if lo.is_finite() && hi.is_finite() {
                canonicalize_f32(0.5 * lo + 0.5 * hi)
            } else {
                0.0
            }
        };
        [
            mid(self.min[0], self.max[0]),
            mid(self.min[1], self.max[1]),
            mid(self.min[2], self.max[2]),
        ]
    }

    #[must_use]
    pub fn extents(&self) -> [f32; 3] {
        let span = |lo: f32, hi: f32| {
            if lo.is_finite() && hi.is_finite() {
                let diff = hi - lo;
                if diff.is_finite() {
                    canonicalize_f32(diff.max(0.0))
                } else {
                    0.0
                }
            } else {
                0.0
            }
        };
        [
            span(self.min[0], self.max[0]),
            span(self.min[1], self.max[1]),
            span(self.min[2], self.max[2]),
        ]
    }

    #[must_use]
    pub fn radius(&self) -> f32 {
        let half_span = |lo: f32, hi: f32| {
            if lo.is_finite() && hi.is_finite() {
                (0.5 * hi - 0.5 * lo).max(0.0)
            } else {
                0.0
            }
        };
        let hx = half_span(self.min[0], self.max[0]);
        let hy = half_span(self.min[1], self.max[1]);
        let hz = half_span(self.min[2], self.max[2]);
        let max_c = hx.max(hy).max(hz);
        if max_c <= 0.0 || !max_c.is_finite() {
            return 0.0;
        }
        let sx = hx / max_c;
        let sy = hy / max_c;
        let sz = hz / max_c;
        canonicalize_f32(max_c * (sx * sx + sy * sy + sz * sz).sqrt())
    }

    #[must_use]
    pub fn union(&self, other: Self) -> Self {
        let self_valid = self.is_valid();
        let other_valid = other.is_valid();
        if !self_valid && other_valid {
            return other;
        }
        if self_valid && !other_valid {
            return *self;
        }
        Self {
            min: [
                canonicalize_f32(self.min[0].min(other.min[0])),
                canonicalize_f32(self.min[1].min(other.min[1])),
                canonicalize_f32(self.min[2].min(other.min[2])),
            ],
            max: [
                canonicalize_f32(self.max[0].max(other.max[0])),
                canonicalize_f32(self.max[1].max(other.max[1])),
                canonicalize_f32(self.max[2].max(other.max[2])),
            ],
        }
    }

    #[must_use]
    pub fn is_valid(&self) -> bool {
        (0..3).all(|axis| {
            self.min[axis].is_finite()
                && self.max[axis].is_finite()
                && self.min[axis] <= self.max[axis]
        })
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MeshSanitizeReport {
    pub sanitized_vertices: usize,
    pub removed_oob_triangles: usize,
    pub removed_degenerate_triangles: usize,
    pub dropped_trailing_indices: usize,
    pub sanitized_materials: usize,
    pub clamped_submeshes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Submesh {
    pub index_offset: u32,
    pub index_count: u32,
    pub material_index: usize,
    pub bounds: Option<Aabb>,
}

impl Submesh {
    #[must_use]
    pub const fn new(index_offset: u32, index_count: u32, material_index: usize) -> Self {
        Self {
            index_offset,
            index_count,
            material_index,
            bounds: None,
        }
    }

    #[must_use]
    pub const fn with_bounds(mut self, bounds: Option<Aabb>) -> Self {
        self.bounds = bounds;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeshData {
    pub vertices: Vec<PbrVertex>,
    pub indices: Vec<u32>,
    pub submeshes: Vec<Submesh>,
    pub materials: Vec<PbrMaterial>,
    pub bounds: Option<Aabb>,
    pub skin_vertices: Option<Vec<SkinVertex>>,
}

impl MeshData {
    #[must_use]
    pub fn new(
        vertices: Vec<PbrVertex>,
        indices: Vec<u32>,
        submeshes: Vec<Submesh>,
        materials: Vec<PbrMaterial>,
    ) -> Self {
        let bounds = Aabb::from_vertices(&vertices);
        Self {
            vertices,
            indices,
            submeshes,
            materials,
            bounds,
            skin_vertices: None,
        }
    }

    #[must_use]
    pub fn with_skin_vertices(mut self, skin_vertices: Vec<SkinVertex>) -> Self {
        self.skin_vertices = Some(skin_vertices);
        self
    }

    #[must_use]
    pub fn is_skinned(&self) -> bool {
        self.skin_vertices.as_ref().is_some_and(|v| !v.is_empty())
    }

    pub fn validate(&self) -> Result<(), GeometryError> {
        if self.vertices.is_empty() {
            return Err(GeometryError::EmptyVertices);
        }
        if self.indices.is_empty() {
            return Err(GeometryError::EmptyIndices);
        }
        if !self.indices.len().is_multiple_of(3) {
            return Err(GeometryError::InvalidIndexCount {
                count: self.indices.len(),
            });
        }

        let vertex_count = self.vertices.len();
        if let Some(skin_vertices) = &self.skin_vertices
            && skin_vertices.len() != vertex_count
        {
            return Err(GeometryError::VertexCountMismatch {
                expected: vertex_count,
                actual: skin_vertices.len(),
            });
        }

        for (vertex_index, v) in self.vertices.iter().enumerate() {
            if !v.is_finite() {
                return Err(GeometryError::NonFiniteVertex { vertex_index });
            }
        }

        for (triangle_index, tri) in self.indices.as_chunks::<3>().0.iter().enumerate() {
            for (local_offset, &index) in tri.iter().enumerate() {
                if (index as usize) >= vertex_count {
                    return Err(GeometryError::IndexOutOfBounds {
                        index_position: triangle_index * 3 + local_offset,
                        index,
                        vertex_count,
                    });
                }
            }
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 == i1
                || i1 == i2
                || i0 == i2
                || is_degenerate_triangle(
                    self.vertices[i0].position,
                    self.vertices[i1].position,
                    self.vertices[i2].position,
                )
            {
                return Err(GeometryError::DegenerateTriangle { triangle_index });
            }
        }

        let index_len = self.indices.len() as u64;
        for (submesh_index, sub) in self.submeshes.iter().enumerate() {
            let end = (sub.index_offset as u64).checked_add(sub.index_count as u64);
            if end.is_none_or(|e| e > index_len) {
                return Err(GeometryError::SubmeshRangeOutOfBounds {
                    submesh_index,
                    offset: sub.index_offset,
                    count: sub.index_count,
                    index_len: self.indices.len(),
                });
            }
        }

        for (material_index, mat) in self.materials.iter().enumerate() {
            if !mat.is_valid() {
                return Err(GeometryError::InvalidMaterial { material_index });
            }
        }

        Ok(())
    }

    pub fn sanitize_in_place(&mut self) -> MeshSanitizeReport {
        let mut report = MeshSanitizeReport::default();

        for vertex in &mut self.vertices {
            let orig = *vertex;
            let clean = orig.sanitized();
            if bytemuck::bytes_of(&orig) != bytemuck::bytes_of(&clean) {
                report.sanitized_vertices += 1;
            }
            *vertex = clean;
        }

        if let Some(skin_vertices) = &mut self.skin_vertices {
            if skin_vertices.len() != self.vertices.len() {
                skin_vertices.resize(self.vertices.len(), SkinVertex::default());
            }
            for sv in skin_vertices.iter_mut() {
                *sv = sv.normalized();
            }
        }

        for mat in &mut self.materials {
            let orig = *mat;
            let clean = orig.sanitized();
            if !orig.is_valid() || orig != clean {
                report.sanitized_materials += 1;
            }
            *mat = clean;
        }

        let old_indices = core::mem::take(&mut self.indices);
        let old_len = old_indices.len();
        let old_len_u64 = old_len as u64;
        let mut new_indices = Vec::with_capacity(old_len);

        if self.submeshes.is_empty() {
            filter_triangles(&self.vertices, &old_indices, &mut new_indices, &mut report);
        } else {
            for sub in &mut self.submeshes {
                let mut adjusted = false;
                let raw_start = sub.index_offset as u64;
                let raw_end = raw_start.saturating_add(sub.index_count as u64);
                if raw_start > old_len_u64 || raw_end > old_len_u64 {
                    adjusted = true;
                }
                let start = raw_start.min(old_len_u64) as usize;
                let end = raw_end.min(old_len_u64) as usize;

                let new_start = new_indices.len();
                filter_triangles(
                    &self.vertices,
                    &old_indices[start..end],
                    &mut new_indices,
                    &mut report,
                );
                let new_end = new_indices.len();
                let new_offset = u32::try_from(new_start).unwrap_or(u32::MAX);
                let new_count = u32::try_from(new_end - new_start).unwrap_or(u32::MAX);
                if sub.index_offset != new_offset || sub.index_count != new_count {
                    adjusted = true;
                }
                sub.index_offset = new_offset;
                sub.index_count = new_count;
                sub.bounds =
                    Aabb::from_indexed_vertices(&self.vertices, &new_indices[new_start..new_end]);

                if !self.materials.is_empty() && sub.material_index >= self.materials.len() {
                    sub.material_index = 0;
                    adjusted = true;
                }
                if adjusted {
                    report.clamped_submeshes += 1;
                }
            }
        }

        self.indices = new_indices;
        self.bounds = Aabb::from_vertices(&self.vertices);
        report
    }

    #[must_use]
    pub fn sanitized(mut self) -> (Self, MeshSanitizeReport) {
        let report = self.sanitize_in_place();
        (self, report)
    }

    #[must_use]
    pub fn has_blend_submeshes(&self) -> bool {
        self.submeshes.iter().any(|sub| {
            matches!(
                self.materials
                    .get(sub.material_index)
                    .map_or(AlphaMode::Opaque, |m| m.alpha_mode),
                AlphaMode::Blend
            )
        })
    }

    pub fn sort_submesh_indices_into(&self, camera_position: [f32; 3], out: &mut Vec<usize>) {
        out.clear();
        out.extend(0..self.submeshes.len());
        if self.submeshes.len() <= 1 {
            return;
        }
        let safe_cam = [
            if camera_position[0].is_finite() {
                camera_position[0]
            } else {
                0.0
            },
            if camera_position[1].is_finite() {
                camera_position[1]
            } else {
                0.0
            },
            if camera_position[2].is_finite() {
                camera_position[2]
            } else {
                0.0
            },
        ];
        let fallback_center = self.bounds.map_or([0.0, 0.0, 0.0], |b| b.center());

        out.sort_by(|&a, &b| {
            let sub_a = &self.submeshes[a];
            let sub_b = &self.submeshes[b];
            let mode_a = self
                .materials
                .get(sub_a.material_index)
                .map_or(AlphaMode::Opaque, |m| m.alpha_mode);
            let mode_b = self
                .materials
                .get(sub_b.material_index)
                .map_or(AlphaMode::Opaque, |m| m.alpha_mode);

            let rank_cmp = mode_a.sort_rank().cmp(&mode_b.sort_rank());
            if rank_cmp != Ordering::Equal {
                return rank_cmp;
            }

            if matches!(mode_a, AlphaMode::Blend) {
                let center_a = sub_a.bounds.map_or(fallback_center, |bb| bb.center());
                let center_b = sub_b.bounds.map_or(fallback_center, |bb| bb.center());
                let dist_a = dist_sq(safe_cam, center_a);
                let dist_b = dist_sq(safe_cam, center_b);
                return dist_b.total_cmp(&dist_a).then_with(|| a.cmp(&b));
            }

            a.cmp(&b)
        });
    }

    #[must_use]
    pub fn sorted_submesh_indices(&self, camera_position: [f32; 3]) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.submeshes.len());
        self.sort_submesh_indices_into(camera_position, &mut order);
        order
    }
}

fn filter_triangles(
    vertices: &[PbrVertex],
    src_indices: &[u32],
    dst_indices: &mut Vec<u32>,
    report: &mut MeshSanitizeReport,
) {
    let vertex_count = vertices.len();
    let (chunks, remainder) = src_indices.as_chunks::<3>();
    report.dropped_trailing_indices += remainder.len();

    for tri in chunks {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count {
            report.removed_oob_triangles += 1;
            continue;
        }
        if i0 == i1
            || i1 == i2
            || i0 == i2
            || is_degenerate_triangle(
                vertices[i0].position,
                vertices[i1].position,
                vertices[i2].position,
            )
        {
            report.removed_degenerate_triangles += 1;
            continue;
        }
        dst_indices.extend_from_slice(tri);
    }
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[derive(Debug, Clone, PartialEq)]
pub struct SimpleMeshUpload {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[f32; 3]>>,
    pub tangents: Option<Vec<[f32; 4]>>,
    pub material: Option<PbrMaterial>,
}

impl SimpleMeshUpload {
    #[must_use]
    pub const fn new(positions: Vec<[f32; 3]>, normals: Vec<[f32; 3]>, indices: Vec<u32>) -> Self {
        Self {
            positions,
            normals,
            indices,
            uvs: None,
            colors: None,
            tangents: None,
            material: None,
        }
    }

    #[must_use]
    pub fn with_uvs(mut self, uvs: Vec<[f32; 2]>) -> Self {
        self.uvs = Some(uvs);
        self
    }

    #[must_use]
    pub fn with_colors(mut self, colors: Vec<[f32; 3]>) -> Self {
        self.colors = Some(colors);
        self
    }

    #[must_use]
    pub fn with_tangents(mut self, tangents: Vec<[f32; 4]>) -> Self {
        self.tangents = Some(tangents);
        self
    }

    #[must_use]
    pub const fn with_material(mut self, material: PbrMaterial) -> Self {
        self.material = Some(material);
        self
    }

    pub fn into_mesh_data(self) -> Result<MeshData, GeometryError> {
        let count = self.positions.len();
        if self.normals.len() != count {
            return Err(GeometryError::VertexCountMismatch {
                expected: count,
                actual: self.normals.len(),
            });
        }
        if let Some(uvs) = &self.uvs
            && uvs.len() != count
        {
            return Err(GeometryError::VertexCountMismatch {
                expected: count,
                actual: uvs.len(),
            });
        }
        if let Some(colors) = &self.colors
            && colors.len() != count
        {
            return Err(GeometryError::VertexCountMismatch {
                expected: count,
                actual: colors.len(),
            });
        }
        if let Some(tangents) = &self.tangents
            && tangents.len() != count
        {
            return Err(GeometryError::VertexCountMismatch {
                expected: count,
                actual: tangents.len(),
            });
        }

        let mut vertices = Vec::with_capacity(count);
        for idx in 0..count {
            let mut vertex = PbrVertex::new(self.positions[idx], self.normals[idx]);
            if let Some(uvs) = &self.uvs {
                vertex.uv0 = uvs[idx];
            }
            if let Some(colors) = &self.colors {
                vertex.color = colors[idx];
            }
            if let Some(tangents) = &self.tangents {
                vertex.tangent = tangents[idx];
            }
            vertices.push(vertex.sanitized());
        }

        let mut clean_indices = Vec::with_capacity(self.indices.len());
        let mut discard_report = MeshSanitizeReport::default();
        filter_triangles(
            &vertices,
            &self.indices,
            &mut clean_indices,
            &mut discard_report,
        );

        if self.tangents.is_none() {
            generate_tangents(&mut vertices, &clean_indices);
        }

        let bounds = Aabb::from_vertices(&vertices);
        let index_count = u32::try_from(clean_indices.len()).unwrap_or(u32::MAX);
        let submesh = Submesh::new(0, index_count, 0).with_bounds(bounds);
        let material = self.material.unwrap_or_default().sanitized();

        Ok(MeshData {
            vertices,
            indices: clean_indices,
            submeshes: vec![submesh],
            materials: vec![material],
            bounds,
            skin_vertices: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Aabb, MeshData, SimpleMeshUpload, Submesh};
    use crate::geometry::GeometryError;
    use crate::material::{AlphaMode, PbrMaterial};
    use crate::vertex::PbrVertex;

    #[test]
    fn aabb_center_and_radius_avoid_overflow_on_large_finite_bounds() {
        let large = 1.0e20_f32;
        let aabb = Aabb::new([-large, -large, -large], [large, large, large]);
        let center = aabb.center();
        let radius = aabb.radius();

        assert!(center.iter().all(|v| v.is_finite()));
        assert!(radius.is_finite() && radius > large);

        let high = Aabb::new([2.0e38, 2.0e38, 2.0e38], [3.0e38, 3.0e38, 3.0e38]);
        assert!(high.center().iter().all(|v| v.is_finite()));
        assert!(high.radius().is_finite());
    }

    #[test]
    fn aabb_extents_and_center_sanitize_non_finite_corners() {
        let bad = Aabb::new([f32::NAN, -1.0, f32::NEG_INFINITY], [1.0, 2.0, 3.0]);
        assert!(!bad.is_valid());
        assert_eq!(bad.extents(), [0.0, 3.0, 0.0]);
        assert!(bad.center().iter().all(|v| v.is_finite()));
        assert!(bad.radius().is_finite());
    }

    #[test]
    fn aabb_union_ignores_invalid_side_and_indexed_bounds_skips_oob() {
        let valid = Aabb::new([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0]);
        let invalid = Aabb::new([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]);
        assert_eq!(valid.union(invalid), valid);
        assert_eq!(invalid.union(valid), valid);

        let verts = [
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([3.0, -1.0, 2.0], [0.0, 1.0, 0.0]),
            PbrVertex::new([f32::NAN, 100.0, 0.0], [0.0, 1.0, 0.0]),
        ];
        let indexed = Aabb::from_indexed_vertices(&verts, &[0, 1, 2, 999])
            .expect("valid indexed vertices must yield aabb");
        assert_eq!(indexed, Aabb::new([0.0, -1.0, 0.0], [3.0, 0.0, 2.0]));
        assert!(Aabb::from_indexed_vertices(&verts, &[2, 999]).is_none());
    }

    #[test]
    fn mesh_data_validate_reports_degenerate_and_invalid_states_without_panic() {
        let empty = MeshData::new(Vec::new(), Vec::new(), Vec::new(), Vec::new());
        assert_eq!(empty.validate(), Err(GeometryError::EmptyVertices));

        let v0 = PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let v1 = PbrVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let v2 = PbrVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);

        let no_idx = MeshData::new(vec![v0, v1, v2], Vec::new(), Vec::new(), Vec::new());
        assert_eq!(no_idx.validate(), Err(GeometryError::EmptyIndices));

        let bad_len = MeshData::new(vec![v0, v1, v2], vec![0, 1], Vec::new(), Vec::new());
        assert_eq!(
            bad_len.validate(),
            Err(GeometryError::InvalidIndexCount { count: 2 })
        );

        let non_finite_v = MeshData::new(
            vec![
                PbrVertex::new([f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]),
                v1,
                v2,
            ],
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        );
        assert_eq!(
            non_finite_v.validate(),
            Err(GeometryError::NonFiniteVertex { vertex_index: 0 })
        );

        let oob = MeshData::new(
            vec![v0, v1, v2],
            vec![0, 1, 99],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        );
        assert_eq!(
            oob.validate(),
            Err(GeometryError::IndexOutOfBounds {
                index_position: 2,
                index: 99,
                vertex_count: 3,
            })
        );

        let degen = MeshData::new(
            vec![v0, v1, PbrVertex::new([2.0, 0.0, 0.0], [0.0, 0.0, 1.0])],
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        );
        assert_eq!(
            degen.validate(),
            Err(GeometryError::DegenerateTriangle { triangle_index: 0 })
        );

        let bad_mat = MeshData::new(
            vec![v0, v1, v2],
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default().with_roughness(f32::NAN)],
        );
        assert_eq!(
            bad_mat.validate(),
            Err(GeometryError::InvalidMaterial { material_index: 0 })
        );

        let ok = MeshData::new(
            vec![v0, v1, v2],
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![PbrMaterial::default()],
        );
        assert_eq!(ok.validate(), Ok(()));
    }

    #[test]
    fn mesh_data_sanitized_cleans_all_degeneracies_and_is_bit_identical_across_runs() {
        let build_dirty_mesh = || {
            let vertices = vec![
                PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                PbrVertex::new([2.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                PbrVertex::new([0.0, 2.0, 0.0], [0.0, 0.0, 1.0]),
                PbrVertex {
                    position: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
                    normal: [0.0, 0.0, 0.0],
                    tangent: [f32::NAN, 0.0, 0.0, f32::INFINITY],
                    uv0: [f32::NEG_INFINITY, -0.0],
                    color: [-1.0, f32::NAN, 2.0],
                    pad: f32::NAN,
                },
                PbrVertex::new([4.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ];
            let indices = vec![0, 1, 2, 0, 1, 99, 0, 1, 4, 0, 0, 1, 1, 2];
            let submeshes = vec![Submesh::new(0, 100, 5)];
            let materials = vec![
                PbrMaterial::default()
                    .with_roughness(f32::NAN)
                    .with_metallic(1.8)
                    .with_base_color([-0.5, 0.5, f32::INFINITY, -0.2])
                    .with_alpha_mode(AlphaMode::Mask {
                        cutoff: f32::INFINITY,
                    }),
            ];
            MeshData::new(vertices, indices, submeshes, materials)
        };

        let (mesh_a, report_a) = build_dirty_mesh().sanitized();
        let (mesh_b, report_b) = build_dirty_mesh().sanitized();

        assert_eq!(report_a, report_b);
        assert_eq!(report_a.removed_oob_triangles, 1);
        assert_eq!(report_a.removed_degenerate_triangles, 2);
        assert_eq!(report_a.dropped_trailing_indices, 2);
        assert_eq!(report_a.sanitized_materials, 1);
        assert_eq!(report_a.clamped_submeshes, 1);
        assert!(report_a.sanitized_vertices >= 1);

        assert_eq!(mesh_a.validate(), Ok(()));
        assert_eq!(mesh_a.indices, vec![0, 1, 2]);
        assert_eq!(mesh_a.submeshes[0].index_offset, 0);
        assert_eq!(mesh_a.submeshes[0].index_count, 3);
        assert_eq!(mesh_a.submeshes[0].material_index, 0);
        assert_eq!(
            mesh_a.submeshes[0].bounds,
            Some(Aabb::new([0.0, 0.0, 0.0], [2.0, 2.0, 0.0]))
        );

        assert_eq!(
            bytemuck::cast_slice::<PbrVertex, u8>(&mesh_a.vertices),
            bytemuck::cast_slice::<PbrVertex, u8>(&mesh_b.vertices)
        );
        assert_eq!(mesh_a.indices, mesh_b.indices);
        assert_eq!(mesh_a.materials, mesh_b.materials);
        assert_eq!(mesh_a.bounds, mesh_b.bounds);
    }

    #[test]
    fn simple_mesh_upload_handles_empty_degenerate_and_non_finite_inputs_deterministically() {
        let empty = SimpleMeshUpload::new(Vec::new(), Vec::new(), vec![0, 1, 2])
            .into_mesh_data()
            .expect("empty upload must not panic");
        assert!(empty.vertices.is_empty());
        assert!(empty.indices.is_empty());
        assert!(empty.bounds.is_none());

        let build_upload = || {
            SimpleMeshUpload::new(
                vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [f32::NAN, f32::INFINITY, 0.0],
                ],
                vec![
                    [0.0, 0.0, 1.0],
                    [f32::NAN, 0.0, 1.0],
                    [0.0, 0.0, 0.0],
                    [0.0, f32::NEG_INFINITY, 0.0],
                ],
                vec![0, 1, 2, 0, 1, 99, 0, 0, 1, 2],
            )
            .with_uvs(vec![
                [0.0, 0.0],
                [1.0, f32::NAN],
                [0.0, 1.0],
                [f32::INFINITY, -0.0],
            ])
            .with_material(
                PbrMaterial::default()
                    .with_roughness(-1.0)
                    .with_metallic(f32::NAN)
                    .with_base_color([1.0, f32::NAN, -0.2, 2.0]),
            )
        };

        let a = build_upload()
            .into_mesh_data()
            .expect("sanitized upload must succeed");
        let b = build_upload()
            .into_mesh_data()
            .expect("second run must succeed");

        assert_eq!(
            bytemuck::cast_slice::<PbrVertex, u8>(&a.vertices),
            bytemuck::cast_slice::<PbrVertex, u8>(&b.vertices)
        );
        assert_eq!(a.indices, vec![0, 1, 2]);
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.materials, b.materials);
        assert!(a.materials[0].is_valid());
        assert_eq!(a.validate(), Ok(()));
    }
}
