//! 轴对齐包围盒（AABB）、多子网格描述、透明排序、网格校验清洗与 `SimpleMeshUpload` 单网格快路径。

use core::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::geometry::{GeometryError, canonicalize_f32, generate_tangents, is_degenerate_triangle};
use crate::material::{AlphaMode, PbrMaterial};
use crate::skinning::SkinVertex;
use crate::vertex::PbrVertex;

/// 三维轴对齐包围盒（Axis-Aligned Bounding Box）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    /// 最小角点 `[min_x, min_y, min_z]`。
    pub min: [f32; 3],
    /// 最大角点 `[max_x, max_y, max_z]`。
    pub max: [f32; 3],
}

impl Aabb {
    /// 以显式最小/最大角点构造包围盒。
    #[must_use]
    pub const fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    /// 从三维位置切片计算紧密包围盒；空切片或无有限坐标时返回 `None`。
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

    /// 从 [`PbrVertex`] 切片计算紧密包围盒；空切片或无有限顶点时返回 `None`。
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

    /// 仅针对 `indices` 引用的有效顶点计算紧密包围盒，自动跳过越界索引与非有限坐标。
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

    /// 返回包围盒中心点（采用防溢出中点公式，避免极大有限坐标相加溢出为 `Inf`）。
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

    /// 返回包围盒各轴全长 `[size_x, size_y, size_z]`（非有限角点分量回退为 `0.0`）。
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

    /// 返回包围盒外接球半径（采用缩放防溢出欧氏范数，避免大尺度坐标平方溢出为 `Inf`）。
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

    /// 合并两个包围盒并返回新的并集包围盒（单侧无效时忽略无效侧，防止非有限值污染）。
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

    /// 校验包围盒角点是否全部有限且满足 `min <= max`。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        (0..3).all(|axis| {
            self.min[axis].is_finite()
                && self.max[axis].is_finite()
                && self.min[axis] <= self.max[axis]
        })
    }
}

/// 网格确定性清洗报告，记录被修复或剔除的异常图元与属性计数。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MeshSanitizeReport {
    /// 被消毒（非有限值回落或法线/切线重正交化）的顶点数量。
    pub sanitized_vertices: usize,
    /// 因顶点索引越界而被剔除的三角形数量。
    pub removed_oob_triangles: usize,
    /// 因重复顶点索引或零面积而被剔除的退化三角形数量。
    pub removed_degenerate_triangles: usize,
    /// 因索引数量非 3 的倍数而被丢弃的尾部残余索引数。
    pub dropped_trailing_indices: usize,
    /// 参数被钳制或消毒的材质数量。
    pub sanitized_materials: usize,
    /// 索引区间或材质索引被修正的子网格数量。
    pub clamped_submeshes: usize,
}

/// 多子网格中的单个绘制切片描述符。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Submesh {
    /// 索引缓冲区中的起始索引偏移（`first_index`）。
    pub index_offset: u32,
    /// 本子网格绘制的索引数量（`index_count`）。
    pub index_count: u32,
    /// 指向 [`MeshData::materials`] 的材质索引。
    pub material_index: usize,
    /// 可选的子网格局部包围盒（用于透明子网格按相机距离排序）。
    pub bounds: Option<Aabb>,
}

impl Submesh {
    /// 构造指定索引区间与材质索引的子网格描述符。
    #[must_use]
    pub const fn new(index_offset: u32, index_count: u32, material_index: usize) -> Self {
        Self {
            index_offset,
            index_count,
            material_index,
            bounds: None,
        }
    }

    /// 为子网格绑定局部包围盒。
    #[must_use]
    pub const fn with_bounds(mut self, bounds: Option<Aabb>) -> Self {
        self.bounds = bounds;
        self
    }
}

/// 标准化后的多子网格 CPU 渲染数据。
#[derive(Debug, Clone, PartialEq)]
pub struct MeshData {
    /// 64 字节对齐的 PBR 顶点数组。
    pub vertices: Vec<PbrVertex>,
    /// 三角形索引数组。
    pub indices: Vec<u32>,
    /// 子网格切片列表。
    pub submeshes: Vec<Submesh>,
    /// 材质列表（由 [`Submesh::material_index`] 引用）。
    pub materials: Vec<PbrMaterial>,
    /// 整体网格包围盒。
    pub bounds: Option<Aabb>,
    /// 可选分离式蒙皮附加顶点流（Binding 1；未蒙皮静态网格保持 `None`，零额外显存分配）。
    pub skin_vertices: Option<Vec<SkinVertex>>,
}

impl MeshData {
    /// 由顶点、索引、子网格与材质构造标准化网格，并自动计算整体包围盒。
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

    /// 附加分离式蒙皮顶点流（长度须与 `vertices` 严格一致），启用 GPU 蒙皮渲染路径。
    #[must_use]
    pub fn with_skin_vertices(mut self, skin_vertices: Vec<SkinVertex>) -> Self {
        self.skin_vertices = Some(skin_vertices);
        self
    }

    /// 返回当前网格是否携带有效的分离式蒙皮顶点流。
    #[must_use]
    pub fn is_skinned(&self) -> bool {
        self.skin_vertices.as_ref().is_some_and(|v| !v.is_empty())
    }

    /// 零 panic 严格校验网格数据完整性：空顶点/索引、非有限顶点属性、越界索引、退化三角形、子网格越界与非法材质参数。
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

    /// 原地确定性清洗网格：消毒非有限顶点与材质、剔除越界及零面积三角形、修正子网格区间并重算包围盒。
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

    /// 消费自身并返回确定性清洗后的 [`MeshData`] 与 [`MeshSanitizeReport`]。
    #[must_use]
    pub fn sanitized(mut self) -> (Self, MeshSanitizeReport) {
        let report = self.sanitize_in_place();
        (self, report)
    }

    /// 返回是否存在任意 `AlphaMode::Blend` 透明子网格。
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

    /// 将子网格绘制顺序写入可复用的 `out` 缓冲，避免逐帧堆分配：`Opaque` → `Mask` → `Blend`（`Blend` 按距相机从远到近排序）。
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
                // 透明物体按从远到近（降序）排序，保证混合层级正确。
                return dist_b.total_cmp(&dist_a).then_with(|| a.cmp(&b));
            }

            a.cmp(&b)
        });
    }

    /// 计算子网格的绘制顺序索引列表：`Opaque` → `Mask` → `Blend`（`Blend` 按距相机从远到近排序）。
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

/// 单网格零材质快速上传路径（缺少切线与材质时自动补齐默认正交切线与默认 PBR 材质）。
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleMeshUpload {
    /// 顶点位置数组。
    pub positions: Vec<[f32; 3]>,
    /// 顶点法线数组（长度需与 `positions` 一致）。
    pub normals: Vec<[f32; 3]>,
    /// 三角形索引数组。
    pub indices: Vec<u32>,
    /// 可选的主 UV 数组。
    pub uvs: Option<Vec<[f32; 2]>>,
    /// 可选的顶点 RGB 颜色数组。
    pub colors: Option<Vec<[f32; 3]>>,
    /// 可选的外部切线数组；留空时由引擎自动生成单位正交切线。
    pub tangents: Option<Vec<[f32; 4]>>,
    /// 可选的材质覆盖；留空时使用 [`PbrMaterial::default`]。
    pub material: Option<PbrMaterial>,
}

impl SimpleMeshUpload {
    /// 以必填的位置、法线与索引创建单网格快路径载荷。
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

    /// 附加可选 UV 坐标数组。
    #[must_use]
    pub fn with_uvs(mut self, uvs: Vec<[f32; 2]>) -> Self {
        self.uvs = Some(uvs);
        self
    }

    /// 附加可选顶点 RGB 颜色数组。
    #[must_use]
    pub fn with_colors(mut self, colors: Vec<[f32; 3]>) -> Self {
        self.colors = Some(colors);
        self
    }

    /// 附加可选预计算切线数组。
    #[must_use]
    pub fn with_tangents(mut self, tangents: Vec<[f32; 4]>) -> Self {
        self.tangents = Some(tangents);
        self
    }

    /// 覆盖默认 PBR 材质。
    #[must_use]
    pub const fn with_material(mut self, material: PbrMaterial) -> Self {
        self.material = Some(material);
        self
    }

    /// 校验属性长度、确定性清洗退化三角形与非有限属性、自动补齐缺失切线与默认材质，转换为 [`MeshData`]。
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
                // 含 NaN / ±Inf 的脏顶点。
                PbrVertex {
                    position: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
                    normal: [0.0, 0.0, 0.0],
                    tangent: [f32::NAN, 0.0, 0.0, f32::INFINITY],
                    uv0: [f32::NEG_INFINITY, -0.0],
                    color: [-1.0, f32::NAN, 2.0],
                    pad: f32::NAN,
                },
                // 共线点（与 0, 1 共线形成零面积三角形）。
                PbrVertex::new([4.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ];
            // 三角形 0 有效；三角形 1 越界；三角形 2 零面积共线；三角形 3 重复索引；尾部残余 2 个索引。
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

        // 双跑逐比特确定性断言。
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
        // 空顶点零 panic。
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
