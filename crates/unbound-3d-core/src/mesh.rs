//! 轴对齐包围盒（AABB）、多子网格描述、透明排序与 `SimpleMeshUpload` 单网格快路径。

use core::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::geometry::{GeometryError, generate_tangents};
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
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
        }

        found.then_some(Self { min, max })
    }

    /// 从 [`PbrVertex`] 切片计算紧密包围盒；空切片时返回 `None`。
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
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
        }

        found.then_some(Self { min, max })
    }

    /// 返回包围盒中心点（采用防溢出中点公式，避免极大有限坐标相加溢出为 `Inf`）。
    #[must_use]
    pub fn center(&self) -> [f32; 3] {
        let mid = |lo: f32, hi: f32| {
            if lo.is_finite() && hi.is_finite() {
                0.5 * lo + 0.5 * hi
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
                if diff.is_finite() { diff.max(0.0) } else { 0.0 }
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
        max_c * (sx * sx + sy * sy + sz * sz).sqrt()
    }

    /// 合并两个包围盒并返回新的并集包围盒。
    #[must_use]
    pub fn union(&self, other: Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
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

    /// 校验属性长度、自动补齐缺失切线与默认材质，转换为可直接送入渲染管的 [`MeshData`]。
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
            vertices.push(vertex);
        }

        if self.tangents.is_none() {
            generate_tangents(&mut vertices, &self.indices);
        }

        let bounds = Aabb::from_vertices(&vertices);
        let index_count = u32::try_from(self.indices.len()).unwrap_or(u32::MAX);
        let submesh = Submesh::new(0, index_count, 0).with_bounds(bounds);
        let material = self.material.unwrap_or_default();

        Ok(MeshData {
            vertices,
            indices: self.indices,
            submeshes: vec![submesh],
            materials: vec![material],
            bounds,
            skin_vertices: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Aabb;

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
}
