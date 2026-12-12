//! 64 字节对齐的 PBR 顶点布局与逐帧动画顶点热更新数据结构。

use bytemuck::{Pod, Zeroable};

use crate::geometry::GeometryError;

/// 标准 64 字节对齐 PBR 顶点（`#[repr(C)]`，可直接零拷贝上传至 Vulkan VBO）。
///
/// 字段布局（总长 64 字节，4 字节对齐）：
/// - `position`：偏移 `0..12`，模型或世界空间位置 `[x, y, z]`；
/// - `normal`：偏移 `12..24`，单位表面法线 `[nx, ny, nz]`；
/// - `tangent`：偏移 `24..40`，单位切线 `[tx, ty, tz]` 与副切线手性 `w`（`+1.0` 或 `-1.0`）；
/// - `uv0`：偏移 `40..48`，主纹理坐标 `[u, v]`；
/// - `color`：偏移 `48..60`，顶点色乘子 `[r, g, b]`；
/// - `pad`：偏移 `60..64`，对齐填充字，确保顶点步长严格为 64 字节。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PbrVertex {
    /// 顶点空间位置 `[x, y, z]`。
    pub position: [f32; 3],
    /// 顶点法线 `[nx, ny, nz]`。
    pub normal: [f32; 3],
    /// 顶点切线 `[tx, ty, tz, handedness]`，`w` 为 `+1.0` 或 `-1.0`。
    pub tangent: [f32; 4],
    /// 主 UV 纹理坐标 `[u, v]`。
    pub uv0: [f32; 2],
    /// 顶点 RGB 颜色乘子。
    pub color: [f32; 3],
    /// 64 字节步长对齐填充字。
    pub pad: f32,
}

const _: () = assert!(core::mem::size_of::<PbrVertex>() == 64);
const _: () = assert!(core::mem::align_of::<PbrVertex>() == 4);
const _: () = assert!(core::mem::offset_of!(PbrVertex, position) == 0);
const _: () = assert!(core::mem::offset_of!(PbrVertex, normal) == 12);
const _: () = assert!(core::mem::offset_of!(PbrVertex, tangent) == 24);
const _: () = assert!(core::mem::offset_of!(PbrVertex, uv0) == 40);
const _: () = assert!(core::mem::offset_of!(PbrVertex, color) == 48);
const _: () = assert!(core::mem::offset_of!(PbrVertex, pad) == 60);

impl Default for PbrVertex {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        }
    }
}

impl PbrVertex {
    /// 以给定位置和法线构造默认白色、零 UV、默认正交切线的顶点。
    #[must_use]
    pub const fn new(position: [f32; 3], normal: [f32; 3]) -> Self {
        Self {
            position,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        }
    }

    /// 设置切线向量与副切线手性分量 `w`。
    #[must_use]
    pub const fn with_tangent(mut self, tangent: [f32; 4]) -> Self {
        self.tangent = tangent;
        self
    }

    /// 设置主 UV 坐标。
    #[must_use]
    pub const fn with_uv0(mut self, uv0: [f32; 2]) -> Self {
        self.uv0 = uv0;
        self
    }

    /// 设置顶点 RGB 颜色乘子。
    #[must_use]
    pub const fn with_color(mut self, color: [f32; 3]) -> Self {
        self.color = color;
        self
    }
}

/// 面向 `vbo_ring` 的逐帧动画顶点热更新载荷（无需重建 IBO）。
#[derive(Debug, Clone, PartialEq)]
pub struct FrameVertexUpdate {
    /// 更新后的顶点位置数组。
    pub positions: Vec<[f32; 3]>,
    /// 可选的更新后法线数组（长度需与 `positions` 一致）。
    pub normals: Option<Vec<[f32; 3]>>,
    /// 可选的更新后切线数组（长度需与 `positions` 一致）。
    pub tangents: Option<Vec<[f32; 4]>>,
}

impl FrameVertexUpdate {
    /// 创建仅更新顶点位置的帧热更新载荷。
    #[must_use]
    pub const fn new(positions: Vec<[f32; 3]>) -> Self {
        Self {
            positions,
            normals: None,
            tangents: None,
        }
    }

    /// 附加逐帧法线更新数组。
    #[must_use]
    pub fn with_normals(mut self, normals: Vec<[f32; 3]>) -> Self {
        self.normals = Some(normals);
        self
    }

    /// 附加逐帧切线更新数组。
    #[must_use]
    pub fn with_tangents(mut self, tangents: Vec<[f32; 4]>) -> Self {
        self.tangents = Some(tangents);
        self
    }

    /// 返回本帧热更新携带的顶点数。
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// 将位置、可选法线与可选切线原地写入目标顶点切片。
    ///
    /// 若任意数组长度与 `vertices.len()` 不一致，则返回 [`GeometryError::VertexCountMismatch`]。
    pub fn apply_to_vertices(&self, vertices: &mut [PbrVertex]) -> Result<(), GeometryError> {
        let expected = vertices.len();
        if self.positions.len() != expected {
            return Err(GeometryError::VertexCountMismatch {
                expected,
                actual: self.positions.len(),
            });
        }
        if let Some(normals) = &self.normals
            && normals.len() != expected
        {
            return Err(GeometryError::VertexCountMismatch {
                expected,
                actual: normals.len(),
            });
        }
        if let Some(tangents) = &self.tangents
            && tangents.len() != expected
        {
            return Err(GeometryError::VertexCountMismatch {
                expected,
                actual: tangents.len(),
            });
        }

        for (idx, vertex) in vertices.iter_mut().enumerate() {
            vertex.position = self.positions[idx];
            if let Some(normals) = &self.normals {
                vertex.normal = normals[idx];
            }
            if let Some(tangents) = &self.tangents {
                vertex.tangent = tangents[idx];
            }
        }
        Ok(())
    }
}
