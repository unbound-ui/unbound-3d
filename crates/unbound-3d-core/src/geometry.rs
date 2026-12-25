//! 几何预处理算法：缺失切线正交化生成、退化三角形判定与手性计算。

use core::fmt;

use crate::vertex::PbrVertex;

/// 几何数据校验与更新错误。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryError {
    /// 输入属性数组长度与顶点数量不一致。
    VertexCountMismatch {
        /// 期望顶点数。
        expected: usize,
        /// 实际传入长度。
        actual: usize,
    },
    /// 网格顶点数组为空。
    EmptyVertices,
    /// 网格索引数组为空。
    EmptyIndices,
    /// 索引数量不是三角形图元步长（3）的整数倍。
    InvalidIndexCount {
        /// 实际索引数量。
        count: usize,
    },
    /// 顶点索引越界，超出顶点数组有效范围。
    IndexOutOfBounds {
        /// 索引在索引数组中的位置。
        index_position: usize,
        /// 越界的顶点索引值。
        index: u32,
        /// 当前顶点总数。
        vertex_count: usize,
    },
    /// 顶点包含非有限浮点分量（`NaN` 或 `±Inf`）。
    NonFiniteVertex {
        /// 异常顶点的索引位置。
        vertex_index: usize,
    },
    /// 三角形退化（存在重复顶点索引或面积为零）。
    DegenerateTriangle {
        /// 退化三角形序号（`index_offset / 3`）。
        triangle_index: usize,
    },
    /// 子网格索引区间溢出或超出索引缓冲长度。
    SubmeshRangeOutOfBounds {
        /// 异常子网格序号。
        submesh_index: usize,
        /// 子网格起始索引偏移。
        offset: u32,
        /// 子网格索引数量。
        count: u32,
        /// 索引缓冲总长度。
        index_len: usize,
    },
    /// 材质参数包含非有限值或超出物理合法区间。
    InvalidMaterial {
        /// 异常材质序号。
        material_index: usize,
    },
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VertexCountMismatch { expected, actual } => {
                write!(
                    f,
                    "vertex count mismatch: expected {expected}, got {actual}"
                )
            }
            Self::EmptyVertices => write!(f, "mesh vertices must not be empty"),
            Self::EmptyIndices => write!(f, "mesh indices must not be empty"),
            Self::InvalidIndexCount { count } => {
                write!(
                    f,
                    "mesh index count {count} is not a multiple of 3 for triangle list"
                )
            }
            Self::IndexOutOfBounds {
                index_position,
                index,
                vertex_count,
            } => {
                write!(
                    f,
                    "mesh index[{index_position}] = {index} out of bounds for {vertex_count} vertices"
                )
            }
            Self::NonFiniteVertex { vertex_index } => {
                write!(f, "mesh vertex[{vertex_index}] contains non-finite values")
            }
            Self::DegenerateTriangle { triangle_index } => {
                write!(f, "mesh triangle[{triangle_index}] is degenerate")
            }
            Self::SubmeshRangeOutOfBounds {
                submesh_index,
                offset,
                count,
                index_len,
            } => {
                write!(
                    f,
                    "submesh[{submesh_index}] index range {offset}+{count} exceeds index buffer length {index_len}"
                )
            }
            Self::InvalidMaterial { material_index } => {
                write!(
                    f,
                    "mesh material[{material_index}] contains invalid or non-finite parameters"
                )
            }
        }
    }
}

impl std::error::Error for GeometryError {}

#[inline]
pub(crate) fn canonicalize_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// 缩放防溢出三维向量归一化；遇到非有限或零长度向量时返回 `None`。
#[inline]
pub(crate) fn normalize3(v: [f32; 3]) -> Option<[f32; 3]> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return None;
    }
    let max_c = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if !max_c.is_finite() || max_c <= 1e-12 {
        return None;
    }
    let sx = v[0] / max_c;
    let sy = v[1] / max_c;
    let sz = v[2] / max_c;
    let len_sq = sx * sx + sy * sy + sz * sz;
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return None;
    }
    let inv = len_sq.sqrt().recip();
    let out = [
        canonicalize_f32(sx * inv),
        canonicalize_f32(sy * inv),
        canonicalize_f32(sz * inv),
    ];
    out.iter().all(|c| c.is_finite()).then_some(out)
}

/// 判断给定三顶点构成的三角形是否退化（包含非有限坐标、重合顶点或零面积/共线）。
///
/// 采用半差与最大边长缩放策略，避免大尺度有限坐标相减或叉乘平方溢出为 `Inf`。
#[must_use]
pub fn is_degenerate_triangle(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> bool {
    if !p0.iter().all(|c| c.is_finite())
        || !p1.iter().all(|c| c.is_finite())
        || !p2.iter().all(|c| c.is_finite())
    {
        return true;
    }

    let e1 = [
        0.5 * p1[0] - 0.5 * p0[0],
        0.5 * p1[1] - 0.5 * p0[1],
        0.5 * p1[2] - 0.5 * p0[2],
    ];
    let e2 = [
        0.5 * p2[0] - 0.5 * p0[0],
        0.5 * p2[1] - 0.5 * p0[1],
        0.5 * p2[2] - 0.5 * p0[2],
    ];
    let max_e = e1[0]
        .abs()
        .max(e1[1].abs())
        .max(e1[2].abs())
        .max(e2[0].abs())
        .max(e2[1].abs())
        .max(e2[2].abs());
    if !max_e.is_finite() || max_e <= 1e-12 {
        return true;
    }

    let se1 = [e1[0] / max_e, e1[1] / max_e, e1[2] / max_e];
    let se2 = [e2[0] / max_e, e2[1] / max_e, e2[2] / max_e];
    let area_vec = cross3(se1, se2);
    let area_sq = dot3(area_vec, area_vec);
    !area_sq.is_finite() || area_sq <= 1e-12
}

/// 为任意法线构造确定性的单位正交回落切线（`w = +1.0`），用于退化或缺失 UV 场景。
#[must_use]
pub fn fallback_tangent_for_normal(normal: [f32; 3]) -> [f32; 4] {
    let n = normalize3(normal).unwrap_or([0.0, 1.0, 0.0]);
    let helper = if n[1].abs() < 0.999 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t = normalize3(cross3(helper, n)).unwrap_or([1.0, 0.0, 0.0]);
    [t[0], t[1], t[2], 1.0]
}

/// 对外部传入的切线执行非有限值消毒、Gram-Schmidt 正交化与手性 `w ∈ {-1.0, +1.0}` 规范化。
#[must_use]
pub(crate) fn sanitize_tangent_for_normal(tangent: [f32; 4], normal: [f32; 3]) -> [f32; 4] {
    let n = normalize3(normal).unwrap_or([0.0, 1.0, 0.0]);
    let handedness = if tangent[3].is_finite() && tangent[3] < 0.0 {
        -1.0
    } else {
        1.0
    };
    if let Some(unit_raw) = normalize3([tangent[0], tangent[1], tangent[2]]) {
        let ortho = sub3(unit_raw, scale3(n, dot3(n, unit_raw)));
        if let Some(unit_t) = normalize3(ortho) {
            return [unit_t[0], unit_t[1], unit_t[2], handedness];
        }
    }
    let fb = fallback_tangent_for_normal(n);
    [fb[0], fb[1], fb[2], handedness]
}

/// 基于三角形 UV 梯度为网格顶点生成正交化切线与副切线手性 `w`。
///
/// 算法步骤：
/// 1. 遍历 `indices` 中每个有效非退化三角形，依据边向量与 UV 差分求解局部切线 `T` 与副切线 `B` 并累加至三个顶点；
/// 2. 对每个顶点执行 Gram-Schmidt 正交化 `normalize(T - N * dot(N, T))`；
/// 3. 按 `dot(cross(N, T), B) < 0` 编码副切线手性 `w = -1.0`（否则 `+1.0`）；
/// 4. 若 UV 退化或切线累加向量近零，自动回落至 [`fallback_tangent_for_normal`]，确保切线始终为单位正交向量。
pub fn generate_tangents(vertices: &mut [PbrVertex], indices: &[u32]) {
    let count = vertices.len();
    if count == 0 {
        return;
    }

    let mut tan1 = vec![[0.0_f32; 3]; count];
    let mut tan2 = vec![[0.0_f32; 3]; count];

    for tri in indices.as_chunks::<3>().0 {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= count || i1 >= count || i2 >= count || i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }

        let p0 = vertices[i0].position;
        let p1 = vertices[i1].position;
        let p2 = vertices[i2].position;
        if is_degenerate_triangle(p0, p1, p2) {
            continue;
        }

        let uv0 = vertices[i0].uv0;
        let uv1 = vertices[i1].uv0;
        let uv2 = vertices[i2].uv0;
        if !uv0[0].is_finite()
            || !uv0[1].is_finite()
            || !uv1[0].is_finite()
            || !uv1[1].is_finite()
            || !uv2[0].is_finite()
            || !uv2[1].is_finite()
        {
            continue;
        }

        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];

        let det = du1 * dv2 - du2 * dv1;
        if !det.is_finite() || det.abs() <= 1e-12 {
            continue;
        }
        let inv_det = det.recip();

        let sdir = scale3(sub3(scale3(e1, dv2), scale3(e2, dv1)), inv_det);
        let tdir = scale3(sub3(scale3(e2, du1), scale3(e1, du2)), inv_det);

        // 跳过产生非有限切线/副切线的退化或极端三角形，避免污染共享顶点的累加器。
        if !sdir.iter().all(|v| v.is_finite()) || !tdir.iter().all(|v| v.is_finite()) {
            continue;
        }

        for idx in [i0, i1, i2] {
            let next1 = add3(tan1[idx], sdir);
            let next2 = add3(tan2[idx], tdir);
            if next1.iter().all(|v| v.is_finite()) && next2.iter().all(|v| v.is_finite()) {
                tan1[idx] = next1;
                tan2[idx] = next2;
            }
        }
    }

    for (idx, vertex) in vertices.iter_mut().enumerate() {
        let n = normalize3(vertex.normal).unwrap_or([0.0, 1.0, 0.0]);
        if let Some(unit_t_raw) = normalize3(tan1[idx]) {
            let ortho = sub3(unit_t_raw, scale3(n, dot3(n, unit_t_raw)));
            if let Some(unit_t) = normalize3(ortho) {
                let handedness = if dot3(cross3(n, unit_t), tan2[idx]) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                vertex.tangent = [unit_t[0], unit_t[1], unit_t[2], handedness];
                continue;
            }
        }
        vertex.tangent = fallback_tangent_for_normal(n);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        fallback_tangent_for_normal, generate_tangents, is_degenerate_triangle,
        sanitize_tangent_for_normal,
    };
    use crate::vertex::PbrVertex;

    #[test]
    fn generate_tangents_isolates_non_finite_and_overflow_triangles() {
        let mut vertices = vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([0.0, 0.0]),
            PbrVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([1.0, 0.0]),
            PbrVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([0.0, 1.0]),
            PbrVertex::new([f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([0.5, 0.5]),
            PbrVertex::new([1e38, 0.0, 0.0], [0.0, 0.0, 1.0]).with_uv0([1e-6, 0.0]),
        ];
        // 三角形 0 有效；三角形 1 含 NaN 顶点并与顶点 0/1 共享；三角形 2 会触发 inv_det 溢出。
        let indices = [0, 1, 2, 0, 1, 3, 0, 2, 4];

        generate_tangents(&mut vertices, &indices);

        for (idx, v) in vertices.iter().enumerate() {
            assert!(
                v.tangent.iter().all(|c| c.is_finite()),
                "vertex {idx} tangent must remain finite: {:?}",
                v.tangent
            );
            let len = (v.tangent[0].powi(2) + v.tangent[1].powi(2) + v.tangent[2].powi(2)).sqrt();
            assert!(
                (len - 1.0).abs() < 1e-4,
                "vertex {idx} tangent must be unit length, got {len}"
            );
            assert!(
                (v.tangent[3].abs() - 1.0).abs() < 1e-6,
                "vertex {idx} handedness must be +/-1, got {}",
                v.tangent[3]
            );
        }
    }

    #[test]
    fn is_degenerate_triangle_detects_zero_area_collinear_and_non_finite() {
        // 合法单位直角三角形。
        assert!(!is_degenerate_triangle(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ));
        // 大尺度合法三角形（防溢出缩放验证）。
        assert!(!is_degenerate_triangle(
            [-1.0e20, 0.0, 0.0],
            [1.0e20, 0.0, 0.0],
            [0.0, 1.0e20, 0.0],
        ));
        // 重合顶点。
        assert!(is_degenerate_triangle(
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ));
        // 共线零面积三角形。
        assert!(is_degenerate_triangle(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ));
        // 含 NaN 与 ±Inf 顶点位置。
        assert!(is_degenerate_triangle(
            [f32::NAN, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ));
        assert!(is_degenerate_triangle(
            [0.0, f32::INFINITY, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ));
        assert!(is_degenerate_triangle(
            [0.0, 0.0, f32::NEG_INFINITY],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ));
    }

    #[test]
    fn generate_tangents_handles_empty_oob_zero_area_and_non_finite_uvs_deterministically() {
        let mut empty: Vec<PbrVertex> = Vec::new();
        generate_tangents(&mut empty, &[0, 1, 2, 99]);
        assert!(empty.is_empty());

        let build_input = || {
            vec![
                PbrVertex::new([0.0, 0.0, 0.0], [f32::NAN, 0.0, 1.0]).with_uv0([f32::NAN, 0.0]),
                PbrVertex::new([1.0, 0.0, 0.0], [0.0, f32::INFINITY, 0.0])
                    .with_uv0([1.0, f32::NEG_INFINITY]),
                PbrVertex::new([2.0, 0.0, 0.0], [0.0, 0.0, 0.0]).with_uv0([0.0, 1.0]),
            ]
        };
        // 包含共线零面积三角形、重复索引三角形、越界索引三角形与尾部残余索引。
        let indices = [0, 1, 2, 0, 0, 1, 0, 1, 99, 1, 2];

        let mut run_a = build_input();
        let mut run_b = build_input();
        generate_tangents(&mut run_a, &indices);
        generate_tangents(&mut run_b, &indices);

        assert_eq!(
            bytemuck::cast_slice::<PbrVertex, u8>(&run_a),
            bytemuck::cast_slice::<PbrVertex, u8>(&run_b)
        );
        for v in &run_a {
            assert!(v.tangent.iter().all(|c| c.is_finite()));
            let len = (v.tangent[0].powi(2) + v.tangent[1].powi(2) + v.tangent[2].powi(2)).sqrt();
            assert!((len - 1.0).abs() < 1e-5);
            assert_eq!(v.tangent[3].abs(), 1.0);
        }
    }

    #[test]
    fn sanitize_tangent_and_fallback_handle_collinear_and_non_finite_inputs() {
        let t_nan = sanitize_tangent_for_normal(
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
            [0.0, 1.0, 0.0],
        );
        assert_eq!(t_nan, fallback_tangent_for_normal([0.0, 1.0, 0.0]));

        // 与法线共线的切线必须回退至正交切线，并保留负手性符号。
        let t_collinear = sanitize_tangent_for_normal([0.0, 5.0, 0.0, -0.25], [0.0, 1.0, 0.0]);
        assert!(t_collinear.iter().all(|c| c.is_finite()));
        assert_eq!(t_collinear[3], -1.0);
        let dot = t_collinear[1];
        assert!(dot.abs() < 1e-5);
    }
}
