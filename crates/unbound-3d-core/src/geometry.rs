//! 几何预处理算法：缺失切线正交化生成与手性计算。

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
        }
    }
}

impl std::error::Error for GeometryError {}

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

#[inline]
fn normalize3(v: [f32; 3]) -> Option<[f32; 3]> {
    let len_sq = dot3(v, v);
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return None;
    }
    let inv = len_sq.sqrt().recip();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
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

/// 基于三角形 UV 梯度为网格顶点生成正交化切线与副切线手性 `w`。
///
/// 算法步骤：
/// 1. 遍历 `indices` 中每个有效三角形，依据边向量与 UV 差分求解局部切线 `T` 与副切线 `B` 并累加至三个顶点；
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
        if i0 >= count || i1 >= count || i2 >= count {
            continue;
        }

        let p0 = vertices[i0].position;
        let p1 = vertices[i1].position;
        let p2 = vertices[i2].position;
        let uv0 = vertices[i0].uv0;
        let uv1 = vertices[i1].uv0;
        let uv2 = vertices[i2].uv0;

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

        tan1[i0] = add3(tan1[i0], sdir);
        tan1[i1] = add3(tan1[i1], sdir);
        tan1[i2] = add3(tan1[i2], sdir);

        tan2[i0] = add3(tan2[i0], tdir);
        tan2[i1] = add3(tan2[i1], tdir);
        tan2[i2] = add3(tan2[i2], tdir);
    }

    for (idx, vertex) in vertices.iter_mut().enumerate() {
        let n = normalize3(vertex.normal).unwrap_or([0.0, 1.0, 0.0]);
        let t = tan1[idx];
        let ortho = sub3(t, scale3(n, dot3(n, t)));
        if let Some(unit_t) = normalize3(ortho) {
            let handedness = if dot3(cross3(n, unit_t), tan2[idx]) < 0.0 {
                -1.0
            } else {
                1.0
            };
            vertex.tangent = [unit_t[0], unit_t[1], unit_t[2], handedness];
        } else {
            vertex.tangent = fallback_tangent_for_normal(n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::generate_tangents;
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
}
