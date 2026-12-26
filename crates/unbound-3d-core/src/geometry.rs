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

/// 将三维向量安全归一化；零向量或非有限值时返回 `fallback`。
#[must_use]
pub fn safe_normalize(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 1e-10 {
        return fallback;
    }
    let inv = len_sq.sqrt().recip();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

/// 基于面法线计算与之正交的单位切线 `[tx, ty, tz, 1.0]`。
#[must_use]
pub fn compute_tangent(normal: [f32; 3]) -> [f32; 4] {
    let n = safe_normalize(normal, [0.0, 1.0, 0.0]);
    let ref_axis = if n[1].abs() > 0.92 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let raw = primitive_cross(ref_axis, n);
    let t = safe_normalize(raw, [1.0, 0.0, 0.0]);
    [t[0], t[1], t[2], 1.0]
}

/// 追加一个经绕 Y 轴 `yaw_rad` 旋转的硬法线立方体（24 顶点 / 36 索引）。
pub fn append_oriented_box(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    half_extents: [f32; 3],
    yaw_rad: f32,
    color: [f32; 3],
) {
    let (sin_y, cos_y) = sanitize_angle(yaw_rad).sin_cos();
    let hx = sanitize_min(half_extents[0], 0.01);
    let hy = sanitize_min(half_extents[1], 0.01);
    let hz = sanitize_min(half_extents[2], 0.01);

    let local_faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 1.0, 0.0],
            [[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-hx, -hy, hz],
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [hx, hy, -hz],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [-hx, hy, -hz],
            ],
        ),
    ];

    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (local_n, local_corners) in local_faces {
        let base = vertices.len() as u32;
        let normal = safe_normalize(rotate_y(local_n, sin_y, cos_y), [0.0, 1.0, 0.0]);
        let tangent = compute_tangent(normal);
        for (i, corner) in local_corners.iter().enumerate() {
            let r = rotate_y(*corner, sin_y, cos_y);
            let pos = [center[0] + r[0], center[1] + r[1], center[2] + r[2]];
            vertices.push(
                PbrVertex::new(pos, normal)
                    .with_tangent(tangent)
                    .with_uv0(uvs[i])
                    .with_color(color),
            );
        }
        push_quad_indices(indices, base);
    }
}

/// 追加一个沿任意方向向量 `direction` 对齐的四角棱柱。
pub fn append_aligned_prism(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    direction: [f32; 3],
    radius: f32,
    half_length: f32,
    color: [f32; 3],
) {
    let fwd = safe_normalize(direction, [0.0, 0.0, 1.0]);
    let up_ref = if fwd[1].abs() > 0.92 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let right = safe_normalize(primitive_cross(up_ref, fwd), [1.0, 0.0, 0.0]);
    let up = safe_normalize(primitive_cross(fwd, right), [0.0, 1.0, 0.0]);

    let r = sanitize_min(radius, 0.02);
    let hl = sanitize_min(half_length, 0.04);

    let to_world = |x: f32, y: f32, z: f32| -> [f32; 3] {
        [
            center[0] + right[0] * x + up[0] * y + fwd[0] * z,
            center[1] + right[1] * x + up[1] * y + fwd[1] * z,
            center[2] + right[2] * x + up[2] * y + fwd[2] * z,
        ]
    };

    let n_world = |x: f32, y: f32, z: f32| -> [f32; 3] {
        safe_normalize(
            [
                right[0] * x + up[0] * y + fwd[0] * z,
                right[1] * x + up[1] * y + fwd[1] * z,
                right[2] * x + up[2] * y + fwd[2] * z,
            ],
            fwd,
        )
    };

    let front = [
        to_world(-r, r, hl),
        to_world(r, r, hl),
        to_world(r, -r, hl),
        to_world(-r, -r, hl),
    ];
    let back = [
        to_world(-r, r, -hl),
        to_world(r, r, -hl),
        to_world(r, -r, -hl),
        to_world(-r, -r, -hl),
    ];

    push_face(
        vertices,
        indices,
        [front[0], front[3], front[2], front[1]],
        fwd,
        color,
    );
    push_face(
        vertices,
        indices,
        [back[1], back[2], back[3], back[0]],
        [-fwd[0], -fwd[1], -fwd[2]],
        color,
    );
    push_face(
        vertices,
        indices,
        [back[0], front[0], front[1], back[1]],
        n_world(0.0, 1.0, 0.0),
        color,
    );
    push_face(
        vertices,
        indices,
        [back[2], front[2], front[3], back[3]],
        n_world(0.0, -1.0, 0.0),
        color,
    );
    push_face(
        vertices,
        indices,
        [back[1], front[1], front[2], back[2]],
        n_world(1.0, 0.0, 0.0),
        color,
    );
    push_face(
        vertices,
        indices,
        [back[3], front[3], front[0], back[0]],
        n_world(-1.0, 0.0, 0.0),
        color,
    );
}

/// 追加一个悬浮晶体八面体。
pub fn append_octahedron(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    radius: f32,
    height_scale: f32,
    yaw_rad: f32,
    color: [f32; 3],
) {
    let r = sanitize_min(radius, 0.03);
    let h = r * sanitize_min(height_scale, 0.2);
    let (sin_y, cos_y) = sanitize_angle(yaw_rad).sin_cos();

    let offset = |p: [f32; 3]| -> [f32; 3] {
        let rot = rotate_y(p, sin_y, cos_y);
        [center[0] + rot[0], center[1] + rot[1], center[2] + rot[2]]
    };

    let top = offset([0.0, h, 0.0]);
    let bot = offset([0.0, -h, 0.0]);
    let ring = [
        offset([r, 0.0, 0.0]),
        offset([0.0, 0.0, r]),
        offset([-r, 0.0, 0.0]),
        offset([0.0, 0.0, -r]),
    ];

    for i in 0..4 {
        let next = (i + 1) % 4;
        push_tri(vertices, indices, top, ring[next], ring[i], color);
        push_tri(vertices, indices, bot, ring[i], ring[next], color);
    }
}

/// 追加一个底面朝下的四棱锥。
pub fn append_pyramid(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    base_center: [f32; 3],
    radius: f32,
    height: f32,
    yaw_rad: f32,
    color: [f32; 3],
) {
    let r = sanitize_min(radius, 0.03);
    let h = sanitize_min(height, 0.05);
    let (sin_y, cos_y) = sanitize_angle(yaw_rad).sin_cos();

    let offset = |p: [f32; 3]| -> [f32; 3] {
        let rot = rotate_y(p, sin_y, cos_y);
        [
            base_center[0] + rot[0],
            base_center[1] + rot[1],
            base_center[2] + rot[2],
        ]
    };

    let apex = offset([0.0, h, 0.0]);
    let corners = [
        offset([-r, 0.0, -r]),
        offset([r, 0.0, -r]),
        offset([r, 0.0, r]),
        offset([-r, 0.0, r]),
    ];

    for i in 0..4 {
        let next = (i + 1) % 4;
        push_tri(vertices, indices, apex, corners[i], corners[next], color);
    }
    push_face(
        vertices,
        indices,
        [corners[3], corners[2], corners[1], corners[0]],
        [0.0, -1.0, 0.0],
        color,
    );
}

/// 追加一个竖直低面数圆柱体（含顶底盖，最少 6 段）。
pub fn append_cylinder(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    base_center: [f32; 3],
    radius: f32,
    height: f32,
    segments: usize,
    color: [f32; 3],
) {
    let r = sanitize_min(radius, 0.03);
    let h = sanitize_min(height, 0.04);
    let segs = segments.max(6);
    let [cx, cy, cz] = base_center;
    let top_y = cy + h;

    let step = core::f32::consts::TAU / (segs as f32);
    for i in 0..segs {
        let a0 = (i as f32) * step;
        let a1 = ((i + 1) as f32) * step;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let mid_angle = a0 + step * 0.5;
        let (sm, cm) = mid_angle.sin_cos();

        let p00 = [cx + c0 * r, cy, cz + s0 * r];
        let p10 = [cx + c1 * r, cy, cz + s1 * r];
        let p11 = [cx + c1 * r, top_y, cz + s1 * r];
        let p01 = [cx + c0 * r, top_y, cz + s0 * r];
        let side_n = safe_normalize([cm, 0.0, sm], [1.0, 0.0, 0.0]);
        push_face(vertices, indices, [p00, p01, p11, p10], side_n, color);

        // 顶盖与底盖三角扇。
        push_tri(vertices, indices, [cx, top_y, cz], p11, p01, color);
        push_tri(vertices, indices, [cx, cy, cz], p00, p10, color);
    }
}

/// 追加一个水平面（XZ 平面）圆环带，法线严格朝向 `+Y`。
pub fn append_ring(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    inner_radius: f32,
    outer_radius: f32,
    segments: usize,
    color: [f32; 3],
) {
    let inner = inner_radius.max(0.0);
    let outer = sanitize_min(outer_radius, inner + 0.04);
    if !inner.is_finite() || outer <= inner + 1e-4 {
        return;
    }
    let segs = segments.max(8);
    let [cx, cy, cz] = center;
    let normal = [0.0, 1.0, 0.0];
    let tangent = [1.0, 0.0, 0.0, 1.0];
    let step = core::f32::consts::TAU / (segs as f32);

    for i in 0..segs {
        let a0 = (i as f32) * step;
        let a1 = ((i + 1) as f32) * step;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let u0 = (i as f32) / (segs as f32);
        let u1 = ((i + 1) as f32) / (segs as f32);

        let base = vertices.len() as u32;
        let corners = [
            ([cx + c0 * inner, cy, cz + s0 * inner], [u0, 0.0]),
            ([cx + c0 * outer, cy, cz + s0 * outer], [u0, 1.0]),
            ([cx + c1 * outer, cy, cz + s1 * outer], [u1, 1.0]),
            ([cx + c1 * inner, cy, cz + s1 * inner], [u1, 0.0]),
        ];
        for (pos, uv) in corners {
            vertices.push(
                PbrVertex::new(pos, normal)
                    .with_tangent(tangent)
                    .with_uv0(uv)
                    .with_color(color),
            );
        }
        push_quad_indices(indices, base);
    }
}

/// 追加一个水平面（XZ 平面）轴对齐矩形面片，法线朝向 `+Y`。
pub fn append_ground_quad(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    half_x: f32,
    half_z: f32,
    color: [f32; 3],
) {
    let hx = sanitize_min(half_x, 0.05);
    let hz = sanitize_min(half_z, 0.05);
    let base = vertices.len() as u32;
    let [cx, cy, cz] = center;
    let normal = [0.0, 1.0, 0.0];
    let tangent = [1.0, 0.0, 0.0, 1.0];
    let corners = [
        ([cx - hx, cy, cz - hz], [0.0, 0.0]),
        ([cx - hx, cy, cz + hz], [0.0, 1.0]),
        ([cx + hx, cy, cz + hz], [1.0, 1.0]),
        ([cx + hx, cy, cz - hz], [1.0, 0.0]),
    ];
    for (pos, uv) in corners {
        vertices.push(
            PbrVertex::new(pos, normal)
                .with_tangent(tangent)
                .with_uv0(uv)
                .with_color(color),
        );
    }
    push_quad_indices(indices, base);
}

fn push_face(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    corners: [[f32; 3]; 4],
    normal: [f32; 3],
    color: [f32; 3],
) {
    let n = safe_normalize(normal, [0.0, 1.0, 0.0]);
    let t = compute_tangent(n);
    let base = vertices.len() as u32;
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (i, pos) in corners.iter().enumerate() {
        vertices.push(
            PbrVertex::new(*pos, n)
                .with_tangent(t)
                .with_uv0(uvs[i])
                .with_color(color),
        );
    }
    push_quad_indices(indices, base);
}

fn push_tri(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    color: [f32; 3],
) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let normal = safe_normalize(primitive_cross(ab, ac), [0.0, 1.0, 0.0]);
    let tangent = compute_tangent(normal);
    let base = vertices.len() as u32;
    vertices.push(
        PbrVertex::new(a, normal)
            .with_tangent(tangent)
            .with_uv0([0.5, 1.0])
            .with_color(color),
    );
    vertices.push(
        PbrVertex::new(b, normal)
            .with_tangent(tangent)
            .with_uv0([0.0, 0.0])
            .with_color(color),
    );
    vertices.push(
        PbrVertex::new(c, normal)
            .with_tangent(tangent)
            .with_uv0([1.0, 0.0])
            .with_color(color),
    );
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

fn push_quad_indices(indices: &mut Vec<u32>, base: u32) {
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn primitive_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn rotate_y(p: [f32; 3], sin_y: f32, cos_y: f32) -> [f32; 3] {
    [
        p[0] * cos_y + p[2] * sin_y,
        p[1],
        -p[0] * sin_y + p[2] * cos_y,
    ]
}

fn sanitize_angle(angle: f32) -> f32 {
    if angle.is_finite() { angle } else { 0.0 }
}

fn sanitize_min(value: f32, min_val: f32) -> f32 {
    if value.is_finite() {
        value.max(min_val)
    } else {
        min_val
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
