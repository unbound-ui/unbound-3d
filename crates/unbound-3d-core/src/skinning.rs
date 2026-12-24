//! GPU 蒙皮核心数据结构与三态包围盒剔除契约（零 Vulkan 依赖，100% 纯 CPU 确定性）。
//!
//! - [`SkinVertex`]：分离蒙皮附加顶点流（Binding 1：`JOINTS_0: [u16; 4]` + `WEIGHTS_0: [f32; 4]`，严格 24 字节）；
//! - [`Mat3x4`]：48 字节 3x4 行主序仿射骨骼矩阵（`#[repr(C, align(16))]`，严格满足 Vulkan SSBO `std430` 对齐规范）；
//! - [`BoundsMode`]：三态包围盒剔除契约（`ConservativeStatic` / `PerJointUnion` / `Disabled`），防止骨骼大幅变形触发误剔除。

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::math::{Mat4, Vec3, transform_aabb};
use crate::mesh::Aabb;

/// 分离式蒙皮附加顶点流元素（绑定至 Vulkan Binding 1，与 64B [`crate::PbrVertex`] 彻底拆分）。
///
/// 内存布局（总长 24 字节，4 字节对齐）：
/// - `joints`：偏移 `0..8`，最多 4 根骨骼的局部关节索引（对应 glTF `JOINTS_0`）；
/// - `weights`：偏移 `8..24`，对应 4 根骨骼的蒙皮权重（对应 glTF `WEIGHTS_0`）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SkinVertex {
    /// 影响当前顶点的 4 根骨骼局部索引（`JOINTS_0`）。
    pub joints: [u16; 4],
    /// 对应 4 根骨骼的线性混合蒙皮权重（`WEIGHTS_0`）。
    pub weights: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<SkinVertex>() == 24);
const _: () = assert!(core::mem::align_of::<SkinVertex>() == 4);
const _: () = assert!(core::mem::offset_of!(SkinVertex, joints) == 0);
const _: () = assert!(core::mem::offset_of!(SkinVertex, weights) == 8);

impl Default for SkinVertex {
    fn default() -> Self {
        Self {
            joints: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

impl SkinVertex {
    /// 以给定骨骼索引和权重构造蒙皮附加顶点。
    #[inline]
    #[must_use]
    pub const fn new(joints: [u16; 4], weights: [f32; 4]) -> Self {
        Self { joints, weights }
    }

    /// 构造受单根骨骼 100% 影响的刚性蒙皮顶点。
    #[inline]
    #[must_use]
    pub const fn rigid(joint: u16) -> Self {
        Self {
            joints: [joint, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// 消毒非有限/负权重并归一化使四分量权重总和严格为 `1.0`；全零退化时回退至 `[1.0, 0.0, 0.0, 0.0]`。
    #[must_use]
    pub fn normalized(self) -> Self {
        let mut w = [0.0_f32; 4];
        let mut sum = 0.0_f32;
        for i in 0..4 {
            let v = self.weights[i];
            if v.is_finite() && v > 0.0 {
                w[i] = v;
                sum += v;
            }
        }
        if sum > 1e-6 {
            let inv = 1.0 / sum;
            for item in &mut w {
                *item *= inv;
            }
        } else {
            w = [1.0, 0.0, 0.0, 0.0];
        }
        Self {
            joints: self.joints,
            weights: w,
        }
    }
}

/// 48 字节紧凑仿射蒙皮矩阵（3x4 行主序，`#[repr(C, align(16))]`），严格满足 Vulkan SSBO `std430` 对齐规范。
///
/// 相比 64 字节 `Mat4` 省略恒为 `[0, 0, 0, 1]` 的第四行，节省 25% 显存与带宽。
/// 内存布局：
/// - `row0`：偏移 `0..16`，仿射矩阵第 0 行 `[m00, m01, m02, tx]`；
/// - `row1`：偏移 `16..32`，仿射矩阵第 1 行 `[m10, m11, m12, ty]`；
/// - `row2`：偏移 `32..48`，仿射矩阵第 2 行 `[m20, m21, m22, tz]`。
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct Mat3x4 {
    /// 仿射矩阵第 0 行（`[m00, m01, m02, tx]`）。
    pub row0: [f32; 4],
    /// 仿射矩阵第 1 行（`[m10, m11, m12, ty]`）。
    pub row1: [f32; 4],
    /// 仿射矩阵第 2 行（`[m20, m21, m22, tz]`）。
    pub row2: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<Mat3x4>() == 48);
const _: () = assert!(core::mem::align_of::<Mat3x4>() == 16);
const _: () = assert!(core::mem::offset_of!(Mat3x4, row0) == 0);
const _: () = assert!(core::mem::offset_of!(Mat3x4, row1) == 16);
const _: () = assert!(core::mem::offset_of!(Mat3x4, row2) == 32);

impl Default for Mat3x4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<Mat4> for Mat3x4 {
    #[inline]
    fn from(matrix: Mat4) -> Self {
        Self::from_mat4(matrix)
    }
}

impl Mat3x4 {
    /// 单位仿射矩阵。
    pub const IDENTITY: Self = Self {
        row0: [1.0, 0.0, 0.0, 0.0],
        row1: [0.0, 1.0, 0.0, 0.0],
        row2: [0.0, 0.0, 1.0, 0.0],
    };

    /// 直接以三行行主序数组构造仿射矩阵。
    #[inline]
    #[must_use]
    pub const fn from_rows(row0: [f32; 4], row1: [f32; 4], row2: [f32; 4]) -> Self {
        Self { row0, row1, row2 }
    }

    /// 从列主序 `glam::Mat4` 压缩提取前三行，生成 48 字节仿射矩阵。
    #[inline]
    #[must_use]
    pub fn from_mat4(matrix: Mat4) -> Self {
        Self::from_cols_array_2d(&matrix.to_cols_array_2d())
    }

    /// 从列主序二维数组 `[[f32; 4]; 4]` 提取前三行生成 48 字节仿射矩阵。
    #[inline]
    #[must_use]
    pub const fn from_cols_array_2d(cols: &[[f32; 4]; 4]) -> Self {
        Self {
            row0: [cols[0][0], cols[1][0], cols[2][0], cols[3][0]],
            row1: [cols[0][1], cols[1][1], cols[2][1], cols[3][1]],
            row2: [cols[0][2], cols[1][2], cols[2][2], cols[3][2]],
        }
    }

    /// 还原为列主序 `glam::Mat4`（第四行固定为 `[0, 0, 0, 1]`）。
    #[inline]
    #[must_use]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_cols_array_2d(&[
            [self.row0[0], self.row1[0], self.row2[0], 0.0],
            [self.row0[1], self.row1[1], self.row2[1], 0.0],
            [self.row0[2], self.row1[2], self.row2[2], 0.0],
            [self.row0[3], self.row1[3], self.row2[3], 1.0],
        ])
    }

    /// 判断全部 12 个标量是否均为有限浮点值。
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.row0.iter().all(|v| v.is_finite())
            && self.row1.iter().all(|v| v.is_finite())
            && self.row2.iter().all(|v| v.is_finite())
    }

    /// 消毒矩阵：包含任意 `NaN`/`Inf` 时安全回退至 [`Self::IDENTITY`]。
    #[inline]
    #[must_use]
    pub fn sanitized(self) -> Self {
        if self.is_finite() {
            self
        } else {
            Self::IDENTITY
        }
    }

    /// 对 3D 点应用仿射变换（含平移）。
    #[inline]
    #[must_use]
    pub fn transform_point3(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.row0[0] * p.x + self.row0[1] * p.y + self.row0[2] * p.z + self.row0[3],
            self.row1[0] * p.x + self.row1[1] * p.y + self.row1[2] * p.z + self.row1[3],
            self.row2[0] * p.x + self.row2[1] * p.y + self.row2[2] * p.z + self.row2[3],
        )
    }

    /// 对 3D 方向向量（如切线）应用线性 3x3 变换（不含平移）。
    #[inline]
    #[must_use]
    pub fn transform_vector3(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.row0[0] * v.x + self.row0[1] * v.y + self.row0[2] * v.z,
            self.row1[0] * v.x + self.row1[1] * v.y + self.row1[2] * v.z,
            self.row2[0] * v.x + self.row2[1] * v.y + self.row2[2] * v.z,
        )
    }

    /// 使用 3x3 伴随矩阵（逆转置缩放等价形式）变换表面法线，确保非均匀缩放与镜像下法线方向正确。
    #[must_use]
    pub fn transform_normal3(self, n: Vec3) -> Vec3 {
        let c0 = Vec3::new(self.row0[0], self.row1[0], self.row2[0]);
        let c1 = Vec3::new(self.row0[1], self.row1[1], self.row2[1]);
        let c2 = Vec3::new(self.row0[2], self.row1[2], self.row2[2]);
        let n0 = c1.cross(c2);
        let n1 = c2.cross(c0);
        let n2 = c0.cross(c1);
        let det_sign = if c0.dot(n0) < 0.0 { -1.0 } else { 1.0 };
        let out = (n0 * n.x + n1 * n.y + n2 * n.z) * det_sign;
        let len = out.length();
        if len > 1e-6 && len.is_finite() {
            out / len
        } else {
            Vec3::Y
        }
    }
}

/// 渲染对象包围盒剔除模式（三态契约），用于防止蒙皮骨骼大幅位移时触发视锥或阴影误剔除。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BoundsMode {
    /// 默认高性能模式：在网格局部静态 AABB 基础上按 `padding` 保守扩展后变换至世界空间。
    ConservativeStatic {
        /// 局部空间三轴对称扩展边距（米；负值或非有限值将被消毒为 `0.0`）。
        padding: f32,
    },
    /// 动态精确模式：使用按骨骼世界变换实时求并集得到的世界空间 AABB（适合大跨度变形角色）。
    ///
    /// 若 `world_bounds` 为 `None` 或无效，则回退至网格局部 AABB 的常规世界变换。
    PerJointUnion {
        /// 本帧按骨骼变换实时求得的并集世界空间包围盒（可由 [`compute_per_joint_union_aabb`] 计算）。
        world_bounds: Option<Aabb>,
    },
    /// 禁用视锥与阴影剔除（逃生舱：始终视为可见，适合全屏或特殊蒙皮件）。
    Disabled,
}

impl Default for BoundsMode {
    fn default() -> Self {
        Self::ConservativeStatic { padding: 0.0 }
    }
}

impl BoundsMode {
    /// 构造带局部空间保守扩展边距的静态包围盒模式。
    #[inline]
    #[must_use]
    pub const fn conservative_static(padding: f32) -> Self {
        Self::ConservativeStatic { padding }
    }

    /// 构造指定骨骼实时并集世界包围盒的精确模式。
    #[inline]
    #[must_use]
    pub const fn per_joint_union(world_bounds: Aabb) -> Self {
        Self::PerJointUnion {
            world_bounds: Some(world_bounds),
        }
    }

    /// 构造禁用视锥与阴影剔除的逃生舱模式。
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::Disabled
    }
}

/// 在三轴上按非负 `padding` 对称扩展给定 [`Aabb`]；非有限或负 `padding` 视为 `0.0`。
#[must_use]
pub fn expand_aabb(aabb: Aabb, padding: f32) -> Aabb {
    if !aabb.is_valid() {
        return aabb;
    }
    let pad = if padding.is_finite() && padding > 0.0 {
        padding
    } else {
        0.0
    };
    Aabb::new(
        [aabb.min[0] - pad, aabb.min[1] - pad, aabb.min[2] - pad],
        [aabb.max[0] + pad, aabb.max[1] + pad, aabb.max[2] + pad],
    )
}

/// 计算 `BoundsMode::ConservativeStatic` 对应的世界空间包围盒。
#[must_use]
pub fn compute_conservative_aabb(local_aabb: Aabb, padding: f32, model: Mat4) -> Option<Aabb> {
    if !local_aabb.is_valid() {
        return None;
    }
    let expanded = expand_aabb(local_aabb, padding);
    let world = transform_aabb(expanded, model);
    world.is_valid().then_some(world)
}

/// 按骨骼蒙皮矩阵与各骨骼局部 AABB 实时求并集，计算 `BoundsMode::PerJointUnion` 所需世界空间 AABB。
///
/// 对每根同时存在于 `joint_matrices` 与 `joint_local_bounds` 的有效骨骼 `i`，
/// 计算 `world_joint = model * joint_matrices[i].to_mat4()`，将 `joint_local_bounds[i]` 变换至世界空间后求并集。
#[must_use]
pub fn compute_per_joint_union_aabb(
    joint_matrices: &[Mat3x4],
    joint_local_bounds: &[Aabb],
    model: Mat4,
) -> Option<Aabb> {
    let count = joint_matrices.len().min(joint_local_bounds.len());
    let mut acc: Option<Aabb> = None;
    for i in 0..count {
        let local = joint_local_bounds[i];
        if !local.is_valid() {
            continue;
        }
        let joint = joint_matrices[i].sanitized();
        let combined = model * joint.to_mat4();
        let transformed = transform_aabb(local, combined);
        if !transformed.is_valid() {
            continue;
        }
        acc = Some(match acc {
            Some(existing) => existing.union(transformed),
            None => transformed,
        });
    }
    acc
}

/// 依据 [`BoundsMode`] 解析实例用于视锥/阴影剔除的世界空间 AABB：
/// - `ConservativeStatic`：局部 AABB 加 `padding` 后变换至世界空间；
/// - `PerJointUnion`：优先使用已计算的骨骼并集世界 AABB，否则回退至常规局部 AABB 世界变换；
/// - `Disabled`：返回 `None`（由剔除管线识别为免剔除直通）。
#[must_use]
pub fn resolve_instance_world_bounds(
    mode: BoundsMode,
    local_aabb: Aabb,
    model: Mat4,
) -> Option<Aabb> {
    match mode {
        BoundsMode::ConservativeStatic { padding } => {
            compute_conservative_aabb(local_aabb, padding, model)
        }
        BoundsMode::PerJointUnion { world_bounds } => world_bounds
            .filter(Aabb::is_valid)
            .or_else(|| compute_conservative_aabb(local_aabb, 0.0, model)),
        BoundsMode::Disabled => None,
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};

    use crate::{Aabb, Frustum, Mat4, Quat, Vec3, compose_trs};

    use super::{
        BoundsMode, Mat3x4, SkinVertex, compute_conservative_aabb, compute_per_joint_union_aabb,
        resolve_instance_world_bounds,
    };

    #[test]
    fn mat3x4_layout_is_strictly_48_bytes_std430_and_pod() {
        assert_eq!(size_of::<Mat3x4>(), 48);
        assert_eq!(align_of::<Mat3x4>(), 16);
        assert_eq!(offset_of!(Mat3x4, row0), 0);
        assert_eq!(offset_of!(Mat3x4, row1), 16);
        assert_eq!(offset_of!(Mat3x4, row2), 32);

        let trs = compose_trs(
            Vec3::new(3.0, -2.5, 4.25),
            Quat::from_rotation_y(0.75),
            Vec3::new(1.5, 0.5, 2.0),
        );
        let compact = Mat3x4::from_mat4(trs);
        let bytes = bytemuck::bytes_of(&compact);
        assert_eq!(bytes.len(), 48);
        let roundtrip: &Mat3x4 = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, compact);

        let restored = compact.to_mat4();
        let a = trs.to_cols_array();
        let b = restored.to_cols_array();
        for i in 0..16 {
            assert!((a[i] - b[i]).abs() < 1e-6, "element {i} mismatch");
        }
    }

    #[test]
    fn mat3x4_transforms_points_vectors_and_non_uniform_normals_accurately() {
        // 非均匀缩放下，法线必须与变换后的切线保持正交。
        let non_uniform = Mat3x4::from_mat4(Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 0.5, 1.0),
            Quat::from_rotation_z(core::f32::consts::FRAC_PI_6),
            Vec3::new(1.0, 2.0, -3.0),
        ));
        let p = Vec3::new(1.0, 1.0, 0.0);
        let expected_p = non_uniform.to_mat4().transform_point3(p);
        assert!((non_uniform.transform_point3(p) - expected_p).length() < 1e-5);

        let n = Vec3::new(1.0, 1.0, 0.0).normalize();
        let t = Vec3::new(-1.0, 1.0, 0.0).normalize();
        let tn = non_uniform.transform_normal3(n);
        let tt = non_uniform.transform_vector3(t).normalize();
        assert!((tn.length() - 1.0).abs() < 1e-5);
        assert!(
            tn.dot(tt).abs() < 1e-5,
            "normal must stay orthogonal to tangent under non-uniform scale"
        );

        // 负行列式镜像矩阵下，法线方向不能翻转到背面。
        let mirrored = Mat3x4::from_mat4(Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)));
        let mn = mirrored.transform_normal3(Vec3::X);
        assert!((mn - Vec3::NEG_X).length() < 1e-5);
    }

    #[test]
    fn skin_vertex_layout_is_24_bytes_and_normalizes_weights() {
        assert_eq!(size_of::<SkinVertex>(), 24);
        assert_eq!(align_of::<SkinVertex>(), 4);
        assert_eq!(offset_of!(SkinVertex, joints), 0);
        assert_eq!(offset_of!(SkinVertex, weights), 8);

        let raw = SkinVertex::new([0, 2, 5, 7], [2.0, 2.0, -1.0, f32::NAN]);
        let norm = raw.normalized();
        assert!((norm.weights[0] - 0.5).abs() < 1e-6);
        assert!((norm.weights[1] - 0.5).abs() < 1e-6);
        assert_eq!(norm.weights[2], 0.0);
        assert_eq!(norm.weights[3], 0.0);

        let zero = SkinVertex::new([1, 2, 3, 4], [0.0, 0.0, 0.0, 0.0]).normalized();
        assert_eq!(zero.weights, [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn bounds_mode_three_states_behave_distinctly_in_frustum_culling() {
        // 构造覆盖 x ∈ [-1, 1], y ∈ [-1, 1], z ∈ [-5, 5] 的正交视锥。
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let proj = glam::camera::rh::proj::directx::orthographic(-1.0, 1.0, -1.0, 1.0, 0.1, 10.0);
        let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y);
        let frustum = Frustum::from_view_proj(proj * view);

        // 静态网格局部 AABB 位于 x ∈ [-0.2, 0.2]，实例放在 x = 1.6（默认静止在视锥外）。
        let local_aabb = Aabb::new([-0.2, -0.2, -0.2], [0.2, 0.2, 0.2]);
        let model = Mat4::from_translation(Vec3::new(1.6, 0.0, 0.0));

        // 1) ConservativeStatic：padding = 0 被剔除；padding = 0.8 扩展至 x = 0.6 后可见。
        let tight = compute_conservative_aabb(local_aabb, 0.0, model).expect("tight aabb");
        assert!(!frustum.intersects_aabb(tight));
        let padded =
            resolve_instance_world_bounds(BoundsMode::conservative_static(0.8), local_aabb, model)
                .expect("padded aabb");
        assert!(frustum.intersects_aabb(padded));

        // 2) PerJointUnion：骨骼将手臂向左伸展 -1.5m 进入视锥，并集 AABB 应通过剔除。
        let joint_mats = [
            Mat3x4::IDENTITY,
            Mat3x4::from_mat4(Mat4::from_translation(Vec3::new(-1.5, 0.0, 0.0))),
        ];
        let joint_bounds = [local_aabb, local_aabb];
        let union_aabb = compute_per_joint_union_aabb(&joint_mats, &joint_bounds, model)
            .expect("per-joint union aabb");
        let resolved_union = resolve_instance_world_bounds(
            BoundsMode::per_joint_union(union_aabb),
            local_aabb,
            model,
        )
        .expect("resolved per-joint union");
        assert!(frustum.intersects_aabb(resolved_union));

        // 3) Disabled：返回 None，由剔除管线视为免剔除逃生舱。
        assert!(resolve_instance_world_bounds(BoundsMode::disabled(), local_aabb, model).is_none());
    }
}
