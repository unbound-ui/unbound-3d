use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::math::{Mat4, Vec3, transform_aabb};
use crate::mesh::Aabb;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SkinVertex {
    pub joints: [u16; 4],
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
    #[inline]
    #[must_use]
    pub const fn new(joints: [u16; 4], weights: [f32; 4]) -> Self {
        Self { joints, weights }
    }

    #[inline]
    #[must_use]
    pub const fn rigid(joint: u16) -> Self {
        Self {
            joints: [joint, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }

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

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct Mat3x4 {
    pub row0: [f32; 4],
    pub row1: [f32; 4],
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
    pub const IDENTITY: Self = Self {
        row0: [1.0, 0.0, 0.0, 0.0],
        row1: [0.0, 1.0, 0.0, 0.0],
        row2: [0.0, 0.0, 1.0, 0.0],
    };

    #[inline]
    #[must_use]
    pub const fn from_rows(row0: [f32; 4], row1: [f32; 4], row2: [f32; 4]) -> Self {
        Self { row0, row1, row2 }
    }

    #[inline]
    #[must_use]
    pub fn from_mat4(matrix: Mat4) -> Self {
        Self::from_cols_array_2d(&matrix.to_cols_array_2d())
    }

    #[inline]
    #[must_use]
    pub const fn from_cols_array_2d(cols: &[[f32; 4]; 4]) -> Self {
        Self {
            row0: [cols[0][0], cols[1][0], cols[2][0], cols[3][0]],
            row1: [cols[0][1], cols[1][1], cols[2][1], cols[3][1]],
            row2: [cols[0][2], cols[1][2], cols[2][2], cols[3][2]],
        }
    }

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

    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.row0.iter().all(|v| v.is_finite())
            && self.row1.iter().all(|v| v.is_finite())
            && self.row2.iter().all(|v| v.is_finite())
    }

    #[inline]
    #[must_use]
    pub fn sanitized(self) -> Self {
        if self.is_finite() {
            self
        } else {
            Self::IDENTITY
        }
    }

    #[inline]
    #[must_use]
    pub fn transform_point3(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.row0[0] * p.x + self.row0[1] * p.y + self.row0[2] * p.z + self.row0[3],
            self.row1[0] * p.x + self.row1[1] * p.y + self.row1[2] * p.z + self.row1[3],
            self.row2[0] * p.x + self.row2[1] * p.y + self.row2[2] * p.z + self.row2[3],
        )
    }

    #[inline]
    #[must_use]
    pub fn transform_vector3(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.row0[0] * v.x + self.row0[1] * v.y + self.row0[2] * v.z,
            self.row1[0] * v.x + self.row1[1] * v.y + self.row1[2] * v.z,
            self.row2[0] * v.x + self.row2[1] * v.y + self.row2[2] * v.z,
        )
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BoundsMode {
    ConservativeStatic { padding: f32 },
    PerJointUnion { world_bounds: Option<Aabb> },
    Disabled,
}

impl Default for BoundsMode {
    fn default() -> Self {
        Self::ConservativeStatic { padding: 0.0 }
    }
}

impl BoundsMode {
    #[inline]
    #[must_use]
    pub const fn conservative_static(padding: f32) -> Self {
        Self::ConservativeStatic { padding }
    }

    #[inline]
    #[must_use]
    pub const fn per_joint_union(world_bounds: Aabb) -> Self {
        Self::PerJointUnion {
            world_bounds: Some(world_bounds),
        }
    }

    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self::Disabled
    }
}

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

#[must_use]
pub fn compute_conservative_aabb(local_aabb: Aabb, padding: f32, model: Mat4) -> Option<Aabb> {
    if !local_aabb.is_valid() {
        return None;
    }
    let expanded = expand_aabb(local_aabb, padding);
    let world = transform_aabb(expanded, model);
    world.is_valid().then_some(world)
}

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
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let proj = glam::camera::rh::proj::directx::orthographic(-1.0, 1.0, -1.0, 1.0, 0.1, 10.0);
        let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y);
        let frustum = Frustum::from_view_proj(proj * view);

        let local_aabb = Aabb::new([-0.2, -0.2, -0.2], [0.2, 0.2, 0.2]);
        let model = Mat4::from_translation(Vec3::new(1.6, 0.0, 0.0));

        let tight = compute_conservative_aabb(local_aabb, 0.0, model).expect("tight aabb");
        assert!(!frustum.intersects_aabb(tight));
        let padded =
            resolve_instance_world_bounds(BoundsMode::conservative_static(0.8), local_aabb, model)
                .expect("padded aabb");
        assert!(frustum.intersects_aabb(padded));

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

        assert!(resolve_instance_world_bounds(BoundsMode::disabled(), local_aabb, model).is_none());
    }
}
