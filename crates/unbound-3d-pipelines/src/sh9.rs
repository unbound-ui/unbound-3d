//! L2 球谐漫反射辐照度探针（112 字节 `GpuSh9Probe`）数据结构与 CPU 参考求值器。
//!
//! 与 `unbound-3d-render/shaders/modules/unbound/gi.slang` 中的 `GpuSh9Probe` 保持 100% 字节一致。

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

const PI: f32 = core::f32::consts::PI;
const SH_C0: f32 = 0.282_094_8;
const SH_C1: f32 = 0.488_602_52;
const SH_C2_XY: f32 = 1.092_548_4;
const SH_C2_ZZ: f32 = 0.315_391_57;
const SH_C2_XX: f32 = 0.546_274_24;

/// 112 字节紧致通道打包的 L2 球谐辐照度探针（与 Slang `unbound.gi::GpuSh9Probe` 严格对齐）。
///
/// 系数已预先卷积 Ramamoorthi-Hanrahan 余弦核 `(A0 = pi, A1 = 2*pi/3, A2 = pi/4)`，
/// 直接调用 [`Self::eval_irradiance`] 即返回物理漫反射辐照度 `E(n)`（均匀白炉 `L_i = 1` 下为 `pi`）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSh9Probe {
    /// 红色通道 L0 + L1 系数 `(R0, R1, R2, R3)`。
    pub r_l0_l1: [f32; 4],
    /// 红色通道 L2 前 4 项系数 `(R4, R5, R6, R7)`。
    pub r_l2_a: [f32; 4],
    /// 绿色通道 L0 + L1 系数 `(G0, G1, G2, G3)`。
    pub g_l0_l1: [f32; 4],
    /// 绿色通道 L2 前 4 项系数 `(G4, G5, G6, G7)`。
    pub g_l2_a: [f32; 4],
    /// 蓝色通道 L0 + L1 系数 `(B0, B1, B2, B3)`。
    pub b_l0_l1: [f32; 4],
    /// 蓝色通道 L2 前 4 项系数 `(B4, B5, B6, B7)`。
    pub b_l2_a: [f32; 4],
    /// 三通道第 9 项 L2 系数与有效标记 `(R8, G8, B8, validity)`。
    pub rgb_l2_8_validity: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<GpuSh9Probe>() == 112);
    assert!(core::mem::align_of::<GpuSh9Probe>() == 4);
};

impl GpuSh9Probe {
    /// 构造与全向均匀辐射度 `L(w) = rgb` 对应的解析 SH9 辐照度探针。
    #[must_use]
    pub fn uniform_radiance(rgb: [f32; 3]) -> Self {
        // E(n) = c0 * SH_C0 = pi * L => c0 = pi * L / SH_C0
        let scale = PI / SH_C0;
        Self {
            r_l0_l1: [rgb[0].max(0.0) * scale, 0.0, 0.0, 0.0],
            r_l2_a: [0.0; 4],
            g_l0_l1: [rgb[1].max(0.0) * scale, 0.0, 0.0, 0.0],
            g_l2_a: [0.0; 4],
            b_l0_l1: [rgb[2].max(0.0) * scale, 0.0, 0.0, 0.0],
            b_l2_a: [0.0; 4],
            rgb_l2_8_validity: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// 评估法线 `normal` 方向上的物理漫反射辐照度 `E(n)`（与 `unbound.gi::eval_sh9_irradiance` 等价）。
    #[must_use]
    pub fn eval_irradiance(&self, normal: Vec3) -> Vec3 {
        let n = if normal.length_squared() > 1e-12 {
            normal.normalize()
        } else {
            Vec3::Y
        };
        let b01 = [SH_C0, SH_C1 * n.y, SH_C1 * n.z, SH_C1 * n.x];
        let b2a = [
            SH_C2_XY * n.x * n.y,
            SH_C2_XY * n.y * n.z,
            SH_C2_ZZ * (3.0 * n.z * n.z - 1.0),
            SH_C2_XY * n.x * n.z,
        ];
        let b2_8 = SH_C2_XX * (n.x * n.x - n.y * n.y);

        let r = dot4(self.r_l0_l1, b01) + dot4(self.r_l2_a, b2a) + self.rgb_l2_8_validity[0] * b2_8;
        let g = dot4(self.g_l0_l1, b01) + dot4(self.g_l2_a, b2a) + self.rgb_l2_8_validity[1] * b2_8;
        let b = dot4(self.b_l0_l1, b01) + dot4(self.b_l2_a, b2a) + self.rgb_l2_8_validity[2] * b2_8;
        Vec3::new(r.max(0.0), g.max(0.0), b.max(0.0))
    }

    /// 返回探针 L0 各向同性平均环境辐射度（均匀白炉 `L_i = 1` 下恒为 `1.0`）。
    #[must_use]
    pub fn eval_ambient_l0(&self) -> Vec3 {
        let factor = SH_C0 / PI;
        Vec3::new(
            (self.r_l0_l1[0] * factor).max(0.0),
            (self.g_l0_l1[0] * factor).max(0.0),
            (self.b_l0_l1[0] * factor).max(0.0),
        )
    }

    /// 从 L1 球谐亮度梯度提取主导环境光照方向（均匀场回退至 `+Y`）。
    #[must_use]
    pub fn eval_dominant_direction(&self) -> Vec3 {
        let dy = 0.2126 * self.r_l0_l1[1] + 0.7152 * self.g_l0_l1[1] + 0.0722 * self.b_l0_l1[1];
        let dz = 0.2126 * self.r_l0_l1[2] + 0.7152 * self.g_l0_l1[2] + 0.0722 * self.b_l0_l1[2];
        let dx = 0.2126 * self.r_l0_l1[3] + 0.7152 * self.g_l0_l1[3] + 0.0722 * self.b_l0_l1[3];
        let dir = Vec3::new(dx, dy, dz);
        if dir.length_squared() <= 1e-10 {
            Vec3::Y
        } else {
            dir.normalize()
        }
    }

    /// 返回探针有效标志位（`1.0` 表示已烘焙有效）。
    #[must_use]
    pub const fn validity(&self) -> f32 {
        self.rgb_l2_8_validity[3]
    }

    /// 检查所有 28 个浮点分量是否均为有限数（无 NaN / Inf）。
    #[must_use]
    pub fn is_finite(&self) -> bool {
        let all = [
            self.r_l0_l1,
            self.r_l2_a,
            self.g_l0_l1,
            self.g_l2_a,
            self.b_l0_l1,
            self.b_l2_a,
            self.rgb_l2_8_validity,
        ];
        all.iter().flatten().all(|v| v.is_finite())
    }
}

#[inline]
fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}
