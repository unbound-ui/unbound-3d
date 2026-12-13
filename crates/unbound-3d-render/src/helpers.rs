//! 场景辅助几何生成（Y-Up / Z-Up 地面网格与 AABB 包围盒框线）与内置程序化 MatCap 纹理。

use bytemuck::{Pod, Zeroable};
use unbound_3d_core::Aabb;
pub use unbound_3d_core::UpAxis;

use crate::error::RenderResult;
use crate::texture::TextureRgba8;

/// 辅助线框渲染顶点（位置 + 线性 RGBA 颜色）。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LineVertex {
    /// 世界空间顶点坐标。
    pub position: [f32; 3],
    /// 线性 HDR RGBA 颜色。
    pub color: [f32; 4],
}

impl LineVertex {
    /// 构造辅助线框顶点。
    #[must_use]
    pub const fn new(position: [f32; 3], color: [f32; 4]) -> Self {
        Self { position, color }
    }
}

/// 世界坐标地面网格生成参数。
#[derive(Debug, Clone, Copy)]
pub struct GroundGridConfig {
    /// 上轴方向（`YUp` 在 XZ 平面生成，`ZUp` 在 XY 平面生成）。
    pub up_axis: UpAxis,
    /// 半边网格格数（总跨度为 `[-half_extent * step, half_extent * step]`）。
    pub half_extent: i32,
    /// 单格世界单位间距。
    pub step: f32,
    /// 地面平面沿上轴的高程偏移。
    pub elevation: f32,
}

impl Default for GroundGridConfig {
    fn default() -> Self {
        Self {
            up_axis: UpAxis::YUp,
            half_extent: 8,
            step: 0.5,
            elevation: 0.0,
        }
    }
}

/// 向顶点缓冲追加世界坐标地面网格线段（含红/蓝或红/绿主轴标识）。
pub fn append_ground_grid(out: &mut Vec<LineVertex>, cfg: &GroundGridConfig) {
    let n = cfg.half_extent.clamp(1, 64);
    let step = cfg.step.max(1e-6);
    let max_coord = (n as f32) * step;
    let minor_col = [0.22, 0.24, 0.28, 0.85];
    let x_axis_col = [0.85, 0.20, 0.20, 1.0];
    let second_axis_col = match cfg.up_axis {
        UpAxis::YUp => [0.20, 0.45, 0.90, 1.0],
        UpAxis::ZUp => [0.20, 0.80, 0.30, 1.0],
    };

    for i in -n..=n {
        let offset = (i as f32) * step;
        let col_a = if i == 0 { x_axis_col } else { minor_col };
        let col_b = if i == 0 { second_axis_col } else { minor_col };

        let (a0, a1, b0, b1) = match cfg.up_axis {
            UpAxis::YUp => (
                [-max_coord, cfg.elevation, offset],
                [max_coord, cfg.elevation, offset],
                [offset, cfg.elevation, -max_coord],
                [offset, cfg.elevation, max_coord],
            ),
            UpAxis::ZUp => (
                [-max_coord, offset, cfg.elevation],
                [max_coord, offset, cfg.elevation],
                [offset, -max_coord, cfg.elevation],
                [offset, max_coord, cfg.elevation],
            ),
        };

        out.push(LineVertex::new(a0, col_a));
        out.push(LineVertex::new(a1, col_a));
        out.push(LineVertex::new(b0, col_b));
        out.push(LineVertex::new(b1, col_b));
    }
}

/// 向顶点缓冲追加 [`Aabb`] 包围盒的 12 条边界框线段。
pub fn append_aabb_wireframe(out: &mut Vec<LineVertex>, aabb: Aabb, color: [f32; 4]) {
    if !aabb.is_valid() {
        return;
    }
    let [x0, y0, z0] = aabb.min;
    let [x1, y1, z1] = aabb.max;
    let c = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (a, b) in EDGES {
        out.push(LineVertex::new(c[a], color));
        out.push(LineVertex::new(c[b], color));
    }
}

/// 生成内置陶瓷球面程序化 MatCap 纹理（无需外部贴图即可开箱使用 `MatCap` 模式）。
pub fn generate_default_matcap_rgba8(size: u32) -> RenderResult<TextureRgba8> {
    let dim = size.max(16);
    let mut pixels = Vec::with_capacity((dim * dim * 4) as usize);
    let key_dir = [0.42_f32, 0.58, 0.70];
    let rim_dir = [-0.55_f32, 0.35, 0.75];

    for y in 0..dim {
        let ny = 1.0 - ((y as f32 + 0.5) / (dim as f32)) * 2.0;
        for x in 0..dim {
            let nx = ((x as f32 + 0.5) / (dim as f32)) * 2.0 - 1.0;
            let r2 = nx * nx + ny * ny;
            let (sx, sy, sz) = if r2 <= 1.0 {
                (nx, ny, (1.0 - r2).sqrt())
            } else {
                let inv = r2.sqrt().recip();
                (nx * inv, ny * inv, 0.0)
            };

            let ndl = (sx * key_dir[0] + sy * key_dir[1] + sz * key_dir[2]).max(0.0);
            let spec = ndl.powi(18) * 0.65;
            let rim = (1.0 - sz).powi(3)
                * (sx * rim_dir[0] + sy * rim_dir[1] + sz * rim_dir[2]).max(0.0)
                * 0.45;

            let r = (0.18 + 0.62 * ndl + spec + rim * 0.65).clamp(0.0, 1.0);
            let g = (0.14 + 0.44 * ndl + spec + rim * 0.78).clamp(0.0, 1.0);
            let b = (0.13 + 0.36 * ndl + spec + rim * 0.95).clamp(0.0, 1.0);

            pixels.push((r * 255.0).round() as u8);
            pixels.push((g * 255.0).round() as u8);
            pixels.push((b * 255.0).round() as u8);
            pixels.push(255);
        }
    }
    TextureRgba8::new(dim, dim, pixels)
}

#[cfg(test)]
mod tests {
    use super::{GroundGridConfig, UpAxis, append_ground_grid};

    #[test]
    fn ground_grid_supports_micro_scale_step_down_to_1e_6() {
        let mut lines = Vec::new();
        let cfg = GroundGridConfig {
            up_axis: UpAxis::YUp,
            half_extent: 2,
            step: 1e-5,
            elevation: 0.0,
        };
        append_ground_grid(&mut lines, &cfg);
        assert_eq!(lines.len(), 20);

        let max_abs_x = lines
            .iter()
            .map(|v| v.position[0].abs())
            .fold(0.0_f32, f32::max);
        assert!(
            (max_abs_x - 2e-5).abs() < 1e-8,
            "expected micro grid extent 2e-5, got {max_abs_x}"
        );

        let mut clamped = Vec::new();
        let tiny_cfg = GroundGridConfig {
            up_axis: UpAxis::ZUp,
            half_extent: 1,
            step: 1e-9,
            elevation: 0.0,
        };
        append_ground_grid(&mut clamped, &tiny_cfg);
        let max_clamped_x = clamped
            .iter()
            .map(|v| v.position[0].abs())
            .fold(0.0_f32, f32::max);
        assert!(
            (max_clamped_x - 1e-6).abs() < 1e-9,
            "expected floor-clamped grid extent 1e-6, got {max_clamped_x}"
        );
    }
}
