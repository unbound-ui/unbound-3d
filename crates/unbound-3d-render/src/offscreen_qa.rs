//! 无头关键帧像素比对与离屏 QA 参考帧光栅化工具。
//!
//! 提供纯 CPU 确定性 RGBA8 帧缓冲校验、基于容差的逐像素差异报告，
//! 以及面向无头回归测试的轻量软件线框参考帧光栅化器。

use core::fmt;

use unbound_3d_core::{CameraProjection, CameraState, Mat4, Vec3, Vec4, linear_channel_to_srgb};

use crate::debug_draw::DebugWireframeQueue;
use crate::helpers::LineVertex;

/// 离屏 QA 帧缓冲校验与关键帧比对错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OffscreenQaError {
    /// 宽度或高度为零，或所需字节长度溢出 `usize`。
    InvalidDimensions {
        /// 帧缓冲宽度（像素）。
        width: u32,
        /// 帧缓冲高度（像素）。
        height: u32,
    },
    /// 帧缓冲字节切片长度与 `width * height * 4` 不匹配。
    BufferLengthMismatch {
        /// 期望字节数。
        expected: usize,
        /// 实际字节数。
        actual: usize,
    },
    /// 参与比对的两帧尺寸 `(width, height)` 不一致。
    DimensionMismatch {
        /// 基准帧尺寸。
        expected: (u32, u32),
        /// 实际帧尺寸。
        actual: (u32, u32),
    },
    /// 像素差异容差配置包含非有限或越界值。
    InvalidDiffConfig,
    /// 关键帧采样契约包含非法尺寸或越界插值系数。
    InvalidKeyframeContract,
}

impl fmt::Display for OffscreenQaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid framebuffer dimensions: {width}x{height}")
            }
            Self::BufferLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "framebuffer byte length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "framebuffer dimension mismatch: expected {}x{}, got {}x{}",
                    expected.0, expected.1, actual.0, actual.1
                )
            }
            Self::InvalidDiffConfig => {
                write!(
                    f,
                    "invalid frame diff config: max_diff_ratio must be finite and within [0.0, 1.0]"
                )
            }
            Self::InvalidKeyframeContract => {
                write!(
                    f,
                    "invalid keyframe sample contract: dimensions must be positive and interpolation_alpha within [0.0, 1.0]"
                )
            }
        }
    }
}

impl std::error::Error for OffscreenQaError {}

/// 紧密打包的 8-bit sRGB RGBA 帧缓冲（用于无头 QA 与关键帧像素比对）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaFrameBuffer {
    /// 图像宽度（像素）。
    pub width: u32,
    /// 图像高度（像素）。
    pub height: u32,
    /// 行优先排列的 RGBA8 像素字节（`width * height * 4`）。
    pub pixels: Vec<u8>,
}

impl RgbaFrameBuffer {
    /// 分配并以固定 `rgba` 颜色填充的新帧缓冲。
    pub fn new_filled(width: u32, height: u32, rgba: [u8; 4]) -> Result<Self, OffscreenQaError> {
        let byte_len = checked_rgba_byte_len(width, height)?;
        let pixel_count = byte_len / 4;
        let mut pixels = Vec::with_capacity(byte_len);
        for _ in 0..pixel_count {
            pixels.extend_from_slice(&rgba);
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// 校验字节长度后从现有 RGBA8 缓冲构造帧缓冲。
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, OffscreenQaError> {
        let expected = checked_rgba_byte_len(width, height)?;
        if pixels.len() != expected {
            return Err(OffscreenQaError::BufferLengthMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// 校验尺寸非零且 `pixels.len() == width * height * 4`。
    pub fn validate(&self) -> Result<(), OffscreenQaError> {
        let expected = checked_rgba_byte_len(self.width, self.height)?;
        if self.pixels.len() != expected {
            return Err(OffscreenQaError::BufferLengthMismatch {
                expected,
                actual: self.pixels.len(),
            });
        }
        Ok(())
    }

    /// 返回总像素数（`width * height`）。
    #[inline]
    #[must_use]
    pub fn pixel_count(&self) -> usize {
        (self.width as usize).saturating_mul(self.height as usize)
    }

    /// 在 `(x, y)` 写入一个 RGBA 像素；越界返回 `false`。
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) -> bool {
        let Some(offset) = self.pixel_byte_offset(x, y) else {
            return false;
        };
        if offset + 4 > self.pixels.len() {
            return false;
        }
        self.pixels[offset..offset + 4].copy_from_slice(&rgba);
        true
    }

    /// 读取 `(x, y)` 处的 RGBA 像素；越界返回 `None`。
    #[must_use]
    pub fn get_pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        let offset = self.pixel_byte_offset(x, y)?;
        let slice = self.pixels.get(offset..offset + 4)?;
        Some([slice[0], slice[1], slice[2], slice[3]])
    }

    /// 返回与 `background` 不同的像素占比（`[0.0, 1.0]`）。
    #[must_use]
    pub fn non_empty_pixel_ratio(&self, background: [u8; 4]) -> f32 {
        let total = self.pixel_count();
        if total == 0 {
            return 0.0;
        }
        let non_empty = self
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .take(total)
            .filter(|px| **px != background)
            .count();
        non_empty as f32 / total as f32
    }

    /// 若存在至少一个与 `background` 不同的像素则返回 `true`。
    #[inline]
    #[must_use]
    pub fn is_non_empty(&self, background: [u8; 4]) -> bool {
        self.non_empty_pixel_ratio(background) > 0.0
    }

    /// 计算涵盖尺寸与全部 RGBA 像素字节的确定性 64 位 FNV-1a 摘要。
    #[must_use]
    pub fn fnv1a_64_hash(&self) -> u64 {
        const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

        let mut hash = FNV_OFFSET_BASIS;
        for byte in self
            .width
            .to_le_bytes()
            .into_iter()
            .chain(self.height.to_le_bytes())
        {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        for &byte in &self.pixels {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    /// 将确定性 FNV-1a 摘要格式化为 16 位小写十六进制字符串。
    #[must_use]
    pub fn digest_hex(&self) -> String {
        format!("{:016x}", self.fnv1a_64_hash())
    }

    fn pixel_byte_offset(&self, x: u32, y: u32) -> Option<usize> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let row = (y as usize).checked_mul(self.width as usize)?;
        let idx = row.checked_add(x as usize)?;
        idx.checked_mul(4)
    }
}

/// 面向确定性离屏 QA 抓帧的固定步长关键帧采样契约。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyframeSampleContract {
    /// 采样关键帧对应的固定仿真步号。
    pub tick: u64,
    /// 渲染插值系数（默认 `0.0` 以消除子步长漂移）。
    pub interpolation_alpha: f32,
    /// 目标抓帧宽度（像素）。
    pub width: u32,
    /// 目标抓帧高度（像素）。
    pub height: u32,
}

impl Default for KeyframeSampleContract {
    fn default() -> Self {
        Self {
            tick: 0,
            interpolation_alpha: 0.0,
            width: 320,
            height: 180,
        }
    }
}

impl KeyframeSampleContract {
    /// 创建 `interpolation_alpha == 0.0` 的确定性关键帧采样契约。
    #[must_use]
    pub const fn new(tick: u64, width: u32, height: u32) -> Self {
        Self {
            tick,
            interpolation_alpha: 0.0,
            width,
            height,
        }
    }

    /// 覆写采样契约的 `interpolation_alpha`。
    #[must_use]
    pub const fn with_alpha(mut self, interpolation_alpha: f32) -> Self {
        self.interpolation_alpha = interpolation_alpha;
        self
    }

    /// 校验尺寸为正且 `interpolation_alpha` 位于 `[0.0, 1.0]`。
    pub fn validate(&self) -> Result<(), OffscreenQaError> {
        let _ = checked_rgba_byte_len(self.width, self.height)?;
        if !self.interpolation_alpha.is_finite() || !(0.0..=1.0).contains(&self.interpolation_alpha)
        {
            return Err(OffscreenQaError::InvalidKeyframeContract);
        }
        Ok(())
    }
}

/// [`compare_rgba_frames`] 的像素比对容差配置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameDiffConfig {
    /// 单通道允许的最大绝对差值（`0..=255`），超出则计为差异像素。
    pub channel_tolerance: u8,
    /// 允许的最大差异像素占比（`[0.0, 1.0]`）。
    pub max_diff_ratio: f32,
}

impl Default for FrameDiffConfig {
    fn default() -> Self {
        Self {
            channel_tolerance: 4,
            max_diff_ratio: 0.01,
        }
    }
}

impl FrameDiffConfig {
    /// 构造自定义容差配置。
    #[must_use]
    pub const fn new(channel_tolerance: u8, max_diff_ratio: f32) -> Self {
        Self {
            channel_tolerance,
            max_diff_ratio,
        }
    }

    /// 构造零容差严格精确匹配配置。
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            channel_tolerance: 0,
            max_diff_ratio: 0.0,
        }
    }
}

/// [`compare_rgba_frames`] 输出的像素比对摘要报告。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameDiffReport {
    /// 参与比对的总像素数（`width * height`）。
    pub total_pixels: usize,
    /// 单通道最大绝对差值严格大于 `channel_tolerance` 的像素数量。
    pub diff_pixels: usize,
    /// 差异像素占比（`diff_pixels / total_pixels`）。
    pub diff_ratio: f32,
    /// 全图观测到的最大单通道绝对差值。
    pub max_channel_delta: u8,
    /// 是否满足 `diff_ratio <= config.max_diff_ratio`。
    pub passed: bool,
}

/// 按 [`FrameDiffConfig`] 逐像素比对两帧 RGBA 帧缓冲。
pub fn compare_rgba_frames(
    expected: &RgbaFrameBuffer,
    actual: &RgbaFrameBuffer,
    config: FrameDiffConfig,
) -> Result<FrameDiffReport, OffscreenQaError> {
    expected.validate()?;
    actual.validate()?;

    if expected.width != actual.width || expected.height != actual.height {
        return Err(OffscreenQaError::DimensionMismatch {
            expected: (expected.width, expected.height),
            actual: (actual.width, actual.height),
        });
    }

    if !config.max_diff_ratio.is_finite() || !(0.0..=1.0).contains(&config.max_diff_ratio) {
        return Err(OffscreenQaError::InvalidDiffConfig);
    }

    let total_pixels = expected.pixel_count();
    let mut diff_pixels = 0usize;
    let mut max_channel_delta = 0u8;

    for (exp_px, act_px) in expected
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(actual.pixels.as_chunks::<4>().0.iter())
    {
        let pixel_delta = exp_px[0]
            .abs_diff(act_px[0])
            .max(exp_px[1].abs_diff(act_px[1]))
            .max(exp_px[2].abs_diff(act_px[2]))
            .max(exp_px[3].abs_diff(act_px[3]));
        if pixel_delta > max_channel_delta {
            max_channel_delta = pixel_delta;
        }
        if pixel_delta > config.channel_tolerance {
            diff_pixels += 1;
        }
    }

    let diff_ratio = diff_pixels as f32 / total_pixels as f32;
    let passed = diff_ratio <= config.max_diff_ratio;

    Ok(FrameDiffReport {
        total_pixels,
        diff_pixels,
        diff_ratio,
        max_channel_delta,
        passed,
    })
}

/// 通过 `camera` 将三维线框线段投影光栅化至 `contract` 指定分辨率，生成确定性软件参考 RGBA 帧。
pub fn render_wireframe_reference_frame(
    contract: KeyframeSampleContract,
    camera: &CameraState,
    wireframes: &[LineVertex],
    background: [u8; 4],
) -> Result<RgbaFrameBuffer, OffscreenQaError> {
    contract.validate()?;
    let mut frame = RgbaFrameBuffer::new_filled(contract.width, contract.height, background)?;
    let vp = build_view_proj(camera, contract.width, contract.height);

    let max_x = (contract.width - 1) as f32;
    let max_y = (contract.height - 1) as f32;

    for pair in wireframes.as_chunks::<2>().0 {
        let p0 = Vec3::from_array(pair[0].position);
        let p1 = Vec3::from_array(pair[1].position);
        if !p0.is_finite() || !p1.is_finite() {
            continue;
        }

        let mut c0 = vp * Vec4::new(p0.x, p0.y, p0.z, 1.0);
        let mut c1 = vp * Vec4::new(p1.x, p1.y, p1.z, 1.0);

        const MIN_W: f32 = 1e-4;
        if c0.w <= MIN_W && c1.w <= MIN_W {
            continue;
        }
        if c0.w <= MIN_W {
            let t = (MIN_W - c0.w) / (c1.w - c0.w);
            c0 = c0.lerp(c1, t);
        } else if c1.w <= MIN_W {
            let t = (MIN_W - c1.w) / (c0.w - c1.w);
            c1 = c1.lerp(c0, t);
        }

        let ndc0 = Vec3::new(c0.x / c0.w, c0.y / c0.w, c0.z / c0.w);
        let ndc1 = Vec3::new(c1.x / c1.w, c1.y / c1.w, c1.z / c1.w);
        if !ndc0.is_finite() || !ndc1.is_finite() {
            continue;
        }

        let x0 = ((ndc0.x * 0.5 + 0.5) * max_x).round() as i32;
        let y0 = ((0.5 - ndc0.y * 0.5) * max_y).round() as i32;
        let x1 = ((ndc1.x * 0.5 + 0.5) * max_x).round() as i32;
        let y1 = ((0.5 - ndc1.y * 0.5) * max_y).round() as i32;

        let rgba = linear_rgba_to_srgb_u8(pair[0].color);
        rasterize_line_2d(&mut frame, x0, y0, x1, y1, rgba);
    }

    Ok(frame)
}

/// 便捷封装：将 [`DebugWireframeQueue`] 光栅化为确定性软件参考关键帧。
pub fn render_debug_queue_reference_frame(
    contract: KeyframeSampleContract,
    camera: &CameraState,
    queue: &DebugWireframeQueue,
    background: [u8; 4],
) -> Result<RgbaFrameBuffer, OffscreenQaError> {
    render_wireframe_reference_frame(contract, camera, queue.vertices(), background)
}

fn checked_rgba_byte_len(width: u32, height: u32) -> Result<usize, OffscreenQaError> {
    if width == 0 || height == 0 {
        return Err(OffscreenQaError::InvalidDimensions { width, height });
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(OffscreenQaError::InvalidDimensions { width, height })
}

fn build_view_proj(camera: &CameraState, width: u32, height: u32) -> Mat4 {
    let eye = Vec3::from_array(camera.position);
    let target = Vec3::from_array(camera.target);
    let up = Vec3::from_array(camera.up);

    let safe_eye = if eye.is_finite() {
        eye
    } else {
        Vec3::new(0.0, 5.0, 10.0)
    };
    let safe_target = if target.is_finite() && (target - safe_eye).length_squared() > 1e-6 {
        target
    } else {
        safe_eye - Vec3::Z
    };
    let safe_up = if up.is_finite() && up.length_squared() > 1e-6 {
        up.normalize()
    } else {
        Vec3::Y
    };

    let f = (safe_target - safe_eye).normalize();
    let s = f.cross(safe_up).normalize();
    let u = s.cross(f);
    let view = Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(safe_eye), -u.dot(safe_eye), f.dot(safe_eye), 1.0),
    );
    let aspect = (width as f32 / height as f32).max(1e-4);
    let near = if camera.near.is_finite() && camera.near > 1e-4 {
        camera.near
    } else {
        0.1
    };
    let far = if camera.far.is_finite() && camera.far > near + 0.1 {
        camera.far
    } else {
        near + 200.0
    };

    let proj = match camera.projection {
        CameraProjection::Perspective { fov_y_rad } => {
            let fov = if fov_y_rad.is_finite() && fov_y_rad > 0.05 && fov_y_rad < 3.0 {
                fov_y_rad
            } else {
                core::f32::consts::FRAC_PI_4
            };
            let (sin_fov, cos_fov) = (0.5 * fov).sin_cos();
            let h = cos_fov / sin_fov;
            let w = h / aspect;
            let r = far / (near - far);
            Mat4::from_cols(
                Vec4::new(w, 0.0, 0.0, 0.0),
                Vec4::new(0.0, h, 0.0, 0.0),
                Vec4::new(0.0, 0.0, r, -1.0),
                Vec4::new(0.0, 0.0, r * near, 0.0),
            )
        }
        CameraProjection::Orthographic { half_height } => {
            let hh = if half_height.is_finite() && half_height > 1e-3 {
                half_height
            } else {
                10.0
            };
            let hw = hh * aspect;
            let rcp_z = 1.0 / (near - far);
            Mat4::from_cols(
                Vec4::new(1.0 / hw, 0.0, 0.0, 0.0),
                Vec4::new(0.0, 1.0 / hh, 0.0, 0.0),
                Vec4::new(0.0, 0.0, rcp_z, 0.0),
                Vec4::new(0.0, 0.0, near * rcp_z, 1.0),
            )
        }
    };

    proj * view
}

fn linear_rgba_to_srgb_u8(color: [f32; 4]) -> [u8; 4] {
    let to_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    let r = linear_channel_to_srgb(if color[0].is_finite() { color[0] } else { 1.0 });
    let g = linear_channel_to_srgb(if color[1].is_finite() { color[1] } else { 1.0 });
    let b = linear_channel_to_srgb(if color[2].is_finite() { color[2] } else { 1.0 });
    let a = if color[3].is_finite() { color[3] } else { 1.0 };
    [to_u8(r), to_u8(g), to_u8(b), to_u8(a)]
}

fn rasterize_line_2d(
    frame: &mut RgbaFrameBuffer,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    rgba: [u8; 4],
) {
    let w = frame.width as i32;
    let h = frame.height as i32;
    let min_x = x0.min(x1);
    let max_x = x0.max(x1);
    let min_y = y0.min(y1);
    let max_y = y0.max(y1);
    if max_x < 0 || min_x >= w || max_y < 0 || min_y >= h {
        return;
    }

    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let max_steps = (dx - dy).min((w + h) * 4).max(1);

    for _ in 0..=max_steps {
        if x0 >= 0 && x0 < w && y0 >= 0 && y0 < h {
            frame.set_pixel(x0 as u32, y0 as u32, rgba);
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::{CameraState, Vec3};

    use super::{
        FrameDiffConfig, KeyframeSampleContract, OffscreenQaError, RgbaFrameBuffer,
        compare_rgba_frames, render_debug_queue_reference_frame,
    };
    use crate::debug_draw::DebugWireframeQueue;

    #[test]
    fn offscreen_qa_diffs_frames_and_rasterizes_wireframes_deterministically() {
        let bg = [10, 12, 16, 255];
        let mut queue = DebugWireframeQueue::new();
        queue.axes(Vec3::ZERO, 1.5);
        let cam = CameraState::default();
        let contract = KeyframeSampleContract::new(10, 128, 72);

        let f1 = render_debug_queue_reference_frame(contract, &cam, &queue, bg)
            .expect("wireframe render a");
        let f2 = render_debug_queue_reference_frame(contract, &cam, &queue, bg)
            .expect("wireframe render b");
        assert!(f1.is_non_empty(bg));
        assert_eq!(f1.digest_hex(), f2.digest_hex());

        let report = compare_rgba_frames(&f1, &f2, FrameDiffConfig::strict()).expect("strict diff");
        assert!(report.passed);
        assert_eq!(report.diff_pixels, 0);

        let wrong_size = RgbaFrameBuffer::new_filled(16, 16, bg).expect("small frame");
        assert_eq!(
            compare_rgba_frames(&f1, &wrong_size, FrameDiffConfig::default()),
            Err(OffscreenQaError::DimensionMismatch {
                expected: (128, 72),
                actual: (16, 16),
            })
        );
    }
}
