//! 等距柱状 HDRI（`.hdr` Radiance RGBE 与 `.exr` OpenEXR）解码、尺寸钳制与编码工具。
//!
//! 所有输入在解码阶段即完成非有限值（NaN / Inf）与负辐射度清洗，并按上限 `2048x1024`
//! 执行箱式滤波降采样，确保后续 GPU Compute IBL 烘焙显存可控且零尖峰污染。

use std::io::Cursor;

use exr::prelude::{
    Encoding, Image, Layer, LayerAttributes, PixelImage, ReadChannels, ReadLayers,
    SpecificChannels, Vec2, WritableImage, f16, read,
};
use unbound_3d_render::{RenderError, RenderResult};

use crate::ibl::f32_to_f16;

/// HDRI 源图允许的最大宽度（像素）。
pub const MAX_HDRI_WIDTH: u32 = 2048;
/// HDRI 源图允许的最大高度（像素）。
pub const MAX_HDRI_HEIGHT: u32 = 1024;

/// 支持的等距柱状 HDRI 源文件格式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdriFormat {
    /// Radiance RGBE（`.hdr` / `.pic`）。
    RadianceHdr,
    /// OpenEXR（`.exr`，支持 half-float 与 f32 通道）。
    OpenExr,
}

/// 解码并清洗后的线性 HDR 等距柱状贴图数据。
#[derive(Clone, Debug)]
pub struct HdriImage {
    /// 钳制后的宽度（`<= MAX_HDRI_WIDTH`）。
    pub width: u32,
    /// 钳制后的高度（`<= MAX_HDRI_HEIGHT`）。
    pub height: u32,
    /// 原始解码宽度（用于诊断与测试断言）。
    pub source_width: u32,
    /// 原始解码高度（用于诊断与测试断言）。
    pub source_height: u32,
    /// 是否触发了 `2048x1024` 上限降采样。
    pub was_clamped: bool,
    /// 线性空间 RGBA32F 像素数据（行主序，`alpha` 固定为 `1.0`）。
    pub rgba_f32: Vec<[f32; 4]>,
}

impl HdriImage {
    /// 构造一张全向均匀辐射度的线性 HDRI（常用于白炉能量守恒测试）。
    #[must_use]
    pub fn uniform(width: u32, height: u32, radiance: [f32; 3]) -> Self {
        let w = width.clamp(1, MAX_HDRI_WIDTH);
        let h = height.clamp(1, MAX_HDRI_HEIGHT);
        let clean = sanitize_rgb(radiance);
        let pixel = [clean[0], clean[1], clean[2], 1.0];
        Self {
            width: w,
            height: h,
            source_width: width,
            source_height: height,
            was_clamped: w != width || h != height,
            rgba_f32: vec![pixel; (w as usize) * (h as usize)],
        }
    }

    /// 从线性 RGBA32F 像素构造 `HdriImage`，自动清洗非法值并按 `2048x1024` 上限钳制。
    pub fn from_rgba_f32(width: u32, height: u32, mut pixels: Vec<[f32; 4]>) -> RenderResult<Self> {
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidInput(
                "hdri dimensions must be non-zero".to_owned(),
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| RenderError::InvalidInput("hdri pixel count overflow".to_owned()))?;
        if pixels.len() != expected {
            return Err(RenderError::InvalidInput(format!(
                "hdri pixel buffer length ({}) does not match {}x{}",
                pixels.len(),
                width,
                height
            )));
        }
        for px in &mut pixels {
            let clean = sanitize_rgb([px[0], px[1], px[2]]);
            *px = [clean[0], clean[1], clean[2], 1.0];
        }
        Ok(clamp_dimensions(width, height, pixels))
    }

    /// 打包为 Vulkan `R16G16B16A16_SFLOAT` 字节缓冲，供 GPU 纹理上传使用。
    #[must_use]
    pub fn to_rgba16f_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.rgba_f32.len() * 8);
        for px in &self.rgba_f32 {
            out.extend_from_slice(&f32_to_f16(px[0]).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(px[1]).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(px[2]).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(px[3]).to_le_bytes());
        }
        out
    }
}

/// 根据文件魔数自动识别 `.hdr` 或 `.exr` 格式。
#[must_use]
pub fn detect_hdri_format(bytes: &[u8]) -> Option<HdriFormat> {
    if bytes.len() >= 4 && bytes[0..4] == [0x76, 0x2F, 0x31, 0x01] {
        return Some(HdriFormat::OpenExr);
    }
    if bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE") {
        return Some(HdriFormat::RadianceHdr);
    }
    None
}

/// 自动识别并解码 `.hdr` 或 `.exr` 字节流为线性 [`HdriImage`]。
pub fn decode_hdri_bytes(bytes: &[u8]) -> RenderResult<HdriImage> {
    match detect_hdri_format(bytes) {
        Some(HdriFormat::OpenExr) => decode_exr_bytes(bytes),
        Some(HdriFormat::RadianceHdr) => decode_hdr_bytes(bytes),
        None => Err(RenderError::InvalidInput(
            "unsupported hdri format: expected Radiance .hdr or OpenEXR .exr magic header"
                .to_owned(),
        )),
    }
}

/// 解码 OpenEXR（`.exr`，half-float / f32）字节流为线性 [`HdriImage`]。
pub fn decode_exr_bytes(bytes: &[u8]) -> RenderResult<HdriImage> {
    let cursor = Cursor::new(bytes);
    let image_rows: PixelImage<Vec<Vec<[f32; 4]>>, _> = read()
        .no_deep_data()
        .largest_resolution_level()
        .rgba_channels(
            |resolution, _channels| {
                vec![vec![[0.0_f32, 0.0, 0.0, 1.0]; resolution.0]; resolution.1]
            },
            |rows, position, (r, g, b, _a): (f32, f32, f32, f32)| {
                let clean = sanitize_rgb([r, g, b]);
                rows[position.1][position.0] = [clean[0], clean[1], clean[2], 1.0];
            },
        )
        .first_valid_layer()
        .all_attributes()
        .from_buffered(cursor)
        .map_err(|err| RenderError::InvalidInput(format!("failed to decode EXR image: {err}")))?;

    let size = image_rows.layer_data.size;
    let width = u32::try_from(size.0)
        .map_err(|_| RenderError::InvalidInput("EXR width exceeds u32".to_owned()))?;
    let height = u32::try_from(size.1)
        .map_err(|_| RenderError::InvalidInput("EXR height exceeds u32".to_owned()))?;
    if width == 0 || height == 0 {
        return Err(RenderError::InvalidInput(
            "EXR image dimensions must be non-zero".to_owned(),
        ));
    }

    let mut flat = Vec::with_capacity(size.0 * size.1);
    for row in image_rows.layer_data.channel_data.pixels {
        flat.extend(row);
    }
    Ok(clamp_dimensions(width, height, flat))
}

/// 解码标准 Radiance RGBE（`.hdr`）字节流（支持现代自适应 RLE 与非压缩扫描线）。
pub fn decode_hdr_bytes(bytes: &[u8]) -> RenderResult<HdriImage> {
    if !(bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE")) {
        return Err(RenderError::InvalidInput(
            "invalid Radiance HDR magic header".to_owned(),
        ));
    }

    let mut pos = 0usize;
    let mut exposure = 1.0_f32;
    let mut found_empty_line = false;

    // 1. 解析文本头直至空行。
    while pos < bytes.len() {
        let line_end = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|rel| pos + rel)
            .ok_or_else(|| RenderError::InvalidInput("truncated Radiance HDR header".to_owned()))?;
        let raw_line = &bytes[pos..line_end];
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        pos = line_end + 1;

        if line.is_empty() {
            found_empty_line = true;
            break;
        }
        if let Ok(text) = std::str::from_utf8(line) {
            if let Some(rest) = text.strip_prefix("EXPOSURE=") {
                if let Ok(val) = rest.trim().parse::<f32>()
                    && val.is_finite()
                    && val > 0.0
                {
                    exposure *= val;
                }
            } else if let Some(rest) = text.strip_prefix("FORMAT=") {
                let fmt = rest.trim();
                if fmt != "32-bit_rle_rgbe" {
                    return Err(RenderError::InvalidInput(format!(
                        "unsupported Radiance HDR format: {fmt}"
                    )));
                }
            }
        }
    }

    if !found_empty_line {
        return Err(RenderError::InvalidInput(
            "missing empty separator line in Radiance HDR header".to_owned(),
        ));
    }

    // 2. 解析分辨率行（例如 `-Y 512 +X 1024`）。
    let res_end = bytes[pos..]
        .iter()
        .position(|&b| b == b'\n')
        .map(|rel| pos + rel)
        .ok_or_else(|| {
            RenderError::InvalidInput("missing resolution line in Radiance HDR".to_owned())
        })?;
    let res_line = std::str::from_utf8(
        bytes[pos..res_end]
            .strip_suffix(b"\r")
            .unwrap_or(&bytes[pos..res_end]),
    )
    .map_err(|_| RenderError::InvalidInput("non-UTF8 Radiance HDR resolution line".to_owned()))?;
    pos = res_end + 1;

    let parts: Vec<&str> = res_line.split_whitespace().collect();
    if parts.len() != 4 {
        return Err(RenderError::InvalidInput(format!(
            "invalid Radiance HDR resolution line: {res_line}"
        )));
    }
    let flip_y = match parts[0] {
        "-Y" => false,
        "+Y" => true,
        other => {
            return Err(RenderError::InvalidInput(format!(
                "unsupported Radiance HDR Y axis token: {other}"
            )));
        }
    };
    let height: u32 = parts[1].parse().map_err(|_| {
        RenderError::InvalidInput(format!("invalid Radiance HDR height: {}", parts[1]))
    })?;
    let flip_x = match parts[2] {
        "+X" => false,
        "-X" => true,
        other => {
            return Err(RenderError::InvalidInput(format!(
                "unsupported Radiance HDR X axis token: {other}"
            )));
        }
    };
    let width: u32 = parts[3].parse().map_err(|_| {
        RenderError::InvalidInput(format!("invalid Radiance HDR width: {}", parts[3]))
    })?;
    if width == 0 || height == 0 {
        return Err(RenderError::InvalidInput(
            "Radiance HDR dimensions must be non-zero".to_owned(),
        ));
    }

    let w = width as usize;
    let h = height as usize;
    let total = w
        .checked_mul(h)
        .ok_or_else(|| RenderError::InvalidInput("Radiance HDR pixel count overflow".to_owned()))?;
    let mut pixels = vec![[0.0_f32; 4]; total];
    let mut scanline = vec![[0u8; 4]; w];
    let inv_exposure = 1.0 / exposure;

    // 3. 逐扫描线解码（自适应 RLE 与非压缩兼容）。
    for y in 0..h {
        decode_rgbe_scanline(bytes, &mut pos, &mut scanline)?;
        let dst_y = if flip_y { h - 1 - y } else { y };
        for (x, &rgbe) in scanline.iter().enumerate() {
            let dst_x = if flip_x { w - 1 - x } else { x };
            let rgb = rgbe_to_linear_rgb(rgbe, inv_exposure);
            pixels[dst_y * w + dst_x] = [rgb[0], rgb[1], rgb[2], 1.0];
        }
    }

    Ok(clamp_dimensions(width, height, pixels))
}

/// 将线性 RGB 像素编码为标准 Radiance `.hdr`（非压缩 RGBE 扫描线，供测试与工具复用）。
#[must_use]
pub fn encode_hdr_bytes(width: u32, height: u32, rgb_pixels: &[[f32; 3]]) -> Vec<u8> {
    let header = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n");
    let mut out = Vec::with_capacity(header.len() + rgb_pixels.len() * 4);
    out.extend_from_slice(header.as_bytes());
    for &rgb in rgb_pixels {
        out.extend_from_slice(&linear_rgb_to_rgbe(rgb));
    }
    out
}

/// 将线性 RGB 像素编码为 OpenEXR half-float（`f16`）字节流（供测试与工具复用）。
pub fn encode_exr_f16_bytes(
    width: u32,
    height: u32,
    rgb_pixels: &[[f32; 3]],
) -> RenderResult<Vec<u8>> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgb_pixels.len() != w * h {
        return Err(RenderError::InvalidInput(
            "EXR encode pixel count does not match width * height".to_owned(),
        ));
    }

    let channels = SpecificChannels::rgb(|pos: Vec2<usize>| {
        let px = rgb_pixels[pos.1 * w + pos.0];
        (
            f16::from_f32(px[0]),
            f16::from_f32(px[1]),
            f16::from_f32(px[2]),
        )
    });
    let layer = Layer::new(
        (w, h),
        LayerAttributes::named("rgba"),
        Encoding::SMALL_FAST_LOSSLESS,
        channels,
    );
    let image = Image::from_layer(layer);
    let mut cursor = Cursor::new(Vec::new());
    image
        .write()
        .to_buffered(&mut cursor)
        .map_err(|err| RenderError::InvalidInput(format!("failed to encode EXR image: {err}")))?;
    Ok(cursor.into_inner())
}

fn decode_rgbe_scanline(
    bytes: &[u8],
    pos: &mut usize,
    scanline: &mut [[u8; 4]],
) -> RenderResult<()> {
    let width = scanline.len();
    if *pos + 4 > bytes.len() {
        return Err(RenderError::InvalidInput(
            "unexpected EOF in Radiance HDR scanline".to_owned(),
        ));
    }
    let header = [
        bytes[*pos],
        bytes[*pos + 1],
        bytes[*pos + 2],
        bytes[*pos + 3],
    ];

    // 检查现代自适应 RLE 标记（`[2, 2, w_hi, w_lo]`，宽度范围为 `8..=32767`）。
    let is_new_rle = (8..=0x7FFF).contains(&width)
        && header[0] == 2
        && header[1] == 2
        && (header[2] & 0x80) == 0
        && (((header[2] as usize) << 8) | (header[3] as usize)) == width;

    if !is_new_rle {
        let needed = width * 4;
        if *pos + needed > bytes.len() {
            return Err(RenderError::InvalidInput(
                "unexpected EOF in uncompressed Radiance HDR scanline".to_owned(),
            ));
        }
        for px in scanline.iter_mut() {
            *px = [
                bytes[*pos],
                bytes[*pos + 1],
                bytes[*pos + 2],
                bytes[*pos + 3],
            ];
            *pos += 4;
        }
        return Ok(());
    }

    *pos += 4;
    for ch in 0..4usize {
        let mut x = 0usize;
        while x < width {
            if *pos >= bytes.len() {
                return Err(RenderError::InvalidInput(
                    "unexpected EOF in RLE Radiance HDR channel".to_owned(),
                ));
            }
            let code = bytes[*pos];
            *pos += 1;
            if code > 128 {
                let run = (code - 128) as usize;
                if *pos >= bytes.len() || x + run > width {
                    return Err(RenderError::InvalidInput(
                        "corrupt RLE run in Radiance HDR scanline".to_owned(),
                    ));
                }
                let val = bytes[*pos];
                *pos += 1;
                for slot in &mut scanline[x..x + run] {
                    slot[ch] = val;
                }
                x += run;
            } else {
                let run = code as usize;
                if run == 0 || *pos + run > bytes.len() || x + run > width {
                    return Err(RenderError::InvalidInput(
                        "corrupt literal run in Radiance HDR scanline".to_owned(),
                    ));
                }
                for i in 0..run {
                    scanline[x + i][ch] = bytes[*pos + i];
                }
                *pos += run;
                x += run;
            }
        }
    }
    Ok(())
}

#[inline]
fn rgbe_to_linear_rgb(rgbe: [u8; 4], inv_exposure: f32) -> [f32; 3] {
    if rgbe[3] == 0 {
        return [0.0, 0.0, 0.0];
    }
    let exp = i32::from(rgbe[3]) - (128 + 8);
    let scale = 2.0_f32.powi(exp) * inv_exposure;
    sanitize_rgb([
        f32::from(rgbe[0]) * scale,
        f32::from(rgbe[1]) * scale,
        f32::from(rgbe[2]) * scale,
    ])
}

#[inline]
fn linear_rgb_to_rgbe(rgb: [f32; 3]) -> [u8; 4] {
    let clean = sanitize_rgb(rgb);
    let max_v = clean[0].max(clean[1]).max(clean[2]);
    if max_v < 1e-32 {
        return [0, 0, 0, 0];
    }
    let exp = max_v.log2().floor() as i32 + 1;
    let scale = 256.0 / 2.0_f32.powi(exp);
    let r = (clean[0] * scale).clamp(0.0, 255.0) as u8;
    let g = (clean[1] * scale).clamp(0.0, 255.0) as u8;
    let b = (clean[2] * scale).clamp(0.0, 255.0) as u8;
    let e = (exp + 128).clamp(1, 255) as u8;
    [r, g, b, e]
}

#[inline]
fn sanitize_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        if rgb[0].is_finite() && rgb[0] > 0.0 {
            rgb[0]
        } else {
            0.0
        },
        if rgb[1].is_finite() && rgb[1] > 0.0 {
            rgb[1]
        } else {
            0.0
        },
        if rgb[2].is_finite() && rgb[2] > 0.0 {
            rgb[2]
        } else {
            0.0
        },
    ]
}

/// 若源图尺寸超过 `2048x1024`，按等比例或分量上限箱式滤波降采样至上限以内。
fn clamp_dimensions(source_width: u32, source_height: u32, pixels: Vec<[f32; 4]>) -> HdriImage {
    if source_width <= MAX_HDRI_WIDTH && source_height <= MAX_HDRI_HEIGHT {
        return HdriImage {
            width: source_width,
            height: source_height,
            source_width,
            source_height,
            was_clamped: false,
            rgba_f32: pixels,
        };
    }

    let scale_x = f64::from(MAX_HDRI_WIDTH) / f64::from(source_width);
    let scale_y = f64::from(MAX_HDRI_HEIGHT) / f64::from(source_height);
    let scale = scale_x.min(scale_y);
    let dst_w = ((f64::from(source_width) * scale).round() as u32).clamp(1, MAX_HDRI_WIDTH);
    let dst_h = ((f64::from(source_height) * scale).round() as u32).clamp(1, MAX_HDRI_HEIGHT);

    let sw = source_width as usize;
    let sh = source_height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    let mut out = vec![[0.0_f32, 0.0, 0.0, 1.0]; dw * dh];
    for dy in 0..dh {
        let y0 = (dy * sh) / dh;
        let y1 = (((dy + 1) * sh) / dh).max(y0 + 1).min(sh);
        for dx in 0..dw {
            let x0 = (dx * sw) / dw;
            let x1 = (((dx + 1) * sw) / dw).max(x0 + 1).min(sw);
            let mut sum = [0.0_f64; 3];
            let mut count = 0u64;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let px = pixels[sy * sw + sx];
                    sum[0] += f64::from(px[0]);
                    sum[1] += f64::from(px[1]);
                    sum[2] += f64::from(px[2]);
                    count += 1;
                }
            }
            let inv = if count > 0 { 1.0 / (count as f64) } else { 0.0 };
            out[dy * dw + dx] = [
                (sum[0] * inv) as f32,
                (sum[1] * inv) as f32,
                (sum[2] * inv) as f32,
                1.0,
            ];
        }
    }

    HdriImage {
        width: dst_w,
        height: dst_h,
        source_width,
        source_height,
        was_clamped: true,
        rgba_f32: out,
    }
}
