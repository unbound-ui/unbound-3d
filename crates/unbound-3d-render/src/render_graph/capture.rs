use ash::vk;
use serde::{Deserialize, Serialize};

use crate::contract::pass_desc::CanvasFormat;
use crate::diagnostics::RenderDiagnosticsSnapshot;
use crate::error::{RenderError, RenderResult};
use crate::vk_helpers::GpuBuffer;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PassCaptureTarget {
    pub pass_name: String,
    pub canvas_name: Option<String>,
    pub array_layer: u32,
}

impl PassCaptureTarget {
    #[must_use]
    pub fn pass_canvas(pass_name: impl Into<String>, canvas_name: impl Into<String>) -> Self {
        Self {
            pass_name: pass_name.into(),
            canvas_name: Some(canvas_name.into()),
            array_layer: 0,
        }
    }

    #[must_use]
    pub fn primary_output(pass_name: impl Into<String>) -> Self {
        Self {
            pass_name: pass_name.into(),
            canvas_name: None,
            array_layer: 0,
        }
    }

    #[must_use]
    pub const fn with_array_layer(mut self, array_layer: u32) -> Self {
        self.array_layer = array_layer;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedCanvas {
    pub pass_name: String,
    pub canvas_name: String,
    pub format: CanvasFormat,
    pub width: u32,
    pub height: u32,
    pub array_layer: u32,
    pub bytes_per_pixel: u32,
    pub raw_bytes: Vec<u8>,
}

impl CapturedCanvas {
    #[must_use]
    pub const fn pixel_count(&self) -> usize {
        (self.width as usize).saturating_mul(self.height as usize)
    }

    #[must_use]
    pub fn as_rgba8(&self) -> Option<&[u8]> {
        match self.format {
            CanvasFormat::Rgba8Unorm | CanvasFormat::Rgba8Srgb => Some(&self.raw_bytes),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f32_samples(&self) -> Option<Vec<f32>> {
        match self.format {
            CanvasFormat::D32Float | CanvasFormat::D32FloatS8Uint | CanvasFormat::R32Float => {
                let mut out = Vec::with_capacity(self.pixel_count());
                for chunk in self.raw_bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*chunk));
                }
                Some(out)
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn as_rgba16f_f32(&self) -> Option<Vec<[f32; 4]>> {
        if self.format != CanvasFormat::Rgba16Float {
            return None;
        }
        let mut out = Vec::with_capacity(self.pixel_count());
        for chunk in self.raw_bytes.as_chunks::<8>().0 {
            let r = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            let g = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
            let b = f16_to_f32(u16::from_le_bytes([chunk[4], chunk[5]]));
            let a = f16_to_f32(u16::from_le_bytes([chunk[6], chunk[7]]));
            out.push([r, g, b, a]);
        }
        Some(out)
    }

    #[must_use]
    pub fn to_debug_rgba8(&self) -> Vec<u8> {
        let pixels = self.pixel_count();
        let mut rgba = Vec::with_capacity(pixels.saturating_mul(4));
        match self.format {
            CanvasFormat::Rgba8Unorm | CanvasFormat::Rgba8Srgb => {
                rgba.extend_from_slice(&self.raw_bytes);
            }
            CanvasFormat::Bgra8Unorm | CanvasFormat::Bgra8Srgb => {
                for px in self.raw_bytes.as_chunks::<4>().0 {
                    rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            }
            CanvasFormat::Rgba16Float => {
                for px in self.raw_bytes.as_chunks::<8>().0 {
                    let r = float_to_u8(f16_to_f32(u16::from_le_bytes([px[0], px[1]])));
                    let g = float_to_u8(f16_to_f32(u16::from_le_bytes([px[2], px[3]])));
                    let b = float_to_u8(f16_to_f32(u16::from_le_bytes([px[4], px[5]])));
                    let a = float_to_u8(f16_to_f32(u16::from_le_bytes([px[6], px[7]])));
                    rgba.extend_from_slice(&[r, g, b, a]);
                }
            }
            CanvasFormat::Rgba32Float => {
                for px in self.raw_bytes.as_chunks::<16>().0 {
                    let r = float_to_u8(f32::from_le_bytes([px[0], px[1], px[2], px[3]]));
                    let g = float_to_u8(f32::from_le_bytes([px[4], px[5], px[6], px[7]]));
                    let b = float_to_u8(f32::from_le_bytes([px[8], px[9], px[10], px[11]]));
                    let a = float_to_u8(f32::from_le_bytes([px[12], px[13], px[14], px[15]]));
                    rgba.extend_from_slice(&[r, g, b, a]);
                }
            }
            CanvasFormat::Rg16Float => {
                for px in self.raw_bytes.as_chunks::<4>().0 {
                    let r = float_to_u8(f16_to_f32(u16::from_le_bytes([px[0], px[1]])));
                    let g = float_to_u8(f16_to_f32(u16::from_le_bytes([px[2], px[3]])));
                    rgba.extend_from_slice(&[r, g, 0, 255]);
                }
            }
            CanvasFormat::Rg32Float => {
                for px in self.raw_bytes.as_chunks::<8>().0 {
                    let r = float_to_u8(f32::from_le_bytes([px[0], px[1], px[2], px[3]]));
                    let g = float_to_u8(f32::from_le_bytes([px[4], px[5], px[6], px[7]]));
                    rgba.extend_from_slice(&[r, g, 0, 255]);
                }
            }
            CanvasFormat::R16Float => {
                for px in self.raw_bytes.as_chunks::<2>().0 {
                    let v = float_to_u8(f16_to_f32(u16::from_le_bytes(*px)));
                    rgba.extend_from_slice(&[v, v, v, 255]);
                }
            }
            CanvasFormat::D32Float | CanvasFormat::D32FloatS8Uint | CanvasFormat::R32Float => {
                for px in self.raw_bytes.as_chunks::<4>().0 {
                    let v = float_to_u8(f32::from_le_bytes(*px));
                    rgba.extend_from_slice(&[v, v, v, 255]);
                }
            }
            CanvasFormat::R8Unorm => {
                for &v in &self.raw_bytes {
                    rgba.extend_from_slice(&[v, v, v, 255]);
                }
            }
            CanvasFormat::R32Uint => {
                for px in self.raw_bytes.as_chunks::<4>().0 {
                    let id = u32::from_le_bytes(*px);
                    let r = (id & 0xff) as u8;
                    let g = ((id >> 8) & 0xff) as u8;
                    let b = ((id >> 16) & 0xff) as u8;
                    rgba.extend_from_slice(&[r, g, b, 255]);
                }
            }
            CanvasFormat::D24UnormS8Uint => {
                for px in self.raw_bytes.as_chunks::<4>().0 {
                    let v = px[0];
                    rgba.extend_from_slice(&[v, v, v, 255]);
                }
            }
        }
        rgba
    }

    #[must_use]
    pub fn encode_ppm_p6(&self) -> Vec<u8> {
        let rgba = self.to_debug_rgba8();
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let mut out = Vec::with_capacity(header.len() + self.pixel_count().saturating_mul(3));
        out.extend_from_slice(header.as_bytes());
        for px in rgba.as_chunks::<4>().0 {
            out.extend_from_slice(&px[0..3]);
        }
        out
    }

    #[must_use]
    pub fn raw_bytes_hash_fnv1a(&self) -> u64 {
        fnv1a_64(&self.raw_bytes)
    }

    #[must_use]
    pub fn non_zero_rgb_pixel_count(&self) -> usize {
        self.to_debug_rgba8()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
            .count()
    }

    #[must_use]
    pub fn summary(&self) -> CapturedCanvasSummary {
        CapturedCanvasSummary {
            pass_name: self.pass_name.clone(),
            canvas_name: self.canvas_name.clone(),
            format: self.format,
            width: self.width,
            height: self.height,
            array_layer: self.array_layer,
            bytes_per_pixel: self.bytes_per_pixel,
            byte_len: self.raw_bytes.len(),
            raw_hash_fnv1a: self.raw_bytes_hash_fnv1a(),
            non_zero_rgb_pixels: self.non_zero_rgb_pixel_count(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedCanvasSummary {
    pub pass_name: String,
    pub canvas_name: String,
    pub format: CanvasFormat,
    pub width: u32,
    pub height: u32,
    pub array_layer: u32,
    pub bytes_per_pixel: u32,
    pub byte_len: usize,
    pub raw_hash_fnv1a: u64,
    pub non_zero_rgb_pixels: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedFrameSummary {
    pub diagnostics: RenderDiagnosticsSnapshot,
    pub captures: Vec<CapturedCanvasSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedFrameReport {
    pub diagnostics: RenderDiagnosticsSnapshot,
    pub captures: Vec<CapturedCanvas>,
}

impl CapturedFrameReport {
    #[must_use]
    pub fn find_capture(
        &self,
        pass_name: &str,
        canvas_name: Option<&str>,
    ) -> Option<&CapturedCanvas> {
        self.captures.iter().find(|cap| {
            cap.pass_name == pass_name
                && canvas_name.is_none_or(|expected| cap.canvas_name == expected)
        })
    }

    #[must_use]
    pub fn deterministic_summary(&self) -> CapturedFrameSummary {
        CapturedFrameSummary {
            diagnostics: self.diagnostics.without_timings(),
            captures: self.captures.iter().map(CapturedCanvas::summary).collect(),
        }
    }
}

pub struct PendingCaptureReadback {
    pub(crate) pass_name: String,
    pub(crate) canvas_name: String,
    pub(crate) format: CanvasFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) array_layer: u32,
    pub(crate) bytes_per_pixel: u32,
    pub(crate) staging: GpuBuffer,
}

impl PendingCaptureReadback {
    pub fn read_and_destroy(mut self, device: &ash::Device) -> RenderResult<CapturedCanvas> {
        let expected_bytes = usize::try_from(self.width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(self.height).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(self.bytes_per_pixel).ok()?))
            .ok_or_else(|| RenderError::InvalidInput("capture byte size overflow".to_owned()))?;
        let raw_bytes = self.staging.read_bytes(device, expected_bytes)?;
        self.staging.destroy(device);
        Ok(CapturedCanvas {
            pass_name: self.pass_name,
            canvas_name: self.canvas_name,
            format: self.format,
            width: self.width,
            height: self.height,
            array_layer: self.array_layer,
            bytes_per_pixel: self.bytes_per_pixel,
            raw_bytes,
        })
    }

    pub fn destroy(mut self, device: &ash::Device) {
        self.staging.destroy(device);
    }
}

pub fn canvas_capture_format_info(
    format: CanvasFormat,
) -> RenderResult<(vk::ImageAspectFlags, u32)> {
    match format {
        CanvasFormat::Rgba8Unorm
        | CanvasFormat::Rgba8Srgb
        | CanvasFormat::Bgra8Unorm
        | CanvasFormat::Bgra8Srgb => Ok((vk::ImageAspectFlags::COLOR, 4)),
        CanvasFormat::Rgba16Float => Ok((vk::ImageAspectFlags::COLOR, 8)),
        CanvasFormat::Rgba32Float => Ok((vk::ImageAspectFlags::COLOR, 16)),
        CanvasFormat::R16Float => Ok((vk::ImageAspectFlags::COLOR, 2)),
        CanvasFormat::R32Float => Ok((vk::ImageAspectFlags::COLOR, 4)),
        CanvasFormat::Rg16Float => Ok((vk::ImageAspectFlags::COLOR, 4)),
        CanvasFormat::Rg32Float => Ok((vk::ImageAspectFlags::COLOR, 8)),
        CanvasFormat::R8Unorm => Ok((vk::ImageAspectFlags::COLOR, 1)),
        CanvasFormat::R32Uint => Ok((vk::ImageAspectFlags::COLOR, 4)),
        CanvasFormat::D32Float | CanvasFormat::D32FloatS8Uint => {
            Ok((vk::ImageAspectFlags::DEPTH, 4))
        }
        CanvasFormat::D24UnormS8Uint => Err(RenderError::InvalidInput(
            "capturing D24UnormS8Uint directly is unsupported; use D32Float or D32FloatS8Uint"
                .to_owned(),
        )),
    }
}

#[inline]
fn float_to_u8(value: f32) -> u8 {
    if !value.is_finite() {
        return 0;
    }
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);

    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | (0xff << 23) | (frac << 13)
    } else {
        let e = exp + (127 - 15);
        sign | (e << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::{
        CapturedCanvas, CapturedFrameReport, PassCaptureTarget, canvas_capture_format_info,
        f16_to_f32,
    };
    use crate::contract::pass_desc::CanvasFormat;
    use crate::diagnostics::RenderDiagnosticsSnapshot;

    fn f32_to_f16(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mantissa = bits & 0x007F_FFFF;
        if exp <= 0 {
            if exp < -10 {
                return sign;
            }
            let m = (mantissa | 0x0080_0000) >> (14 - exp);
            sign | (m as u16)
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | ((mantissa >> 13) as u16)
        }
    }

    #[test]
    fn f16_decode_matches_f32_to_f16_for_standard_values() {
        for &val in &[0.0_f32, 0.25, 0.5, 1.0, -0.5, 2.5, 0.000_05] {
            let encoded = f32_to_f16(val);
            let decoded = f16_to_f32(encoded);
            assert!(
                (decoded - val).abs() < 1e-3,
                "f16 roundtrip mismatch for {val}: got {decoded}"
            );
        }
    }

    #[test]
    fn captured_canvas_decodes_depth_normal_mask_and_encodes_ppm() {
        let depth_vals = [0.0_f32, 0.5, 1.0, 0.25];
        let mut depth_bytes = Vec::new();
        for v in depth_vals {
            depth_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let depth_cap = CapturedCanvas {
            pass_name: "depth_prepass".to_owned(),
            canvas_name: "prepass_depth".to_owned(),
            format: CanvasFormat::D32Float,
            width: 2,
            height: 2,
            array_layer: 0,
            bytes_per_pixel: 4,
            raw_bytes: depth_bytes,
        };
        assert_eq!(depth_cap.as_f32_samples(), Some(depth_vals.to_vec()));
        assert_eq!(
            depth_cap.to_debug_rgba8(),
            vec![
                0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255, 64, 64, 64, 255,
            ]
        );
        assert_eq!(depth_cap.non_zero_rgb_pixel_count(), 3);
        let ppm = depth_cap.encode_ppm_p6();
        assert!(ppm.starts_with(b"P6\n2 2\n255\n"));
        assert_eq!(ppm.len(), b"P6\n2 2\n255\n".len() + 4 * 3);

        let mut normal_bytes = Vec::new();
        for c in [0.5_f32, 0.5, 1.0, 1.0] {
            normal_bytes.extend_from_slice(&f32_to_f16(c).to_le_bytes());
        }
        let normal_cap = CapturedCanvas {
            pass_name: "depth_prepass".to_owned(),
            canvas_name: "prepass_normal".to_owned(),
            format: CanvasFormat::Rgba16Float,
            width: 1,
            height: 1,
            array_layer: 0,
            bytes_per_pixel: 8,
            raw_bytes: normal_bytes,
        };
        let decoded = normal_cap.as_rgba16f_f32().expect("rgba16f decode");
        assert_eq!(decoded.len(), 1);
        assert!((decoded[0][2] - 1.0).abs() < 1e-3);
        assert_eq!(normal_cap.to_debug_rgba8(), vec![128, 128, 255, 255]);

        let mask_cap = CapturedCanvas {
            pass_name: "mask_pass".to_owned(),
            canvas_name: "silhouette_mask".to_owned(),
            format: CanvasFormat::R8Unorm,
            width: 2,
            height: 1,
            array_layer: 0,
            bytes_per_pixel: 1,
            raw_bytes: vec![0, 200],
        };
        assert_eq!(
            mask_cap.to_debug_rgba8(),
            vec![0, 0, 0, 255, 200, 200, 200, 255]
        );

        let report = CapturedFrameReport {
            diagnostics: RenderDiagnosticsSnapshot {
                cpu_record_time_us: 1234,
                ..RenderDiagnosticsSnapshot::default()
            },
            captures: vec![depth_cap, normal_cap, mask_cap],
        };
        assert!(
            report
                .find_capture("depth_prepass", Some("prepass_normal"))
                .is_some()
        );
        assert!(report.find_capture("mask_pass", None).is_some());
        let summary = report.deterministic_summary();
        assert_eq!(summary.diagnostics.cpu_record_time_us, 0);
        assert_eq!(summary.captures.len(), 3);

        assert!(canvas_capture_format_info(CanvasFormat::D32Float).is_ok());
        assert!(canvas_capture_format_info(CanvasFormat::D24UnormS8Uint).is_err());

        let target = PassCaptureTarget::pass_canvas("csm", "shadow").with_array_layer(2);
        assert_eq!(target.array_layer, 2);
    }
}
