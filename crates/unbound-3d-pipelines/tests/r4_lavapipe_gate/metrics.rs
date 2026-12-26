use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Serialize;
use unbound_3d_core::{Aabb, MeshData, PbrMaterial, PbrVertex, Submesh};

#[derive(Debug, Clone, Serialize)]
pub struct R4GateReport {
    pub schema_version: u32,
    pub resolution: [u32; 2],
    pub device_name: String,
    pub validation_enabled: bool,
    pub sync_validation_enabled: bool,
    pub vvl_error_count: usize,
    pub vvl_warning_count: usize,
    pub zero_unbound_engine_dep: bool,
    pub gates: R4GatesReport,
    pub total_elapsed_ms: u64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct R4GatesReport {
    pub gate1_ibl: Gate1IblMetrics,
    pub gate2_probes: Gate2ProbesMetrics,
    pub gate3_hiz_ssr: Gate3HizSsrMetrics,
    pub gate4_taa: Gate4TaaMetrics,
    pub gate5_vvl_inspect: Gate5VvlInspectMetrics,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gate1IblMetrics {
    pub white_furnace_means: BTreeMap<String, f32>,
    pub prefilter_mip_variances: Vec<f32>,
    pub hot_swap_cycles: u32,
    pub vram_leak_bytes: u64,
    pub nan_inf_count: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gate2ProbesMetrics {
    pub obb_parallax_delta: f32,
    pub top2_fallback_ok: bool,
    pub sh9_trilinear_max_step: f32,
    pub mixed_pbr_toon_ok: bool,
    pub nan_inf_count: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gate3HizSsrMetrics {
    pub hiz_conservative_violations: usize,
    pub ssr_roi_hit_rate: f32,
    pub ssr_roi_color_delta: f32,
    pub first_frame_history_invalid_ok: bool,
    pub hiz_vs_linear_binary_mae: f32,
    pub nan_inf_count: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gate4TaaMetrics {
    pub frames: usize,
    pub taa_rmse_frame_1: f32,
    pub taa_rmse_frame_n: f32,
    pub taa_rmse_ratio: f32,
    pub last_two_frame_delta: f32,
    pub camera_cut_ghost_delta: f32,
    pub reactive_mask_ghost_reduction: f32,
    pub fxaa_smaa_skipped: bool,
    pub nan_inf_count: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gate5VvlInspectMetrics {
    pub inspected_canvases: Vec<String>,
    pub nan_inf_count: usize,
    pub elapsed_ms: u64,
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut m = frac;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

pub fn decode_rgba16f_rgb(raw: &[u8]) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(raw.len() / 8);
    for px in raw.as_chunks::<8>().0 {
        let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
        let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
        let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
        out.push([r, g, b]);
    }
    out
}

pub fn count_non_finite_rgba(pixels: &[[f32; 4]]) -> usize {
    pixels
        .iter()
        .filter(|px| !px.iter().all(|v| v.is_finite()))
        .count()
}

pub fn count_non_finite_rgb(pixels: &[[f32; 3]]) -> usize {
    pixels
        .iter()
        .filter(|px| !px.iter().all(|v| v.is_finite()))
        .count()
}

pub fn rgb_rmse(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0_f64;
    for (pa, pb) in a.iter().zip(b.iter()) {
        for c in 0..3 {
            let d = f64::from(pa[c] - pb[c]);
            sum_sq += d * d;
        }
    }
    (sum_sq / (a.len() as f64 * 3.0)).sqrt() as f32
}

pub fn build_front_quad_mesh(material: PbrMaterial) -> MeshData {
    let vertices = vec![
        PbrVertex {
            position: [-1.5, -1.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [1.5, -1.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [1.5, 1.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [-1.5, 1.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData::new(
        vertices,
        indices,
        vec![Submesh {
            index_offset: 0,
            index_count: 6,
            material_index: 0,
            bounds: Some(Aabb {
                min: [-1.5, -1.5, -0.01],
                max: [1.5, 1.5, 0.01],
            }),
        }],
        vec![material],
    )
}

pub fn build_uv_sphere_mesh(
    radius: f32,
    stacks: u32,
    slices: u32,
    material: PbrMaterial,
) -> MeshData {
    let mut vertices = Vec::with_capacity(((stacks + 1) * (slices + 1)) as usize);
    let mut indices = Vec::with_capacity((stacks * slices * 6) as usize);

    for st in 0..=stacks {
        let v = st as f32 / stacks as f32;
        let phi = v * core::f32::consts::PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for sl in 0..=slices {
            let u = sl as f32 / slices as f32;
            let theta = u * core::f32::consts::TAU;
            let sin_theta = theta.sin();
            let cos_theta = theta.cos();
            let nx = sin_phi * cos_theta;
            let ny = cos_phi;
            let nz = sin_phi * sin_theta;
            let tx = -sin_theta;
            let tz = cos_theta;
            vertices.push(PbrVertex {
                position: [nx * radius, ny * radius, nz * radius],
                normal: [nx, ny, nz],
                tangent: [tx, 0.0, tz, 1.0],
                uv0: [u, v],
                color: [1.0, 1.0, 1.0],
                pad: 0.0,
            });
        }
    }

    let stride = slices + 1;
    for st in 0..stacks {
        for sl in 0..slices {
            let a = st * stride + sl;
            let b = (st + 1) * stride + sl;
            let c = (st + 1) * stride + (sl + 1);
            let d = st * stride + (sl + 1);
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let index_count = indices.len() as u32;
    MeshData::new(
        vertices,
        indices,
        vec![Submesh {
            index_offset: 0,
            index_count,
            material_index: 0,
            bounds: Some(Aabb {
                min: [-radius, -radius, -radius],
                max: [radius, radius, radius],
            }),
        }],
        vec![material],
    )
}

pub fn build_quad_verts(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
) -> (Vec<PbrVertex>, Vec<u32>) {
    let verts = vec![
        PbrVertex {
            position: p0,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: p1,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: p2,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: p3,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
    ];
    (verts, vec![0, 1, 2, 0, 2, 3])
}

pub fn write_report_json(report: &R4GateReport) -> PathBuf {
    let report_path = std::env::var("UNBOUND_R4_GATE_REPORT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/r4_lavapipe_gate_report.json")
        });
    if let Some(parent) = report_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(report).expect("serialize R4GateReport");
    std::fs::write(&report_path, json).expect("write R4GateReport JSON");
    report_path
}
