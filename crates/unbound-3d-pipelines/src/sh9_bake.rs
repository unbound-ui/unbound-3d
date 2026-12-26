//! CPU analytical/cubemap SH9 Light Probe baker, 3D Uniform Grid trilinear reference sampler,
//! and Bindless SSBO upload helper (`create_storage_buffer_from_slice`).

use glam::Vec3;
use unbound_3d_render::sh9::{
    GpuSh9Probe, GpuSh9VolumeDesc, SH_C0, SH_C1, SH_C2_XX, SH_C2_XY, SH_C2_ZZ,
    SH9_VOLUME_FLAG_ENABLED, Sh9VolumeDescInput, Sh9VolumeValidationError,
};
use unbound_3d_render::{BindlessBufferHandle, RenderError, RenderResult, VulkanBindlessPool};

const PI: f32 = core::f32::consts::PI;

// Ramamoorthi-Hanrahan Lambertian cosine convolution factors.
const COS_A0: f32 = PI;
const COS_A1: f32 = 2.0 * PI / 3.0;
const COS_A2: f32 = PI / 4.0;

/// Maps cubemap `(face, u, v)` (`u, v in [-1, 1]`) to a right-handed Y-up unit direction.
///
/// Strictly aligned with `ibl.rs::cubemap_face_dir` and `ibl_sh9_reduce.comp.slang`.
#[must_use]
pub fn cubemap_face_dir(face: u32, u: f32, v: f32) -> Vec3 {
    let dir = match face {
        0 => Vec3::new(1.0, -v, -u),  // +X
        1 => Vec3::new(-1.0, -v, u),  // -X
        2 => Vec3::new(u, 1.0, v),    // +Y
        3 => Vec3::new(u, -1.0, -v),  // -Y
        4 => Vec3::new(u, -v, 1.0),   // +Z
        _ => Vec3::new(-u, -v, -1.0), // -Z
    };
    if dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        Vec3::Y
    }
}

/// Projects an analytical directional radiance field `sample_radiance(dir) -> [r, g, b]`
/// onto L2 SH9 irradiance coefficients using solid-angle weighted cubemap integration.
///
/// Output coefficients are pre-convolved with `(A0, A1, A2)` and match `ibl_sh9_reduce.comp.slang`.
#[must_use]
pub fn bake_sh9_probe_from_radiance_fn<F>(face_size: u32, sample_radiance: F) -> GpuSh9Probe
where
    F: Fn(Vec3) -> [f32; 3],
{
    let n = face_size.max(8);
    let inv_size = 1.0_f64 / f64::from(n);
    let texel_area = 4.0_f64 * inv_size * inv_size;

    let mut r01 = [0.0_f64; 4];
    let mut r2a = [0.0_f64; 4];
    let mut g01 = [0.0_f64; 4];
    let mut g2a = [0.0_f64; 4];
    let mut b01 = [0.0_f64; 4];
    let mut b2a = [0.0_f64; 4];
    let mut rgb8 = [0.0_f64; 3];
    let mut total_w = 0.0_f64;

    for face in 0..6u32 {
        for y in 0..n {
            let v = ((f64::from(y) + 0.5) * inv_size * 2.0 - 1.0) as f32;
            for x in 0..n {
                let u = ((f64::from(x) + 0.5) * inv_size * 2.0 - 1.0) as f32;
                let dir = cubemap_face_dir(face, u, v);
                let r2 = 1.0_f64 + f64::from(u) * f64::from(u) + f64::from(v) * f64::from(v);
                let d_omega = texel_area / (r2 * r2.sqrt());

                let raw = sample_radiance(dir);
                let rad = [
                    sanitize_non_negative(raw[0]),
                    sanitize_non_negative(raw[1]),
                    sanitize_non_negative(raw[2]),
                ];

                let dx = f64::from(dir.x);
                let dy = f64::from(dir.y);
                let dz = f64::from(dir.z);

                let y01 = [
                    f64::from(SH_C0) * d_omega,
                    f64::from(SH_C1) * dy * d_omega,
                    f64::from(SH_C1) * dz * d_omega,
                    f64::from(SH_C1) * dx * d_omega,
                ];
                let y2a = [
                    f64::from(SH_C2_XY) * dx * dy * d_omega,
                    f64::from(SH_C2_XY) * dy * dz * d_omega,
                    f64::from(SH_C2_ZZ) * (3.0 * dz * dz - 1.0) * d_omega,
                    f64::from(SH_C2_XY) * dx * dz * d_omega,
                ];
                let y2_8 = f64::from(SH_C2_XX) * (dx * dx - dy * dy) * d_omega;

                for i in 0..4 {
                    r01[i] += rad[0] * y01[i];
                    r2a[i] += rad[0] * y2a[i];
                    g01[i] += rad[1] * y01[i];
                    g2a[i] += rad[1] * y2a[i];
                    b01[i] += rad[2] * y01[i];
                    b2a[i] += rad[2] * y2a[i];
                }
                rgb8[0] += rad[0] * y2_8;
                rgb8[1] += rad[1] * y2_8;
                rgb8[2] += rad[2] * y2_8;
                total_w += d_omega;
            }
        }
    }

    let norm = (4.0 * core::f64::consts::PI) / total_w.max(1e-12);
    let conv01 = [
        f64::from(COS_A0) * norm,
        f64::from(COS_A1) * norm,
        f64::from(COS_A1) * norm,
        f64::from(COS_A1) * norm,
    ];
    let conv2 = f64::from(COS_A2) * norm;

    GpuSh9Probe {
        r_l0_l1: [
            (r01[0] * conv01[0]) as f32,
            (r01[1] * conv01[1]) as f32,
            (r01[2] * conv01[2]) as f32,
            (r01[3] * conv01[3]) as f32,
        ],
        r_l2_a: [
            (r2a[0] * conv2) as f32,
            (r2a[1] * conv2) as f32,
            (r2a[2] * conv2) as f32,
            (r2a[3] * conv2) as f32,
        ],
        g_l0_l1: [
            (g01[0] * conv01[0]) as f32,
            (g01[1] * conv01[1]) as f32,
            (g01[2] * conv01[2]) as f32,
            (g01[3] * conv01[3]) as f32,
        ],
        g_l2_a: [
            (g2a[0] * conv2) as f32,
            (g2a[1] * conv2) as f32,
            (g2a[2] * conv2) as f32,
            (g2a[3] * conv2) as f32,
        ],
        b_l0_l1: [
            (b01[0] * conv01[0]) as f32,
            (b01[1] * conv01[1]) as f32,
            (b01[2] * conv01[2]) as f32,
            (b01[3] * conv01[3]) as f32,
        ],
        b_l2_a: [
            (b2a[0] * conv2) as f32,
            (b2a[1] * conv2) as f32,
            (b2a[2] * conv2) as f32,
            (b2a[3] * conv2) as f32,
        ],
        rgb_l2_8_validity: [
            (rgb8[0] * conv2) as f32,
            (rgb8[1] * conv2) as f32,
            (rgb8[2] * conv2) as f32,
            1.0,
        ],
    }
}

/// Projects 6 pre-rendered RGB cubemap faces (`+X, -X, +Y, -Y, +Z, -Z`) of resolution `face_size x face_size`
/// into a 112-byte [`GpuSh9Probe`].
pub fn bake_sh9_probe_from_cubemap_faces(
    face_size: u32,
    faces: &[&[[f32; 3]]; 6],
) -> Result<GpuSh9Probe, Sh9VolumeValidationError> {
    if face_size == 0 {
        return Err(Sh9VolumeValidationError::InvalidCubemapInput {
            reason: "face_size must be >= 1",
        });
    }
    let expected_len = (face_size as usize).checked_mul(face_size as usize).ok_or(
        Sh9VolumeValidationError::InvalidCubemapInput {
            reason: "face_size^2 overflowed usize",
        },
    )?;
    for face in faces {
        if face.len() != expected_len {
            return Err(Sh9VolumeValidationError::InvalidCubemapInput {
                reason: "each cubemap face slice must have length face_size * face_size",
            });
        }
    }

    let n = face_size;
    let inv_size = 1.0_f64 / f64::from(n);
    let texel_area = 4.0_f64 * inv_size * inv_size;

    let mut r01 = [0.0_f64; 4];
    let mut r2a = [0.0_f64; 4];
    let mut g01 = [0.0_f64; 4];
    let mut g2a = [0.0_f64; 4];
    let mut b01 = [0.0_f64; 4];
    let mut b2a = [0.0_f64; 4];
    let mut rgb8 = [0.0_f64; 3];
    let mut total_w = 0.0_f64;

    for (face_idx, face_pixels) in faces.iter().enumerate() {
        for y in 0..n {
            let v = ((f64::from(y) + 0.5) * inv_size * 2.0 - 1.0) as f32;
            for x in 0..n {
                let u = ((f64::from(x) + 0.5) * inv_size * 2.0 - 1.0) as f32;
                let dir = cubemap_face_dir(face_idx as u32, u, v);
                let r2 = 1.0_f64 + f64::from(u) * f64::from(u) + f64::from(v) * f64::from(v);
                let d_omega = texel_area / (r2 * r2.sqrt());

                let raw = face_pixels[(y * n + x) as usize];
                let rad = [
                    sanitize_non_negative(raw[0]),
                    sanitize_non_negative(raw[1]),
                    sanitize_non_negative(raw[2]),
                ];

                let dx = f64::from(dir.x);
                let dy = f64::from(dir.y);
                let dz = f64::from(dir.z);

                let y01 = [
                    f64::from(SH_C0) * d_omega,
                    f64::from(SH_C1) * dy * d_omega,
                    f64::from(SH_C1) * dz * d_omega,
                    f64::from(SH_C1) * dx * d_omega,
                ];
                let y2a = [
                    f64::from(SH_C2_XY) * dx * dy * d_omega,
                    f64::from(SH_C2_XY) * dy * dz * d_omega,
                    f64::from(SH_C2_ZZ) * (3.0 * dz * dz - 1.0) * d_omega,
                    f64::from(SH_C2_XY) * dx * dz * d_omega,
                ];
                let y2_8 = f64::from(SH_C2_XX) * (dx * dx - dy * dy) * d_omega;

                for i in 0..4 {
                    r01[i] += rad[0] * y01[i];
                    r2a[i] += rad[0] * y2a[i];
                    g01[i] += rad[1] * y01[i];
                    g2a[i] += rad[1] * y2a[i];
                    b01[i] += rad[2] * y01[i];
                    b2a[i] += rad[2] * y2a[i];
                }
                rgb8[0] += rad[0] * y2_8;
                rgb8[1] += rad[1] * y2_8;
                rgb8[2] += rad[2] * y2_8;
                total_w += d_omega;
            }
        }
    }

    let norm = (4.0 * core::f64::consts::PI) / total_w.max(1e-12);
    let conv01 = [
        f64::from(COS_A0) * norm,
        f64::from(COS_A1) * norm,
        f64::from(COS_A1) * norm,
        f64::from(COS_A1) * norm,
    ];
    let conv2 = f64::from(COS_A2) * norm;

    Ok(GpuSh9Probe {
        r_l0_l1: [
            (r01[0] * conv01[0]) as f32,
            (r01[1] * conv01[1]) as f32,
            (r01[2] * conv01[2]) as f32,
            (r01[3] * conv01[3]) as f32,
        ],
        r_l2_a: [
            (r2a[0] * conv2) as f32,
            (r2a[1] * conv2) as f32,
            (r2a[2] * conv2) as f32,
            (r2a[3] * conv2) as f32,
        ],
        g_l0_l1: [
            (g01[0] * conv01[0]) as f32,
            (g01[1] * conv01[1]) as f32,
            (g01[2] * conv01[2]) as f32,
            (g01[3] * conv01[3]) as f32,
        ],
        g_l2_a: [
            (g2a[0] * conv2) as f32,
            (g2a[1] * conv2) as f32,
            (g2a[2] * conv2) as f32,
            (g2a[3] * conv2) as f32,
        ],
        b_l0_l1: [
            (b01[0] * conv01[0]) as f32,
            (b01[1] * conv01[1]) as f32,
            (b01[2] * conv01[2]) as f32,
            (b01[3] * conv01[3]) as f32,
        ],
        b_l2_a: [
            (b2a[0] * conv2) as f32,
            (b2a[1] * conv2) as f32,
            (b2a[2] * conv2) as f32,
            (b2a[3] * conv2) as f32,
        ],
        rgb_l2_8_validity: [
            (rgb8[0] * conv2) as f32,
            (rgb8[1] * conv2) as f32,
            (rgb8[2] * conv2) as f32,
            1.0,
        ],
    })
}

/// Bakes a complete 3D Uniform Grid volume on the CPU in X-major, row-minor order.
pub fn bake_sh9_volume_cpu<F>(
    input: &Sh9VolumeDescInput,
    bake_at: F,
) -> Result<(GpuSh9VolumeDesc, Vec<GpuSh9Probe>), Sh9VolumeValidationError>
where
    F: Fn(Vec3, [u32; 3]) -> GpuSh9Probe,
{
    let desc = GpuSh9VolumeDesc::try_from_input(input)?;
    let [nx, ny, nz] = desc.grid_dims;
    let mut probes = Vec::with_capacity(desc.probe_count());
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let pos = desc.probe_world_position(ix, iy, iz);
                let probe = bake_at(pos, [ix, iy, iz]);
                if !probe.is_finite() {
                    return Err(Sh9VolumeValidationError::NonFiniteProbe {
                        index: probes.len(),
                    });
                }
                probes.push(probe);
            }
        }
    }
    Ok((desc, probes))
}

/// Computes the smooth `[0.0, 1.0]` inclusion and edge-fade weight of `world_pos` inside a volume AABB.
///
/// Matches `unbound.gi_sh9_volume::sh9_volume_edge_weight` identically.
#[must_use]
pub fn sh9_volume_edge_weight_cpu(desc: &GpuSh9VolumeDesc, world_pos: Vec3) -> f32 {
    if (desc.flags & SH9_VOLUME_FLAG_ENABLED) == 0 {
        return 0.0;
    }
    if desc.grid_dims[0] == 0 || desc.grid_dims[1] == 0 || desc.grid_dims[2] == 0 {
        return 0.0;
    }

    let mut min_dist = f32::MAX;
    let mut has_bounded_axis = false;
    let pos = world_pos.to_array();

    for axis in 0..3 {
        if desc.grid_dims[axis] > 1 && desc.inv_cell_size[axis] > 1e-8 {
            let extent = ((desc.grid_dims[axis] - 1) as f32) / desc.inv_cell_size[axis];
            let rel = pos[axis] - desc.aabb_min[axis];
            min_dist = min_dist.min(rel.min(extent - rel));
            has_bounded_axis = true;
        }
    }

    if !has_bounded_axis {
        return 1.0;
    }
    if min_dist < 0.0 {
        return 0.0;
    }
    if desc.blend_distance <= 1e-6 {
        return 1.0;
    }
    (min_dist / desc.blend_distance).clamp(0.0, 1.0)
}

/// CPU reference implementation of O(1) 3D Grid trilinear + validity + backface anti-leak SH9 sampling.
///
/// Mirrors `unbound.gi_sh9_volume::sample_sh9_volume` identically for deterministic verification.
#[must_use]
pub fn sample_sh9_volume_cpu(
    desc: &GpuSh9VolumeDesc,
    probes: &[GpuSh9Probe],
    world_pos: Vec3,
    world_normal: Vec3,
    sky_fallback: GpuSh9Probe,
) -> GpuSh9Probe {
    let edge_w = sh9_volume_edge_weight_cpu(desc, world_pos);
    if edge_w <= 1e-6 {
        return sky_fallback;
    }

    let n = if world_normal.length_squared() > 1e-12 {
        world_normal.normalize()
    } else {
        Vec3::Y
    };

    let max_u = [
        desc.grid_dims[0].saturating_sub(1),
        desc.grid_dims[1].saturating_sub(1),
        desc.grid_dims[2].saturating_sub(1),
    ];
    let max_coord = Vec3::new(max_u[0] as f32, max_u[1] as f32, max_u[2] as f32);
    let grid_pos = ((world_pos - Vec3::from_array(desc.aabb_min))
        * Vec3::from_array(desc.inv_cell_size))
    .clamp(Vec3::ZERO, max_coord);

    let idx0 = [
        (grid_pos.x.floor() as u32).min(max_u[0]),
        (grid_pos.y.floor() as u32).min(max_u[1]),
        (grid_pos.z.floor() as u32).min(max_u[2]),
    ];
    let idx1 = [
        (idx0[0] + 1).min(max_u[0]),
        (idx0[1] + 1).min(max_u[1]),
        (idx0[2] + 1).min(max_u[2]),
    ];
    let frac = Vec3::new(
        (grid_pos.x - idx0[0] as f32).clamp(0.0, 1.0),
        (grid_pos.y - idx0[1] as f32).clamp(0.0, 1.0),
        (grid_pos.z - idx0[2] as f32).clamp(0.0, 1.0),
    );

    let mut accum = GpuSh9Probe::invalid();
    let mut total_weight = 0.0_f32;
    let mut nearest_valid: Option<(f32, GpuSh9Probe)> = None;

    for dz in 0..2u32 {
        let cz = if dz == 0 { idx0[2] } else { idx1[2] };
        let wz = if dz == 0 { 1.0 - frac.z } else { frac.z };
        for dy in 0..2u32 {
            let cy = if dy == 0 { idx0[1] } else { idx1[1] };
            let wy = if dy == 0 { 1.0 - frac.y } else { frac.y };
            for dx in 0..2u32 {
                let cx = if dx == 0 { idx0[0] } else { idx1[0] };
                let wx = if dx == 0 { 1.0 - frac.x } else { frac.x };

                let Some(flat) = desc.probe_index(cx, cy, cz) else {
                    continue;
                };
                let Some(&p) = probes.get(flat) else {
                    continue;
                };
                let validity = p.validity().clamp(0.0, 1.0);
                if validity <= 1e-5 {
                    continue;
                }

                let probe_pos = desc.probe_world_position(cx, cy, cz);
                let to_probe = probe_pos - world_pos;
                let dist_sq = to_probe.length_squared();

                if nearest_valid.is_none_or(|(best, _)| dist_sq < best) {
                    nearest_valid = Some((dist_sq, p));
                }

                let backface_w = if dist_sq < 1e-6 {
                    1.0
                } else {
                    let dir_to_probe = to_probe / dist_sq.sqrt();
                    let wrap = ((n.dot(dir_to_probe) + 1.0) * 0.5).max(0.0);
                    wrap * wrap
                };

                let w = (wx * wy * wz) * validity * backface_w;
                if w > 0.0 {
                    accum = accum.add(&p.scale(w));
                    total_weight += w;
                }
            }
        }
    }

    let resolved = if total_weight > 1e-5 {
        accum.scale(1.0 / total_weight).with_validity(1.0)
    } else if let Some((_, nearest)) = nearest_valid {
        nearest.with_validity(1.0)
    } else {
        return sky_fallback;
    };

    if edge_w < 1.0 - 1e-5 {
        sky_fallback.lerp(&resolved, edge_w)
    } else {
        resolved
    }
}

/// Blends multiple overlapping SH9 volumes sorted by `(priority DESC, edge_fade)`,
/// filling any remaining weight with `sky_fallback`.
#[must_use]
pub fn sample_sh9_volumes_multi_cpu(
    volumes: &[(&GpuSh9VolumeDesc, &[GpuSh9Probe])],
    world_pos: Vec3,
    world_normal: Vec3,
    sky_fallback: GpuSh9Probe,
) -> GpuSh9Probe {
    let mut ordered: Vec<usize> = (0..volumes.len()).collect();
    ordered.sort_by(|&a, &b| volumes[b].0.priority.cmp(&volumes[a].0.priority));

    let mut accum = GpuSh9Probe::invalid();
    let mut remaining = 1.0_f32;

    for idx in ordered {
        if remaining <= 1e-5 {
            break;
        }
        let (desc, probes) = volumes[idx];
        let edge_w = sh9_volume_edge_weight_cpu(desc, world_pos);
        if edge_w <= 1e-6 {
            continue;
        }
        let mut inner_desc = *desc;
        inner_desc.blend_distance = 0.0;
        let sampled =
            sample_sh9_volume_cpu(&inner_desc, probes, world_pos, world_normal, sky_fallback);
        let contrib = remaining * edge_w;
        accum = accum.add(&sampled.scale(contrib));
        remaining -= contrib;
    }

    if remaining > 1e-5 {
        accum = accum.add(&sky_fallback.scale(remaining));
    }
    accum.with_validity(1.0)
}

/// Handle to a baked SH9 Light Probe volume uploaded into [`VulkanBindlessPool`] `STORAGE_BUFFER[]`.
#[derive(Clone, Copy, Debug)]
pub struct UploadedSh9Volume {
    /// GPU descriptor with `probe_buffer_handle` populated.
    pub desc: GpuSh9VolumeDesc,
    /// Bindless storage buffer handle holding the packed `GpuSh9Probe` array.
    pub probe_buffer: BindlessBufferHandle,
    /// Number of probes uploaded in the buffer.
    pub probe_count: usize,
}

impl UploadedSh9Volume {
    /// Schedules deferred destruction of the underlying Bindless storage buffer.
    pub fn destroy(self, pool: &mut VulkanBindlessPool) -> RenderResult<()> {
        pool.destroy_storage_buffer(self.probe_buffer)
    }
}

/// Validates and uploads an SH9 probe volume into the Bindless `STORAGE_BUFFER[]` pool
/// via [`VulkanBindlessPool::create_storage_buffer_from_slice`].
pub fn upload_sh9_volume(
    pool: &mut VulkanBindlessPool,
    input: &Sh9VolumeDescInput,
    probes: &[GpuSh9Probe],
) -> RenderResult<UploadedSh9Volume> {
    let mut desc = GpuSh9VolumeDesc::try_from_input(input)
        .map_err(|err| RenderError::InvalidInput(err.to_string()))?;
    desc.validate_probes(probes)
        .map_err(|err| RenderError::InvalidInput(err.to_string()))?;

    let probe_buffer = pool.create_storage_buffer_from_slice(probes)?;
    desc.probe_buffer_handle = probe_buffer.raw();

    Ok(UploadedSh9Volume {
        desc,
        probe_buffer,
        probe_count: probes.len(),
    })
}

#[inline]
fn sanitize_non_negative(v: f32) -> f64 {
    if v.is_finite() && v > 0.0 {
        f64::from(v)
    } else {
        0.0
    }
}
