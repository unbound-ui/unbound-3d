//! Reflection Probes core GPU layout, CPU reference OBB math, and zero-race pool.
//!
//! Implements the 96-byte `GpuReflectionProbe` record (`6 x float4`, std430-aligned
//! and immune to `-matrix-layout-column-major`), Fail-Fast descriptor validation,
//! CPU reference OBB box projection and Top-2 priority blending matching
//! `unbound/gi_reflection_probe.slang`, and `ReflectionProbePool` with zero-race
//! hot-swap (`replace_cubemap` + fresh SSBO allocation + `FrameGeneration` deferred
//! reclamation).

use std::collections::HashMap;
use std::mem::{align_of, offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};
use unbound_3d_render::vk_helpers::{DeviceContext, GpuImage};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessCubemapHandle, BindlessResourcePool, BindlessSamplerDesc,
    BindlessSamplerHandle, FrameGeneration, RenderError, RenderResult, VulkanBindlessPool,
};

/// Probe is active and eligible for shading evaluation.
pub const PROBE_FLAG_ENABLED: u32 = 1 << 0;
/// Apply OBB box-projection parallax correction to the reflection vector.
pub const PROBE_FLAG_BOX_PROJECTION: u32 = 1 << 1;
/// Probe has infinite spatial extent (weight = 1.0 everywhere, no box projection).
pub const PROBE_FLAG_INFINITE: u32 = 1 << 2;

/// Default reflection probe pool capacity before clamping to the Bindless cubemap budget.
pub const DEFAULT_MAX_REFLECTION_PROBES: u32 = 64;

/// Number of Bindless cubemap slots reserved for global sky/IBL environments.
const RESERVED_GLOBAL_IBL_CUBEMAPS: u32 = 2;

/// 96-byte GPU reflection probe record (`6 x float4`, std430-aligned).
///
/// Matches `unbound.gi_reflection_probe::GpuReflectionProbe` byte-for-byte.
/// The rigid world-to-local inverse transform is stored as three explicit `float4`
/// rows (`inv_row0..2`) rather than a `float3x4` matrix so the ABI is invariant
/// under `-matrix-layout-column-major`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuReflectionProbe {
    /// Row 0 of rigid world-to-local inverse transform: xyz = R^T[0] (orthonormal), w = t_inv.x.
    pub inv_row0: [f32; 4],
    /// Row 1 of rigid world-to-local inverse transform: xyz = R^T[1] (orthonormal), w = t_inv.y.
    pub inv_row1: [f32; 4],
    /// Row 2 of rigid world-to-local inverse transform: xyz = R^T[2] (orthonormal), w = t_inv.z.
    pub inv_row2: [f32; 4],
    /// Local-space OBB half-extents (xyz, meters > 0) and interior fade distance (w, meters >= 0).
    pub half_extents_blend: [f32; 4],
    /// x = intensity (>= 0), y = max_lod (>= 0), z = reserved (0.0), w = reserved (0.0).
    pub intensity_lod: [f32; 4],
    /// Bindless `binding = 4` `TextureCube[]` slot handle (`u32::MAX` if not ready).
    pub cubemap_index: u32,
    /// Bindless `binding = 1` `SamplerState[]` slot handle (Linear + ClampToEdge).
    pub sampler_index: u32,
    /// Blending priority (higher wins; ties broken by higher spatial weight).
    pub priority: i32,
    /// Bitmask of `PROBE_FLAG_*` flags.
    pub flags: u32,
}

const _: () = {
    assert!(size_of::<GpuReflectionProbe>() == 96);
    assert!(align_of::<GpuReflectionProbe>() == 16);
    assert!(offset_of!(GpuReflectionProbe, inv_row0) == 0x00);
    assert!(offset_of!(GpuReflectionProbe, inv_row1) == 0x10);
    assert!(offset_of!(GpuReflectionProbe, inv_row2) == 0x20);
    assert!(offset_of!(GpuReflectionProbe, half_extents_blend) == 0x30);
    assert!(offset_of!(GpuReflectionProbe, intensity_lod) == 0x40);
    assert!(offset_of!(GpuReflectionProbe, cubemap_index) == 0x50);
    assert!(offset_of!(GpuReflectionProbe, sampler_index) == 0x54);
    assert!(offset_of!(GpuReflectionProbe, priority) == 0x58);
    assert!(offset_of!(GpuReflectionProbe, flags) == 0x5C);
};

impl GpuReflectionProbe {
    /// Packs a validated [`ReflectionProbeDesc`] and its Bindless handles into a 96-byte GPU record.
    ///
    /// Rotation is normalized into a strictly orthonormal basis `R`, and its transpose `R^T`
    /// plus rigid inverse translation `-R^T * position` are written into `inv_row0..2`.
    pub fn from_desc(
        desc: &ReflectionProbeDesc,
        cubemap_handle: BindlessCubemapHandle,
        sampler_handle: BindlessSamplerHandle,
    ) -> RenderResult<Self> {
        desc.validate()?;

        let q = Quat::from_xyzw(
            desc.rotation[0],
            desc.rotation[1],
            desc.rotation[2],
            desc.rotation[3],
        )
        .normalize();
        // Columns of R are the probe's local X, Y, Z axes in world space.
        // Rows of R^T are therefore those exact same columns.
        let rot = Mat3::from_quat(q);
        let axis_x = rot.x_axis;
        let axis_y = rot.y_axis;
        let axis_z = rot.z_axis;
        let pos = Vec3::from_array(desc.position);

        let inv_row0 = [axis_x.x, axis_x.y, axis_x.z, -axis_x.dot(pos)];
        let inv_row1 = [axis_y.x, axis_y.y, axis_y.z, -axis_y.dot(pos)];
        let inv_row2 = [axis_z.x, axis_z.y, axis_z.z, -axis_z.dot(pos)];

        let mut flags = 0u32;
        if desc.enabled {
            flags |= PROBE_FLAG_ENABLED;
        }
        if desc.box_projection {
            flags |= PROBE_FLAG_BOX_PROJECTION;
        }
        if desc.infinite {
            flags |= PROBE_FLAG_INFINITE;
        }

        Ok(Self {
            inv_row0,
            inv_row1,
            inv_row2,
            half_extents_blend: [
                desc.half_extents[0],
                desc.half_extents[1],
                desc.half_extents[2],
                desc.blend_distance,
            ],
            intensity_lod: [desc.intensity, desc.max_lod, 0.0, 0.0],
            cubemap_index: cubemap_handle.raw(),
            sampler_index: sampler_handle.raw(),
            priority: desc.priority,
            flags,
        })
    }
}

/// Stable identifier of a probe slot managed by [`ReflectionProbePool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReflectionProbeId(pub u32);

/// Lifecycle state of a reflection probe in [`ReflectionProbePool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeState {
    /// Registered on CPU; awaiting its initial baked cubemap.
    PendingBake,
    /// Active cubemap bound and eligible for GPU evaluation.
    Ready,
    /// Re-baking in progress; the previous cubemap remains live for in-flight frames.
    Rebaking,
    /// Removed from the pool; GPU resources retired via `FrameGeneration`.
    Retired,
}

/// CPU-side reflection probe descriptor with Fail-Fast validation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionProbeDesc {
    /// World-space probe capture origin and OBB center (meters).
    pub position: [f32; 3],
    /// Unit quaternion `(x, y, z, w)` defining the OBB orientation in world space.
    pub rotation: [f32; 4],
    /// Local-space OBB half-extents `(hx, hy, hz)` in meters (must be finite and `> 0` unless `infinite`).
    pub half_extents: [f32; 3],
    /// Interior edge fade distance in meters (`>= 0`).
    pub blend_distance: f32,
    /// Specular radiance multiplier (`>= 0`).
    pub intensity: f32,
    /// Maximum mip LOD of the prefiltered cubemap (`mip_levels - 1`, `>= 0`).
    pub max_lod: f32,
    /// Blending priority (higher value wins).
    pub priority: i32,
    /// Enable OBB box-projection parallax correction.
    pub box_projection: bool,
    /// Treat this probe as having infinite spatial extent.
    pub infinite: bool,
    /// Enable or disable probe participation in shading.
    pub enabled: bool,
}

impl Default for ReflectionProbeDesc {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            half_extents: [5.0, 5.0, 5.0],
            blend_distance: 1.0,
            intensity: 1.0,
            max_lod: 5.0,
            priority: 0,
            box_projection: true,
            infinite: false,
            enabled: true,
        }
    }
}

impl ReflectionProbeDesc {
    /// Fail-Fast parameter validation before uploading or allocating GPU resources.
    pub fn validate(&self) -> RenderResult<()> {
        if !self.position.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(format!(
                "reflection probe position must be finite, got {:?}",
                self.position
            )));
        }
        if !self.rotation.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(format!(
                "reflection probe rotation quaternion must be finite, got {:?}",
                self.rotation
            )));
        }
        let q_len_sq = self.rotation[0] * self.rotation[0]
            + self.rotation[1] * self.rotation[1]
            + self.rotation[2] * self.rotation[2]
            + self.rotation[3] * self.rotation[3];
        if !q_len_sq.is_finite() || q_len_sq < 1e-8 {
            return Err(RenderError::InvalidInput(format!(
                "reflection probe rotation quaternion must be non-zero, got {:?}",
                self.rotation
            )));
        }
        if !self.half_extents.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(format!(
                "reflection probe half_extents must be finite, got {:?}",
                self.half_extents
            )));
        }
        if self.infinite {
            if self.half_extents.iter().any(|&v| v < 0.0) {
                return Err(RenderError::InvalidInput(format!(
                    "infinite reflection probe half_extents must be >= 0, got {:?}",
                    self.half_extents
                )));
            }
        } else if self.half_extents.iter().any(|&v| v <= 0.0) {
            return Err(RenderError::InvalidInput(format!(
                "finite reflection probe half_extents must all be > 0, got {:?}",
                self.half_extents
            )));
        }
        if !self.blend_distance.is_finite() || self.blend_distance < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "reflection probe blend_distance must be finite and >= 0, got {}",
                self.blend_distance
            )));
        }
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "reflection probe intensity must be finite and >= 0, got {}",
                self.intensity
            )));
        }
        if !self.max_lod.is_finite() || self.max_lod < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "reflection probe max_lod must be finite and >= 0, got {}",
                self.max_lod
            )));
        }
        Ok(())
    }
}

/// CPU mirror of `unbound.gi_reflection_probe::ProbeCandidate`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeCandidateCpu {
    pub index: i32,
    pub priority: i32,
    pub weight: f32,
}

/// CPU mirror of `unbound.gi_reflection_probe::ProbeSelection`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeSelectionCpu {
    pub first: ProbeCandidateCpu,
    pub second: ProbeCandidateCpu,
    pub total_weight: f32,
}

/// CPU mirror of `unbound.gi_reflection_probe::ProbeEvalResult`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeEvalResultCpu {
    pub probe_ibl: Vec3,
    pub final_ibl: Vec3,
    pub w_probe: f32,
}

fn transform_world_pos_to_probe_local_cpu(p: &GpuReflectionProbe, world_pos: Vec3) -> Vec3 {
    let r0 = Vec3::new(p.inv_row0[0], p.inv_row0[1], p.inv_row0[2]);
    let r1 = Vec3::new(p.inv_row1[0], p.inv_row1[1], p.inv_row1[2]);
    let r2 = Vec3::new(p.inv_row2[0], p.inv_row2[1], p.inv_row2[2]);
    Vec3::new(
        r0.dot(world_pos) + p.inv_row0[3],
        r1.dot(world_pos) + p.inv_row1[3],
        r2.dot(world_pos) + p.inv_row2[3],
    )
}

fn rotate_world_dir_to_probe_local_cpu(p: &GpuReflectionProbe, world_dir: Vec3) -> Vec3 {
    let r0 = Vec3::new(p.inv_row0[0], p.inv_row0[1], p.inv_row0[2]);
    let r1 = Vec3::new(p.inv_row1[0], p.inv_row1[1], p.inv_row1[2]);
    let r2 = Vec3::new(p.inv_row2[0], p.inv_row2[1], p.inv_row2[2]);
    Vec3::new(r0.dot(world_dir), r1.dot(world_dir), r2.dot(world_dir))
}

fn rotate_probe_local_dir_to_world_cpu(p: &GpuReflectionProbe, local_dir: Vec3) -> Vec3 {
    let r0 = Vec3::new(p.inv_row0[0], p.inv_row0[1], p.inv_row0[2]);
    let r1 = Vec3::new(p.inv_row1[0], p.inv_row1[1], p.inv_row1[2]);
    let r2 = Vec3::new(p.inv_row2[0], p.inv_row2[1], p.inv_row2[2]);
    r0 * local_dir.x + r1 * local_dir.y + r2 * local_dir.z
}

fn safe_normalize_cpu(v: Vec3) -> Vec3 {
    let len_sq = v.length_squared();
    if len_sq <= 1e-12 || !len_sq.is_finite() {
        Vec3::Y
    } else {
        v / len_sq.sqrt()
    }
}

/// CPU reference implementation of `unbound.gi_reflection_probe::eval_probe_weight`.
#[must_use]
pub fn eval_probe_weight_cpu(p: &GpuReflectionProbe, world_pos: Vec3) -> f32 {
    if (p.flags & PROBE_FLAG_ENABLED) == 0 {
        return 0.0;
    }
    if p.cubemap_index == u32::MAX || p.sampler_index == u32::MAX {
        return 0.0;
    }
    if (p.flags & PROBE_FLAG_INFINITE) != 0 {
        return 1.0;
    }

    let h = Vec3::new(
        p.half_extents_blend[0],
        p.half_extents_blend[1],
        p.half_extents_blend[2],
    );
    if h.x <= 1e-5 || h.y <= 1e-5 || h.z <= 1e-5 {
        return 0.0;
    }

    let p_local = transform_world_pos_to_probe_local_cpu(p, world_pos);
    let margin = h - p_local.abs();
    let d_edge = margin.x.min(margin.y.min(margin.z));
    if d_edge <= 0.0 {
        return 0.0;
    }

    let blend_dist = p.half_extents_blend[3];
    if blend_dist <= 1e-5 {
        return 1.0;
    }

    let t = (d_edge / blend_dist).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// CPU reference implementation of `unbound.gi_reflection_probe::project_reflection_dir_obb`.
#[must_use]
pub fn project_reflection_dir_obb_cpu(
    p: &GpuReflectionProbe,
    world_pos: Vec3,
    world_r: Vec3,
) -> Vec3 {
    let r_norm = safe_normalize_cpu(world_r);

    if (p.flags & PROBE_FLAG_BOX_PROJECTION) == 0 || (p.flags & PROBE_FLAG_INFINITE) != 0 {
        return r_norm;
    }

    let h = Vec3::new(
        p.half_extents_blend[0],
        p.half_extents_blend[1],
        p.half_extents_blend[2],
    );
    if h.x <= 1e-5 || h.y <= 1e-5 || h.z <= 1e-5 {
        return r_norm;
    }

    let p_local = transform_world_pos_to_probe_local_cpu(p, world_pos);
    let d_local = rotate_world_dir_to_probe_local_cpu(p, r_norm);

    let axis_tmax = |p_a: f32, d_a: f32, h_a: f32| -> f32 {
        if d_a.abs() < 1e-6 {
            1e30
        } else {
            let t1 = (h_a - p_a) / d_a;
            let t2 = (-h_a - p_a) / d_a;
            t1.max(t2)
        }
    };

    let tx_max = axis_tmax(p_local.x, d_local.x, h.x);
    let ty_max = axis_tmax(p_local.y, d_local.y, h.y);
    let tz_max = axis_tmax(p_local.z, d_local.z, h.z);

    let t_far = tx_max.min(ty_max.min(tz_max));
    if t_far <= 0.0 || t_far >= 1e29 || !t_far.is_finite() {
        return r_norm;
    }

    let q_local = p_local + d_local * t_far;
    let q_len_sq = q_local.length_squared();
    if q_len_sq < 1e-12 || !q_len_sq.is_finite() {
        return r_norm;
    }

    let world_dir = rotate_probe_local_dir_to_world_cpu(p, q_local);
    safe_normalize_cpu(world_dir)
}

fn candidate_outranks_cpu(a: ProbeCandidateCpu, b: ProbeCandidateCpu) -> bool {
    if b.index < 0 {
        return true;
    }
    if a.priority != b.priority {
        return a.priority > b.priority;
    }
    a.weight > b.weight
}

/// CPU reference implementation of `unbound.gi_reflection_probe::select_top2_probes`.
#[must_use]
pub fn select_top2_probes_cpu(probes: &[GpuReflectionProbe], world_pos: Vec3) -> ProbeSelectionCpu {
    let empty = ProbeCandidateCpu {
        index: -1,
        priority: i32::MIN,
        weight: 0.0,
    };
    let mut first = empty;
    let mut second = empty;

    for (i, p) in probes.iter().enumerate() {
        let w = eval_probe_weight_cpu(p, world_pos);
        if w <= 1e-5 {
            continue;
        }
        let cand = ProbeCandidateCpu {
            index: i as i32,
            priority: p.priority,
            weight: w,
        };
        if candidate_outranks_cpu(cand, first) {
            second = first;
            first = cand;
        } else if candidate_outranks_cpu(cand, second) {
            second = cand;
        }
    }

    ProbeSelectionCpu {
        first,
        second,
        total_weight: first.weight + second.weight,
    }
}

/// CPU reference implementation of Top-2 priority-ordered blending and sky IBL fallback.
#[must_use]
pub fn blend_top2_probes_cpu(
    sel: ProbeSelectionCpu,
    radiance_first: Vec3,
    radiance_second: Vec3,
    sky_ibl: Vec3,
) -> ProbeEvalResultCpu {
    if sel.first.index < 0 || sel.total_weight <= 1e-6 {
        return ProbeEvalResultCpu {
            probe_ibl: Vec3::ZERO,
            final_ibl: sky_ibl,
            w_probe: 0.0,
        };
    }

    let w0_eff = sel.first.weight.clamp(0.0, 1.0);
    let w1_eff = if sel.second.index >= 0 && sel.second.weight > 1e-5 {
        sel.second.weight.clamp(0.0, 1.0) * (1.0 - w0_eff)
    } else {
        0.0
    };
    let w_probe = (w0_eff + w1_eff).clamp(0.0, 1.0);
    let probe_ibl = if w_probe > 1e-6 {
        (radiance_first * w0_eff + radiance_second * w1_eff) / w_probe
    } else {
        Vec3::ZERO
    };
    let final_ibl = sky_ibl.lerp(probe_ibl, w_probe);

    ProbeEvalResultCpu {
        probe_ibl,
        final_ibl,
        w_probe,
    }
}

/// Computes the maximum safe reflection probe count allowed by a [`VulkanBindlessPool`].
///
/// Reserves slots for global sky/IBL cubemaps and divides the remaining clamped
/// `max_cubemaps` budget by 2 so every active probe can perform zero-race hot-swap
/// (`replace_cubemap` allocates a new slot before retiring the old one).
#[must_use]
pub fn safe_max_probes_for_pool(pool: &VulkanBindlessPool) -> u32 {
    let clamped_cubemaps = pool.config().max_cubemaps;
    clamped_cubemaps.saturating_sub(RESERVED_GLOBAL_IBL_CUBEMAPS) / 2
}

struct ProbeEntry {
    id: ReflectionProbeId,
    desc: ReflectionProbeDesc,
    state: ProbeState,
    cubemap_handle: Option<BindlessCubemapHandle>,
    sampler_handle: Option<BindlessSamplerHandle>,
    image: Option<GpuImage>,
}

/// Manages local reflection probes, their Bindless cubemap/sampler handles, and
/// zero-race SSBO uploads with `FrameGeneration`-synchronized deferred reclamation.
pub struct ReflectionProbePool {
    max_probes: u32,
    next_id: u32,
    entries: HashMap<ReflectionProbeId, ProbeEntry>,
    samplers_by_lod_bits: HashMap<u32, BindlessSamplerHandle>,
    active_ssbo: Option<BindlessBufferHandle>,
    active_gpu_probes: Vec<GpuReflectionProbe>,
    retired_ssbos: Vec<(FrameGeneration, BindlessBufferHandle)>,
    ssbo_dirty: bool,
    destroyed: bool,
}

impl ReflectionProbePool {
    /// Creates a new reflection probe pool after validating `requested_max_probes`
    /// against the Bindless pool's clamped `max_cubemaps` budget.
    pub fn new(pool: &VulkanBindlessPool, requested_max_probes: u32) -> RenderResult<Self> {
        let budget = safe_max_probes_for_pool(pool);
        if requested_max_probes == 0 {
            return Err(RenderError::InvalidInput(
                "max_probes must be > 0".to_owned(),
            ));
        }
        if requested_max_probes > budget {
            return Err(RenderError::InvalidInput(format!(
                "requested max_probes ({requested_max_probes}) exceeds safe Bindless cubemap \
                 budget ({budget}) derived from clamped max_cubemaps={}",
                pool.config().max_cubemaps
            )));
        }
        Ok(Self {
            max_probes: requested_max_probes,
            next_id: 1,
            entries: HashMap::new(),
            samplers_by_lod_bits: HashMap::new(),
            active_ssbo: None,
            active_gpu_probes: Vec::new(),
            retired_ssbos: Vec::new(),
            ssbo_dirty: false,
            destroyed: false,
        })
    }

    /// Creates a new reflection probe pool sized to `min(DEFAULT_MAX_REFLECTION_PROBES, budget)`.
    pub fn with_auto_budget(pool: &VulkanBindlessPool) -> RenderResult<Self> {
        let budget = safe_max_probes_for_pool(pool);
        if budget == 0 {
            return Err(RenderError::InvalidInput(format!(
                "Bindless pool clamped max_cubemaps={} is too small to host reflection probes \
                 with hot-swap headroom",
                pool.config().max_cubemaps
            )));
        }
        Self::new(pool, DEFAULT_MAX_REFLECTION_PROBES.min(budget))
    }

    /// Maximum number of simultaneously live probes allowed in this pool.
    #[must_use]
    pub const fn max_probes(&self) -> u32 {
        self.max_probes
    }

    /// Number of non-retired probes currently registered in the pool.
    #[must_use]
    pub fn live_probe_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.state != ProbeState::Retired)
            .count()
    }

    /// Current Bindless SSBO handle holding the sorted `GpuReflectionProbe[]` array.
    #[must_use]
    pub fn active_ssbo_handle(&self) -> BindlessBufferHandle {
        self.active_ssbo.unwrap_or(BindlessBufferHandle::INVALID)
    }

    /// Number of GPU-ready probes packed into the current SSBO.
    #[must_use]
    pub fn active_gpu_probe_count(&self) -> u32 {
        self.active_gpu_probes.len() as u32
    }

    /// Read-only CPU mirror of the sorted `GpuReflectionProbe` slice uploaded to the active SSBO.
    #[must_use]
    pub fn active_gpu_probes(&self) -> &[GpuReflectionProbe] {
        &self.active_gpu_probes
    }

    /// Returns the lifecycle state of `id`, if known.
    #[must_use]
    pub fn probe_state(&self, id: ReflectionProbeId) -> Option<ProbeState> {
        self.entries.get(&id).map(|e| e.state)
    }

    /// Returns the current Bindless cubemap handle of `id`, if attached.
    #[must_use]
    pub fn probe_cubemap_handle(&self, id: ReflectionProbeId) -> Option<BindlessCubemapHandle> {
        self.entries.get(&id).and_then(|e| e.cubemap_handle)
    }

    /// Number of retired SSBO handles still awaiting `reclaim_retired_ssbos`.
    #[must_use]
    pub fn pending_retired_ssbo_count(&self) -> usize {
        self.retired_ssbos.len()
    }

    /// Registers a new reflection probe descriptor in [`ProbeState::PendingBake`].
    pub fn insert(&mut self, desc: ReflectionProbeDesc) -> RenderResult<ReflectionProbeId> {
        self.ensure_not_destroyed()?;
        desc.validate()?;
        if self.live_probe_count() >= self.max_probes as usize {
            return Err(RenderError::InvalidInput(format!(
                "reflection probe pool exhausted (max_probes={})",
                self.max_probes
            )));
        }

        let id = ReflectionProbeId(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| RenderError::InvalidInput("reflection probe id overflow".to_owned()))?;
        self.entries.insert(
            id,
            ProbeEntry {
                id,
                desc,
                state: ProbeState::PendingBake,
                cubemap_handle: None,
                sampler_handle: None,
                image: None,
            },
        );
        Ok(id)
    }

    /// Updates a probe's descriptor and marks the GPU SSBO dirty for the next sync.
    pub fn update_desc(
        &mut self,
        id: ReflectionProbeId,
        desc: ReflectionProbeDesc,
    ) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        desc.validate()?;
        let entry = self.live_entry_mut(id)?;
        entry.desc = desc;
        if matches!(entry.state, ProbeState::Ready | ProbeState::Rebaking) {
            self.ssbo_dirty = true;
        }
        Ok(())
    }

    /// Marks a ready probe as [`ProbeState::Rebaking`] while keeping its previous cubemap live.
    pub fn begin_rebake(&mut self, id: ReflectionProbeId) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        let entry = self.live_entry_mut(id)?;
        if entry.state != ProbeState::Ready {
            return Err(RenderError::InvalidInput(format!(
                "cannot begin rebake for probe {:?} in state {:?}",
                id, entry.state
            )));
        }
        entry.state = ProbeState::Rebaking;
        Ok(())
    }

    /// Attaches a freshly baked prefiltered cubemap to a probe.
    ///
    /// If the probe already owns a cubemap (`Ready` or `Rebaking`), this automatically
    /// performs a zero-race hot-swap via [`Self::hot_swap_cubemap`].
    pub fn attach_cubemap(
        &mut self,
        ctx: &DeviceContext,
        pool: &mut VulkanBindlessPool,
        id: ReflectionProbeId,
        mut image: GpuImage,
        max_lod: f32,
    ) -> RenderResult<BindlessCubemapHandle> {
        self.ensure_not_destroyed()?;
        if !max_lod.is_finite() || max_lod < 0.0 {
            image.destroy(&ctx.device);
            return Err(RenderError::InvalidInput(format!(
                "probe max_lod must be finite and >= 0, got {max_lod}"
            )));
        }

        let has_existing = self
            .entries
            .get(&id)
            .is_some_and(|e| e.state != ProbeState::Retired && e.cubemap_handle.is_some());
        if has_existing {
            let (_, new_handle) = self.hot_swap_cubemap(ctx, pool, id, image, max_lod)?;
            return Ok(new_handle);
        }

        if !self
            .entries
            .get(&id)
            .is_some_and(|e| e.state != ProbeState::Retired)
        {
            image.destroy(&ctx.device);
            return Err(RenderError::InvalidInput(format!(
                "unknown or retired reflection probe id: {id:?}"
            )));
        }

        let sampler_handle = match self.get_or_create_sampler(pool, max_lod) {
            Ok(h) => h,
            Err(err) => {
                image.destroy(&ctx.device);
                return Err(err);
            }
        };

        let cubemap_handle = match pool.register_external_cubemap(image.view) {
            Ok(h) => h,
            Err(err) => {
                image.destroy(&ctx.device);
                return Err(err);
            }
        };

        if let Some(entry) = self.entries.get_mut(&id) {
            entry.desc.max_lod = max_lod;
            entry.cubemap_handle = Some(cubemap_handle);
            entry.sampler_handle = Some(sampler_handle);
            entry.image = Some(image);
            entry.state = ProbeState::Ready;
            self.ssbo_dirty = true;
        }
        Ok(cubemap_handle)
    }

    /// Zero-race hot-swap of an active probe's prefiltered cubemap.
    ///
    /// Allocates a brand-new Bindless cubemap slot via `VulkanBindlessPool::replace_cubemap`,
    /// retires the old handle and `GpuImage` at the current `FrameGeneration`, and marks the
    /// SSBO dirty so the next [`Self::sync_gpu_buffer`] allocates a fresh SSBO without
    /// overwriting in-flight GPU data. On any error before handoff, `new_image` is destroyed
    /// immediately and the previous probe remains `Ready`.
    pub fn hot_swap_cubemap(
        &mut self,
        ctx: &DeviceContext,
        pool: &mut VulkanBindlessPool,
        id: ReflectionProbeId,
        mut new_image: GpuImage,
        max_lod: f32,
    ) -> RenderResult<(BindlessCubemapHandle, BindlessCubemapHandle)> {
        self.ensure_not_destroyed()?;
        if !max_lod.is_finite() || max_lod < 0.0 {
            new_image.destroy(&ctx.device);
            return Err(RenderError::InvalidInput(format!(
                "probe max_lod must be finite and >= 0, got {max_lod}"
            )));
        }

        let old_handle = match self.entries.get(&id) {
            Some(e) if e.state != ProbeState::Retired => match e.cubemap_handle {
                Some(h) => h,
                None => {
                    new_image.destroy(&ctx.device);
                    return Err(RenderError::InvalidInput(format!(
                        "probe {id:?} has no existing cubemap to hot-swap"
                    )));
                }
            },
            _ => {
                new_image.destroy(&ctx.device);
                return Err(RenderError::InvalidInput(format!(
                    "unknown or retired reflection probe id: {id:?}"
                )));
            }
        };

        let sampler_handle = match self.get_or_create_sampler(pool, max_lod) {
            Ok(h) => h,
            Err(err) => {
                new_image.destroy(&ctx.device);
                return Err(err);
            }
        };

        let new_handle = match pool.replace_cubemap(old_handle, new_image.view) {
            Ok(h) => h,
            Err(err) => {
                new_image.destroy(&ctx.device);
                return Err(err);
            }
        };

        if let Some(entry) = self.entries.get_mut(&id) {
            let old_image = entry.image.replace(new_image);
            entry.cubemap_handle = Some(new_handle);
            entry.sampler_handle = Some(sampler_handle);
            entry.desc.max_lod = max_lod;
            entry.state = ProbeState::Ready;
            self.ssbo_dirty = true;
            if let Some(old_img) = old_image {
                pool.defer_destroy_image(old_img)?;
            }
        }

        Ok((old_handle, new_handle))
    }

    /// Removes a probe and schedules its Bindless cubemap handle and `GpuImage` for
    /// `FrameGeneration`-synchronized deferred destruction.
    pub fn remove(
        &mut self,
        pool: &mut VulkanBindlessPool,
        id: ReflectionProbeId,
    ) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        let entry = self.live_entry_mut(id)?;
        let old_handle = entry.cubemap_handle.take();
        let old_image = entry.image.take();
        entry.sampler_handle = None;
        entry.state = ProbeState::Retired;
        self.ssbo_dirty = true;

        if let Some(handle) = old_handle {
            pool.unregister_cubemap(handle)?;
        }
        if let Some(image) = old_image {
            pool.defer_destroy_image(image)?;
        }
        Ok(())
    }

    /// Synchronizes all `Ready`/`Rebaking` probes to a fresh Bindless SSBO sorted by
    /// `(priority DESC, id ASC)`.
    ///
    /// Never overwrites an in-flight SSBO with `update_storage_buffer`: whenever probe
    /// data changed, a brand-new SSBO is allocated via `create_storage_buffer_from_slice`
    /// and the previous SSBO is retired at `pool.current_generation()`.
    pub fn sync_gpu_buffer(
        &mut self,
        pool: &mut VulkanBindlessPool,
    ) -> RenderResult<BindlessBufferHandle> {
        self.ensure_not_destroyed()?;
        if !self.ssbo_dirty {
            return Ok(self.active_ssbo_handle());
        }

        let mut ready_entries: Vec<&ProbeEntry> = self
            .entries
            .values()
            .filter(|e| {
                matches!(e.state, ProbeState::Ready | ProbeState::Rebaking)
                    && e.cubemap_handle.is_some()
                    && e.sampler_handle.is_some()
            })
            .collect();
        ready_entries.sort_by(|a, b| b.desc.priority.cmp(&a.desc.priority).then(a.id.cmp(&b.id)));

        let mut packed = Vec::with_capacity(ready_entries.len());
        for entry in ready_entries {
            let cubemap_handle = entry
                .cubemap_handle
                .unwrap_or(BindlessCubemapHandle::INVALID);
            let sampler_handle = entry
                .sampler_handle
                .unwrap_or(BindlessSamplerHandle::INVALID);
            packed.push(GpuReflectionProbe::from_desc(
                &entry.desc,
                cubemap_handle,
                sampler_handle,
            )?);
        }

        let new_ssbo = if packed.is_empty() {
            None
        } else {
            Some(pool.create_storage_buffer_from_slice(&packed)?)
        };

        if let Some(old_ssbo) = self.active_ssbo.take() {
            let retire_gen = pool.current_generation();
            pool.destroy_storage_buffer(old_ssbo)?;
            self.retired_ssbos.push((retire_gen, old_ssbo));
        }

        self.active_ssbo = new_ssbo;
        self.active_gpu_probes = packed;
        self.ssbo_dirty = false;
        Ok(self.active_ssbo_handle())
    }

    /// Prunes retired SSBO tracking entries whose `FrameGeneration` has completed on the GPU.
    ///
    /// Call alongside `VulkanBindlessPool::reclaim(completed_generation)` after fence completion.
    pub fn reclaim_retired_ssbos(&mut self, completed_generation: FrameGeneration) -> usize {
        let before = self.retired_ssbos.len();
        self.retired_ssbos
            .retain(|(retire_gen, _)| *retire_gen > completed_generation);
        before.saturating_sub(self.retired_ssbos.len())
    }

    /// Retires all active probes, samplers, and SSBOs through `pool`'s deferred destruction queues.
    pub fn destroy(&mut self, pool: &mut VulkanBindlessPool) -> RenderResult<()> {
        if self.destroyed {
            return Ok(());
        }
        self.destroyed = true;

        let ids: Vec<ReflectionProbeId> = self
            .entries
            .values()
            .filter(|e| e.state != ProbeState::Retired)
            .map(|e| e.id)
            .collect();
        for id in ids {
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.state = ProbeState::Retired;
                if let Some(handle) = entry.cubemap_handle.take() {
                    pool.unregister_cubemap(handle)?;
                }
                if let Some(image) = entry.image.take() {
                    pool.defer_destroy_image(image)?;
                }
                entry.sampler_handle = None;
            }
        }

        if let Some(ssbo) = self.active_ssbo.take() {
            let retire_gen = pool.current_generation();
            pool.destroy_storage_buffer(ssbo)?;
            self.retired_ssbos.push((retire_gen, ssbo));
        }

        for (_, sampler) in self.samplers_by_lod_bits.drain() {
            pool.destroy_sampler(sampler)?;
        }

        self.active_gpu_probes.clear();
        self.ssbo_dirty = false;
        Ok(())
    }

    fn get_or_create_sampler(
        &mut self,
        pool: &mut VulkanBindlessPool,
        max_lod: f32,
    ) -> RenderResult<BindlessSamplerHandle> {
        let key = max_lod.to_bits();
        if let Some(&existing) = self.samplers_by_lod_bits.get(&key) {
            return Ok(existing);
        }
        let desc = BindlessSamplerDesc::linear_clamp().with_lod_range(0.0, max_lod);
        let handle = pool.create_sampler(desc)?;
        self.samplers_by_lod_bits.insert(key, handle);
        Ok(handle)
    }

    fn ensure_not_destroyed(&self) -> RenderResult<()> {
        if self.destroyed {
            Err(RenderError::InvalidInput(
                "ReflectionProbePool has already been destroyed".to_owned(),
            ))
        } else {
            Ok(())
        }
    }

    fn live_entry_mut(&mut self, id: ReflectionProbeId) -> RenderResult<&mut ProbeEntry> {
        match self.entries.get_mut(&id) {
            Some(entry) if entry.state != ProbeState::Retired => Ok(entry),
            _ => Err(RenderError::InvalidInput(format!(
                "unknown or retired reflection probe id: {id:?}"
            ))),
        }
    }
}
