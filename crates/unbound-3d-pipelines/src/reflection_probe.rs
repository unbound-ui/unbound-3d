use std::collections::HashMap;
use std::mem::{align_of, offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};
use unbound_3d_render::vk_helpers::{DeviceContext, GpuImage};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessCubemapHandle, BindlessResourcePool, BindlessSamplerDesc,
    BindlessSamplerHandle, FrameGeneration, RenderError, RenderResult, VulkanBindlessPool,
};

pub const PROBE_FLAG_ENABLED: u32 = 1 << 0;
pub const PROBE_FLAG_BOX_PROJECTION: u32 = 1 << 1;
pub const PROBE_FLAG_INFINITE: u32 = 1 << 2;

pub const DEFAULT_MAX_REFLECTION_PROBES: u32 = 64;

const RESERVED_GLOBAL_IBL_CUBEMAPS: u32 = 2;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuReflectionProbe {
    pub inv_row0: [f32; 4],
    pub inv_row1: [f32; 4],
    pub inv_row2: [f32; 4],
    pub half_extents_blend: [f32; 4],
    pub intensity_lod: [f32; 4],
    pub cubemap_index: u32,
    pub sampler_index: u32,
    pub priority: i32,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReflectionProbeId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeState {
    PendingBake,
    Ready,
    Rebaking,
    Retired,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionProbeDesc {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub half_extents: [f32; 3],
    pub blend_distance: f32,
    pub intensity: f32,
    pub max_lod: f32,
    pub priority: i32,
    pub box_projection: bool,
    pub infinite: bool,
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeCandidateCpu {
    pub index: i32,
    pub priority: i32,
    pub weight: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeSelectionCpu {
    pub first: ProbeCandidateCpu,
    pub second: ProbeCandidateCpu,
    pub total_weight: f32,
}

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

    #[must_use]
    pub const fn max_probes(&self) -> u32 {
        self.max_probes
    }

    #[must_use]
    pub fn live_probe_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.state != ProbeState::Retired)
            .count()
    }

    #[must_use]
    pub fn active_ssbo_handle(&self) -> BindlessBufferHandle {
        self.active_ssbo.unwrap_or(BindlessBufferHandle::INVALID)
    }

    #[must_use]
    pub fn active_gpu_probe_count(&self) -> u32 {
        self.active_gpu_probes.len() as u32
    }

    #[must_use]
    pub fn active_gpu_probes(&self) -> &[GpuReflectionProbe] {
        &self.active_gpu_probes
    }

    #[must_use]
    pub fn probe_state(&self, id: ReflectionProbeId) -> Option<ProbeState> {
        self.entries.get(&id).map(|e| e.state)
    }

    #[must_use]
    pub fn probe_cubemap_handle(&self, id: ReflectionProbeId) -> Option<BindlessCubemapHandle> {
        self.entries.get(&id).and_then(|e| e.cubemap_handle)
    }

    #[must_use]
    pub fn pending_retired_ssbo_count(&self) -> usize {
        self.retired_ssbos.len()
    }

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

    pub fn reclaim_retired_ssbos(&mut self, completed_generation: FrameGeneration) -> usize {
        let before = self.retired_ssbos.len();
        self.retired_ssbos
            .retain(|(retire_gen, _)| *retire_gen > completed_generation);
        before.saturating_sub(self.retired_ssbos.len())
    }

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
