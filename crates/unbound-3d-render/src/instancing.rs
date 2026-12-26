use std::collections::BTreeMap;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{
    Aabb, BoundsMode, Bvh, BvhItem, Frustum, Mat4, MaterialHandle, RenderLayerMask,
    resolve_instance_world_bounds,
};

use crate::batching::RenderPassBucket;
use crate::math::{canonicalize_mat4, canonicalize_zero};

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct MeshId(pub u32);

impl MeshId {
    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SceneInstance {
    pub instance_id: u32,
    pub mesh_id: MeshId,
    pub model_matrix: [[f32; 4]; 4],
    pub base_color_tint: [f32; 4],
    pub material_params: [f32; 4],
    pub cast_shadow: bool,
    pub visible: bool,
    pub skin_palette_offset: Option<u32>,
    pub bounds_mode: BoundsMode,
    #[serde(default)]
    pub layer_mask: RenderLayerMask,
    #[serde(default)]
    pub material_handle: MaterialHandle,
    #[serde(default)]
    pub prev_model_matrix: Option<[[f32; 4]; 4]>,
    #[serde(default)]
    pub pass_bucket: RenderPassBucket,
}

impl SceneInstance {
    #[must_use]
    pub fn new(instance_id: u32, mesh_id: MeshId, model_matrix: Mat4) -> Self {
        Self::from_cols_array_2d(instance_id, mesh_id, model_matrix.to_cols_array_2d())
    }

    #[must_use]
    pub const fn from_cols_array_2d(
        instance_id: u32,
        mesh_id: MeshId,
        model_matrix: [[f32; 4]; 4],
    ) -> Self {
        Self {
            instance_id,
            mesh_id,
            model_matrix,
            base_color_tint: [1.0, 1.0, 1.0, 1.0],
            material_params: [1.0, 0.0, 1.0, 0.0],
            cast_shadow: true,
            visible: true,
            skin_palette_offset: None,
            bounds_mode: BoundsMode::ConservativeStatic { padding: 0.0 },
            layer_mask: RenderLayerMask::DEFAULT,
            material_handle: MaterialHandle::INVALID,
            prev_model_matrix: None,
            pass_bucket: RenderPassBucket::Opaque,
        }
    }

    #[must_use]
    pub const fn with_color_tint(mut self, tint: [f32; 4]) -> Self {
        self.base_color_tint = tint;
        self
    }

    #[must_use]
    pub const fn with_material_params(
        mut self,
        roughness_scale: f32,
        metallic_offset: f32,
        emissive_scale: f32,
    ) -> Self {
        self.material_params = [roughness_scale, metallic_offset, emissive_scale, 0.0];
        self
    }

    #[must_use]
    pub const fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    #[must_use]
    pub const fn with_skin_palette_offset(mut self, offset: Option<u32>) -> Self {
        self.skin_palette_offset = offset;
        self
    }

    #[must_use]
    pub const fn with_bounds_mode(mut self, bounds_mode: BoundsMode) -> Self {
        self.bounds_mode = bounds_mode;
        self
    }

    #[must_use]
    pub const fn with_layer_mask(mut self, layer_mask: RenderLayerMask) -> Self {
        self.layer_mask = layer_mask;
        self
    }

    #[must_use]
    pub const fn with_material_handle(mut self, material_handle: MaterialHandle) -> Self {
        self.material_handle = material_handle;
        self
    }

    #[must_use]
    pub const fn with_prev_model_matrix(
        mut self,
        prev_model_matrix: Option<[[f32; 4]; 4]>,
    ) -> Self {
        self.prev_model_matrix = prev_model_matrix;
        self
    }

    #[must_use]
    pub fn with_prev_model_mat4(mut self, prev_model_matrix: Mat4) -> Self {
        self.prev_model_matrix = Some(prev_model_matrix.to_cols_array_2d());
        self
    }

    #[must_use]
    pub const fn with_pass_bucket(mut self, pass_bucket: RenderPassBucket) -> Self {
        self.pass_bucket = pass_bucket;
        self
    }

    #[inline]
    #[must_use]
    pub fn model_mat4(&self) -> Mat4 {
        Mat4::from_cols_array_2d(&self.model_matrix)
    }

    #[inline]
    #[must_use]
    pub fn prev_model_mat4(&self) -> Option<Mat4> {
        let m = self.prev_model_matrix?;
        if m.iter().flatten().all(|v| v.is_finite()) {
            Some(Mat4::from_cols_array_2d(&canonicalize_mat4(m)))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub fn effective_prev_model_mat4(&self) -> Mat4 {
        self.prev_model_mat4().unwrap_or_else(|| self.model_mat4())
    }

    #[must_use]
    pub fn to_gpu_instance(&self) -> GpuInstanceData {
        let m = self.model_matrix;
        let finite_mat = m.iter().flatten().all(|v| v.is_finite());
        let cols = if finite_mat {
            canonicalize_mat4(m)
        } else {
            Mat4::IDENTITY.to_cols_array_2d()
        };
        let sanitize_non_neg = |v: f32, fallback: f32| {
            if v.is_finite() {
                canonicalize_zero(v.max(0.0))
            } else {
                fallback
            }
        };
        let sanitize_unit = |v: f32, fallback: f32| {
            if v.is_finite() {
                canonicalize_zero(v.clamp(0.0, 1.0))
            } else {
                fallback
            }
        };
        let sanitize_signed = |v: f32, fallback: f32| {
            if v.is_finite() {
                canonicalize_zero(v.clamp(-1.0, 1.0))
            } else {
                fallback
            }
        };

        GpuInstanceData {
            model_col0: cols[0],
            model_col1: cols[1],
            model_col2: cols[2],
            model_col3: cols[3],
            color_tint: [
                sanitize_non_neg(self.base_color_tint[0], 1.0),
                sanitize_non_neg(self.base_color_tint[1], 1.0),
                sanitize_non_neg(self.base_color_tint[2], 1.0),
                sanitize_unit(self.base_color_tint[3], 1.0),
            ],
            material_params: [
                sanitize_non_neg(self.material_params[0], 1.0),
                sanitize_signed(self.material_params[1], 0.0),
                sanitize_non_neg(self.material_params[2], 1.0),
                f32::from_bits(self.skin_palette_offset.unwrap_or(0)),
            ],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuInstanceData {
    pub model_col0: [f32; 4],
    pub model_col1: [f32; 4],
    pub model_col2: [f32; 4],
    pub model_col3: [f32; 4],
    pub color_tint: [f32; 4],
    pub material_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<GpuInstanceData>() == 96);
    assert!(core::mem::size_of::<GpuInstanceData>().is_multiple_of(16));
    assert!(core::mem::align_of::<GpuInstanceData>() == 4);
    assert!(core::mem::offset_of!(GpuInstanceData, model_col0) == 0);
    assert!(core::mem::offset_of!(GpuInstanceData, model_col1) == 16);
    assert!(core::mem::offset_of!(GpuInstanceData, model_col2) == 32);
    assert!(core::mem::offset_of!(GpuInstanceData, model_col3) == 48);
    assert!(core::mem::offset_of!(GpuInstanceData, color_tint) == 64);
    assert!(core::mem::offset_of!(GpuInstanceData, material_params) == 80);
};

impl GpuInstanceData {
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            model_col0: [1.0, 0.0, 0.0, 0.0],
            model_col1: [0.0, 1.0, 0.0, 0.0],
            model_col2: [0.0, 0.0, 1.0, 0.0],
            model_col3: [0.0, 0.0, 0.0, 1.0],
            color_tint: [1.0, 1.0, 1.0, 1.0],
            material_params: [1.0, 0.0, 1.0, 0.0],
        }
    }

    pub fn pbr_vertex_input_descriptions() -> (
        vk::VertexInputBindingDescription,
        [vk::VertexInputAttributeDescription; 6],
    ) {
        let binding = vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(core::mem::size_of::<Self>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE);

        let attrs = [
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(5)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col0) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(6)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col1) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(7)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col2) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(8)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col3) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(9)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, color_tint) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(10)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, material_params) as u32),
        ];

        (binding, attrs)
    }

    pub fn shadow_vertex_input_descriptions() -> (
        vk::VertexInputBindingDescription,
        [vk::VertexInputAttributeDescription; 4],
    ) {
        let binding = vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(core::mem::size_of::<Self>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE);

        let attrs = [
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(5)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col0) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(6)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col1) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(7)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col2) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(1)
                .location(8)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col3) as u32),
        ];

        (binding, attrs)
    }

    pub fn pbr_skinned_vertex_input_descriptions() -> (
        vk::VertexInputBindingDescription,
        [vk::VertexInputAttributeDescription; 7],
    ) {
        let binding = vk::VertexInputBindingDescription::default()
            .binding(2)
            .stride(core::mem::size_of::<Self>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE);

        let attrs = [
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(5)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col0) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(6)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col1) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(7)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col2) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(8)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col3) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(9)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, color_tint) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(10)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, material_params) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(13)
                .format(vk::Format::R32_UINT)
                .offset((core::mem::offset_of!(Self, material_params) + 12) as u32),
        ];

        (binding, attrs)
    }

    pub fn shadow_skinned_vertex_input_descriptions() -> (
        vk::VertexInputBindingDescription,
        [vk::VertexInputAttributeDescription; 5],
    ) {
        let binding = vk::VertexInputBindingDescription::default()
            .binding(2)
            .stride(core::mem::size_of::<Self>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE);

        let attrs = [
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(5)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col0) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(6)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col1) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(7)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col2) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(8)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(core::mem::offset_of!(Self, model_col3) as u32),
            vk::VertexInputAttributeDescription::default()
                .binding(2)
                .location(13)
                .format(vk::Format::R32_UINT)
                .offset((core::mem::offset_of!(Self, material_params) + 12) as u32),
        ];

        (binding, attrs)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstanceBatch {
    pub mesh_id: MeshId,
    pub first_instance: u32,
    pub instance_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceSortKey {
    pub mesh_id: MeshId,
    pub instance_id: u32,
}

impl InstanceSortKey {
    #[inline]
    #[must_use]
    pub const fn from_instance(instance: &SceneInstance) -> Self {
        Self {
            mesh_id: instance.mesh_id,
            instance_id: instance.instance_id,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ResolvedInstance {
    pub instance: SceneInstance,
    pub world_bounds: Option<Aabb>,
}

fn cmp_instances_canonical(a: &SceneInstance, b: &SceneInstance) -> core::cmp::Ordering {
    InstanceSortKey::from_instance(a)
        .cmp(&InstanceSortKey::from_instance(b))
        .then_with(|| {
            let ga = a.to_gpu_instance();
            let gb = b.to_gpu_instance();
            bytemuck::bytes_of(&ga).cmp(bytemuck::bytes_of(&gb))
        })
        .then_with(|| a.cast_shadow.cmp(&b.cast_shadow))
}

pub fn build_scene_bvh(
    instances: &[SceneInstance],
    mesh_local_bounds: &BTreeMap<MeshId, Aabb>,
) -> (Vec<ResolvedInstance>, Bvh, Vec<u32>) {
    let mut resolved = Vec::with_capacity(instances.len());

    for &inst in instances {
        if !inst.visible {
            continue;
        }
        let Some(&local_aabb) = mesh_local_bounds.get(&inst.mesh_id) else {
            continue;
        };
        if !local_aabb.is_valid() {
            continue;
        }
        if matches!(inst.bounds_mode, BoundsMode::Disabled) {
            resolved.push(ResolvedInstance {
                instance: inst,
                world_bounds: None,
            });
            continue;
        }
        let model = inst.model_mat4();
        let Some(world_bounds) = resolve_instance_world_bounds(inst.bounds_mode, local_aabb, model)
        else {
            continue;
        };
        resolved.push(ResolvedInstance {
            instance: inst,
            world_bounds: Some(world_bounds),
        });
    }

    resolved.sort_unstable_by(|a, b| cmp_instances_canonical(&a.instance, &b.instance));

    let mut bvh_items = Vec::with_capacity(resolved.len());
    let mut unbounded_slots = Vec::new();
    for (idx, entry) in resolved.iter().enumerate() {
        let slot = idx as u32;
        match entry.world_bounds {
            Some(world_bounds) => bvh_items.push(BvhItem::new(slot, world_bounds)),
            None => unbounded_slots.push(slot),
        }
    }

    let bvh = Bvh::build(&bvh_items);
    (resolved, bvh, unbounded_slots)
}

pub fn cull_and_batch_view(
    resolved: &[ResolvedInstance],
    bvh: &Bvh,
    unbounded_slots: &[u32],
    frustum: &Frustum,
    shadow_only: bool,
    visible_slot_scratch: &mut Vec<u32>,
    gpu_instances_out: &mut Vec<GpuInstanceData>,
) -> (Vec<InstanceBatch>, u32, Option<Aabb>) {
    cull_and_batch_view_with_layer_mask(
        resolved,
        bvh,
        unbounded_slots,
        frustum,
        shadow_only,
        RenderLayerMask::ALL,
        visible_slot_scratch,
        gpu_instances_out,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn cull_and_batch_view_with_layer_mask(
    resolved: &[ResolvedInstance],
    bvh: &Bvh,
    unbounded_slots: &[u32],
    frustum: &Frustum,
    shadow_only: bool,
    layer_mask: RenderLayerMask,
    visible_slot_scratch: &mut Vec<u32>,
    gpu_instances_out: &mut Vec<GpuInstanceData>,
) -> (Vec<InstanceBatch>, u32, Option<Aabb>) {
    visible_slot_scratch.clear();
    gpu_instances_out.clear();

    if layer_mask.is_empty() {
        return (Vec::new(), 0, None);
    }

    bvh.query_frustum(frustum, visible_slot_scratch);
    visible_slot_scratch.extend_from_slice(unbounded_slots);

    visible_slot_scratch.retain(|&slot| {
        resolved.get(slot as usize).is_some_and(|r| {
            (!shadow_only || r.instance.cast_shadow) && r.instance.layer_mask.intersects(layer_mask)
        })
    });

    visible_slot_scratch.sort_unstable_by(|&a, &b| {
        let ra = &resolved[a as usize].instance;
        let rb = &resolved[b as usize].instance;
        cmp_instances_canonical(ra, rb).then_with(|| a.cmp(&b))
    });

    let mut batches: Vec<InstanceBatch> = Vec::new();
    let mut visible_bounds: Option<Aabb> = None;

    for &slot in visible_slot_scratch.iter() {
        let entry = &resolved[slot as usize];
        let gpu_idx = gpu_instances_out.len() as u32;
        gpu_instances_out.push(entry.instance.to_gpu_instance());
        if let Some(wb) = entry.world_bounds {
            visible_bounds = Some(match visible_bounds {
                Some(acc) => acc.union(wb),
                None => wb,
            });
        }

        if let Some(last) = batches.last_mut()
            && last.mesh_id == entry.instance.mesh_id
        {
            last.instance_count = last.instance_count.saturating_add(1);
        } else {
            batches.push(InstanceBatch {
                mesh_id: entry.instance.mesh_id,
                first_instance: gpu_idx,
                instance_count: 1,
            });
        }
    }

    let visible_count = gpu_instances_out.len() as u32;
    (batches, visible_count, visible_bounds)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use core::mem::{align_of, offset_of, size_of};
    use unbound_3d_core::{Aabb, Frustum, Mat4, Vec3};

    use super::{GpuInstanceData, MeshId, SceneInstance, build_scene_bvh, cull_and_batch_view};
    use crate::math::{look_at_rh_glam, orthographic_rh_zo_glam, perspective_rh_zo_reverse_z_glam};

    #[test]
    fn gpu_instance_data_layout_is_strictly_96_bytes_and_pod() {
        assert_eq!(size_of::<GpuInstanceData>(), 96);
        assert_eq!(align_of::<GpuInstanceData>(), 4);
        assert_eq!(offset_of!(GpuInstanceData, model_col0), 0);
        assert_eq!(offset_of!(GpuInstanceData, model_col1), 16);
        assert_eq!(offset_of!(GpuInstanceData, model_col2), 32);
        assert_eq!(offset_of!(GpuInstanceData, model_col3), 48);
        assert_eq!(offset_of!(GpuInstanceData, color_tint), 64);
        assert_eq!(offset_of!(GpuInstanceData, material_params), 80);

        let id = GpuInstanceData::identity();
        let bytes = bytemuck::bytes_of(&id);
        assert_eq!(bytes.len(), 96);
    }

    #[test]
    fn cull_and_batch_groups_1200_instances_by_mesh_and_culls_per_view_independently() {
        let mut local_bounds = BTreeMap::new();
        let unit_box = Aabb::new([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
        local_bounds.insert(MeshId(1), unit_box);
        local_bounds.insert(MeshId(2), unit_box);

        let mut instances = Vec::with_capacity(1200);
        for i in 0..1000_u32 {
            let gx = (i % 40) as f32 * 0.4 - 7.8;
            let gz = (i / 40) as f32 * 0.4 - 5.0;
            instances.push(SceneInstance::new(
                i,
                MeshId(1),
                Mat4::from_translation(Vec3::new(gx, 0.0, gz)),
            ));
        }
        for i in 0..200_u32 {
            instances.push(SceneInstance::new(
                1000 + i,
                MeshId(2),
                Mat4::from_translation(Vec3::new(i as f32 * 2.0, 0.0, -200.0)),
            ));
        }

        let (resolved, bvh, unbounded) = build_scene_bvh(&instances, &local_bounds);
        assert!(unbounded.is_empty());
        assert_eq!(resolved.len(), 1200);

        let main_vp =
            perspective_rh_zo_reverse_z_glam(core::f32::consts::FRAC_PI_3, 1.0, 0.5, 60.0)
                * look_at_rh_glam(Vec3::new(0.0, 12.0, 22.0), Vec3::ZERO, Vec3::Y);
        let main_frustum = Frustum::from_view_proj_reverse_z(main_vp);

        let mut slot_scratch = Vec::new();
        let mut gpu_out = Vec::new();
        let (batches, visible, _) = cull_and_batch_view(
            &resolved,
            &bvh,
            &unbounded,
            &main_frustum,
            false,
            &mut slot_scratch,
            &mut gpu_out,
        );
        assert_eq!(visible, 1000);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].mesh_id, MeshId(1));
        assert_eq!(batches[0].first_instance, 0);
        assert_eq!(batches[0].instance_count, 1000);

        let shadow_vp = orthographic_rh_zo_glam(3.0, 1.0, 1.0, 40.0)
            * look_at_rh_glam(Vec3::new(0.0, 20.0, 0.01), Vec3::ZERO, Vec3::Y);
        let shadow_frustum = Frustum::from_view_proj(shadow_vp);
        let (_, shadow_visible, _) = cull_and_batch_view(
            &resolved,
            &bvh,
            &unbounded,
            &shadow_frustum,
            true,
            &mut slot_scratch,
            &mut gpu_out,
        );
        assert!(shadow_visible > 0 && shadow_visible < visible);
    }

    #[test]
    fn bounds_mode_three_states_integrate_with_per_view_and_per_shadow_culling() {
        use unbound_3d_core::{BoundsMode, Mat3x4, compute_per_joint_union_aabb};

        let mut local_bounds = BTreeMap::new();
        let tight_box = Aabb::new([-0.2, -0.2, -0.2], [0.2, 0.2, 0.2]);
        local_bounds.insert(MeshId(1), tight_box);

        let main_vp = orthographic_rh_zo_glam(1.0, 1.0, 0.1, 10.0)
            * look_at_rh_glam(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let main_frustum = Frustum::from_view_proj(main_vp);

        let shadow_vp = orthographic_rh_zo_glam(1.0, 1.0, 0.1, 10.0)
            * look_at_rh_glam(Vec3::new(0.0, 5.0, 0.01), Vec3::ZERO, Vec3::Y);
        let shadow_frustum = Frustum::from_view_proj(shadow_vp);

        let pose_mats = [
            Mat3x4::IDENTITY,
            Mat3x4::from_mat4(Mat4::from_translation(Vec3::new(-1.6, 0.0, 0.0))),
        ];
        let joint_bounds = [tight_box, tight_box];
        let model_at_2 = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
        let union_aabb = compute_per_joint_union_aabb(&pose_mats, &joint_bounds, model_at_2)
            .expect("union aabb");

        let instances = vec![
            SceneInstance::new(0, MeshId(1), model_at_2)
                .with_bounds_mode(BoundsMode::conservative_static(0.0)),
            SceneInstance::new(1, MeshId(1), model_at_2)
                .with_bounds_mode(BoundsMode::conservative_static(1.2))
                .with_skin_palette_offset(Some(4)),
            SceneInstance::new(2, MeshId(1), model_at_2)
                .with_bounds_mode(BoundsMode::per_joint_union(union_aabb))
                .with_skin_palette_offset(Some(8)),
            SceneInstance::new(
                3,
                MeshId(1),
                Mat4::from_translation(Vec3::new(500.0, 0.0, 0.0)),
            )
            .with_bounds_mode(BoundsMode::disabled())
            .with_cast_shadow(false)
            .with_skin_palette_offset(Some(12)),
        ];

        let (resolved, bvh, unbounded) = build_scene_bvh(&instances, &local_bounds);
        assert_eq!(resolved.len(), 4);
        assert_eq!(unbounded.len(), 1);

        let mut slots = Vec::new();
        let mut gpu_out = Vec::new();
        let (main_batches, main_vis, _) = cull_and_batch_view(
            &resolved,
            &bvh,
            &unbounded,
            &main_frustum,
            false,
            &mut slots,
            &mut gpu_out,
        );
        assert_eq!(main_vis, 3);
        assert_eq!(main_batches.len(), 1);
        assert_eq!(gpu_out[0].material_params[3].to_bits(), 4);
        assert_eq!(gpu_out[1].material_params[3].to_bits(), 8);
        assert_eq!(gpu_out[2].material_params[3].to_bits(), 12);

        let (_, shadow_vis, _) = cull_and_batch_view(
            &resolved,
            &bvh,
            &unbounded,
            &shadow_frustum,
            true,
            &mut slots,
            &mut gpu_out,
        );
        assert_eq!(shadow_vis, 2);
    }

    #[test]
    fn scene_instance_history_and_pass_bucket_default_and_fallback_safely() {
        use crate::batching::RenderPassBucket;

        let curr = Mat4::from_translation(Vec3::new(3.0, 1.0, -2.0));
        let prev = Mat4::from_translation(Vec3::new(2.0, 1.0, -2.0));
        let inst = SceneInstance::new(42, MeshId(7), curr);
        assert_eq!(inst.prev_model_matrix, None);
        assert_eq!(inst.pass_bucket, RenderPassBucket::Opaque);
        assert_eq!(inst.effective_prev_model_mat4(), curr);

        let with_hist = inst
            .with_prev_model_mat4(prev)
            .with_pass_bucket(RenderPassBucket::Transparent);
        assert_eq!(with_hist.prev_model_mat4(), Some(prev));
        assert_eq!(with_hist.effective_prev_model_mat4(), prev);
        assert_eq!(with_hist.pass_bucket, RenderPassBucket::Transparent);

        let mut nan_prev = prev.to_cols_array_2d();
        nan_prev[0][0] = f32::NAN;
        let broken = inst.with_prev_model_matrix(Some(nan_prev));
        assert_eq!(broken.prev_model_mat4(), None);
        assert_eq!(broken.effective_prev_model_mat4(), curr);

        let mut value = serde_json::to_value(inst).expect("serialize scene instance");
        let obj = value.as_object_mut().expect("object");
        obj.remove("prev_model_matrix");
        obj.remove("pass_bucket");
        let decoded: SceneInstance =
            serde_json::from_value(value).expect("deserialize legacy scene instance");
        assert_eq!(decoded.prev_model_matrix, None);
        assert_eq!(decoded.pass_bucket, RenderPassBucket::Opaque);
    }
}
