//! 多物体 GPU Instancing 实例数据布局、Vulkan 顶点流描述与按网格合批构建器。

use std::collections::BTreeMap;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{Aabb, Bvh, BvhItem, Frustum, Mat4, transform_aabb};

/// 多网格资源池中的稳定网格逻辑标识。
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct MeshId(pub u32);

impl MeshId {
    /// 构造指定原始编号的网格标识。
    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// 返回底层 `u32` 编号。
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// CPU 侧场景实例提交描述符（关联网格池条目、世界变换矩阵与每实例颜色/材质调制）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SceneInstance {
    /// 稳定实例标识（用于 BVH 增量同步与确定性合批排序）。
    pub instance_id: u32,
    /// 引用的网格资源池标识。
    pub mesh_id: MeshId,
    /// 列主序 4x4 世界模型变换矩阵。
    pub model_matrix: [[f32; 4]; 4],
    /// 每实例线性空间颜色/透明度乘子（默认 `[1.0, 1.0, 1.0, 1.0]` 保持原材质不变）。
    pub base_color_tint: [f32; 4],
    /// 每实例材质调制参数：`[roughness_scale, metallic_offset, emissive_scale, reserved]`。
    pub material_params: [f32; 4],
    /// 是否参与方向光阴影深度 Pass 投射。
    pub cast_shadow: bool,
    /// 粗粒度显隐开关（`false` 时不计入本帧渲染提交）。
    pub visible: bool,
}

impl SceneInstance {
    /// 使用 `glam::Mat4` 构造默认可见且投射阴影的场景实例。
    #[must_use]
    pub fn new(instance_id: u32, mesh_id: MeshId, model_matrix: Mat4) -> Self {
        Self::from_cols_array_2d(instance_id, mesh_id, model_matrix.to_cols_array_2d())
    }

    /// 使用列主序二维数组构造默认场景实例。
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
        }
    }

    /// 设置每实例线性空间颜色/透明度乘子。
    #[must_use]
    pub const fn with_color_tint(mut self, tint: [f32; 4]) -> Self {
        self.base_color_tint = tint;
        self
    }

    /// 设置每实例材质调制参数（粗糙度倍率、金属度偏移、自发光倍率）。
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

    /// 设置是否向阴影贴图投射阴影。
    #[must_use]
    pub const fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// 设置实例可见性开关。
    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// 以 `glam::Mat4` 读取模型变换矩阵。
    #[inline]
    #[must_use]
    pub fn model_mat4(&self) -> Mat4 {
        Mat4::from_cols_array_2d(&self.model_matrix)
    }

    /// 转换为严格 96 字节对齐的 GPU 实例缓冲记录（自动消毒非有限浮点值）。
    #[must_use]
    pub fn to_gpu_instance(&self) -> GpuInstanceData {
        let m = self.model_matrix;
        let finite_mat = m.iter().flatten().all(|v| v.is_finite());
        let cols = if finite_mat {
            m
        } else {
            Mat4::IDENTITY.to_cols_array_2d()
        };
        let sanitize_non_neg = |v: f32, fallback: f32| {
            if v.is_finite() { v.max(0.0) } else { fallback }
        };
        let sanitize_unit = |v: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                fallback
            }
        };
        let sanitize_signed = |v: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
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
                0.0,
            ],
        }
    }
}

/// GPU 实例顶点流结构体（严格 96 字节、`#[repr(C)]`、`Pod`），绑定至 Vulkan Binding 1。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuInstanceData {
    /// 世界模型矩阵第 0 列（location 5）。
    pub model_col0: [f32; 4],
    /// 世界模型矩阵第 1 列（location 6）。
    pub model_col1: [f32; 4],
    /// 世界模型矩阵第 2 列（location 7）。
    pub model_col2: [f32; 4],
    /// 世界模型矩阵第 3 列（location 8）。
    pub model_col3: [f32; 4],
    /// 每实例线性颜色与透明度乘子（location 9）。
    pub color_tint: [f32; 4],
    /// 每实例材质调制参数（location 10）。
    pub material_params: [f32; 4],
}

impl GpuInstanceData {
    /// 构造单位变换、无色彩/材质偏移的默认实例数据（供单物体向后兼容路径复用）。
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

    /// 返回 PBR 主通道的 Binding 1 实例化顶点输入描述（locations 5..=10）。
    #[must_use]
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

    /// 返回阴影深度通道的 Binding 1 实例化顶点输入描述（仅绑定模型矩阵 locations 5..=8）。
    #[must_use]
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
}

/// 单个同网格实例化绘制批次（对应 Instance Buffer 中一段连续区间）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstanceBatch {
    /// 所属网格资源池标识。
    pub mesh_id: MeshId,
    /// 在当前 Pass 实例缓冲中的起始实例索引（传给 `cmd_draw_indexed` 的 `firstInstance`）。
    pub first_instance: u32,
    /// 本批次合并绘制的实例数量（传给 `cmd_draw_indexed` 的 `instanceCount`）。
    pub instance_count: u32,
}

/// 内部已解析世界包围盒的活动实例条目。
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedInstance {
    pub(crate) instance: SceneInstance,
    pub(crate) world_bounds: Aabb,
}

/// 从原始场景实例列表与各网格局部包围盒映射构建解析列表与 SAH BVH。
pub(crate) fn build_scene_bvh(
    instances: &[SceneInstance],
    mesh_local_bounds: &BTreeMap<MeshId, Aabb>,
) -> (Vec<ResolvedInstance>, Bvh) {
    let mut resolved = Vec::with_capacity(instances.len());
    let mut bvh_items = Vec::with_capacity(instances.len());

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
        let model = inst.model_mat4();
        let world_bounds = transform_aabb(local_aabb, model);
        if !world_bounds.is_valid() {
            continue;
        }
        let slot = resolved.len() as u32;
        resolved.push(ResolvedInstance {
            instance: inst,
            world_bounds,
        });
        bvh_items.push(BvhItem::new(slot, world_bounds));
    }

    let bvh = Bvh::build(&bvh_items);
    (resolved, bvh)
}

/// 对指定视锥执行 BVH 剔除并按 `(MeshId, instance_id)` 确定性合批，输出连续 [`GpuInstanceData`] 与批次列表。
///
/// 返回 `(batches, visible_count, combined_visible_bounds)`。
pub(crate) fn cull_and_batch_view(
    resolved: &[ResolvedInstance],
    bvh: &Bvh,
    frustum: &Frustum,
    shadow_only: bool,
    visible_slot_scratch: &mut Vec<u32>,
    gpu_instances_out: &mut Vec<GpuInstanceData>,
) -> (Vec<InstanceBatch>, u32, Option<Aabb>) {
    visible_slot_scratch.clear();
    gpu_instances_out.clear();

    bvh.query_frustum(frustum, visible_slot_scratch);

    if shadow_only {
        visible_slot_scratch.retain(|&slot| {
            resolved
                .get(slot as usize)
                .is_some_and(|r| r.instance.cast_shadow)
        });
    }

    // 按 (mesh_id, instance_id, slot) 确定性排序，使同网格实例自然连续以便合并为单个 GPU Instancing 批次。
    visible_slot_scratch.sort_unstable_by(|&a, &b| {
        let ra = &resolved[a as usize].instance;
        let rb = &resolved[b as usize].instance;
        ra.mesh_id
            .cmp(&rb.mesh_id)
            .then_with(|| ra.instance_id.cmp(&rb.instance_id))
            .then_with(|| a.cmp(&b))
    });

    let mut batches: Vec<InstanceBatch> = Vec::new();
    let mut visible_bounds: Option<Aabb> = None;

    for &slot in visible_slot_scratch.iter() {
        let entry = &resolved[slot as usize];
        let gpu_idx = gpu_instances_out.len() as u32;
        gpu_instances_out.push(entry.instance.to_gpu_instance());
        visible_bounds = Some(match visible_bounds {
            Some(acc) => acc.union(entry.world_bounds),
            None => entry.world_bounds,
        });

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
        // 1000 个 MeshId(1) 位于视野内 x/z ∈ [-8, 8]。
        for i in 0..1000_u32 {
            let gx = (i % 40) as f32 * 0.4 - 7.8;
            let gz = (i / 40) as f32 * 0.4 - 5.0;
            instances.push(SceneInstance::new(
                i,
                MeshId(1),
                Mat4::from_translation(Vec3::new(gx, 0.0, gz)),
            ));
        }
        // 200 个 MeshId(2) 位于远端 z = -200（主相机与阴影相机均不可见）。
        for i in 0..200_u32 {
            instances.push(SceneInstance::new(
                1000 + i,
                MeshId(2),
                Mat4::from_translation(Vec3::new(i as f32 * 2.0, 0.0, -200.0)),
            ));
        }

        let (resolved, bvh) = build_scene_bvh(&instances, &local_bounds);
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

        // 阴影视锥仅覆盖 x/z ∈ [-3, 3]，应独立剔除更多实例。
        let shadow_vp = orthographic_rh_zo_glam(3.0, 1.0, 1.0, 40.0)
            * look_at_rh_glam(Vec3::new(0.0, 20.0, 0.01), Vec3::ZERO, Vec3::Y);
        let shadow_frustum = Frustum::from_view_proj(shadow_vp);
        let (_, shadow_visible, _) = cull_and_batch_view(
            &resolved,
            &bvh,
            &shadow_frustum,
            true,
            &mut slot_scratch,
            &mut gpu_out,
        );
        assert!(shadow_visible > 0 && shadow_visible < visible);
    }
}
