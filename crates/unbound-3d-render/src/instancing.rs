//! 多物体 GPU Instancing 实例数据布局、Vulkan 顶点流描述与按网格合批构建器。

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
    /// 可选全局 SSBO 骨骼矩阵池起始偏移索引（`Some(offset)` 时在蒙皮着色器中按 `offset + joint_idx` 采样）。
    pub skin_palette_offset: Option<u32>,
    /// 实例包围盒剔除模式（默认 `BoundsMode::ConservativeStatic { padding: 0.0 }`）。
    pub bounds_mode: BoundsMode,
    /// 64 位 CPU/场景级渲染层掩码（默认 [`RenderLayerMask::DEFAULT`]，与硬件 Stencil 无关）。
    #[serde(default)]
    pub layer_mask: RenderLayerMask,
    /// 可选通用材质句柄（默认 [`MaterialHandle::INVALID`]，供自定义策略与 Bindless 材质池索引）。
    #[serde(default)]
    pub material_handle: MaterialHandle,
    /// 上一帧世界模型变换矩阵（`None` 表示首帧或静止回退，避免跳变伪影）。
    #[serde(default)]
    pub prev_model_matrix: Option<[[f32; 4]; 4]>,
    /// 实例所属三队列渲染排序桶（默认 [`RenderPassBucket::Opaque`]）。
    #[serde(default)]
    pub pass_bucket: RenderPassBucket,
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
            skin_palette_offset: None,
            bounds_mode: BoundsMode::ConservativeStatic { padding: 0.0 },
            layer_mask: RenderLayerMask::DEFAULT,
            material_handle: MaterialHandle::INVALID,
            prev_model_matrix: None,
            pass_bucket: RenderPassBucket::Opaque,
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

    /// 设置实例在全局 SSBO 骨骼矩阵池中的起始矩阵偏移索引（多实例可共享同一偏移实现大群共享动画池）。
    #[must_use]
    pub const fn with_skin_palette_offset(mut self, offset: Option<u32>) -> Self {
        self.skin_palette_offset = offset;
        self
    }

    /// 设置实例的包围盒剔除模式（[`BoundsMode::ConservativeStatic`] / [`BoundsMode::PerJointUnion`] / [`BoundsMode::Disabled`]）。
    #[must_use]
    pub const fn with_bounds_mode(mut self, bounds_mode: BoundsMode) -> Self {
        self.bounds_mode = bounds_mode;
        self
    }

    /// 设置实例所属的 64 位 [`RenderLayerMask`] 渲染层掩码。
    #[must_use]
    pub const fn with_layer_mask(mut self, layer_mask: RenderLayerMask) -> Self {
        self.layer_mask = layer_mask;
        self
    }

    /// 设置实例关联的通用 [`MaterialHandle`] 材质句柄。
    #[must_use]
    pub const fn with_material_handle(mut self, material_handle: MaterialHandle) -> Self {
        self.material_handle = material_handle;
        self
    }

    /// 设置上一帧世界模型变换矩阵（原始列主序数组，`None` 表示无历史回退）。
    #[must_use]
    pub const fn with_prev_model_matrix(
        mut self,
        prev_model_matrix: Option<[[f32; 4]; 4]>,
    ) -> Self {
        self.prev_model_matrix = prev_model_matrix;
        self
    }

    /// 使用 `glam::Mat4` 设置上一帧世界模型变换矩阵。
    #[must_use]
    pub fn with_prev_model_mat4(mut self, prev_model_matrix: Mat4) -> Self {
        self.prev_model_matrix = Some(prev_model_matrix.to_cols_array_2d());
        self
    }

    /// 设置实例所属三队列渲染排序桶（[`RenderPassBucket`]）。
    #[must_use]
    pub const fn with_pass_bucket(mut self, pass_bucket: RenderPassBucket) -> Self {
        self.pass_bucket = pass_bucket;
        self
    }

    /// 以 `glam::Mat4` 读取模型变换矩阵。
    #[inline]
    #[must_use]
    pub fn model_mat4(&self) -> Mat4 {
        Mat4::from_cols_array_2d(&self.model_matrix)
    }

    /// 以 `glam::Mat4` 读取上一帧模型变换矩阵（若未设置或含非有限值则返回 `None`）。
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

    /// 返回生效的上一帧模型变换矩阵；无历史或含非有限值时安全回退至当前帧 `model_mat4()`（零速度）。
    #[inline]
    #[must_use]
    pub fn effective_prev_model_mat4(&self) -> Mat4 {
        self.prev_model_mat4().unwrap_or_else(|| self.model_mat4())
    }

    /// 转换为严格 96 字节对齐的 GPU 实例缓冲记录（自动消毒非有限浮点值）。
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

    /// 返回 PBR 蒙皮通道的 Binding 2 实例化顶点输入描述（locations 5..=10 与 location 13 `u32` 骨骼池偏移）。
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

    /// 返回阴影蒙皮通道的 Binding 2 实例化顶点输入描述（locations 5..=8 与 location 13 `u32` 骨骼池偏移）。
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

/// 确定性实例合批排序键：按 `(mesh_id, instance_id)` 全序排列。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceSortKey {
    /// 所属网格资源池标识。
    pub mesh_id: MeshId,
    /// 稳定实例逻辑标识。
    pub instance_id: u32,
}

impl InstanceSortKey {
    /// 从 [`SceneInstance`] 提取确定性实例排序键。
    #[inline]
    #[must_use]
    pub const fn from_instance(instance: &SceneInstance) -> Self {
        Self {
            mesh_id: instance.mesh_id,
            instance_id: instance.instance_id,
        }
    }
}

/// 已解析世界包围盒的活动实例条目。
#[derive(Debug, Clone, Copy)]
pub struct ResolvedInstance {
    /// 原始场景实例描述。
    pub instance: SceneInstance,
    /// `None` 表示 `BoundsMode::Disabled`（免剔除直通实例）。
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

/// 从原始场景实例列表与各网格局部包围盒映射构建规范化解析列表、SAH BVH 与免剔除槽位表。
///
/// 构建前先按 `(mesh_id, instance_id, gpu_bytes, cast_shadow)` 执行全序归约，确保同集合正序/反序/乱序输入
/// 均生成逐比特一致的槽位表、BVH 与后续合批字节流。
///
/// 依据每个实例的 [`BoundsMode`] 分发：
/// - `ConservativeStatic`：按保守 `padding` 扩展局部 AABB 后变换至世界空间入 BVH；
/// - `PerJointUnion`：优先使用实时骨骼并集世界 AABB 入 BVH；
/// - `Disabled`：不入 BVH，直接记入 `unbounded_slots`，在主视口与阴影视口均免剔除直通。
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

    // 规范化全序排列，彻底消除输入切片顺序对槽位索引、BVH 拓扑与合批字节流的影响。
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

/// 对指定视锥执行 BVH 剔除并合入 `BoundsMode::Disabled` 免剔除实例，再按 `(MeshId, instance_id)` 确定性合批。
///
/// 返回 `(batches, visible_count, combined_visible_bounds)`。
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

/// 对指定视锥执行 BVH 剔除、64 位 [`RenderLayerMask`] 分层过滤并合入 `BoundsMode::Disabled` 免剔除实例，
/// 再按 `(MeshId, instance_id)` 确定性合批。
///
/// 返回 `(batches, visible_count, combined_visible_bounds)`。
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

    // 按规范化全序键排序，使同网格实例自然连续以便合并为单个 GPU Instancing 批次。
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

        // 阴影视锥仅覆盖 x/z ∈ [-3, 3]，应独立剔除更多实例。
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

        // 主视锥与阴影视锥均聚焦在原点附近 x ∈ [-1, 1]。
        let main_vp = orthographic_rh_zo_glam(1.0, 1.0, 0.1, 10.0)
            * look_at_rh_glam(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let main_frustum = Frustum::from_view_proj(main_vp);

        let shadow_vp = orthographic_rh_zo_glam(1.0, 1.0, 0.1, 10.0)
            * look_at_rh_glam(Vec3::new(0.0, 5.0, 0.01), Vec3::ZERO, Vec3::Y);
        let shadow_frustum = Frustum::from_view_proj(shadow_vp);

        // 4 个实例均置于 x = 2.0（默认静止包围盒位于主视锥与阴影视锥之外）：
        // - id 0: ConservativeStatic { padding: 0.0 } -> 应被剔除；
        // - id 1: ConservativeStatic { padding: 1.2 } -> 扩展后进入 [-1, 1]，主/阴影均可见；
        // - id 2: PerJointUnion（骨骼向左延伸 -1.6m 进入视锥）-> 主/阴影均可见；
        // - id 3: Disabled（置身极远端 x = 500.0 且 cast_shadow = false）-> 主视口必可见，阴影因 cast_shadow=false 不绘制。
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
        // 主视口：id 1、id 2、id 3 可见，id 0 被剔除。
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
        // 阴影视口：id 1、id 2 可见（id 0 被剔除，id 3 关闭了阴影投射）。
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

        // 非有限历史矩阵必须安全回退为当前帧矩阵。
        let mut nan_prev = prev.to_cols_array_2d();
        nan_prev[0][0] = f32::NAN;
        let broken = inst.with_prev_model_matrix(Some(nan_prev));
        assert_eq!(broken.prev_model_mat4(), None);
        assert_eq!(broken.effective_prev_model_mat4(), curr);

        // 缺少新字段的旧版 JSON 必须向后兼容反序列化。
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
