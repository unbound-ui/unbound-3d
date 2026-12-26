//! 通用可插拔 CSM（Cascaded Shadow Maps）级联方向光阴影零件（[`CsmShadowPart`]）。
//!
//! 以 [`crate::shadow_cascades`] 为单一真源，提供：
//! - 纯 CPU 确定性 PSSM（Practical Split Scheme）级联视锥分割、精确 8 顶点包覆与纹素对齐正交光空间投影（[`compute_csm_cascades`] / [`compute_csm_cascades_with_aspect`]）；
//! - 面向画风中立 `unbound.csm_shadow` Slang 模块的 384 字节 `std140/std430` [`CsmShadowUniform`] 打包与 2D Atlas 切片布局（[`CsmAtlasTile`]）；
//! - 按每级联光空间视锥平面与 64 位 [`RenderLayerMask`] 双重过滤阴影投射体（[`CsmCascadePlan::cull_casters`]）；
//! - 面向任意自定义 `RenderStrategy` 的独立多级联纯深度 Pass 注入（[`CsmShadowPart::attach`] / [`CsmShadowPart::attach_with_aspect`]），
//!   外部 PBR、风格化 Toon 或计算着色器消费者无需私有后门即可复用 1..=4 级联阴影贴图。

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CameraState, CullMode, FrontFace, RenderLayerMask, ViewFrustumPlanes};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    CompareOp, DepthState, DepthStencilAttachmentDesc, DrawCommand, DrawPrimitive,
    GraphicsPipelineDesc, LoadOp, PassCommand, PassDesc, PassKind, PassResourceAccess,
    PassResourceBinding, PolygonMode, PrimitiveTopology, RenderError, RenderResult,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage,
    StencilState, StoreOp, StrategyFramePlan,
};

use crate::passes::position_only_pbr_vertex_layout;
use crate::passes::shaders_spv::CSM_SHADOW_VERT_SPV;
use crate::shadow_cascades::{CsmCameraInput, CsmCascadeSet, CsmConfig};

/// 允许的最大 CSM 级联数量。
pub const MAX_CSM_CASCADES: u32 = 4;

/// 默认相机宽高比（用于未显式传入视口宽高比的 [`compute_csm_cascades`] 入口）。
const DEFAULT_CSM_ASPECT: f32 = 16.0 / 9.0;

/// 级联过渡混合带占当前级联深度跨度的最大合法比例。
pub const MAX_CSM_CASCADE_BLEND_FRACTION: f32 = 0.5;

/// CSM 阴影深度通道 Push Constants（128 字节）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct CsmShadowPushConstants {
    light_view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
}

/// 画风中立 PCF（Percentage-Closer Filtering）采样核档位。
///
/// 数值编码与 `unbound.csm_shadow` Slang 模块中的 `CSM_PCF_*` 常量严格一致。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u32)]
pub enum CsmPcfKernel {
    /// 关闭滤波（单点硬阴影，1 tap）。
    None = 0,
    /// 3x3 均匀核滤波（9 taps）。
    #[default]
    Pcf3x3 = 1,
    /// 5x5 均匀核滤波（25 taps）。
    Pcf5x5 = 2,
}

impl CsmPcfKernel {
    /// 返回与 `unbound.csm_shadow` 对齐的整数编码。
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// 返回单轴半宽（`0` = 单点，`1` = 3x3，`2` = 5x5）。
    #[inline]
    #[must_use]
    pub const fn half_width(self) -> i32 {
        match self {
            Self::None => 0,
            Self::Pcf3x3 => 1,
            Self::Pcf5x5 => 2,
        }
    }
}

/// [`CsmShadowPart`] 的显式配置参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CsmShadowConfig {
    /// 级联 Pass 名称前缀（实际生成 `"{prefix}_cascade_{i}"`）。
    pub pass_name_prefix: String,
    /// 级联阴影画布名称前缀（实际生成 `"{prefix}_cascade_{i}"`）。
    pub shadow_canvas_name_prefix: String,
    /// 级联数量（合法范围：`1..=4`）。
    pub cascade_count: u32,
    /// 单张阴影贴图分辨率（正方形边长，像素，必须 `>= 1`）。
    pub resolution: u32,
    /// PSSM 对数/均匀分割混合权重（`0.0` 为纯均匀分割，`1.0` 为纯对数分割，推荐 `0.5..=0.75`）。
    pub split_lambda: f32,
    /// 阴影覆盖近裁剪距离（必须 `> 0.0`）。
    pub near_plane: f32,
    /// 阴影覆盖远裁剪距离（必须 `> near_plane`）。
    pub far_plane: f32,
    /// 平行光照射方向（从光源指向场景，必须为非零有限向量）。
    pub light_direction: [f32; 3],
    /// 阴影正交视锥体的基础覆盖半径参考（世界单位，必须 `> 0.0`）。
    pub scene_radius: f32,
    /// 按 64 位 [`RenderLayerMask`] 筛选投射阴影的场景实例。
    pub layer_mask: RenderLayerMask,
    /// 阴影绘制面剔除模式（通常使用 `CullMode::Front` 或 `CullMode::Back`）。
    pub cull_mode: CullMode,
    /// 是否强制阻止死 Pass 剔除（仅在独立抓图调试、无下游采样消费者时设为 `true`）。
    pub side_effect: bool,
    /// 是否允许离屏抓帧导出。
    pub capture_output: bool,
    /// PCF 采样核档位（单点 / 3x3 / 5x5）。
    pub pcf_kernel: CsmPcfKernel,
    /// PCF 采样步长半径（单位：阴影贴图纹素，必须有限且 `>= 0.0`）。
    pub pcf_radius_texels: f32,
    /// 基础恒定深度偏移（NDC `[0, 1]` 空间，必须有限且 `>= 0.0`）。
    pub depth_bias: f32,
    /// 坡度自适应深度偏移系数（随 `1 - ndotl` 放大，必须有限且 `>= 0.0`）。
    pub slope_bias: f32,
    /// 沿世界空间几何法线的偏移系数（按级联纹素尺寸缩放，必须有限且 `>= 0.0`）。
    pub normal_bias: f32,
    /// 相邻级联过渡混合带占当前级联深度跨度的比例（合法范围 `0.0..=0.5`）。
    pub cascade_blend_fraction: f32,
    /// 沿 `-light_direction` 向后延伸的阴影投射体捕获距离（世界单位，必须有限且 `>= 0.0`）。
    pub z_extension_back: f32,
    /// 是否启用光空间纹素网格对齐（texel snapping）以消除相机平移抖动。
    pub stabilize_texels: bool,
    /// 是否为 [`CsmShadowUniform`] 生成 2x2 2D Atlas 象限 UV 布局（`false` 时生成独立纹理全象限布局）。
    pub atlas_layout: bool,
}

impl CsmShadowConfig {
    /// 构造标准 3 级联方向光阴影配置。
    #[must_use]
    pub fn standard(light_direction: [f32; 3], layer_mask: RenderLayerMask) -> Self {
        Self {
            pass_name_prefix: "csm_shadow".to_owned(),
            shadow_canvas_name_prefix: "csm_shadow_depth".to_owned(),
            cascade_count: 3,
            resolution: 512,
            split_lambda: 0.65,
            near_plane: 0.1,
            far_plane: 60.0,
            light_direction,
            scene_radius: 12.0,
            layer_mask,
            cull_mode: CullMode::Back,
            side_effect: false,
            capture_output: true,
            pcf_kernel: CsmPcfKernel::Pcf3x3,
            pcf_radius_texels: 1.0,
            depth_bias: 0.0005,
            slope_bias: 0.0015,
            normal_bias: 1.5,
            cascade_blend_fraction: 0.1,
            z_extension_back: 25.0,
            stabilize_texels: true,
            atlas_layout: false,
        }
    }

    /// 严格校验配置合法性（Fail-Fast 拦截非法级联数、零分辨率、退化光向、非法裁剪面与越界 Bias/混合参数）。
    pub fn validate(&self) -> RenderResult<()> {
        if self.pass_name_prefix.is_empty() || self.shadow_canvas_name_prefix.is_empty() {
            return Err(RenderError::InvalidInput(
                "csm shadow pass_name_prefix and shadow_canvas_name_prefix must not be empty"
                    .to_owned(),
            ));
        }
        if self.cascade_count == 0 || self.cascade_count > MAX_CSM_CASCADES {
            return Err(RenderError::InvalidInput(format!(
                "csm cascade_count ({}) must be within 1..={MAX_CSM_CASCADES}",
                self.cascade_count
            )));
        }
        if self.resolution == 0 {
            return Err(RenderError::InvalidInput(
                "csm shadow resolution must be >= 1".to_owned(),
            ));
        }
        if !self.split_lambda.is_finite() || !(0.0..=1.0).contains(&self.split_lambda) {
            return Err(RenderError::InvalidInput(format!(
                "csm split_lambda ({}) must be finite and within 0.0..=1.0",
                self.split_lambda
            )));
        }
        if !self.near_plane.is_finite()
            || !self.far_plane.is_finite()
            || self.near_plane <= 0.0
            || self.far_plane <= self.near_plane
        {
            return Err(RenderError::InvalidInput(format!(
                "csm near/far planes ({}, {}) must satisfy 0 < near < far",
                self.near_plane, self.far_plane
            )));
        }
        if !self.scene_radius.is_finite() || self.scene_radius <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "csm scene_radius ({}) must be finite and > 0",
                self.scene_radius
            )));
        }
        let dir = Vec3::from_array(self.light_direction);
        if !dir.is_finite() || dir.length_squared() < 1e-8 {
            return Err(RenderError::InvalidInput(
                "csm light_direction must be a finite non-zero vector".to_owned(),
            ));
        }
        if !self.pcf_radius_texels.is_finite() || self.pcf_radius_texels < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "csm pcf_radius_texels ({}) must be finite and >= 0.0",
                self.pcf_radius_texels
            )));
        }
        if !self.depth_bias.is_finite() || self.depth_bias < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "csm depth_bias ({}) must be finite and >= 0.0",
                self.depth_bias
            )));
        }
        if !self.slope_bias.is_finite() || self.slope_bias < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "csm slope_bias ({}) must be finite and >= 0.0",
                self.slope_bias
            )));
        }
        if !self.normal_bias.is_finite() || self.normal_bias < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "csm normal_bias ({}) must be finite and >= 0.0",
                self.normal_bias
            )));
        }
        if !self.cascade_blend_fraction.is_finite()
            || !(0.0..=MAX_CSM_CASCADE_BLEND_FRACTION).contains(&self.cascade_blend_fraction)
        {
            return Err(RenderError::InvalidInput(format!(
                "csm cascade_blend_fraction ({}) must be finite and within 0.0..={MAX_CSM_CASCADE_BLEND_FRACTION}",
                self.cascade_blend_fraction
            )));
        }
        if !self.z_extension_back.is_finite() || self.z_extension_back < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "csm z_extension_back ({}) must be finite and >= 0.0",
                self.z_extension_back
            )));
        }
        Ok(())
    }

    /// 转换为 [`crate::shadow_cascades::CsmConfig`] 单一真源配置。
    #[must_use]
    pub fn to_cascade_set_config(&self) -> CsmConfig {
        CsmConfig {
            cascade_count: self.cascade_count as usize,
            lambda: self.split_lambda,
            shadow_map_resolution: self.resolution,
            max_shadow_distance: self.far_plane,
            z_extension_back: self.z_extension_back,
            stabilize_texels: self.stabilize_texels,
        }
        .sanitized()
    }
}

/// 单个 CSM 级联的分割深度区间与光空间正交视图投影矩阵。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CsmCascadeInfo {
    /// 级联序号（`0..cascade_count`）。
    pub index: u32,
    /// 本级联视锥近边界距离。
    pub split_near: f32,
    /// 本级联视锥远边界距离。
    pub split_far: f32,
    /// 本级联对应的正交光空间视图投影矩阵（列主序，标准深度 `[0, 1]`）。
    pub light_view_proj: [[f32; 4]; 4],
}

impl CsmCascadeInfo {
    /// 提取当前级联用于阴影投射体剔除的归一化光空间视锥平面。
    #[must_use]
    pub fn frustum_planes(&self) -> ViewFrustumPlanes {
        ViewFrustumPlanes::from_view_proj(Mat4::from_cols_array_2d(&self.light_view_proj))
    }

    /// 从正交光空间投影矩阵推算当前级联单纹素对应的世界空间尺寸。
    #[must_use]
    pub fn estimated_texel_world_size(&self, resolution: u32) -> f32 {
        let res = resolution.max(1) as f32;
        let m = Mat4::from_cols_array_2d(&self.light_view_proj);
        // 正交矩阵前两行（行 0/1）的 XYZ 模长等于 1 / half_extent，故世界覆盖宽度为 2 / scale。
        let row0_len = Vec3::new(m.x_axis.x, m.y_axis.x, m.z_axis.x).length();
        let row1_len = Vec3::new(m.x_axis.y, m.y_axis.y, m.z_axis.y).length();
        let ortho_scale = row0_len.min(row1_len);
        if ortho_scale.is_finite() && ortho_scale > 1e-6 {
            2.0 / (ortho_scale * res)
        } else {
            1.0 / res
        }
    }
}

/// 完整的 CSM 多级联纯 CPU 分割计划。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CsmCascadePlan {
    /// 按级联序号递增排列的级联信息列表。
    pub cascades: Vec<CsmCascadeInfo>,
}

/// 单个级联在 2D Atlas 或独立阴影纹理中的像素视口、UV 矩形与 NDC 变换描述。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CsmAtlasTile {
    /// 级联序号（`0..cascade_count`）。
    pub cascade_index: u32,
    /// 像素视口 `[x, y, width, height]`。
    pub pixel_viewport: [u32; 4],
    /// 归一化 UV 矩形 `[u_offset, v_offset, u_scale, v_scale]`。
    pub uv_rect: [f32; 4],
    /// 供 `shadow.vert.slang::main_csm` 使用的 NDC 变换 `[scale_x, scale_y, offset_x, offset_y]`。
    pub ndc_transform: [f32; 4],
}

/// 计算各级联在 2x2 2D Atlas 或独立纹理模式下的视口与 UV 矩形布局。
#[must_use]
pub fn compute_csm_atlas_tiles(
    cascade_count: u32,
    resolution: u32,
    atlas_layout: bool,
) -> Vec<CsmAtlasTile> {
    let count = cascade_count.clamp(1, MAX_CSM_CASCADES);
    let tile_res = resolution.max(1);
    let mut tiles = Vec::with_capacity(count as usize);

    for idx in 0..count {
        if !atlas_layout || count == 1 {
            tiles.push(CsmAtlasTile {
                cascade_index: idx,
                pixel_viewport: [0, 0, tile_res, tile_res],
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                ndc_transform: [1.0, 1.0, 0.0, 0.0],
            });
        } else {
            let col = idx % 2;
            let row = idx / 2;
            let u_offset = if col == 0 { 0.0 } else { 0.5 };
            let v_offset = if row == 0 { 0.0 } else { 0.5 };
            let ndc_offset_x = if col == 0 { -0.5 } else { 0.5 };
            let ndc_offset_y = if row == 0 { -0.5 } else { 0.5 };
            tiles.push(CsmAtlasTile {
                cascade_index: idx,
                pixel_viewport: [col * tile_res, row * tile_res, tile_res, tile_res],
                uv_rect: [u_offset, v_offset, 0.5, 0.5],
                ndc_transform: [0.5, 0.5, ndc_offset_x, ndc_offset_y],
            });
        }
    }

    tiles
}

/// 面向 `unbound.csm_shadow` Slang 模块的 GPU 级联阴影 Uniform 数据块（384 字节，16 字节对齐）。
///
/// 布局与 `crates/unbound-3d-render/shaders/modules/unbound/csm_shadow.slang` 中的
/// `CsmShadowUniform` 结构体逐字节对齐。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CsmShadowUniform {
    /// 各级联光空间正交视图投影矩阵（列主序，`[0, 1]` 深度）。
    pub light_view_proj: [[[f32; 4]; 4]; MAX_CSM_CASCADES as usize],
    /// 各级联视锥切片的线性观察空间远边界深度（未启用槽位填充 `f32::MAX`）。
    pub cascade_splits: [f32; MAX_CSM_CASCADES as usize],
    /// 各级联阴影贴图单纹素对应的世界空间尺寸。
    pub cascade_texel_sizes: [f32; MAX_CSM_CASCADES as usize],
    /// 各级联在 2D Atlas 中的 UV 矩形 `[u_offset, v_offset, u_scale, v_scale]`。
    pub atlas_uv_rects: [[f32; 4]; MAX_CSM_CASCADES as usize],
    /// `[depth_bias, slope_bias, normal_bias, cascade_blend_fraction]`。
    pub bias_params: [f32; 4],
    /// `[inv_resolution, pcf_radius_texels, cascade_count, pcf_kernel]`。
    pub filter_params: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<CsmShadowUniform>() == 384);
const _: () = assert!(core::mem::align_of::<CsmShadowUniform>() >= 4);

impl CsmShadowUniform {
    /// 从单一真源 [`CsmCascadeSet`] 与 [`CsmShadowConfig`] 打包确定性 GPU Uniform。
    #[must_use]
    pub fn from_cascade_set(set: &CsmCascadeSet, config: &CsmShadowConfig) -> Self {
        let count = set.cascades().len().min(MAX_CSM_CASCADES as usize).max(1);
        let tiles = compute_csm_atlas_tiles(count as u32, config.resolution, config.atlas_layout);
        let identity = Mat4::IDENTITY.to_cols_array_2d();

        let mut light_view_proj = [identity; MAX_CSM_CASCADES as usize];
        let mut cascade_splits = [f32::MAX; MAX_CSM_CASCADES as usize];
        let mut cascade_texel_sizes = [1.0_f32; MAX_CSM_CASCADES as usize];
        let mut atlas_uv_rects = [[0.0, 0.0, 1.0, 1.0]; MAX_CSM_CASCADES as usize];

        for (i, cascade) in set.cascades().iter().take(count).enumerate() {
            light_view_proj[i] = cascade.view_proj.to_cols_array_2d();
            cascade_splits[i] = cascade.split_far;
            cascade_texel_sizes[i] = cascade.texel_world_size;
            atlas_uv_rects[i] = tiles[i].uv_rect;
        }

        let inv_resolution = 1.0 / (config.resolution.max(1) as f32);
        Self {
            light_view_proj,
            cascade_splits,
            cascade_texel_sizes,
            atlas_uv_rects,
            bias_params: [
                config.depth_bias,
                config.slope_bias,
                config.normal_bias,
                config.cascade_blend_fraction,
            ],
            filter_params: [
                inv_resolution,
                config.pcf_radius_texels,
                count as f32,
                config.pcf_kernel.as_u32() as f32,
            ],
        }
    }
}

/// 参与每级联视锥剔除过滤的阴影投射体世界空间包围球描述。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CsmCasterBounds {
    /// 渲染实例唯一标识。
    pub instance_id: u64,
    /// 世界空间包围球中心。
    pub center: [f32; 3],
    /// 世界空间包围球半径（世界单位）。
    pub radius: f32,
    /// 实例所属 64 位 [`RenderLayerMask`]。
    pub layer_mask: RenderLayerMask,
}

/// 单个级联的阴影投射体剔除结果。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CsmCascadeCullResult {
    /// 级联序号（`0..cascade_count`）。
    pub cascade_index: u32,
    /// 通过图层掩码与光空间视锥测试的可见投射体实例列表（保持输入顺序）。
    pub visible_instance_ids: Vec<u64>,
    /// 被 [`RenderLayerMask`] 过滤掉的实例数量。
    pub culled_by_layer: usize,
    /// 被当前级联光空间视锥平面剔除的实例数量。
    pub culled_by_frustum: usize,
}

impl CsmCascadePlan {
    /// 将当前级联计划与配置打包为 384 字节 [`CsmShadowUniform`]。
    #[must_use]
    pub fn pack_uniform(&self, config: &CsmShadowConfig) -> CsmShadowUniform {
        let count = self.cascades.len().min(MAX_CSM_CASCADES as usize).max(1);
        let tiles = compute_csm_atlas_tiles(count as u32, config.resolution, config.atlas_layout);
        let identity = Mat4::IDENTITY.to_cols_array_2d();

        let mut light_view_proj = [identity; MAX_CSM_CASCADES as usize];
        let mut cascade_splits = [f32::MAX; MAX_CSM_CASCADES as usize];
        let mut cascade_texel_sizes = [1.0_f32; MAX_CSM_CASCADES as usize];
        let mut atlas_uv_rects = [[0.0, 0.0, 1.0, 1.0]; MAX_CSM_CASCADES as usize];

        for (i, cascade) in self.cascades.iter().take(count).enumerate() {
            light_view_proj[i] = cascade.light_view_proj;
            cascade_splits[i] = cascade.split_far;
            cascade_texel_sizes[i] = cascade.estimated_texel_world_size(config.resolution);
            atlas_uv_rects[i] = tiles[i].uv_rect;
        }

        let inv_resolution = 1.0 / (config.resolution.max(1) as f32);
        CsmShadowUniform {
            light_view_proj,
            cascade_splits,
            cascade_texel_sizes,
            atlas_uv_rects,
            bias_params: [
                config.depth_bias,
                config.slope_bias,
                config.normal_bias,
                config.cascade_blend_fraction,
            ],
            filter_params: [
                inv_resolution,
                config.pcf_radius_texels,
                count as f32,
                config.pcf_kernel.as_u32() as f32,
            ],
        }
    }

    /// 按每级联光空间视锥平面与 [`RenderLayerMask`] 过滤阴影投射体，返回各级联可见实例清单。
    #[must_use]
    pub fn cull_casters(
        &self,
        casters: &[CsmCasterBounds],
        layer_mask: RenderLayerMask,
    ) -> Vec<CsmCascadeCullResult> {
        self.cascades
            .iter()
            .map(|cascade| {
                let frustum = cascade.frustum_planes();
                let mut visible_instance_ids = Vec::with_capacity(casters.len());
                let mut culled_by_layer = 0_usize;
                let mut culled_by_frustum = 0_usize;

                for caster in casters {
                    if !caster.layer_mask.intersects(layer_mask) {
                        culled_by_layer += 1;
                        continue;
                    }
                    let center = Vec3::from_array(caster.center);
                    let radius = if caster.radius.is_finite() {
                        caster.radius.max(0.0)
                    } else {
                        0.0
                    };
                    if center.is_finite() && frustum.intersects_sphere(center, radius) {
                        visible_instance_ids.push(caster.instance_id);
                    } else {
                        culled_by_frustum += 1;
                    }
                }

                CsmCascadeCullResult {
                    cascade_index: cascade.index,
                    visible_instance_ids,
                    culled_by_layer,
                    culled_by_frustum,
                }
            })
            .collect()
    }
}

/// 基于 [`crate::shadow_cascades::CsmCascadeSet`] 单一真源计算级联集合。
fn compute_csm_cascade_set(
    config: &CsmShadowConfig,
    camera: &CameraState,
    aspect: f32,
) -> RenderResult<CsmCascadeSet> {
    config.validate()?;
    if !aspect.is_finite() || aspect <= 0.0 {
        return Err(RenderError::InvalidInput(format!(
            "csm viewport aspect ({aspect}) must be finite and > 0.0"
        )));
    }

    let mut cam_input = CsmCameraInput::from_camera_state(camera, aspect);
    cam_input.near = config.near_plane;
    cam_input.far = config.far_plane;

    let set_cfg = config.to_cascade_set_config();
    let light_dir = Vec3::from_array(config.light_direction);
    Ok(CsmCascadeSet::compute(cam_input, light_dir, set_cfg))
}

/// 纯 CPU 确定性计算 PSSM 级联分割平面与各向稳定（含 texel snapping）的正交光空间矩阵。
pub fn compute_csm_cascades(
    config: &CsmShadowConfig,
    camera: &CameraState,
) -> RenderResult<CsmCascadePlan> {
    compute_csm_cascades_with_aspect(config, camera, DEFAULT_CSM_ASPECT)
}

/// 指定视口宽高比计算 PSSM 级联分割平面与精确 8 顶点视锥包覆的正交光空间矩阵。
pub fn compute_csm_cascades_with_aspect(
    config: &CsmShadowConfig,
    camera: &CameraState,
    aspect: f32,
) -> RenderResult<CsmCascadePlan> {
    let set = compute_csm_cascade_set(config, camera, aspect)?;
    Ok(set.to_upstream_cascade_plan())
}

/// [`CsmShadowPart::attach`] 挂载后向调用方策略返回的输出句柄集合。
#[derive(Debug, Clone, PartialEq)]
pub struct CsmShadowOutputs {
    /// 纯 CPU 计算出的全部级联分割区间与光空间矩阵。
    pub cascade_plan: CsmCascadePlan,
    /// 与 `unbound.csm_shadow` Slang 模块逐字节对齐的 384 字节级联阴影 Uniform。
    pub shadow_uniform: CsmShadowUniform,
    /// 各级联对应的 Atlas / 独立切片视口与 UV 矩形描述。
    pub atlas_tiles: Vec<CsmAtlasTile>,
    /// 各级联对应的 Pass 名称列表（与 `shadow_canvases` 一一对应）。
    pub pass_names: Vec<String>,
    /// 各级联对应的 `D32Float` 阴影深度画布句柄列表。
    pub shadow_canvases: Vec<CanvasId>,
    /// 共用的纯深度阴影 Graphics PSO 句柄。
    pub pipeline: ShaderPipelineHandle,
}

/// 可插拔 CSM 级联阴影零件。
#[derive(Debug, Clone)]
pub struct CsmShadowPart {
    config: CsmShadowConfig,
}

impl CsmShadowPart {
    /// 校验配置并创建 CSM 级联阴影零件实例。
    pub fn new(config: CsmShadowConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 返回当前配置只读引用。
    #[must_use]
    pub const fn config(&self) -> &CsmShadowConfig {
        &self.config
    }

    /// 向调用方的 [`StrategyFramePlan`] 注入多级联阴影深度画布、纯深度 PSO 与级联绘制 Pass。
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        camera: &CameraState,
        model: [[f32; 4]; 4],
    ) -> RenderResult<CsmShadowOutputs> {
        self.attach_with_aspect(plan, camera, DEFAULT_CSM_ASPECT, model)
    }

    /// 指定视口宽高比向 [`StrategyFramePlan`] 注入多级联阴影深度画布、纯深度 PSO 与级联绘制 Pass。
    pub fn attach_with_aspect(
        &self,
        plan: &mut StrategyFramePlan,
        camera: &CameraState,
        aspect: f32,
        model: [[f32; 4]; 4],
    ) -> RenderResult<CsmShadowOutputs> {
        let cascade_set = compute_csm_cascade_set(&self.config, camera, aspect)?;
        let cascade_plan = cascade_set.to_upstream_cascade_plan();
        let shadow_uniform = CsmShadowUniform::from_cascade_set(&cascade_set, &self.config);
        let atlas_tiles = compute_csm_atlas_tiles(
            self.config.cascade_count,
            self.config.resolution,
            self.config.atlas_layout,
        );
        let push_size = core::mem::size_of::<CsmShadowPushConstants>() as u32;

        // 所有级联复用同一个纯深度 Graphics PSO（fragment_shader = None，零冗余编译）。
        let pipeline = plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "main".to_owned(),
                spirv_words: CSM_SHADOW_VERT_SPV.to_vec(),
                source_label: "pluggable_csm_shadow.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            },
            fragment_shader: None,
            vertex_layout: position_only_pbr_vertex_layout(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: self.config.cull_mode,
            front_face: FrontFace::CounterClockwise,
            depth_state: DepthState {
                test_enabled: true,
                write_enabled: true,
                compare_op: CompareOp::LessOrEqual,
            },
            stencil_state: StencilState::default(),
            blend_states: Vec::new(),
            color_formats: Vec::new(),
            depth_stencil_format: Some(CanvasFormat::D32Float),
            msaa_samples: 1,
            push_constant_size: push_size,
        }));

        let mut pass_names = Vec::with_capacity(cascade_plan.cascades.len());
        let mut shadow_canvases = Vec::with_capacity(cascade_plan.cascades.len());

        for cascade in &cascade_plan.cascades {
            let canvas_name = format!(
                "{}_cascade_{}",
                self.config.shadow_canvas_name_prefix, cascade.index
            );
            let pass_name = format!("{}_cascade_{}", self.config.pass_name_prefix, cascade.index);

            let shadow_canvas = plan.add_canvas(CanvasDesc {
                name: canvas_name,
                format: CanvasFormat::D32Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::Absolute {
                    width: self.config.resolution,
                    height: self.config.resolution,
                },
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT
                    | CanvasUsage::SAMPLED
                    | CanvasUsage::TRANSFER_SRC,
            });

            let push_payload = CsmShadowPushConstants {
                light_view_proj: cascade.light_view_proj,
                model,
            };

            plan.add_pass(PassDesc {
                name: pass_name.clone(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: shadow_canvas,
                    access: PassResourceAccess::DepthStencilWrite,
                }],
                color_attachments: Vec::new(),
                depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                    canvas: shadow_canvas,
                    depth_load_op: LoadOp::Clear(1.0),
                    depth_store_op: StoreOp::Store,
                    stencil_load_op: LoadOp::DontCare,
                    stencil_store_op: StoreOp::DontCare,
                    read_only: false,
                }),
                side_effect: self.config.side_effect,
                capture_output: self.config.capture_output,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline,
                    push_constants: bytemuck::bytes_of(&push_payload).to_vec(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: self.config.layer_mask,
                        material_override: None,
                    },
                })],
            });

            pass_names.push(pass_name);
            shadow_canvases.push(shadow_canvas);
        }

        Ok(CsmShadowOutputs {
            cascade_plan,
            shadow_uniform,
            atlas_tiles,
            pass_names,
            shadow_canvases,
            pipeline,
        })
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3, Vec4};
    use unbound_3d_core::{CameraState, RenderLayerMask};
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        StrategyFramePlan,
    };

    use super::{
        CsmCasterBounds, CsmPcfKernel, CsmShadowConfig, CsmShadowPart, CsmShadowUniform,
        MAX_CSM_CASCADE_BLEND_FRACTION, MAX_CSM_CASCADES, compute_csm_atlas_tiles,
        compute_csm_cascades, compute_csm_cascades_with_aspect,
    };

    #[test]
    fn csm_cascades_split_monotonically_and_reject_invalid_configs() {
        for count in 1..=MAX_CSM_CASCADES {
            let mut cfg = CsmShadowConfig::standard([0.0, -1.0, -0.5], RenderLayerMask::DEFAULT);
            cfg.cascade_count = count;
            let cam = CameraState::default();
            let plan = compute_csm_cascades(&cfg, &cam).expect("valid csm cascade plan");
            assert_eq!(plan.cascades.len(), count as usize);
            assert!((plan.cascades[0].split_near - cfg.near_plane).abs() < 1e-5);
            assert!((plan.cascades[count as usize - 1].split_far - cfg.far_plane).abs() < 1e-5);
            for w in plan.cascades.windows(2) {
                assert!(w[0].split_far > w[0].split_near);
                assert!((w[0].split_far - w[1].split_near).abs() < 1e-5);
                assert!(w[1].split_far > w[0].split_far);
            }
            for c in &plan.cascades {
                for col in c.light_view_proj {
                    for v in col {
                        assert!(v.is_finite(), "cascade matrix must not contain NaN/Inf");
                    }
                }
            }
        }

        // 零光向与越界级联数必须 Fail-Fast 报错。
        let base = CsmShadowConfig::standard([0.0, -1.0, -0.5], RenderLayerMask::DEFAULT);

        let mut bad_dir = base.clone();
        bad_dir.light_direction = [0.0, 0.0, 0.0];
        assert!(CsmShadowPart::new(bad_dir).is_err());

        let mut bad_count = base.clone();
        bad_count.cascade_count = MAX_CSM_CASCADES + 1;
        assert!(CsmShadowPart::new(bad_count).is_err());

        // 非法 Bias、PCF 半径、混合带与向后延伸距离必须 Fail-Fast 拦截。
        let mut bad_depth_bias = base.clone();
        bad_depth_bias.depth_bias = -0.001;
        assert!(CsmShadowPart::new(bad_depth_bias).is_err());

        let mut bad_slope_bias = base.clone();
        bad_slope_bias.slope_bias = f32::NAN;
        assert!(CsmShadowPart::new(bad_slope_bias).is_err());

        let mut bad_normal_bias = base.clone();
        bad_normal_bias.normal_bias = -1.0;
        assert!(CsmShadowPart::new(bad_normal_bias).is_err());

        let mut bad_pcf = base.clone();
        bad_pcf.pcf_radius_texels = -0.5;
        assert!(CsmShadowPart::new(bad_pcf).is_err());

        let mut bad_blend = base.clone();
        bad_blend.cascade_blend_fraction = MAX_CSM_CASCADE_BLEND_FRACTION + 0.01;
        assert!(CsmShadowPart::new(bad_blend).is_err());

        let mut bad_z_ext = base.clone();
        bad_z_ext.z_extension_back = -1.0;
        assert!(CsmShadowPart::new(bad_z_ext).is_err());

        // 合法零边界（硬阴影 / 零混合带 / 零偏移）必须被接受。
        let mut zero_bounds = base.clone();
        zero_bounds.pcf_kernel = CsmPcfKernel::None;
        zero_bounds.pcf_radius_texels = 0.0;
        zero_bounds.depth_bias = 0.0;
        zero_bounds.slope_bias = 0.0;
        zero_bounds.normal_bias = 0.0;
        zero_bounds.cascade_blend_fraction = 0.0;
        zero_bounds.z_extension_back = 0.0;
        assert!(CsmShadowPart::new(zero_bounds).is_ok());

        let part = CsmShadowPart::new(base).expect("valid csm part");
        let mut frame_plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let outputs = part
            .attach(
                &mut frame_plan,
                &CameraState::default(),
                Mat4::IDENTITY.to_cols_array_2d(),
            )
            .expect("attach csm part");
        assert_eq!(outputs.pass_names.len(), 3);
        assert_eq!(outputs.shadow_canvases.len(), 3);
        assert_eq!(outputs.atlas_tiles.len(), 3);
        assert_eq!(outputs.shadow_uniform.filter_params[2], 3.0);
        assert!(frame_plan.validate().is_ok());
    }

    #[test]
    fn csm_texel_snapping_keeps_world_point_subtexel_phase_stable_under_camera_translation() {
        let mut cfg = CsmShadowConfig::standard([-0.3, -0.9, -0.3], RenderLayerMask::DEFAULT);
        cfg.cascade_count = 4;
        cfg.resolution = 1024;
        cfg.stabilize_texels = true;

        let cam_a = CameraState {
            position: [0.0, 4.0, 10.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            ..CameraState::default()
        };
        let mut cam_b = cam_a;
        // 仅平移相机（不旋转），静态世界点在阴影贴图上的亚纹素相位应保持稳定（差值为整数纹素）。
        let delta = [0.37_f32, 0.0, -0.23_f32];
        cam_b.position = [
            cam_a.position[0] + delta[0],
            cam_a.position[1] + delta[1],
            cam_a.position[2] + delta[2],
        ];
        cam_b.target = [
            cam_a.target[0] + delta[0],
            cam_a.target[1] + delta[1],
            cam_a.target[2] + delta[2],
        ];

        let plan_a =
            compute_csm_cascades_with_aspect(&cfg, &cam_a, 16.0 / 9.0).expect("plan a valid");
        let plan_b =
            compute_csm_cascades_with_aspect(&cfg, &cam_b, 16.0 / 9.0).expect("plan b valid");

        let world_pt = Vec4::new(1.25, 0.5, -2.0, 1.0);
        let res = cfg.resolution as f32;

        for idx in 0..4 {
            let m_a = Mat4::from_cols_array_2d(&plan_a.cascades[idx].light_view_proj);
            let m_b = Mat4::from_cols_array_2d(&plan_b.cascades[idx].light_view_proj);
            let clip_a = m_a * world_pt;
            let clip_b = m_b * world_pt;
            let tex_a = [(clip_a.x * 0.5 + 0.5) * res, (clip_a.y * 0.5 + 0.5) * res];
            let tex_b = [(clip_b.x * 0.5 + 0.5) * res, (clip_b.y * 0.5 + 0.5) * res];

            let diff_x = tex_b[0] - tex_a[0];
            let diff_y = tex_b[1] - tex_a[1];
            let frac_err_x = (diff_x - diff_x.round()).abs();
            let frac_err_y = (diff_y - diff_y.round()).abs();
            assert!(
                frac_err_x < 1e-2 && frac_err_y < 1e-2,
                "cascade {idx} texel snapping drift too large: dx={diff_x}, dy={diff_y}"
            );
        }
    }

    #[test]
    fn csm_uniform_packing_atlas_tiles_and_per_cascade_frustum_culling() {
        assert_eq!(core::mem::size_of::<CsmShadowUniform>(), 384);

        let mut cfg = CsmShadowConfig::standard([0.0, -1.0, 0.0], RenderLayerMask::layer(2));
        cfg.cascade_count = 4;
        cfg.resolution = 512;
        cfg.pcf_kernel = CsmPcfKernel::Pcf5x5;
        cfg.pcf_radius_texels = 1.5;
        cfg.depth_bias = 0.0008;
        cfg.slope_bias = 0.002;
        cfg.normal_bias = 2.0;
        cfg.cascade_blend_fraction = 0.15;
        cfg.atlas_layout = true;

        let cam = CameraState {
            position: [0.0, 2.0, 0.0],
            target: [0.0, 2.0, -10.0],
            up: [0.0, 1.0, 0.0],
            ..CameraState::default()
        };
        let plan = compute_csm_cascades(&cfg, &cam).expect("plan");
        let ubo = plan.pack_uniform(&cfg);

        assert_eq!(ubo.bias_params, [0.0008, 0.002, 2.0, 0.15]);
        assert!((ubo.filter_params[0] - (1.0 / 512.0)).abs() < 1e-6);
        assert_eq!(ubo.filter_params[1], 1.5);
        assert_eq!(ubo.filter_params[2], 4.0);
        assert_eq!(ubo.filter_params[3], CsmPcfKernel::Pcf5x5.as_u32() as f32);

        let tiles = compute_csm_atlas_tiles(4, 512, true);
        assert_eq!(tiles.len(), 4);
        assert_eq!(tiles[0].uv_rect, [0.0, 0.0, 0.5, 0.5]);
        assert_eq!(tiles[1].uv_rect, [0.5, 0.0, 0.5, 0.5]);
        assert_eq!(tiles[2].uv_rect, [0.0, 0.5, 0.5, 0.5]);
        assert_eq!(tiles[3].uv_rect, [0.5, 0.5, 0.5, 0.5]);
        for i in 0..4 {
            assert_eq!(ubo.atlas_uv_rects[i], tiles[i].uv_rect);
            assert!(ubo.cascade_texel_sizes[i] > 0.0);
        }

        // 测试按图层掩码 + 级联光空间视锥剔除。
        let casters = vec![
            // 近处可见投射体（位于 cascade 0 中心附近）
            CsmCasterBounds {
                instance_id: 1,
                center: [0.0, 1.0, -2.0],
                radius: 0.5,
                layer_mask: RenderLayerMask::layer(2),
            },
            // 图层不匹配（应被 layer_mask 过滤）
            CsmCasterBounds {
                instance_id: 2,
                center: [0.0, 1.0, -2.0],
                radius: 0.5,
                layer_mask: RenderLayerMask::layer(0),
            },
            // 极远偏移投射体（应在全部级联光空间视锥外）
            CsmCasterBounds {
                instance_id: 3,
                center: [500.0, 0.0, -500.0],
                radius: 1.0,
                layer_mask: RenderLayerMask::layer(2),
            },
        ];

        let cull_results = plan.cull_casters(&casters, cfg.layer_mask);
        assert_eq!(cull_results.len(), 4);
        assert!(
            cull_results[0].visible_instance_ids.contains(&1),
            "near caster should be visible in cascade 0"
        );
        assert_eq!(cull_results[0].culled_by_layer, 1);
        assert!(
            cull_results[0].culled_by_frustum >= 1,
            "far off-axis caster must be frustum-culled in cascade 0"
        );
        for res in &cull_results {
            assert!(!res.visible_instance_ids.contains(&2));
            assert!(!res.visible_instance_ids.contains(&3));
        }

        // 确认非正宽高比被 Fail-Fast 拦截。
        assert!(compute_csm_cascades_with_aspect(&cfg, &cam, 0.0).is_err());
        assert!(compute_csm_cascades_with_aspect(&cfg, &cam, f32::NAN).is_err());
        assert!(Vec3::from_array(cfg.light_direction).length_squared() > 0.0);
    }
}
