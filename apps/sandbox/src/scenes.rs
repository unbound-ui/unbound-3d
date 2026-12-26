//! 官方 3D Showcase 程序化几何体预设、多子网格 Alpha 与程序化 PBR/MatCap 贴图生成器。
//!
//! 纯 CPU 确定性生成，无需外部资产文件即可完整演练：
//! - 3 种几何体预设（`TorusKnot`、`UvSphere`、`BeveledCube`）；
//! - 3 种透明模式子网格（`Opaque` 主体 + `Mask` 镂空赤道环 + `Blend` 半透明外环）；
//! - 完整 PBR 贴图槽（`BaseColor` sRGB、`Normal` 线性切线空间、`ORM` 线性、`Emissive` sRGB、`Mask` 镂空、`MatCap` 球面着色）。

use std::f32::consts::PI;

use glam::Mat4;
use unbound_3d_core::{
    AlphaMode, CameraProjection, CameraState, LightingConfig, MaterialHandle,
    MaterialReceptionWeights, MeshData, PbrMaterial, PbrVertex, PointLightDesc, RenderLayerMask,
    SpotLightDesc, Submesh, TextureSlot, ToonMaterial, WrapMode, generate_tangents,
};
use unbound_3d_host::Viewport3DHostController;
use unbound_3d_pipelines::mixed_style::{
    MixedStyleConfig, MixedStyleLayerConfig, MixedStyleStrategy, ToonLayerOverride,
};
use unbound_3d_pipelines::{BloomTonemapConfig, CsmShadowConfig, PbrRenderer, SkyAtmosphereConfig};
use unbound_3d_render::{MeshId, RenderResult, SceneInstance, TextureRgba8};

/// 程序化 `BaseColor` 纹理逻辑 ID（sRGB）。
pub const TEX_BASE_COLOR: u32 = 1;
/// 程序化切线空间 `Normal` 纹理逻辑 ID（线性）。
pub const TEX_NORMAL: u32 = 2;
/// 程序化 `ORM`（`R=AO, G=Roughness, B=Metallic`）纹理逻辑 ID（线性）。
pub const TEX_ORM: u32 = 3;
/// 程序化 `Emissive` 纹理逻辑 ID（sRGB）。
pub const TEX_EMISSIVE: u32 = 4;
/// 程序化 `AlphaMode::Mask` 镂空贴图逻辑 ID（sRGB + Alpha）。
pub const TEX_MASK_ALBEDO: u32 = 5;
/// 程序化单槽 `MatCap` 球面材质贴图逻辑 ID。
pub const TEX_MATCAP: u32 = 6;

/// R3 Mixed-Style LookDev 展厅：写实 PBR 柱廊场景渲染层掩码（第 0 层）。
pub const MIXED_LOOKDEV_PBR_LAYER: RenderLayerMask = RenderLayerMask::layer(0);
/// R3 Mixed-Style LookDev 展厅：卡通角色脸部渲染层掩码（第 1 层，`ao = 0.0, shadow = 0.0`）。
pub const MIXED_LOOKDEV_TOON_FACE_LAYER: RenderLayerMask = RenderLayerMask::layer(1);
/// R3 Mixed-Style LookDev 展厅：卡通角色服饰与发冠渲染层掩码（第 2 层，`ao = 0.25, shadow = 0.7`）。
pub const MIXED_LOOKDEV_TOON_CLOTH_LAYER: RenderLayerMask = RenderLayerMask::layer(2);

/// R3 Mixed-Style LookDev 展厅：写实 PBR 柱廊主体网格 ID。
pub const MIXED_LOOKDEV_MESH_COLONNADE: MeshId = MeshId::new(101);
/// R3 Mixed-Style LookDev 展厅：写实 PBR 前景遮挡柱网格 ID（验证写实几何与卡通描边互遮）。
pub const MIXED_LOOKDEV_MESH_FORE_PILLAR: MeshId = MeshId::new(102);
/// R3 Mixed-Style LookDev 展厅：卡通角色脸部网格 ID。
pub const MIXED_LOOKDEV_MESH_TOON_FACE: MeshId = MeshId::new(103);
/// R3 Mixed-Style LookDev 展厅：卡通角色服饰/发冠网格 ID。
pub const MIXED_LOOKDEV_MESH_TOON_CLOTH: MeshId = MeshId::new(104);

/// 官方 3D Showcase 内置的 5 种程序化几何体与 LookDev 展厅预设。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeometryPreset {
    /// 缠绕环面结（高曲率法线/切线与高光检验）。
    TorusKnot,
    /// UV 球体（标准 PBR 粗糙度/金属度与贴图映射检验）。
    UvSphere,
    /// 倒角立方体（硬边高光过渡与阴影投射检验）。
    BeveledCube,
    /// 独立 LookDev R1 视觉验收展厅（金属度/粗糙度球阵、柱廊阴影、多光源与高自发光灯带）。
    LookDevR1,
    /// R3 同屏混搭 LookDev 展厅（写实 PBR 柱廊 + 卡通角色脸部/服饰分离权重 + 反面外扩描边）。
    MixedStyleLookDev,
}

impl GeometryPreset {
    /// 全部预设按展示顺序排列。
    pub const ALL: [Self; 5] = [
        Self::TorusKnot,
        Self::UvSphere,
        Self::BeveledCube,
        Self::LookDevR1,
        Self::MixedStyleLookDev,
    ];

    /// 返回预设英文显示标签。
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TorusKnot => "TorusKnot",
            Self::UvSphere => "UV Sphere",
            Self::BeveledCube => "BeveledCube",
            Self::LookDevR1 => "LookDev Studio",
            Self::MixedStyleLookDev => "R3 LookDev",
        }
    }

    /// 返回指定语种的预设显示标签。
    #[must_use]
    pub fn label_for_locale(self, locale: unbound_i18n::Locale) -> &'static str {
        let strings = crate::i18n::SandboxStrings::for_locale(locale);
        match self {
            Self::TorusKnot => strings.preset_torus_knot,
            Self::UvSphere => strings.preset_uv_sphere,
            Self::BeveledCube => strings.preset_beveled_cube,
            Self::LookDevR1 => strings.preset_lookdev_r1,
            Self::MixedStyleLookDev => strings.preset_mixed_style_lookdev,
        }
    }

    /// 循环切换至下一个几何体预设。
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::TorusKnot => Self::UvSphere,
            Self::UvSphere => Self::BeveledCube,
            Self::BeveledCube => Self::LookDevR1,
            Self::LookDevR1 => Self::MixedStyleLookDev,
            Self::MixedStyleLookDev => Self::TorusKnot,
        }
    }
}

/// LookDev R1 展厅的太阳高度角与大气色温预设（同时驱动天空盒、IBL 与方向光主光）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LookDevSunPreset {
    /// 正午高太阳角晴空（偏冷蓝天顶、高阴影倾角）。
    #[default]
    Noon,
    /// 黄金时段中低太阳角（暖金色斜射长阴影）。
    GoldenHour,
    /// 日落低太阳角（暖橙红地平线与极长柱廊投影）。
    Sunset,
}

impl LookDevSunPreset {
    /// 全部太阳预设列表。
    pub const ALL: [Self; 3] = [Self::Noon, Self::GoldenHour, Self::Sunset];

    /// 返回指向太阳的归一化方向向量（供天空盒与主方向光共用）。
    #[must_use]
    pub fn sun_direction(self) -> [f32; 3] {
        match self {
            Self::Noon => normalize3([0.28, 0.88, -0.38]),
            Self::GoldenHour => normalize3([0.55, 0.34, -0.76]),
            Self::Sunset => normalize3([0.14, 0.09, -0.98]),
        }
    }

    /// 构造与当前太阳角联动的程序化大气天空盒配置。
    #[must_use]
    pub fn sky_config(self) -> SkyAtmosphereConfig {
        let mut cfg = match self {
            Self::Noon => SkyAtmosphereConfig::noon(),
            Self::GoldenHour => SkyAtmosphereConfig::from_sun_direction(self.sun_direction()),
            Self::Sunset => SkyAtmosphereConfig::sunset(),
        };
        cfg.sun_direction = self.sun_direction();
        cfg
    }

    /// 构造与当前太阳角联动的全局方向光与曝光配置。
    #[must_use]
    pub fn lighting_config(self) -> LightingConfig {
        let (color, intensity) = match self {
            Self::Noon => ([1.0, 0.98, 0.95], 3.2),
            Self::GoldenHour => ([1.0, 0.78, 0.52], 2.9),
            Self::Sunset => ([1.0, 0.52, 0.28], 2.4),
        };
        LightingConfig {
            key_light_direction: self.sun_direction(),
            key_light_color: color,
            key_light_intensity: intensity,
            exposure: 1.0,
            ..LightingConfig::default()
        }
    }
}

/// 独立零 `unbound-engine` 依赖的 LookDev R1 视觉验收展厅完整场景包。
///
/// 包含：
/// - 5×2 金属度（`0.0` / `1.0`）× 粗糙度（`0.1`..`0.9`）材质球阵列；
/// - 4 根高耸柱廊（用于验证多级联 CSM 阴影投影与级联平滑过渡）；
/// - 哑光中性灰地面（承接 CSM 阴影与多色点光/聚光光斑）；
/// - 2 根高自发光 HDR 灯带（`emissive_strength = 10.0`，验证 HDR Bloom 光晕）；
/// - 3 盏彩色点光源 + 1 盏聚光灯（验证多光源 GPU 缓冲与着色）；
/// - 与太阳角联动的程序化天空盒、IBL 与 CSM / Bloom 配置。
#[derive(Debug, Clone)]
pub struct LookDevR1Scene {
    /// 展厅完整多子网格 PBR 几何体与材质。
    pub mesh: MeshData,
    /// 展厅局部点光源列表（暖橙、冷青、洋红三色）。
    pub point_lights: Vec<PointLightDesc>,
    /// 展厅局部聚光灯列表（翠绿顶射聚光）。
    pub spot_lights: Vec<SpotLightDesc>,
    /// 当前太阳高度角预设。
    pub sun_preset: LookDevSunPreset,
    /// CSM 级联阴影零件配置。
    pub csm_config: CsmShadowConfig,
    /// HDR Bloom + ACES Tonemap 后处理配置。
    pub bloom_config: BloomTonemapConfig,
}

impl LookDevR1Scene {
    /// 将展厅几何体、多光源、CSM、天空盒（含 IBL 联动）与 Bloom 一次性装配到 [`PbrRenderer`]。
    pub fn apply_to_renderer(&self, renderer: &mut PbrRenderer) -> RenderResult<()> {
        renderer.upload_mesh(self.mesh.clone())?;
        renderer.set_csm_config(self.csm_config.clone())?;
        renderer.set_local_lights(&self.point_lights, &self.spot_lights)?;
        renderer.set_sky_atmosphere(Some(self.sun_preset.sky_config()))?;
        renderer.set_bloom_config(self.bloom_config.clone())?;
        Ok(())
    }

    /// 返回与当前太阳预设联动的 [`LightingConfig`]。
    #[must_use]
    pub fn lighting_config(&self) -> LightingConfig {
        self.sun_preset.lighting_config()
    }

    /// 全景主视角（完整涵盖 5×2 球阵、柱廊、地面、灯带与地平线天空）。
    #[must_use]
    pub fn hero_camera() -> CameraState {
        CameraState {
            position: [0.0, 2.8, 9.2],
            target: [0.0, 0.3, -0.6],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 80.0,
            projection: CameraProjection::Perspective { fov_y_rad: 0.78 },
        }
    }

    /// 柱廊阴影俯视视角（聚焦哑光地面与柱廊级联阴影）。
    #[must_use]
    pub fn shadow_colonnade_camera() -> CameraState {
        CameraState {
            position: [-3.5, 4.4, 6.2],
            target: [-0.8, -0.6, -2.2],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 80.0,
            projection: CameraProjection::Perspective { fov_y_rad: 0.78 },
        }
    }

    /// 天空地平线仰视视角（面向太阳方向与地平线，验证正午 vs 日落大气散射变化）。
    #[must_use]
    pub fn sky_horizon_camera() -> CameraState {
        CameraState {
            position: [0.0, 1.4, 5.5],
            target: [0.6, 2.8, -8.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 80.0,
            projection: CameraProjection::Perspective { fov_y_rad: 0.85 },
        }
    }

    /// 强自发光灯带特写视角（聚焦高 HDR 自发光灯带与周边暗区，验证 Bloom 光晕）。
    #[must_use]
    pub fn emissive_bloom_camera() -> CameraState {
        CameraState {
            position: [-4.8, 1.0, 6.0],
            target: [-4.8, 0.9, 1.8],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 80.0,
            projection: CameraProjection::Perspective { fov_y_rad: 0.65 },
        }
    }

    /// 多色局部光源地面特写视角（俯视点光与聚光覆盖的哑光地面区域）。
    #[must_use]
    pub fn multi_light_floor_camera() -> CameraState {
        CameraState {
            position: [0.0, 3.6, 6.2],
            target: [0.0, -0.9, 2.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 80.0,
            projection: CameraProjection::Perspective { fov_y_rad: 0.78 },
        }
    }
}

/// 构造独立 LookDev R1 视觉验收展厅场景。
#[must_use]
pub fn build_lookdev_r1_scene(sun_preset: LookDevSunPreset) -> LookDevR1Scene {
    let mesh = build_lookdev_r1_mesh();
    let point_lights = vec![
        PointLightDesc::new([-3.2, 0.6, 2.2], [1.0, 0.35, 0.08], 18.0, 7.5),
        PointLightDesc::new([3.2, 0.6, 2.2], [0.08, 0.65, 1.0], 18.0, 7.5),
        PointLightDesc::new([0.0, 1.1, 2.8], [0.95, 0.15, 0.75], 12.0, 6.5),
    ];
    let spot_lights = vec![SpotLightDesc {
        position: [0.0, 3.6, 1.4],
        direction: [0.0, -1.0, 0.0],
        color: [0.15, 1.0, 0.45],
        intensity: 26.0,
        range: 10.0,
        inner_cone_angle_rad: 0.25,
        outer_cone_angle_rad: 0.55,
        cast_shadows: false,
        enabled: true,
    }];
    let sun_dir = sun_preset.sun_direction();
    let mut csm_config = CsmShadowConfig::standard(
        [-sun_dir[0], -sun_dir[1], -sun_dir[2]],
        RenderLayerMask::ALL,
    );
    csm_config.far_plane = 45.0;
    csm_config.atlas_layout = true;

    LookDevR1Scene {
        mesh,
        point_lights,
        spot_lights,
        sun_preset,
        csm_config,
        bloom_config: BloomTonemapConfig::with_bloom(1.0, 0.45, 1.0),
    }
}

/// 构造 LookDev R1 展厅多子网格几何体（所有三角形严格遵守外向逆时针绕序）。
#[must_use]
pub fn build_lookdev_r1_mesh() -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::new();
    let mut materials = Vec::new();

    // 子网格 0：哑光中性灰展厅地面（y = -1.0，覆盖 [-9, 9] × [-9, 9]）。
    let floor_mat = PbrMaterial::default()
        .with_base_color([0.48, 0.49, 0.52, 1.0])
        .with_metallic(0.0)
        .with_roughness(0.88);
    materials.push(floor_mat);
    let floor_offset = indices.len() as u32;
    append_box_translated(
        &mut vertices,
        &mut indices,
        [0.0, -1.15, 0.0],
        [9.0, 0.15, 9.0],
    );
    submeshes.push(Submesh::new(
        floor_offset,
        (indices.len() as u32) - floor_offset,
        0,
    ));

    // 子网格 1..=10：5×2 金属度（0.0 / 1.0）× 粗糙度（0.1, 0.3, 0.5, 0.7, 0.9）材质球阵列。
    let roughness_steps = [0.10_f32, 0.30, 0.50, 0.70, 0.90];
    let metallic_rows = [
        (0.0_f32, -1.2_f32, [0.82, 0.24, 0.20, 1.0]),
        (1.0_f32, 0.8_f32, [0.92, 0.76, 0.44, 1.0]),
    ];
    for (metallic, z_pos, base_color) in metallic_rows {
        for (col_idx, &roughness) in roughness_steps.iter().enumerate() {
            let x_pos = (col_idx as f32 - 2.0) * 1.75;
            let mat_idx = materials.len();
            materials.push(
                PbrMaterial::default()
                    .with_base_color(base_color)
                    .with_metallic(metallic)
                    .with_roughness(roughness),
            );
            let start = indices.len() as u32;
            append_uv_sphere_translated(
                &mut vertices,
                &mut indices,
                [x_pos, -0.45, z_pos],
                0.55,
                16,
                24,
            );
            submeshes.push(Submesh::new(start, (indices.len() as u32) - start, mat_idx));
        }
    }

    // 子网格 11：4 根高耸柱廊（共享暖石材材质，投射清晰 CSM 级联阴影）。
    let pillar_mat_idx = materials.len();
    materials.push(
        PbrMaterial::default()
            .with_base_color([0.74, 0.71, 0.66, 1.0])
            .with_metallic(0.05)
            .with_roughness(0.75),
    );
    let pillar_start = indices.len() as u32;
    for x_pos in [-5.2_f32, -2.0, 2.0, 5.2] {
        append_box_translated(
            &mut vertices,
            &mut indices,
            [x_pos, 1.3, -3.6],
            [0.32, 2.3, 0.32],
        );
    }
    submeshes.push(Submesh::new(
        pillar_start,
        (indices.len() as u32) - pillar_start,
        pillar_mat_idx,
    ));

    // 子网格 12 & 13：2 根强自发光 HDR 灯带（暖琥珀 + 电光青，驱动 HDR Bloom 光晕）。
    let emissive_amber_idx = materials.len();
    materials.push(
        PbrMaterial::default()
            .with_base_color([0.1, 0.08, 0.05, 1.0])
            .with_metallic(0.0)
            .with_roughness(0.3)
            .with_emissive([1.0, 0.62, 0.18], 10.0),
    );
    let amber_start = indices.len() as u32;
    append_box_translated(
        &mut vertices,
        &mut indices,
        [-4.8, 0.9, 1.8],
        [0.18, 1.35, 0.18],
    );
    submeshes.push(Submesh::new(
        amber_start,
        (indices.len() as u32) - amber_start,
        emissive_amber_idx,
    ));

    let emissive_cyan_idx = materials.len();
    materials.push(
        PbrMaterial::default()
            .with_base_color([0.05, 0.08, 0.1, 1.0])
            .with_metallic(0.0)
            .with_roughness(0.3)
            .with_emissive([0.18, 0.82, 1.0], 10.0),
    );
    let cyan_start = indices.len() as u32;
    append_box_translated(
        &mut vertices,
        &mut indices,
        [4.8, 0.9, 1.8],
        [0.18, 1.35, 0.18],
    );
    submeshes.push(Submesh::new(
        cyan_start,
        (indices.len() as u32) - cyan_start,
        emissive_cyan_idx,
    ));

    generate_tangents(&mut vertices, &indices);
    MeshData::new(vertices, indices, submeshes, materials)
}

fn append_uv_sphere_translated(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    radius: f32,
    stacks: u32,
    slices: u32,
) {
    let base_v = vertices.len();
    append_uv_sphere(vertices, indices, radius, stacks, slices);
    for v in &mut vertices[base_v..] {
        v.position[0] += center[0];
        v.position[1] += center[1];
        v.position[2] += center[2];
    }
}

fn append_box_translated(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    half_extents: [f32; 3],
) {
    let [cx, cy, cz] = center;
    let [hx, hy, hz] = half_extents;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [cx + hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz + hz],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [cx - hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz - hz],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [cx - hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz + hz],
                [cx - hx, cy - hy, cz + hz],
            ],
        ),
    ];
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        for (pos, uv0) in corners.into_iter().zip(uvs) {
            vertices.push(PbrVertex {
                position: pos,
                normal,
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0,
                color: [1.0, 1.0, 1.0],
                pad: 0.0,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// 程序化纹理最大允许边长，避免异常参数引发整数溢出或 OOM。
const MAX_PROCEDURAL_TEXTURE_SIZE: u32 = 2048;

/// 向宿主控制器上传官方 Showcase 所需的全部程序化 PBR 与 MatCap 贴图。
pub fn upload_showcase_textures(host: &Viewport3DHostController) {
    let textures = [
        (TEX_BASE_COLOR, build_albedo_texture(64)),
        (TEX_NORMAL, build_normal_texture(64)),
        (TEX_ORM, build_orm_texture(64)),
        (TEX_EMISSIVE, build_emissive_texture(64)),
        (TEX_MASK_ALBEDO, build_mask_texture(64)),
        (TEX_MATCAP, build_matcap_texture(64)),
    ];
    for (id, tex) in textures {
        if let Some(tex) = tex {
            host.upload_texture(id, tex);
        }
    }
}

/// 根据指定预设构造包含 `Opaque` + `Mask` + `Blend` 三子网格的完整 PBR 展示场景（或 LookDev R1 展厅）。
#[must_use]
pub fn build_preset_scene(preset: GeometryPreset) -> MeshData {
    if preset == GeometryPreset::LookDevR1 {
        return build_lookdev_r1_mesh();
    }
    if preset == GeometryPreset::MixedStyleLookDev {
        return build_mixed_style_lookdev_scene().combined_mesh;
    }
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::with_capacity(3);

    // 子网格 0（Opaque）：主展品几何体。
    let hero_offset = u32::try_from(indices.len()).unwrap_or(u32::MAX);
    match preset {
        GeometryPreset::TorusKnot => append_torus_knot(&mut vertices, &mut indices, 96, 18),
        GeometryPreset::UvSphere => append_uv_sphere(&mut vertices, &mut indices, 0.92, 24, 36),
        GeometryPreset::BeveledCube => append_beveled_cube(&mut vertices, &mut indices, 0.78, 0.14),
        GeometryPreset::LookDevR1 | GeometryPreset::MixedStyleLookDev => {
            unreachable!("handled above")
        }
    }
    let hero_count = u32::try_from(indices.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(hero_offset);
    submeshes.push(Submesh::new(hero_offset, hero_count, 0));

    // 子网格 1（Mask）：赤道镂空装饰环（演示 AlphaMode::Mask 裁剪与双面光栅化）。
    let mask_offset = u32::try_from(indices.len()).unwrap_or(u32::MAX);
    append_cylindrical_band(&mut vertices, &mut indices, 1.32, 0.26, 36, 0.0);
    let mask_count = u32::try_from(indices.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(mask_offset);
    submeshes.push(Submesh::new(mask_offset, mask_count, 1));

    // 子网格 2（Blend）：外层半透明光环（演示 AlphaMode::Blend 透明排序）。
    let blend_offset = u32::try_from(indices.len()).unwrap_or(u32::MAX);
    append_torus_ring(&mut vertices, &mut indices, 1.54, 0.08, 36, 12);
    let blend_count = u32::try_from(indices.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(blend_offset);
    submeshes.push(Submesh::new(blend_offset, blend_count, 2));

    generate_tangents(&mut vertices, &indices);

    let opaque_mat = PbrMaterial::default()
        .with_base_color([0.96, 0.84, 0.62, 1.0])
        .with_metallic(0.85)
        .with_roughness(0.35)
        .with_normal_scale(0.85)
        .with_occlusion_strength(0.85)
        .with_emissive([0.18, 0.55, 0.95], 0.9)
        .with_base_color_texture(
            TextureSlot::srgb(TEX_BASE_COLOR)
                .with_address_modes(WrapMode::Repeat, WrapMode::Repeat),
        )
        .with_normal_texture(
            TextureSlot::linear(TEX_NORMAL).with_address_modes(WrapMode::Repeat, WrapMode::Repeat),
        )
        .with_orm_texture(
            TextureSlot::linear(TEX_ORM).with_address_modes(WrapMode::Repeat, WrapMode::Repeat),
        )
        .with_emissive_texture(
            TextureSlot::srgb(TEX_EMISSIVE)
                .with_address_modes(WrapMode::MirroredRepeat, WrapMode::Repeat),
        );

    let mask_mat = PbrMaterial::default()
        .with_base_color([0.94, 0.52, 0.24, 1.0])
        .with_metallic(0.35)
        .with_roughness(0.42)
        .with_alpha_mode(AlphaMode::Mask { cutoff: 0.45 })
        .with_double_sided(true)
        .with_base_color_texture(
            TextureSlot::srgb(TEX_MASK_ALBEDO)
                .with_address_modes(WrapMode::Repeat, WrapMode::ClampToEdge),
        );

    let blend_mat = PbrMaterial::default()
        .with_base_color([0.38, 0.78, 0.98, 0.38])
        .with_metallic(0.05)
        .with_roughness(0.14)
        .with_alpha_mode(AlphaMode::Blend)
        .with_double_sided(true);

    MeshData::new(
        vertices,
        indices,
        submeshes,
        vec![opaque_mat, mask_mat, blend_mat],
    )
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return [0.0, 1.0, 0.0];
    }
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len.is_finite() && len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn torus_knot_point(t: f32) -> [f32; 3] {
    let p = 2.0_f32;
    let q = 3.0_f32;
    let cos_qt = (q * t).cos();
    let sin_qt = (q * t).sin();
    let cos_pt = (p * t).cos();
    let sin_pt = (p * t).sin();
    let r = 0.52 * (1.2 + 0.45 * cos_qt);
    [r * cos_pt, 0.42 * sin_qt, r * sin_pt]
}

fn append_torus_knot(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    tubular_segments: u32,
    radial_segments: u32,
) {
    let tubular_segments = tubular_segments.max(1);
    let radial_segments = radial_segments.max(1);
    let base_vertex = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
    vertices.reserve(((tubular_segments + 1) * (radial_segments + 1)) as usize);
    indices.reserve((tubular_segments * radial_segments * 6) as usize);
    let tube_radius = 0.21_f32;
    let eps = 1e-3_f32;

    for i in 0..=tubular_segments {
        let u = (i as f32) / (tubular_segments as f32);
        let t = u * 2.0 * PI;
        let center = torus_knot_point(t);
        let next = torus_knot_point(t + eps);
        let prev = torus_knot_point(t - eps);
        let tangent = normalize3([next[0] - prev[0], next[1] - prev[1], next[2] - prev[2]]);
        let up_ref = if tangent[1].abs() > 0.92 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let binormal = normalize3(cross3(tangent, up_ref));
        let normal_frame = normalize3(cross3(binormal, tangent));

        for j in 0..=radial_segments {
            let v = (j as f32) / (radial_segments as f32);
            let phi = v * 2.0 * PI;
            let cos_p = phi.cos();
            let sin_p = phi.sin();
            let n = normalize3([
                normal_frame[0] * cos_p + binormal[0] * sin_p,
                normal_frame[1] * cos_p + binormal[1] * sin_p,
                normal_frame[2] * cos_p + binormal[2] * sin_p,
            ]);
            let pos = [
                center[0] + n[0] * tube_radius,
                center[1] + n[1] * tube_radius,
                center[2] + n[2] * tube_radius,
            ];
            let color = [0.65 + 0.35 * u, 0.72 + 0.25 * cos_p, 0.85 - 0.30 * u];
            vertices.push(
                PbrVertex::new(pos, n)
                    .with_uv0([u * 6.0, v * 2.0])
                    .with_color(color),
            );
        }
    }

    let stride = radial_segments + 1;
    for i in 0..tubular_segments {
        for j in 0..radial_segments {
            let a = base_vertex + i * stride + j;
            let b = base_vertex + (i + 1) * stride + j;
            let c = base_vertex + (i + 1) * stride + (j + 1);
            let d = base_vertex + i * stride + (j + 1);
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
}

fn append_uv_sphere(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    radius: f32,
    stacks: u32,
    slices: u32,
) {
    let stacks = stacks.max(1);
    let slices = slices.max(1);
    let base_vertex = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
    vertices.reserve(((stacks + 1) * (slices + 1)) as usize);
    indices.reserve((stacks * slices * 6) as usize);
    for i in 0..=stacks {
        let v = (i as f32) / (stacks as f32);
        let phi = v * PI;
        let sin_phi = if i == 0 || i == stacks {
            0.0
        } else {
            phi.sin()
        };
        let cos_phi = phi.cos();
        for j in 0..=slices {
            let u = (j as f32) / (slices as f32);
            let theta = u * 2.0 * PI;
            let nx = sin_phi * theta.cos();
            let ny = cos_phi;
            let nz = sin_phi * theta.sin();
            vertices.push(
                PbrVertex::new([nx * radius, ny * radius, nz * radius], [nx, ny, nz])
                    .with_uv0([u * 2.0, v * 2.0])
                    .with_color([0.85 + 0.15 * nx, 0.75 + 0.2 * ny, 0.8 + 0.15 * nz]),
            );
        }
    }

    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = base_vertex + i * stride + j;
            let b = base_vertex + (i + 1) * stride + j;
            let c = base_vertex + (i + 1) * stride + (j + 1);
            let d = base_vertex + i * stride + (j + 1);
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
}

fn append_beveled_cube(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    half_extent: f32,
    bevel: f32,
) {
    // 通过细分球投影至倒角超立方体表面构造平滑倒角立方体，兼顾硬边与倒角高光。
    let inner = (half_extent - bevel).max(0.1);
    let steps = 8_u32;
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]),
    ];

    for (axis_n, axis_v, axis_u) in faces {
        let base_vertex = vertices.len() as u32;
        for iy in 0..=steps {
            let v = (iy as f32) / (steps as f32);
            let sv = v * 2.0 - 1.0;
            for ix in 0..=steps {
                let u = (ix as f32) / (steps as f32);
                let su = u * 2.0 - 1.0;
                let u_off = su * half_extent;
                let v_off = sv * half_extent;
                let cube_p = [
                    axis_n[0] * half_extent + axis_u[0] * u_off + axis_v[0] * v_off,
                    axis_n[1] * half_extent + axis_u[1] * u_off + axis_v[1] * v_off,
                    axis_n[2] * half_extent + axis_u[2] * u_off + axis_v[2] * v_off,
                ];
                let clamped = [
                    cube_p[0].clamp(-inner, inner),
                    cube_p[1].clamp(-inner, inner),
                    cube_p[2].clamp(-inner, inner),
                ];
                let delta = [
                    cube_p[0] - clamped[0],
                    cube_p[1] - clamped[1],
                    cube_p[2] - clamped[2],
                ];
                let n = if delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2] > 1e-8 {
                    normalize3(delta)
                } else {
                    axis_n
                };
                let pos = [
                    clamped[0] + n[0] * bevel,
                    clamped[1] + n[1] * bevel,
                    clamped[2] + n[2] * bevel,
                ];
                let color = [0.75 + 0.2 * u, 0.78 + 0.18 * v, 0.90 - 0.15 * u];
                vertices.push(PbrVertex::new(pos, n).with_uv0([u, v]).with_color(color));
            }
        }

        let stride = steps + 1;
        for iy in 0..steps {
            for ix in 0..steps {
                let a = base_vertex + iy * stride + ix;
                let b = base_vertex + (iy + 1) * stride + ix;
                let c = base_vertex + (iy + 1) * stride + (ix + 1);
                let d = base_vertex + iy * stride + (ix + 1);
                indices.extend_from_slice(&[a, d, b, b, d, c]);
            }
        }
    }
}

fn append_cylindrical_band(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    radius: f32,
    height: f32,
    segments: u32,
    y_center: f32,
) {
    let segments = segments.max(1);
    let base_vertex = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
    vertices.reserve(((segments + 1) * 2) as usize);
    indices.reserve((segments * 6) as usize);
    let half_h = height * 0.5;
    for i in 0..=segments {
        let u = (i as f32) / (segments as f32);
        let theta = u * 2.0 * PI;
        let nx = theta.cos();
        let nz = theta.sin();
        vertices.push(
            PbrVertex::new([nx * radius, y_center - half_h, nz * radius], [nx, 0.0, nz])
                .with_uv0([u * 6.0, 0.0])
                .with_color([1.0, 0.85, 0.65]),
        );
        vertices.push(
            PbrVertex::new([nx * radius, y_center + half_h, nz * radius], [nx, 0.0, nz])
                .with_uv0([u * 6.0, 1.0])
                .with_color([1.0, 0.85, 0.65]),
        );
    }

    for i in 0..segments {
        let a = base_vertex + i * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        indices.extend_from_slice(&[a, b, c, b, d, c]);
    }
}

fn append_torus_ring(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    major_r: f32,
    minor_r: f32,
    major_seg: u32,
    minor_seg: u32,
) {
    let major_seg = major_seg.max(1);
    let minor_seg = minor_seg.max(1);
    let base_vertex = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
    vertices.reserve(((major_seg + 1) * (minor_seg + 1)) as usize);
    indices.reserve((major_seg * minor_seg * 6) as usize);
    for i in 0..=major_seg {
        let u = (i as f32) / (major_seg as f32);
        let theta = u * 2.0 * PI;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        for j in 0..=minor_seg {
            let v = (j as f32) / (minor_seg as f32);
            let phi = v * 2.0 * PI;
            let cos_p = phi.cos();
            let sin_p = phi.sin();
            let nx = cos_t * cos_p;
            let ny = sin_p;
            let nz = sin_t * cos_p;
            let px = (major_r + minor_r * cos_p) * cos_t;
            let py = minor_r * sin_p;
            let pz = (major_r + minor_r * cos_p) * sin_t;
            vertices.push(
                PbrVertex::new([px, py, pz], [nx, ny, nz])
                    .with_uv0([u * 4.0, v])
                    .with_color([0.6, 0.85, 1.0]),
            );
        }
    }

    let stride = minor_seg + 1;
    for i in 0..major_seg {
        for j in 0..minor_seg {
            let a = base_vertex + i * stride + j;
            let b = base_vertex + (i + 1) * stride + j;
            let c = base_vertex + (i + 1) * stride + (j + 1);
            let d = base_vertex + i * stride + (j + 1);
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
}

/// 将程序化纹理边长夹紧到安全范围并计算 RGBA8 字节容量（防除零与整数溢出）。
fn allocate_rgba8_pixels(raw_size: u32) -> Option<(u32, Vec<u8>)> {
    let size = raw_size.clamp(1, MAX_PROCEDURAL_TEXTURE_SIZE);
    let byte_len = usize::try_from(size)
        .ok()?
        .checked_mul(usize::try_from(size).ok()?)?
        .checked_mul(4)?;
    Some((size, vec![0_u8; byte_len]))
}

fn build_albedo_texture(size: u32) -> Option<TextureRgba8> {
    let (size, mut pixels) = allocate_rgba8_pixels(size)?;
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let tile = ((x / 8) + (y / 8)) % 2 == 0;
            if tile {
                pixels[idx..idx + 4].copy_from_slice(&[232, 224, 210, 255]);
            } else {
                pixels[idx..idx + 4].copy_from_slice(&[68, 128, 198, 255]);
            }
        }
    }
    TextureRgba8::new(size, size, pixels).ok()
}

fn build_normal_texture(size: u32) -> Option<TextureRgba8> {
    let (size, mut pixels) = allocate_rgba8_pixels(size)?;
    for y in 0..size {
        let v = (y as f32) / (size as f32);
        for x in 0..size {
            let u = (x as f32) / (size as f32);
            let dx = (u * 8.0 * PI).cos() * 0.25;
            let dy = (v * 8.0 * PI).cos() * 0.25;
            let n = normalize3([-dx, -dy, 1.0]);
            let idx = ((y * size + x) * 4) as usize;
            pixels[idx] = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 1] = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 2] = ((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 3] = 255;
        }
    }
    TextureRgba8::new(size, size, pixels).ok()
}

fn build_orm_texture(size: u32) -> Option<TextureRgba8> {
    // R = AO, G = Roughness, B = Metallic（严格线性空间）。
    let (size, mut pixels) = allocate_rgba8_pixels(size)?;
    for y in 0..size {
        let v = (y as f32) / (size as f32);
        for x in 0..size {
            let u = (x as f32) / (size as f32);
            let tile = ((x / 8) + (y / 8)) % 2 == 0;
            let ao = (0.82 + 0.18 * (u * 4.0 * PI).sin().abs()).clamp(0.0, 1.0);
            let roughness = if tile { 0.24 } else { 0.58 };
            let metallic = if tile { 0.85 } else { 0.15 + 0.2 * v };
            let idx = ((y * size + x) * 4) as usize;
            pixels[idx] = (ao * 255.0) as u8;
            pixels[idx + 1] = (roughness * 255.0) as u8;
            pixels[idx + 2] = (metallic.clamp(0.0, 1.0) * 255.0) as u8;
            pixels[idx + 3] = 255;
        }
    }
    TextureRgba8::new(size, size, pixels).ok()
}

fn build_emissive_texture(size: u32) -> Option<TextureRgba8> {
    let (size, mut pixels) = allocate_rgba8_pixels(size)?;
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let band = (x % 16) < 2 || (y % 16) < 2;
            if band {
                pixels[idx..idx + 4].copy_from_slice(&[72, 188, 255, 255]);
            } else {
                pixels[idx..idx + 4].copy_from_slice(&[0, 0, 0, 255]);
            }
        }
    }
    TextureRgba8::new(size, size, pixels).ok()
}

fn build_mask_texture(size: u32) -> Option<TextureRgba8> {
    let (size, mut pixels) = allocate_rgba8_pixels(size)?;
    for y in 0..size {
        let v = (y as f32) / (size as f32);
        for x in 0..size {
            let u = (x as f32) / (size as f32);
            let cx = ((u * 4.0) % 1.0) - 0.5;
            let cy = (v - 0.5) * 1.4;
            let dist = (cx * cx + cy * cy).sqrt();
            let alpha = if dist < 0.28 { 0_u8 } else { 255_u8 };
            let idx = ((y * size + x) * 4) as usize;
            pixels[idx..idx + 4].copy_from_slice(&[235, 138, 62, alpha]);
        }
    }
    TextureRgba8::new(size, size, pixels).ok()
}

fn build_matcap_texture(size: u32) -> Option<TextureRgba8> {
    let (size, mut pixels) = allocate_rgba8_pixels(size)?;
    let key_dir = normalize3([0.45, 0.62, 0.64]);
    let rim_dir = normalize3([-0.65, 0.25, 0.71]);
    for y in 0..size {
        let ny = 1.0 - 2.0 * ((y as f32 + 0.5) / (size as f32));
        for x in 0..size {
            let nx = 2.0 * ((x as f32 + 0.5) / (size as f32)) - 1.0;
            let r2 = nx * nx + ny * ny;
            let nz = (1.0 - r2.min(1.0)).sqrt();
            let n = normalize3([nx, ny, nz]);
            let ndl = (n[0] * key_dir[0] + n[1] * key_dir[1] + n[2] * key_dir[2]).max(0.0);
            let rim = (n[0] * rim_dir[0] + n[1] * rim_dir[1] + n[2] * rim_dir[2])
                .max(0.0)
                .powf(3.0);
            let spec = ndl.powf(20.0);
            let r = (0.14 + 0.62 * ndl + 0.28 * spec + 0.12 * rim).clamp(0.0, 1.0);
            let g = (0.18 + 0.52 * ndl + 0.26 * spec + 0.26 * rim).clamp(0.0, 1.0);
            let b = (0.28 + 0.48 * ndl + 0.24 * spec + 0.42 * rim).clamp(0.0, 1.0);
            let idx = ((y * size + x) * 4) as usize;
            pixels[idx] = (r * 255.0) as u8;
            pixels[idx + 1] = (g * 255.0) as u8;
            pixels[idx + 2] = (b * 255.0) as u8;
            pixels[idx + 3] = 255;
        }
    }
    TextureRgba8::new(size, size, pixels).ok()
}

/// 导航预设切换结果（供壳层在不静默覆盖自定义偏好的前提下更新状态与通知）。
#[derive(Debug, Clone, PartialEq)]
pub struct NavPresetSwitchOutcome {
    /// 切换前的完整导航配置（供撤销栈记录）。
    pub previous: unbound_3d_ui::Viewport3DNavigationConfig,
    /// 切换后的完整导航配置（仅替换 `preset` 字段，保留全部自定义参数）。
    pub next: unbound_3d_ui::Viewport3DNavigationConfig,
    /// 是否检测到并保留了用户自定义导航参数。
    pub preserved_custom: bool,
    /// 预设枚举本身是否发生变化。
    pub changed_preset: bool,
    /// 建议向 `NoticeHost` 派发的可实时重译通知描述符。
    pub notice: Option<crate::i18n::NoticeDescriptor>,
}

#[inline]
fn float_differs(a: f32, b: f32) -> bool {
    !a.is_finite() || !b.is_finite() || (a - b).abs() > f32::EPSILON
}

/// 检测给定导航配置是否偏离默认的高级参数（忽略 `preset` 字段本身，且显式捕获非有限值）。
#[must_use]
pub fn has_custom_nav_params(config: &unbound_3d_ui::Viewport3DNavigationConfig) -> bool {
    let baseline = unbound_3d_ui::Viewport3DNavigationConfig::default();
    let drs_diff = config.adaptive_resolution != baseline.adaptive_resolution;
    float_differs(config.orbit_sensitivity, baseline.orbit_sensitivity)
        || float_differs(config.pan_sensitivity, baseline.pan_sensitivity)
        || float_differs(config.zoom_sensitivity, baseline.zoom_sensitivity)
        || config.invert_y != baseline.invert_y
        || config.inertia_enabled != baseline.inertia_enabled
        || float_differs(config.inertia_damping, baseline.inertia_damping)
        || drs_diff
}

/// 非破坏性切换导航预设：仅替换键鼠映射字段 `preset`，完整保留全部自定义参数。
#[must_use]
pub fn switch_nav_preset_preserving_custom(
    current: unbound_3d_ui::Viewport3DNavigationConfig,
    target: unbound_3d_ui::Viewport3DNavigationPreset,
) -> NavPresetSwitchOutcome {
    let changed_preset = current.preset != target;
    let preserved_custom = has_custom_nav_params(&current);
    let next = current.with_preset(target);
    let notice = if changed_preset && preserved_custom {
        Some(crate::i18n::NoticeDescriptor::NavPresetKeptCustom { preset: target })
    } else {
        None
    };
    NavPresetSwitchOutcome {
        previous: current,
        next,
        preserved_custom,
        changed_preset,
        notice,
    }
}

/// 显式构造指定导航预设的默认参数配置（仅在用户确认恢复默认时调用）。
#[must_use]
pub fn restore_nav_preset_defaults(
    target: unbound_3d_ui::Viewport3DNavigationPreset,
) -> unbound_3d_ui::Viewport3DNavigationConfig {
    unbound_3d_ui::Viewport3DNavigationConfig::default().with_preset(target)
}

/// 恢复导航预设默认值的二次确认状态模型。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NavPresetConfirmModel {
    pending_preset: Option<unbound_3d_ui::Viewport3DNavigationPreset>,
}

impl NavPresetConfirmModel {
    /// 构造空闲确认模型。
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending_preset: None,
        }
    }

    /// 是否存在待确认的恢复默认请求。
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.pending_preset.is_some()
    }

    /// 返回当前待确认的目标预设。
    #[must_use]
    pub const fn pending_preset(&self) -> Option<unbound_3d_ui::Viewport3DNavigationPreset> {
        self.pending_preset
    }

    /// 发起恢复默认确认请求。
    pub fn request_restore(&mut self, preset: unbound_3d_ui::Viewport3DNavigationPreset) {
        self.pending_preset = Some(preset);
    }

    /// 取消确认请求并保持当前自定义参数不变。
    pub fn cancel(&mut self) {
        self.pending_preset = None;
    }

    /// 确认恢复默认，返回目标默认配置与可重译通知描述符。
    pub fn confirm(
        &mut self,
    ) -> Option<(
        unbound_3d_ui::Viewport3DNavigationConfig,
        crate::i18n::NoticeDescriptor,
    )> {
        let preset = self.pending_preset.take()?;
        Some((
            restore_nav_preset_defaults(preset),
            crate::i18n::NoticeDescriptor::NavPresetRestoredDefaults { preset },
        ))
    }
}

/// R3 同屏混搭 LookDev 展厅完整数据（纯 CPU 确定性生成，零 `unbound-engine` 依赖）。
#[derive(Debug, Clone)]
pub struct MixedStyleLookDevScene {
    /// 写实 PBR 柱廊主体（地面 + 背墙 + 双侧立柱 + 顶梁遮阳檐）。
    pub colonnade_mesh: MeshData,
    /// 写实 PBR 前景遮挡柱（与卡通角色描边形成共享 Reverse-Z 深度互遮）。
    pub fore_pillar_mesh: MeshData,
    /// 卡通角色脸部网格（`TOON_FACE`：`ao = 0.0, shadow = 0.0`）。
    pub toon_face_mesh: MeshData,
    /// 卡通角色服饰与发冠网格（`TOON_CLOTH`：`ao = 0.25, shadow = 0.7`）。
    pub toon_cloth_mesh: MeshData,
    /// 合并后的代表性网格（用于包围盒、地面高程与顶点数/三角形数统计）。
    pub combined_mesh: MeshData,
    /// 展厅多物体实例列表（分别绑定 `PBR` / `TOON_FACE` / `TOON_CLOTH` 渲染层掩码）。
    pub instances: Vec<SceneInstance>,
    /// 配套 [`MixedStyleConfig`]（启用单次 Prepass + CSM + GTAO + Sky + Fog + Bloom）。
    pub config: MixedStyleConfig,
}

fn append_colored_box(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    min: [f32; 3],
    max: [f32; 3],
    color: [f32; 3],
) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let faces = [
        (
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
        ),
        (
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
            [0.0, 0.0, -1.0],
        ),
        (
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
            [-1.0, 0.0, 0.0],
        ),
        (
            [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
            [1.0, 0.0, 0.0],
        ),
        (
            [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
            [0.0, 1.0, 0.0],
        ),
        (
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
        ),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    for (pts, normal) in faces {
        let base = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
        for (p, uv) in pts.into_iter().zip(uvs) {
            vertices.push(PbrVertex {
                position: p,
                normal,
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0: uv,
                color,
                pad: 0.0,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn append_offset_sphere(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    radius: f32,
    stacks: u32,
    slices: u32,
    color: [f32; 3],
) {
    let start_v = vertices.len();
    append_uv_sphere(vertices, indices, radius, stacks, slices);
    for v in &mut vertices[start_v..] {
        v.position[0] += center[0];
        v.position[1] += center[1];
        v.position[2] += center[2];
        v.color = color;
    }
}

fn finalize_single_submesh(
    mut vertices: Vec<PbrVertex>,
    indices: Vec<u32>,
    mat: PbrMaterial,
) -> MeshData {
    generate_tangents(&mut vertices, &indices);
    let idx_count = u32::try_from(indices.len()).unwrap_or(u32::MAX);
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, idx_count, 0)],
        vec![mat],
    )
}

/// 构造 R3 同屏混搭 LookDev 展厅的 [`MixedStyleConfig`]（写实 PBR 柱廊 + 卡通角色脸部/服饰分离权重 + 描边）。
#[must_use]
pub fn build_mixed_style_lookdev_config() -> MixedStyleConfig {
    let toon_all = MIXED_LOOKDEV_TOON_FACE_LAYER.union(MIXED_LOOKDEV_TOON_CLOTH_LAYER);
    let prepass_all = MIXED_LOOKDEV_PBR_LAYER.union(toon_all);

    let mut cfg = MixedStyleConfig {
        layers: MixedStyleLayerConfig::new(
            prepass_all,
            prepass_all,
            MIXED_LOOKDEV_PBR_LAYER,
            toon_all,
            toon_all,
        ),
        sun_direction: [0.35, 0.85, 0.42],
        sun_intensity: 1.15,
        clear_color: [0.05, 0.07, 0.11, 1.0],
        ..MixedStyleConfig::default()
    };
    cfg.pbr_settings.base_color = [0.80, 0.78, 0.74];
    cfg.pbr_settings.metallic = 0.08;
    cfg.pbr_settings.roughness = 0.52;
    cfg.default_toon_material = ToonMaterial::default()
        .with_base_color([0.96, 0.86, 0.78, 1.0])
        .with_outline([0.10, 0.07, 0.14, 1.0], 0.022, 0.5, 25.0);

    // 卡通角色脸部：ao = 0.0, shadow = 0.0（保持通透洁净）
    let face_mat = ToonMaterial::default()
        .with_base_color([0.98, 0.87, 0.78, 1.0])
        .with_outline([0.12, 0.08, 0.14, 1.0], 0.020, 0.5, 25.0)
        .with_reception_weights(MaterialReceptionWeights::TOON_FACE);
    // 卡通角色服饰与发冠：ao = 0.25, shadow = 0.7（保留接触层次与投影）
    let cloth_mat = ToonMaterial::default()
        .with_base_color([0.30, 0.54, 0.90, 1.0])
        .with_outline([0.08, 0.08, 0.16, 1.0], 0.024, 0.5, 25.0)
        .with_reception_weights(MaterialReceptionWeights::TOON_CLOTH);
    cfg.toon_layer_overrides = vec![
        ToonLayerOverride::new(MIXED_LOOKDEV_TOON_FACE_LAYER, face_mat),
        ToonLayerOverride::new(MIXED_LOOKDEV_TOON_CLOTH_LAYER, cloth_mat),
    ];
    cfg.gtao_config.gtao.enabled = true;
    cfg.bloom_tonemap_config.bloom_enabled = true;
    cfg.bloom_tonemap_config.bloom_threshold = 0.65;
    cfg.bloom_tonemap_config.bloom_intensity = 0.35;
    cfg.bloom_tonemap_config.exposure = 1.0;
    cfg.height_fog_config.fog.density = 0.004;
    cfg
}

/// 构造 R3 同屏混搭 LookDev 展厅完整场景数据（写实 PBR 柱廊 + 卡通角色脸部/服饰）。
#[must_use]
pub fn build_mixed_style_lookdev_scene() -> MixedStyleLookDevScene {
    // 1. 写实 PBR 柱廊主体：石材地台、背墙、左右对称柱列与顶部遮阳檐（吃 CSM + GTAO）。
    let mut col_v = Vec::new();
    let mut col_i = Vec::new();
    let stone_floor = [0.64, 0.62, 0.58];
    let stone_wall = [0.74, 0.72, 0.68];
    let stone_pillar = [0.82, 0.79, 0.73];
    // 地台
    append_colored_box(
        &mut col_v,
        &mut col_i,
        [-3.0, -1.05, -2.4],
        [3.0, -0.85, 2.0],
        stone_floor,
    );
    // 背墙
    append_colored_box(
        &mut col_v,
        &mut col_i,
        [-3.0, -0.85, -2.2],
        [3.0, 2.2, -1.9],
        stone_wall,
    );
    // 左/右对称柱廊（每侧 2 根方柱 + 底座/柱头）
    for &x in &[-2.1_f32, -1.15, 1.15, 2.1] {
        for &z in &[-1.35_f32, 0.15] {
            append_colored_box(
                &mut col_v,
                &mut col_i,
                [x - 0.18, -0.85, z - 0.18],
                [x + 0.18, 1.65, z + 0.18],
                stone_pillar,
            );
            append_colored_box(
                &mut col_v,
                &mut col_i,
                [x - 0.24, -0.85, z - 0.24],
                [x + 0.24, -0.68, z + 0.24],
                stone_floor,
            );
            append_colored_box(
                &mut col_v,
                &mut col_i,
                [x - 0.24, 1.52, z - 0.24],
                [x + 0.24, 1.68, z + 0.24],
                stone_floor,
            );
        }
    }
    // 顶部横梁与遮阳檐（投射清晰 CSM 级联阴影覆盖中轴卡通角色与柱廊地面）
    append_colored_box(
        &mut col_v,
        &mut col_i,
        [-2.6, 1.68, -2.0],
        [2.6, 1.92, 0.65],
        stone_wall,
    );
    let colonnade_mat = PbrMaterial::default()
        .with_base_color([0.82, 0.80, 0.76, 1.0])
        .with_metallic(0.08)
        .with_roughness(0.55);
    let colonnade_mesh = finalize_single_submesh(col_v.clone(), col_i.clone(), colonnade_mat);

    // 2. 写实 PBR 前景遮挡柱（位于卡通角色左前方，用于验证写实几何精确遮挡卡通描边）。
    let mut fore_v = Vec::new();
    let mut fore_i = Vec::new();
    append_colored_box(
        &mut fore_v,
        &mut fore_i,
        [-0.92, -0.85, 0.85],
        [-0.58, 1.15, 1.15],
        [0.42, 0.50, 0.62],
    );
    let fore_mat = PbrMaterial::default()
        .with_base_color([0.52, 0.58, 0.68, 1.0])
        .with_metallic(0.18)
        .with_roughness(0.42);
    let fore_pillar_mesh = finalize_single_submesh(fore_v.clone(), fore_i.clone(), fore_mat);

    // 3. 卡通角色脸部（Layer 1，TOON_FACE: ao = 0.0, shadow = 0.0）。
    let mut face_v = Vec::new();
    let mut face_i = Vec::new();
    append_offset_sphere(
        &mut face_v,
        &mut face_i,
        [0.0, 0.68, 0.0],
        0.34,
        18,
        24,
        [0.98, 0.88, 0.80],
    );
    let face_mat = PbrMaterial::default()
        .with_base_color([0.98, 0.88, 0.80, 1.0])
        .with_metallic(0.0)
        .with_roughness(0.85);
    let toon_face_mesh = finalize_single_submesh(face_v.clone(), face_i.clone(), face_mat);

    // 4. 卡通角色服饰与发冠（Layer 2，TOON_CLOTH: ao = 0.25, shadow = 0.7）。
    let mut cloth_v = Vec::new();
    let mut cloth_i = Vec::new();
    // 躯干外套
    append_colored_box(
        &mut cloth_v,
        &mut cloth_i,
        [-0.34, -0.18, -0.22],
        [0.34, 0.36, 0.22],
        [0.32, 0.56, 0.92],
    );
    // 下摆披风/裙摆
    append_colored_box(
        &mut cloth_v,
        &mut cloth_i,
        [-0.44, -0.85, -0.28],
        [0.44, -0.18, 0.28],
        [0.24, 0.42, 0.78],
    );
    // 领巾/肩饰
    append_colored_box(
        &mut cloth_v,
        &mut cloth_i,
        [-0.40, 0.28, -0.26],
        [0.40, 0.40, 0.26],
        [0.95, 0.68, 0.22],
    );
    // 顶部发冠装饰（与脸部衔接）
    append_colored_box(
        &mut cloth_v,
        &mut cloth_i,
        [-0.30, 0.92, -0.26],
        [0.30, 1.08, 0.24],
        [0.26, 0.32, 0.58],
    );
    let cloth_mat = PbrMaterial::default()
        .with_base_color([0.30, 0.54, 0.90, 1.0])
        .with_metallic(0.05)
        .with_roughness(0.65);
    let toon_cloth_mesh = finalize_single_submesh(cloth_v.clone(), cloth_i.clone(), cloth_mat);

    // 合并代表性网格（按 3 个语义子网格组织：PBR 柱廊环境 / 卡通脸部 / 卡通服饰，兼容整体包围盒与统计计数）
    let mut combined_v =
        Vec::with_capacity(col_v.len() + fore_v.len() + face_v.len() + cloth_v.len());
    let mut combined_i =
        Vec::with_capacity(col_i.len() + fore_i.len() + face_i.len() + cloth_i.len());
    let mut combined_submeshes = Vec::with_capacity(3);

    // 子网格 0：写实 PBR 柱廊 + 前景遮挡柱
    let pbr_offset = u32::try_from(combined_i.len()).unwrap_or(u32::MAX);
    for (part_v, part_i) in [(&col_v, &col_i), (&fore_v, &fore_i)] {
        let base = u32::try_from(combined_v.len()).unwrap_or(u32::MAX);
        combined_v.extend_from_slice(part_v);
        combined_i.extend(part_i.iter().map(|i| i.saturating_add(base)));
    }
    let pbr_count = u32::try_from(combined_i.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(pbr_offset);
    combined_submeshes.push(Submesh::new(pbr_offset, pbr_count, 0));

    // 子网格 1：卡通角色脸部
    let face_offset = u32::try_from(combined_i.len()).unwrap_or(u32::MAX);
    let face_base = u32::try_from(combined_v.len()).unwrap_or(u32::MAX);
    combined_v.extend_from_slice(&face_v);
    combined_i.extend(face_i.iter().map(|i| i.saturating_add(face_base)));
    let face_count = u32::try_from(combined_i.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(face_offset);
    combined_submeshes.push(Submesh::new(face_offset, face_count, 1));

    // 子网格 2：卡通角色服饰与发冠
    let cloth_offset = u32::try_from(combined_i.len()).unwrap_or(u32::MAX);
    let cloth_base = u32::try_from(combined_v.len()).unwrap_or(u32::MAX);
    combined_v.extend_from_slice(&cloth_v);
    combined_i.extend(cloth_i.iter().map(|i| i.saturating_add(cloth_base)));
    let cloth_count = u32::try_from(combined_i.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(cloth_offset);
    combined_submeshes.push(Submesh::new(cloth_offset, cloth_count, 2));

    generate_tangents(&mut combined_v, &combined_i);
    let combined_mesh = MeshData::new(
        combined_v,
        combined_i,
        combined_submeshes,
        vec![
            PbrMaterial::default()
                .with_base_color([0.82, 0.80, 0.76, 1.0])
                .with_metallic(0.08)
                .with_roughness(0.55),
            PbrMaterial::default()
                .with_base_color([0.98, 0.88, 0.80, 1.0])
                .with_metallic(0.0)
                .with_roughness(0.85),
            PbrMaterial::default()
                .with_base_color([0.30, 0.54, 0.90, 1.0])
                .with_metallic(0.05)
                .with_roughness(0.65),
        ],
    );

    let identity = Mat4::IDENTITY;
    let instances = vec![
        SceneInstance::new(1, MIXED_LOOKDEV_MESH_COLONNADE, identity)
            .with_material_handle(MaterialHandle::new(1))
            .with_layer_mask(MIXED_LOOKDEV_PBR_LAYER)
            .with_cast_shadow(true),
        SceneInstance::new(2, MIXED_LOOKDEV_MESH_FORE_PILLAR, identity)
            .with_material_handle(MaterialHandle::new(2))
            .with_layer_mask(MIXED_LOOKDEV_PBR_LAYER)
            .with_cast_shadow(true),
        SceneInstance::new(3, MIXED_LOOKDEV_MESH_TOON_FACE, identity)
            .with_material_handle(MaterialHandle::new(3))
            .with_layer_mask(MIXED_LOOKDEV_TOON_FACE_LAYER)
            .with_cast_shadow(true),
        SceneInstance::new(4, MIXED_LOOKDEV_MESH_TOON_CLOTH, identity)
            .with_material_handle(MaterialHandle::new(4))
            .with_layer_mask(MIXED_LOOKDEV_TOON_CLOTH_LAYER)
            .with_cast_shadow(true),
    ];

    MixedStyleLookDevScene {
        colonnade_mesh,
        fore_pillar_mesh,
        toon_face_mesh,
        toon_cloth_mesh,
        combined_mesh,
        instances,
        config: build_mixed_style_lookdev_config(),
    }
}

/// 将 R3 同屏混搭 LookDev 展厅上传至 [`Viewport3DHostController`] 并切换为 [`MixedStyleStrategy`]。
pub fn apply_mixed_style_lookdev_scene(
    host: &Viewport3DHostController,
) -> RenderResult<MixedStyleLookDevScene> {
    let scene = build_mixed_style_lookdev_scene();
    let strategy = MixedStyleStrategy::with_config(scene.config.clone())?;
    host.clear_pool_meshes();
    host.set_pool_mesh(MIXED_LOOKDEV_MESH_COLONNADE, scene.colonnade_mesh.clone());
    host.set_pool_mesh(
        MIXED_LOOKDEV_MESH_FORE_PILLAR,
        scene.fore_pillar_mesh.clone(),
    );
    host.set_pool_mesh(MIXED_LOOKDEV_MESH_TOON_FACE, scene.toon_face_mesh.clone());
    host.set_pool_mesh(MIXED_LOOKDEV_MESH_TOON_CLOTH, scene.toon_cloth_mesh.clone());
    host.set_instances(scene.instances.clone());
    host.set_debug_layer_visibility_mask(RenderLayerMask::ALL);
    let _ = host.set_pass_inspection(None);
    host.set_render_strategy(strategy);
    Ok(scene)
}

#[cfg(test)]
mod nav_preset_tests {
    use super::{
        NavPresetConfirmModel, has_custom_nav_params, restore_nav_preset_defaults,
        switch_nav_preset_preserving_custom,
    };
    use crate::i18n::NoticeDescriptor;
    use unbound_3d_ui::{
        AdaptiveResolutionConfig, Viewport3DNavigationConfig, Viewport3DNavigationPreset,
    };

    #[test]
    fn default_config_is_not_custom_and_switches_without_notice() {
        let cfg = Viewport3DNavigationConfig::default();
        assert!(!has_custom_nav_params(&cfg));

        let outcome = switch_nav_preset_preserving_custom(cfg, Viewport3DNavigationPreset::Blender);
        assert!(outcome.changed_preset);
        assert!(!outcome.preserved_custom);
        assert_eq!(outcome.next.preset, Viewport3DNavigationPreset::Blender);
        assert!(outcome.notice.is_none());
    }

    #[test]
    fn switching_preset_preserves_all_custom_navigation_fields() {
        let custom_drs = AdaptiveResolutionConfig::default()
            .with_enabled(false)
            .with_min_scale(0.75);
        let cfg = Viewport3DNavigationConfig::default()
            .with_preset(Viewport3DNavigationPreset::Standard)
            .with_orbit_sensitivity(1.8)
            .with_pan_sensitivity(0.6)
            .with_zoom_sensitivity(1.4)
            .with_invert_y(true)
            .with_inertia_enabled(false)
            .with_inertia_damping(12.0)
            .with_adaptive_resolution(custom_drs);

        assert!(has_custom_nav_params(&cfg));

        let outcome = switch_nav_preset_preserving_custom(cfg, Viewport3DNavigationPreset::Maya);
        assert!(outcome.changed_preset);
        assert!(outcome.preserved_custom);
        assert_eq!(outcome.next.preset, Viewport3DNavigationPreset::Maya);
        assert!((outcome.next.orbit_sensitivity - 1.8).abs() < f32::EPSILON);
        assert!((outcome.next.pan_sensitivity - 0.6).abs() < f32::EPSILON);
        assert!((outcome.next.zoom_sensitivity - 1.4).abs() < f32::EPSILON);
        assert!(outcome.next.invert_y);
        assert!(!outcome.next.inertia_enabled);
        assert!((outcome.next.inertia_damping - 12.0).abs() < f32::EPSILON);
        assert_eq!(outcome.next.adaptive_resolution, custom_drs);
        assert_eq!(
            outcome.notice,
            Some(NoticeDescriptor::NavPresetKeptCustom {
                preset: Viewport3DNavigationPreset::Maya,
            })
        );
    }

    #[test]
    fn confirm_model_restores_defaults_only_after_confirmation() {
        let mut model = NavPresetConfirmModel::new();
        assert!(!model.is_open());

        model.request_restore(Viewport3DNavigationPreset::Blender);
        assert!(model.is_open());
        model.cancel();
        assert!(!model.is_open());
        assert!(model.confirm().is_none());

        model.request_restore(Viewport3DNavigationPreset::Blender);
        let result = model.confirm();
        assert!(!model.is_open());
        assert!(result.is_some());
        if let Some((cfg, notice)) = result {
            assert_eq!(
                cfg,
                restore_nav_preset_defaults(Viewport3DNavigationPreset::Blender)
            );
            assert!(!has_custom_nav_params(&cfg));
            assert_eq!(
                notice,
                NoticeDescriptor::NavPresetRestoredDefaults {
                    preset: Viewport3DNavigationPreset::Blender,
                }
            );
        }
    }

    #[test]
    fn procedural_builders_and_nav_checks_handle_degenerate_and_non_finite_inputs() {
        assert_eq!(super::normalize3([0.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        assert_eq!(super::normalize3([f32::NAN, 1.0, 0.0]), [0.0, 1.0, 0.0]);
        assert_eq!(
            super::normalize3([f32::INFINITY, 0.0, 0.0]),
            [0.0, 1.0, 0.0]
        );

        // 零边长纹理应被夹紧至 1x1 而非除零或 panic。
        let zero_tex = super::build_albedo_texture(0);
        assert!(zero_tex.is_some());
        assert!(super::build_normal_texture(0).is_some());
        assert!(super::build_orm_texture(0).is_some());
        assert!(super::build_emissive_texture(0).is_some());
        assert!(super::build_mask_texture(0).is_some());
        assert!(super::build_matcap_texture(0).is_some());

        // 非有限导航灵敏度必须被识别为偏离默认配置（防止 NaN 逃逸）。
        let nan_cfg = Viewport3DNavigationConfig {
            orbit_sensitivity: f32::NAN,
            ..Viewport3DNavigationConfig::default()
        };
        assert!(has_custom_nav_params(&nan_cfg));

        // 全部内置几何体预设顶点与法线必须保持有限值，索引不越界。
        for preset in super::GeometryPreset::ALL {
            let mesh = super::build_preset_scene(preset);
            let vertex_len = mesh.vertices.len();
            assert!(
                mesh.vertices.iter().all(|v| {
                    v.position.iter().all(|c| c.is_finite())
                        && v.normal.iter().all(|c| c.is_finite())
                }),
                "preset {preset:?} produced non-finite vertex attributes"
            );
            assert!(
                mesh.indices.iter().all(|&idx| (idx as usize) < vertex_len),
                "preset {preset:?} contains out-of-bounds index"
            );
        }
    }

    #[test]
    fn all_preset_geometries_have_outward_ccw_winding() {
        for preset in super::GeometryPreset::ALL {
            let mesh = super::build_preset_scene(preset);
            if preset == super::GeometryPreset::LookDevR1 {
                assert_eq!(mesh.submeshes.len(), 14);
            } else {
                assert_eq!(mesh.submeshes.len(), 3);
            }
            for (sub_idx, submesh) in mesh.submeshes.iter().enumerate() {
                let start = submesh.index_offset as usize;
                let end = start + submesh.index_count as usize;
                let sub_indices = &mesh.indices[start..end];
                assert_eq!(sub_indices.len() % 3, 0);

                let mut checked = 0usize;
                for tri in sub_indices.as_chunks::<3>().0 {
                    let v0 = &mesh.vertices[tri[0] as usize];
                    let v1 = &mesh.vertices[tri[1] as usize];
                    let v2 = &mesh.vertices[tri[2] as usize];
                    let e1 = [
                        v1.position[0] - v0.position[0],
                        v1.position[1] - v0.position[1],
                        v1.position[2] - v0.position[2],
                    ];
                    let e2 = [
                        v2.position[0] - v0.position[0],
                        v2.position[1] - v0.position[1],
                        v2.position[2] - v0.position[2],
                    ];
                    let face_n = super::cross3(e1, e2);
                    let area2_sq =
                        face_n[0] * face_n[0] + face_n[1] * face_n[1] + face_n[2] * face_n[2];
                    if area2_sq <= 1e-12 {
                        continue;
                    }
                    let avg_n = [
                        v0.normal[0] + v1.normal[0] + v2.normal[0],
                        v0.normal[1] + v1.normal[1] + v2.normal[1],
                        v0.normal[2] + v1.normal[2] + v2.normal[2],
                    ];
                    let alignment =
                        face_n[0] * avg_n[0] + face_n[1] * avg_n[1] + face_n[2] * avg_n[2];
                    assert!(
                        alignment > 0.0,
                        "preset {preset:?} submesh {sub_idx} triangle {tri:?} has inward winding (dot={alignment})"
                    );
                    checked += 1;
                }
                assert!(
                    checked > 0,
                    "preset {preset:?} submesh {sub_idx} had no non-degenerate triangles"
                );
            }
        }
    }
}
