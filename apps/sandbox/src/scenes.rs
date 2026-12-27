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

pub const TEX_BASE_COLOR: u32 = 1;

pub const TEX_NORMAL: u32 = 2;

pub const TEX_ORM: u32 = 3;

pub const TEX_EMISSIVE: u32 = 4;

pub const TEX_MASK_ALBEDO: u32 = 5;

pub const TEX_MATCAP: u32 = 6;

pub const MIXED_LOOKDEV_PBR_LAYER: RenderLayerMask = RenderLayerMask::layer(0);

pub const MIXED_LOOKDEV_TOON_FACE_LAYER: RenderLayerMask = RenderLayerMask::layer(1);

pub const MIXED_LOOKDEV_TOON_CLOTH_LAYER: RenderLayerMask = RenderLayerMask::layer(2);

pub const MIXED_LOOKDEV_MESH_COLONNADE: MeshId = MeshId::new(101);

pub const MIXED_LOOKDEV_MESH_FORE_PILLAR: MeshId = MeshId::new(102);

pub const MIXED_LOOKDEV_MESH_TOON_FACE: MeshId = MeshId::new(103);

pub const MIXED_LOOKDEV_MESH_TOON_CLOTH: MeshId = MeshId::new(104);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeometryPreset {
    TorusKnot,

    UvSphere,

    BeveledCube,

    LookDevR1,

    LookDevR2,

    MixedStyleLookDev,
}

impl GeometryPreset {
    pub const ALL: [Self; 6] = [
        Self::TorusKnot,
        Self::UvSphere,
        Self::BeveledCube,
        Self::LookDevR1,
        Self::LookDevR2,
        Self::MixedStyleLookDev,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TorusKnot => "Torus Knot",
            Self::UvSphere => "UV Sphere",
            Self::BeveledCube => "Beveled Cube",
            Self::LookDevR1 => "Studio Stage",
            Self::LookDevR2 => "Atmosphere Stage",
            Self::MixedStyleLookDev => "Stylized Gallery",
        }
    }

    #[must_use]
    pub fn label_for_locale(self, locale: unbound_i18n::Locale) -> &'static str {
        let strings = crate::i18n::SandboxStrings::for_locale(locale);
        match self {
            Self::TorusKnot => strings.preset_torus_knot,
            Self::UvSphere => strings.preset_uv_sphere,
            Self::BeveledCube => strings.preset_beveled_cube,
            Self::LookDevR1 => strings.preset_lookdev_r1,
            Self::LookDevR2 => strings.preset_lookdev_r2,
            Self::MixedStyleLookDev => strings.preset_mixed_style_lookdev,
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::TorusKnot => Self::UvSphere,
            Self::UvSphere => Self::BeveledCube,
            Self::BeveledCube => Self::LookDevR1,
            Self::LookDevR1 => Self::LookDevR2,
            Self::LookDevR2 => Self::MixedStyleLookDev,
            Self::MixedStyleLookDev => Self::TorusKnot,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LookDevSunPreset {
    #[default]
    Noon,

    GoldenHour,

    Sunset,
}

impl LookDevSunPreset {
    pub const ALL: [Self; 3] = [Self::Noon, Self::GoldenHour, Self::Sunset];

    #[must_use]
    pub fn sun_direction(self) -> [f32; 3] {
        match self {
            Self::Noon => normalize3([0.28, 0.88, -0.38]),
            Self::GoldenHour => normalize3([0.55, 0.34, -0.76]),
            Self::Sunset => normalize3([0.14, 0.09, -0.98]),
        }
    }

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

#[derive(Debug, Clone)]
pub struct LookDevR1Scene {
    pub mesh: MeshData,

    pub point_lights: Vec<PointLightDesc>,

    pub spot_lights: Vec<SpotLightDesc>,

    pub sun_preset: LookDevSunPreset,

    pub csm_config: CsmShadowConfig,

    pub bloom_config: BloomTonemapConfig,
}

impl LookDevR1Scene {
    pub fn apply_to_renderer(&self, renderer: &mut PbrRenderer) -> RenderResult<()> {
        renderer.upload_mesh(self.mesh.clone())?;
        renderer.set_csm_config(self.csm_config.clone())?;
        renderer.set_local_lights(&self.point_lights, &self.spot_lights)?;
        renderer.set_sky_atmosphere(Some(self.sun_preset.sky_config()))?;
        renderer.set_bloom_config(self.bloom_config.clone())?;
        Ok(())
    }

    #[must_use]
    pub fn lighting_config(&self) -> LightingConfig {
        self.sun_preset.lighting_config()
    }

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

#[must_use]
pub fn build_lookdev_r1_mesh() -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::new();
    let mut materials = Vec::new();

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

const MAX_PROCEDURAL_TEXTURE_SIZE: u32 = 2048;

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

#[must_use]
pub fn build_preset_scene(preset: GeometryPreset) -> MeshData {
    if preset == GeometryPreset::LookDevR1 {
        return build_lookdev_r1_mesh();
    }
    if preset == GeometryPreset::LookDevR2 {
        return crate::lookdev_r2::build_lookdev_r2_scene(
            crate::lookdev_r2::LookDevR2Settings::default(),
        )
        .mesh;
    }
    if preset == GeometryPreset::MixedStyleLookDev {
        return build_mixed_style_lookdev_scene().combined_mesh;
    }
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::with_capacity(3);

    let hero_offset = u32::try_from(indices.len()).unwrap_or(u32::MAX);
    match preset {
        GeometryPreset::TorusKnot => append_torus_knot(&mut vertices, &mut indices, 96, 18),
        GeometryPreset::UvSphere => append_uv_sphere(&mut vertices, &mut indices, 0.92, 24, 36),
        GeometryPreset::BeveledCube => append_beveled_cube(&mut vertices, &mut indices, 0.78, 0.14),
        GeometryPreset::LookDevR1
        | GeometryPreset::LookDevR2
        | GeometryPreset::MixedStyleLookDev => {
            unreachable!("handled above")
        }
    }
    let hero_count = u32::try_from(indices.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(hero_offset);
    submeshes.push(Submesh::new(hero_offset, hero_count, 0));

    let mask_offset = u32::try_from(indices.len()).unwrap_or(u32::MAX);
    append_cylindrical_band(&mut vertices, &mut indices, 1.32, 0.26, 36, 0.0);
    let mask_count = u32::try_from(indices.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(mask_offset);
    submeshes.push(Submesh::new(mask_offset, mask_count, 1));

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

#[derive(Debug, Clone, PartialEq)]
pub struct NavPresetSwitchOutcome {
    pub previous: unbound_3d_ui::Viewport3DNavigationConfig,

    pub next: unbound_3d_ui::Viewport3DNavigationConfig,

    pub preserved_custom: bool,

    pub changed_preset: bool,

    pub notice: Option<crate::i18n::NoticeDescriptor>,
}

#[inline]
fn float_differs(a: f32, b: f32) -> bool {
    !a.is_finite() || !b.is_finite() || (a - b).abs() > f32::EPSILON
}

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

#[must_use]
pub fn restore_nav_preset_defaults(
    target: unbound_3d_ui::Viewport3DNavigationPreset,
) -> unbound_3d_ui::Viewport3DNavigationConfig {
    unbound_3d_ui::Viewport3DNavigationConfig::default().with_preset(target)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NavPresetConfirmModel {
    pending_preset: Option<unbound_3d_ui::Viewport3DNavigationPreset>,
}

impl NavPresetConfirmModel {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending_preset: None,
        }
    }

    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.pending_preset.is_some()
    }

    #[must_use]
    pub const fn pending_preset(&self) -> Option<unbound_3d_ui::Viewport3DNavigationPreset> {
        self.pending_preset
    }

    pub fn request_restore(&mut self, preset: unbound_3d_ui::Viewport3DNavigationPreset) {
        self.pending_preset = Some(preset);
    }

    pub fn cancel(&mut self) {
        self.pending_preset = None;
    }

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

#[derive(Debug, Clone)]
pub struct MixedStyleLookDevScene {
    pub colonnade_mesh: MeshData,

    pub fore_pillar_mesh: MeshData,

    pub toon_face_mesh: MeshData,

    pub toon_cloth_mesh: MeshData,

    pub combined_mesh: MeshData,

    pub instances: Vec<SceneInstance>,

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

    let face_mat = ToonMaterial::default()
        .with_base_color([0.98, 0.87, 0.78, 1.0])
        .with_outline([0.12, 0.08, 0.14, 1.0], 0.020, 0.5, 25.0)
        .with_reception_weights(MaterialReceptionWeights::TOON_FACE);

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

#[must_use]
pub fn build_mixed_style_lookdev_scene() -> MixedStyleLookDevScene {
    let mut col_v = Vec::new();
    let mut col_i = Vec::new();
    let stone_floor = [0.64, 0.62, 0.58];
    let stone_wall = [0.74, 0.72, 0.68];
    let stone_pillar = [0.82, 0.79, 0.73];

    append_colored_box(
        &mut col_v,
        &mut col_i,
        [-3.0, -1.05, -2.4],
        [3.0, -0.85, 2.0],
        stone_floor,
    );

    append_colored_box(
        &mut col_v,
        &mut col_i,
        [-3.0, -0.85, -2.2],
        [3.0, 2.2, -1.9],
        stone_wall,
    );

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

    let mut cloth_v = Vec::new();
    let mut cloth_i = Vec::new();

    append_colored_box(
        &mut cloth_v,
        &mut cloth_i,
        [-0.34, -0.18, -0.22],
        [0.34, 0.36, 0.22],
        [0.32, 0.56, 0.92],
    );

    append_colored_box(
        &mut cloth_v,
        &mut cloth_i,
        [-0.44, -0.85, -0.28],
        [0.44, -0.18, 0.28],
        [0.24, 0.42, 0.78],
    );

    append_colored_box(
        &mut cloth_v,
        &mut cloth_i,
        [-0.40, 0.28, -0.26],
        [0.40, 0.40, 0.26],
        [0.95, 0.68, 0.22],
    );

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

    let mut combined_v =
        Vec::with_capacity(col_v.len() + fore_v.len() + face_v.len() + cloth_v.len());
    let mut combined_i =
        Vec::with_capacity(col_i.len() + fore_i.len() + face_i.len() + cloth_i.len());
    let mut combined_submeshes = Vec::with_capacity(3);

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

    let face_offset = u32::try_from(combined_i.len()).unwrap_or(u32::MAX);
    let face_base = u32::try_from(combined_v.len()).unwrap_or(u32::MAX);
    combined_v.extend_from_slice(&face_v);
    combined_i.extend(face_i.iter().map(|i| i.saturating_add(face_base)));
    let face_count = u32::try_from(combined_i.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(face_offset);
    combined_submeshes.push(Submesh::new(face_offset, face_count, 1));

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

        let zero_tex = super::build_albedo_texture(0);
        assert!(zero_tex.is_some());
        assert!(super::build_normal_texture(0).is_some());
        assert!(super::build_orm_texture(0).is_some());
        assert!(super::build_emissive_texture(0).is_some());
        assert!(super::build_mask_texture(0).is_some());
        assert!(super::build_matcap_texture(0).is_some());

        let nan_cfg = Viewport3DNavigationConfig {
            orbit_sensitivity: f32::NAN,
            ..Viewport3DNavigationConfig::default()
        };
        assert!(has_custom_nav_params(&nan_cfg));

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
            match preset {
                super::GeometryPreset::LookDevR1 => assert_eq!(mesh.submeshes.len(), 14),
                super::GeometryPreset::LookDevR2 => assert_eq!(mesh.submeshes.len(), 6),
                _ => assert_eq!(mesh.submeshes.len(), 3),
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
