use std::f32::consts::PI;

use unbound_3d_core::{
    AlphaMode, AntiAliasingConfig, AntiAliasingMode, CameraProjection, CameraState,
    DebugShadingMode, GtaoConfig, HeightFogConfig, LightingConfig, MeshData, PbrMaterial,
    PbrVertex, RenderLayerMask, RenderQualityTier, Submesh, generate_tangents,
};
use unbound_3d_pipelines::{
    BloomTonemapConfig, CsmShadowConfig, DefaultPbrConfig, DefaultPbrStrategy, PbrRenderer,
    SkyAtmosphereConfig, TransparentRefractionMaterialParams,
};
use unbound_3d_render::RenderResult;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookDevR2Settings {
    pub gtao_enabled: bool,

    pub height_fog_enabled: bool,

    pub refraction_enabled: bool,

    pub motion_vectors_enabled: bool,

    pub aa_mode: AntiAliasingMode,
}

impl Default for LookDevR2Settings {
    fn default() -> Self {
        Self {
            gtao_enabled: true,
            height_fog_enabled: true,
            refraction_enabled: true,
            motion_vectors_enabled: true,
            aa_mode: AntiAliasingMode::Fxaa,
        }
    }
}

impl LookDevR2Settings {
    #[must_use]
    pub fn to_gtao_config(self) -> GtaoConfig {
        GtaoConfig {
            enabled: self.gtao_enabled,
            layer_mask: RenderLayerMask::ALL,
            half_res: true,
            radius: 0.75,
            slice_count: 3,
            steps_per_slice: 3,
            falloff: 0.65,
            intensity: 1.25,
            bilateral_blur_enabled: true,
        }
    }

    #[must_use]
    pub fn to_height_fog_config(self) -> HeightFogConfig {
        HeightFogConfig {
            enabled: self.height_fog_enabled,
            fog_color: [0.62, 0.74, 0.88],
            density: 0.055,
            height_falloff: 0.35,
            base_height: -0.6,
            start_distance: 2.5,
            max_opacity: 0.92,
            inscattering_color: [1.0, 0.88, 0.72],
            inscattering_exponent: 8.0,
            sky_horizon_blend: 0.65,
            layer_mask: RenderLayerMask::ALL,
        }
    }

    #[must_use]
    pub fn to_anti_aliasing_config(self) -> AntiAliasingConfig {
        AntiAliasingConfig {
            mode: self.aa_mode,
            fxaa_subpixel_quality: 0.75,
            smaa_edge_threshold: 0.1,
        }
    }

    #[must_use]
    pub fn to_default_pbr_config(
        self,
        quality_tier: RenderQualityTier,
        shadows_enabled: bool,
        debug_mode: DebugShadingMode,
    ) -> DefaultPbrConfig {
        DefaultPbrConfig {
            quality_tier,
            shadows_enabled,
            debug_mode,
            gtao: self.to_gtao_config(),
            height_fog: self.to_height_fog_config(),
            anti_aliasing: self.to_anti_aliasing_config(),
            transparent_refraction_enabled: self.refraction_enabled,
            motion_vectors_enabled: self.motion_vectors_enabled,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LookDevR2Scene {
    pub mesh: MeshData,

    pub camera: CameraState,

    pub lighting: LightingConfig,

    pub sky: SkyAtmosphereConfig,

    pub bloom: BloomTonemapConfig,

    pub csm: CsmShadowConfig,

    pub settings: LookDevR2Settings,

    pub transparent_material: TransparentRefractionMaterialParams,
}

impl LookDevR2Scene {
    pub fn apply_to_renderer(&self, renderer: &mut PbrRenderer) -> RenderResult<()> {
        renderer.upload_mesh(self.mesh.clone())?;
        renderer.set_csm_config(self.csm.clone())?;
        renderer.set_sky_atmosphere(Some(self.sky.clone()))?;
        renderer.set_bloom_config(self.bloom.clone())?;
        renderer.set_gtao_config(self.settings.to_gtao_config())?;
        renderer.set_height_fog_config(self.settings.to_height_fog_config())?;
        renderer.set_anti_aliasing_config(self.settings.to_anti_aliasing_config())?;
        renderer.set_transparent_refraction_enabled(self.settings.refraction_enabled);
        renderer.set_motion_vectors_enabled(self.settings.motion_vectors_enabled);
        Ok(())
    }

    pub fn build_strategy(
        &self,
        quality_tier: RenderQualityTier,
        shadows_enabled: bool,
        debug_mode: DebugShadingMode,
    ) -> RenderResult<DefaultPbrStrategy> {
        let cfg = self
            .settings
            .to_default_pbr_config(quality_tier, shadows_enabled, debug_mode);
        let mut strategy = DefaultPbrStrategy::with_config(cfg);
        strategy.set_csm_config(self.csm.clone())?;
        strategy.set_sky_atmosphere(Some(self.sky.clone()))?;
        strategy.set_bloom_config(self.bloom.clone())?;
        strategy.set_transparent_material(self.transparent_material);
        Ok(strategy)
    }
}

#[must_use]
pub fn build_lookdev_r2_scene(settings: LookDevR2Settings) -> LookDevR2Scene {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::new();

    let start_ground = indices.len() as u32;
    append_box(
        &mut vertices,
        &mut indices,
        [0.0, -0.75, -2.5],
        [14.0, 0.3, 18.0],
        [0.52, 0.54, 0.58],
    );
    submeshes.push(Submesh::new(
        start_ground,
        indices.len() as u32 - start_ground,
        0,
    ));

    let start_gtao = indices.len() as u32;

    append_box(
        &mut vertices,
        &mut indices,
        [-2.2, 0.55, -2.6],
        [3.6, 2.3, 0.35],
        [0.82, 0.80, 0.76],
    );
    append_box(
        &mut vertices,
        &mut indices,
        [-3.85, 0.55, -1.1],
        [0.35, 2.3, 3.0],
        [0.80, 0.78, 0.74],
    );

    for i in 0..3 {
        let x = -3.1 + (i as f32) * 0.95;
        append_box(
            &mut vertices,
            &mut indices,
            [x, 0.45, -2.05],
            [0.32, 2.1, 0.32],
            [0.85, 0.83, 0.79],
        );
    }
    submeshes.push(Submesh::new(
        start_gtao,
        indices.len() as u32 - start_gtao,
        1,
    ));

    let start_ridges = indices.len() as u32;
    for (idx, &(x, y, z, w, h, d)) in [
        (-1.2_f32, 0.2_f32, -6.5_f32, 2.8_f32, 1.6_f32, 1.2_f32),
        (2.4, 0.5, -8.5, 3.4, 2.2, 1.4),
        (-2.8, 0.9, -11.0, 4.2, 3.0, 1.6),
    ]
    .iter()
    .enumerate()
    {
        let tint = 0.46 + (idx as f32) * 0.05;
        append_box(
            &mut vertices,
            &mut indices,
            [x, y, z],
            [w, h, d],
            [tint, tint + 0.03, tint + 0.07],
        );
    }
    submeshes.push(Submesh::new(
        start_ridges,
        indices.len() as u32 - start_ridges,
        2,
    ));

    let start_aa = indices.len() as u32;
    for i in 0..5 {
        let offset = (i as f32 - 2.0) * 0.28;
        let bright = if i % 2 == 0 {
            [0.96, 0.96, 0.98]
        } else {
            [0.08, 0.09, 0.11]
        };
        append_rotated_bar(
            &mut vertices,
            &mut indices,
            [2.15 + offset * 0.65, 0.45 + offset * 0.35, -1.35],
            [0.14, 1.45, 0.12],
            0.48,
            bright,
        );
    }
    submeshes.push(Submesh::new(start_aa, indices.len() as u32 - start_aa, 3));

    let start_glass = indices.len() as u32;
    append_box(
        &mut vertices,
        &mut indices,
        [0.45, 0.25, -1.75],
        [1.15, 1.35, 0.06],
        [0.72, 0.88, 0.98],
    );
    append_box(
        &mut vertices,
        &mut indices,
        [0.85, 0.15, -0.95],
        [0.95, 1.15, 0.06],
        [0.96, 0.80, 0.72],
    );
    submeshes.push(Submesh::new(
        start_glass,
        indices.len() as u32 - start_glass,
        4,
    ));

    let start_sphere = indices.len() as u32;
    append_uv_sphere(
        &mut vertices,
        &mut indices,
        [0.0, 0.22, -0.35],
        0.58,
        24,
        16,
        [0.85, 0.95, 1.0],
    );
    submeshes.push(Submesh::new(
        start_sphere,
        indices.len() as u32 - start_sphere,
        5,
    ));

    generate_tangents(&mut vertices, &indices);

    let materials = vec![
        PbrMaterial::default()
            .with_base_color([0.48, 0.50, 0.54, 1.0])
            .with_roughness(0.88)
            .with_metallic(0.0),
        PbrMaterial::default()
            .with_base_color([0.84, 0.82, 0.78, 1.0])
            .with_roughness(0.92)
            .with_metallic(0.0),
        PbrMaterial::default()
            .with_base_color([0.36, 0.41, 0.48, 1.0])
            .with_roughness(0.85)
            .with_metallic(0.05),
        PbrMaterial::default()
            .with_base_color([0.92, 0.92, 0.95, 1.0])
            .with_roughness(0.35)
            .with_metallic(0.1),
        PbrMaterial::default()
            .with_base_color([0.74, 0.88, 0.98, 0.42])
            .with_roughness(0.08)
            .with_metallic(0.0)
            .with_alpha_mode(AlphaMode::Blend),
        PbrMaterial::default()
            .with_base_color([0.86, 0.95, 1.0, 0.36])
            .with_roughness(0.04)
            .with_metallic(0.0)
            .with_alpha_mode(AlphaMode::Blend),
    ];

    let mesh = MeshData::new(vertices, indices, submeshes, materials);

    let camera = CameraState {
        position: [0.35, 1.45, 4.35],
        target: [-0.25, 0.25, -1.6],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 60.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 44.0_f32.to_radians(),
        },
    };

    let sun_dir = normalize3([0.38, 0.72, -0.58]);
    let lighting = LightingConfig {
        key_light_direction: [-sun_dir[0], -sun_dir[1], -sun_dir[2]],
        key_light_intensity: 3.2,
        ..LightingConfig::default()
    };

    let mut sky = SkyAtmosphereConfig::noon();
    sky.sun_direction = sun_dir;

    let bloom = BloomTonemapConfig::with_bloom(1.05, 0.22, 1.0);

    let mut csm = CsmShadowConfig::standard(lighting.key_light_direction, RenderLayerMask::ALL);
    csm.atlas_layout = true;

    let transparent_material = TransparentRefractionMaterialParams {
        base_color: [0.84, 0.94, 1.0, 0.38],
        transmission: 0.92,
        ior: 1.48,
        thickness: 0.35,
    };

    LookDevR2Scene {
        mesh,
        camera,
        lighting,
        sky,
        bloom,
        csm,
        settings,
        transparent_material,
    }
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn append_box(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    size: [f32; 3],
    color: [f32; 3],
) {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [hx, hy, -hz],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [-hx, hy, -hz],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
                [-hx, -hy, hz],
            ],
        ),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        for (corner, uv) in corners.iter().zip(uvs.iter()) {
            vertices.push(PbrVertex {
                position: [
                    center[0] + corner[0],
                    center[1] + corner[1],
                    center[2] + corner[2],
                ],
                normal,
                uv0: *uv,
                tangent: [1.0, 0.0, 0.0, 1.0],
                color,
                pad: 0.0,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn append_rotated_bar(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    size: [f32; 3],
    roll_rad: f32,
    color: [f32; 3],
) {
    let start_v = vertices.len();
    append_box(vertices, indices, [0.0, 0.0, 0.0], size, color);
    let (s, c) = roll_rad.sin_cos();
    for v in &mut vertices[start_v..] {
        let x = v.position[0];
        let y = v.position[1];
        v.position[0] = center[0] + x * c - y * s;
        v.position[1] = center[1] + x * s + y * c;
        v.position[2] += center[2];
        let nx = v.normal[0];
        let ny = v.normal[1];
        v.normal[0] = nx * c - ny * s;
        v.normal[1] = nx * s + ny * c;
    }
}

fn append_uv_sphere(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    radius: f32,
    segments: u32,
    rings: u32,
    color: [f32; 3],
) {
    let base = vertices.len() as u32;
    for r in 0..=rings {
        let v_frac = (r as f32) / (rings as f32);
        let theta = v_frac * PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for s in 0..=segments {
            let u_frac = (s as f32) / (segments as f32);
            let phi = u_frac * 2.0 * PI;
            let nx = sin_t * phi.cos();
            let ny = cos_t;
            let nz = sin_t * phi.sin();
            vertices.push(PbrVertex {
                position: [
                    center[0] + nx * radius,
                    center[1] + ny * radius,
                    center[2] + nz * radius,
                ],
                normal: [nx, ny, nz],
                uv0: [u_frac, v_frac],
                tangent: [1.0, 0.0, 0.0, 1.0],
                color,
                pad: 0.0,
            });
        }
    }
    let stride = segments + 1;
    for r in 0..rings {
        for s in 0..segments {
            let a = base + r * stride + s;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
}
