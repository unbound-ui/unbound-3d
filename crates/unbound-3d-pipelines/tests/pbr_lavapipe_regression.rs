//! 无头 Mesa Lavapipe（`UNBOUND_TEST_GPU=cpu`）PBR 像素回归测试集。
//!
//! 覆盖验收项：
//! - Cook-Torrance GGX 金属/粗糙响应；
//! - 切线空间 Normal 扰动与 TBN 手性；
//! - 线性 ORM（R=AO, G=Roughness, B=Metallic）；
//! - Emissive + 线性 HDR → ACES Filmic Tonemap → `linear_to_srgb()` 闭环；
//! - `Opaque` / `Mask` / `Blend` 透明排序与混合 + `double_sided` 双面渲染；
//! - 独立 U/V 寻址模式（重点验证 `MirroredRepeat`）；
//! - 程序化棚拍 IBL 漫反射/高光能量；
//! - 4x MSAA 边缘抗锯齿与动态 `render_scale`；
//! - `vbo_ring` 多帧动画顶点热更新（零重建 IBO）。

use unbound_3d_core::{
    AlphaMode, CameraProjection, CameraState, EnvironmentSource, FrameVertexUpdate, LightingConfig,
    MeshData, PbrMaterial, PbrVertex, Submesh, TextureSlot, WrapMode,
};
use unbound_3d_core::{Mat4, Vec3};
use unbound_3d_pipelines::{HeadlessRenderer, RenderPassInput};
use unbound_3d_render::{MeshId, SceneInstance, TextureRgba8};

fn ortho_camera() -> CameraState {
    CameraState {
        position: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 20.0,
        projection: CameraProjection::Orthographic { half_height: 1.0 },
    }
}

fn make_quad(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    z: f32,
    u_max: f32,
    v_max: f32,
) -> (Vec<PbrVertex>, Vec<u32>) {
    let vertices = vec![
        PbrVertex::new([x0, y0, z], [0.0, 0.0, 1.0])
            .with_tangent([1.0, 0.0, 0.0, 1.0])
            .with_uv0([0.0, v_max]),
        PbrVertex::new([x1, y0, z], [0.0, 0.0, 1.0])
            .with_tangent([1.0, 0.0, 0.0, 1.0])
            .with_uv0([u_max, v_max]),
        PbrVertex::new([x1, y1, z], [0.0, 0.0, 1.0])
            .with_tangent([1.0, 0.0, 0.0, 1.0])
            .with_uv0([u_max, 0.0]),
        PbrVertex::new([x0, y1, z], [0.0, 0.0, 1.0])
            .with_tangent([1.0, 0.0, 0.0, 1.0])
            .with_uv0([0.0, 0.0]),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    (vertices, indices)
}

fn single_quad_mesh(material: PbrMaterial) -> MeshData {
    let (vertices, indices) = make_quad(-0.95, -0.95, 0.95, 0.95, 0.0, 1.0, 1.0);
    let submeshes = vec![Submesh::new(0, 6, 0)];
    MeshData::new(vertices, indices, submeshes, vec![material])
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn luma(px: [u8; 4]) -> f32 {
    0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])
}

#[test]
fn pbr_ggx_metallic_and_roughness_response() {
    let mut renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 2.5,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let smooth_dielectric = PbrMaterial::default()
        .with_base_color([0.6, 0.6, 0.6, 1.0])
        .with_metallic(0.0)
        .with_roughness(0.15);
    renderer
        .upload_mesh(single_quad_mesh(smooth_dielectric))
        .expect("upload smooth dielectric");
    let smooth_img = renderer.render_rgba8(&input).expect("render smooth");
    let smooth_px = pixel_at(&smooth_img, 64, 32, 32);

    let rough_dielectric = PbrMaterial::default()
        .with_base_color([0.6, 0.6, 0.6, 1.0])
        .with_metallic(0.0)
        .with_roughness(0.90);
    renderer
        .upload_mesh(single_quad_mesh(rough_dielectric))
        .expect("upload rough dielectric");
    let rough_img = renderer.render_rgba8(&input).expect("render rough");
    let rough_px = pixel_at(&rough_img, 64, 32, 32);

    assert!(
        luma(smooth_px) > luma(rough_px) + 25.0,
        "smooth GGX peak ({smooth_px:?}) must exceed rough ({rough_px:?})"
    );

    // 使用中等光照强度与粗糙度，避免正入射 GGX 峰值在 ACES 高光压缩区饱和至纯白。
    input.lighting.key_light_intensity = 0.6;
    let gold_metal = PbrMaterial::default()
        .with_base_color([1.0, 0.78, 0.35, 1.0])
        .with_metallic(1.0)
        .with_roughness(0.5);
    renderer
        .upload_mesh(single_quad_mesh(gold_metal))
        .expect("upload gold metal");
    let gold_img = renderer.render_rgba8(&input).expect("render gold");
    let gold_px = pixel_at(&gold_img, 64, 32, 32);
    assert!(
        gold_px[0] > gold_px[1] + 10 && gold_px[1] > gold_px[2] + 40,
        "metallic gold specular must tint F0 by albedo: {gold_px:?}"
    );
}

#[test]
fn pbr_tangent_space_normal_perturbation() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    let flat_nm = TextureRgba8::new(1, 1, vec![128, 128, 255, 255]).expect("flat normal");
    let toward_nm = TextureRgba8::new(1, 1, vec![240, 128, 180, 255]).expect("toward normal");
    let away_nm = TextureRgba8::new(1, 1, vec![16, 128, 180, 255]).expect("away normal");
    renderer.upload_texture(1, &flat_nm).expect("upload flat");
    renderer
        .upload_texture(2, &toward_nm)
        .expect("upload toward");
    renderer.upload_texture(3, &away_nm).expect("upload away");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.lighting = LightingConfig {
        key_light_direction: [0.92, 0.0, 0.39],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 3.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let render_with_nm = |r: &mut HeadlessRenderer, tex_id: u32| -> [u8; 4] {
        let mat = PbrMaterial::default()
            .with_base_color([0.85, 0.85, 0.85, 1.0])
            .with_roughness(0.75)
            .with_normal_texture(TextureSlot::linear(tex_id));
        r.upload_mesh(single_quad_mesh(mat)).expect("upload mesh");
        let img = r.render_rgba8(&input).expect("render");
        pixel_at(&img, 64, 32, 32)
    };

    let flat_px = render_with_nm(&mut renderer, 1);
    let toward_px = render_with_nm(&mut renderer, 2);
    let away_px = render_with_nm(&mut renderer, 3);

    assert!(
        luma(toward_px) > luma(flat_px) + 15.0 && luma(flat_px) > luma(away_px) + 15.0,
        "tangent-space normal map must modulate lighting: toward={toward_px:?} flat={flat_px:?} away={away_px:?}"
    );
}

#[test]
fn pbr_linear_orm_channels_ao_roughness_and_metallic() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    // R=AO, G=Roughness, B=Metallic
    let high_ao_rough = TextureRgba8::new(1, 1, vec![255, 220, 0, 255]).expect("orm1");
    let low_ao_rough = TextureRgba8::new(1, 1, vec![20, 220, 0, 255]).expect("orm2");
    let smooth_nonmetal = TextureRgba8::new(1, 1, vec![255, 32, 0, 255]).expect("orm3");
    renderer.upload_texture(10, &high_ao_rough).expect("orm1");
    renderer.upload_texture(11, &low_ao_rough).expect("orm2");
    renderer.upload_texture(12, &smooth_nonmetal).expect("orm3");

    let mut ibl_input = RenderPassInput::new(64, 64);
    ibl_input.camera = ortho_camera();
    ibl_input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 0.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 1.4,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let mat_hi_ao = PbrMaterial::default()
        .with_base_color([0.9, 0.9, 0.9, 1.0])
        .with_metallic(1.0)
        .with_roughness(1.0)
        .with_orm_texture(TextureSlot::linear(10));
    renderer
        .upload_mesh(single_quad_mesh(mat_hi_ao))
        .expect("upload hi ao");
    let hi_ao_px = pixel_at(
        &renderer.render_rgba8(&ibl_input).expect("hi ao"),
        64,
        32,
        32,
    );

    let mat_lo_ao = PbrMaterial::default()
        .with_base_color([0.9, 0.9, 0.9, 1.0])
        .with_metallic(1.0)
        .with_roughness(1.0)
        .with_orm_texture(TextureSlot::linear(11));
    renderer
        .upload_mesh(single_quad_mesh(mat_lo_ao))
        .expect("upload lo ao");
    let lo_ao_px = pixel_at(
        &renderer.render_rgba8(&ibl_input).expect("lo ao"),
        64,
        32,
        32,
    );

    assert!(
        luma(hi_ao_px) > luma(lo_ao_px) + 30.0,
        "ORM R channel (AO) must attenuate IBL: high={hi_ao_px:?}, low={lo_ao_px:?}"
    );

    let mut direct_input = RenderPassInput::new(64, 64);
    direct_input.camera = ortho_camera();
    direct_input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 1.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let mat_smooth = PbrMaterial::default()
        .with_base_color([0.7, 0.7, 0.7, 1.0])
        .with_metallic(1.0)
        .with_roughness(1.0)
        .with_orm_texture(TextureSlot::linear(12));
    renderer
        .upload_mesh(single_quad_mesh(mat_smooth))
        .expect("upload smooth orm");
    let smooth_px = pixel_at(
        &renderer.render_rgba8(&direct_input).expect("smooth orm"),
        64,
        32,
        32,
    );

    renderer
        .upload_mesh(single_quad_mesh(mat_hi_ao))
        .expect("upload rough orm");
    let rough_px = pixel_at(
        &renderer.render_rgba8(&direct_input).expect("rough orm"),
        64,
        32,
        32,
    );

    assert!(
        luma(smooth_px) > luma(rough_px) + 25.0,
        "ORM G channel (Roughness) must control GGX highlight: smooth={smooth_px:?}, rough={rough_px:?}"
    );
}

#[test]
fn pbr_emissive_hdr_aces_tonemap_and_srgb_closure() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [0.0, 0.0, 0.0],
        key_light_intensity: 0.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let dark_mat = PbrMaterial::default().with_emissive([1.0, 0.5, 0.0], 0.0);
    renderer
        .upload_mesh(single_quad_mesh(dark_mat))
        .expect("dark mesh");
    let dark_px = pixel_at(&renderer.render_rgba8(&input).expect("dark"), 64, 32, 32);
    assert!(dark_px[0] <= 2 && dark_px[1] <= 2 && dark_px[2] <= 2);

    let mid_mat = PbrMaterial::default().with_emissive([1.0, 0.5, 0.0], 1.0);
    renderer
        .upload_mesh(single_quad_mesh(mid_mat))
        .expect("mid mesh");
    let mid_px = pixel_at(&renderer.render_rgba8(&input).expect("mid"), 64, 32, 32);
    assert!(
        mid_px[0] > 170 && mid_px[0] > mid_px[1] + 40 && mid_px[2] < 10,
        "emissive sRGB->linear->ACES->sRGB must preserve warm orange hue: {mid_px:?}"
    );

    let hdr_mat = PbrMaterial::default().with_emissive([1.0, 0.5, 0.0], 8.0);
    renderer
        .upload_mesh(single_quad_mesh(hdr_mat))
        .expect("hdr mesh");
    let hdr_px = pixel_at(&renderer.render_rgba8(&input).expect("hdr"), 64, 32, 32);
    assert!(
        hdr_px[0] > mid_px[0] && hdr_px[1] > mid_px[1],
        "HDR emissive must compress smoothly upward under ACES: mid={mid_px:?}, hdr={hdr_px:?}"
    );

    input.lighting.exposure = 0.25;
    let low_exp_px = pixel_at(&renderer.render_rgba8(&input).expect("low exp"), 64, 32, 32);
    assert!(
        luma(hdr_px) > luma(low_exp_px) + 20.0,
        "exposure push constant must modulate tonemap output: high={hdr_px:?}, low={low_exp_px:?}"
    );
}

#[test]
fn pbr_alpha_opaque_mask_blend_and_double_sided() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    let mask_tex = TextureRgba8::new(2, 1, vec![255, 20, 20, 0, 255, 20, 20, 255]).expect("mask");
    renderer.upload_texture(20, &mask_tex).expect("upload mask");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [0.0, 0.0, 0.0],
        key_light_intensity: 0.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    // 子网格 0：前景 Blend（绿色 50% 半透，特意放在前面以验证 Opaque->Mask->Blend 排序）
    // 子网格 1：中景 Mask（左半丢弃、右半红色不透明）
    // 子网格 2：背景 Opaque（纯蓝）
    let (mut v_bg, i_bg) = make_quad(-0.95, -0.95, 0.95, 0.95, -1.0, 1.0, 1.0);
    let (v_mask, i_mask) = make_quad(-0.95, -0.95, 0.95, 0.95, 0.0, 1.0, 1.0);
    let (v_blend, i_blend) = make_quad(-0.95, -0.95, -0.05, 0.95, 0.5, 1.0, 1.0);

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    let off_blend = indices.len() as u32;
    let base_blend = vertices.len() as u32;
    vertices.extend(v_blend);
    indices.extend(i_blend.into_iter().map(|i| i + base_blend));

    let off_mask = indices.len() as u32;
    let base_mask = vertices.len() as u32;
    vertices.extend(v_mask);
    indices.extend(i_mask.into_iter().map(|i| i + base_mask));

    let off_bg = indices.len() as u32;
    let base_bg = vertices.len() as u32;
    vertices.append(&mut v_bg);
    indices.extend(i_bg.into_iter().map(|i| i + base_bg));

    let materials = vec![
        PbrMaterial::default()
            .with_base_color([1.0, 1.0, 1.0, 0.5])
            .with_emissive([0.0, 1.0, 0.0], 1.5)
            .with_alpha_mode(AlphaMode::Blend),
        PbrMaterial::default()
            .with_base_color([1.0, 1.0, 1.0, 1.0])
            .with_emissive([1.0, 0.0, 0.0], 1.5)
            .with_alpha_mode(AlphaMode::Mask { cutoff: 0.5 })
            .with_base_color_texture(
                TextureSlot::srgb(20)
                    .with_address_modes(WrapMode::ClampToEdge, WrapMode::ClampToEdge),
            ),
        PbrMaterial::default()
            .with_emissive([0.0, 0.0, 1.0], 1.5)
            .with_alpha_mode(AlphaMode::Opaque),
    ];
    let submeshes = vec![
        Submesh::new(off_blend, 6, 0),
        Submesh::new(off_mask, 6, 1),
        Submesh::new(off_bg, 6, 2),
    ];

    renderer
        .upload_mesh(MeshData::new(vertices, indices, submeshes, materials))
        .expect("upload alpha scene");
    let img = renderer.render_rgba8(&input).expect("render alpha scene");

    // 左侧：Mask 丢弃后，前景绿色半透 Blend 叠加在背景蓝色 Opaque 之上 -> G 与 B 均应显著大于 80。
    let left_px = pixel_at(&img, 64, 14, 32);
    assert!(
        left_px[1] > 80 && left_px[2] > 80 && left_px[0] < 30,
        "left pixel must blend green over blue after mask discard: {left_px:?}"
    );
    // 右侧：Mask 保留红色且位于背景之上 -> R 显著主导。
    let right_px = pixel_at(&img, 64, 50, 32);
    assert!(
        right_px[0] > 180 && right_px[2] < 30,
        "right pixel must retain masked red over blue: {right_px:?}"
    );

    // 验证 double_sided：顺时针背面绕序四边形，关闭双面时应被剔除，开启双面时应可见。
    let (cw_verts, mut cw_indices) = make_quad(-0.9, -0.9, 0.9, 0.9, 0.0, 1.0, 1.0);
    cw_indices.reverse();
    let single_sided = PbrMaterial::default()
        .with_emissive([1.0, 1.0, 1.0], 2.0)
        .with_double_sided(false);
    renderer
        .upload_mesh(MeshData::new(
            cw_verts.clone(),
            cw_indices.clone(),
            vec![Submesh::new(0, 6, 0)],
            vec![single_sided],
        ))
        .expect("upload single-sided");
    let culled_px = pixel_at(&renderer.render_rgba8(&input).expect("culled"), 64, 32, 32);
    assert!(
        culled_px[0] < 5,
        "back-facing quad must be culled when double_sided=false: {culled_px:?}"
    );

    let double_sided = single_sided.with_double_sided(true);
    renderer
        .upload_mesh(MeshData::new(
            cw_verts,
            cw_indices,
            vec![Submesh::new(0, 6, 0)],
            vec![double_sided],
        ))
        .expect("upload double-sided");
    let visible_px = pixel_at(&renderer.render_rgba8(&input).expect("visible"), 64, 32, 32);
    assert!(
        visible_px[0] > 200,
        "back-facing quad must render when double_sided=true: {visible_px:?}"
    );
}

#[test]
fn pbr_mirrored_repeat_uv_addressing() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    // 2x1 纹理：左红、右蓝。
    let tex = TextureRgba8::new(2, 1, vec![255, 20, 20, 255, 20, 20, 255, 255]).expect("tex");
    renderer.upload_texture(30, &tex).expect("upload tex");

    let (vertices, indices) = make_quad(-1.0, -1.0, 1.0, 1.0, 0.0, 2.0, 1.0);
    let mat = PbrMaterial::default()
        .with_base_color([1.0, 1.0, 1.0, 1.0])
        .with_roughness(0.9)
        .with_base_color_texture(
            TextureSlot::srgb(30)
                .with_address_modes(WrapMode::MirroredRepeat, WrapMode::ClampToEdge),
        );
    renderer
        .upload_mesh(MeshData::new(
            vertices,
            indices,
            vec![Submesh::new(0, 6, 0)],
            vec![mat],
        ))
        .expect("upload mirrored mesh");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 3.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.4,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let img = renderer.render_rgba8(&input).expect("render mirrored");
    let q1 = pixel_at(&img, 64, 8, 32); // u ~ 0.25 -> 红
    let q2 = pixel_at(&img, 64, 24, 32); // u ~ 0.75 -> 蓝
    let q3 = pixel_at(&img, 64, 40, 32); // u ~ 1.25 -> 镜像为蓝！
    let q4 = pixel_at(&img, 64, 56, 32); // u ~ 1.75 -> 镜像为红！

    assert!(q1[0] > q1[2] + 50, "u=0.25 must be red: {q1:?}");
    assert!(q2[2] > q2[0] + 50, "u=0.75 must be blue: {q2:?}");
    assert!(
        q3[2] > q3[0] + 50,
        "u=1.25 under MirroredRepeat must mirror to blue: {q3:?}"
    );
    assert!(
        q4[0] > q4[2] + 50,
        "u=1.75 under MirroredRepeat must mirror to red: {q4:?}"
    );
}

#[test]
fn pbr_procedural_studio_ibl_contributes_energy() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    let mat = PbrMaterial::default()
        .with_base_color([0.9, 0.9, 0.9, 1.0])
        .with_metallic(1.0)
        .with_roughness(0.2);
    renderer
        .upload_mesh(single_quad_mesh(mat))
        .expect("upload metallic quad");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 0.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let off_px = pixel_at(&renderer.render_rgba8(&input).expect("ibl off"), 64, 32, 32);
    assert!(off_px[0] <= 2 && off_px[1] <= 2 && off_px[2] <= 2);

    input.lighting.environment = EnvironmentSource::ProceduralStudio {
        intensity: 1.5,
        rotation_rad: 0.35,
    };
    let on_px = pixel_at(&renderer.render_rgba8(&input).expect("ibl on"), 64, 32, 32);
    assert!(
        luma(on_px) > 60.0,
        "procedural studio IBL must illuminate metallic surface without direct light: {on_px:?}"
    );
}

#[test]
fn pbr_msaa_4x_edge_antialiasing_and_dynamic_render_scale() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    // 非 45° 斜边白三角形（纯自发光 0.8 避免 HDR 过曝掩盖子采样覆盖），检验 4x MSAA 边缘抗锯齿。
    let vertices = vec![
        PbrVertex::new([-0.85, -0.9, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.9, -0.7, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([-0.6, 0.9, 0.0], [0.0, 0.0, 1.0]),
    ];
    let mat = PbrMaterial::default().with_emissive([1.0, 1.0, 1.0], 0.8);
    renderer
        .upload_mesh(MeshData::new(
            vertices,
            vec![0, 1, 2],
            vec![Submesh::new(0, 3, 0)],
            vec![mat],
        ))
        .expect("upload triangle");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [0.0, 0.0, 0.0],
        key_light_intensity: 0.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };
    input.requested_msaa = 4;
    input.render_scale = 1.0;

    let img_msaa = renderer.render_rgba8(&input).expect("render 4x msaa");
    assert_eq!(renderer.renderer().effective_msaa_samples(), 4);
    assert_eq!(renderer.renderer().hdr_extent(), Some((64, 64)));

    let intermediate_edge_pixels = img_msaa
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 10 && px[0] < 180)
        .count();
    assert!(
        intermediate_edge_pixels >= 8,
        "4x MSAA resolve must produce anti-aliased intermediate edge pixels, got {intermediate_edge_pixels}"
    );

    // 验证动态 render_scale = 0.5 缩减内部 HDR 目标尺寸并正确输出至 64x64。
    input.render_scale = 0.5;
    let img_scaled = renderer.render_rgba8(&input).expect("render scaled");
    assert_eq!(renderer.renderer().hdr_extent(), Some((32, 32)));
    assert_eq!(img_scaled.len(), 64 * 64 * 4);
}

#[test]
fn pbr_vbo_ring_frame_vertex_hot_update_zero_ibo_rebuilds() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    let (vertices, indices) = make_quad(-0.9, -0.5, -0.2, 0.5, 0.0, 1.0, 1.0);
    let mat = PbrMaterial::default().with_emissive([0.2, 1.0, 0.4], 2.0);
    renderer
        .upload_mesh(MeshData::new(
            vertices,
            indices,
            vec![Submesh::new(0, 6, 0)],
            vec![mat],
        ))
        .expect("upload animated quad");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.clear_color = [0.0, 0.0, 0.0, 1.0];

    let frame0 = renderer.render_rgba8(&input).expect("render frame 0");
    assert!(pixel_at(&frame0, 64, 14, 32)[1] > 180);
    assert!(pixel_at(&frame0, 64, 50, 32)[1] < 5);

    // 连续热更 4 帧（跨越 3 槽位 vbo_ring 回绕），将四边形平稳迁移至右侧。
    for step in 1..=4_u32 {
        let t = (step as f32) / 4.0;
        let x0 = -0.9 + 1.1 * t;
        let x1 = -0.2 + 1.1 * t;
        let update = FrameVertexUpdate::new(vec![
            [x0, -0.5, 0.0],
            [x1, -0.5, 0.0],
            [x1, 0.5, 0.0],
            [x0, 0.5, 0.0],
        ]);
        renderer
            .update_frame_vertices(&update)
            .expect("vbo_ring hot update must succeed");
    }

    let frame4 = renderer.render_rgba8(&input).expect("render frame 4");
    assert!(
        pixel_at(&frame4, 64, 14, 32)[1] < 5 && pixel_at(&frame4, 64, 50, 32)[1] > 180,
        "vbo_ring hot-update must move quad from left to right"
    );
    assert_eq!(renderer.renderer().mesh_ring_stats(), Some((0, 4, 1)));
    assert!(renderer.renderer().vram_bytes() > 0);
}

#[test]
fn render_graph_diagnostics_snapshot_tracks_passes_draws_triangles_and_vram() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    let (vertices, indices) = make_quad(-0.6, -0.6, 0.6, 0.6, 0.0, 1.0, 1.0);
    let mat = PbrMaterial::default().with_base_color([0.8, 0.7, 0.6, 1.0]);
    renderer
        .upload_mesh(MeshData::new(
            vertices,
            indices,
            vec![Submesh::new(0, 6, 0)],
            vec![mat],
        ))
        .expect("upload quad");

    // 1. 开启 Studio 阴影（1024）：Shadow -> PBR -> Tonemap 全部 3 道 Pass 活跃执行。
    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.quality_tier = unbound_3d_core::RenderQualityTier::Studio;
    input.shadows_enabled = true;
    input.requested_msaa = 1;

    let _img_shadow = renderer.render_rgba8(&input).expect("render with shadows");
    let snap = renderer.diagnostics_snapshot().clone();
    assert_eq!(snap.executed_pass_count, 3);
    assert_eq!(snap.culled_pass_count, 0);
    assert_eq!(snap.shadow_resolution, 1024);
    assert_eq!(snap.hdr_extent, Some((64, 64)));
    assert_eq!(snap.target_extent, Some((64, 64)));
    assert_eq!(snap.msaa_samples, 1);
    assert!(snap.vram_bytes > 0);
    assert_eq!(snap.draw_calls, 3);
    assert_eq!(snap.triangles, 5);
    assert_eq!(snap.culling.total_instances, 1);
    assert_eq!(snap.culling.visible_instances, 1);

    let p_shadow = snap.find_pass("shadow_depth").expect("shadow_depth pass");
    let p_pbr = snap.find_pass("main_hdr_pbr").expect("main_hdr_pbr pass");
    let p_tone = snap.find_pass("tonemap").expect("tonemap pass");
    assert_eq!(p_shadow.execution_order, Some(0));
    assert_eq!(
        p_shadow.status,
        unbound_3d_render::RenderPassStatus::Executed
    );
    assert_eq!(p_shadow.draw_calls, 1);
    assert_eq!(p_shadow.triangles, 2);
    assert_eq!(p_pbr.execution_order, Some(1));
    assert_eq!(p_pbr.status, unbound_3d_render::RenderPassStatus::Executed);
    assert_eq!(p_pbr.draw_calls, 1);
    assert_eq!(p_pbr.triangles, 2);
    assert_eq!(p_tone.execution_order, Some(2));
    assert_eq!(p_tone.status, unbound_3d_render::RenderPassStatus::Executed);
    assert_eq!(p_tone.draw_calls, 1);
    assert_eq!(p_tone.triangles, 1);

    // 验证纯数据诊断快照可完整 JSON 往返序列化。
    let json = serde_json::to_string(&snap).expect("serialize diagnostics snapshot");
    let decoded: unbound_3d_render::RenderDiagnosticsSnapshot =
        serde_json::from_str(&json).expect("deserialize diagnostics snapshot");
    assert_eq!(decoded, snap);

    // 2. 关闭阴影并切换至 Preview：首帧初始化 1x1 占位阴影贴图，次帧 shadow_depth 被死 Pass 剔除跳过。
    input.quality_tier = unbound_3d_core::RenderQualityTier::Preview;
    input.shadows_enabled = false;
    let _ = renderer.render_rgba8(&input).expect("init dummy shadow");
    let _ = renderer
        .render_rgba8(&input)
        .expect("render without shadow");
    let snap_no_shadow = renderer.diagnostics_snapshot().clone();
    assert_eq!(snap_no_shadow.shadow_resolution, 0);
    assert_eq!(snap_no_shadow.executed_pass_count, 2);
    assert_eq!(snap_no_shadow.culled_pass_count, 1);
    assert_eq!(
        snap_no_shadow.find_pass("shadow_depth").map(|p| p.status),
        Some(unbound_3d_render::RenderPassStatus::Culled)
    );
    assert_eq!(snap_no_shadow.draw_calls, 2);
    assert_eq!(snap_no_shadow.triangles, 3);
}

#[test]
fn multi_mesh_instancing_1000_plus_and_per_view_per_shadow_culling() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");

    // 网格 1：漫反射白四边形，由每实例 color_tint 调制 albedo 决定最终颜色。
    let (quad_verts, quad_indices) = make_quad(-0.18, -0.18, 0.18, 0.18, 0.0, 1.0, 1.0);
    let matte_white = PbrMaterial::default()
        .with_base_color([1.0, 1.0, 1.0, 1.0])
        .with_metallic(0.0)
        .with_roughness(1.0);
    let mesh_quad = MeshId::new(1);
    renderer
        .upload_pool_mesh(
            mesh_quad,
            MeshData::new(
                quad_verts,
                quad_indices,
                vec![Submesh::new(0, 6, 0)],
                vec![matte_white],
            ),
        )
        .expect("upload pool quad mesh");

    // 网格 2：漫反射白三角形，验证多网格同时合批绘制。
    let tri_verts = vec![
        PbrVertex::new([-0.18, -0.18, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.18, -0.18, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.0, 0.22, 0.0], [0.0, 0.0, 1.0]),
    ];
    let mesh_tri = MeshId::new(2);
    renderer
        .upload_pool_mesh(
            mesh_tri,
            MeshData::new(
                tri_verts,
                vec![0, 1, 2],
                vec![Submesh::new(0, 3, 0)],
                vec![matte_white],
            ),
        )
        .expect("upload pool tri mesh");
    assert_eq!(renderer.renderer().pool_mesh_count(), 2);

    // 构造 1,050 个实例：1,000 个四边形（200 视锥内偏左红 + 800 远端视锥外）与 50 个三角形（30 视锥内偏右绿 + 20 远端不投射阴影）。
    let mut instances = Vec::with_capacity(1050);
    let mut next_id = 1_u32;

    for i in 0..200_u32 {
        let frac = (i as f32) / 199.0;
        let y = -0.35 + frac * 0.70;
        let z = -0.15 + ((i % 5) as f32) * 0.05;
        instances.push(
            SceneInstance::new(
                next_id,
                mesh_quad,
                Mat4::from_translation(Vec3::new(-0.5, y, z)),
            )
            .with_color_tint([1.0, 0.04, 0.04, 1.0]),
        );
        next_id += 1;
    }
    for i in 0..800_u32 {
        let x = 140.0 + (i as f32) * 2.0;
        instances.push(
            SceneInstance::new(
                next_id,
                mesh_quad,
                Mat4::from_translation(Vec3::new(x, 80.0, 0.0)),
            )
            .with_color_tint([0.2, 0.2, 1.0, 1.0]),
        );
        next_id += 1;
    }
    for i in 0..30_u32 {
        let frac = (i as f32) / 29.0;
        let y = -0.35 + frac * 0.70;
        instances.push(
            SceneInstance::new(
                next_id,
                mesh_tri,
                Mat4::from_translation(Vec3::new(0.5, y, 0.0)),
            )
            .with_color_tint([0.04, 1.0, 0.04, 1.0]),
        );
        next_id += 1;
    }
    for i in 0..20_u32 {
        let x = -160.0 - (i as f32) * 2.0;
        instances.push(
            SceneInstance::new(
                next_id,
                mesh_tri,
                Mat4::from_translation(Vec3::new(x, -90.0, 0.0)),
            )
            .with_cast_shadow(false),
        );
        next_id += 1;
    }
    renderer.set_instances(&instances);
    assert_eq!(renderer.renderer().instance_count(), 1050);

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera();
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.quality_tier = unbound_3d_core::RenderQualityTier::Studio;
    input.shadows_enabled = true;
    input.requested_msaa = 1;
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 5.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let rgba = renderer
        .render_rgba8(&input)
        .expect("render instanced scene");

    // 校验左侧红四边形实例化着色、右侧绿三角形实例化着色以及中央留白。
    let left_px = pixel_at(&rgba, 64, 16, 32);
    let right_px = pixel_at(&rgba, 64, 48, 32);
    let center_px = pixel_at(&rgba, 64, 32, 32);
    assert!(
        left_px[0] > 160 && left_px[0] > left_px[1].saturating_add(90),
        "left instanced quads must render strongly red: {left_px:?}"
    );
    assert!(
        right_px[1] > 160 && right_px[1] > right_px[0].saturating_add(90),
        "right instanced triangles must render strongly green: {right_px:?}"
    );
    assert!(
        center_px[0] < 10 && center_px[1] < 10 && center_px[2] < 10,
        "center gap between batches must stay dark background: {center_px:?}"
    );

    // 校验 RenderDiagnosticsSnapshot 中的 Per-View / Per-Shadow 剔除统计与合批 DrawCall 计数。
    let snap = renderer.diagnostics_snapshot().clone();
    assert_eq!(snap.culling.total_instances, 1050);
    assert_eq!(snap.culling.visible_instances, 230);
    assert_eq!(snap.culling.main_view_culled_instances, 820);
    assert_eq!(snap.culling.shadow_view_culled_instances, 800);
    assert_eq!(snap.culling.total_batches, 2);

    let p_pbr = snap.find_pass("main_hdr_pbr").expect("main_hdr_pbr pass");
    assert_eq!(
        p_pbr.draw_calls, 2,
        "230 visible instances across 2 meshes must collapse into exactly 2 instanced draw calls"
    );
    assert_eq!(p_pbr.triangles, 200 * 2 + 30);

    let p_shadow = snap.find_pass("shadow_depth").expect("shadow_depth pass");
    assert_eq!(p_shadow.draw_calls, 2);

    // 校验清空实例列表后单物体旧 API 100% 向后兼容回退。
    renderer.clear_instances();
    renderer
        .upload_mesh(single_quad_mesh(
            PbrMaterial::default()
                .with_base_color([0.0, 0.0, 0.0, 1.0])
                .with_metallic(0.0)
                .with_roughness(1.0)
                .with_emissive([0.05, 0.1, 1.0], 2.0),
        ))
        .expect("upload fallback single mesh");
    let fallback_rgba = renderer
        .render_rgba8(&input)
        .expect("render single-object fallback");
    let center_blue = pixel_at(&fallback_rgba, 64, 32, 32);
    assert!(
        center_blue[2] > 160 && center_blue[2] > center_blue[0].saturating_add(80),
        "clearing instances must cleanly restore single-object rendering: {center_blue:?}"
    );
    let snap_fallback = renderer.diagnostics_snapshot();
    assert_eq!(snap_fallback.culling.total_instances, 1);
    assert_eq!(snap_fallback.culling.visible_instances, 1);
    assert_eq!(snap_fallback.culling.total_batches, 1);
}

#[test]
fn gpu_skinning_multi_instance_offsets_and_shadow_pass_sync() {
    use unbound_3d_core::{BoundsMode, Mat3x4, Mat4, SkinVertex, Vec3};
    use unbound_3d_render::{MeshId, SceneInstance};

    let mut renderer = HeadlessRenderer::new().expect("headless vulkan 1.3 renderer must init");

    // 1) 未蒙皮静态背景接收面（z = -0.8），用于承接蒙皮物体投射的方向光阴影。
    let (bg_verts, bg_indices) = make_quad(-1.0, -1.0, 1.0, 1.0, -0.8, 1.0, 1.0);
    let bg_mat = PbrMaterial::default()
        .with_base_color([0.92, 0.92, 0.92, 1.0])
        .with_metallic(0.0)
        .with_roughness(0.9);
    let bg_mesh = MeshData::new(
        bg_verts,
        bg_indices,
        vec![Submesh::new(0, 6, 0)],
        vec![bg_mat],
    );
    assert!(!bg_mesh.is_skinned());
    renderer
        .upload_pool_mesh(MeshId::new(10), bg_mesh)
        .expect("upload static receiver quad");

    // 2) 分离顶点流的蒙皮四边形（初始位于原点 [-0.14, 0.14]^2, z = 0.0，受 joint 1 刚性驱动）。
    let (skin_verts, skin_indices) = make_quad(-0.14, -0.14, 0.14, 0.14, 0.0, 1.0, 1.0);
    let skin_stream = vec![SkinVertex::rigid(1); skin_verts.len()];
    let skin_mat = PbrMaterial::default()
        .with_base_color([1.0, 1.0, 1.0, 1.0])
        .with_metallic(0.0)
        .with_roughness(0.85);
    let skinned_mesh = MeshData::new(
        skin_verts,
        skin_indices,
        vec![Submesh::new(0, 6, 0)],
        vec![skin_mat],
    )
    .with_skin_vertices(skin_stream);
    assert!(skinned_mesh.is_skinned());
    renderer
        .upload_pool_mesh(MeshId::new(20), skinned_mesh)
        .expect("upload skinned quad");

    // 3) 全局 SSBO 48B Mat3x4 骨骼矩阵池：
    //    - 偏移 0（实例 A，红色）：joint 1 平移至左侧 (-0.55, 0.0, 0.15)
    //    - 偏移 2（实例 B，绿色）：joint 1 平移至右侧 (+0.55, 0.0, 0.15) 并附加非均匀缩放 (1.0, 1.4, 1.0)
    let frame1_palette = vec![
        Mat3x4::IDENTITY,
        Mat3x4::from_mat4(Mat4::from_translation(Vec3::new(-0.55, 0.0, 0.15))),
        Mat3x4::IDENTITY,
        Mat3x4::from_mat4(
            Mat4::from_translation(Vec3::new(0.55, 0.0, 0.15))
                * Mat4::from_scale(Vec3::new(1.0, 1.4, 1.0)),
        ),
    ];
    renderer.set_skin_matrices(&frame1_palette);

    let instances = vec![
        SceneInstance::new(0, MeshId::new(10), Mat4::IDENTITY).with_cast_shadow(false),
        SceneInstance::new(1, MeshId::new(20), Mat4::IDENTITY)
            .with_color_tint([1.0, 0.05, 0.05, 1.0])
            .with_skin_palette_offset(Some(0))
            .with_bounds_mode(BoundsMode::conservative_static(1.0)),
        SceneInstance::new(2, MeshId::new(20), Mat4::IDENTITY)
            .with_color_tint([0.05, 1.0, 0.05, 1.0])
            .with_skin_palette_offset(Some(2))
            .with_bounds_mode(BoundsMode::disabled()),
    ];
    renderer.set_instances(&instances);

    let mut input = RenderPassInput::new(128, 128);
    input.camera = ortho_camera();
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.quality_tier = unbound_3d_core::RenderQualityTier::Studio;
    input.shadows_enabled = true;
    input.requested_msaa = 1;
    // 光源沿 (+0.35, 0.0, 1.0) 方向斜射，将蒙皮后实例 B (+0.55, 0, 0.15) 的阴影投向 z=-0.8 背景面的 x ≈ +0.22 处。
    input.lighting = LightingConfig {
        key_light_direction: [0.35, 0.0, 1.0],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 4.5,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let rgba1 = renderer
        .render_rgba8(&input)
        .expect("render skinned scene frame 1");

    // 屏幕坐标换算：正交 [-1, 1] 映射到 [0, 128)，x = -0.55 -> px 29，x = +0.55 -> px 99，y = 0 -> px 64。
    let left_red = pixel_at(&rgba1, 128, 29, 64);
    let right_green = pixel_at(&rgba1, 128, 99, 64);
    assert!(
        left_red[0] > 140 && left_red[0] > left_red[1].saturating_add(80),
        "instance A (offset 0) must skin to left red quad: {left_red:?}"
    );
    assert!(
        right_green[1] > 140 && right_green[1] > right_green[0].saturating_add(80),
        "instance B (offset 2) must skin to right green quad: {right_green:?}"
    );
    // 验证非均匀缩放 (1.0, 1.4, 1.0)：原半高 0.14 拉伸至 0.196，y = +0.17 (py = 53) 处应仍为绿色。
    let right_green_stretched = pixel_at(&rgba1, 128, 99, 53);
    assert!(
        right_green_stretched[1] > 140
            && right_green_stretched[1] > right_green_stretched[0].saturating_add(80),
        "instance B non-uniform 1.4x Y scale must stretch to y=+0.17: {right_green_stretched:?}"
    );

    // 验证阴影 Pass 同步蒙皮：实例 B 蒙皮后投影到白色背景 x ≈ +0.22 (px 78, 64) 处应显著暗于上方受光背景 (px 78, 16)。
    let lit_bg = pixel_at(&rgba1, 128, 78, 16);
    let shadowed_bg = pixel_at(&rgba1, 128, 78, 64);
    assert!(
        luma(lit_bg) > luma(shadowed_bg) + 40.0,
        "skinned shadow pass must cast shadow at deformed position: lit={lit_bg:?}, shadowed={shadowed_bg:?}"
    );

    let snap = renderer.diagnostics_snapshot();
    assert_eq!(snap.culling.total_instances, 3);
    assert_eq!(snap.culling.visible_instances, 3);
    let p_shadow = snap.find_pass("shadow_depth").expect("shadow_depth pass");
    assert_eq!(
        p_shadow.draw_calls, 1,
        "2 skinned instances sharing MeshId(20) must collapse into 1 skinned shadow draw call"
    );

    // 4) 第二帧更新环形全局 SSBO 骨骼池：将实例 A 移至左上 (-0.55, +0.55, 0.15)，验证环形槽位更新生效。
    let frame2_palette = vec![
        Mat3x4::IDENTITY,
        Mat3x4::from_mat4(Mat4::from_translation(Vec3::new(-0.55, 0.55, 0.15))),
        Mat3x4::IDENTITY,
        Mat3x4::from_mat4(
            Mat4::from_translation(Vec3::new(0.55, 0.0, 0.15))
                * Mat4::from_scale(Vec3::new(1.0, 1.4, 1.0)),
        ),
    ];
    renderer.set_skin_matrices(&frame2_palette);
    let rgba2 = renderer
        .render_rgba8(&input)
        .expect("render skinned scene frame 2");
    // y = +0.55 在屏幕坐标系中位于顶部 128 * (1 - 0.55) / 2 ≈ 29。
    let top_left_red = pixel_at(&rgba2, 128, 29, 29);
    let old_left_bg = pixel_at(&rgba2, 128, 29, 64);
    assert!(
        top_left_red[0] > 140 && top_left_red[0] > top_left_red[1].saturating_add(80),
        "updated ring-buffer skin pose must move instance A to top-left: {top_left_red:?}"
    );
    assert!(
        old_left_bg[1] > 120 && old_left_bg[2] > 120,
        "previous position of instance A must reveal white background again: {old_left_bg:?}"
    );
}
