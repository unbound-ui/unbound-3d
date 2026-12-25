//! 无头 Mesa Lavapipe（`UNBOUND_TEST_GPU=cpu`）阴影、全套调试着色模式、动态光栅态与辅助线框回归测试。

use unbound_3d_core::{
    Aabb, CameraProjection, CameraState, CullMode, DebugShadingMode, EnvironmentSource, FrontFace,
    LightingConfig, MeshData, PbrMaterial, PbrVertex, RenderQualityTier, Submesh,
};
use unbound_3d_pipelines::{HeadlessRenderer, RenderPassInput};
use unbound_3d_render::{TextureRgba8, UpAxis};

fn ortho_camera(half_height: f32) -> CameraState {
    CameraState {
        position: [0.0, 0.0, 3.5],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 20.0,
        projection: CameraProjection::Orthographic { half_height },
    }
}

fn quad_verts(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    z: f32,
    normal: [f32; 3],
    color: [f32; 3],
) -> (Vec<PbrVertex>, Vec<u32>) {
    let verts = vec![
        PbrVertex::new([x0, y0, z], normal)
            .with_tangent([1.0, 0.0, 0.0, 1.0])
            .with_uv0([0.0, 1.0])
            .with_color(color),
        PbrVertex::new([x1, y0, z], normal)
            .with_tangent([1.0, 0.0, 0.0, 1.0])
            .with_uv0([1.0, 1.0])
            .with_color(color),
        PbrVertex::new([x1, y1, z], normal)
            .with_tangent([1.0, 0.0, 0.0, 1.0])
            .with_uv0([1.0, 0.0])
            .with_color(color),
        PbrVertex::new([x0, y1, z], normal)
            .with_tangent([1.0, 0.0, 0.0, 1.0])
            .with_uv0([0.0, 0.0])
            .with_color(color),
    ];
    (verts, vec![0, 1, 2, 0, 2, 3])
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn luma(px: [u8; 4]) -> f32 {
    0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len());
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    (sum as f32) / (a.len().max(1) as f32)
}

#[test]
fn shadow_map_casts_dark_region_and_respects_quality_tiers() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");

    // 接收面位于 z = 0，遮挡面位于上方前方 (y in [0.4, 1.0], z = 0.8)。
    // 45 度主光 [0, 0.707, 0.707] 会把阴影投射在接收面中央 (x = 0, y = -0.1)，而右侧 (x = 0.9, y = -0.1) 保持受光。
    let (mut verts, mut indices) =
        quad_verts(-1.4, -1.4, 1.4, 1.4, 0.0, [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]);
    let (occ_v, occ_i) = quad_verts(
        -0.38,
        0.42,
        0.38,
        1.02,
        0.8,
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    );
    let base = verts.len() as u32;
    verts.extend(occ_v);
    indices.extend(occ_i.into_iter().map(|i| i + base));

    let mat = PbrMaterial::default()
        .with_base_color([0.85, 0.85, 0.85, 1.0])
        .with_roughness(0.9)
        .with_metallic(0.0);
    let mesh = MeshData::new(verts, indices, vec![Submesh::new(0, 12, 0)], vec![mat]);
    renderer.upload_mesh(mesh).expect("upload shadow scene");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera(1.5);
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.707, 0.707],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 3.2,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.12,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    // 1. Preview 档位关闭阴影（分辨率 0），阴影区与受光区亮度应基本一致。
    input.quality_tier = RenderQualityTier::Preview;
    input.shadows_enabled = true;
    let preview_img = renderer.render_rgba8(&input).expect("render preview");
    assert_eq!(renderer.renderer().shadow_map_resolution(), 0);
    let prev_shadow_px = pixel_at(&preview_img, 64, 32, 34);
    let prev_lit_px = pixel_at(&preview_img, 64, 52, 34);
    assert!(
        (luma(prev_lit_px) - luma(prev_shadow_px)).abs() < 5.0,
        "Preview tier must disable shadows: shadow={prev_shadow_px:?} lit={prev_lit_px:?}"
    );

    // 2. Studio 档位启用 1024x1024 PCF 阴影，中心阴影区应显著暗于受光区。
    input.quality_tier = RenderQualityTier::Studio;
    let studio_img = renderer.render_rgba8(&input).expect("render studio");
    assert_eq!(renderer.renderer().shadow_map_resolution(), 1024);
    let studio_shadow_px = pixel_at(&studio_img, 64, 32, 34);
    let studio_lit_px = pixel_at(&studio_img, 64, 52, 34);
    assert!(
        luma(studio_lit_px) > luma(studio_shadow_px) + 45.0,
        "Studio shadow map must darken occluded region: shadow={studio_shadow_px:?} lit={studio_lit_px:?}"
    );

    // 3. Ultra 档位启用 2048x2048 PCF 阴影。
    input.quality_tier = RenderQualityTier::Ultra;
    let ultra_img = renderer.render_rgba8(&input).expect("render ultra");
    assert_eq!(renderer.renderer().shadow_map_resolution(), 2048);
    let ultra_shadow_px = pixel_at(&ultra_img, 64, 32, 34);
    let ultra_lit_px = pixel_at(&ultra_img, 64, 52, 34);
    assert!(
        luma(ultra_lit_px) > luma(ultra_shadow_px) + 45.0,
        "Ultra shadow map must darken occluded region: shadow={ultra_shadow_px:?} lit={ultra_lit_px:?}"
    );

    // 4. 显式关闭 shadows_enabled 时即使 Ultra 档位也不启用阴影。
    input.shadows_enabled = false;
    let off_img = renderer.render_rgba8(&input).expect("render shadows off");
    assert_eq!(renderer.renderer().shadow_map_resolution(), 0);
    let off_shadow_px = pixel_at(&off_img, 64, 32, 34);
    let off_lit_px = pixel_at(&off_img, 64, 52, 34);
    assert!(
        (luma(off_lit_px) - luma(off_shadow_px)).abs() < 5.0,
        "shadows_enabled=false must disable shadows: shadow={off_shadow_px:?} lit={off_lit_px:?}"
    );
}

#[test]
fn all_eleven_debug_modes_and_matcap_produce_distinct_valid_outputs() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");

    // 构造前后两层部分重叠的彩色四边形（前层略微倾斜以便 Faceted/Normals/Depth/Overdraw 均有清晰信号）。
    let (mut verts, mut indices) = quad_verts(
        -0.85,
        -0.85,
        0.85,
        0.85,
        -0.6,
        [0.0, 0.0, 1.0],
        [0.2, 0.85, 0.3],
    );
    let front_verts = vec![
        PbrVertex::new([-0.45, -0.45, 0.3], [0.25, 0.0, 0.968])
            .with_tangent([0.968, 0.0, -0.25, 1.0])
            .with_uv0([0.0, 1.0])
            .with_color([0.95, 0.15, 0.15]),
        PbrVertex::new([0.45, -0.45, 0.6], [0.25, 0.0, 0.968])
            .with_tangent([0.968, 0.0, -0.25, 1.0])
            .with_uv0([1.0, 1.0])
            .with_color([0.95, 0.15, 0.15]),
        PbrVertex::new([0.45, 0.45, 0.6], [0.25, 0.0, 0.968])
            .with_tangent([0.968, 0.0, -0.25, 1.0])
            .with_uv0([1.0, 0.0])
            .with_color([0.95, 0.15, 0.15]),
        PbrVertex::new([-0.45, 0.45, 0.3], [0.25, 0.0, 0.968])
            .with_tangent([0.968, 0.0, -0.25, 1.0])
            .with_uv0([0.0, 0.0])
            .with_color([0.95, 0.15, 0.15]),
    ];
    let base = verts.len() as u32;
    verts.extend(front_verts);
    indices.extend([0, 1, 2, 0, 2, 3].into_iter().map(|i| i + base));

    let mat = PbrMaterial::default()
        .with_base_color([0.8, 0.8, 0.8, 1.0])
        .with_roughness(0.5);
    renderer
        .upload_mesh(MeshData::new(
            verts,
            indices,
            vec![Submesh::new(0, 12, 0)],
            vec![mat],
        ))
        .expect("upload debug scene");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera(1.0);
    input.camera.near = 0.5;
    input.camera.far = 6.0;
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.quality_tier = RenderQualityTier::Preview;

    let mut renders: Vec<(DebugShadingMode, Vec<u8>)> = Vec::new();
    for mode in DebugShadingMode::ALL {
        input.debug_mode = mode;
        let img = renderer
            .render_rgba8(&input)
            .unwrap_or_else(|e| panic!("debug mode {mode:?} failed: {e}"));
        let non_black = img
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 5 || px[1] > 5 || px[2] > 5)
            .count();
        assert!(
            non_black > 0,
            "debug mode {mode:?} must produce visible non-black pixels"
        );
        renders.push((mode, img));
    }

    let solid_img = &renders[0].1;
    for (mode, img) in renders.iter().skip(1) {
        let diff = mean_abs_diff(solid_img, img);
        assert!(
            diff > 1.0,
            "debug mode {mode:?} must differ from SolidLit baseline (diff={diff})"
        );
    }

    // 定向校验关键模式语义。
    let by_mode = |target: DebugShadingMode| -> &[u8] {
        &renders
            .iter()
            .find(|(m, _)| *m == target)
            .expect("mode present")
            .1
    };

    // Normals: +Z 主导 -> 蓝通道最高。
    let n_px = pixel_at(by_mode(DebugShadingMode::Normals), 64, 12, 32);
    assert!(
        n_px[2] > n_px[0] + 30 && n_px[2] > n_px[1] + 30,
        "Normals={n_px:?}"
    );

    // VertexColor: 前层中心偏红，外围后层偏绿。
    let vc_center = pixel_at(by_mode(DebugShadingMode::VertexColor), 64, 32, 32);
    let vc_outer = pixel_at(by_mode(DebugShadingMode::VertexColor), 64, 12, 32);
    assert!(
        vc_center[0] > vc_center[1] + 50,
        "VertexColor center={vc_center:?}"
    );
    assert!(
        vc_outer[1] > vc_outer[0] + 50,
        "VertexColor outer={vc_outer:?}"
    );

    // Depth: 近处前层中心必须亮于远处后层外围。
    let d_center = pixel_at(by_mode(DebugShadingMode::Depth), 64, 32, 32);
    let d_outer = pixel_at(by_mode(DebugShadingMode::Depth), 64, 12, 32);
    assert!(
        d_center[0] > d_outer[0] + 5,
        "Depth center={d_center:?} outer={d_outer:?}"
    );

    // Overdraw: 两层重叠中心必须显著亮于单层外围。
    let od_center = pixel_at(by_mode(DebugShadingMode::Overdraw), 64, 32, 32);
    let od_outer = pixel_at(by_mode(DebugShadingMode::Overdraw), 64, 12, 32);
    assert!(
        luma(od_center) > luma(od_outer) + 15.0,
        "Overdraw center={od_center:?} must exceed single-layer outer={od_outer:?}"
    );

    // MatCap 自定义纹理槽绑定校验（洋红色 1x1 MatCap）。
    let custom_matcap = TextureRgba8::new(1, 1, vec![255, 30, 220, 255]).expect("matcap");
    renderer
        .upload_texture(99, &custom_matcap)
        .expect("upload custom matcap");
    input.debug_mode = DebugShadingMode::MatCap;
    input.matcap_texture_id = Some(99);
    let custom_mc_img = renderer.render_rgba8(&input).expect("render custom matcap");
    let mc_px = pixel_at(&custom_mc_img, 64, 32, 32);
    assert!(
        mc_px[0] > 170 && mc_px[2] > 140 && mc_px[1] < 90,
        "custom MatCap texture must control output tint: {mc_px:?}"
    );
}

#[test]
fn dynamic_cull_mode_and_front_face_control_visibility() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");
    let (verts, indices) = quad_verts(-0.8, -0.8, 0.8, 0.8, 0.0, [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]);
    let mat = PbrMaterial::default()
        .with_emissive([1.0, 1.0, 1.0], 2.0)
        .with_double_sided(false);
    renderer
        .upload_mesh(MeshData::new(
            verts,
            indices,
            vec![Submesh::new(0, 6, 0)],
            vec![mat],
        ))
        .expect("upload single-sided quad");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera(1.0);
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.quality_tier = RenderQualityTier::Preview;

    let cases = [
        (CullMode::Back, FrontFace::CounterClockwise, true),
        (CullMode::Front, FrontFace::CounterClockwise, false),
        (CullMode::None, FrontFace::CounterClockwise, true),
        (CullMode::Back, FrontFace::Clockwise, false),
        (CullMode::Front, FrontFace::Clockwise, true),
    ];

    for (cull, front, expect_visible) in cases {
        input.cull_mode = cull;
        input.front_face = front;
        let img = renderer.render_rgba8(&input).expect("render cull case");
        let px = pixel_at(&img, 64, 32, 32);
        if expect_visible {
            assert!(
                px[0] > 180,
                "expected visible for ({cull:?}, {front:?}), got {px:?}"
            );
        } else {
            assert!(
                px[0] < 5,
                "expected culled for ({cull:?}, {front:?}), got {px:?}"
            );
        }
    }
}

#[test]
fn ground_grid_and_aabb_wireframe_render_with_depth_occlusion_and_up_axis() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");

    // 1. 验证 Y-Up 与 Z-Up 世界地面网格可见性。
    let mut input = RenderPassInput::new(64, 64);
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.quality_tier = RenderQualityTier::Preview;
    input.camera = CameraState {
        position: [0.0, 2.2, 3.6],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjection::default(),
    };

    input.show_ground_grid = false;
    let empty_img = renderer.render_rgba8(&input).expect("render empty");
    let empty_lit = empty_img
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 5 || px[1] > 5 || px[2] > 5)
        .count();
    assert_eq!(empty_lit, 0);

    input.show_ground_grid = true;
    input.up_axis = UpAxis::YUp;
    let yup_img = renderer.render_rgba8(&input).expect("render Y-Up grid");
    let yup_lit = yup_img
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
        .count();
    assert!(yup_lit > 40, "Y-Up ground grid must be visible: {yup_lit}");

    input.up_axis = UpAxis::ZUp;
    input.camera = CameraState {
        position: [0.0, -3.6, 2.2],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjection::default(),
    };
    let zup_img = renderer.render_rgba8(&input).expect("render Z-Up grid");
    let zup_lit = zup_img
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
        .count();
    assert!(zup_lit > 40, "Z-Up ground grid must be visible: {zup_lit}");

    // 2. 验证 AABB 框线叠加与主场景深度缓冲遮挡交互。
    let (verts, indices) = quad_verts(-0.5, -0.5, 0.5, 0.5, 1.0, [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]);
    let mat = PbrMaterial::default()
        .with_base_color([0.0, 0.0, 0.0, 1.0])
        .with_emissive([0.0, 0.0, 0.8], 1.5);
    let mut mesh = MeshData::new(verts, indices, vec![Submesh::new(0, 6, 0)], vec![mat]);
    mesh.bounds = Some(Aabb::new([-0.75, -0.75, 0.5], [0.75, 0.75, 1.2]));
    renderer.upload_mesh(mesh).expect("upload occluder mesh");

    let mut occ_input = RenderPassInput::new(64, 64);
    occ_input.camera = ortho_camera(1.2);
    occ_input.clear_color = [0.0, 0.0, 0.0, 1.0];
    occ_input.quality_tier = RenderQualityTier::Preview;
    occ_input.show_ground_grid = true;
    occ_input.show_aabb_bounds = true;
    occ_input.up_axis = UpAxis::ZUp;
    occ_input.ground_elevation = 0.0;

    let occ_img = renderer
        .render_rgba8(&occ_input)
        .expect("render occluded helpers");
    occ_input.show_ground_grid = false;
    let no_grid_img = renderer
        .render_rgba8(&occ_input)
        .expect("render mesh without ground grid");

    // 中心位于 z=1.0 的纯蓝不透明四边形必须完全遮挡其后方 z=0.0 的红/绿地面主轴线。
    let center_px = pixel_at(&occ_img, 64, 32, 32);
    let center_no_grid = pixel_at(&no_grid_img, 64, 32, 32);
    assert_eq!(
        center_px, center_no_grid,
        "opaque mesh at z=1.0 must depth-occlude ground grid at z=0.0"
    );
    assert!(
        center_px[2] > 180 && center_px[0] < 60 && center_px[1] < 60,
        "occluder center must stay blue: {center_px:?}"
    );

    // 外围应可见黄色 AABB 框线（R > 120, G > 100, B < 90）。
    let aabb_yellow_pixels = occ_img
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 120 && px[1] > 100 && px[2] < 90)
        .count();
    assert!(
        aabb_yellow_pixels >= 12,
        "AABB wireframe overlay must be visible around mesh bounds, got {aabb_yellow_pixels}"
    );
}

#[test]
fn material_and_wireframe_overrides_affect_pixels_and_clear_restores_native() {
    let mut renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer");
    let (verts, indices) = quad_verts(
        -0.95,
        -0.95,
        0.95,
        0.95,
        0.0,
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    );
    let native_mat = PbrMaterial::default()
        .with_base_color([0.8, 0.6, 0.35, 1.0])
        .with_metallic(0.0)
        .with_roughness(0.85);
    let mesh = MeshData::new(
        verts,
        indices,
        vec![Submesh::new(0, 6, 0)],
        vec![native_mat],
    );
    renderer
        .upload_mesh(mesh)
        .expect("upload override test quad");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera(1.0);
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.quality_tier = RenderQualityTier::Preview;
    input.shadows_enabled = false;
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 2.2,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.25,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    // 1. 粗糙度覆盖生效，且清除回 None 后像素与原生材质严格一致。
    let native_img = renderer.render_rgba8(&input).expect("render native");
    let native_px = pixel_at(&native_img, 64, 32, 32);

    input.roughness_override = Some(0.12);
    let smooth_ovr_img = renderer
        .render_rgba8(&input)
        .expect("render roughness override");
    let smooth_ovr_px = pixel_at(&smooth_ovr_img, 64, 32, 32);
    assert!(
        luma(smooth_ovr_px) > luma(native_px) + 15.0,
        "roughness_override=0.12 must brighten GGX peak: native={native_px:?} override={smooth_ovr_px:?}"
    );

    input.roughness_override = None;
    let restored_after_rough = renderer
        .render_rgba8(&input)
        .expect("render after clearing roughness override");
    assert_eq!(
        restored_after_rough, native_img,
        "clearing roughness_override must restore native material pixels"
    );

    // 2. 金属度覆盖生效，且清除回 None 后像素与原生材质严格一致。
    input.metallic_override = Some(1.0);
    let metal_ovr_img = renderer
        .render_rgba8(&input)
        .expect("render metallic override");
    assert!(
        mean_abs_diff(&metal_ovr_img, &native_img) > 4.0,
        "metallic_override=1.0 must visibly alter rendered pixels"
    );

    input.metallic_override = None;
    let restored_after_metal = renderer
        .render_rgba8(&input)
        .expect("render after clearing metallic override");
    assert_eq!(
        restored_after_metal, native_img,
        "clearing metallic_override must restore native material pixels"
    );

    // 3. 线框颜色与不透明度覆盖在 Wireframe 模式下真实改变输出像素。
    input.debug_mode = DebugShadingMode::Wireframe;
    input.wireframe_color = [1.0, 0.1, 0.1, 1.0];
    input.wireframe_opacity = 1.0;
    let wire_red_opaque = renderer
        .render_rgba8(&input)
        .expect("render opaque red wireframe");

    input.wireframe_color = [0.1, 0.9, 0.2, 1.0];
    let wire_green_opaque = renderer
        .render_rgba8(&input)
        .expect("render opaque green wireframe");
    assert!(
        mean_abs_diff(&wire_red_opaque, &wire_green_opaque) > 0.25,
        "changing wireframe_color must alter wireframe output pixels"
    );

    input.wireframe_opacity = 0.25;
    let wire_green_translucent = renderer
        .render_rgba8(&input)
        .expect("render translucent green wireframe");
    assert!(
        mean_abs_diff(&wire_green_opaque, &wire_green_translucent) > 0.15,
        "changing wireframe_opacity must alter alpha-blended wireframe output pixels"
    );
}

#[test]
fn helper_lines_and_msaa_pipelines_are_cached_across_steady_frames() {
    let mut renderer = HeadlessRenderer::new().expect("headless renderer");

    let (verts, indices) = quad_verts(-0.8, -0.8, 0.8, 0.8, 0.0, [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]);
    let mat = PbrMaterial::default().with_base_color([0.75, 0.65, 0.55, 1.0]);
    let mesh = MeshData::new(verts, indices, vec![Submesh::new(0, 6, 0)], vec![mat]);
    renderer.upload_mesh(mesh).expect("upload mesh");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = ortho_camera(1.5);
    input.show_ground_grid = true;
    input.show_aabb_bounds = true;
    input.up_axis = UpAxis::YUp;
    input.ground_elevation = -1.0;
    input.requested_msaa = 1;

    // 首帧渲染：触发一次辅助线框上传并缓存 1x MSAA 管线集。
    let frame1 = renderer.render_rgba8(&input).expect("render frame 1");
    assert_eq!(renderer.renderer().helper_lines_upload_count(), 1);
    assert_eq!(renderer.renderer().cached_pbr_pipeline_set_count(), 1);

    // 稳态重复渲染（仅相机移动，辅助线框配置与包围盒未变）：不重复上传 line_vbo。
    input.camera.position = [0.25, 0.15, 3.5];
    let _frame2 = renderer.render_rgba8(&input).expect("render frame 2");
    assert_eq!(
        renderer.renderer().helper_lines_upload_count(),
        1,
        "steady-state frames must reuse cached helper line VBO without re-uploading"
    );

    // 修改地面网格高程：缓存失效并触发一次新的辅助线框上传。
    input.ground_elevation = -0.5;
    let _frame3 = renderer.render_rgba8(&input).expect("render frame 3");
    assert_eq!(renderer.renderer().helper_lines_upload_count(), 2);

    // 在 4x 与 1x MSAA 之间往返切换：管线集合缓存上限 <= 2 且像素输出保持一致。
    input.requested_msaa = 4;
    let _frame4 = renderer.render_rgba8(&input).expect("render 4x");
    let cached_after_4x = renderer.renderer().cached_pbr_pipeline_set_count();
    assert!((1..=2).contains(&cached_after_4x));

    input.requested_msaa = 1;
    input.camera.position = [0.0, 0.0, 3.5];
    input.ground_elevation = -1.0;
    let frame_restored = renderer.render_rgba8(&input).expect("render 1x restored");
    assert_eq!(
        renderer.renderer().cached_pbr_pipeline_set_count(),
        cached_after_4x,
        "switching back to cached MSAA sample count must not allocate new pipeline sets"
    );
    assert_eq!(frame_restored, frame1);
}
