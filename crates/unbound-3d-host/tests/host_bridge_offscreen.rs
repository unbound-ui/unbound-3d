//! `unbound-3d-host` L3 Lavapipe 离屏宿主桥接与 `DeviceLost` 恢复集成测试（#6）。
//!
//! 覆盖验收项：
//! 1. `on_attach` / `on_detach` 生命周期、`vram_bytes() > 0` 上传后增长、销毁后归零；
//! 2. `pre_render` + `record_pass`（`HostManaged` + `SrgbEncodedUnorm8`）真实像素回读；
//! 3. `OrbitCamera` 单一事实源相机/上轴同步；
//! 4. `OffscreenTestHarness::simulate_device_lost_recovery()` 触发设备丢失恢复后，
//!    由工厂重建 Pass 并从 CPU 影子状态完整重放网格、纹理与最新动画顶点，像素输出一致；
//! 5. 3 档阴影与调试着色模式切换产生可区分像素与阴影分辨率。

use std::f32::consts::PI;

use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, DebugShadingMode, FrameVertexUpdate, FrontFace,
    LightingConfig, MeshData, OrbitCamera, PbrMaterial, PbrVertex, RenderQualityTier, Submesh,
    TextureSlot, UpAxis, generate_tangents,
};
use unbound_3d_core::{Mat4, Vec3};
use unbound_3d_host::{MeshId, SceneInstance, Viewport3DHostController};
use unbound_3d_render::TextureRgba8;
use unbound_app::testing::{OffscreenInitError, OffscreenTestHarness};
use unbound_gpu::{Camera, PassLayer, SceneUpload, ViewportId, ViewportRenderPassDesc};
use unbound_ui::canvas::UiCanvas;
use unbound_ui::desktop::{
    AppConfig, AppContext, FacadeAppAdapter, UnboundApp, ViewportPassRegistrar,
};

struct HostBridgeTestApp {
    controller: Viewport3DHostController,
}

impl UnboundApp for HostBridgeTestApp {
    fn title(&self) -> &str {
        "Unbound 3D Host Bridge Test"
    }

    fn draw(&mut self, _ctx: &AppContext, _canvas: &mut UiCanvas<'_>) {}

    fn register_viewport_pass_factory(&mut self, registrar: &mut ViewportPassRegistrar) {
        self.controller.register_with_registrar(registrar);
    }
}

fn empty_scene(generation: u64) -> SceneUpload<'static> {
    SceneUpload {
        primitives: &[],
        transforms: &[],
        clips: &[],
        payloads: &[],
        generation,
        camera: Camera::ui((160.0, 120.0), 1.0),
        key_prefix: (PassLayer::Ui as u64) << 56,
        dirty_ranges: &[],
        aux_changed: false,
        backdrops: &[],
        canvas_camera: None,
        canvas_primitive_count: 0,
    }
}

fn build_uv_sphere(radius: f32, stacks: u32, slices: u32, tex_id: Option<u32>) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=stacks {
        let v = (i as f32) / (stacks as f32);
        let phi = v * PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for j in 0..=slices {
            let u = (j as f32) / (slices as f32);
            let theta = u * 2.0 * PI;
            let nx = sin_phi * theta.cos();
            let ny = cos_phi;
            let nz = sin_phi * theta.sin();
            vertices.push(
                PbrVertex::new([nx * radius, ny * radius, nz * radius], [nx, ny, nz])
                    .with_uv0([u, v])
                    .with_color([0.95, 0.72, 0.38]),
            );
        }
    }

    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + (j + 1);
            let d = i * stride + (j + 1);
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }
    generate_tangents(&mut vertices, &indices);

    let mut mat = PbrMaterial::default()
        .with_base_color([0.92, 0.65, 0.35, 1.0])
        .with_metallic(0.25)
        .with_roughness(0.35);
    if let Some(id) = tex_id {
        mat = mat.with_base_color_texture(TextureSlot::srgb(id));
    }

    let submeshes = vec![Submesh::new(0, indices.len() as u32, 0)];
    MeshData::new(vertices, indices, submeshes, vec![mat])
}

fn build_checker_rgba8(size: u32) -> TextureRgba8 {
    let mut pixels = vec![0_u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let dark = ((x / 4) + (y / 4)) % 2 == 0;
            if dark {
                pixels[idx..idx + 4].copy_from_slice(&[48, 120, 220, 255]);
            } else {
                pixels[idx..idx + 4].copy_from_slice(&[240, 210, 95, 255]);
            }
        }
    }
    TextureRgba8::new(size, size, pixels).expect("valid checker texture")
}

fn count_non_dark_pixels(rgba8: &[u8]) -> usize {
    rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 28 || px[1] > 28 || px[2] > 28)
        .count()
}

fn mean_abs_pixel_diff(a: &[u8], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len());
    let total: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    (total as f32) / (a.len().max(1) as f32)
}

#[test]
fn host_bridge_attaches_renders_pbr_pixels_and_reports_vram() {
    let id = ViewportId::new(101);
    let controller = Viewport3DHostController::new(id).with_debug_label("test-pbr-viewport");
    controller.set_clear_color([0.01, 0.01, 0.02, 1.0]);
    controller.set_quality_tier(RenderQualityTier::Studio);
    controller.set_shadows_enabled(true);
    controller.set_orbit_camera(&OrbitCamera {
        orbit_yaw: 0.0,
        orbit_pitch: 0.2,
        distance: 3.0,
        ..OrbitCamera::default()
    });

    let app = HostBridgeTestApp {
        controller: controller.clone(),
    };
    let mut adapter = FacadeAppAdapter::new(AppConfig::default(), app);
    let factories = adapter.collect_viewport_pass_factories();
    assert_eq!(factories.len(), 1);

    let mut harness = match OffscreenTestHarness::try_new(adapter, 160, 120) {
        Ok(h) => h,
        Err(OffscreenInitError::NoVulkanDevice(_)) => return,
        Err(err) => panic!("unexpected offscreen init error: {err}"),
    };
    harness
        .register_boxed_viewport_pass_factories(factories)
        .expect("register host pass factory");

    let diag_after_attach = controller.diagnostics();
    assert_eq!(diag_after_attach.attach_count, 1);
    assert!(
        diag_after_attach.last_vram_bytes > 0,
        "expected positive VRAM usage right after on_attach"
    );

    // 上传网格与贴图后再次渲染，验证显存增长与真实 PBR 像素回读。
    let tex = build_checker_rgba8(32);
    controller.upload_texture(1, tex);
    controller.set_mesh(build_uv_sphere(1.0, 16, 24, Some(1)));
    controller.set_debug_mode(DebugShadingMode::SolidLit);
    controller.set_ground_grid(true, UpAxis::YUp, -1.0);
    controller.set_aabb_bounds(true);
    controller.set_camera(Some(CameraState {
        position: [0.0, 0.6, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }));

    let rgba8 = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        let desc = ViewportRenderPassDesc::new(id);
        renderer
            .sync_viewport_target(id, desc, Some((128, 96)))
            .expect("sync viewport target");
        renderer.render(&empty_scene(1)).expect("render frame 1");
        renderer
            .readback_viewport_rgba8(id)
            .expect("readback frame 1")
            .rgba8
    };

    let lit_pixels = count_non_dark_pixels(&rgba8);
    assert!(
        lit_pixels > 400,
        "expected substantial lit PBR sphere pixels, got only {lit_pixels}"
    );

    let diag_after_render = controller.diagnostics();
    assert_eq!(diag_after_render.rendered_frames, 1);
    assert_eq!(diag_after_render.last_shadow_resolution, 1024);
    assert!(
        diag_after_render.last_vram_bytes > diag_after_attach.last_vram_bytes,
        "expected VRAM to grow after uploading mesh, texture, HDR targets, and shadow map"
    );

    // 销毁 harness 触发确定性 on_detach 并清零 VRAM。
    drop(harness);
    let diag_after_drop = controller.diagnostics();
    assert_eq!(diag_after_drop.detach_count, 1);
    assert_eq!(diag_after_drop.last_vram_bytes, 0);
}

#[test]
fn host_bridge_device_lost_recovery_replays_shadow_scene_and_animated_vertices() {
    let id = ViewportId::new(102);
    let controller = Viewport3DHostController::new(id);
    controller.set_clear_color([0.01, 0.02, 0.03, 1.0]);
    controller.set_quality_tier(RenderQualityTier::Studio);
    controller.set_lighting(LightingConfig::default());
    controller.set_camera(Some(CameraState {
        position: [0.0, 0.4, 3.2],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }));

    let mesh = build_uv_sphere(0.9, 12, 18, Some(7));
    let deformed_positions: Vec<[f32; 3]> = mesh
        .vertices
        .iter()
        .map(|v| {
            [
                v.position[0] * 1.15,
                v.position[1] * 0.85,
                v.position[2] * 1.1,
            ]
        })
        .collect();
    controller.upload_texture(7, build_checker_rgba8(16));
    controller.set_mesh(mesh);
    controller.update_frame_vertices(FrameVertexUpdate::new(deformed_positions));

    let app = HostBridgeTestApp {
        controller: controller.clone(),
    };
    let mut adapter = FacadeAppAdapter::new(AppConfig::default(), app);
    let factories = adapter.collect_viewport_pass_factories();

    let mut harness = match OffscreenTestHarness::try_new(adapter, 160, 120) {
        Ok(h) => h,
        Err(OffscreenInitError::NoVulkanDevice(_)) => return,
        Err(err) => panic!("unexpected offscreen init error: {err}"),
    };
    harness
        .register_boxed_viewport_pass_factories(factories)
        .expect("register factories");

    let before_rgba = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(id, ViewportRenderPassDesc::new(id), Some((96, 72)))
            .expect("sync before recovery");
        renderer.render(&empty_scene(1)).expect("render before");
        renderer
            .readback_viewport_rgba8(id)
            .expect("readback before")
            .rgba8
    };
    assert!(count_non_dark_pixels(&before_rgba) > 250);

    // 触发 DeviceLost 恢复：必须先 detach 旧资源，再重放工厂 attach 并重建全部影子场景。
    harness
        .simulate_device_lost_recovery()
        .expect("simulate DeviceLost recovery");

    let diag_mid = controller.diagnostics();
    assert_eq!(diag_mid.detach_count, 1);
    assert_eq!(diag_mid.attach_count, 2);
    assert!(diag_mid.last_vram_bytes > 0);

    let after_rgba = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(id, ViewportRenderPassDesc::new(id), Some((96, 72)))
            .expect("sync after recovery");
        renderer.render(&empty_scene(2)).expect("render after");
        renderer
            .readback_viewport_rgba8(id)
            .expect("readback after")
            .rgba8
    };

    let diff = mean_abs_pixel_diff(&before_rgba, &after_rgba);
    assert!(
        diff < 2.0,
        "post-DeviceLost frame must match pre-recovery shadow scene + animated vertices, mean diff={diff}"
    );
}

#[test]
fn host_bridge_debug_modes_and_shadow_tiers_render_distinct_outputs() {
    let id = ViewportId::new(103);
    let controller = Viewport3DHostController::new(id);
    controller.set_camera(Some(CameraState {
        position: [0.0, 0.3, 2.8],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }));
    controller.set_mesh(build_uv_sphere(1.0, 12, 18, None));
    controller.set_ground_grid(true, UpAxis::YUp, -1.0);
    controller.set_aabb_bounds(true);
    controller.set_cull_mode(CullMode::Back);
    controller.set_front_face(FrontFace::CounterClockwise);

    let app = HostBridgeTestApp {
        controller: controller.clone(),
    };
    let mut adapter = FacadeAppAdapter::new(AppConfig::default(), app);
    let factories = adapter.collect_viewport_pass_factories();

    let mut harness = match OffscreenTestHarness::try_new(adapter, 128, 96) {
        Ok(h) => h,
        Err(OffscreenInitError::NoVulkanDevice(_)) => return,
        Err(err) => panic!("unexpected offscreen init error: {err}"),
    };
    harness
        .register_boxed_viewport_pass_factories(factories)
        .expect("register factories");

    // Frame 1: Preview 档位（阴影关闭 -> 0） + SolidLit。
    controller.set_quality_tier(RenderQualityTier::Preview);
    controller.set_debug_mode(DebugShadingMode::SolidLit);
    let solid_rgba = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(id, ViewportRenderPassDesc::new(id), Some((96, 72)))
            .expect("sync");
        renderer.render(&empty_scene(1)).expect("render solid");
        renderer
            .readback_viewport_rgba8(id)
            .expect("readback")
            .rgba8
    };
    assert_eq!(controller.diagnostics().last_shadow_resolution, 0);

    // Frame 2: Studio 档位（阴影 1024） + Normals 调试着色模式。
    controller.set_quality_tier(RenderQualityTier::Studio);
    controller.set_debug_mode(DebugShadingMode::Normals);
    let normals_rgba = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer.render(&empty_scene(2)).expect("render normals");
        renderer
            .readback_viewport_rgba8(id)
            .expect("readback")
            .rgba8
    };
    assert_eq!(controller.diagnostics().last_shadow_resolution, 1024);

    let mode_diff = mean_abs_pixel_diff(&solid_rgba, &normals_rgba);
    assert!(
        mode_diff > 5.0,
        "Normals mode must produce visually distinct pixels from SolidLit, mean diff={mode_diff}"
    );
}

#[test]
fn host_bridge_single_source_render_scale_avoids_double_downsampling() {
    let id = ViewportId::new(104);
    let controller = Viewport3DHostController::new(id);
    controller.set_clear_color([0.01, 0.01, 0.02, 1.0]);
    controller.set_quality_tier(RenderQualityTier::Studio);
    controller.set_camera(Some(CameraState {
        position: [0.0, 0.3, 2.8],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }));
    controller.set_mesh(build_uv_sphere(1.0, 12, 18, None));

    let app = HostBridgeTestApp {
        controller: controller.clone(),
    };
    let mut adapter = FacadeAppAdapter::new(AppConfig::default(), app);
    let factories = adapter.collect_viewport_pass_factories();

    let mut harness = match OffscreenTestHarness::try_new(adapter, 160, 120) {
        Ok(h) => h,
        Err(OffscreenInitError::NoVulkanDevice(_)) => return,
        Err(err) => panic!("unexpected offscreen init error: {err}"),
    };
    harness
        .register_boxed_viewport_pass_factories(factories)
        .expect("register factories");

    // 1. 未设置显式覆盖时默认使用 1.0，即使宿主描述符携带 0.5 也不回退读取。
    controller.set_render_scale(None);
    {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        let mut desc = ViewportRenderPassDesc::new(id);
        desc.render_scale = 0.5;
        renderer
            .sync_viewport_target(id, desc, Some((128, 96)))
            .expect("sync native extent with 0.5 desc");
        renderer
            .render(&empty_scene(1))
            .expect("render default 1.0");
        let rgba8 = renderer
            .readback_viewport_rgba8(id)
            .expect("readback default 1.0")
            .rgba8;
        assert!(count_non_dark_pixels(&rgba8) > 250);
    }
    assert_eq!(
        controller.diagnostics().last_hdr_extent,
        Some((128, 96)),
        "host bridge without explicit override must default to 1.0 instead of reading host desc.render_scale"
    );

    // 2. 宿主 1.0x 原生尺寸传入 + render_scale = 0.75：内部 HDR 仅单次缩放到 96x72。
    controller.set_render_scale(Some(0.75));
    {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(id, ViewportRenderPassDesc::new(id), Some((128, 96)))
            .expect("sync 1.0x native extent for 0.75");
        renderer.render(&empty_scene(2)).expect("render 0.75");
        let rgba8 = renderer
            .readback_viewport_rgba8(id)
            .expect("readback 0.75")
            .rgba8;
        assert!(count_non_dark_pixels(&rgba8) > 250);
    }
    assert_eq!(
        controller.diagnostics().last_hdr_extent,
        Some((96, 72)),
        "internal HDR extent must scale once by 0.75 without double downsampling"
    );

    // 3. 宿主 1.0x 原生尺寸传入 + render_scale = 0.5：内部 HDR 仅单次缩放到 64x48（绝非 32x24）。
    controller.set_render_scale(Some(0.5));
    {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(id, ViewportRenderPassDesc::new(id), Some((128, 96)))
            .expect("sync 1.0x native extent for 0.5");
        renderer.render(&empty_scene(3)).expect("render 0.5");
        let rgba8 = renderer
            .readback_viewport_rgba8(id)
            .expect("readback 0.5")
            .rgba8;
        assert!(count_non_dark_pixels(&rgba8) > 250);
    }
    assert_eq!(
        controller.diagnostics().last_hdr_extent,
        Some((64, 48)),
        "internal HDR extent must scale once by 0.5 without double downsampling"
    );
}

#[test]
fn host_bridge_syncs_material_and_wireframe_overrides_and_clear() {
    let id = ViewportId::new(105);
    let controller = Viewport3DHostController::new(id);
    controller.set_clear_color([0.0, 0.0, 0.0, 1.0]);
    controller.set_quality_tier(RenderQualityTier::Studio);
    controller.set_shadows_enabled(false);
    controller.set_mesh(build_uv_sphere(1.0, 16, 24, None));
    controller.set_debug_mode(DebugShadingMode::SolidLit);
    controller.set_camera(Some(CameraState {
        position: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }));

    let app = HostBridgeTestApp {
        controller: controller.clone(),
    };
    let mut adapter = FacadeAppAdapter::new(AppConfig::default(), app);
    let factories = adapter.collect_viewport_pass_factories();

    let mut harness = match OffscreenTestHarness::try_new(adapter, 160, 120) {
        Ok(h) => h,
        Err(OffscreenInitError::NoVulkanDevice(_)) => return,
        Err(err) => panic!("unexpected offscreen init error: {err}"),
    };
    harness
        .register_boxed_viewport_pass_factories(factories)
        .expect("register host pass factory");

    let mut render_frame = |generation: u64| {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(id, ViewportRenderPassDesc::new(id), Some((128, 96)))
            .expect("sync viewport target");
        renderer
            .render(&empty_scene(generation))
            .expect("render host frame");
        renderer
            .readback_viewport_rgba8(id)
            .expect("readback host frame")
            .rgba8
    };

    // 1. 原生材质基线。
    let native_img = render_frame(1);

    // 2. 粗糙度覆盖与清除回退。
    controller.set_roughness_override(Some(0.95));
    let rough_img = render_frame(2);
    assert!(
        mean_abs_pixel_diff(&native_img, &rough_img) > 0.5,
        "roughness override must visibly change host-rendered pixels"
    );
    controller.set_roughness_override(None);
    let cleared_rough_img = render_frame(3);
    assert_eq!(
        cleared_rough_img, native_img,
        "clearing roughness override must restore native pixels"
    );

    // 3. 金属度覆盖与清除回退。
    controller.set_metallic_override(Some(1.0));
    let metal_img = render_frame(4);
    assert!(
        mean_abs_pixel_diff(&native_img, &metal_img) > 0.5,
        "metallic override must visibly change host-rendered pixels"
    );
    controller.set_metallic_override(None);
    let cleared_metal_img = render_frame(5);
    assert_eq!(
        cleared_metal_img, native_img,
        "clearing metallic override must restore native pixels"
    );

    // 4. 线框颜色与不透明度同步。
    controller.set_debug_mode(DebugShadingMode::Wireframe);
    controller.set_wireframe_color([1.0, 0.15, 0.1, 1.0]);
    controller.set_wireframe_opacity(1.0);
    let wire_red = render_frame(6);

    controller.set_wireframe_color([0.1, 0.9, 0.25, 1.0]);
    let wire_green = render_frame(7);
    assert!(
        mean_abs_pixel_diff(&wire_red, &wire_green) > 0.25,
        "wireframe color change must visibly change host-rendered pixels"
    );

    controller.set_wireframe_opacity(0.25);
    let wire_green_dim = render_frame(8);
    assert!(
        mean_abs_pixel_diff(&wire_green, &wire_green_dim) > 0.15,
        "wireframe opacity change must visibly change host-rendered pixels"
    );
}

#[test]
fn host_bridge_exports_serializable_render_diagnostics_snapshot() {
    let id = ViewportId::new(149);
    let controller = Viewport3DHostController::new(id);
    controller.set_mesh(build_uv_sphere(0.8, 8, 12, None));
    controller.set_quality_tier(RenderQualityTier::Studio);
    controller.set_shadows_enabled(true);
    controller.set_requested_msaa(Some(1));
    controller.set_orbit_camera(&OrbitCamera::default());

    let app = HostBridgeTestApp {
        controller: controller.clone(),
    };
    let mut adapter = FacadeAppAdapter::new(AppConfig::default(), app);
    let factories = adapter.collect_viewport_pass_factories();

    let mut harness = match OffscreenTestHarness::try_new(adapter, 160, 120) {
        Ok(h) => h,
        Err(OffscreenInitError::NoVulkanDevice(_)) => return,
        Err(err) => panic!("unexpected offscreen init error: {err}"),
    };
    harness
        .register_boxed_viewport_pass_factories(factories)
        .expect("register host pass factory");

    {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(id, ViewportRenderPassDesc::new(id), Some((64, 64)))
            .expect("sync viewport target");
        renderer.render(&empty_scene(1)).expect("render host frame");
    }

    let snap = controller.render_diagnostics();
    assert_eq!(snap.executed_pass_count, 3);
    assert_eq!(snap.culled_pass_count, 0);
    assert!(snap.shadow_resolution >= 1024);
    assert_eq!(snap.hdr_extent, Some((64, 64)));
    assert_eq!(snap.target_extent, Some((64, 64)));
    assert!(snap.draw_calls >= 3);
    assert!(snap.triangles >= 3);
    assert!(snap.vram_bytes > 0);
    assert_eq!(snap.culling.total_instances, 1);

    let json = serde_json::to_string(&snap).expect("host render diagnostics must serialize");
    let decoded: unbound_3d_host::RenderDiagnosticsSnapshot =
        serde_json::from_str(&json).expect("host render diagnostics must deserialize");
    assert_eq!(decoded, snap);
}

#[test]
fn host_bridge_renders_multi_mesh_instancing_and_reports_culling_diagnostics() {
    let id = ViewportId::new(150);
    let controller = Viewport3DHostController::new(id);
    controller.set_clear_color([0.01, 0.01, 0.02, 1.0]);
    controller.set_quality_tier(RenderQualityTier::Studio);
    controller.set_shadows_enabled(true);
    controller.set_requested_msaa(Some(1));
    controller.set_camera(Some(CameraState {
        position: [0.0, 0.4, 4.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }));

    let mesh_a = MeshId::new(10);
    let mesh_b = MeshId::new(20);
    controller.set_pool_mesh(mesh_a, build_uv_sphere(0.45, 8, 12, None));
    controller.set_pool_mesh(mesh_b, build_uv_sphere(0.35, 8, 12, None));

    let mut instances = Vec::new();
    // 2 个视锥内可见实例（分属 2 个不同网格）+ 6 个远端视锥外实例。
    instances.push(
        SceneInstance::new(1, mesh_a, Mat4::from_translation(Vec3::new(-0.7, 0.0, 0.0)))
            .with_color_tint([1.0, 0.3, 0.2, 1.0]),
    );
    instances.push(
        SceneInstance::new(2, mesh_b, Mat4::from_translation(Vec3::new(0.7, 0.0, 0.0)))
            .with_color_tint([0.2, 0.9, 0.4, 1.0]),
    );
    for i in 0..6_u32 {
        instances.push(SceneInstance::new(
            10 + i,
            mesh_a,
            Mat4::from_translation(Vec3::new(120.0 + (i as f32) * 5.0, 40.0, 0.0)),
        ));
    }
    controller.set_instances(instances);

    let app = HostBridgeTestApp {
        controller: controller.clone(),
    };
    let mut adapter = FacadeAppAdapter::new(AppConfig::default(), app);
    let factories = adapter.collect_viewport_pass_factories();

    let mut harness = match OffscreenTestHarness::try_new(adapter, 160, 120) {
        Ok(h) => h,
        Err(OffscreenInitError::NoVulkanDevice(_)) => return,
        Err(err) => panic!("unexpected offscreen init error: {err}"),
    };
    harness
        .register_boxed_viewport_pass_factories(factories)
        .expect("register host pass factory");

    let rgba8 = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(id, ViewportRenderPassDesc::new(id), Some((96, 72)))
            .expect("sync viewport target");
        renderer
            .render(&empty_scene(1))
            .expect("render instanced host frame");
        renderer
            .readback_viewport_rgba8(id)
            .expect("readback instanced host frame")
            .rgba8
    };

    assert!(
        count_non_dark_pixels(&rgba8) > 120,
        "multi-mesh instanced scene in host bridge must render visible spheres"
    );

    let snap = controller.render_diagnostics();
    assert_eq!(snap.culling.total_instances, 8);
    assert_eq!(snap.culling.visible_instances, 2);
    assert_eq!(snap.culling.main_view_culled_instances, 6);
    assert_eq!(snap.culling.shadow_view_culled_instances, 6);
    assert_eq!(snap.culling.total_batches, 2);
}

struct MultiViewportHostApp {
    controllers: Vec<Viewport3DHostController>,
}

impl UnboundApp for MultiViewportHostApp {
    fn title(&self) -> &str {
        "Unbound 3D Multi-Viewport Shared Asset Test"
    }

    fn draw(&mut self, _ctx: &AppContext, _canvas: &mut UiCanvas<'_>) {}

    fn register_viewport_pass_factory(&mut self, registrar: &mut ViewportPassRegistrar) {
        for controller in &self.controllers {
            controller.register_with_registrar(registrar);
        }
    }
}

#[test]
fn host_bridge_multi_viewport_shares_global_gpu_assets_and_isolates_strategies() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use unbound_3d_host::{
        DEFAULT_PBR_STRATEGY_NAME, MaterialHandle, OutputColorContract, RenderStrategy,
        SharedHostAssetPool, StrategyFrameInput, StrategyFramePlan,
    };
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        ColorAttachmentDesc, LoadOp, PassDesc, PassKind, PassResourceAccess, PassResourceBinding,
        RenderResult, StoreOp,
    };

    struct CustomColorStrategy {
        name: &'static str,
        linear_rgba: [f32; 4],
        detach_counter: Arc<AtomicU64>,
        resize_counter: Arc<AtomicU64>,
    }

    impl RenderStrategy for CustomColorStrategy {
        fn name(&self) -> &str {
            self.name
        }

        fn on_resize(&mut self, _width: u32, _height: u32) {
            self.resize_counter.fetch_add(1, Ordering::Relaxed);
        }

        fn on_detach(&mut self) {
            self.detach_counter.fetch_add(1, Ordering::Relaxed);
        }

        fn build_frame_plan(
            &mut self,
            input: &StrategyFrameInput,
        ) -> RenderResult<StrategyFramePlan> {
            let output_desc = CanvasDesc {
                name: input.output_canvas_name.clone(),
                format: input.output_format,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            };
            let mut plan = StrategyFramePlan::new(output_desc);
            let output_id = plan.output_canvas;
            let scratch_id = plan.add_canvas(CanvasDesc {
                name: "custom_gbuffer".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            });
            plan.add_pass(PassDesc {
                name: "custom_gbuffer_pass".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: scratch_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                }],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: scratch_id,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: false,
                capture_output: false,
                commands: Vec::new(),
            });
            plan.add_pass(PassDesc {
                name: "custom_composite".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: scratch_id,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: output_id,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: output_id,
                    load_op: LoadOp::Clear(self.linear_rgba),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: true,
                capture_output: true,
                commands: Vec::new(),
            });
            plan.validate()?;
            Ok(plan)
        }
    }

    let shared_pool = SharedHostAssetPool::new();
    let vp_pbr_id = ViewportId::new(201);
    let vp_custom_id = ViewportId::new(202);
    let vp_pbr = shared_pool
        .create_viewport_controller(vp_pbr_id)
        .with_debug_label("multi-vp-pbr");
    let vp_custom = Viewport3DHostController::with_shared_assets(vp_custom_id, shared_pool.clone())
        .with_debug_label("multi-vp-custom");

    // 共享全局资产池：相同网格、贴图、材质与骨骼矩阵只写入一份。
    let shared_mesh_id = MeshId::new(1);
    shared_pool.upload_texture(11, build_checker_rgba8(32));
    shared_pool.set_pool_mesh(shared_mesh_id, build_uv_sphere(0.9, 12, 18, Some(11)));
    shared_pool.set_material_bytes(MaterialHandle::new(1), vec![0xAA; 64]);
    shared_pool.set_skin_matrices(vec![unbound_3d_host::Mat3x4::IDENTITY; 4]);

    vp_pbr.set_instances(vec![SceneInstance::new(1, shared_mesh_id, Mat4::IDENTITY)]);
    vp_pbr.set_camera(Some(CameraState {
        position: [0.0, 0.3, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }));
    vp_pbr.set_render_scale(Some(1.0));

    let detach_green = Arc::new(AtomicU64::new(0));
    let resize_green = Arc::new(AtomicU64::new(0));
    vp_custom.set_render_strategy(CustomColorStrategy {
        name: "custom_emerald_strategy",
        linear_rgba: [0.02, 0.72, 0.18, 1.0],
        detach_counter: Arc::clone(&detach_green),
        resize_counter: Arc::clone(&resize_green),
    });
    vp_custom.set_render_scale(Some(0.5));
    assert_eq!(vp_pbr.active_strategy_name(), DEFAULT_PBR_STRATEGY_NAME);
    assert_eq!(vp_custom.active_strategy_name(), "custom_emerald_strategy");
    assert_eq!(
        vp_custom.output_color_contract(),
        OutputColorContract::SrgbEncodedUnorm8
    );

    let app = MultiViewportHostApp {
        controllers: vec![vp_pbr.clone(), vp_custom.clone()],
    };
    let mut adapter = FacadeAppAdapter::new(AppConfig::default(), app);
    let factories = adapter.collect_viewport_pass_factories();
    assert_eq!(factories.len(), 2);

    let mut harness = match OffscreenTestHarness::try_new(adapter, 160, 120) {
        Ok(h) => h,
        Err(OffscreenInitError::NoVulkanDevice(_)) => return,
        Err(err) => panic!("unexpected offscreen init error: {err}"),
    };
    harness
        .register_boxed_viewport_pass_factories(factories)
        .expect("register multi-viewport factories");

    // 核验同进程双视口共享同一 GPU 设备显存池，且模型与贴图仅上传一份。
    let shared_diag = shared_pool.diagnostics();
    assert_eq!(shared_diag.device_attach_count, 1);
    assert_eq!(shared_diag.attached_viewport_count, 2);
    assert_eq!(shared_diag.gpu_mesh_uploads, 1);
    assert_eq!(shared_diag.gpu_texture_uploads, 1);
    assert_eq!(shared_diag.gpu_material_uploads, 1);
    assert_eq!(shared_diag.gpu_skin_uploads, 1);
    assert!(shared_diag.shared_vram_bytes > 0);

    let (pbr_rgba, custom_green_rgba) = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(
                vp_pbr_id,
                ViewportRenderPassDesc::new(vp_pbr_id),
                Some((128, 96)),
            )
            .expect("sync pbr viewport");
        renderer
            .sync_viewport_target(
                vp_custom_id,
                ViewportRenderPassDesc::new(vp_custom_id),
                Some((96, 72)),
            )
            .expect("sync custom viewport");
        renderer
            .render(&empty_scene(1))
            .expect("render multi-viewport frame 1");
        let a = renderer
            .readback_viewport_rgba8(vp_pbr_id)
            .expect("readback pbr viewport")
            .rgba8;
        let b = renderer
            .readback_viewport_rgba8(vp_custom_id)
            .expect("readback custom viewport")
            .rgba8;
        (a, b)
    };

    assert!(
        count_non_dark_pixels(&pbr_rgba) > 200,
        "DefaultPbrStrategy viewport must render lit sphere"
    );
    // 自定义策略输出应严格遵循 SrgbEncodedUnorm8（绿色通道远高于红/蓝通道）。
    let center_px = &custom_green_rgba[0..4];
    assert!(
        center_px[1] > 180 && center_px[1] > center_px[0] + 100 && center_px[1] > center_px[2] + 50,
        "custom strategy viewport must output sRGB-encoded emerald pixels, got {center_px:?}"
    );
    assert_eq!(resize_green.load(Ordering::Relaxed), 1);
    assert_eq!(vp_custom.diagnostics().last_hdr_extent, Some((48, 36)));
    assert_eq!(vp_pbr.diagnostics().last_hdr_extent, Some((128, 96)));
    assert!(vp_custom.last_strategy_plan().is_some());
    assert!(vp_pbr.last_strategy_plan().is_some());

    // 运行期动态热切换 vp_custom 策略为蓝色策略，验证旧策略 on_detach 与 vp_pbr 零干扰。
    let detach_blue = Arc::new(AtomicU64::new(0));
    let resize_blue = Arc::new(AtomicU64::new(0));
    vp_custom.set_render_strategy(CustomColorStrategy {
        name: "custom_cobalt_strategy",
        linear_rgba: [0.02, 0.10, 0.80, 1.0],
        detach_counter: Arc::clone(&detach_blue),
        resize_counter: Arc::clone(&resize_blue),
    });
    assert_eq!(detach_green.load(Ordering::Relaxed), 1);

    let (pbr_rgba_2, custom_blue_rgba) = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .render(&empty_scene(2))
            .expect("render multi-viewport frame 2");
        let a = renderer
            .readback_viewport_rgba8(vp_pbr_id)
            .expect("readback pbr frame 2")
            .rgba8;
        let b = renderer
            .readback_viewport_rgba8(vp_custom_id)
            .expect("readback custom blue frame 2")
            .rgba8;
        (a, b)
    };
    assert!(
        mean_abs_pixel_diff(&pbr_rgba, &pbr_rgba_2) < 1.0,
        "hot-swapping vp_custom strategy must not disturb vp_pbr pixels"
    );
    let blue_px = &custom_blue_rgba[0..4];
    assert!(
        blue_px[2] > 200 && blue_px[2] > blue_px[1] + 80,
        "hot-swapped custom strategy must immediately render cobalt pixels, got {blue_px:?}"
    );
    assert_eq!(resize_blue.load(Ordering::Relaxed), 1);

    // DeviceLost 恢复：双视口与共享全局资产池均自动重建，且各自保留挂载策略与正确像素。
    harness
        .simulate_device_lost_recovery()
        .expect("simulate DeviceLost for multi-viewport");
    assert_eq!(detach_blue.load(Ordering::Relaxed), 1);
    assert_eq!(shared_pool.diagnostics().device_attach_count, 2);
    assert_eq!(shared_pool.diagnostics().device_detach_count, 1);
    assert_eq!(shared_pool.diagnostics().attached_viewport_count, 2);
    assert_eq!(vp_custom.active_strategy_name(), "custom_cobalt_strategy");

    let (pbr_after_lost, custom_after_lost) = {
        let (_, renderer) = harness.runtime_and_renderer_mut();
        let renderer = renderer.expect("renderer");
        renderer
            .sync_viewport_target(
                vp_pbr_id,
                ViewportRenderPassDesc::new(vp_pbr_id),
                Some((128, 96)),
            )
            .expect("sync pbr post-lost");
        renderer
            .sync_viewport_target(
                vp_custom_id,
                ViewportRenderPassDesc::new(vp_custom_id),
                Some((96, 72)),
            )
            .expect("sync custom post-lost");
        renderer
            .render(&empty_scene(3))
            .expect("render multi-viewport post-lost");
        let a = renderer
            .readback_viewport_rgba8(vp_pbr_id)
            .expect("readback pbr post-lost")
            .rgba8;
        let b = renderer
            .readback_viewport_rgba8(vp_custom_id)
            .expect("readback custom post-lost")
            .rgba8;
        (a, b)
    };
    assert!(
        mean_abs_pixel_diff(&pbr_rgba, &pbr_after_lost) < 2.0,
        "DefaultPbrStrategy viewport must match pre-DeviceLost output"
    );
    assert!(
        mean_abs_pixel_diff(&custom_blue_rgba, &custom_after_lost) < 2.0,
        "custom strategy viewport must preserve strategy and match pre-DeviceLost output"
    );

    // 销毁 harness 后全部视口卸载，共享 GPU 显存池归零且无残留。
    drop(harness);
    let final_diag = shared_pool.diagnostics();
    assert_eq!(final_diag.attached_viewport_count, 0);
    assert_eq!(final_diag.shared_vram_bytes, 0);
    assert_eq!(final_diag.device_detach_count, 2);
}
