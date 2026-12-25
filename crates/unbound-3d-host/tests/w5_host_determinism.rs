//! `unbound-3d-host` 纯 CPU 无头确定性与极端边界零 panic 集成测试。

use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, DebugShadingMode, EnvironmentSource,
    FrameVertexUpdate, FrontFace, LightingConfig, Mat3x4, Mat4, MeshData, OrbitCamera, PbrMaterial,
    PbrVertex, RenderQualityTier, Submesh, UpAxis,
};
use unbound_3d_host::{
    HostSceneSnapshot, MAX_HOST_DPI_SCALE, MAX_HOST_RENDER_SCALE, MAX_HOST_VIEWPORT_DIMENSION,
    MIN_HOST_DPI_SCALE, MIN_HOST_RENDER_SCALE, MeshId, SceneInstance, Viewport3DHostController,
    compute_physical_viewport_extent, sanitize_dpi_scale, sanitize_render_scale,
};
use unbound_3d_render::TextureRgba8;
use unbound_gpu::{CustomViewportPass, ViewportId};

fn dummy_triangle_mesh(scale: f32) -> MeshData {
    MeshData::new(
        vec![
            PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([scale, 0.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([0.0, scale, 0.0], [0.0, 0.0, 1.0]),
        ],
        vec![0, 1, 2],
        vec![Submesh::new(0, 3, 0)],
        vec![PbrMaterial::default()],
    )
}

fn assert_vec3_bits_eq(a: [f32; 3], b: [f32; 3], label: &str) {
    for i in 0..3 {
        assert_eq!(
            a[i].to_bits(),
            b[i].to_bits(),
            "{label}[{i}] bit mismatch: {} vs {}",
            a[i],
            b[i]
        );
    }
}

fn assert_vec4_bits_eq(a: [f32; 4], b: [f32; 4], label: &str) {
    for i in 0..4 {
        assert_eq!(
            a[i].to_bits(),
            b[i].to_bits(),
            "{label}[{i}] bit mismatch: {} vs {}",
            a[i],
            b[i]
        );
    }
}

fn assert_opt_f32_bits_eq(a: Option<f32>, b: Option<f32>, label: &str) {
    assert_eq!(
        a.map(f32::to_bits),
        b.map(f32::to_bits),
        "{label} bit mismatch: {a:?} vs {b:?}"
    );
}

fn assert_scene_state_bit_identical(
    a: &HostSceneSnapshot,
    b: &HostSceneSnapshot,
    check_revisions: bool,
) {
    if check_revisions {
        assert_eq!(a.mesh_revision, b.mesh_revision, "mesh_revision mismatch");
        assert_eq!(
            a.vertex_revision, b.vertex_revision,
            "vertex_revision mismatch"
        );
        assert_eq!(
            a.instances_revision, b.instances_revision,
            "instances_revision mismatch"
        );
        assert_eq!(
            a.skin_matrices_revision, b.skin_matrices_revision,
            "skin_matrices_revision mismatch"
        );
    }
    assert_eq!(a.pool_mesh_count, b.pool_mesh_count);
    assert_eq!(a.instance_count, b.instance_count);
    assert_eq!(a.skin_matrix_count, b.skin_matrix_count);
    assert_eq!(a.texture_ids, b.texture_ids);
    assert_eq!(a.quality_tier, b.quality_tier);
    assert_eq!(a.shadows_enabled, b.shadows_enabled);
    assert_eq!(a.debug_mode, b.debug_mode);
    assert_eq!(a.cull_mode, b.cull_mode);
    assert_eq!(a.front_face, b.front_face);
    assert_eq!(a.matcap_texture_id, b.matcap_texture_id);
    assert_eq!(a.show_ground_grid, b.show_ground_grid);
    assert_eq!(a.show_aabb_bounds, b.show_aabb_bounds);
    assert_eq!(a.up_axis, b.up_axis);
    assert_eq!(
        a.ground_elevation.to_bits(),
        b.ground_elevation.to_bits(),
        "ground_elevation bit mismatch"
    );
    assert_vec4_bits_eq(a.clear_color, b.clear_color, "clear_color");
    assert_opt_f32_bits_eq(
        a.render_scale_override,
        b.render_scale_override,
        "render_scale_override",
    );
    assert_eq!(a.requested_msaa_override, b.requested_msaa_override);
    assert_vec4_bits_eq(a.wireframe_color, b.wireframe_color, "wireframe_color");
    assert_eq!(
        a.wireframe_opacity.to_bits(),
        b.wireframe_opacity.to_bits(),
        "wireframe_opacity bit mismatch"
    );
    assert_opt_f32_bits_eq(
        a.roughness_override,
        b.roughness_override,
        "roughness_override",
    );
    assert_opt_f32_bits_eq(
        a.metallic_override,
        b.metallic_override,
        "metallic_override",
    );

    assert_vec3_bits_eq(
        a.lighting.key_light_direction,
        b.lighting.key_light_direction,
        "key_light_direction",
    );
    assert_vec3_bits_eq(
        a.lighting.key_light_color,
        b.lighting.key_light_color,
        "key_light_color",
    );
    assert_eq!(
        a.lighting.key_light_intensity.to_bits(),
        b.lighting.key_light_intensity.to_bits(),
        "key_light_intensity bit mismatch"
    );
    assert_eq!(
        a.lighting.exposure.to_bits(),
        b.lighting.exposure.to_bits(),
        "exposure bit mismatch"
    );
    match (a.lighting.environment, b.lighting.environment) {
        (
            EnvironmentSource::ProceduralStudio {
                intensity: ia,
                rotation_rad: ra,
            },
            EnvironmentSource::ProceduralStudio {
                intensity: ib,
                rotation_rad: rb,
            },
        ) => {
            assert_eq!(ia.to_bits(), ib.to_bits(), "env intensity bit mismatch");
            assert_eq!(ra.to_bits(), rb.to_bits(), "env rotation bit mismatch");
        }
        (
            EnvironmentSource::ExternalCubemap {
                cubemap_id: ca,
                intensity: ia,
                rotation_rad: ra,
            },
            EnvironmentSource::ExternalCubemap {
                cubemap_id: cb,
                intensity: ib,
                rotation_rad: rb,
            },
        ) => {
            assert_eq!(ca, cb);
            assert_eq!(ia.to_bits(), ib.to_bits());
            assert_eq!(ra.to_bits(), rb.to_bits());
        }
        _ => panic!("environment variant mismatch"),
    }

    match (a.camera_override, b.camera_override) {
        (Some(ca), Some(cb)) => {
            assert_vec3_bits_eq(ca.position, cb.position, "camera.position");
            assert_vec3_bits_eq(ca.target, cb.target, "camera.target");
            assert_vec3_bits_eq(ca.up, cb.up, "camera.up");
            assert_eq!(ca.near.to_bits(), cb.near.to_bits(), "camera.near");
            assert_eq!(ca.far.to_bits(), cb.far.to_bits(), "camera.far");
            match (ca.projection, cb.projection) {
                (
                    CameraProjection::Perspective { fov_y_rad: fa },
                    CameraProjection::Perspective { fov_y_rad: fb },
                ) => assert_eq!(fa.to_bits(), fb.to_bits(), "camera.fov_y_rad"),
                (
                    CameraProjection::Orthographic { half_height: ha },
                    CameraProjection::Orthographic { half_height: hb },
                ) => assert_eq!(ha.to_bits(), hb.to_bits(), "camera.half_height"),
                _ => panic!("camera projection variant mismatch"),
            }
        }
        (None, None) => {}
        _ => panic!("camera_override presence mismatch"),
    }
}

#[test]
fn extreme_viewport_and_dpi_sanitization_never_panics_and_falls_back_deterministically() {
    for bad_dpi in [0.0, -0.0, -2.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(sanitize_dpi_scale(bad_dpi).to_bits(), 1.0_f32.to_bits());
    }
    assert_eq!(sanitize_dpi_scale(1e-9), MIN_HOST_DPI_SCALE);
    assert_eq!(sanitize_dpi_scale(1e9), MAX_HOST_DPI_SCALE);
    assert_eq!(sanitize_dpi_scale(2.0), 2.0);

    for bad_scale in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            sanitize_render_scale(bad_scale).to_bits(),
            1.0_f32.to_bits()
        );
    }
    assert_eq!(sanitize_render_scale(0.01), MIN_HOST_RENDER_SCALE);
    assert_eq!(sanitize_render_scale(100.0), MAX_HOST_RENDER_SCALE);

    let degenerate_sizes = [
        (0.0, 0.0),
        (0.0, 720.0),
        (1280.0, 0.0),
        (-100.0, 100.0),
        (100.0, -100.0),
        (f32::NAN, 600.0),
        (800.0, f32::NAN),
        (f32::INFINITY, 600.0),
        (800.0, f32::NEG_INFINITY),
    ];
    for size in degenerate_sizes {
        assert_eq!(
            compute_physical_viewport_extent(size, 2.0, 1.0),
            None,
            "degenerate logical size {size:?} must return None"
        );
    }

    assert_eq!(
        compute_physical_viewport_extent((800.0, 600.0), f32::NAN, f32::INFINITY),
        Some((800, 600))
    );
    assert_eq!(
        compute_physical_viewport_extent((800.0, 600.0), 2.0, 0.5),
        Some((800, 600))
    );
    assert_eq!(
        compute_physical_viewport_extent((1e30, 1e30), 1e10, 1e10),
        Some((MAX_HOST_VIEWPORT_DIMENSION, MAX_HOST_VIEWPORT_DIMENSION))
    );
    assert_eq!(
        compute_physical_viewport_extent((1e-6, 1e-6), 0.125, 0.25),
        Some((1, 1))
    );
}

#[test]
fn host_controller_sanitizes_corrupted_camera_lighting_and_scalar_overrides() {
    let controller = Viewport3DHostController::new(ViewportId::new(501));

    controller.set_render_scale(Some(f32::NAN));
    assert_eq!(controller.scene_snapshot().render_scale_override, None);
    controller.set_render_scale(Some(f32::INFINITY));
    assert_eq!(controller.scene_snapshot().render_scale_override, None);
    controller.set_render_scale(Some(-1.0));
    assert_eq!(controller.scene_snapshot().render_scale_override, None);
    controller.set_render_scale(Some(0.0));
    assert_eq!(controller.scene_snapshot().render_scale_override, None);
    controller.set_render_scale(Some(0.01));
    assert_eq!(
        controller.scene_snapshot().render_scale_override,
        Some(MIN_HOST_RENDER_SCALE)
    );
    controller.set_render_scale(Some(99.0));
    assert_eq!(
        controller.scene_snapshot().render_scale_override,
        Some(MAX_HOST_RENDER_SCALE)
    );

    controller.set_requested_msaa(Some(0));
    assert_eq!(controller.scene_snapshot().requested_msaa_override, None);
    controller.set_requested_msaa(Some(2));
    assert_eq!(controller.scene_snapshot().requested_msaa_override, Some(1));
    controller.set_requested_msaa(Some(16));
    assert_eq!(controller.scene_snapshot().requested_msaa_override, Some(4));

    controller.set_clear_color([f32::NAN, -5.0, 3.0, f32::INFINITY]);
    let snap = controller.scene_snapshot();
    assert_vec4_bits_eq(snap.clear_color, [0.0, 0.0, 1.0, 1.0], "clear_color");

    let pass = controller.build_pass();
    assert_vec4_bits_eq(
        pass.render_pass_desc().clear_color,
        [0.0, 0.0, 1.0, 1.0],
        "pass desc clear_color",
    );

    controller.set_ground_grid(true, UpAxis::ZUp, f32::NAN);
    assert_eq!(controller.scene_snapshot().ground_elevation.to_bits(), 0);
    controller.set_ground_grid(true, UpAxis::ZUp, -0.0);
    assert_eq!(controller.scene_snapshot().ground_elevation.to_bits(), 0);

    controller.set_wireframe_color([-0.0, f32::NAN, f32::INFINITY, 2.0]);
    controller.set_wireframe_opacity(f32::NAN);
    controller.set_roughness_override(Some(f32::NAN));
    controller.set_metallic_override(Some(-0.0));
    let snap = controller.scene_snapshot();
    assert_vec4_bits_eq(
        snap.wireframe_color,
        [0.0, 0.0, 0.0, 1.0],
        "wireframe_color",
    );
    assert_eq!(snap.wireframe_opacity.to_bits(), 1.0_f32.to_bits());
    assert_eq!(snap.roughness_override, None);
    assert_eq!(snap.metallic_override.map(f32::to_bits), Some(0));

    controller.set_lighting(LightingConfig {
        key_light_direction: [0.0, 0.0, 0.0],
        key_light_color: [f32::NAN, -1.0, 4.0],
        key_light_intensity: f32::INFINITY,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: f32::NAN,
            rotation_rad: f32::NEG_INFINITY,
        },
        exposure: -10.0,
    });
    let snap = controller.scene_snapshot();
    assert!(
        snap.lighting
            .key_light_direction
            .iter()
            .all(|v| v.is_finite())
    );
    assert!(snap.lighting.exposure.is_finite() && snap.lighting.exposure > 0.0);
    assert!(snap.lighting.key_light_intensity.is_finite());

    controller.set_camera(Some(CameraState {
        position: [1.0, 1.0, 1.0],
        target: [1.0, 1.0, 1.0],
        up: [0.0, 0.0, 0.0],
        near: f32::NAN,
        far: -5.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: f32::INFINITY,
        },
    }));
    let cam = controller
        .scene_snapshot()
        .camera_override
        .expect("sanitized camera must exist");
    assert!(cam.position.iter().all(|v| v.is_finite()));
    assert!(cam.target.iter().all(|v| v.is_finite()));
    assert!(cam.up.iter().all(|v| v.is_finite()));
    assert!(cam.near.is_finite() && cam.near > 0.0);
    assert!(cam.far.is_finite() && cam.far > cam.near);
    assert_ne!(cam.position, cam.target);
}

fn replay_high_frequency_host_commands(controller: &Viewport3DHostController) {
    let tex_2x2 = TextureRgba8::new(2, 2, vec![128_u8; 16]).expect("valid 2x2 texture");
    let mesh = dummy_triangle_mesh(1.0);
    for step in 0..256_u32 {
        let mode = DebugShadingMode::ALL[(step as usize) % DebugShadingMode::ALL.len()];
        controller.set_debug_mode(mode);
        controller.set_quality_tier(match step % 3 {
            0 => RenderQualityTier::Preview,
            1 => RenderQualityTier::Studio,
            _ => RenderQualityTier::Showcase,
        });
        controller.set_shadows_enabled(step % 2 == 0);
        controller.set_cull_mode(if step % 2 == 0 {
            CullMode::Back
        } else {
            CullMode::None
        });
        controller.set_front_face(if step % 3 == 0 {
            FrontFace::Clockwise
        } else {
            FrontFace::CounterClockwise
        });

        // Out-of-order texture and pool mesh IDs to verify deterministic BTreeMap ordering.
        let tex_id = ((step.wrapping_mul(37)) % 19) + 1;
        controller.upload_texture(tex_id, tex_2x2.clone());
        let pool_id = MeshId::new(u64::from((step.wrapping_mul(13)) % 7) + 1);
        controller.set_pool_mesh(pool_id, mesh.clone());
        if step % 5 == 0 {
            let _ = controller.update_pool_mesh_vertices(
                pool_id,
                FrameVertexUpdate::new(vec![
                    [0.0, 0.0, 0.0],
                    [1.0 + (step as f32) * 0.001, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ]),
            );
        }
        if step % 11 == 0 {
            let _ = controller.remove_pool_mesh(MeshId::new(2));
        }

        let scale = match step % 6 {
            0 => Some(f32::NAN),
            1 => Some(0.0),
            2 => Some(0.5),
            3 => Some(0.75),
            4 => Some(1.5),
            _ => Some(f32::INFINITY),
        };
        controller.set_render_scale(scale);
        controller.set_requested_msaa(Some(step % 5));
        controller.set_clear_color([
            (step as f32) / 512.0,
            if step % 7 == 0 { f32::NAN } else { 0.04 },
            0.08,
            1.0,
        ]);
        controller.set_ground_grid(
            step % 2 == 0,
            if step % 2 == 0 {
                UpAxis::YUp
            } else {
                UpAxis::ZUp
            },
            if step % 9 == 0 {
                f32::NAN
            } else {
                ((step % 11) as f32) - 5.0
            },
        );
        controller.set_orbit_camera(&OrbitCamera {
            orbit_yaw: (step as f32) * 0.03,
            orbit_pitch: ((step % 15) as f32 - 7.0) * 0.05,
            distance: 2.5 + (step as f32) * 0.01,
            up_axis: if step % 2 == 0 {
                UpAxis::YUp
            } else {
                UpAxis::ZUp
            },
            ..OrbitCamera::default()
        });
        if step % 8 == 0 {
            controller.set_instances(vec![
                SceneInstance::new(u64::from(step), pool_id, Mat4::IDENTITY),
                SceneInstance::new(u64::from(step) + 1000, pool_id, Mat4::IDENTITY),
            ]);
            controller.set_skin_matrices(vec![Mat3x4::IDENTITY; 2]);
        }
    }
}

#[test]
fn high_frequency_host_command_batch_is_bit_identical_across_double_runs_and_reset() {
    let run_a = Viewport3DHostController::new(ViewportId::new(601));
    let run_b = Viewport3DHostController::new(ViewportId::new(601));

    replay_high_frequency_host_commands(&run_a);
    replay_high_frequency_host_commands(&run_b);

    let snap_a = run_a.scene_snapshot();
    let snap_b = run_b.scene_snapshot();
    assert_scene_state_bit_identical(&snap_a, &snap_b, true);

    // Dirty controller -> reset_scene_state -> verify zero residual -> replay -> bit-identical.
    run_a.set_mesh(dummy_triangle_mesh(2.5));
    run_a.set_aabb_bounds(true);
    run_a.set_matcap_texture_id(Some(99));
    run_a.reset_scene_state();

    let fresh = Viewport3DHostController::new(ViewportId::new(601));
    assert_scene_state_bit_identical(&run_a.scene_snapshot(), &fresh.scene_snapshot(), false);

    replay_high_frequency_host_commands(&run_a);
    assert_scene_state_bit_identical(&run_a.scene_snapshot(), &snap_b, false);
}
