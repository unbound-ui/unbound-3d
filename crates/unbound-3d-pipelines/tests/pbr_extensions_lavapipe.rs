//! 无头 Mesa Lavapipe（`UNBOUND_TEST_GPU=cpu`）高级 PBR 材质扩展视觉回归测试。
//!
//! 覆盖 `#244` 全部验收项：
//! 1. 256B `PbrMaterialSlot` 编译期/运行期字节布局与 `VulkanBindlessPool` 上传闭环；
//! 2. 普通 PBR 材质（`material_flags & 0x07 == 0`）零开销早退与逐像素 0 漂移回归；
//! 3. Clearcoat 清漆：低粗糙度清漆球体在掠射角呈现清晰二次高光峰且底层能量守恒衰减；
//! 4. Subsurface Scattering（SSS）：背光球体在阴影过渡区呈现指定 `scatter_color` 柔和次表面透射光晕；
//! 5. Anisotropy 各向异性：各向异性金属球体高光沿切线旋转方向呈显著拉长椭圆且随 `rotation` 角度旋转。

use core::f32::consts::{FRAC_PI_2, PI};
use core::mem::{offset_of, size_of};

use unbound_3d_core::{
    AnisotropyExtension, CameraProjection, CameraState, ClearcoatExtension, EnvironmentSource,
    LightingConfig, MeshData, PbrMaterial, PbrVertex, Submesh, SubsurfaceExtension,
};
use unbound_3d_pipelines::{
    HeadlessRenderer, MaterialUniform, PbrMaterialHandle, PbrMaterialTextureFlags, RenderPassInput,
};
use unbound_3d_render::{
    BindlessPoolConfig, HeadlessDevice, MAT_FLAGS_PBR_EXT_MASK, PbrMaterialSlot, VulkanBindlessPool,
};

fn build_uv_sphere(stacks: u32, slices: u32, radius: f32, material: PbrMaterial) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for stack in 0..=stacks {
        let v = stack as f32 / stacks as f32;
        let phi = (v - 0.5) * PI;
        let cos_phi = phi.cos();
        let sin_phi = phi.sin();

        for slice in 0..=slices {
            let u = slice as f32 / slices as f32;
            // 使球体正面（z > 0）位于 u = 0.5 处，切线 T 沿 +X 水平方向、副切线 B 沿 +Y 垂直方向。
            let theta = (u - 0.5) * 2.0 * PI;
            let sin_theta = theta.sin();
            let cos_theta = theta.cos();

            let nx = cos_phi * sin_theta;
            let ny = sin_phi;
            let nz = cos_phi * cos_theta;

            let pos = [nx * radius, ny * radius, nz * radius];
            let normal = [nx, ny, nz];
            // 沿经线切线方向（水平向右）：d(pos)/d(theta) 归一化。
            let tangent = [cos_theta, 0.0, -sin_theta, 1.0];

            vertices.push(
                PbrVertex::new(pos, normal)
                    .with_tangent(tangent)
                    .with_uv0([u, v]),
            );
        }
    }

    let stride = slices + 1;
    for stack in 0..stacks {
        for slice in 0..slices {
            let i0 = stack * stride + slice;
            let i1 = i0 + 1;
            let i2 = (stack + 1) * stride + slice;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i3, i0, i3, i2]);
        }
    }

    let index_count = indices.len() as u32;
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, index_count, 0)],
        vec![material],
    )
}

fn ortho_sphere_camera() -> CameraState {
    CameraState {
        position: [0.0, 0.0, 3.5],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 20.0,
        projection: CameraProjection::Orthographic { half_height: 1.25 },
    }
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn luma(px: [u8; 4]) -> f32 {
    0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])
}

#[test]
fn pbr_material_slot_256b_layout_and_bindless_upload_are_valid() {
    assert_eq!(size_of::<PbrMaterialSlot>(), 256);
    assert_eq!(offset_of!(PbrMaterialSlot, clearcoat_params), 80);
    assert_eq!(offset_of!(PbrMaterialSlot, sss_color_strength), 128);
    assert_eq!(offset_of!(PbrMaterialSlot, anisotropy_params), 176);
    assert_eq!(offset_of!(PbrMaterialSlot, transmission_ext), 224);

    let base_mat = PbrMaterial::default()
        .with_base_color([0.6, 0.4, 0.2, 1.0])
        .with_metallic(0.25)
        .with_roughness(0.55);
    let ubo80 = MaterialUniform::from_pbr_material(&base_mat, false, false, false, false);
    let slot256 = PbrMaterialSlot::from_pbr_material(&base_mat, false, false, false, false);
    assert_eq!(
        &bytemuck::bytes_of(&slot256)[0..68],
        &bytemuck::bytes_of(&ubo80)[0..68],
        "first 68 bytes (base_color..extra_flags.x) must remain byte-identical to 80B MaterialUniform"
    );
    assert_eq!(slot256.material_flags() & MAT_FLAGS_PBR_EXT_MASK, 0);

    // 验证 256B PbrMaterialSlot 可直接经由 VulkanBindlessPool 现有 256B 槽位上传。
    let device = HeadlessDevice::new().expect("headless Vulkan 1.3 Bindless device must init");
    let mut pool = VulkanBindlessPool::new(
        device.device_context().clone(),
        BindlessPoolConfig::standard(),
    )
    .expect("create VulkanBindlessPool");

    let ext_mat = base_mat
        .with_clearcoat(ClearcoatExtension::new(0.8, 0.08))
        .with_subsurface(SubsurfaceExtension::new([1.0, 0.3, 0.15], 0.6))
        .with_anisotropy(AnisotropyExtension::new(0.7, 0.25));
    let flags = PbrMaterialTextureFlags::from_material(&ext_mat);
    let handle = PbrMaterialHandle::upload(&mut pool, &ext_mat, flags)
        .expect("upload 256B PbrMaterialSlot into Bindless pool");
    assert!(handle.is_alive_in(&pool));
    pool.destroy();
}

#[test]
fn plain_pbr_early_out_has_zero_pixel_drift() {
    let mut renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let mut input = RenderPassInput::new(96, 96);
    input.camera = ortho_sphere_camera();
    input.lighting = LightingConfig {
        key_light_direction: [0.4, 0.5, 0.75],
        key_light_color: [1.0, 0.98, 0.95],
        key_light_intensity: 2.4,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.45,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let plain = PbrMaterial::default()
        .with_base_color([0.65, 0.35, 0.2, 1.0])
        .with_metallic(0.15)
        .with_roughness(0.42);
    renderer
        .upload_mesh(build_uv_sphere(24, 36, 0.9, plain))
        .expect("upload plain sphere");
    let plain_img = renderer.render_rgba8(&input).expect("render plain sphere");

    // 显式挂接零强度扩展：编码器应保持 (material_flags & 0x07) == 0，着色器走零开销早退，逐像素误差为 0。
    let zero_ext = plain
        .with_clearcoat(ClearcoatExtension::new(0.0, 0.08))
        .with_subsurface(SubsurfaceExtension::new([1.0, 0.2, 0.1], 0.0))
        .with_anisotropy(AnisotropyExtension::new(0.0, 0.5));
    let slot = PbrMaterialSlot::from_pbr_material(&zero_ext, false, false, false, false);
    assert_eq!(slot.material_flags() & MAT_FLAGS_PBR_EXT_MASK, 0);

    renderer
        .upload_mesh(build_uv_sphere(24, 36, 0.9, zero_ext))
        .expect("upload zero-ext sphere");
    let zero_ext_img = renderer
        .render_rgba8(&input)
        .expect("render zero-ext sphere");

    let max_diff = plain_img
        .iter()
        .zip(zero_ext_img.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_diff, 0,
        "plain PBR and zero-flag early-out PBR must have 0 per-pixel error"
    );
}

#[test]
fn clearcoat_produces_grazing_secondary_specular_peak_and_energy_conserving_attenuation() {
    let mut renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let size = 128_u32;
    let mut input = RenderPassInput::new(size, size);
    input.camera = ortho_sphere_camera();
    // 掠射斜角强主光，使球体边缘掠射区产生鲜明的清漆二次高光峰。
    input.lighting = LightingConfig {
        key_light_direction: [0.85, 0.25, 0.45],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 3.5,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let base_matte = PbrMaterial::default()
        .with_base_color([0.55, 0.08, 0.08, 1.0])
        .with_metallic(0.0)
        .with_roughness(0.88);
    let coated = base_matte.with_clearcoat(ClearcoatExtension::new(1.0, 0.06).with_ior(1.5));

    renderer
        .upload_mesh(build_uv_sphere(32, 48, 0.95, base_matte))
        .expect("upload matte sphere");
    let matte_img = renderer.render_rgba8(&input).expect("render matte sphere");

    renderer
        .upload_mesh(build_uv_sphere(32, 48, 0.95, coated))
        .expect("upload clearcoat sphere");
    let coat_img = renderer
        .render_rgba8(&input)
        .expect("render clearcoat sphere");

    let mut max_matte_luma = 0.0_f32;
    let mut max_coat_luma = 0.0_f32;
    let mut peak_coat_px = [0_u8; 4];
    for y in 0..size {
        for x in 0..size {
            let m = pixel_at(&matte_img, size, x, y);
            let c = pixel_at(&coat_img, size, x, y);
            max_matte_luma = max_matte_luma.max(luma(m));
            let cl = luma(c);
            if cl > max_coat_luma {
                max_coat_luma = cl;
                peak_coat_px = c;
            }
        }
    }

    // 1. 低粗糙度清漆层必须在掠射角/高光区产生显著的二次高光峰值，且呈白色电介质高光。
    assert!(
        max_coat_luma > max_matte_luma + 30.0,
        "clearcoat peak luma ({max_coat_luma:.1}, px={peak_coat_px:?}) must strongly exceed rough matte ({max_matte_luma:.1})"
    );
    assert!(
        peak_coat_px[2] > 80,
        "clearcoat dielectric specular peak should carry neutral white/blue energy, got {peak_coat_px:?}"
    );

    // 2. 远离高光瓣的漫反射正面中心处，清漆层 Fresnel (1 - Fc) 必须守恒衰减底层能量（不凭空增亮）。
    let center_matte = pixel_at(&matte_img, size, size / 2, size / 2);
    let center_coat = pixel_at(&coat_img, size, size / 2, size / 2);
    assert!(
        center_coat[0] <= center_matte[0],
        "clearcoat base layer must be energy-conserving attenuated away from specular lobe: coat={center_coat:?}, matte={center_matte:?}"
    );
}

#[test]
fn subsurface_scattering_produces_tinted_backlit_transmission_in_shadow_transition() {
    let mut renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let size = 128_u32;
    let mut input = RenderPassInput::new(size, size);
    input.camera = ortho_sphere_camera();
    // 背光方向：光源位于球体后方偏右上方，面向相机的正面大部分处于阴影过渡区（NdotL <= 0）。
    input.lighting = LightingConfig {
        key_light_direction: [0.25, 0.15, -0.95],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 3.2,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let base_dielectric = PbrMaterial::default()
        .with_base_color([0.9, 0.9, 0.9, 1.0])
        .with_metallic(0.0)
        .with_roughness(0.55);
    let sss_mat = base_dielectric.with_subsurface(
        SubsurfaceExtension::new([1.0, 0.22, 0.08], 0.95)
            .with_thickness_scale(1.1)
            .with_distortion(0.35)
            .with_power(2.0)
            .with_ambient_scatter(0.12),
    );

    renderer
        .upload_mesh(build_uv_sphere(32, 48, 0.95, base_dielectric))
        .expect("upload backlit plain sphere");
    let plain_img = renderer
        .render_rgba8(&input)
        .expect("render backlit plain sphere");

    renderer
        .upload_mesh(build_uv_sphere(32, 48, 0.95, sss_mat))
        .expect("upload backlit sss sphere");
    let sss_img = renderer
        .render_rgba8(&input)
        .expect("render backlit sss sphere");

    let center_plain = pixel_at(&plain_img, size, size / 2, size / 2);
    let center_sss = pixel_at(&sss_img, size, size / 2, size / 2);

    // 背光正面普通 PBR 无直接光贡献，而 SSS 必须呈现明显的暖红/橙色次表面透射光晕。
    assert!(
        center_sss[0] > center_plain[0].saturating_add(30),
        "SSS backlit center red ({center_sss:?}) must clearly exceed plain backlit ({center_plain:?})"
    );
    assert!(
        center_sss[0] > center_sss[1].saturating_add(25) && center_sss[1] > center_sss[2],
        "SSS transmission glow must follow scatter_color=[1.0, 0.22, 0.08] hue ordering, got {center_sss:?}"
    );
}

fn highlight_axis_variances(rgba: &[u8], size: u32, threshold: f32) -> (f64, f64, usize) {
    let mut sum_w = 0.0_f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut count = 0_usize;

    for y in 0..size {
        for x in 0..size {
            let lum = luma(pixel_at(rgba, size, x, y));
            if lum > threshold {
                let w = f64::from(lum - threshold);
                sum_w += w;
                sum_x += w * f64::from(x);
                sum_y += w * f64::from(y);
                count += 1;
            }
        }
    }
    assert!(
        sum_w > 0.0 && count > 10,
        "highlight region must contain enough bright pixels (count={count})"
    );
    let mean_x = sum_x / sum_w;
    let mean_y = sum_y / sum_w;

    let mut var_x = 0.0_f64;
    let mut var_y = 0.0_f64;
    for y in 0..size {
        for x in 0..size {
            let lum = luma(pixel_at(rgba, size, x, y));
            if lum > threshold {
                let w = f64::from(lum - threshold);
                let dx = f64::from(x) - mean_x;
                let dy = f64::from(y) - mean_y;
                var_x += w * dx * dx;
                var_y += w * dy * dy;
            }
        }
    }
    (var_x / sum_w, var_y / sum_w, count)
}

#[test]
fn anisotropy_elongates_metallic_specular_along_tangent_and_rotates_with_angle() {
    let mut renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let size = 128_u32;
    let mut input = RenderPassInput::new(size, size);
    input.camera = ortho_sphere_camera();
    input.lighting = LightingConfig {
        key_light_direction: [0.0, 0.0, 1.0],
        key_light_color: [1.0, 1.0, 1.0],
        key_light_intensity: 2.2,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 0.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
    };

    let base_metal = PbrMaterial::default()
        .with_base_color([0.92, 0.92, 0.94, 1.0])
        .with_metallic(1.0)
        .with_roughness(0.32);

    // rotation = 0：高光沿切线 T（水平 X 轴）显著拉长。
    let aniso_horiz = base_metal.with_anisotropy(AnisotropyExtension::new(0.85, 0.0));
    renderer
        .upload_mesh(build_uv_sphere(36, 56, 0.95, aniso_horiz))
        .expect("upload horizontal anisotropic sphere");
    let img_0 = renderer
        .render_rgba8(&input)
        .expect("render horizontal anisotropic sphere");

    // rotation = PI/2：高光旋转 90 度，沿副切线 B（垂直 Y 轴）显著拉长。
    let aniso_vert = base_metal.with_anisotropy(AnisotropyExtension::new(0.85, FRAC_PI_2));
    renderer
        .upload_mesh(build_uv_sphere(36, 56, 0.95, aniso_vert))
        .expect("upload vertical anisotropic sphere");
    let img_90 = renderer
        .render_rgba8(&input)
        .expect("render vertical anisotropic sphere");

    let (vx0, vy0, c0) = highlight_axis_variances(&img_0, size, 45.0);
    let (vx90, vy90, c90) = highlight_axis_variances(&img_90, size, 45.0);

    assert!(
        vx0 > vy0 * 1.8,
        "rotation=0 anisotropic highlight must be horizontally elongated: var_x={vx0:.2}, var_y={vy0:.2}, count={c0}"
    );
    assert!(
        vy90 > vx90 * 1.8,
        "rotation=PI/2 anisotropic highlight must be vertically elongated: var_x={vx90:.2}, var_y={vy90:.2}, count={c90}"
    );
}
