use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use unbound_3d_pipelines::sh9::{
    GpuSh9Probe, GpuSh9VolumeDesc, SH9_VOLUME_FLAG_ENABLED, SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY,
    Sh9VolumeDescInput, Sh9VolumeValidationError,
};
use unbound_3d_pipelines::sh9_bake::{
    bake_sh9_probe_from_cubemap_faces, bake_sh9_probe_from_radiance_fn, bake_sh9_volume_cpu,
    sample_sh9_volume_cpu, sample_sh9_volumes_multi_cpu, upload_sh9_volume,
};
use unbound_3d_render::{
    BindlessPoolConfig, HeadlessDevice, ShaderStage, SlangOptimizationLevel, SlangcCompileRequest,
    SlangcToolchain, VulkanBindlessPool, builtin_slang_module_root,
};

const PI: f32 = core::f32::consts::PI;
const SURFACE_FLAG_RECEIVE_IBL: u32 = 1 << 3;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn slangc_is_required() -> bool {
    std::env::var("UNBOUND_REQUIRE_SLANGC")
        .map(|value| {
            let trimmed = value.trim();
            !trimmed.is_empty() && trimmed != "0"
        })
        .unwrap_or(false)
}

fn discover_slangc_or_skip() -> Option<SlangcToolchain> {
    match SlangcToolchain::discover() {
        Ok(toolchain) => Some(toolchain),
        Err(err) if slangc_is_required() => {
            panic!("UNBOUND_REQUIRE_SLANGC is set, but SlangcToolchain::discover() failed: {err}");
        }
        Err(_) => None,
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct EvalParamsGpu {
    volume: GpuSh9VolumeDesc,
    sky_fallback: GpuSh9Probe,
    query_count: u32,
    raw_probe_handle: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct EvalQueryGpu {
    world_pos: [f32; 3],
    shading_flags: u32,
    world_normal: [f32; 3],
    _pad: f32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct EvalOutputGpu {
    irradiance: [f32; 4],
    pbr_diffuse: [f32; 4],
    ambient_l0: [f32; 4],
    dominant_dir: [f32; 4],
    toon_color: [f32; 4],
    raw_probe: GpuSh9Probe,
}

const TEST_SHADER_SLANG: &str = r#"
import unbound.gi;
import unbound.gi_sh9_volume;
import unbound.toon_shading;

struct EvalParams {
    GpuSh9VolumeDesc volume;
    GpuSh9Probe sky_fallback;
    uint query_count;
    uint raw_probe_handle;
    uint _pad0;
    uint _pad1;
};

struct EvalQuery {
    float3 world_pos;
    uint shading_flags;
    float3 world_normal;
    float _pad;
};

struct EvalOutput {
    float4 irradiance;
    float4 pbr_diffuse;
    float4 ambient_l0;
    float4 dominant_dir;
    float4 toon_color;
    GpuSh9Probe raw_probe;
};

[[vk::binding(2, 0)]]
StructuredBuffer<GpuSh9Probe> bindless_sh9_probes[];

[[vk::binding(0, 1)]]
StructuredBuffer<EvalParams> g_params;

[[vk::binding(1, 1)]]
StructuredBuffer<EvalQuery> g_queries;

[[vk::binding(2, 1)]]
RWStructuredBuffer<EvalOutput> g_outputs;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    EvalParams params = g_params[0];
    uint idx = gid.x;
    if (idx >= params.query_count) {
        return;
    }

    EvalQuery q = g_queries[idx];
    GpuSh9Probe sampled = sample_sh9_volume(
        params.volume,
        bindless_sh9_probes[NonUniformResourceIndex(params.volume.probe_buffer_handle)],
        q.world_pos,
        q.world_normal,
        params.sky_fallback
    );

    float3 irr = eval_sh9_irradiance(sampled, q.world_normal);
    float3 pbr_diff = irr * (1.0 / GI_PI);
    float3 amb_l0 = eval_sh9_ambient_l0(sampled);
    float3 dom_dir = eval_sh9_dominant_direction_with_fallback(sampled, float3(0.0, 1.0, 0.0));

    // Construct a clean Toon material facing away from the directional light so ambient dominates.
    ToonMaterialParams mat;
    mat.base_color = float4(1.0, 1.0, 1.0, 1.0);
    mat.shadow_tint_and_bands = float4(0.0, 0.0, 0.0, 2.0);
    mat.cel_and_specular_params = float4(0.5, 0.05, 0.02, 0.02);
    mat.specular_color_intensity = float4(0.0, 0.0, 0.0, 0.0);
    mat.rim_color_intensity = float4(0.0, 0.0, 0.0, 0.0);
    mat.rim_params = float4(4.0, 0.6, 0.1, 0.0);
    mat.outline_color = float4(0.0, 0.0, 0.0, 1.0);
    mat.outline_params = float4(0.0, 0.0, 0.0, 0.0);
    mat.reception_weights = float4(1.0, 1.0, 0.0, asfloat(q.shading_flags));

    float3 sun_dir = float3(0.0, 1.0, 0.0);
    float3 sun_radiance = float3(0.1, 0.1, 0.1);
    float3 default_ambient = max(sun_radiance * 0.22, float3(0.08, 0.08, 0.10));
    float3 ambient_radiance = eval_toon_sh9_ambient(sampled, q.shading_flags, default_ambient);

    float3 toon_rgb = toon_shade_directional(
        mat,
        q.world_normal,
        float3(0.0, 0.0, 1.0),
        sun_dir,
        sun_radiance,
        ambient_radiance,
        1.0,
        1.0
    );

    EvalOutput out_val;
    out_val.irradiance = float4(irr, sampled.rgb_l2_8_validity.w);
    out_val.pbr_diffuse = float4(pbr_diff, 0.0);
    out_val.ambient_l0 = float4(amb_l0, 0.0);
    out_val.dominant_dir = float4(dom_dir, 0.0);
    out_val.toon_color = float4(toon_rgb, 0.0);
    out_val.raw_probe = bindless_sh9_probes[NonUniformResourceIndex(params.raw_probe_handle)][0];
    g_outputs[idx] = out_val;
}
"#;

struct HostBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    byte_len: usize,
}

impl HostBuffer {
    fn new(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        byte_len: usize,
        initial_data: Option<&[u8]>,
    ) -> Self {
        let alloc_len = byte_len.max(16);
        let buffer_info = vk::BufferCreateInfo::default()
            .size(alloc_len as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe {
            device
                .create_buffer(&buffer_info, None)
                .expect("create host storage buffer")
        };
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let memory_type_index = (0..mem_props.memory_type_count)
            .find(|&idx| {
                let type_ok = (req.memory_type_bits & (1u32 << idx)) != 0;
                let props_ok = mem_props.memory_types[idx as usize]
                    .property_flags
                    .contains(wanted);
                type_ok && props_ok
            })
            .expect("find host-visible coherent memory type");
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(memory_type_index);
        let memory = unsafe {
            device
                .allocate_memory(&alloc_info, None)
                .expect("allocate host buffer memory")
        };
        unsafe {
            device
                .bind_buffer_memory(buffer, memory, 0)
                .expect("bind host buffer memory");
        }
        if let Some(bytes) = initial_data {
            unsafe {
                let ptr = device
                    .map_memory(memory, 0, alloc_len as u64, vk::MemoryMapFlags::empty())
                    .expect("map host buffer");
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
                device.unmap_memory(memory);
            }
        }
        Self {
            buffer,
            memory,
            byte_len,
        }
    }

    fn read_bytes(&self, device: &ash::Device) -> Vec<u8> {
        let mut out = vec![0u8; self.byte_len];
        unsafe {
            let ptr = device
                .map_memory(
                    self.memory,
                    0,
                    self.byte_len as u64,
                    vk::MemoryMapFlags::empty(),
                )
                .expect("map host buffer for readback");
            core::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), self.byte_len);
            device.unmap_memory(self.memory);
        }
        out
    }

    fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

fn compile_sh9_test_shader_spirv() -> Option<Vec<u32>> {
    let toolchain = discover_slangc_or_skip()?;
    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_dir = std::env::temp_dir().join(format!(
        "unbound_3d_sh9_test_{}_{}",
        std::process::id(),
        unique
    ));
    std::fs::create_dir_all(&temp_dir).expect("create temp shader dir");
    let source_path = temp_dir.join("sh9_eval_test.comp.slang");
    std::fs::write(&source_path, TEST_SHADER_SLANG).expect("write temp slang shader");

    let req = SlangcCompileRequest {
        source_path,
        entry_point: "main".to_owned(),
        stage: ShaderStage::Compute,
        source_label: "sh9_eval_test.comp".to_owned(),
        include_dirs: vec![builtin_slang_module_root()],
        defines: Vec::new(),
        optimization: SlangOptimizationLevel::Default,
        validate_spirv: false,
    };
    let compiled = toolchain
        .compile_to_module(&req)
        .expect("compile sh9_eval_test.comp.slang");
    let _ = std::fs::remove_dir_all(&temp_dir);
    assert!(
        !compiled.module.spirv_words.is_empty(),
        "compiled SPIR-V must be non-empty"
    );
    Some(compiled.module.spirv_words)
}

fn run_lavapipe_sh9_eval(
    device: &HeadlessDevice,
    pool: &VulkanBindlessPool,
    spirv_words: &[u32],
    params: &EvalParamsGpu,
    queries: &[EvalQueryGpu],
) -> Vec<EvalOutputGpu> {
    let ctx = device.device_context();
    let vk_dev = &ctx.device;
    let mem_props = &ctx.memory_properties;

    let params_buf = HostBuffer::new(
        vk_dev,
        mem_props,
        core::mem::size_of::<EvalParamsGpu>(),
        Some(bytemuck::bytes_of(params)),
    );
    let queries_buf = HostBuffer::new(
        vk_dev,
        mem_props,
        core::mem::size_of_val(queries),
        Some(bytemuck::cast_slice(queries)),
    );
    let output_bytes = core::mem::size_of::<EvalOutputGpu>() * queries.len();
    let outputs_buf = HostBuffer::new(vk_dev, mem_props, output_bytes, None);

    let set1_bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let set1_layout = unsafe {
        vk_dev
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set1_bindings),
                None,
            )
            .expect("create set1 descriptor set layout")
    };
    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(3)];
    let desc_pool = unsafe {
        vk_dev
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .expect("create set1 descriptor pool")
    };
    let set1_layouts = [set1_layout];
    let set1 = unsafe {
        vk_dev
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&set1_layouts),
            )
            .expect("allocate set1 descriptor set")[0]
    };

    let info_params = [vk::DescriptorBufferInfo::default()
        .buffer(params_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let info_queries = [vk::DescriptorBufferInfo::default()
        .buffer(queries_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let info_outputs = [vk::DescriptorBufferInfo::default()
        .buffer(outputs_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set1)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_params),
        vk::WriteDescriptorSet::default()
            .dst_set(set1)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_queries),
        vk::WriteDescriptorSet::default()
            .dst_set(set1)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_outputs),
    ];
    unsafe {
        vk_dev.update_descriptor_sets(&writes, &[]);
    }

    let shader_module = unsafe {
        vk_dev
            .create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(spirv_words),
                None,
            )
            .expect("create compute shader module")
    };
    let pipeline_layouts = [pool.descriptor_set_layout(), set1_layout];
    let pipeline_layout = unsafe {
        vk_dev
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&pipeline_layouts),
                None,
            )
            .expect("create compute pipeline layout")
    };
    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader_module)
        .name(c"main");
    let pipeline_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(pipeline_layout)];
    let pipeline = unsafe {
        vk_dev
            .create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
            .expect("create compute pipeline")[0]
    };

    let bindless_set = pool.descriptor_set();
    let group_count = queries.len() as u32;
    device
        .submit_one_time(|cmd| {
            unsafe {
                vk_dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                vk_dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline_layout,
                    0,
                    &[bindless_set, set1],
                    &[],
                );
                vk_dev.cmd_dispatch(cmd, group_count, 1, 1);

                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                let dep = vk::DependencyInfo::default().memory_barriers(&barrier);
                vk_dev.cmd_pipeline_barrier2(cmd, &dep);
            }
            Ok(())
        })
        .expect("submit SH9 compute evaluation");

    let raw_bytes = outputs_buf.read_bytes(vk_dev);
    let mut results = Vec::with_capacity(queries.len());
    let stride = core::mem::size_of::<EvalOutputGpu>();
    for i in 0..queries.len() {
        let item: EvalOutputGpu =
            bytemuck::pod_read_unaligned(&raw_bytes[i * stride..(i + 1) * stride]);
        results.push(item);
    }

    unsafe {
        vk_dev.destroy_pipeline(pipeline, None);
        vk_dev.destroy_pipeline_layout(pipeline_layout, None);
        vk_dev.destroy_shader_module(shader_module, None);
        vk_dev.destroy_descriptor_pool(desc_pool, None);
        vk_dev.destroy_descriptor_set_layout(set1_layout, None);
    }
    params_buf.destroy(vk_dev);
    queries_buf.destroy(vk_dev);
    outputs_buf.destroy(vk_dev);

    results
}

#[test]
fn sh9_layout_and_constant_field_energy_conservation() {
    assert_eq!(core::mem::size_of::<GpuSh9Probe>(), 112);
    assert_eq!(core::mem::align_of::<GpuSh9Probe>(), 16);
    assert_eq!(core::mem::size_of::<GpuSh9VolumeDesc>(), 64);
    assert_eq!(core::mem::align_of::<GpuSh9VolumeDesc>(), 16);

    let Some(spirv) = compile_sh9_test_shader_spirv() else {
        return;
    };
    let device = HeadlessDevice::new().expect("create HeadlessDevice");
    let mut pool = VulkanBindlessPool::new(
        device.device_context().clone(),
        BindlessPoolConfig::standard(),
    )
    .expect("create VulkanBindlessPool");

    let mut seq = [0.0_f32; 28];
    for (i, slot) in seq.iter_mut().enumerate() {
        *slot = (i + 1) as f32;
    }
    let sentinel_probe = GpuSh9Probe::from_raw_array(seq);
    let sentinel_handle = pool
        .create_storage_buffer_from_slice(&[sentinel_probe])
        .expect("upload sentinel probe");

    let const_rad = [0.4_f32, 0.7, 1.0];
    let baked = bake_sh9_probe_from_radiance_fn(32, |_| const_rad);
    assert!(baked.is_finite());

    let face_pixels = vec![const_rad; 16 * 16];
    let faces = [
        face_pixels.as_slice(),
        face_pixels.as_slice(),
        face_pixels.as_slice(),
        face_pixels.as_slice(),
        face_pixels.as_slice(),
        face_pixels.as_slice(),
    ];
    let baked_from_faces =
        bake_sh9_probe_from_cubemap_faces(16, &faces).expect("project cubemap faces");
    assert!((baked_from_faces.eval_ambient_l0().x - const_rad[0]).abs() < 1e-3);

    let input = Sh9VolumeDescInput {
        aabb_min: [-1.0, -1.0, -1.0],
        aabb_max: [1.0, 1.0, 1.0],
        grid_dims: [2, 2, 2],
        blend_distance: 0.0,
        priority: 0,
        probe_offset: 0,
        probe_buffer_handle: 0,
        flags: SH9_VOLUME_FLAG_ENABLED | SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY,
    };
    let uploaded = upload_sh9_volume(&mut pool, &input, &[baked; 8]).expect("upload constant grid");

    let normals = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let queries: Vec<EvalQueryGpu> = normals
        .iter()
        .map(|&n| EvalQueryGpu {
            world_pos: [0.0, 0.0, 0.0],
            shading_flags: SURFACE_FLAG_RECEIVE_IBL,
            world_normal: n,
            _pad: 0.0,
        })
        .collect();
    let params = EvalParamsGpu {
        volume: uploaded.desc,
        sky_fallback: GpuSh9Probe::uniform_radiance([0.0, 0.0, 0.0]),
        query_count: queries.len() as u32,
        raw_probe_handle: sentinel_handle.raw(),
        _pad0: 0,
        _pad1: 0,
    };

    let outputs = run_lavapipe_sh9_eval(&device, &pool, &spirv, &params, &queries);
    assert_eq!(outputs[0].raw_probe.to_raw_array(), seq);

    for (idx, out) in outputs.iter().enumerate() {
        for c in 0..3 {
            let expected_irr = PI * const_rad[c];
            assert!(
                (out.irradiance[c] - expected_irr).abs() < 1e-3,
                "normal {idx} ch {c}: irradiance expected {expected_irr}, got {}",
                out.irradiance[c]
            );
            assert!(
                (out.pbr_diffuse[c] - const_rad[c]).abs() < 1e-3,
                "normal {idx} ch {c}: PBR diffuse expected {}, got {}",
                const_rad[c],
                out.pbr_diffuse[c]
            );
            assert!(
                (out.ambient_l0[c] - const_rad[c]).abs() < 1e-3,
                "normal {idx} ch {c}: L0 ambient expected {}, got {}",
                const_rad[c],
                out.ambient_l0[c]
            );
        }
    }

    for target_dir in [Vec3::X, Vec3::Y] {
        let dir_probe = bake_sh9_probe_from_radiance_fn(32, |d| {
            let lobe = d.dot(target_dir).max(0.0).powi(12);
            [lobe * 8.0, lobe * 8.0, lobe * 8.0]
        });
        let dom = dir_probe.eval_dominant_direction();
        assert!(
            dom.dot(target_dir) > 0.99,
            "dominant direction expected {target_dir:?}, got {dom:?}"
        );
        for n in normals {
            let irr = dir_probe.eval_irradiance(Vec3::from_array(n));
            assert!(irr.x >= 0.0 && irr.y >= 0.0 && irr.z >= 0.0);
            assert!(irr.is_finite());
        }
        let deringed = dir_probe.apply_hanning_deringing(4.0);
        assert!(deringed.is_finite());
    }

    uploaded.destroy(&mut pool).expect("destroy volume");
    pool.destroy_storage_buffer(sentinel_handle)
        .expect("destroy sentinel");
    let generation = pool.advance_generation();
    let _ = pool.reclaim(generation).expect("reclaim");
    pool.destroy();
}

#[test]
fn sh9_grid_trilinear_and_anti_leak_validity() {
    let Some(spirv) = compile_sh9_test_shader_spirv() else {
        return;
    };
    let device = HeadlessDevice::new().expect("create HeadlessDevice");
    let mut pool = VulkanBindlessPool::new(
        device.device_context().clone(),
        BindlessPoolConfig::standard(),
    )
    .expect("create VulkanBindlessPool");

    let input = Sh9VolumeDescInput {
        aabb_min: [-1.0, -1.0, -1.0],
        aabb_max: [1.0, 1.0, 1.0],
        grid_dims: [2, 2, 2],
        blend_distance: 0.0,
        priority: 0,
        probe_offset: 0,
        probe_buffer_handle: 0,
        flags: SH9_VOLUME_FLAG_ENABLED | SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY,
    };

    let (desc_cpu, probes) = bake_sh9_volume_cpu(&input, |_pos, [ix, _iy, _iz]| {
        if ix == 0 {
            GpuSh9Probe::uniform_radiance([1.0, 0.0, 0.0])
        } else {
            GpuSh9Probe::uniform_radiance([0.0, 0.0, 1.0])
        }
    })
    .expect("bake red-blue 2x2x2 grid");

    let uploaded = upload_sh9_volume(&mut pool, &input, &probes).expect("upload red-blue grid");
    let sky = GpuSh9Probe::uniform_radiance([0.0, 1.0, 0.0]);

    let xs = [-1.0_f32, -0.5, 0.0, 0.5, 1.0];
    let queries: Vec<EvalQueryGpu> = xs
        .iter()
        .map(|&x| EvalQueryGpu {
            world_pos: [x, 0.0, 0.0],
            shading_flags: SURFACE_FLAG_RECEIVE_IBL,
            world_normal: [0.0, 1.0, 0.0],
            _pad: 0.0,
        })
        .collect();
    let params = EvalParamsGpu {
        volume: uploaded.desc,
        sky_fallback: sky,
        query_count: queries.len() as u32,
        raw_probe_handle: uploaded.probe_buffer.raw(),
        _pad0: 0,
        _pad1: 0,
    };

    let outputs = run_lavapipe_sh9_eval(&device, &pool, &spirv, &params, &queries);

    let center = outputs[2].pbr_diffuse;
    assert!(
        (center[0] - 0.5).abs() < 1e-2 && center[1].abs() < 1e-3 && (center[2] - 0.5).abs() < 1e-2,
        "center trilinear expected ~(0.5, 0.0, 0.5), got {center:?}"
    );

    for i in 0..xs.len() {
        let cpu_sampled =
            sample_sh9_volume_cpu(&desc_cpu, &probes, Vec3::new(xs[i], 0.0, 0.0), Vec3::Y, sky);
        let cpu_diff = cpu_sampled.eval_irradiance(Vec3::Y) / PI;
        assert!(
            (outputs[i].pbr_diffuse[0] - cpu_diff.x).abs() < 1e-3
                && (outputs[i].pbr_diffuse[2] - cpu_diff.z).abs() < 1e-3,
            "GPU/CPU trilinear mismatch at x={}: gpu={:?}, cpu={cpu_diff:?}",
            xs[i],
            outputs[i].pbr_diffuse
        );
        if i > 0 {
            assert!(outputs[i].pbr_diffuse[0] < outputs[i - 1].pbr_diffuse[0]);
            assert!(outputs[i].pbr_diffuse[2] > outputs[i - 1].pbr_diffuse[2]);
        }
    }

    let mut anti_leak_probes = probes;
    let invalid_idx = desc_cpu.probe_index(1, 1, 1).expect("corner (1,1,1)");
    anti_leak_probes[invalid_idx] =
        GpuSh9Probe::uniform_radiance([0.0, 10.0, 0.0]).with_validity(0.0);
    let uploaded_anti =
        upload_sh9_volume(&mut pool, &input, &anti_leak_probes).expect("upload anti-leak grid");

    let near_invalid_query = [EvalQueryGpu {
        world_pos: [0.85, 0.85, 0.85],
        shading_flags: SURFACE_FLAG_RECEIVE_IBL,
        world_normal: [0.0, 1.0, 0.0],
        _pad: 0.0,
    }];
    let anti_params = EvalParamsGpu {
        volume: uploaded_anti.desc,
        sky_fallback: sky,
        query_count: 1,
        raw_probe_handle: uploaded_anti.probe_buffer.raw(),
        _pad0: 0,
        _pad1: 0,
    };
    let anti_out = run_lavapipe_sh9_eval(&device, &pool, &spirv, &anti_params, &near_invalid_query);
    assert!(
        anti_out[0].pbr_diffuse[1] < 1e-4,
        "invalid probe (validity=0.0) leaked green light: {:?}",
        anti_out[0].pbr_diffuse
    );

    uploaded.destroy(&mut pool).expect("destroy grid 1");
    uploaded_anti.destroy(&mut pool).expect("destroy grid 2");
    let generation = pool.advance_generation();
    let _ = pool.reclaim(generation).expect("reclaim");
    pool.destroy();
}

#[test]
fn sh9_pbr_toon_parity_and_receive_ibl_gate() {
    let Some(spirv) = compile_sh9_test_shader_spirv() else {
        return;
    };
    let device = HeadlessDevice::new().expect("create HeadlessDevice");
    let mut pool = VulkanBindlessPool::new(
        device.device_context().clone(),
        BindlessPoolConfig::standard(),
    )
    .expect("create VulkanBindlessPool");

    let ground_bounce_probe = bake_sh9_probe_from_radiance_fn(32, |dir| {
        if dir.y < 0.0 {
            [1.4, 0.45, 0.12]
        } else {
            [0.12, 0.16, 0.28]
        }
    });

    let input = Sh9VolumeDescInput {
        aabb_min: [-2.0, -2.0, -2.0],
        aabb_max: [2.0, 2.0, 2.0],
        grid_dims: [2, 2, 2],
        blend_distance: 0.0,
        priority: 0,
        probe_offset: 0,
        probe_buffer_handle: 0,
        flags: SH9_VOLUME_FLAG_ENABLED | SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY,
    };
    let uploaded = upload_sh9_volume(&mut pool, &input, &[ground_bounce_probe; 8])
        .expect("upload ground-bounce volume");

    let shadow_normals = [
        [0.0, -1.0, 0.0],
        [0.4, -0.8, 0.4472],
        [-0.4, -0.8, 0.4472],
        [0.0, -0.7, -0.7141],
    ];

    let mut queries = Vec::new();
    for &n in &shadow_normals {
        queries.push(EvalQueryGpu {
            world_pos: [0.0, 0.0, 0.0],
            shading_flags: SURFACE_FLAG_RECEIVE_IBL,
            world_normal: n,
            _pad: 0.0,
        });
        queries.push(EvalQueryGpu {
            world_pos: [0.0, 0.0, 0.0],
            shading_flags: 0,
            world_normal: n,
            _pad: 0.0,
        });
    }

    let params = EvalParamsGpu {
        volume: uploaded.desc,
        sky_fallback: GpuSh9Probe::uniform_radiance([0.05, 0.05, 0.05]),
        query_count: queries.len() as u32,
        raw_probe_handle: uploaded.probe_buffer.raw(),
        _pad0: 0,
        _pad1: 0,
    };

    let outputs = run_lavapipe_sh9_eval(&device, &pool, &spirv, &params, &queries);

    let first_toon_on = outputs[0].toon_color;
    for i in 0..shadow_normals.len() {
        let on = &outputs[i * 2];
        let off = &outputs[i * 2 + 1];

        assert!(
            on.pbr_diffuse[0] > on.pbr_diffuse[2] * 2.0,
            "PBR should absorb warm ground bounce, got {:?}",
            on.pbr_diffuse
        );
        assert!(
            on.toon_color[0] > on.toon_color[2] * 2.0,
            "Toon with RECEIVE_IBL should absorb warm bounce, got {:?}",
            on.toon_color
        );
        for c in 0..3 {
            assert!(
                (on.toon_color[c] - first_toon_on[c]).abs() < 1e-4,
                "Toon shadow ambient should stay smooth across normals, got {:?} vs {:?}",
                on.toon_color,
                first_toon_on
            );
        }
        assert!(
            (off.toon_color[0] - 0.08).abs() < 1e-3
                && (off.toon_color[1] - 0.08).abs() < 1e-3
                && (off.toon_color[2] - 0.10).abs() < 1e-3,
            "Toon without RECEIVE_IBL must fall back to default ambient, got {:?}",
            off.toon_color
        );
    }

    uploaded.destroy(&mut pool).expect("destroy volume");
    let generation = pool.advance_generation();
    let _ = pool.reclaim(generation).expect("reclaim");
    pool.destroy();
}

#[test]
fn sh9_outside_volume_sky_fallback_and_zero_weight_safety() {
    let Some(spirv) = compile_sh9_test_shader_spirv() else {
        return;
    };
    let device = HeadlessDevice::new().expect("create HeadlessDevice");
    let mut pool = VulkanBindlessPool::new(
        device.device_context().clone(),
        BindlessPoolConfig::standard(),
    )
    .expect("create VulkanBindlessPool");

    let red = GpuSh9Probe::uniform_radiance([1.0, 0.0, 0.0]);
    let sky = GpuSh9Probe::uniform_radiance([0.0, 0.6, 0.8]);

    let input = Sh9VolumeDescInput {
        aabb_min: [-1.0, -1.0, -1.0],
        aabb_max: [1.0, 1.0, 1.0],
        grid_dims: [2, 2, 2],
        blend_distance: 0.4,
        priority: 10,
        probe_offset: 0,
        probe_buffer_handle: 0,
        flags: SH9_VOLUME_FLAG_ENABLED | SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY,
    };
    let uploaded = upload_sh9_volume(&mut pool, &input, &[red; 8]).expect("upload edge-fade grid");

    let queries = [
        EvalQueryGpu {
            world_pos: [2.5, 0.0, 0.0],
            shading_flags: SURFACE_FLAG_RECEIVE_IBL,
            world_normal: [0.0, 1.0, 0.0],
            _pad: 0.0,
        },
        EvalQueryGpu {
            world_pos: [0.8, 0.0, 0.0],
            shading_flags: SURFACE_FLAG_RECEIVE_IBL,
            world_normal: [0.0, 1.0, 0.0],
            _pad: 0.0,
        },
        EvalQueryGpu {
            world_pos: [0.0, 0.0, 0.0],
            shading_flags: SURFACE_FLAG_RECEIVE_IBL,
            world_normal: [0.0, 1.0, 0.0],
            _pad: 0.0,
        },
    ];
    let params = EvalParamsGpu {
        volume: uploaded.desc,
        sky_fallback: sky,
        query_count: queries.len() as u32,
        raw_probe_handle: uploaded.probe_buffer.raw(),
        _pad0: 0,
        _pad1: 0,
    };

    let outputs = run_lavapipe_sh9_eval(&device, &pool, &spirv, &params, &queries);

    assert!(
        outputs[0].pbr_diffuse[0].abs() < 1e-3
            && (outputs[0].pbr_diffuse[1] - 0.6).abs() < 1e-3
            && (outputs[0].pbr_diffuse[2] - 0.8).abs() < 1e-3,
        "outside volume expected sky fallback, got {:?}",
        outputs[0].pbr_diffuse
    );
    assert!(
        (outputs[1].pbr_diffuse[0] - 0.5).abs() < 1e-2
            && (outputs[1].pbr_diffuse[1] - 0.3).abs() < 1e-2
            && (outputs[1].pbr_diffuse[2] - 0.4).abs() < 1e-2,
        "blend margin expected ~(0.5, 0.3, 0.4), got {:?}",
        outputs[1].pbr_diffuse
    );
    assert!(
        (outputs[2].pbr_diffuse[0] - 1.0).abs() < 1e-3
            && outputs[2].pbr_diffuse[1].abs() < 1e-3
            && outputs[2].pbr_diffuse[2].abs() < 1e-3,
        "core expected red, got {:?}",
        outputs[2].pbr_diffuse
    );

    let invalid_probes = [GpuSh9Probe::invalid(); 8];
    let uploaded_invalid =
        upload_sh9_volume(&mut pool, &input, &invalid_probes).expect("upload invalid volume");
    let deg_params = EvalParamsGpu {
        volume: uploaded_invalid.desc,
        sky_fallback: sky,
        query_count: 1,
        raw_probe_handle: uploaded_invalid.probe_buffer.raw(),
        _pad0: 0,
        _pad1: 0,
    };
    let deg_out = run_lavapipe_sh9_eval(&device, &pool, &spirv, &deg_params, &queries[2..3]);
    assert!(
        deg_out[0].irradiance.iter().all(|v| v.is_finite())
            && deg_out[0].pbr_diffuse.iter().all(|v| v.is_finite())
            && deg_out[0].ambient_l0.iter().all(|v| v.is_finite())
            && deg_out[0].toon_color.iter().all(|v| v.is_finite()),
        "degenerate all-invalid volume produced NaN/Inf: {:?}",
        deg_out[0]
    );
    assert!(
        deg_out[0].pbr_diffuse[0].abs() < 1e-3
            && (deg_out[0].pbr_diffuse[1] - 0.6).abs() < 1e-3
            && (deg_out[0].pbr_diffuse[2] - 0.8).abs() < 1e-3,
        "degenerate all-invalid volume expected sky fallback, got {:?}",
        deg_out[0].pbr_diffuse
    );

    let low_desc = GpuSh9VolumeDesc::try_from_input(&Sh9VolumeDescInput {
        aabb_min: [-4.0, -4.0, -4.0],
        aabb_max: [4.0, 4.0, 4.0],
        grid_dims: [2, 2, 2],
        blend_distance: 0.0,
        priority: 1,
        probe_offset: 0,
        probe_buffer_handle: 0,
        flags: SH9_VOLUME_FLAG_ENABLED,
    })
    .expect("low priority desc");
    let low_probes = [GpuSh9Probe::uniform_radiance([0.0, 1.0, 0.0]); 8];
    let high_probes = [red; 8];
    let multi = sample_sh9_volumes_multi_cpu(
        &[(&low_desc, &low_probes), (&uploaded.desc, &high_probes)],
        Vec3::ZERO,
        Vec3::Y,
        sky,
    );
    let multi_diff = multi.eval_irradiance(Vec3::Y) / PI;
    assert!(
        (multi_diff.x - 1.0).abs() < 1e-3 && multi_diff.y.abs() < 1e-3,
        "higher-priority volume must override lower-priority volume, got {multi_diff:?}"
    );

    let mut nan_probe = red;
    nan_probe.r_l0_l1[0] = f32::NAN;
    assert!(upload_sh9_volume(&mut pool, &input, &[nan_probe; 8]).is_err());

    let mut bad_input = input;
    bad_input.grid_dims = [0, 2, 2];
    assert!(matches!(
        GpuSh9VolumeDesc::try_from_input(&bad_input),
        Err(Sh9VolumeValidationError::ZeroGridDimension { .. })
    ));

    uploaded.destroy(&mut pool).expect("destroy valid volume");
    uploaded_invalid
        .destroy(&mut pool)
        .expect("destroy invalid volume");
    let generation = pool.advance_generation();
    let _ = pool.reclaim(generation).expect("reclaim");
    let stats = pool.stats();
    assert_eq!(stats.live_storage_buffers, 0);
    assert_eq!(stats.total_pending_retire(), 0);
    pool.destroy();
}

#[test]
fn sh9_dominant_direction_epsilon_and_desc_alias_parity() {
    const SSOT_SHADER_SLANG: &str = r#"
import unbound.gi;
import unbound.gi_sh9_volume;

struct SsotParams {
    GpuSh9VolumeDesc volume;
    uint probe_count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct SsotOutput {
    float4 dom_default;
    float4 dom_fallback;
};

[[vk::binding(0, 0)]]
StructuredBuffer<SsotParams> g_params;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuSh9Probe> g_probes;

[[vk::binding(2, 0)]]
RWStructuredBuffer<SsotOutput> g_outputs;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    SsotParams params = g_params[0];
    uint idx = gid.x;
    if (idx >= params.probe_count) {
        return;
    }

    GpuSh9VolumeDesc volume_desc = params.volume;
    float edge_w = sh9_volume_edge_weight(volume_desc, float3(0.0, 0.0, 0.0));
    GpuSh9Probe probe = g_probes[idx];
    float3 d0 = eval_sh9_dominant_direction(probe);
    float3 d1 = eval_sh9_dominant_direction_with_fallback(probe, float3(0.0, 1.0, 0.0));

    SsotOutput out_val;
    out_val.dom_default = float4(d0, edge_w);
    out_val.dom_fallback = float4(d1, SH9_DOMINANT_DIR_LEN_SQ_EPSILON);
    g_outputs[idx] = out_val;
}
"#;

    #[repr(C, align(16))]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct SsotParamsGpu {
        volume: GpuSh9VolumeDesc,
        probe_count: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C, align(16))]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    struct SsotOutputGpu {
        dom_default: [f32; 4],
        dom_fallback: [f32; 4],
    }

    let Some(toolchain) = discover_slangc_or_skip() else {
        return;
    };
    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_dir = std::env::temp_dir().join(format!(
        "unbound_3d_sh9_ssot_{}_{}",
        std::process::id(),
        unique
    ));
    std::fs::create_dir_all(&temp_dir).expect("create temp shader dir");
    let source_path = temp_dir.join("sh9_ssot_test.comp.slang");
    std::fs::write(&source_path, SSOT_SHADER_SLANG).expect("write temp ssot shader");

    let compiled = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path,
            entry_point: "main".to_owned(),
            stage: ShaderStage::Compute,
            source_label: "sh9_ssot_test.comp".to_owned(),
            include_dirs: vec![builtin_slang_module_root()],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv: false,
        })
        .expect("compile sh9_ssot_test.comp.slang");
    let _ = std::fs::remove_dir_all(&temp_dir);

    let mut drift_band_probe = GpuSh9Probe::uniform_radiance([0.5, 0.5, 0.5]);
    drift_band_probe.r_l0_l1[3] = 5e-5;
    drift_band_probe.g_l0_l1[3] = 5e-5;
    drift_band_probe.b_l0_l1[3] = 5e-5;

    let mut above_threshold_probe = GpuSh9Probe::uniform_radiance([0.5, 0.5, 0.5]);
    above_threshold_probe.r_l0_l1[3] = 2e-3;
    above_threshold_probe.g_l0_l1[3] = 2e-3;
    above_threshold_probe.b_l0_l1[3] = 2e-3;

    let zero_probe = GpuSh9Probe::uniform_radiance([0.5, 0.5, 0.5]);
    let probes = [drift_band_probe, above_threshold_probe, zero_probe];

    let volume = GpuSh9VolumeDesc::try_from_input(&Sh9VolumeDescInput {
        aabb_min: [-1.0, -1.0, -1.0],
        aabb_max: [1.0, 1.0, 1.0],
        grid_dims: [2, 2, 2],
        blend_distance: 0.5,
        priority: 0,
        probe_offset: 0,
        probe_buffer_handle: 0,
        flags: SH9_VOLUME_FLAG_ENABLED,
    })
    .expect("valid volume desc");

    let params = SsotParamsGpu {
        volume,
        probe_count: probes.len() as u32,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let device = HeadlessDevice::new().expect("create HeadlessDevice");
    let ctx = device.device_context();
    let vk_dev = &ctx.device;
    let mem_props = &ctx.memory_properties;

    let params_buf = HostBuffer::new(
        vk_dev,
        mem_props,
        core::mem::size_of::<SsotParamsGpu>(),
        Some(bytemuck::bytes_of(&params)),
    );
    let probes_buf = HostBuffer::new(
        vk_dev,
        mem_props,
        core::mem::size_of_val(&probes),
        Some(bytemuck::cast_slice(&probes)),
    );
    let outputs_buf = HostBuffer::new(
        vk_dev,
        mem_props,
        core::mem::size_of::<SsotOutputGpu>() * probes.len(),
        None,
    );

    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let set_layout = unsafe {
        vk_dev
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .expect("create ssot descriptor set layout")
    };
    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(3)];
    let desc_pool = unsafe {
        vk_dev
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .expect("create ssot descriptor pool")
    };
    let set_layouts = [set_layout];
    let set0 = unsafe {
        vk_dev
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&set_layouts),
            )
            .expect("allocate ssot descriptor set")[0]
    };

    let info_params = [vk::DescriptorBufferInfo::default()
        .buffer(params_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let info_probes = [vk::DescriptorBufferInfo::default()
        .buffer(probes_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let info_outputs = [vk::DescriptorBufferInfo::default()
        .buffer(outputs_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set0)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_params),
        vk::WriteDescriptorSet::default()
            .dst_set(set0)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_probes),
        vk::WriteDescriptorSet::default()
            .dst_set(set0)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_outputs),
    ];
    unsafe {
        vk_dev.update_descriptor_sets(&writes, &[]);
    }

    let shader_module = unsafe {
        vk_dev
            .create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&compiled.module.spirv_words),
                None,
            )
            .expect("create ssot shader module")
    };
    let pipeline_layout = unsafe {
        vk_dev
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                None,
            )
            .expect("create ssot pipeline layout")
    };
    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader_module)
        .name(c"main");
    let pipeline_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(pipeline_layout)];
    let pipeline = unsafe {
        vk_dev
            .create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
            .expect("create ssot compute pipeline")[0]
    };

    device
        .submit_one_time(|cmd| {
            unsafe {
                vk_dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                vk_dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline_layout,
                    0,
                    &[set0],
                    &[],
                );
                vk_dev.cmd_dispatch(cmd, probes.len() as u32, 1, 1);

                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                let dep = vk::DependencyInfo::default().memory_barriers(&barrier);
                vk_dev.cmd_pipeline_barrier2(cmd, &dep);
            }
            Ok(())
        })
        .expect("submit ssot compute evaluation");

    let raw_bytes = outputs_buf.read_bytes(vk_dev);
    let stride = core::mem::size_of::<SsotOutputGpu>();
    let mut outputs = Vec::with_capacity(probes.len());
    for i in 0..probes.len() {
        let item: SsotOutputGpu =
            bytemuck::pod_read_unaligned(&raw_bytes[i * stride..(i + 1) * stride]);
        outputs.push(item);
    }

    unsafe {
        vk_dev.destroy_pipeline(pipeline, None);
        vk_dev.destroy_pipeline_layout(pipeline_layout, None);
        vk_dev.destroy_shader_module(shader_module, None);
        vk_dev.destroy_descriptor_pool(desc_pool, None);
        vk_dev.destroy_descriptor_set_layout(set_layout, None);
    }
    params_buf.destroy(vk_dev);
    probes_buf.destroy(vk_dev);
    outputs_buf.destroy(vk_dev);

    for (idx, (probe, out)) in probes.iter().zip(outputs.iter()).enumerate() {
        let cpu_dom = probe.eval_dominant_direction();
        let gpu_dom = Vec3::new(out.dom_default[0], out.dom_default[1], out.dom_default[2]);
        let gpu_fb = Vec3::new(
            out.dom_fallback[0],
            out.dom_fallback[1],
            out.dom_fallback[2],
        );
        assert!(
            (gpu_dom - gpu_fb).length() < 1e-6,
            "probe {idx}: eval_sh9_dominant_direction {gpu_dom:?} != fallback {gpu_fb:?}"
        );
        assert!(
            (gpu_dom - cpu_dom).length() < 1e-5,
            "probe {idx}: GPU {gpu_dom:?} != CPU {cpu_dom:?}"
        );
        assert!(
            (out.dom_default[3] - 1.0).abs() < 1e-5,
            "probe {idx}: expected center edge_weight 1.0, got {}",
            out.dom_default[3]
        );
    }

    assert!(
        (Vec3::new(
            outputs[0].dom_default[0],
            outputs[0].dom_default[1],
            outputs[0].dom_default[2]
        ) - Vec3::Y)
            .length()
            < 1e-5
    );
    assert!(
        (Vec3::new(
            outputs[1].dom_default[0],
            outputs[1].dom_default[1],
            outputs[1].dom_default[2]
        ) - Vec3::X)
            .length()
            < 1e-5
    );
}
