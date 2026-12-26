import unbound.bindless;
import unbound.camera;

struct VfxSimulatePushConstants {
    uint dead_list_handle;
    uint alive_curr_handle;
    uint alive_next_handle;
    uint alive_alpha_handle;
    uint alive_additive_handle;
    uint particle_state_handle;
    uint counters_handle;
    uint bucket_counters_handle;
    float dt;
    float gravity_x;
    float gravity_y;
    float gravity_z;
    float drag;
    uint max_particles;
    uint depth_collision_enabled;
    uint depth_tex_handle;
    uint camera_buffer_handle;
    uint depth_sampler_handle;
    float collision_restitution;
    float collision_thickness;
};

[[vk::push_constant]]
ConstantBuffer<VfxSimulatePushConstants> pc;

[[vk::binding(0, 0)]]
Texture2D bindless_textures[];

[[vk::binding(1, 0)]]
SamplerState bindless_samplers[];

[[vk::binding(2, 0)]]
RWByteAddressBuffer bindless_storage_buffers[];

float4x4 load_mat4_col_major(RWByteAddressBuffer buf, uint byte_offset) {
    float4 c0 = asfloat(buf.Load4(byte_offset));
    float4 c1 = asfloat(buf.Load4(byte_offset + 16u));
    float4 c2 = asfloat(buf.Load4(byte_offset + 32u));
    float4 c3 = asfloat(buf.Load4(byte_offset + 48u));
    return transpose(float4x4(c0, c1, c2, c3));
}

CameraUniform load_camera_uniform(RWByteAddressBuffer buf) {
    CameraUniform cam;
    cam.view_proj = load_mat4_col_major(buf, 0u);
    cam.view = load_mat4_col_major(buf, 64u);
    cam.inv_view_proj = load_mat4_col_major(buf, 128u);
    cam.camera_pos_exposure = asfloat(buf.Load4(192u));
    cam.clip_and_viewport = asfloat(buf.Load4(208u));
    cam.unjittered_view_proj = load_mat4_col_major(buf, 224u);
    cam.prev_view_proj = load_mat4_col_major(buf, 288u);
    float4 jitter = asfloat(buf.Load4(352u));
    cam.jitter_offset = jitter.xy;
    cam.prev_jitter_offset = jitter.zw;
    uint4 meta = buf.Load4(368u);
    cam.frame_index = meta.x;
    cam.history_flags = meta.y;
    cam._pad_history = meta.zw;
    return cam;
}

float sanitize_finite(float value, float fallback) {
    return (isnan(value) || isinf(value)) ? fallback : value;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (!is_valid_handle(pc.dead_list_handle)
        || !is_valid_handle(pc.alive_curr_handle)
        || !is_valid_handle(pc.alive_next_handle)
        || !is_valid_handle(pc.alive_alpha_handle)
        || !is_valid_handle(pc.alive_additive_handle)
        || !is_valid_handle(pc.particle_state_handle)
        || !is_valid_handle(pc.counters_handle)
        || !is_valid_handle(pc.bucket_counters_handle)) {
        return;
    }

    RWByteAddressBuffer counters =
        bindless_storage_buffers[NonUniformResourceIndex(pc.counters_handle)];
    uint alive_curr = min(counters.Load(4u), pc.max_particles);
    uint gid = dtid.x;
    if (gid >= alive_curr) {
        return;
    }

    RWByteAddressBuffer alive_curr_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.alive_curr_handle)];
    uint particle_idx = alive_curr_buf.Load(gid * 4u);
    if (particle_idx >= pc.max_particles) {
        return;
    }

    RWByteAddressBuffer particle_state =
        bindless_storage_buffers[NonUniformResourceIndex(pc.particle_state_handle)];
    uint offset = particle_idx * 64u;

    float4 pos_age = asfloat(particle_state.Load4(offset));
    float4 vel_life = asfloat(particle_state.Load4(offset + 16u));
    uint4 size_rot_bits = particle_state.Load4(offset + 48u);

    float dt = clamp(sanitize_finite(pc.dt, 0.0), 0.0, 0.1);
    float age = sanitize_finite(pos_age.w, 0.0) + dt;
    float lifetime = sanitize_finite(vel_life.w, 0.0);

    if (age >= lifetime || lifetime <= 0.0 || isnan(age) || isinf(age)) {
        RWByteAddressBuffer dead_list =
            bindless_storage_buffers[NonUniformResourceIndex(pc.dead_list_handle)];
        uint dead_slot = 0u;
        counters.InterlockedAdd(0u, 1u, dead_slot);
        if (dead_slot < pc.max_particles) {
            dead_list.Store(dead_slot * 4u, particle_idx);
        }
        return;
    }

    float3 pos = float3(
        sanitize_finite(pos_age.x, 0.0),
        sanitize_finite(pos_age.y, 0.0),
        sanitize_finite(pos_age.z, 0.0)
    );
    float3 vel = float3(
        sanitize_finite(vel_life.x, 0.0),
        sanitize_finite(vel_life.y, 0.0),
        sanitize_finite(vel_life.z, 0.0)
    );

    float3 gravity = float3(
        sanitize_finite(pc.gravity_x, 0.0),
        sanitize_finite(pc.gravity_y, 0.0),
        sanitize_finite(pc.gravity_z, 0.0)
    );
    float drag_factor = exp(-max(sanitize_finite(pc.drag, 0.0), 0.0) * dt);
    vel = (vel + gravity * dt) * drag_factor;
    float3 next_pos = pos + vel * dt;

    if (pc.depth_collision_enabled != 0u
        && is_valid_handle(pc.depth_tex_handle)
        && is_valid_handle(pc.depth_sampler_handle)
        && is_valid_handle(pc.camera_buffer_handle)) {
        RWByteAddressBuffer cam_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.camera_buffer_handle)];
        CameraUniform cam = load_camera_uniform(cam_buf);
        float4 clip = world_to_clip(cam, next_pos);
        if (clip.w > 1e-5) {
            float3 ndc = clip.xyz / clip.w;
            float2 uv = ndc_to_uv(ndc.xy);
            if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0
                && ndc.z > 0.0 && ndc.z < 1.0) {
                float scene_raw_z = bindless_textures[NonUniformResourceIndex(pc.depth_tex_handle)]
                    .SampleLevel(
                        bindless_samplers[NonUniformResourceIndex(pc.depth_sampler_handle)],
                        uv,
                        0.0
                    ).r;
                if (scene_raw_z > 1e-6) {
                    float scene_linear_z = linearize_reverse_z_depth(cam, scene_raw_z);
                    float particle_linear_z = linearize_reverse_z_depth(cam, ndc.z);
                    float penetration = particle_linear_z - scene_linear_z;
                    float thickness = max(sanitize_finite(pc.collision_thickness, 0.5), 1e-3);
                    if (penetration > 0.0 && penetration < thickness) {
                        float2 inv_vp = 1.0 / max(cam.clip_and_viewport.zw, float2(1.0, 1.0));
                        float2 uv_rx = saturate(uv + float2(inv_vp.x, 0.0));
                        float2 uv_ry = saturate(uv + float2(0.0, inv_vp.y));
                        float z_rx = bindless_textures[NonUniformResourceIndex(pc.depth_tex_handle)]
                            .SampleLevel(
                                bindless_samplers[NonUniformResourceIndex(pc.depth_sampler_handle)],
                                uv_rx,
                                0.0
                            ).r;
                        float z_ry = bindless_textures[NonUniformResourceIndex(pc.depth_tex_handle)]
                            .SampleLevel(
                                bindless_samplers[NonUniformResourceIndex(pc.depth_sampler_handle)],
                                uv_ry,
                                0.0
                            ).r;
                        float3 p0 = reconstruct_world_pos(cam, uv, scene_raw_z);
                        float3 px = reconstruct_world_pos(cam, uv_rx, z_rx);
                        float3 py = reconstruct_world_pos(cam, uv_ry, z_ry);
                        float3 raw_n = cross(px - p0, py - p0);
                        float n_len = length(raw_n);
                        float3 normal = (n_len > 1e-5)
                            ? (raw_n / n_len)
                            : view_direction(cam, next_pos);
                        if (dot(normal, vel) > 0.0) {
                            normal = -normal;
                        }
                        float restitution = clamp(sanitize_finite(pc.collision_restitution, 0.5), 0.0, 1.0);
                        vel = reflect(vel, normal) * restitution;
                        next_pos = pos;
                    }
                }
            }
        }
    }

    float4 out_pos_age = float4(
        sanitize_finite(next_pos.x, pos.x),
        sanitize_finite(next_pos.y, pos.y),
        sanitize_finite(next_pos.z, pos.z),
        age
    );
    float4 out_vel_life = float4(
        sanitize_finite(vel.x, 0.0),
        sanitize_finite(vel.y, 0.0),
        sanitize_finite(vel.z, 0.0),
        lifetime
    );

    particle_state.Store4(offset, asuint(out_pos_age));
    particle_state.Store4(offset + 16u, asuint(out_vel_life));

    RWByteAddressBuffer alive_next_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.alive_next_handle)];
    uint next_slot = 0u;
    counters.InterlockedAdd(8u, 1u, next_slot);
    if (next_slot < pc.max_particles) {
        alive_next_buf.Store(next_slot * 4u, particle_idx);
    }

    RWByteAddressBuffer bucket_counters =
        bindless_storage_buffers[NonUniformResourceIndex(pc.bucket_counters_handle)];
    uint blend_mode = size_rot_bits.z & 1u;
    if (blend_mode == 0u) {
        RWByteAddressBuffer alive_alpha =
            bindless_storage_buffers[NonUniformResourceIndex(pc.alive_alpha_handle)];
        uint alpha_slot = 0u;
        bucket_counters.InterlockedAdd(0u, 1u, alpha_slot);
        if (alpha_slot < pc.max_particles) {
            alive_alpha.Store(alpha_slot * 4u, particle_idx);
        }
    } else {
        RWByteAddressBuffer alive_additive =
            bindless_storage_buffers[NonUniformResourceIndex(pc.alive_additive_handle)];
        uint add_slot = 0u;
        bucket_counters.InterlockedAdd(4u, 1u, add_slot);
        if (add_slot < pc.max_particles) {
            alive_additive.Store(add_slot * 4u, particle_idx);
        }
    }
}
