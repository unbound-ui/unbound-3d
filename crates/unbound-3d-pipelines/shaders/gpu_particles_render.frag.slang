import unbound.bindless;
import unbound.camera;

struct VfxRenderPushConstants {
    uint camera_buffer_handle;
    uint alive_bucket_list_handle;
    uint particle_state_handle;
    uint depth_snapshot_tex_handle;
    uint linear_sampler_handle;
    uint froxel_tex3d_handle;
    uint froxel_sampler_handle;
    uint blend_mode;
    float froxel_near;
    float froxel_far;
    float soft_fade_scale;
    uint flags;
};

[[vk::push_constant]]
ConstantBuffer<VfxRenderPushConstants> pc;

[[vk::binding(0, 0)]]
Texture2D bindless_textures[];

[[vk::binding(1, 0)]]
SamplerState bindless_samplers[];

[[vk::binding(2, 0)]]
RWByteAddressBuffer bindless_storage_buffers[];

[[vk::binding(5, 0)]]
Texture3D bindless_textures_3d[];

struct PsInput {
    float4 sv_pos : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : TEXCOORD1;
    float soft_fade_distance : TEXCOORD2;
};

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

[shader("fragment")]
float4 main(PsInput input) : SV_Target0 {
    float4 out_color = input.color;
    float soft_fade = 1.0;
    float4 fog = float4(0.0, 0.0, 0.0, 1.0);

    if (is_valid_handle(pc.camera_buffer_handle)) {
        RWByteAddressBuffer cam_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.camera_buffer_handle)];
        CameraUniform cam = load_camera_uniform(cam_buf);
        float2 viewport = max(cam.clip_and_viewport.zw, float2(1.0, 1.0));
        float2 screen_uv = saturate(input.sv_pos.xy / viewport);
        float particle_linear_z = linearize_reverse_z_depth(cam, input.sv_pos.z);

        if ((pc.flags & 1u) != 0u
            && is_valid_handle(pc.depth_snapshot_tex_handle)
            && is_valid_handle(pc.linear_sampler_handle)) {
            float scene_raw_z = bindless_textures[NonUniformResourceIndex(pc.depth_snapshot_tex_handle)]
                .SampleLevel(
                    bindless_samplers[NonUniformResourceIndex(pc.linear_sampler_handle)],
                    screen_uv,
                    0.0
                ).r;
            float scene_linear_z = linearize_reverse_z_depth(cam, scene_raw_z);
            float fade_dist = max(input.soft_fade_distance * max(pc.soft_fade_scale, 1e-4), 1e-4);
            soft_fade = saturate((scene_linear_z - particle_linear_z) / fade_dist);
        }

        if (is_valid_handle(pc.froxel_tex3d_handle)
            && is_valid_handle(pc.froxel_sampler_handle)) {
            float safe_near = max(pc.froxel_near, 1e-4);
            float safe_far = max(pc.froxel_far, safe_near + 1e-3);
            float log_w = log(max(particle_linear_z, safe_near) / safe_near)
                / max(log(safe_far / safe_near), 1e-4);
            fog = sample_bindless_3d_lod(
                bindless_textures_3d,
                bindless_samplers,
                pc.froxel_tex3d_handle,
                pc.froxel_sampler_handle,
                float3(screen_uv, saturate(log_w)),
                0.0,
                float4(0.0, 0.0, 0.0, 1.0)
            );
        }
    }

    if (pc.blend_mode == 0u) {
        out_color.a *= soft_fade;
        out_color.rgb = out_color.rgb * fog.a + fog.rgb;
    } else {
        out_color.rgb *= soft_fade;
        out_color.rgb *= fog.a;
        out_color.a = 1.0;
    }

    out_color.x = max(sanitize_finite(out_color.x, 0.0), 0.0);
    out_color.y = max(sanitize_finite(out_color.y, 0.0), 0.0);
    out_color.z = max(sanitize_finite(out_color.z, 0.0), 0.0);
    out_color.w = saturate(sanitize_finite(out_color.w, 0.0));
    return out_color;
}
