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

[[vk::binding(2, 0)]]
RWByteAddressBuffer bindless_storage_buffers[];

struct VsOutput {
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

[shader("vertex")]
VsOutput main(uint vertex_id : SV_VulkanVertexID, uint instance_id : SV_VulkanInstanceID) {
    VsOutput out_v;
    out_v.sv_pos = float4(0.0, 0.0, 0.0, 1.0);
    out_v.uv = float2(0.0, 0.0);
    out_v.color = float4(0.0, 0.0, 0.0, 0.0);
    out_v.soft_fade_distance = 0.5;

    if (!is_valid_handle(pc.camera_buffer_handle)
        || !is_valid_handle(pc.alive_bucket_list_handle)
        || !is_valid_handle(pc.particle_state_handle)) {
        return out_v;
    }

    RWByteAddressBuffer cam_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.camera_buffer_handle)];
    RWByteAddressBuffer alive_list =
        bindless_storage_buffers[NonUniformResourceIndex(pc.alive_bucket_list_handle)];
    RWByteAddressBuffer particle_state =
        bindless_storage_buffers[NonUniformResourceIndex(pc.particle_state_handle)];

    CameraUniform cam = load_camera_uniform(cam_buf);
    uint particle_idx = alive_list.Load(instance_id * 4u);
    uint offset = particle_idx * 64u;

    float4 pos_age = asfloat(particle_state.Load4(offset));
    float4 color = asfloat(particle_state.Load4(offset + 32u));
    float4 size_rot = asfloat(particle_state.Load4(offset + 48u));

    uint corner = vertex_id & 3u;
    float2 quad_uv = float2((corner & 1u) != 0u ? 1.0 : 0.0, (corner & 2u) != 0u ? 1.0 : 0.0);
    float2 local_xy = quad_uv - 0.5;

    float rot = size_rot.y;
    float c = cos(rot);
    float s = sin(rot);
    float2 rotated_xy = float2(
        local_xy.x * c - local_xy.y * s,
        local_xy.x * s + local_xy.y * c
    );

    float size = max(size_rot.x, 1e-4);
    float3 cam_right = float3(cam.view[0][0], cam.view[0][1], cam.view[0][2]);
    float3 cam_up = float3(cam.view[1][0], cam.view[1][1], cam.view[1][2]);
    float3 world_pos = pos_age.xyz
        + cam_right * (rotated_xy.x * size)
        + cam_up * (rotated_xy.y * size);

    out_v.sv_pos = world_to_clip(cam, world_pos);
    out_v.uv = quad_uv;
    out_v.color = color;
    out_v.soft_fade_distance = max(size_rot.w, 1e-4);
    return out_v;
}
