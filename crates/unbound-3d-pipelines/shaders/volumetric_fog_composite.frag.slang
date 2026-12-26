import unbound.bindless;
import unbound.camera;
import unbound.height_fog;
import unbound.volumetric_fog;

[[vk::binding(0, 0)]] Texture2D g_textures_2d[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];
[[vk::binding(2, 0)]] ByteAddressBuffer g_buffers[];
[[vk::binding(5, 0)]] Texture3D g_textures_3d[];

struct CompositePushConstants {
    uint4 tex_handles;
    uint4 buf_handles;
    float4 tint_and_floor;
};

[[vk::push_constant]] CompositePushConstants pc;

struct FragInput {
    float2 uv : TEXCOORD0;
};

[shader("fragment")]
float4 main(FragInput input) : SV_Target0 {
    uint scene_color_tex = pc.tex_handles.x;
    uint scene_depth_tex = pc.tex_handles.y;
    uint linear_sampler = pc.tex_handles.z;
    uint point_sampler = pc.tex_handles.w;
    uint cam_buf = pc.buf_handles.x;
    uint fog_buf = pc.buf_handles.y;
    uint hf_buf = pc.buf_handles.z;

    float4 scene_rgba = sample_bindless_2d_lod(
        g_textures_2d,
        g_samplers,
        scene_color_tex,
        point_sampler,
        input.uv,
        0.0,
        float4(0.0, 0.0, 0.0, 1.0)
    );
    float3 scene_rgb = volumetric_fog_sanitize_rgb(scene_rgba.rgb);

    if (!is_valid_handle(cam_buf) || !is_valid_handle(fog_buf)) {
        return float4(scene_rgb, scene_rgba.a);
    }

    CameraUniform cam = g_buffers[NonUniformResourceIndex(cam_buf)].Load<CameraUniform>(0);
    VolumetricFogParams fog_p = g_buffers[NonUniformResourceIndex(fog_buf)].Load<VolumetricFogParams>(0);
    if ((fog_p.handle_and_flags.w & VOL_FOG_FLAG_ENABLED) == 0u) {
        return float4(scene_rgb, scene_rgba.a);
    }

    float rev_z = sample_bindless_2d_lod(
        g_textures_2d,
        g_samplers,
        scene_depth_tex,
        point_sampler,
        input.uv,
        0.0,
        float4(0.0, 0.0, 0.0, 0.0)
    ).r;

    bool distant_hf = (fog_p.handle_and_flags.w & VOL_FOG_FLAG_DISTANT_HEIGHT_FOG) != 0u
        && is_valid_handle(hf_buf);
    float fog_far = max(fog_p.depth_params.y, fog_p.depth_params.x + 1e-3);
    float3 cam_pos = camera_position(cam);

    float3 working_rgb = scene_rgb;
    float sample_depth = fog_far;

    if (rev_z <= HEIGHT_FOG_SKY_DEPTH_THRESHOLD) {
        if (distant_hf) {
            HeightFogParams hf = g_buffers[NonUniformResourceIndex(hf_buf)].Load<HeightFogParams>(0);
            float3 far_world = reconstruct_world_pos(cam, input.uv, 0.001);
            float3 ray_dir = height_fog_safe_normalize(far_world - cam_pos, float3(0.0, 0.0, -1.0));
            HeightFogEval sky_fog = eval_sky_horizon_fog(ray_dir, cam_pos, hf);
            working_rgb = apply_height_fog(working_rgb, sky_fog);
        }
        sample_depth = fog_far;
    } else {
        float linear_depth = linearize_reverse_z_depth(cam, rev_z);
        if (distant_hf && linear_depth > fog_far) {
            HeightFogParams hf = g_buffers[NonUniformResourceIndex(hf_buf)].Load<HeightFogParams>(0);
            hf.height_and_distance.z = max(hf.height_and_distance.z, max(fog_p.blend_params.w, fog_far));
            float3 world_pos = reconstruct_world_pos(cam, input.uv, rev_z);
            HeightFogEval dist_fog = eval_height_fog(world_pos, cam_pos, hf.sun_dir_and_horizon.xyz, hf);
            working_rgb = apply_height_fog(working_rgb, dist_fog);
            sample_depth = fog_far;
        } else {
            sample_depth = linear_depth;
        }
    }

    float3 out_rgb = apply_volumetric_fog_stylized(
        working_rgb,
        g_textures_3d,
        g_samplers,
        fog_p,
        linear_sampler,
        input.uv,
        sample_depth,
        pc.tint_and_floor.rgb,
        pc.tint_and_floor.a
    );
    return float4(out_rgb, scene_rgba.a);
}
