// DDGI Evaluation Harness Shader: evaluates `unbound/gi.slang::eval_ddgi_indirect_diffuse_detailed`
// at arbitrary world-space query points for headless Lavapipe visual & convergence verification.

import unbound.bindless;
import unbound.gi;

struct DdgiEvalSamplePushConstants {
    uint volume_params_buf_handle;
    uint probe_meta_buf_handle;
    uint query_buf_handle;
    uint output_buf_handle;
    uint irr_tex_handle;
    uint vis_tex_handle;
    uint linear_sampler_handle;
    uint query_count;
};

[[vk::binding(0, 0)]]
Texture2D g_textures[];

[[vk::binding(1, 0)]]
SamplerState g_samplers[];

[[vk::binding(2, 0)]]
RWByteAddressBuffer g_storage_buffers[];

[[vk::push_constant]]
ConstantBuffer<DdgiEvalSamplePushConstants> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.query_count) {
        return;
    }
    if (!is_valid_handle(pc.volume_params_buf_handle)
        || !is_valid_handle(pc.query_buf_handle)
        || !is_valid_handle(pc.output_buf_handle)) {
        return;
    }

    RWByteAddressBuffer params_buf = g_storage_buffers[NonUniformResourceIndex(pc.volume_params_buf_handle)];
    uint4 p0 = params_buf.Load4(0u);
    uint4 p1 = params_buf.Load4(16u);
    uint4 p2 = params_buf.Load4(32u);
    uint4 p3 = params_buf.Load4(48u);

    float3 origin_ws = asfloat(p0.xyz);
    float3 probe_spacing = asfloat(p1.xyz);
    uint3 probe_counts = uint3(
        p2.x & 0x3FFu,
        (p2.x >> 10u) & 0x3FFu,
        (p2.x >> 20u) & 0x3FFu
    );
    uint3 scroll_offset = uint3(
        p2.y & 0x3FFu,
        (p2.y >> 10u) & 0x3FFu,
        (p2.y >> 20u) & 0x3FFu
    );
    float normal_bias = asfloat(p3.x);
    float view_bias = asfloat(p3.y);

    // Input query record (48B = 3 x float4):
    //   @0:  world_pos.xyz, pad
    //   @16: world_normal.xyz, pad
    //   @32: view_dir.xyz, pad
    RWByteAddressBuffer query_buf = g_storage_buffers[NonUniformResourceIndex(pc.query_buf_handle)];
    uint q_off = idx * 48u;
    float3 world_pos = asfloat(query_buf.Load4(q_off + 0u).xyz);
    float3 world_normal = asfloat(query_buf.Load4(q_off + 16u).xyz);
    float3 view_dir = asfloat(query_buf.Load4(q_off + 32u).xyz);

    DdgiIndirectDiffuseDetail detail = eval_ddgi_indirect_diffuse_detailed(
        g_textures,
        g_samplers,
        g_storage_buffers,
        pc.irr_tex_handle,
        pc.vis_tex_handle,
        pc.linear_sampler_handle,
        pc.probe_meta_buf_handle,
        world_pos,
        world_normal,
        view_dir,
        origin_ws,
        probe_spacing,
        probe_counts,
        scroll_offset,
        normal_bias,
        view_bias
    );

    // Output record (32B = 2 x float4):
    //   @0:  irradiance.rgb, confidence
    //   @16: dominant_dir.xyz, asfloat(source_kind)
    RWByteAddressBuffer out_buf = g_storage_buffers[NonUniformResourceIndex(pc.output_buf_handle)];
    uint o_off = idx * 32u;
    out_buf.Store4(o_off + 0u, asuint(float4(detail.irradiance, detail.confidence)));
    out_buf.Store4(o_off + 16u, uint4(asuint(detail.dominant_dir), detail.source_kind));
}
