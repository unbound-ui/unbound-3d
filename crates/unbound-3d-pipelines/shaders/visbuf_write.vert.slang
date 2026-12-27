import unbound.bindless;

struct VisbufWritePushConstants {
    uint frame_globals_buf_handle;
    uint instance_data_buf_handle;
    uint visible_clusters_buf_handle;
    uint vertices_buf_handle;
};

[[vk::push_constant]]
ConstantBuffer<VisbufWritePushConstants> pc;

[[vk::binding(2, 0)]]
ByteAddressBuffer bindless_storage_buffers[];

struct VsInput {
    uint packed_vertex_id : SV_VertexID;
    uint base_instance : SV_StartInstanceLocation;
};

struct VsOutput {
    [[vk::location(0)]] nointerpolation uint v_instance_id : TEXCOORD0;
    [[vk::location(1)]] nointerpolation uint v_cluster_id : TEXCOORD1;
    [[vk::location(2)]] nointerpolation uint v_material_slot : TEXCOORD2;
    [[vk::location(3)]] nointerpolation uint v_primitive_id : TEXCOORD3;
    float4 position : SV_Position;
};

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput output;

    uint instance_id = 0u;
    uint cluster_id = 0u;
    uint material_slot = 0u;

    if (is_valid_handle(pc.visible_clusters_buf_handle)) {
        ByteAddressBuffer meta_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.visible_clusters_buf_handle)];
        uint4 meta = meta_buf.Load4(input.base_instance * 16u);
        instance_id = meta.x;
        cluster_id = meta.y;
        material_slot = meta.z;
    }

    uint primitive_id = input.packed_vertex_id >> 25u;
    uint vertex_index = input.packed_vertex_id & 0x01FFFFFFu;

    float3 in_pos = float3(0.0, 0.0, 0.0);
    if (is_valid_handle(pc.vertices_buf_handle)) {
        ByteAddressBuffer vtx_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.vertices_buf_handle)];
        in_pos = asfloat(vtx_buf.Load3(vertex_index * 64u));
    }

    float4 m0 = float4(1.0, 0.0, 0.0, 0.0);
    float4 m1 = float4(0.0, 1.0, 0.0, 0.0);
    float4 m2 = float4(0.0, 0.0, 1.0, 0.0);
    float4 m3 = float4(0.0, 0.0, 0.0, 1.0);

    if (is_valid_handle(pc.instance_data_buf_handle)) {
        ByteAddressBuffer inst_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.instance_data_buf_handle)];
        uint inst_base = instance_id * 96u;
        m0 = asfloat(inst_buf.Load4(inst_base + 0u));
        m1 = asfloat(inst_buf.Load4(inst_base + 16u));
        m2 = asfloat(inst_buf.Load4(inst_base + 32u));
        m3 = asfloat(inst_buf.Load4(inst_base + 48u));
    }

    float4 world_pos4 = m0 * in_pos.x
        + m1 * in_pos.y
        + m2 * in_pos.z
        + m3;

    float4 clip_pos = world_pos4;
    if (is_valid_handle(pc.frame_globals_buf_handle)) {
        ByteAddressBuffer globals_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.frame_globals_buf_handle)];
        float4 vp0 = asfloat(globals_buf.Load4(0u));
        float4 vp1 = asfloat(globals_buf.Load4(16u));
        float4 vp2 = asfloat(globals_buf.Load4(32u));
        float4 vp3 = asfloat(globals_buf.Load4(48u));
        clip_pos = vp0 * world_pos4.x
            + vp1 * world_pos4.y
            + vp2 * world_pos4.z
            + vp3 * world_pos4.w;
    }

    output.v_instance_id = instance_id;
    output.v_cluster_id = cluster_id;
    output.v_material_slot = material_slot;
    output.v_primitive_id = primitive_id;
    output.position = clip_pos;
    return output;
}
