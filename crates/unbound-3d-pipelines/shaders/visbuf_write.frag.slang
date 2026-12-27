struct FsInput {
    [[vk::location(0)]] nointerpolation uint v_instance_id : TEXCOORD0;
    [[vk::location(1)]] nointerpolation uint v_cluster_id : TEXCOORD1;
    [[vk::location(2)]] nointerpolation uint v_material_slot : TEXCOORD2;
    [[vk::location(3)]] nointerpolation uint v_primitive_id : TEXCOORD3;
};

[shader("fragment")]
uint2 main(FsInput input) : SV_Target0 {
    uint word0 = ((input.v_cluster_id & 0xFFFFFu) << 12u)
        | ((input.v_primitive_id & 0x7FFu) << 1u)
        | 1u;
    uint word1 = ((input.v_material_slot & 0xFFFFu) << 16u)
        | (input.v_instance_id & 0xFFFFu);
    return uint2(word0, word1);
}
