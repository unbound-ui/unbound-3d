import unbound.bindless;

[[vk::binding(2, 0)]] RWByteAddressBuffer g_buffers[];

struct PushConstants {
    uint vbo_handle;
    uint ibo_handle;
    uint out_handle;
    uint vbo_word_count;
    uint ibo_word_count;
};

[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.vbo_word_count) {
        uint word = g_buffers[NonUniformResourceIndex(pc.vbo_handle)].Load(i * 4u);
        g_buffers[NonUniformResourceIndex(pc.out_handle)].Store(i * 4u, word);
    }
    if (i < pc.ibo_word_count) {
        uint word = g_buffers[NonUniformResourceIndex(pc.ibo_handle)].Load(i * 4u);
        g_buffers[NonUniformResourceIndex(pc.out_handle)].Store((pc.vbo_word_count + i) * 4u, word);
    }
}
