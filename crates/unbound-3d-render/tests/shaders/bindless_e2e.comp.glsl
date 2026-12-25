#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

// 全局 Bindless 贴图数组（binding = 0）
layout(set = 0, binding = 0) uniform texture2D u_textures[];
// 全局 Bindless 采样器数组（binding = 1）
layout(set = 0, binding = 1) uniform sampler u_samplers[];
// 全局自定义 SSBO 数组（binding = 2）
layout(std430, set = 0, binding = 2) buffer StorageBuffers {
    vec4 data[];
} u_buffers[];
// 全局通用材质字节块 SSBO（binding = 3）
layout(std430, set = 0, binding = 3) readonly buffer MaterialBuffer {
    uint words[];
} u_materials;

// Push Constants：传入材质句柄与输入/输出自定义 SSBO 句柄
layout(push_constant) uniform PushData {
    uint material_handle;
    uint material_stride_words;
    uint weights_buffer_handle;
    uint output_buffer_handle;
} pc;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    uint base = pc.material_handle * pc.material_stride_words;

    // 从通用材质 SSBO 读取自定义 #[repr(C)] 材质布局：
    // [0] tex_a_handle, [1] tex_b_handle, [2] sampler_handle, [3] blend_factor (f32 bits)
    // [4..8] tint (vec4)
    uint tex_a = u_materials.words[base + 0u];
    uint tex_b = u_materials.words[base + 1u];
    uint samp = u_materials.words[base + 2u];
    float blend = uintBitsToFloat(u_materials.words[base + 3u]);
    vec4 tint = vec4(
        uintBitsToFloat(u_materials.words[base + 4u]),
        uintBitsToFloat(u_materials.words[base + 5u]),
        uintBitsToFloat(u_materials.words[base + 6u]),
        uintBitsToFloat(u_materials.words[base + 7u])
    );

    vec4 color_a = textureLod(
        sampler2D(u_textures[nonuniformEXT(tex_a)], u_samplers[nonuniformEXT(samp)]),
        vec2(0.5, 0.5),
        0.0
    );
    vec4 color_b = textureLod(
        sampler2D(u_textures[nonuniformEXT(tex_b)], u_samplers[nonuniformEXT(samp)]),
        vec2(0.5, 0.5),
        0.0
    );

    vec4 weight = u_buffers[nonuniformEXT(pc.weights_buffer_handle)].data[idx];
    vec4 mixed = mix(color_a, color_b, blend) * tint * weight;
    u_buffers[nonuniformEXT(pc.output_buffer_handle)].data[idx] = mixed;
}
