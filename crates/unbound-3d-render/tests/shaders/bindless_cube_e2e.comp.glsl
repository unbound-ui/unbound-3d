#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

// 全局 Bindless 2D 贴图数组（binding = 0）
layout(set = 0, binding = 0) uniform texture2D u_textures[];
// 全局 Bindless 采样器数组（binding = 1）
layout(set = 0, binding = 1) uniform sampler u_samplers[];
// 全局自定义 SSBO 数组（binding = 2）
layout(std430, set = 0, binding = 2) buffer StorageBuffers {
    vec4 data[];
} u_buffers[];
// 全局 Bindless Cubemap 数组（binding = 4，与 binding = 0 物理隔离）
layout(set = 0, binding = 4) uniform textureCube u_cubemaps[];

// Push Constants：同时采样 Cubemap 与 2D 贴图，验证 binding=4 与 binding=0 互不干扰
layout(push_constant) uniform CubePushData {
    uint cubemap_handle;
    uint texture2d_handle;
    uint sampler_handle;
    uint output_buffer_handle;
    float dir_x;
    float dir_y;
    float dir_z;
    float lod;
} pc;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    vec3 dir = normalize(vec3(pc.dir_x, pc.dir_y, pc.dir_z));
    vec4 cube_sample = textureLod(
        samplerCube(
            u_cubemaps[nonuniformEXT(pc.cubemap_handle)],
            u_samplers[nonuniformEXT(pc.sampler_handle)]
        ),
        dir,
        pc.lod
    );
    vec4 tex2d_sample = textureLod(
        sampler2D(
            u_textures[nonuniformEXT(pc.texture2d_handle)],
            u_samplers[nonuniformEXT(pc.sampler_handle)]
        ),
        vec2(0.5, 0.5),
        pc.lod
    );
    // index 0 写入 Cubemap 采样结果，index 1 写入 2D 贴图采样结果
    if (idx == 0u) {
        u_buffers[nonuniformEXT(pc.output_buffer_handle)].data[0] = cube_sample;
    } else if (idx == 1u) {
        u_buffers[nonuniformEXT(pc.output_buffer_handle)].data[1] = tex2d_sample;
    }
}
