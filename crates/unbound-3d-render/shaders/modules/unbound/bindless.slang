// 可选公共模块 `unbound.bindless`：提供与 Vulkan 1.3 Descriptor Indexing 契约一致的句柄常量与安全访问辅助函数。
//
// 辅助函数显式接收资源数组参数而不写死固定 Descriptor Set 编号，允许任意自定义 `RenderStrategy` 自由绑定布局。

module bindless;

/// 无效/哨兵 Bindless 句柄值（与 Rust 侧 `u32::MAX` 严格一致）。
public static const uint INVALID_BINDLESS_HANDLE = 0xFFFFFFFFu;

/// 标准全局 Bindless Set 0 槽位绑定编号常量（与 `VulkanBindlessPool` 保持 100% 同步）。
public static const uint BINDLESS_TEXTURES_BINDING = 0u;
public static const uint BINDLESS_SAMPLERS_BINDING = 1u;
public static const uint BINDLESS_STORAGE_BUFFERS_BINDING = 2u;
public static const uint BINDLESS_MATERIALS_BINDING = 3u;
public static const uint BINDLESS_CUBEMAPS_BINDING = 4u;

/// 校验 Bindless 贴图、缓冲、采样器或材质句柄是否有效。
public bool is_valid_handle(uint handle) {
    return handle != INVALID_BINDLESS_HANDLE;
}

/// 通过 `NonUniformResourceIndex` 采样 Bindless 2D 贴图；句柄无效时返回显式 `fallback_color`。
public float4 sample_bindless_2d(
    Texture2D textures[],
    SamplerState samplers[],
    uint texture_handle,
    uint sampler_handle,
    float2 uv,
    float4 fallback_color
) {
    if (!is_valid_handle(texture_handle) || !is_valid_handle(sampler_handle)) {
        return fallback_color;
    }
    return textures[NonUniformResourceIndex(texture_handle)].Sample(
        samplers[NonUniformResourceIndex(sampler_handle)],
        uv
    );
}

/// 通过 `NonUniformResourceIndex` 按显式 Mip 级别采样 Bindless 2D 贴图（适用于顶点与计算着色器）。
public float4 sample_bindless_2d_lod(
    Texture2D textures[],
    SamplerState samplers[],
    uint texture_handle,
    uint sampler_handle,
    float2 uv,
    float lod,
    float4 fallback_color
) {
    if (!is_valid_handle(texture_handle) || !is_valid_handle(sampler_handle)) {
        return fallback_color;
    }
    return textures[NonUniformResourceIndex(texture_handle)].SampleLevel(
        samplers[NonUniformResourceIndex(sampler_handle)],
        uv,
        lod
    );
}

/// 通过 `NonUniformResourceIndex` 采样 Bindless Cubemap 贴图（适用于片元着色器隐式偏导 LOD）。
public float4 sample_bindless_cube(
    TextureCube cubemaps[],
    SamplerState samplers[],
    uint cube_handle,
    uint sampler_handle,
    float3 dir,
    float4 fallback_color
) {
    if (!is_valid_handle(cube_handle) || !is_valid_handle(sampler_handle)) {
        return fallback_color;
    }
    return cubemaps[NonUniformResourceIndex(cube_handle)].Sample(
        samplers[NonUniformResourceIndex(sampler_handle)],
        dir
    );
}

/// 通过 `NonUniformResourceIndex` 按显式 Mip 级别采样 Bindless Cubemap 贴图。
public float4 sample_bindless_cube_lod(
    TextureCube cubemaps[],
    SamplerState samplers[],
    uint cube_handle,
    uint sampler_handle,
    float3 dir,
    float lod,
    float4 fallback_color
) {
    if (!is_valid_handle(cube_handle) || !is_valid_handle(sampler_handle)) {
        return fallback_color;
    }
    return cubemaps[NonUniformResourceIndex(cube_handle)].SampleLevel(
        samplers[NonUniformResourceIndex(sampler_handle)],
        dir,
        lod
    );
}

/// 按材质句柄从通用材质 SSBO 读取强类型材质记录；句柄无效时返回调用方提供的 `fallback_value`。
public T load_bindless_material<T>(
    StructuredBuffer<T> materials,
    uint material_handle,
    T fallback_value
) {
    if (!is_valid_handle(material_handle)) {
        return fallback_value;
    }
    return materials[material_handle];
}
