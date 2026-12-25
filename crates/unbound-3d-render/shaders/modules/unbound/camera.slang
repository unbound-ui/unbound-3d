// 可选公共模块 `unbound.camera`：提供画风中立的相机 Uniform 布局与坐标空间变换辅助函数。
//
// 着色器作者可通过 `import unbound.camera;` 按需复用，亦可完全忽略并从零编写自定义相机逻辑。

module camera;

/// 标准相机帧数据布局（std140/std430 16 字节对齐，列主序矩阵）。
public struct CameraUniform {
    /// 世界空间到裁剪空间的视图投影矩阵。
    public float4x4 view_proj;
    /// 世界空间到观察空间的视图矩阵。
    public float4x4 view;
    /// 裁剪空间到世界空间的逆视图投影矩阵。
    public float4x4 inv_view_proj;
    /// `xyz` 为世界空间相机位置，`w` 为线性曝光系数。
    public float4 camera_pos_exposure;
    /// `x` 为近裁剪面距离，`y` 为远裁剪面距离，`z` 为视口宽度，`w` 为视口高度。
    public float4 clip_and_viewport;
};

/// 将世界空间位置变换至裁剪空间。
public float4 world_to_clip(CameraUniform cam, float3 world_pos) {
    return mul(cam.view_proj, float4(world_pos, 1.0));
}

/// 将世界空间位置变换至观察空间。
public float3 world_to_view(CameraUniform cam, float3 world_pos) {
    return mul(cam.view, float4(world_pos, 1.0)).xyz;
}

/// 读取世界空间相机位置。
public float3 camera_position(CameraUniform cam) {
    return cam.camera_pos_exposure.xyz;
}

/// 读取相机线性曝光系数。
public float camera_exposure(CameraUniform cam) {
    return cam.camera_pos_exposure.w;
}

/// 计算从片元世界位置指向相机的归一化视线方向。
public float3 view_direction(CameraUniform cam, float3 world_pos) {
    float3 delta = cam.camera_pos_exposure.xyz - world_pos;
    float len = length(delta);
    return (len > 1e-6) ? (delta / len) : float3(0.0, 0.0, 1.0);
}

/// 将 Reverse-Z 硬件深度值（近平面 `1.0`、远平面 `0.0`）转换为线性观察空间深度。
public float linearize_reverse_z_depth(CameraUniform cam, float reverse_z_depth) {
    float near_plane = max(cam.clip_and_viewport.x, 1e-5);
    float far_plane = max(cam.clip_and_viewport.y, near_plane + 1e-4);
    float denom = near_plane + reverse_z_depth * (far_plane - near_plane);
    return (near_plane * far_plane) / max(denom, 1e-6);
}

/// 根据屏幕 UV（`[0, 1]`）与 NDC 深度重建世界空间坐标。
public float3 reconstruct_world_pos(CameraUniform cam, float2 uv, float ndc_depth) {
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 clip = float4(ndc_xy, ndc_depth, 1.0);
    float4 world = mul(cam.inv_view_proj, clip);
    return world.xyz / max(abs(world.w), 1e-6) * sign(world.w == 0.0 ? 1.0 : world.w);
}
