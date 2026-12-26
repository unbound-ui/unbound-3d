// 可选公共模块 `unbound.camera`：提供画风中立的相机 Uniform 布局与坐标空间变换辅助函数。
//
// 着色器作者可通过 `import unbound.camera;` 按需复用，亦可完全忽略并从零编写自定义相机逻辑。

module camera;

/// `CameraUniform.history_flags` 第 0 位：历史缓冲与上一帧相机矩阵有效标志。
public static const uint CAMERA_HISTORY_VALID = 1u;

/// 标准相机帧数据布局（std140/std430 16 字节对齐，总长 384 字节，列主序矩阵）。
public struct CameraUniform {
    /// 世界空间到裁剪空间的视图投影矩阵（可包含当前帧 TAA 亚像素抖动）。
    public float4x4 view_proj;
    /// 世界空间到观察空间的视图矩阵。
    public float4x4 view;
    /// 裁剪空间到世界空间的逆视图投影矩阵。
    public float4x4 inv_view_proj;
    /// `xyz` 为世界空间相机位置，`w` 为线性曝光系数。
    public float4 camera_pos_exposure;
    /// `x` 为近裁剪面距离，`y` 为远裁剪面距离，`z` 为视口宽度，`w` 为视口高度。
    public float4 clip_and_viewport;
    /// 当前帧未抖动（unjittered）视图投影矩阵，用于重投影与运动矢量计算。
    public float4x4 unjittered_view_proj;
    /// 上一帧未抖动（unjittered）视图投影矩阵，用于 TAA/时序滤波重投影。
    public float4x4 prev_view_proj;
    /// 当前帧亚像素抖动偏移（NDC 或像素空间由策略统一约定）。
    public float2 jitter_offset;
    /// 上一帧亚像素抖动偏移。
    public float2 prev_jitter_offset;
    /// 单调递增帧序号（用于 Halton/蓝噪声时序相位）。
    public uint frame_index;
    /// 时序历史状态位标志（bit0 = `CAMERA_HISTORY_VALID`）。
    public uint history_flags;
    /// 16 字节对齐保留填充。
    public uint2 _pad_history;
};

/// 判断当前帧的相机历史与上一帧重投影矩阵是否有效。
public bool is_camera_history_valid(CameraUniform cam) {
    return (cam.history_flags & CAMERA_HISTORY_VALID) != 0u;
}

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

/// 将 NDC 平面坐标（`[-1, 1]`）映射至屏幕 UV（`[0, 1]`）。
///
/// 底座固定采用正高度 Vulkan 视口（`x = 0, y = 0, width = +w, height = +h`），不执行额外 Y 翻转。
public float2 ndc_to_uv(float2 ndc_xy) {
    return ndc_xy * 0.5 + 0.5;
}

/// 将屏幕 UV（`[0, 1]`）反映射至 NDC 平面坐标（`[-1, 1]`）。
///
/// 底座固定采用正高度 Vulkan 视口（`x = 0, y = 0, width = +w, height = +h`），不执行额外 Y 翻转。
public float2 uv_to_ndc(float2 uv) {
    return uv * 2.0 - 1.0;
}

/// 根据屏幕 UV（`[0, 1]`）与 Reverse-Z NDC 深度（近平面 `1.0`、远平面 `0.0`）重建世界空间坐标。
public float3 reconstruct_world_pos(CameraUniform cam, float2 uv, float ndc_depth) {
    float2 ndc_xy = uv_to_ndc(uv);
    float4 clip = float4(ndc_xy, ndc_depth, 1.0);
    float4 world = mul(cam.inv_view_proj, clip);
    float safe_w = max(abs(world.w), 1e-6) * (world.w < 0.0 ? -1.0 : 1.0);
    return world.xyz / safe_w;
}

/// 根据屏幕 UV（`[0, 1]`）与 Reverse-Z NDC 深度（近平面 `1.0`、远平面 `0.0`）重建观察空间坐标。
public float3 reconstruct_view_pos(CameraUniform cam, float2 uv, float ndc_depth) {
    float3 world_pos = reconstruct_world_pos(cam, uv, ndc_depth);
    return world_to_view(cam, world_pos);
}

/// 将世界空间法线变换至观察空间并安全归一化（`cam.view` 为刚体正交视图矩阵）。
public float3 world_to_view_normal(CameraUniform cam, float3 world_normal) {
    float3 view_normal = mul((float3x3)cam.view, world_normal);
    float len = length(view_normal);
    return (len > 1e-6) ? (view_normal / len) : float3(0.0, 0.0, 1.0);
}

/// 由未抖动（unjittered）当前帧与上一帧裁剪空间坐标计算屏幕 UV 运动矢量。
///
/// 跨阶段统一符号契约：`mv = curr_uv - prev_uv`（即 `prev_uv = curr_uv - mv`），与 R4 TAA 100% 对齐；
/// 任一帧裁剪坐标 `w` 退化时安全回退为零速度 `float2(0.0, 0.0)`。
public float2 compute_motion_vector_from_clip(
    float4 curr_unjittered_clip,
    float4 prev_unjittered_clip
) {
    if (abs(curr_unjittered_clip.w) <= 1e-6 || abs(prev_unjittered_clip.w) <= 1e-6) {
        return float2(0.0, 0.0);
    }
    float2 curr_uv = ndc_to_uv(curr_unjittered_clip.xy / curr_unjittered_clip.w);
    float2 prev_uv = ndc_to_uv(prev_unjittered_clip.xy / prev_unjittered_clip.w);
    return curr_uv - prev_uv;
}

/// 由未抖动当前/历史视图投影矩阵与世界空间位置计算屏幕 UV 运动矢量。
///
/// 跨阶段统一符号契约：`mv = curr_uv - prev_uv`（即 `prev_uv = curr_uv - mv`），
/// 均基于未抖动 `unjittered_curr_vp` 与 `unjittered_prev_vp`。
public float2 compute_motion_vector(
    float4x4 unjittered_curr_vp,
    float4x4 unjittered_prev_vp,
    float3 curr_world_pos,
    float3 prev_world_pos
) {
    float4 curr_clip = mul(unjittered_curr_vp, float4(curr_world_pos, 1.0));
    float4 prev_clip = mul(unjittered_prev_vp, float4(prev_world_pos, 1.0));
    return compute_motion_vector_from_clip(curr_clip, prev_clip);
}

/// 基于 `CameraUniform` 内置未抖动当前/历史矩阵计算屏幕 UV 运动矢量。
///
/// 当 `history_flags` 未置位 `CAMERA_HISTORY_VALID`（例如首帧或相机切镜）时安全回退为零速度 `float2(0.0, 0.0)`；
/// 有效时严格遵循 `mv = curr_uv - prev_uv` 符号契约。
public float2 compute_camera_motion_vector(
    CameraUniform cam,
    float3 curr_world_pos,
    float3 prev_world_pos
) {
    if (!is_camera_history_valid(cam)) {
        return float2(0.0, 0.0);
    }
    return compute_motion_vector(
        cam.unjittered_view_proj,
        cam.prev_view_proj,
        curr_world_pos,
        prev_world_pos
    );
}
