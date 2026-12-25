// 可选公共模块 `unbound.skinning`：提供 48 字节 `SkinMat3x4` 骨骼矩阵布局与线性混合蒙皮（LBS）变换。
//
// 使用 3x3 伴随矩阵（Adjugate）变换法线并追踪行列式符号，确保骨骼非均匀缩放与镜像变换下法线与切线手性正确。

module skinning;

/// 48 字节 std430 紧凑行主序 3x4 骨骼蒙皮矩阵（与 CPU 侧 `SkinningPalettePool` 布局严格一致）。
public struct SkinMat3x4 {
    /// 第 0 行 `[m00, m01, m02, tx]`。
    public float4 row0;
    /// 第 1 行 `[m10, m11, m12, ty]`。
    public float4 row1;
    /// 第 2 行 `[m20, m21, m22, tz]`。
    public float4 row2;
};

/// 蒙皮变换后的局部空间顶点结果。
public struct SkinnedPose {
    /// 蒙皮后的局部空间位置。
    public float3 position;
    /// 蒙皮后的局部空间法线（未强制单位化，供后续世界矩阵变换复用）。
    public float3 normal;
    /// 蒙皮后的局部空间切线（`w` 已同步镜像手性符号）。
    public float4 tangent;
};

/// 混合 4 根骨骼的 3x4 蒙皮矩阵。
public SkinMat3x4 blend_skin_matrix(
    StructuredBuffer<SkinMat3x4> palette,
    uint palette_offset,
    uint4 joints,
    float4 weights
) {
    SkinMat3x4 m0 = palette[palette_offset + joints.x];
    SkinMat3x4 m1 = palette[palette_offset + joints.y];
    SkinMat3x4 m2 = palette[palette_offset + joints.z];
    SkinMat3x4 m3 = palette[palette_offset + joints.w];

    SkinMat3x4 blended;
    blended.row0 = m0.row0 * weights.x + m1.row0 * weights.y + m2.row0 * weights.z + m3.row0 * weights.w;
    blended.row1 = m0.row1 * weights.x + m1.row1 * weights.y + m2.row1 * weights.z + m3.row1 * weights.w;
    blended.row2 = m0.row2 * weights.x + m1.row2 * weights.y + m2.row2 * weights.z + m3.row2 * weights.w;
    return blended;
}

/// 对局部空间位置、法线与切线应用 3x4 蒙皮矩阵（支持非均匀缩放与负缩放镜像）。
public SkinnedPose apply_skin_matrix(
    SkinMat3x4 m,
    float3 local_pos,
    float3 local_normal,
    float4 local_tangent
) {
    float4 p = float4(local_pos, 1.0);
    SkinnedPose pose;
    pose.position = float3(dot(m.row0, p), dot(m.row1, p), dot(m.row2, p));

    // 按列向量还原 3x3 线性子矩阵，通过伴随矩阵变换法线。
    float3 c0 = float3(m.row0.x, m.row1.x, m.row2.x);
    float3 c1 = float3(m.row0.y, m.row1.y, m.row2.y);
    float3 c2 = float3(m.row0.z, m.row1.z, m.row2.z);
    float3 adj0 = cross(c1, c2);
    float3 adj1 = cross(c2, c0);
    float3 adj2 = cross(c0, c1);
    float det_sign = (dot(c0, adj0) < 0.0) ? -1.0 : 1.0;

    pose.normal = (adj0 * local_normal.x + adj1 * local_normal.y + adj2 * local_normal.z) * det_sign;
    float3 skinned_t = c0 * local_tangent.x + c1 * local_tangent.y + c2 * local_tangent.z;
    pose.tangent = float4(skinned_t, local_tangent.w * det_sign);
    return pose;
}

/// 一步完成骨骼矩阵混合与顶点位置/法线/切线蒙皮。
public SkinnedPose skin_vertex_pose(
    StructuredBuffer<SkinMat3x4> palette,
    uint palette_offset,
    uint4 joints,
    float4 weights,
    float3 local_pos,
    float3 local_normal,
    float4 local_tangent
) {
    SkinMat3x4 blended = blend_skin_matrix(palette, palette_offset, joints, weights);
    return apply_skin_matrix(blended, local_pos, local_normal, local_tangent);
}
