//! Wave-5 射线拾取与包围盒/BVH 空间加速结构确定性边界集成测试。
//!
//! 覆盖范围：
//! 1. 射线-AABB、射线-球体、射线-三角形的精确命中、切边、反向射线、内部起点与畸形输入零 panic；
//! 2. `Aabb` / `Bvh` 边界退化输入、变换保守性与增量维护一致性；
//! 3. 多目标重叠拾取的距离主序 + 稳定 ID 平局决胜，以及双跑逐比特一致校验。

use core::f32::consts::FRAC_PI_4;

use unbound_3d_core::{
    Aabb, Bvh, BvhItem, Quat, Vec3, aabb_intersects, compose_trs, transform_aabb,
};

/// 射线与几何原语求交的数值容差阈值。
const EPSILON: f32 = 1e-6;

/// 归一化后的三维射线（起点与单位方向均保证有限值）。
#[derive(Debug, Clone, Copy, PartialEq)]
struct Ray {
    origin: Vec3,
    direction: Vec3,
}

impl Ray {
    /// 构造并校验射线；若起点或方向含非有限值，或方向为零/退化向量，则返回 `None`。
    fn try_new(origin: Vec3, direction: Vec3) -> Option<Self> {
        if !origin.is_finite() || !direction.is_finite() {
            return None;
        }
        let len_sq = direction.length_squared();
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return None;
        }
        let dir = direction * len_sq.sqrt().recip();
        if !dir.is_finite() {
            return None;
        }
        Some(Self {
            origin,
            direction: dir,
        })
    }
}

/// 拾取命中记录（支持按命中距离升序、同距离按稳定 `id` 升序的确定性全序）。
#[derive(Debug, Clone, Copy, PartialEq)]
struct PickHit {
    id: u32,
    distance: f32,
}

impl PickHit {
    fn cmp_deterministic(&self, other: &Self) -> core::cmp::Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// 确定性 XorShift64* 伪随机数生成器（纯 CPU、无全局状态）。
struct DeterministicRng(u64);

impl DeterministicRng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
        min + u * (max - min)
    }
}

/// 已归一化射线与轴对齐包围盒（AABB）求交（Kay-Kajiya Slab 算法，避免重复归一化引入 ULP 漂移）。
fn ray_intersects_aabb_normalized(ray: Ray, aabb: Aabb) -> Option<f32> {
    if !aabb.is_valid() {
        return None;
    }

    let origin_arr = ray.origin.to_array();
    let dir_arr = ray.direction.to_array();
    let mut t_min = 0.0_f32;
    let mut t_max = f32::INFINITY;

    for axis in 0..3 {
        let o = origin_arr[axis];
        let d = dir_arr[axis];
        let b_min = aabb.min[axis];
        let b_max = aabb.max[axis];

        if d.abs() <= 1e-12 {
            // 射线与该轴平板平行：起点必须落在 `[b_min, b_max]` 闭区间内。
            if o < b_min || o > b_max {
                return None;
            }
            continue;
        }

        let inv_d = d.recip();
        let mut t0 = (b_min - o) * inv_d;
        let mut t1 = (b_max - o) * inv_d;
        if !t0.is_finite() || !t1.is_finite() {
            return None;
        }
        if t0 > t1 {
            core::mem::swap(&mut t0, &mut t1);
        }

        t_min = t_min.max(t0);
        t_max = t_max.min(t1);
        if t_max < t_min {
            return None;
        }
    }

    if t_max < 0.0 || !t_min.is_finite() {
        return None;
    }
    Some(t_min.max(0.0))
}

/// 射线与轴对齐包围盒（AABB）求交（Kay-Kajiya Slab 算法，含平行轴与非有限值防护）。
///
/// - 命中时返回最近非负参数距离 `t >= 0.0`（起点位于 AABB 内部或表面时返回 `0.0`）；
/// - 反向射线、未命中或非法输入返回 `None`，绝不触发 panic。
fn ray_intersects_aabb(origin: Vec3, direction: Vec3, aabb: Aabb) -> Option<f32> {
    let ray = Ray::try_new(origin, direction)?;
    ray_intersects_aabb_normalized(ray, aabb)
}

/// 射线与球体求交（解析二次方程，覆盖相切、内部起点与退化半径防护）。
fn ray_intersects_sphere(origin: Vec3, direction: Vec3, center: Vec3, radius: f32) -> Option<f32> {
    let ray = Ray::try_new(origin, direction)?;
    if !center.is_finite() || !radius.is_finite() || radius < 0.0 {
        return None;
    }

    let oc = ray.origin - center;
    let oc_len_sq = oc.length_squared();
    let r_sq = radius * radius;
    if !oc_len_sq.is_finite() || !r_sq.is_finite() {
        return None;
    }
    // 起点在球体内部或表面时直接返回 0.0。
    if oc_len_sq <= r_sq {
        return Some(0.0);
    }

    let b = oc.dot(ray.direction);
    // 球心在射线后方且起点在球外，必不相交。
    if b > 0.0 {
        return None;
    }
    let c = oc_len_sq - r_sq;
    let disc = b * b - c;
    if !disc.is_finite() || disc < -EPSILON {
        return None;
    }
    let sqrt_disc = disc.max(0.0).sqrt();
    let t = -b - sqrt_disc;
    if t.is_finite() && t >= 0.0 {
        Some(t)
    } else {
        None
    }
}

/// 射线与三角形双面求交（Möller-Trumbore 算法），命中时返回 `(t, u, v)`。
fn ray_intersects_triangle(
    origin: Vec3,
    direction: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
) -> Option<(f32, f32, f32)> {
    let ray = Ray::try_new(origin, direction)?;
    if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
        return None;
    }

    let edge1 = v1 - v0;
    let edge2 = v2 - v0;
    let pvec = ray.direction.cross(edge2);
    let det = edge1.dot(pvec);
    if !det.is_finite() || det.abs() <= EPSILON {
        return None;
    }

    let inv_det = det.recip();
    let tvec = ray.origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !u.is_finite() || !(-EPSILON..=1.0 + EPSILON).contains(&u) {
        return None;
    }

    let qvec = tvec.cross(edge1);
    let v = ray.direction.dot(qvec) * inv_det;
    if !v.is_finite() || v < -EPSILON || u + v > 1.0 + EPSILON {
        return None;
    }

    let t = edge2.dot(qvec) * inv_det;
    if !t.is_finite() || t < -EPSILON {
        return None;
    }
    Some((t.max(0.0), u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
}

/// 对有序/无序候选列表执行确定性全量射线拾取（按距离升序 + 稳定 ID 升序）。
fn pick_aabbs_bruteforce(items: &[BvhItem], origin: Vec3, direction: Vec3) -> Vec<PickHit> {
    let Some(ray) = Ray::try_new(origin, direction) else {
        return Vec::new();
    };
    let mut hits: Vec<PickHit> = items
        .iter()
        .filter_map(|item| {
            ray_intersects_aabb_normalized(ray, item.bounds).map(|distance| PickHit {
                id: item.id,
                distance,
            })
        })
        .collect();
    hits.sort_by(PickHit::cmp_deterministic);
    hits
}

/// 借助 `Bvh::root_bounds`、`Bvh::query_aabb` 与 `Bvh::bounds_of` 执行空间剪枝后的确定性射线拾取。
fn pick_aabbs_via_bvh(bvh: &Bvh, origin: Vec3, direction: Vec3) -> Vec<PickHit> {
    let Some(ray) = Ray::try_new(origin, direction) else {
        return Vec::new();
    };
    let Some(root_bounds) = bvh.root_bounds() else {
        return Vec::new();
    };
    let Some(t_enter) = ray_intersects_aabb_normalized(ray, root_bounds) else {
        return Vec::new();
    };

    // 计算射线穿出根节点包围盒的保守上界，构造射线线段对应的紧致 AABB 以驱动 BVH 剪枝。
    let root_diag = root_bounds.extents_vec3().length();
    let max_t = t_enter + root_diag + 1.0;
    let p_start = ray.origin + ray.direction * t_enter;
    let p_end = ray.origin + ray.direction * max_t;
    let ray_aabb = Aabb::from_vec3(p_start.min(p_end), p_start.max(p_end));

    let mut candidate_ids = Vec::new();
    bvh.query_aabb(ray_aabb, &mut candidate_ids);

    let mut hits: Vec<PickHit> = candidate_ids
        .into_iter()
        .filter_map(|id| {
            let bounds = bvh.bounds_of(id)?;
            ray_intersects_aabb_normalized(ray, bounds).map(|distance| PickHit { id, distance })
        })
        .collect();
    hits.sort_by(PickHit::cmp_deterministic);
    hits
}

#[test]
fn ray_aabb_exact_hit_grazing_reverse_inside_and_degenerate_inputs() {
    let unit_box = Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);

    // 正面精确命中：从 z = -5 沿 +Z 射向 [-1, 1]^3，命中距离必为 4.0。
    let hit = ray_intersects_aabb(Vec3::new(0.0, 0.0, -5.0), Vec3::Z, unit_box)
        .expect("frontal ray must hit unit AABB");
    assert!((hit - 4.0).abs() < EPSILON, "expected t=4.0, got {hit}");

    // 切面与切边命中：射线紧贴 x = 1.0 面及 (x = 1.0, y = 1.0) 棱边。
    let grazing_face = ray_intersects_aabb(Vec3::new(1.0, 0.0, -5.0), Vec3::Z, unit_box)
        .expect("grazing face ray must hit");
    assert!((grazing_face - 4.0).abs() < EPSILON);

    let grazing_edge = ray_intersects_aabb(Vec3::new(1.0, 1.0, -5.0), Vec3::Z, unit_box)
        .expect("grazing edge ray must hit");
    assert!((grazing_edge - 4.0).abs() < EPSILON);

    // 略微偏离边界的平行射线必须未命中。
    assert!(ray_intersects_aabb(Vec3::new(1.0001, 0.0, -5.0), Vec3::Z, unit_box).is_none());

    // 反向射线：背离包围盒方向不得命中。
    assert!(ray_intersects_aabb(Vec3::new(0.0, 0.0, -5.0), -Vec3::Z, unit_box).is_none());

    // 起点位于包围盒内部与表面：返回 t = 0.0。
    let inside = ray_intersects_aabb(Vec3::new(0.25, -0.5, 0.0), Vec3::X, unit_box)
        .expect("origin inside AABB must hit at t=0");
    assert_eq!(inside.to_bits(), 0.0_f32.to_bits());

    let on_surface = ray_intersects_aabb(Vec3::new(-1.0, 0.0, 0.0), -Vec3::X, unit_box)
        .expect("origin on AABB boundary must hit at t=0");
    assert_eq!(on_surface.to_bits(), 0.0_f32.to_bits());

    // 零方向向量与极小退化方向向量：安全返回 None，零 panic。
    assert!(ray_intersects_aabb(Vec3::ZERO, Vec3::ZERO, unit_box).is_none());
    assert!(ray_intersects_aabb(Vec3::ZERO, Vec3::splat(1e-10), unit_box).is_none());

    // NaN / +Inf / -Inf 畸形射线与非法 AABB：全部安全返回 None，零 panic。
    let bad_vectors = [
        Vec3::new(f32::NAN, 0.0, 0.0),
        Vec3::new(0.0, f32::INFINITY, 0.0),
        Vec3::new(0.0, 0.0, f32::NEG_INFINITY),
        Vec3::splat(f32::NAN),
    ];
    for bad in bad_vectors {
        assert!(ray_intersects_aabb(bad, Vec3::Z, unit_box).is_none());
        assert!(ray_intersects_aabb(Vec3::ZERO, bad, unit_box).is_none());
    }

    let bad_boxes = [
        Aabb::new([1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]),
        Aabb::new([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]),
        Aabb::new([0.0, 0.0, 0.0], [f32::INFINITY, 1.0, 1.0]),
        Aabb::new([f32::NEG_INFINITY, 0.0, 0.0], [1.0, 1.0, 1.0]),
    ];
    for bad_box in bad_boxes {
        assert!(ray_intersects_aabb(Vec3::new(0.0, 0.0, -5.0), Vec3::Z, bad_box).is_none());
    }
}

#[test]
fn ray_sphere_exact_hit_tangent_reverse_inside_and_degenerate_inputs() {
    let center = Vec3::new(0.0, 0.0, 5.0);
    let radius = 2.0_f32;

    // 球心正中命中：t = 5.0 - 2.0 = 3.0。
    let hit = ray_intersects_sphere(Vec3::ZERO, Vec3::Z, center, radius)
        .expect("ray aimed at sphere center must hit");
    assert!((hit - 3.0).abs() < EPSILON, "expected t=3.0, got {hit}");

    // 切线擦边命中：y = radius 处恰好相切，t = 5.0。
    let tangent = ray_intersects_sphere(Vec3::new(0.0, radius, 0.0), Vec3::Z, center, radius)
        .expect("tangent ray must hit sphere");
    assert!(
        (tangent - 5.0).abs() < 1e-4,
        "expected tangent t=5.0, got {tangent}"
    );

    // 略微超出半径的平行射线必须未命中。
    assert!(
        ray_intersects_sphere(Vec3::new(0.0, radius + 1e-3, 0.0), Vec3::Z, center, radius)
            .is_none()
    );

    // 反向射线不得命中。
    assert!(ray_intersects_sphere(Vec3::ZERO, -Vec3::Z, center, radius).is_none());

    // 起点在球体内部与表面：返回 t = 0.0。
    let inside = ray_intersects_sphere(Vec3::new(0.5, 0.0, 5.0), Vec3::X, center, radius)
        .expect("origin inside sphere must hit at t=0");
    assert_eq!(inside.to_bits(), 0.0_f32.to_bits());

    let surface = ray_intersects_sphere(Vec3::new(0.0, 0.0, 3.0), -Vec3::Z, center, radius)
        .expect("origin on sphere surface must hit at t=0");
    assert_eq!(surface.to_bits(), 0.0_f32.to_bits());

    // 零方向、负半径与 NaN / ±Inf 畸形输入：安全返回 None，零 panic。
    assert!(ray_intersects_sphere(Vec3::ZERO, Vec3::ZERO, center, radius).is_none());
    assert!(ray_intersects_sphere(Vec3::ZERO, Vec3::Z, center, -1.0).is_none());
    assert!(ray_intersects_sphere(Vec3::ZERO, Vec3::Z, center, f32::NAN).is_none());
    assert!(ray_intersects_sphere(Vec3::ZERO, Vec3::Z, center, f32::INFINITY).is_none());
    assert!(ray_intersects_sphere(Vec3::splat(f32::NAN), Vec3::Z, center, radius).is_none());
    assert!(
        ray_intersects_sphere(
            Vec3::ZERO,
            Vec3::Z,
            Vec3::new(0.0, f32::NEG_INFINITY, 0.0),
            radius
        )
        .is_none()
    );
}

#[test]
fn ray_triangle_exact_hit_edge_reverse_coplanar_and_degenerate_inputs() {
    let v0 = Vec3::new(0.0, 0.0, 3.0);
    let v1 = Vec3::new(2.0, 0.0, 3.0);
    let v2 = Vec3::new(0.0, 2.0, 3.0);

    // 三角形重心附近精确命中。
    let (t, u, v) = ray_intersects_triangle(Vec3::new(0.5, 0.5, 0.0), Vec3::Z, v0, v1, v2)
        .expect("interior ray must hit triangle");
    assert!((t - 3.0).abs() < EPSILON);
    assert!((u - 0.25).abs() < EPSILON);
    assert!((v - 0.25).abs() < EPSILON);
    assert!(u + v <= 1.0 + EPSILON);

    // 切边与顶点精确命中。
    let (t_edge, _, _) = ray_intersects_triangle(Vec3::new(1.0, 0.0, 0.0), Vec3::Z, v0, v1, v2)
        .expect("edge ray must hit triangle");
    assert!((t_edge - 3.0).abs() < EPSILON);

    let (t_vertex, _, _) = ray_intersects_triangle(Vec3::new(0.0, 2.0, 0.0), Vec3::Z, v0, v1, v2)
        .expect("vertex ray must hit triangle");
    assert!((t_vertex - 3.0).abs() < EPSILON);

    // 略微偏出斜边必须未命中。
    assert!(ray_intersects_triangle(Vec3::new(1.01, 1.01, 0.0), Vec3::Z, v0, v1, v2).is_none());

    // 反向射线与平行/共面射线不得命中。
    assert!(ray_intersects_triangle(Vec3::new(0.5, 0.5, 0.0), -Vec3::Z, v0, v1, v2).is_none());
    assert!(ray_intersects_triangle(Vec3::new(-1.0, 0.5, 3.0), Vec3::X, v0, v1, v2).is_none());

    // 起点恰好位于三角形平面内：返回 t = 0.0。
    let (t_on_plane, _, _) = ray_intersects_triangle(Vec3::new(0.5, 0.5, 3.0), Vec3::Z, v0, v1, v2)
        .expect("origin on triangle must hit at t=0");
    assert_eq!(t_on_plane.to_bits(), 0.0_f32.to_bits());

    // 退化共线三角形、零方向及 NaN / ±Inf 输入：安全返回 None，零 panic。
    let collinear_v2 = Vec3::new(4.0, 0.0, 3.0);
    assert!(
        ray_intersects_triangle(Vec3::new(1.0, 0.0, 0.0), Vec3::Z, v0, v1, collinear_v2).is_none()
    );
    assert!(ray_intersects_triangle(Vec3::ZERO, Vec3::ZERO, v0, v1, v2).is_none());
    let nan_origin = Vec3::new(f32::NAN, 0.0, 0.0);
    let inf_v1 = Vec3::new(f32::INFINITY, 0.0, 3.0);
    let neg_inf_dir = Vec3::new(0.0, 0.0, f32::NEG_INFINITY);
    assert!(ray_intersects_triangle(nan_origin, Vec3::Z, v0, v1, v2).is_none());
    assert!(ray_intersects_triangle(Vec3::ZERO, Vec3::Z, v0, inf_v1, v2).is_none());
    assert!(ray_intersects_triangle(Vec3::ZERO, neg_inf_dir, v0, v1, v2).is_none());
}

#[test]
fn bvh_aabb_bounds_and_invalid_input_zero_panic_invariants() {
    let base = Aabb::new([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
    let touching_face = Aabb::new([2.0, 0.0, 0.0], [4.0, 2.0, 2.0]);
    let touching_corner = Aabb::new([2.0, 2.0, 2.0], [3.0, 3.0, 3.0]);
    let separated = Aabb::new([2.0001, 0.0, 0.0], [4.0, 2.0, 2.0]);

    assert!(aabb_intersects(base, touching_face));
    assert!(aabb_intersects(base, touching_corner));
    assert!(!aabb_intersects(base, separated));

    // 混合有效与畸形 AABB 构建 BVH：非法条目被过滤且零 panic。
    let mixed_items = [
        BvhItem::new(10, base),
        BvhItem::new(11, Aabb::new([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0])),
        BvhItem::new(12, Aabb::new([5.0, 5.0, 5.0], [1.0, 1.0, 1.0])),
        BvhItem::new(13, Aabb::new([0.0, 0.0, 0.0], [f32::INFINITY, 1.0, 1.0])),
        BvhItem::new(14, touching_face),
    ];
    let mut bvh = Bvh::build(&mixed_items);
    assert_eq!(bvh.len(), 2);
    assert!(bvh.bounds_of(10).is_some());
    assert!(bvh.bounds_of(14).is_some());
    assert!(bvh.bounds_of(11).is_none());

    // 非法查询盒与非法增量更新不修改树结构且零 panic。
    let mut out = Vec::new();
    bvh.query_aabb(Aabb::new([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]), &mut out);
    bvh.query_aabb(Aabb::new([3.0, 3.0, 3.0], [1.0, 1.0, 1.0]), &mut out);
    assert!(out.is_empty());
    assert!(!bvh.update(
        10,
        Aabb::new([f32::NEG_INFINITY, 0.0, 0.0], [1.0, 1.0, 1.0])
    ));
    assert_eq!(bvh.bounds_of(10), Some(base));

    // `transform_aabb` 经旋转+平移+缩放后必须严格包含全部 8 个变换后角点。
    let model = compose_trs(
        Vec3::new(3.0, -2.0, 5.0),
        Quat::from_rotation_y(FRAC_PI_4) * Quat::from_rotation_x(0.35),
        Vec3::new(1.5, 0.75, 2.0),
    );
    let world = transform_aabb(base, model);
    assert!(world.is_valid());
    for &x in &[base.min[0], base.max[0]] {
        for &y in &[base.min[1], base.max[1]] {
            for &z in &[base.min[2], base.max[2]] {
                let p = model.transform_point3(Vec3::new(x, y, z));
                assert!(p.x >= world.min[0] - 1e-4 && p.x <= world.max[0] + 1e-4);
                assert!(p.y >= world.min[1] - 1e-4 && p.y <= world.max[1] + 1e-4);
                assert!(p.z >= world.min[2] - 1e-4 && p.z <= world.max[2] + 1e-4);
            }
        }
    }
}

#[test]
fn multi_target_overlapping_picking_deterministic_distance_and_id_tiebreak() {
    // 构造多组重叠目标：
    // - 距离 t = 2.0 处：ID 42、7、100 三个完全重合包围盒（强制平局决胜）；
    // - 距离 t = 5.0 处：ID 30、3 两个部分重叠但前沿面相同的包围盒；
    // - 距离 t = 1.0 处：ID 99（最近单目标）；
    // - 射线后方与侧方干扰项：ID 500、501（不得命中）。
    let items_order_a = vec![
        BvhItem::new(42, Aabb::new([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0])),
        BvhItem::new(30, Aabb::new([-2.0, -2.0, 5.0], [2.0, 2.0, 9.0])),
        BvhItem::new(7, Aabb::new([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0])),
        BvhItem::new(500, Aabb::new([-1.0, -1.0, -10.0], [1.0, 1.0, -2.0])),
        BvhItem::new(99, Aabb::new([-0.5, -0.5, 1.0], [0.5, 0.5, 3.0])),
        BvhItem::new(100, Aabb::new([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0])),
        BvhItem::new(3, Aabb::new([-1.5, -1.5, 5.0], [1.5, 1.5, 8.0])),
        BvhItem::new(501, Aabb::new([10.0, 10.0, 2.0], [12.0, 12.0, 4.0])),
    ];
    let mut items_order_b = items_order_a.clone();
    items_order_b.reverse();

    let bvh_a = Bvh::build(&items_order_a);
    let bvh_b = Bvh::build(&items_order_b);

    let origin = Vec3::ZERO;
    let direction = Vec3::Z;

    let hits_a = pick_aabbs_via_bvh(&bvh_a, origin, direction);
    let hits_b = pick_aabbs_via_bvh(&bvh_b, origin, direction);
    let brute = pick_aabbs_bruteforce(&items_order_a, origin, direction);

    let expected_ids = vec![99, 7, 42, 100, 3, 30];
    let actual_ids: Vec<u32> = hits_a.iter().map(|h| h.id).collect();
    assert_eq!(
        actual_ids, expected_ids,
        "overlapping picks must sort by distance ascending then stable id ascending"
    );

    // 乱序构建的 BVH 与暴力拾取结果必须逐比特一致。
    assert_eq!(hits_a.len(), hits_b.len());
    assert_eq!(hits_a.len(), brute.len());
    for ((a, b), r) in hits_a.iter().zip(hits_b.iter()).zip(brute.iter()) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.id, r.id);
        assert_eq!(a.distance.to_bits(), b.distance.to_bits());
        assert_eq!(a.distance.to_bits(), r.distance.to_bits());
    }
}

#[test]
fn bvh_raycast_picking_dual_run_bit_identical_and_matches_bruteforce() {
    fn execute_picking_workload() -> Vec<Vec<(u32, u32)>> {
        let mut rng = DeterministicRng(0x5755_5241_5943_4153);
        let mut items = Vec::with_capacity(512);

        for id in 0..512_u32 {
            let cx = rng.range_f32(-30.0, 30.0);
            let cy = rng.range_f32(-12.0, 12.0);
            let cz = rng.range_f32(-30.0, 30.0);
            let local = Aabb::new([-0.6, -0.4, -0.8], [0.6, 0.4, 0.8]);
            let rot = Quat::from_rotation_y(rng.range_f32(-3.0, 3.0));
            let scale = Vec3::new(
                rng.range_f32(0.5, 2.0),
                rng.range_f32(0.5, 2.0),
                rng.range_f32(0.5, 2.0),
            );
            let world = transform_aabb(local, compose_trs(Vec3::new(cx, cy, cz), rot, scale));
            items.push(BvhItem::new(id, world));
        }

        let mut bvh = Bvh::build(&items);

        // 执行动态更新、删除、插入、refit 与 rebuild，验证动态维护后的拾取一致性。
        for item in items.iter_mut().take(32) {
            let shift = Vec3::new(2.5, -1.0, 1.5);
            item.bounds = Aabb::from_vec3(
                item.bounds.min_vec3() + shift,
                item.bounds.max_vec3() + shift,
            );
            assert!(bvh.update(item.id, item.bounds));
        }
        for id in 32..48_u32 {
            assert!(bvh.remove(id));
        }
        items.retain(|it| !(32..48).contains(&it.id));

        for id in 600..616_u32 {
            let bb = Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
            assert!(bvh.insert(id, bb));
            items.push(BvhItem::new(id, bb));
        }
        bvh.refit();
        bvh.rebuild();

        // 发射 64 条覆盖不同角度、内部起点与反向的确定性射线。
        let mut signatures = Vec::with_capacity(64);
        for ray_idx in 0..64_u32 {
            let origin = if ray_idx % 8 == 0 {
                Vec3::ZERO
            } else {
                Vec3::new(
                    rng.range_f32(-40.0, 40.0),
                    rng.range_f32(-18.0, 18.0),
                    rng.range_f32(-40.0, 40.0),
                )
            };
            let target = Vec3::new(
                rng.range_f32(-15.0, 15.0),
                rng.range_f32(-6.0, 6.0),
                rng.range_f32(-15.0, 15.0),
            );
            let dir = target - origin;

            let bvh_hits = pick_aabbs_via_bvh(&bvh, origin, dir);
            let brute_hits = pick_aabbs_bruteforce(&items, origin, dir);

            assert_eq!(
                bvh_hits.len(),
                brute_hits.len(),
                "ray {ray_idx}: BVH hit count must match brute-force"
            );
            for (h_bvh, h_brute) in bvh_hits.iter().zip(brute_hits.iter()) {
                assert_eq!(h_bvh.id, h_brute.id);
                assert_eq!(h_bvh.distance.to_bits(), h_brute.distance.to_bits());
            }

            let sig: Vec<(u32, u32)> = bvh_hits
                .iter()
                .map(|h| (h.id, h.distance.to_bits()))
                .collect();
            signatures.push(sig);
        }

        signatures
    }

    let run_1 = execute_picking_workload();
    let run_2 = execute_picking_workload();
    assert_eq!(
        run_1, run_2,
        "dual runs of BVH raycast picking must be bit-for-bit identical"
    );
    assert!(
        run_1.iter().any(|hits| !hits.is_empty()),
        "workload must produce non-empty raycast hits"
    );
}
