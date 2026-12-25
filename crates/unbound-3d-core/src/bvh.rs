//! 基于 SAH（表面积启发式）与中位划分回退的静态/动态精细 BVH 加速结构（纯 CPU、100% 确定性）。
//!
//! 特性：
//! - 批量构建采用 12 桶分箱 SAH（退化或小规模区间自动回退中位划分），兼顾构建速度与查询剪枝效率；
//! - 支持 O(log N) 增量 `insert`、`update`、`remove`、`refit` 与全量 `rebuild`；
//! - 严禁遍历 `HashMap`，所有映射使用 `BTreeMap` 与平铺数组，保证跨平台 100% 确定性；
//! - `query_frustum` 利用 [`FrustumIntersection::Inside`] 对完全可见子树免检快路径收录。

use std::collections::BTreeMap;

use crate::culling::{Frustum, FrustumIntersection};
use crate::mesh::Aabb;

const INVALID_NODE: u32 = u32::MAX;
const SAH_BUCKETS: usize = 12;

/// BVH 构建输入条目（关联稳定外部实例标识与世界空间包围盒）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhItem {
    /// 外部稳定实例标识（由调用方保证唯一）。
    pub id: u32,
    /// 实例当前的世界空间轴对齐包围盒。
    pub bounds: Aabb,
}

impl BvhItem {
    /// 构造单个 BVH 条目。
    #[inline]
    #[must_use]
    pub const fn new(id: u32, bounds: Aabb) -> Self {
        Self { id, bounds }
    }
}

#[derive(Debug, Clone, Copy)]
enum BvhNodeKind {
    Internal { left: u32, right: u32 },
    Leaf { id: u32 },
    Free,
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bounds: Aabb,
    parent: u32,
    kind: BvhNodeKind,
}

impl BvhNode {
    const fn free() -> Self {
        Self {
            bounds: Aabb::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            parent: INVALID_NODE,
            kind: BvhNodeKind::Free,
        }
    }
}

/// 静态/动态精细层次包围盒树（Bounding Volume Hierarchy）。
#[derive(Debug, Clone, Default)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    free_list: Vec<u32>,
    root: Option<u32>,
    item_to_leaf: BTreeMap<u32, u32>,
}

impl Bvh {
    /// 创建空 BVH。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 通过 SAH（表面积启发式）与中位划分回退批量构建 BVH。
    ///
    /// 非法包围盒（含 `NaN`/`Inf` 或 `min > max`）会被自动跳过；若存在重复 `id`，保留最后出现条目。
    #[must_use]
    pub fn build(items: &[BvhItem]) -> Self {
        // 用 BTreeMap 去重并保证确定性输入顺序。
        let mut dedup = BTreeMap::new();
        for &item in items {
            if item.bounds.is_valid() {
                dedup.insert(item.id, item.bounds);
            }
        }
        let mut build_items: Vec<BvhItem> = dedup
            .into_iter()
            .map(|(id, bounds)| BvhItem { id, bounds })
            .collect();

        if build_items.is_empty() {
            return Self::new();
        }

        let capacity = build_items.len().saturating_mul(2);
        let mut bvh = Self {
            nodes: Vec::with_capacity(capacity),
            free_list: Vec::new(),
            root: None,
            item_to_leaf: BTreeMap::new(),
        };
        let root_idx = bvh.build_recursive(&mut build_items, INVALID_NODE);
        bvh.root = Some(root_idx);
        bvh
    }

    /// 返回当前已收录的有效条目数。
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.item_to_leaf.len()
    }

    /// 若树中无任何条目则返回 `true`。
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.item_to_leaf.is_empty()
    }

    /// 返回当前存活节点数（叶子 + 内部节点）。
    #[inline]
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len().saturating_sub(self.free_list.len())
    }

    /// 返回根节点的世界空间总包围盒（空树返回 `None`）。
    #[inline]
    #[must_use]
    pub fn root_bounds(&self) -> Option<Aabb> {
        self.root.map(|r| self.nodes[r as usize].bounds)
    }

    /// 查询指定 `id` 当前在 BVH 中记录的包围盒。
    #[inline]
    #[must_use]
    pub fn bounds_of(&self, id: u32) -> Option<Aabb> {
        self.item_to_leaf
            .get(&id)
            .map(|&leaf_idx| self.nodes[leaf_idx as usize].bounds)
    }

    /// 清空全部节点与索引。
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_list.clear();
        self.root = None;
        self.item_to_leaf.clear();
    }

    /// 增量插入条目（若 `id` 已存在则退化为原地更新并向上 refit）。
    ///
    /// 无效包围盒返回 `false` 且不修改树结构。
    pub fn insert(&mut self, id: u32, bounds: Aabb) -> bool {
        if !bounds.is_valid() {
            return false;
        }
        if self.item_to_leaf.contains_key(&id) {
            return self.update(id, bounds);
        }

        let leaf_idx = self.alloc_node(BvhNode {
            bounds,
            parent: INVALID_NODE,
            kind: BvhNodeKind::Leaf { id },
        });
        self.item_to_leaf.insert(id, leaf_idx);

        let Some(root_idx) = self.root else {
            self.root = Some(leaf_idx);
            return true;
        };

        // 按 SAH 表面积增量最小原则自顶向下选择最佳兄弟节点。
        let sibling_idx = self.find_best_sibling(root_idx, bounds);
        let old_parent = self.nodes[sibling_idx as usize].parent;
        let combined = self.nodes[sibling_idx as usize].bounds.union(bounds);
        let new_parent = self.alloc_node(BvhNode {
            bounds: combined,
            parent: old_parent,
            kind: BvhNodeKind::Internal {
                left: sibling_idx,
                right: leaf_idx,
            },
        });

        self.nodes[sibling_idx as usize].parent = new_parent;
        self.nodes[leaf_idx as usize].parent = new_parent;

        if old_parent == INVALID_NODE {
            self.root = Some(new_parent);
        } else {
            if let BvhNodeKind::Internal { left, right } = &mut self.nodes[old_parent as usize].kind
            {
                if *left == sibling_idx {
                    *left = new_parent;
                } else {
                    *right = new_parent;
                }
            }
            self.refit_ancestors(old_parent);
        }
        true
    }

    /// 增量更新既有条目的包围盒并沿祖先链向上 refit。
    ///
    /// 若 `id` 不存在或 `new_bounds` 非法返回 `false`。
    pub fn update(&mut self, id: u32, new_bounds: Aabb) -> bool {
        if !new_bounds.is_valid() {
            return false;
        }
        let Some(&leaf_idx) = self.item_to_leaf.get(&id) else {
            return false;
        };
        let old_bounds = self.nodes[leaf_idx as usize].bounds;
        if old_bounds == new_bounds {
            return true;
        }
        self.nodes[leaf_idx as usize].bounds = new_bounds;
        let parent = self.nodes[leaf_idx as usize].parent;
        if parent != INVALID_NODE {
            self.refit_ancestors(parent);
        }
        true
    }

    /// 增量移除指定 `id` 并回收节点槽位，同时向上 refit 祖先包围盒。
    pub fn remove(&mut self, id: u32) -> bool {
        let Some(leaf_idx) = self.item_to_leaf.remove(&id) else {
            return false;
        };
        let parent_idx = self.nodes[leaf_idx as usize].parent;
        self.free_node(leaf_idx);

        if parent_idx == INVALID_NODE {
            self.root = None;
            return true;
        }

        let grand_parent = self.nodes[parent_idx as usize].parent;
        let sibling_idx = match self.nodes[parent_idx as usize].kind {
            BvhNodeKind::Internal { left, right } => {
                if left == leaf_idx {
                    right
                } else {
                    left
                }
            }
            BvhNodeKind::Leaf { .. } | BvhNodeKind::Free => return false,
        };
        self.free_node(parent_idx);

        self.nodes[sibling_idx as usize].parent = grand_parent;
        if grand_parent == INVALID_NODE {
            self.root = Some(sibling_idx);
        } else {
            if let BvhNodeKind::Internal { left, right } =
                &mut self.nodes[grand_parent as usize].kind
            {
                if *left == parent_idx {
                    *left = sibling_idx;
                } else {
                    *right = sibling_idx;
                }
            }
            self.refit_ancestors(grand_parent);
        }
        true
    }

    /// 全量自底向上重算所有内部节点包围盒（不改变拓扑）。
    pub fn refit(&mut self) {
        let Some(root_idx) = self.root else {
            return;
        };
        let mut order = Vec::with_capacity(self.node_count());
        let mut stack = vec![root_idx];
        while let Some(idx) = stack.pop() {
            order.push(idx);
            if let BvhNodeKind::Internal { left, right } = self.nodes[idx as usize].kind {
                stack.push(left);
                stack.push(right);
            }
        }
        for idx in order.into_iter().rev() {
            if let BvhNodeKind::Internal { left, right } = self.nodes[idx as usize].kind {
                self.nodes[idx as usize].bounds = self.nodes[left as usize]
                    .bounds
                    .union(self.nodes[right as usize].bounds);
            }
        }
    }

    /// 收集当前全部有效叶子并以 SAH 全量重建平衡 BVH，消除频繁动态更新后的树退化。
    pub fn rebuild(&mut self) {
        let items: Vec<BvhItem> = self
            .item_to_leaf
            .iter()
            .map(|(&id, &leaf_idx)| BvhItem::new(id, self.nodes[leaf_idx as usize].bounds))
            .collect();
        *self = Self::build(&items);
    }

    /// 视锥剔除查询：将所有与 `frustum` 相交或被包含的实例 `id` 追加至 `out`。
    ///
    /// 使用非递归栈遍历，在内部节点判定为 [`FrustumIntersection::Inside`] 时直接免检收集整棵子树。
    pub fn query_frustum(&self, frustum: &Frustum, out: &mut Vec<u32>) {
        let Some(root_idx) = self.root else {
            return;
        };
        let mut stack: Vec<(u32, bool)> = Vec::with_capacity(64);
        stack.push((root_idx, false));

        while let Some((idx, known_inside)) = stack.pop() {
            let node = &self.nodes[idx as usize];
            let child_inside = if known_inside {
                true
            } else {
                match frustum.classify_aabb(node.bounds) {
                    FrustumIntersection::Outside => continue,
                    FrustumIntersection::Inside => true,
                    FrustumIntersection::Intersecting => false,
                }
            };

            match node.kind {
                BvhNodeKind::Leaf { id } => out.push(id),
                BvhNodeKind::Internal { left, right } => {
                    stack.push((right, child_inside));
                    stack.push((left, child_inside));
                }
                BvhNodeKind::Free => {}
            }
        }
    }

    /// 轴对齐包围盒相交查询：将所有与 `query` 重叠的实例 `id` 追加至 `out`。
    pub fn query_aabb(&self, query: Aabb, out: &mut Vec<u32>) {
        if !query.is_valid() {
            return;
        }
        let Some(root_idx) = self.root else {
            return;
        };
        let mut stack = Vec::with_capacity(64);
        stack.push(root_idx);

        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if !aabb_intersects(node.bounds, query) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { id } => out.push(id),
                BvhNodeKind::Internal { left, right } => {
                    stack.push(right);
                    stack.push(left);
                }
                BvhNodeKind::Free => {}
            }
        }
    }

    fn alloc_node(&mut self, node: BvhNode) -> u32 {
        if let Some(idx) = self.free_list.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        }
    }

    fn free_node(&mut self, idx: u32) {
        self.nodes[idx as usize] = BvhNode::free();
        self.free_list.push(idx);
    }

    fn refit_ancestors(&mut self, mut curr: u32) {
        while curr != INVALID_NODE {
            if let BvhNodeKind::Internal { left, right } = self.nodes[curr as usize].kind {
                let merged = self.nodes[left as usize]
                    .bounds
                    .union(self.nodes[right as usize].bounds);
                self.nodes[curr as usize].bounds = merged;
            }
            curr = self.nodes[curr as usize].parent;
        }
    }

    fn find_best_sibling(&self, root_idx: u32, new_bounds: Aabb) -> u32 {
        let mut curr = root_idx;
        while let BvhNodeKind::Internal { left, right } = self.nodes[curr as usize].kind {
            let curr_area = aabb_surface_area(self.nodes[curr as usize].bounds);
            let combined_area =
                aabb_surface_area(self.nodes[curr as usize].bounds.union(new_bounds));
            let direct_cost = combined_area;
            let inherit_cost = if combined_area.is_finite() && curr_area.is_finite() {
                (combined_area - curr_area).max(0.0)
            } else {
                0.0
            };

            let left_node = &self.nodes[left as usize];
            let left_union = aabb_surface_area(left_node.bounds.union(new_bounds));
            let left_cost = if matches!(left_node.kind, BvhNodeKind::Leaf { .. }) {
                left_union + inherit_cost
            } else {
                let old_a = aabb_surface_area(left_node.bounds);
                let delta = if left_union.is_finite() && old_a.is_finite() {
                    (left_union - old_a).max(0.0)
                } else {
                    0.0
                };
                delta + inherit_cost
            };

            let right_node = &self.nodes[right as usize];
            let right_union = aabb_surface_area(right_node.bounds.union(new_bounds));
            let right_cost = if matches!(right_node.kind, BvhNodeKind::Leaf { .. }) {
                right_union + inherit_cost
            } else {
                let old_a = aabb_surface_area(right_node.bounds);
                let delta = if right_union.is_finite() && old_a.is_finite() {
                    (right_union - old_a).max(0.0)
                } else {
                    0.0
                };
                delta + inherit_cost
            };

            if direct_cost < left_cost && direct_cost < right_cost {
                break;
            }
            curr = if left_cost <= right_cost { left } else { right };
        }
        curr
    }

    fn build_recursive(&mut self, items: &mut [BvhItem], parent: u32) -> u32 {
        debug_assert!(!items.is_empty());
        if items.len() == 1 {
            let item = items[0];
            let leaf_idx = self.alloc_node(BvhNode {
                bounds: item.bounds,
                parent,
                kind: BvhNodeKind::Leaf { id: item.id },
            });
            self.item_to_leaf.insert(item.id, leaf_idx);
            return leaf_idx;
        }

        let mut total_bounds = items[0].bounds;
        let first_center = items[0].bounds.center();
        let mut centroid_bounds = Aabb::new(first_center, first_center);
        for item in &items[1..] {
            total_bounds = total_bounds.union(item.bounds);
            let c = item.bounds.center();
            centroid_bounds = centroid_bounds.union(Aabb::new(c, c));
        }

        let split = choose_split_index(items, total_bounds, centroid_bounds);
        let node_idx = self.alloc_node(BvhNode {
            bounds: total_bounds,
            parent,
            kind: BvhNodeKind::Internal {
                left: INVALID_NODE,
                right: INVALID_NODE,
            },
        });

        let (left_slice, right_slice) = items.split_at_mut(split);
        let left_idx = self.build_recursive(left_slice, node_idx);
        let right_idx = self.build_recursive(right_slice, node_idx);
        self.nodes[node_idx as usize].kind = BvhNodeKind::Internal {
            left: left_idx,
            right: right_idx,
        };
        node_idx
    }
}

/// 判断两个有效 AABB 是否存在重叠。
#[inline]
#[must_use]
pub fn aabb_intersects(a: Aabb, b: Aabb) -> bool {
    a.min[0] <= b.max[0]
        && a.max[0] >= b.min[0]
        && a.min[1] <= b.max[1]
        && a.max[1] >= b.min[1]
        && a.min[2] <= b.max[2]
        && a.max[2] >= b.min[2]
}

/// 计算 AABB 的半表面积（用于 SAH 代价评估）。
#[inline]
fn aabb_surface_area(aabb: Aabb) -> f32 {
    let e = aabb.extents();
    let dx = e[0].max(0.0);
    let dy = e[1].max(0.0);
    let dz = e[2].max(0.0);
    dx * dy + dy * dz + dz * dx
}

#[derive(Clone, Copy)]
struct SahBucket {
    count: usize,
    bounds: Option<Aabb>,
}

impl SahBucket {
    const fn empty() -> Self {
        Self {
            count: 0,
            bounds: None,
        }
    }

    fn add(&mut self, aabb: Aabb) {
        self.count += 1;
        self.bounds = Some(match self.bounds {
            Some(existing) => existing.union(aabb),
            None => aabb,
        });
    }
}

/// 优先采用 12 桶分箱 SAH 选择最优切分位置，小集合或退化质心分布自动回退中位划分。
fn choose_split_index(items: &mut [BvhItem], total_bounds: Aabb, centroid_bounds: Aabb) -> usize {
    let n = items.len();
    let mid = n / 2;
    let c_extents = centroid_bounds.extents();
    let best_axis = if c_extents[0] >= c_extents[1] && c_extents[0] >= c_extents[2] {
        0
    } else if c_extents[1] >= c_extents[2] {
        1
    } else {
        2
    };

    // 所有质心几乎重合或数量极少时，按确定性中位划分切分。
    if n <= 4 || c_extents[best_axis] <= 1e-6 {
        items.select_nth_unstable_by(mid, |a, b| {
            let ca = a.bounds.center()[best_axis];
            let cb = b.bounds.center()[best_axis];
            ca.total_cmp(&cb).then_with(|| a.id.cmp(&b.id))
        });
        return mid;
    }

    let total_area = aabb_surface_area(total_bounds).max(1e-6);
    let mut best_cost = f32::INFINITY;
    let mut best_sah_axis = None;
    let mut best_sah_bucket = 0_usize;

    for axis in 0..3 {
        let span = c_extents[axis];
        if span <= 1e-6 {
            continue;
        }
        let min_c = centroid_bounds.min[axis];
        let inv_span = (SAH_BUCKETS as f32) / span;
        let mut buckets = [SahBucket::empty(); SAH_BUCKETS];

        for item in items.iter() {
            let c = item.bounds.center()[axis];
            let raw = ((c - min_c) * inv_span) as usize;
            let b = raw.min(SAH_BUCKETS - 1);
            buckets[b].add(item.bounds);
        }

        let mut prefix_bounds: [Option<Aabb>; SAH_BUCKETS] = [None; SAH_BUCKETS];
        let mut prefix_counts = [0_usize; SAH_BUCKETS];
        let mut acc_bounds: Option<Aabb> = None;
        let mut acc_count = 0_usize;
        for i in 0..SAH_BUCKETS {
            acc_count += buckets[i].count;
            if let Some(bb) = buckets[i].bounds {
                acc_bounds = Some(match acc_bounds {
                    Some(prev) => prev.union(bb),
                    None => bb,
                });
            }
            prefix_counts[i] = acc_count;
            prefix_bounds[i] = acc_bounds;
        }

        let mut suffix_bounds: Option<Aabb> = None;
        let mut suffix_count = 0_usize;
        for split_bucket in (1..SAH_BUCKETS).rev() {
            suffix_count += buckets[split_bucket].count;
            if let Some(bb) = buckets[split_bucket].bounds {
                suffix_bounds = Some(match suffix_bounds {
                    Some(prev) => prev.union(bb),
                    None => bb,
                });
            }
            let left_count = prefix_counts[split_bucket - 1];
            if left_count == 0 || suffix_count == 0 {
                continue;
            }
            let left_area = prefix_bounds[split_bucket - 1].map_or(0.0, aabb_surface_area);
            let right_area = suffix_bounds.map_or(0.0, aabb_surface_area);
            let cost = 1.0
                + (left_area * (left_count as f32) + right_area * (suffix_count as f32))
                    / total_area;
            if cost < best_cost {
                best_cost = cost;
                best_sah_axis = Some(axis);
                best_sah_bucket = split_bucket;
            }
        }
    }

    if let Some(axis) = best_sah_axis {
        let min_c = centroid_bounds.min[axis];
        let inv_span = (SAH_BUCKETS as f32) / c_extents[axis];
        let split_pos = partition_in_place(items, |item| {
            let c = item.bounds.center()[axis];
            let b = (((c - min_c) * inv_span) as usize).min(SAH_BUCKETS - 1);
            b < best_sah_bucket
        });
        if split_pos > 0 && split_pos < n {
            return split_pos;
        }
    }

    // SAH 切分退化为空侧时回退至最长质心轴的中位划分。
    items.select_nth_unstable_by(mid, |a, b| {
        let ca = a.bounds.center()[best_axis];
        let cb = b.bounds.center()[best_axis];
        ca.total_cmp(&cb).then_with(|| a.id.cmp(&b.id))
    });
    mid
}

fn partition_in_place<T, F>(slice: &mut [T], mut pred: F) -> usize
where
    F: FnMut(&T) -> bool,
{
    let mut left = 0_usize;
    for i in 0..slice.len() {
        if pred(&slice[i]) {
            slice.swap(left, i);
            left += 1;
        }
    }
    left
}

#[cfg(test)]
mod tests {
    use glam::camera::rh::view::look_at_mat4;
    use glam::{Mat4, Vec3};

    use super::{Bvh, BvhItem, aabb_intersects};
    use crate::culling::Frustum;
    use crate::mesh::Aabb;

    /// 确定性 XorShift64* 伪随机数生成器（纯 CPU、无全局状态）。
    struct TestRng(u64);

    impl TestRng {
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

    fn perspective_reverse_z(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let f = (fov_y_rad * 0.5).tan().recip();
        let c22 = near / (far - near);
        let c32 = far * c22;
        Mat4::from_cols_array_2d(&[
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, c22, -1.0],
            [0.0, 0.0, c32, 0.0],
        ])
    }

    fn ortho_zo(half_h: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let half_w = half_h * aspect;
        let inv_z = 1.0 / (near - far);
        Mat4::from_cols_array_2d(&[
            [1.0 / half_w, 0.0, 0.0, 0.0],
            [0.0, 1.0 / half_h, 0.0, 0.0],
            [0.0, 0.0, inv_z, 0.0],
            [0.0, 0.0, near * inv_z, 1.0],
        ])
    }

    fn assert_frustum_matches_bruteforce(bvh: &Bvh, items: &[BvhItem], frustum: &Frustum) {
        let mut bvh_hits = Vec::new();
        bvh.query_frustum(frustum, &mut bvh_hits);
        bvh_hits.sort_unstable();

        let mut brute_hits: Vec<u32> = items
            .iter()
            .filter(|item| frustum.intersects_aabb(item.bounds))
            .map(|item| item.id)
            .collect();
        brute_hits.sort_unstable();

        assert_eq!(
            bvh_hits, brute_hits,
            "BVH frustum query must match brute-force traversal 100%"
        );
    }

    #[test]
    fn bvh_sah_build_matches_brute_force_on_1500_instances_across_multiple_views() {
        let mut rng = TestRng(0xDEAD_BEEF_CAFE_1234);
        let mut items = Vec::with_capacity(1500);
        for id in 0..1500_u32 {
            let cx = rng.range_f32(-80.0, 80.0);
            let cy = rng.range_f32(-25.0, 25.0);
            let cz = rng.range_f32(-80.0, 80.0);
            let hx = rng.range_f32(0.2, 2.5);
            let hy = rng.range_f32(0.2, 2.5);
            let hz = rng.range_f32(0.2, 2.5);
            items.push(BvhItem::new(
                id,
                Aabb::new([cx - hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz + hz]),
            ));
        }

        let bvh = Bvh::build(&items);
        assert_eq!(bvh.len(), 1500);
        assert!(bvh.root_bounds().is_some());

        let views = [
            Frustum::from_view_proj_reverse_z(
                perspective_reverse_z(core::f32::consts::FRAC_PI_3, 16.0 / 9.0, 0.5, 60.0)
                    * look_at_mat4(Vec3::new(0.0, 10.0, 45.0), Vec3::ZERO, Vec3::Y),
            ),
            Frustum::from_view_proj_reverse_z(
                perspective_reverse_z(core::f32::consts::FRAC_PI_4, 1.0, 1.0, 40.0)
                    * look_at_mat4(
                        Vec3::new(-30.0, 15.0, -30.0),
                        Vec3::new(10.0, 0.0, 10.0),
                        Vec3::Y,
                    ),
            ),
            Frustum::from_view_proj(
                ortho_zo(25.0, 1.0, 1.0, 120.0)
                    * look_at_mat4(Vec3::new(40.0, 60.0, 40.0), Vec3::ZERO, Vec3::Y),
            ),
        ];

        for frustum in &views {
            assert_frustum_matches_bruteforce(&bvh, &items, frustum);
        }
    }

    #[test]
    fn bvh_incremental_insert_update_remove_refit_and_rebuild_match_brute_force() {
        let mut rng = TestRng(0x1337_4242_ABCD_9876);
        let mut items: Vec<BvhItem> = (0..256_u32)
            .map(|id| {
                let cx = rng.range_f32(-30.0, 30.0);
                let cy = rng.range_f32(-10.0, 10.0);
                let cz = rng.range_f32(-30.0, 30.0);
                BvhItem::new(
                    id,
                    Aabb::new(
                        [cx - 1.0, cy - 1.0, cz - 1.0],
                        [cx + 1.0, cy + 1.0, cz + 1.0],
                    ),
                )
            })
            .collect();

        let mut bvh = Bvh::build(&items);

        // 增量更新 64 个物体到全新位置。
        for item in items.iter_mut().take(64) {
            let cx = rng.range_f32(-50.0, 50.0);
            let cy = rng.range_f32(-15.0, 15.0);
            let cz = rng.range_f32(-50.0, 50.0);
            item.bounds = Aabb::new(
                [cx - 1.5, cy - 0.5, cz - 1.5],
                [cx + 1.5, cy + 0.5, cz + 1.5],
            );
            assert!(bvh.update(item.id, item.bounds));
        }

        // 增量删除 40 个物体。
        for id in 64..104_u32 {
            assert!(bvh.remove(id));
        }
        items.retain(|item| !(64..104).contains(&item.id));

        // 增量插入 48 个新物体（覆盖旧槽位复用）。
        for id in 300..348_u32 {
            let cx = rng.range_f32(-40.0, 40.0);
            let cy = rng.range_f32(-10.0, 10.0);
            let cz = rng.range_f32(-40.0, 40.0);
            let bb = Aabb::new(
                [cx - 0.8, cy - 0.8, cz - 0.8],
                [cx + 0.8, cy + 0.8, cz + 0.8],
            );
            assert!(bvh.insert(id, bb));
            items.push(BvhItem::new(id, bb));
        }

        assert_eq!(bvh.len(), items.len());

        let frustum = Frustum::from_view_proj_reverse_z(
            perspective_reverse_z(core::f32::consts::FRAC_PI_3, 4.0 / 3.0, 0.5, 55.0)
                * look_at_mat4(Vec3::new(0.0, 12.0, 32.0), Vec3::ZERO, Vec3::Y),
        );
        assert_frustum_matches_bruteforce(&bvh, &items, &frustum);

        // AABB 查询与暴力遍历 100% 一致。
        let query_box = Aabb::new([-12.0, -5.0, -12.0], [12.0, 5.0, 12.0]);
        let mut bvh_aabb_hits = Vec::new();
        bvh.query_aabb(query_box, &mut bvh_aabb_hits);
        bvh_aabb_hits.sort_unstable();
        let mut brute_aabb_hits: Vec<u32> = items
            .iter()
            .filter(|item| aabb_intersects(item.bounds, query_box))
            .map(|item| item.id)
            .collect();
        brute_aabb_hits.sort_unstable();
        assert_eq!(bvh_aabb_hits, brute_aabb_hits);

        // refit 与 rebuild 后仍与暴力遍历 100% 一致。
        bvh.refit();
        assert_frustum_matches_bruteforce(&bvh, &items, &frustum);
        bvh.rebuild();
        assert_eq!(bvh.len(), items.len());
        assert_frustum_matches_bruteforce(&bvh, &items, &frustum);
    }

    #[test]
    fn bvh_handles_degenerate_coincident_centroids_and_edge_cases() {
        // 32 个完全重合质心的包围盒（强制触发中位划分回退）。
        let coincident: Vec<BvhItem> = (0..32_u32)
            .map(|id| BvhItem::new(id, Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])))
            .collect();
        let bvh = Bvh::build(&coincident);
        assert_eq!(bvh.len(), 32);

        let frustum = Frustum::from_view_proj_reverse_z(
            perspective_reverse_z(core::f32::consts::FRAC_PI_3, 1.0, 0.1, 20.0)
                * look_at_mat4(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y),
        );
        assert_frustum_matches_bruteforce(&bvh, &coincident, &frustum);

        // 无效包围盒与空树边界。
        let mut empty = Bvh::new();
        assert!(empty.is_empty());
        assert!(!empty.insert(1, Aabb::new([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0])));
        assert!(!empty.remove(1));
        assert!(empty.insert(7, Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])));
        assert_eq!(empty.len(), 1);
        assert!(empty.remove(7));
        assert!(empty.is_empty());
        assert!(empty.root_bounds().is_none());
    }

    #[test]
    fn bvh_stress_10000_nodes_including_zero_volume_and_double_run_determinism() {
        const COUNT: u32 = 10_000;

        fn build_and_query(seed: u64) -> (Vec<u32>, Vec<u32>) {
            let mut rng = TestRng(seed);
            let mut items = Vec::with_capacity(COUNT as usize);
            for id in 0..COUNT {
                let cx = rng.range_f32(-120.0, 120.0);
                let cy = rng.range_f32(-40.0, 40.0);
                let cz = rng.range_f32(-120.0, 120.0);
                let bounds = if id % 16 == 0 {
                    // 周期性混入退化零体积点包围盒，验证 SAH 构建与剔除均无 NaN/除零。
                    Aabb::new([cx, cy, cz], [cx, cy, cz])
                } else {
                    let hx = rng.range_f32(0.1, 2.0);
                    let hy = rng.range_f32(0.1, 2.0);
                    let hz = rng.range_f32(0.1, 2.0);
                    Aabb::new([cx - hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz + hz])
                };
                items.push(BvhItem::new(id, bounds));
            }

            let mut bvh = Bvh::build(&items);
            assert_eq!(bvh.len(), COUNT as usize);

            // 增量更新 500 个节点并触发一次 refit，验证大规模动态维护。
            for item in items.iter_mut().take(500) {
                let cx = rng.range_f32(-100.0, 100.0);
                let cy = rng.range_f32(-30.0, 30.0);
                let cz = rng.range_f32(-100.0, 100.0);
                item.bounds = Aabb::new(
                    [cx - 1.0, cy - 1.0, cz - 1.0],
                    [cx + 1.0, cy + 1.0, cz + 1.0],
                );
                assert!(bvh.update(item.id, item.bounds));
            }
            bvh.refit();

            let frustum = Frustum::from_view_proj_reverse_z(
                perspective_reverse_z(core::f32::consts::FRAC_PI_3, 16.0 / 9.0, 0.5, 160.0)
                    * look_at_mat4(Vec3::new(0.0, 20.0, 90.0), Vec3::ZERO, Vec3::Y),
            );
            assert_frustum_matches_bruteforce(&bvh, &items, &frustum);

            let mut hits = Vec::new();
            bvh.query_frustum(&frustum, &mut hits);
            let mut sorted = hits.clone();
            sorted.sort_unstable();
            (hits, sorted)
        }

        let (raw_a, sorted_a) = build_and_query(0xB00B_1000_DEAD_C0DE);
        let (raw_b, sorted_b) = build_and_query(0xB00B_1000_DEAD_C0DE);
        assert!(!raw_a.is_empty());
        assert_eq!(
            raw_a, raw_b,
            "10k BVH traversal order must be deterministic"
        );
        assert_eq!(sorted_a, sorted_b);
    }
}
