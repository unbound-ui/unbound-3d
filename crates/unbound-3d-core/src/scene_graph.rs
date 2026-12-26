use core::fmt;

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::bvh::{Bvh, BvhItem};
use crate::culling::Frustum;
use crate::math::transform_aabb;
use crate::mesh::Aabb;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct NodeId(pub u32);

impl NodeId {
    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocalTransform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for LocalTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl LocalTransform {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    #[inline]
    #[must_use]
    pub const fn new(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_rotation(rotation: Quat) -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation,
            scale: Vec3::ONE,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_scale(scale: Vec3) -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale,
        }
    }

    #[inline]
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.translation.is_finite()
            && self.rotation.is_finite()
            && self.rotation.length_squared() > 1e-12
            && self.scale.is_finite()
    }

    #[inline]
    #[must_use]
    pub fn sanitized(self) -> Self {
        let translation = Vec3::new(
            if self.translation.x.is_finite() {
                self.translation.x
            } else {
                0.0
            },
            if self.translation.y.is_finite() {
                self.translation.y
            } else {
                0.0
            },
            if self.translation.z.is_finite() {
                self.translation.z
            } else {
                0.0
            },
        );
        let rotation = if self.rotation.is_finite() && self.rotation.length_squared() > 1e-12 {
            self.rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let scale = Vec3::new(
            if self.scale.x.is_finite() {
                self.scale.x
            } else {
                1.0
            },
            if self.scale.y.is_finite() {
                self.scale.y
            } else {
                1.0
            },
            if self.scale.z.is_finite() {
                self.scale.z
            } else {
                1.0
            },
        );
        Self {
            translation,
            rotation,
            scale,
        }
    }

    #[inline]
    #[must_use]
    pub fn to_mat4(self) -> Mat4 {
        let s = self.sanitized();
        let mat = Mat4::from_scale_rotation_translation(s.scale, s.rotation, s.translation);
        if mat.is_finite() { mat } else { Mat4::IDENTITY }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneGraphError {
    NodeNotFound(NodeId),
    SelfParenting(NodeId),
    CycleDetected { child: NodeId, parent: NodeId },
}

impl fmt::Display for SceneGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NodeNotFound(id) => write!(f, "scene graph node {} not found", id.0),
            Self::SelfParenting(id) => {
                write!(f, "scene graph node {} cannot be its own parent", id.0)
            }
            Self::CycleDetected { child, parent } => write!(
                f,
                "setting parent {} for child {} would introduce a hierarchy cycle",
                parent.0, child.0
            ),
        }
    }
}

impl std::error::Error for SceneGraphError {}

#[derive(Debug, Clone)]
struct SceneNode {
    id: NodeId,
    parent: Option<NodeId>,
    children: Vec<NodeId>,
    local: LocalTransform,
    world: Mat4,
    local_bounds: Option<Aabb>,
    world_bounds: Option<Aabb>,
    dirty: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SceneGraph {
    nodes: Vec<Option<SceneNode>>,
    live_count: usize,
    dirty_count: usize,
    dirty_queue: Vec<NodeId>,
}

impl SceneGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(capacity),
            live_count: 0,
            dirty_count: 0,
            dirty_queue: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    #[inline]
    #[must_use]
    pub const fn dirty_count(&self) -> usize {
        self.dirty_count
    }

    #[inline]
    #[must_use]
    pub fn contains(&self, id: NodeId) -> bool {
        self.node(id).is_some()
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.live_count = 0;
        self.dirty_count = 0;
        self.dirty_queue.clear();
    }

    pub fn create_node(&mut self, local: LocalTransform) -> NodeId {
        self.create_node_with_bounds(local, None)
    }

    pub fn create_node_with_bounds(
        &mut self,
        local: LocalTransform,
        local_bounds: Option<Aabb>,
    ) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        let sanitized_local = local.sanitized();
        let valid_bounds = local_bounds.filter(Aabb::is_valid);
        self.nodes.push(Some(SceneNode {
            id,
            parent: None,
            children: Vec::new(),
            local: sanitized_local,
            world: Mat4::IDENTITY,
            local_bounds: valid_bounds,
            world_bounds: None,
            dirty: true,
        }));
        self.live_count += 1;
        self.dirty_count += 1;
        self.dirty_queue.push(id);
        id
    }

    pub fn remove_node(&mut self, id: NodeId) -> bool {
        let Some(node) = self.nodes.get_mut(id.0 as usize).and_then(Option::take) else {
            return false;
        };
        self.live_count = self.live_count.saturating_sub(1);
        if node.dirty {
            self.dirty_count = self.dirty_count.saturating_sub(1);
        }

        if let Some(parent_id) = node.parent
            && let Some(parent) = self.node_mut(parent_id)
        {
            parent.children.retain(|&c| c != id);
        }

        for child_id in node.children {
            if let Some(child) = self.node_mut(child_id) {
                child.parent = None;
            }
            self.mark_subtree_dirty(child_id);
        }
        true
    }

    pub fn set_parent(
        &mut self,
        child: NodeId,
        new_parent: Option<NodeId>,
    ) -> Result<(), SceneGraphError> {
        let old_parent = self
            .node(child)
            .ok_or(SceneGraphError::NodeNotFound(child))?
            .parent;

        if let Some(parent_id) = new_parent {
            if parent_id == child {
                return Err(SceneGraphError::SelfParenting(child));
            }
            if !self.contains(parent_id) {
                return Err(SceneGraphError::NodeNotFound(parent_id));
            }
            if old_parent == Some(parent_id) {
                return Ok(());
            }
            let mut cursor = Some(parent_id);
            let mut steps = 0_usize;
            let max_steps = self.live_count.saturating_add(1);
            while let Some(ancestor) = cursor {
                if ancestor == child {
                    return Err(SceneGraphError::CycleDetected {
                        child,
                        parent: parent_id,
                    });
                }
                if steps >= max_steps {
                    return Err(SceneGraphError::CycleDetected {
                        child,
                        parent: parent_id,
                    });
                }
                cursor = self.node(ancestor).and_then(|n| n.parent);
                steps += 1;
            }
        } else if old_parent.is_none() {
            return Ok(());
        }

        if let Some(prev_parent) = old_parent
            && let Some(prev) = self.node_mut(prev_parent)
        {
            prev.children.retain(|&c| c != child);
        }

        if let Some(parent_id) = new_parent
            && let Some(next_parent) = self.node_mut(parent_id)
        {
            next_parent.children.push(child);
        }

        if let Some(child_node) = self.node_mut(child) {
            child_node.parent = new_parent;
        }
        self.mark_subtree_dirty(child);
        Ok(())
    }

    pub fn set_local_transform(
        &mut self,
        id: NodeId,
        local: LocalTransform,
    ) -> Result<(), SceneGraphError> {
        let sanitized = local.sanitized();
        let node = self.node_mut(id).ok_or(SceneGraphError::NodeNotFound(id))?;
        if node.local == sanitized {
            return Ok(());
        }
        node.local = sanitized;
        self.mark_subtree_dirty(id);
        Ok(())
    }

    pub fn set_local_bounds(
        &mut self,
        id: NodeId,
        bounds: Option<Aabb>,
    ) -> Result<(), SceneGraphError> {
        let valid_bounds = bounds.filter(Aabb::is_valid);
        let node = self.node_mut(id).ok_or(SceneGraphError::NodeNotFound(id))?;
        node.local_bounds = valid_bounds;
        if !node.dirty {
            node.world_bounds = valid_bounds.and_then(|local_bb| {
                let transformed = transform_aabb(local_bb, node.world);
                transformed.is_valid().then_some(transformed)
            });
        }
        Ok(())
    }

    pub fn update_world_transforms(&mut self) -> usize {
        if self.dirty_queue.is_empty() {
            return 0;
        }
        let queued = core::mem::take(&mut self.dirty_queue);
        let mut updated = 0_usize;
        let mut chain = Vec::new();
        let max_steps = self.live_count.saturating_add(1);

        for start_id in queued {
            if !self.node(start_id).is_some_and(|n| n.dirty) {
                continue;
            }
            chain.clear();
            let mut cursor = Some(start_id);
            let mut steps = 0_usize;
            while let Some(id) = cursor {
                if steps >= max_steps {
                    break;
                }
                let Some(node) = self.node(id) else {
                    break;
                };
                if !node.dirty {
                    break;
                }
                chain.push(id);
                cursor = node.parent;
                steps += 1;
            }

            while let Some(id) = chain.pop() {
                let Some(snapshot) = self.node(id) else {
                    continue;
                };
                if !snapshot.dirty {
                    continue;
                }
                let parent_world = snapshot
                    .parent
                    .and_then(|pid| self.node(pid))
                    .map_or(Mat4::IDENTITY, |p| p.world);
                let local_mat = snapshot.local.to_mat4();
                let raw_world = parent_world * local_mat;
                let world = if raw_world.is_finite() {
                    raw_world
                } else {
                    Mat4::IDENTITY
                };
                let world_bounds = snapshot.local_bounds.and_then(|local_bb| {
                    let transformed = transform_aabb(local_bb, world);
                    transformed.is_valid().then_some(transformed)
                });
                if let Some(node_mut) = self.node_mut(id) {
                    node_mut.world = world;
                    node_mut.world_bounds = world_bounds;
                    node_mut.dirty = false;
                    self.dirty_count = self.dirty_count.saturating_sub(1);
                    updated += 1;
                }
            }
        }
        updated
    }

    #[inline]
    #[must_use]
    pub fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.node(id).and_then(|n| n.parent)
    }

    #[inline]
    #[must_use]
    pub fn children(&self, id: NodeId) -> &[NodeId] {
        self.node(id).map_or(&[], |n| n.children.as_slice())
    }

    #[inline]
    #[must_use]
    pub fn local_transform(&self, id: NodeId) -> Option<LocalTransform> {
        self.node(id).map(|n| n.local)
    }

    #[inline]
    #[must_use]
    pub fn world_transform(&self, id: NodeId) -> Option<Mat4> {
        self.node(id).map(|n| n.world)
    }

    #[inline]
    #[must_use]
    pub fn world_bounds(&self, id: NodeId) -> Option<Aabb> {
        self.node(id).and_then(|n| n.world_bounds)
    }

    #[inline]
    #[must_use]
    pub fn is_dirty(&self, id: NodeId) -> Option<bool> {
        self.node(id).map(|n| n.dirty)
    }

    #[must_use]
    pub fn collect_bvh_items(&self) -> Vec<BvhItem> {
        let mut items = Vec::with_capacity(self.live_count);
        for node in self.nodes.iter().flatten() {
            if let Some(bounds) = node.world_bounds
                && bounds.is_valid()
            {
                items.push(BvhItem::new(node.id.raw(), bounds));
            }
        }
        items
    }

    #[must_use]
    pub fn build_bvh(&self) -> Bvh {
        let items = self.collect_bvh_items();
        Bvh::build(&items)
    }

    pub fn query_frustum(&self, frustum: &Frustum, out: &mut Vec<NodeId>) {
        for node in self.nodes.iter().flatten() {
            if let Some(bounds) = node.world_bounds
                && frustum.intersects_aabb(bounds)
            {
                out.push(node.id);
            }
        }
    }

    #[inline]
    fn node(&self, id: NodeId) -> Option<&SceneNode> {
        self.nodes.get(id.0 as usize).and_then(Option::as_ref)
    }

    #[inline]
    fn node_mut(&mut self, id: NodeId) -> Option<&mut SceneNode> {
        self.nodes.get_mut(id.0 as usize).and_then(Option::as_mut)
    }

    fn mark_subtree_dirty(&mut self, root: NodeId) {
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            let Some(node) = self.node_mut(id) else {
                continue;
            };
            if node.dirty {
                continue;
            }
            node.dirty = true;
            stack.extend_from_slice(&node.children);
            self.dirty_count += 1;
            self.dirty_queue.push(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::f32::consts::FRAC_PI_2;

    use glam::camera::rh::view::look_at_mat4;
    use glam::{Mat4, Quat, Vec3};

    use super::{LocalTransform, NodeId, SceneGraph, SceneGraphError};
    use crate::culling::Frustum;
    use crate::mesh::Aabb;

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

    #[test]
    fn cycle_detection_rejects_self_parenting_and_deep_cycles_without_corrupting_graph() {
        let mut graph = SceneGraph::new();
        let a = graph.create_node(LocalTransform::from_translation(Vec3::new(1.0, 0.0, 0.0)));
        let b = graph.create_node(LocalTransform::from_translation(Vec3::new(2.0, 0.0, 0.0)));
        let c = graph.create_node(LocalTransform::from_translation(Vec3::new(3.0, 0.0, 0.0)));
        let d = graph.create_node(LocalTransform::from_translation(Vec3::new(4.0, 0.0, 0.0)));

        assert_eq!(
            graph.set_parent(a, Some(a)),
            Err(SceneGraphError::SelfParenting(a))
        );
        assert_eq!(graph.parent(a), None);

        graph.set_parent(b, Some(a)).expect("b -> a");
        graph.set_parent(c, Some(b)).expect("c -> b");
        graph.set_parent(d, Some(c)).expect("d -> c");

        assert_eq!(
            graph.set_parent(a, Some(b)),
            Err(SceneGraphError::CycleDetected {
                child: a,
                parent: b
            })
        );
        assert_eq!(
            graph.set_parent(a, Some(d)),
            Err(SceneGraphError::CycleDetected {
                child: a,
                parent: d
            })
        );
        assert_eq!(
            graph.set_parent(b, Some(d)),
            Err(SceneGraphError::CycleDetected {
                child: b,
                parent: d
            })
        );
        assert_eq!(
            graph.set_parent(NodeId(999), Some(a)),
            Err(SceneGraphError::NodeNotFound(NodeId(999)))
        );
        assert_eq!(
            graph.set_parent(a, Some(NodeId(999))),
            Err(SceneGraphError::NodeNotFound(NodeId(999)))
        );

        assert_eq!(graph.parent(a), None);
        assert_eq!(graph.parent(b), Some(a));
        assert_eq!(graph.parent(c), Some(b));
        assert_eq!(graph.parent(d), Some(c));

        assert_eq!(graph.update_world_transforms(), 4);
        let world_d = graph.world_transform(d).expect("world d");
        assert!((world_d.w_axis.truncate() - Vec3::new(10.0, 0.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn deep_hierarchy_dirty_propagation_handles_5000_chain_iteratively() {
        const DEPTH: usize = 5_000;
        let mut graph = SceneGraph::with_capacity(DEPTH);
        let mut prev: Option<NodeId> = None;
        let mut ids = Vec::with_capacity(DEPTH);

        for _ in 0..DEPTH {
            let id = graph.create_node(LocalTransform::from_translation(Vec3::new(1.0, 0.0, 0.0)));
            if let Some(p) = prev {
                graph.set_parent(id, Some(p)).expect("chain link");
            }
            prev = Some(id);
            ids.push(id);
        }

        assert_eq!(
            graph.set_parent(ids[0], Some(ids[DEPTH - 1])),
            Err(SceneGraphError::CycleDetected {
                child: ids[0],
                parent: ids[DEPTH - 1],
            })
        );

        assert_eq!(graph.dirty_count(), DEPTH);
        assert_eq!(graph.update_world_transforms(), DEPTH);
        assert_eq!(graph.dirty_count(), 0);
        assert_eq!(graph.update_world_transforms(), 0);

        let leaf_pos = graph
            .world_transform(ids[DEPTH - 1])
            .expect("leaf world")
            .w_axis
            .truncate();
        assert!((leaf_pos.x - DEPTH as f32).abs() < 1e-3);

        let mid = DEPTH / 2;
        graph
            .set_local_transform(
                ids[mid],
                LocalTransform::from_translation(Vec3::new(11.0, 0.0, 0.0)),
            )
            .expect("update mid");
        assert_eq!(graph.dirty_count(), DEPTH - mid);
        assert_eq!(graph.is_dirty(ids[mid - 1]), Some(false));
        assert_eq!(graph.is_dirty(ids[mid]), Some(true));
        assert_eq!(graph.is_dirty(ids[DEPTH - 1]), Some(true));

        assert_eq!(graph.update_world_transforms(), DEPTH - mid);
        assert_eq!(graph.dirty_count(), 0);
        let new_leaf_pos = graph
            .world_transform(ids[DEPTH - 1])
            .expect("updated leaf world")
            .w_axis
            .truncate();
        assert!((new_leaf_pos.x - (DEPTH as f32 + 10.0)).abs() < 1e-3);
    }

    #[test]
    fn non_finite_local_transforms_and_overflow_are_sanitized_cleanly() {
        let mut graph = SceneGraph::new();
        let bad_root = graph.create_node_with_bounds(
            LocalTransform::new(
                Vec3::new(f32::NAN, 5.0, f32::INFINITY),
                Quat::from_xyzw(f32::NAN, 0.0, 0.0, 0.0),
                Vec3::new(f32::NEG_INFINITY, 2.0, f32::NAN),
            ),
            Some(Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])),
        );
        let child = graph.create_node_with_bounds(
            LocalTransform::new(
                Vec3::new(0.0, 1.0, 0.0),
                Quat::from_rotation_y(FRAC_PI_2),
                Vec3::ONE,
            ),
            Some(Aabb::new([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])),
        );
        graph.set_parent(child, Some(bad_root)).expect("link");

        let stored = graph.local_transform(bad_root).expect("stored local");
        assert!(stored.is_finite());
        assert_eq!(stored.translation, Vec3::new(0.0, 5.0, 0.0));
        assert_eq!(stored.rotation, Quat::IDENTITY);
        assert_eq!(stored.scale, Vec3::new(1.0, 2.0, 1.0));

        graph.update_world_transforms();
        let w_root = graph.world_transform(bad_root).expect("world root");
        let w_child = graph.world_transform(child).expect("world child");
        assert!(w_root.is_finite());
        assert!(w_child.is_finite());
        assert!((w_child.w_axis.truncate() - Vec3::new(0.0, 7.0, 0.0)).length() < 1e-5);
        assert!(graph.world_bounds(bad_root).is_some_and(|b| b.is_valid()));
        assert!(graph.world_bounds(child).is_some_and(|b| b.is_valid()));

        let huge_a = graph.create_node(LocalTransform::from_scale(Vec3::splat(1.0e25)));
        let huge_b = graph.create_node(LocalTransform::from_scale(Vec3::splat(1.0e25)));
        graph.set_parent(huge_b, Some(huge_a)).expect("huge link");
        graph.update_world_transforms();
        assert!(
            graph
                .world_transform(huge_b)
                .expect("huge world")
                .is_finite()
        );
    }

    #[test]
    fn stress_10000_nodes_hierarchy_bvh_culling_and_double_run_determinism() {
        const NODE_COUNT: usize = 10_000;

        fn run_pipeline(seed: u64) -> (Vec<[f32; 16]>, Vec<u32>, Vec<u32>) {
            let mut rng = TestRng(seed);
            let mut graph = SceneGraph::with_capacity(NODE_COUNT);
            let unit_box = Aabb::new([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
            let mut ids = Vec::with_capacity(NODE_COUNT);

            for i in 0..NODE_COUNT {
                let tx = rng.range_f32(-3.0, 3.0);
                let ty = rng.range_f32(-1.5, 1.5);
                let tz = rng.range_f32(-3.0, 3.0);
                let yaw = rng.range_f32(-core::f32::consts::PI, core::f32::consts::PI);
                let local = if i % 1024 == 777 {
                    LocalTransform::new(
                        Vec3::new(f32::NAN, ty, tz),
                        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
                        Vec3::new(1.0, f32::INFINITY, 1.0),
                    )
                } else {
                    LocalTransform::new(
                        Vec3::new(tx, ty, tz),
                        Quat::from_rotation_y(yaw),
                        Vec3::ONE,
                    )
                };
                let id = graph.create_node_with_bounds(local, Some(unit_box));
                if i > 0 {
                    let parent_idx = if i < 1_000 {
                        i - 1
                    } else {
                        (rng.next_u64() as usize) % (i.min(2_000))
                    };
                    graph
                        .set_parent(id, Some(ids[parent_idx]))
                        .expect("acyclic parent");
                }
                ids.push(id);
            }

            let updated_first = graph.update_world_transforms();
            assert_eq!(updated_first, NODE_COUNT);
            assert_eq!(graph.dirty_count(), 0);

            for k in 0..250 {
                let target = ids[(k * 37) % NODE_COUNT];
                let dx = rng.range_f32(-2.0, 2.0);
                let dz = rng.range_f32(-2.0, 2.0);
                graph
                    .set_local_transform(
                        target,
                        LocalTransform::from_translation(Vec3::new(dx, 0.5, dz)),
                    )
                    .expect("incremental update");
            }
            let updated_second = graph.update_world_transforms();
            assert!(updated_second >= 250);
            assert_eq!(graph.dirty_count(), 0);

            let world_mats: Vec<[f32; 16]> = ids
                .iter()
                .map(|&id| {
                    let m = graph.world_transform(id).expect("world mat");
                    assert!(
                        m.is_finite(),
                        "node {} world matrix must be finite",
                        id.raw()
                    );
                    m.to_cols_array()
                })
                .collect();

            let bvh = graph.build_bvh();
            assert_eq!(bvh.len(), NODE_COUNT);

            let frustum = Frustum::from_view_proj_reverse_z(
                perspective_reverse_z(core::f32::consts::FRAC_PI_3, 16.0 / 9.0, 0.5, 250.0)
                    * look_at_mat4(Vec3::new(0.0, 40.0, 120.0), Vec3::ZERO, Vec3::Y),
            );

            let mut bvh_hits = Vec::new();
            bvh.query_frustum(&frustum, &mut bvh_hits);

            let mut brute_nodes = Vec::new();
            graph.query_frustum(&frustum, &mut brute_nodes);
            let mut brute_hits: Vec<u32> = brute_nodes.into_iter().map(NodeId::raw).collect();

            let mut sorted_bvh = bvh_hits.clone();
            sorted_bvh.sort_unstable();
            brute_hits.sort_unstable();
            assert_eq!(
                sorted_bvh, brute_hits,
                "10k SceneGraph BVH frustum query must match brute-force 100%"
            );

            (world_mats, bvh_hits, brute_hits)
        }

        let (mats_a, bvh_a, brute_a) = run_pipeline(0x5CE4_E60A_F001_2026);
        let (mats_b, bvh_b, brute_b) = run_pipeline(0x5CE4_E60A_F001_2026);

        assert_eq!(mats_a.len(), NODE_COUNT);
        for i in 0..NODE_COUNT {
            for elem in 0..16 {
                assert_eq!(
                    mats_a[i][elem].to_bits(),
                    mats_b[i][elem].to_bits(),
                    "world matrix bit mismatch at node {i} elem {elem}"
                );
            }
        }
        assert_eq!(
            bvh_a, bvh_b,
            "BVH frustum query order must be deterministic"
        );
        assert_eq!(brute_a, brute_b);
    }
}
