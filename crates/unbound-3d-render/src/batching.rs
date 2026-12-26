use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use unbound_3d_core::{
    Aabb, AlphaMode, LodHysteresisSelector, RenderLayerMask, Vec3, ViewFrustumPlanes,
};

use crate::instancing::MeshId;

pub const MAX_LOD_LEVELS: usize = 4;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum RenderPassBucket {
    #[default]
    Opaque = 0,
    AlphaTest = 1,
    Transparent = 2,
}

impl RenderPassBucket {
    #[inline]
    #[must_use]
    pub const fn from_alpha_mode(mode: AlphaMode) -> Self {
        match mode {
            AlphaMode::Opaque => Self::Opaque,
            AlphaMode::Mask { .. } => Self::AlphaTest,
            AlphaMode::Blend => Self::Transparent,
        }
    }

    #[inline]
    const fn from_bits(bits: u8) -> Self {
        match bits {
            0 => Self::Opaque,
            1 => Self::AlphaTest,
            _ => Self::Transparent,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DrawSortKey(u64);

impl DrawSortKey {
    #[inline]
    #[must_use]
    pub const fn encode(
        pass_bucket: RenderPassBucket,
        pipeline_id: u16,
        material_id: u16,
        mesh_id: MeshId,
        lod_level: u8,
        quantized_depth: u16,
    ) -> Self {
        let bucket = (pass_bucket as u64) & 0x3;
        let pipe = (pipeline_id as u64) & 0x3FFF;
        let mat = material_id as u64;
        let mesh_lod = (((mesh_id.raw() as u64) & 0x3FFF) << 2) | ((lod_level as u64) & 0x3);
        let depth = quantized_depth as u64;

        let bits = match pass_bucket {
            RenderPassBucket::Opaque | RenderPassBucket::AlphaTest => {
                (bucket << 62) | (pipe << 48) | (mat << 32) | (mesh_lod << 16) | depth
            }
            RenderPassBucket::Transparent => {
                let inv_depth = (u16::MAX as u64) - depth;
                (bucket << 62) | (inv_depth << 46) | (pipe << 32) | (mat << 16) | mesh_lod
            }
        };
        Self(bits)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn pass_bucket(self) -> RenderPassBucket {
        RenderPassBucket::from_bits(((self.0 >> 62) & 0x3) as u8)
    }

    #[inline]
    #[must_use]
    pub fn quantize_depth_u16(distance: f32, max_distance: f32) -> u16 {
        if !distance.is_finite()
            || distance <= 0.0
            || !max_distance.is_finite()
            || max_distance <= 1e-6
        {
            return 0;
        }
        let norm = (distance / max_distance).clamp(0.0, 1.0);
        (norm * (u16::MAX as f32)).round() as u16
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderableInstanceInput {
    pub instance_id: u32,
    pub world_aabb: Aabb,
    pub pass_bucket: RenderPassBucket,
    pub pipeline_id: u16,
    pub material_id: u16,
    pub lod_meshes: [MeshId; MAX_LOD_LEVELS],
    pub visible: bool,
    pub layers: RenderLayerMask,
    pub cast_shadow: bool,
}

impl RenderableInstanceInput {
    #[must_use]
    pub const fn new(instance_id: u32, mesh_id: MeshId, world_aabb: Aabb) -> Self {
        Self {
            instance_id,
            world_aabb,
            pass_bucket: RenderPassBucket::Opaque,
            pipeline_id: 0,
            material_id: 0,
            lod_meshes: [mesh_id; MAX_LOD_LEVELS],
            visible: true,
            layers: RenderLayerMask::DEFAULT,
            cast_shadow: true,
        }
    }

    #[must_use]
    pub const fn with_pass_bucket(mut self, bucket: RenderPassBucket) -> Self {
        self.pass_bucket = bucket;
        self
    }

    #[must_use]
    pub const fn with_pipeline(mut self, pipeline_id: u16) -> Self {
        self.pipeline_id = pipeline_id;
        self
    }

    #[must_use]
    pub const fn with_material(mut self, material_id: u16) -> Self {
        self.material_id = material_id;
        self
    }

    #[must_use]
    pub const fn with_lod_meshes(mut self, lod_meshes: [MeshId; MAX_LOD_LEVELS]) -> Self {
        self.lod_meshes = lod_meshes;
        self
    }

    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    #[must_use]
    pub const fn with_layers(mut self, layers: RenderLayerMask) -> Self {
        self.layers = layers;
        self
    }

    #[must_use]
    pub const fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortedDrawItem {
    pub sort_key: DrawSortKey,
    pub instance_id: u32,
    pub mesh_id: MeshId,
    pub lod_level: u8,
    pub pass_bucket: RenderPassBucket,
    pub pipeline_id: u16,
    pub material_id: u16,
    pub quantized_depth: u16,
}

impl SortedDrawItem {
    #[inline]
    fn batch_compatible_with(&self, other: &Self) -> bool {
        self.pass_bucket == other.pass_bucket
            && self.pipeline_id == other.pipeline_id
            && self.material_id == other.material_id
            && self.mesh_id == other.mesh_id
            && self.lod_level == other.lod_level
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstancedDrawBatch {
    pub pass_bucket: RenderPassBucket,
    pub pipeline_id: u16,
    pub material_id: u16,
    pub mesh_id: MeshId,
    pub lod_level: u8,
    pub first_item: usize,
    pub instance_count: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchPipelineStats {
    pub total_candidates: usize,
    pub culled_by_visibility: usize,
    pub culled_by_invalid_bounds: usize,
    pub culled_by_frustum: usize,
    pub visible_instances: usize,
    pub opaque_batches: usize,
    pub alpha_test_batches: usize,
    pub transparent_batches: usize,
    pub total_batches: usize,
    pub lod_histogram: [usize; MAX_LOD_LEVELS],
}

#[derive(Debug, Clone, PartialEq)]
pub struct RenderBatchPipeline {
    lod_selector: LodHysteresisSelector,
    lod_cache: BTreeMap<u32, usize>,
    max_sort_distance: f32,
    last_items: Vec<SortedDrawItem>,
    last_batches: Vec<InstancedDrawBatch>,
    last_stats: BatchPipelineStats,
    frame_count: u64,
}

impl Default for RenderBatchPipeline {
    fn default() -> Self {
        Self::new(LodHysteresisSelector::default(), 500.0)
    }
}

impl RenderBatchPipeline {
    #[must_use]
    pub fn new(lod_selector: LodHysteresisSelector, max_sort_distance: f32) -> Self {
        let safe_max_dist = if max_sort_distance.is_finite() && max_sort_distance > 1e-3 {
            max_sort_distance
        } else {
            500.0
        };
        Self {
            lod_selector,
            lod_cache: BTreeMap::new(),
            max_sort_distance: safe_max_dist,
            last_items: Vec::new(),
            last_batches: Vec::new(),
            last_stats: BatchPipelineStats::default(),
            frame_count: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn lod_selector(&self) -> &LodHysteresisSelector {
        &self.lod_selector
    }

    #[inline]
    #[must_use]
    pub fn sorted_items(&self) -> &[SortedDrawItem] {
        &self.last_items
    }

    #[inline]
    #[must_use]
    pub fn batches(&self) -> &[InstancedDrawBatch] {
        &self.last_batches
    }

    #[inline]
    #[must_use]
    pub const fn last_stats(&self) -> &BatchPipelineStats {
        &self.last_stats
    }

    #[inline]
    #[must_use]
    pub fn cached_lod(&self, instance_id: u32) -> Option<usize> {
        self.lod_cache.get(&instance_id).copied()
    }

    #[inline]
    #[must_use]
    pub fn lod_cache_len(&self) -> usize {
        self.lod_cache.len()
    }

    #[inline]
    #[must_use]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    pub fn process_frame(
        &mut self,
        frustum: &ViewFrustumPlanes,
        camera_pos: Vec3,
        enabled_layers: RenderLayerMask,
        candidates: &[RenderableInstanceInput],
    ) -> BatchPipelineStats {
        self.frame_count = self.frame_count.saturating_add(1);
        self.last_items.clear();
        self.last_batches.clear();

        let mut stats = BatchPipelineStats {
            total_candidates: candidates.len(),
            ..BatchPipelineStats::default()
        };

        let mut seen_ids = BTreeSet::new();
        for c in candidates {
            seen_ids.insert(c.instance_id);
        }
        self.lod_cache.retain(|id, _| seen_ids.contains(id));

        if !camera_pos.is_finite() {
            stats.culled_by_invalid_bounds = candidates.len();
            self.last_stats = stats;
            return stats;
        }

        if !frustum.is_valid() {
            stats.culled_by_frustum = candidates.len();
            self.last_stats = stats;
            return stats;
        }

        self.last_items.reserve(candidates.len());

        for c in candidates {
            if !c.visible || !enabled_layers.intersects(c.layers) {
                stats.culled_by_visibility = stats.culled_by_visibility.saturating_add(1);
                continue;
            }
            if !aabb_is_finite(c.world_aabb) {
                stats.culled_by_invalid_bounds = stats.culled_by_invalid_bounds.saturating_add(1);
                continue;
            }
            if !frustum.intersects_aabb(c.world_aabb) {
                stats.culled_by_frustum = stats.culled_by_frustum.saturating_add(1);
                continue;
            }

            let center = aabb_center(c.world_aabb);
            let distance = (center - camera_pos).length();
            let prev_lod = self.lod_cache.get(&c.instance_id).copied();
            let selected_lod = self
                .lod_selector
                .select_or_init(prev_lod, distance)
                .min(MAX_LOD_LEVELS - 1);
            self.lod_cache.insert(c.instance_id, selected_lod);

            let mesh_id = c.lod_meshes[selected_lod];
            let lod_u8 = selected_lod as u8;
            let quantized_depth = DrawSortKey::quantize_depth_u16(distance, self.max_sort_distance);
            let sort_key = DrawSortKey::encode(
                c.pass_bucket,
                c.pipeline_id,
                c.material_id,
                mesh_id,
                lod_u8,
                quantized_depth,
            );

            stats.lod_histogram[selected_lod] = stats.lod_histogram[selected_lod].saturating_add(1);
            self.last_items.push(SortedDrawItem {
                sort_key,
                instance_id: c.instance_id,
                mesh_id,
                lod_level: lod_u8,
                pass_bucket: c.pass_bucket,
                pipeline_id: c.pipeline_id,
                material_id: c.material_id,
                quantized_depth,
            });
        }

        self.last_items.sort_unstable_by(|a, b| {
            a.sort_key
                .cmp(&b.sort_key)
                .then_with(|| a.mesh_id.raw().cmp(&b.mesh_id.raw()))
                .then_with(|| a.lod_level.cmp(&b.lod_level))
                .then_with(|| a.instance_id.cmp(&b.instance_id))
        });

        let mut idx = 0;
        while idx < self.last_items.len() {
            let head = self.last_items[idx];
            let mut count = 1usize;
            while idx + count < self.last_items.len()
                && head.batch_compatible_with(&self.last_items[idx + count])
            {
                count += 1;
            }

            match head.pass_bucket {
                RenderPassBucket::Opaque => {
                    stats.opaque_batches = stats.opaque_batches.saturating_add(1);
                }
                RenderPassBucket::AlphaTest => {
                    stats.alpha_test_batches = stats.alpha_test_batches.saturating_add(1);
                }
                RenderPassBucket::Transparent => {
                    stats.transparent_batches = stats.transparent_batches.saturating_add(1);
                }
            }

            self.last_batches.push(InstancedDrawBatch {
                pass_bucket: head.pass_bucket,
                pipeline_id: head.pipeline_id,
                material_id: head.material_id,
                mesh_id: head.mesh_id,
                lod_level: head.lod_level,
                first_item: idx,
                instance_count: count,
            });

            idx += count;
        }

        stats.visible_instances = self.last_items.len();
        stats.total_batches = self.last_batches.len();
        self.last_stats = stats;
        stats
    }

    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        fnv_u64(&mut h, self.frame_count);
        fnv_u64(&mut h, self.last_items.len() as u64);
        for item in &self.last_items {
            fnv_u64(&mut h, item.sort_key.raw());
            fnv_u64(&mut h, u64::from(item.instance_id));
            fnv_u64(&mut h, u64::from(item.mesh_id.raw()));
            fnv_u64(&mut h, u64::from(item.lod_level));
            fnv_u64(&mut h, u64::from(item.quantized_depth));
        }
        fnv_u64(&mut h, self.last_batches.len() as u64);
        for batch in &self.last_batches {
            fnv_u64(&mut h, batch.pass_bucket as u64);
            fnv_u64(&mut h, u64::from(batch.pipeline_id));
            fnv_u64(&mut h, u64::from(batch.material_id));
            fnv_u64(&mut h, u64::from(batch.mesh_id.raw()));
            fnv_u64(&mut h, u64::from(batch.lod_level));
            fnv_u64(&mut h, batch.first_item as u64);
            fnv_u64(&mut h, batch.instance_count as u64);
        }
        fnv_u64(&mut h, self.lod_cache.len() as u64);
        for (&id, &lod) in &self.lod_cache {
            fnv_u64(&mut h, u64::from(id));
            fnv_u64(&mut h, lod as u64);
        }
        h
    }

    pub fn reset(&mut self) {
        self.lod_cache.clear();
        self.last_items.clear();
        self.last_batches.clear();
        self.last_stats = BatchPipelineStats::default();
        self.frame_count = 0;
    }
}

#[inline]
fn aabb_is_finite(aabb: Aabb) -> bool {
    aabb.min.iter().all(|v| v.is_finite()) && aabb.max.iter().all(|v| v.is_finite())
}

#[inline]
fn aabb_center(aabb: Aabb) -> Vec3 {
    Vec3::new(
        (aabb.min[0] + aabb.max[0]) * 0.5,
        (aabb.min[1] + aabb.max[1]) * 0.5,
        (aabb.min[2] + aabb.max[2]) * 0.5,
    )
}

#[inline]
fn fnv_u64(hash: &mut u64, value: u64) {
    for b in value.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::{Aabb, LodHysteresisSelector, RenderLayerMask, Vec3, ViewFrustumPlanes};

    use super::{
        BatchPipelineStats, DrawSortKey, RenderBatchPipeline, RenderPassBucket,
        RenderableInstanceInput,
    };
    use crate::instancing::MeshId;
    use crate::math::{look_at_rh_glam, perspective_rh_zo_glam};

    #[test]
    fn sort_key_ordering_and_batch_pipeline_are_input_order_invariant() {
        let opaque_near =
            DrawSortKey::encode(RenderPassBucket::Opaque, 0, 1, MeshId::new(1), 0, 100);
        let opaque_far =
            DrawSortKey::encode(RenderPassBucket::Opaque, 0, 1, MeshId::new(1), 0, 500);
        let alpha_test =
            DrawSortKey::encode(RenderPassBucket::AlphaTest, 0, 0, MeshId::new(1), 0, 10);
        let trans_far =
            DrawSortKey::encode(RenderPassBucket::Transparent, 0, 0, MeshId::new(1), 0, 900);
        let trans_near =
            DrawSortKey::encode(RenderPassBucket::Transparent, 0, 0, MeshId::new(1), 0, 100);
        assert!(opaque_near < opaque_far);
        assert!(opaque_far < alpha_test);
        assert!(alpha_test < trans_far);
        assert!(trans_far < trans_near);

        let view = look_at_rh_glam(Vec3::new(0.0, 2.0, 10.0), Vec3::ZERO, Vec3::Y);
        let proj = perspective_rh_zo_glam(core::f32::consts::FRAC_PI_4, 16.0 / 9.0, 0.1, 200.0);
        let frustum = ViewFrustumPlanes::from_view_proj(proj * view);

        let a = RenderableInstanceInput::new(
            1,
            MeshId::new(10),
            Aabb::new([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
        );
        let b = RenderableInstanceInput::new(
            2,
            MeshId::new(10),
            Aabb::new([0.5, -0.5, -0.5], [1.5, 0.5, 0.5]),
        );
        let c = RenderableInstanceInput::new(
            3,
            MeshId::new(20),
            Aabb::new([0.0, 0.0, 50.0], [1.0, 1.0, 51.0]),
        );

        let mut p1 = RenderBatchPipeline::new(LodHysteresisSelector::default(), 200.0);
        let mut p2 = RenderBatchPipeline::new(LodHysteresisSelector::default(), 200.0);
        let s1 = p1.process_frame(
            &frustum,
            Vec3::new(0.0, 2.0, 10.0),
            RenderLayerMask::DEFAULT,
            &[a, b, c],
        );
        let s2 = p2.process_frame(
            &frustum,
            Vec3::new(0.0, 2.0, 10.0),
            RenderLayerMask::DEFAULT,
            &[c, b, a],
        );
        assert_eq!(s1, s2);
        assert_eq!(s1.visible_instances, 2);
        assert_eq!(s1.culled_by_frustum, 1);
        assert_eq!(s1.opaque_batches, 1);
        assert_eq!(p1.state_hash(), p2.state_hash());

        p1.reset();
        assert_eq!(p1.frame_count(), 0);
        assert_eq!(p1.last_stats(), &BatchPipelineStats::default());
        assert!(p1.sorted_items().is_empty());
    }
}
