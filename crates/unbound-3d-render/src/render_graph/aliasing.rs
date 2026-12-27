use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use ash::vk;

use crate::contract::pass_desc::CanvasFormat;
use crate::render_graph::ResourceId;
use crate::render_graph::canvas_pool::CanvasResourceSpec;

pub const DEFAULT_TRANSIENT_IMAGE_ALIGNMENT: u64 = 65_536;
pub const DEFAULT_TRANSIENT_BUFFER_ALIGNMENT: u64 = 256;
pub const DEFAULT_IMAGE_MEMORY_POOL_KEY: u32 = 0;
pub const DEFAULT_BUFFER_MEMORY_POOL_KEY: u32 = 1;
pub const ASYNC_COMPUTE_MEMORY_POOL_KEY_STRIDE: u32 = 1 << 16;
pub const CROSS_QUEUE_MEMORY_POOL_KEY_STRIDE: u32 = 2 << 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum QueueDomain {
    #[default]
    Graphics,
    AsyncCompute,
}

#[inline]
#[must_use]
pub const fn memory_pool_key_for_domain(base_pool_key: u32, domain: QueueDomain) -> u32 {
    match domain {
        QueueDomain::Graphics => base_pool_key,
        QueueDomain::AsyncCompute => {
            base_pool_key.wrapping_add(ASYNC_COMPUTE_MEMORY_POOL_KEY_STRIDE)
        }
    }
}

#[inline]
#[must_use]
pub const fn memory_pool_key_for_cross_queue(base_pool_key: u32) -> u32 {
    base_pool_key.wrapping_add(CROSS_QUEUE_MEMORY_POOL_KEY_STRIDE)
}

#[inline]
#[must_use]
pub const fn domain_from_memory_pool_key(memory_pool_key: u32) -> Option<QueueDomain> {
    if memory_pool_key >= CROSS_QUEUE_MEMORY_POOL_KEY_STRIDE {
        None
    } else if memory_pool_key >= ASYNC_COMPUTE_MEMORY_POOL_KEY_STRIDE {
        Some(QueueDomain::AsyncCompute)
    } else {
        Some(QueueDomain::Graphics)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainAliasingInput {
    pub input: MemoryAliasingInput,
    pub domain: QueueDomain,
    pub is_cross_queue: bool,
}

#[must_use]
pub fn plan_transient_memory_aliasing_by_domain(
    inputs: &[DomainAliasingInput],
) -> MemoryAliasingPlan {
    let remapped: Vec<MemoryAliasingInput> = inputs
        .iter()
        .map(|entry| {
            let mut item = entry.input.clone();
            item.memory_pool_key = if entry.is_cross_queue {
                memory_pool_key_for_cross_queue(item.memory_pool_key)
            } else {
                memory_pool_key_for_domain(item.memory_pool_key, entry.domain)
            };
            item
        })
        .collect();
    plan_transient_memory_aliasing(&remapped)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TransientResourceKind {
    Image,
    Buffer,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransientResourceLifetime {
    pub resource: ResourceId,
    pub name: String,
    pub kind: TransientResourceKind,
    pub first_pass: u32,
    pub last_pass: u32,
    pub size_bytes: u64,
    pub alignment_bytes: u64,
    pub memory_type_bits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryAliasingInput {
    pub resource: ResourceId,
    pub name: String,
    pub kind: TransientResourceKind,
    pub first_pass: u32,
    pub last_pass: u32,
    pub size_bytes: u64,
    pub alignment_bytes: u64,
    pub memory_type_bits: u32,
    pub memory_pool_key: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AliasedAllocation {
    pub resource: ResourceId,
    pub name: String,
    pub kind: TransientResourceKind,
    pub heap_id: u32,
    pub offset_bytes: u64,
    pub size_bytes: u64,
    pub alignment_bytes: u64,
    pub first_pass: u32,
    pub last_pass: u32,
    pub aliased_predecessors: Vec<ResourceId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AliasedHeapPlan {
    pub heap_id: u32,
    pub memory_pool_key: u32,
    pub memory_type_bits: u32,
    pub total_size_bytes: u64,
    pub max_alignment_bytes: u64,
    pub member_resources: Vec<ResourceId>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryAliasingStats {
    pub transient_resource_count: usize,
    pub aliased_resource_count: usize,
    pub heap_count: usize,
    pub unaliased_total_bytes: u64,
    pub aliased_peak_bytes: u64,
    pub saved_bytes: u64,
    pub savings_permille: u32,
}

impl MemoryAliasingStats {
    #[must_use]
    pub fn savings_ratio(&self) -> f64 {
        if self.unaliased_total_bytes == 0 {
            0.0
        } else {
            self.saved_bytes as f64 / self.unaliased_total_bytes as f64
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryAliasingPlan {
    pub heaps: Vec<AliasedHeapPlan>,
    pub allocations: Vec<AliasedAllocation>,
    pub stats: MemoryAliasingStats,
}

impl MemoryAliasingPlan {
    #[must_use]
    pub fn allocation_of(&self, resource: ResourceId) -> Option<&AliasedAllocation> {
        self.allocations.iter().find(|a| a.resource == resource)
    }

    #[must_use]
    pub fn heap_of(&self, heap_id: u32) -> Option<&AliasedHeapPlan> {
        self.heaps.iter().find(|h| h.heap_id == heap_id)
    }

    #[must_use]
    pub fn predecessors_of(&self, resource: ResourceId) -> &[ResourceId] {
        self.allocation_of(resource)
            .map_or(&[], |a| a.aliased_predecessors.as_slice())
    }

    #[must_use]
    pub fn is_memory_aliased(&self, resource: ResourceId) -> bool {
        let Some(target) = self.allocation_of(resource) else {
            return false;
        };
        self.allocations.iter().any(|other| {
            other.resource != target.resource
                && other.heap_id == target.heap_id
                && byte_ranges_overlap(
                    target.offset_bytes,
                    target.size_bytes,
                    other.offset_bytes,
                    other.size_bytes,
                )
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedAliasBarrier {
    pub acquired_resource: ResourceId,
    pub previous_resource: ResourceId,
    pub heap_id: u32,
    pub src_stage: vk::PipelineStageFlags2,
    pub src_access: vk::AccessFlags2,
    pub dst_stage: vk::PipelineStageFlags2,
    pub dst_access: vk::AccessFlags2,
}

impl PlannedAliasBarrier {
    pub fn to_vk_memory_barrier2(self) -> vk::MemoryBarrier2<'static> {
        vk::MemoryBarrier2::default()
            .src_stage_mask(self.src_stage)
            .src_access_mask(self.src_access)
            .dst_stage_mask(self.dst_stage)
            .dst_access_mask(self.dst_access)
    }
}

#[inline]
#[must_use]
pub const fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        return value;
    }
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value.saturating_add(alignment - rem)
    }
}

#[inline]
#[must_use]
pub const fn byte_ranges_overlap(start_a: u64, size_a: u64, start_b: u64, size_b: u64) -> bool {
    if size_a == 0 || size_b == 0 {
        return false;
    }
    let end_a = start_a.saturating_add(size_a);
    let end_b = start_b.saturating_add(size_b);
    start_a < end_b && start_b < end_a
}

#[inline]
#[must_use]
pub const fn lifetimes_overlap(first_a: u32, last_a: u32, first_b: u32, last_b: u32) -> bool {
    !(last_a < first_b || last_b < first_a)
}

#[must_use]
pub const fn canvas_format_bytes_per_pixel(format: CanvasFormat) -> u64 {
    match format {
        CanvasFormat::R8Unorm => 1,
        CanvasFormat::R16Float => 2,
        CanvasFormat::Rgba8Unorm
        | CanvasFormat::Rgba8Srgb
        | CanvasFormat::Bgra8Unorm
        | CanvasFormat::Bgra8Srgb
        | CanvasFormat::R32Float
        | CanvasFormat::Rg16Float
        | CanvasFormat::R32Uint
        | CanvasFormat::D32Float
        | CanvasFormat::D24UnormS8Uint => 4,
        CanvasFormat::Rgba16Float | CanvasFormat::Rg32Float | CanvasFormat::D32FloatS8Uint => 8,
        CanvasFormat::Rgba32Float => 16,
    }
}

#[must_use]
pub fn estimate_canvas_memory_requirements(spec: &CanvasResourceSpec) -> (u64, u64) {
    let bpp = canvas_format_bytes_per_pixel(spec.desc.format);
    let samples = u64::from(spec.desc.msaa_samples.max(1));
    let layers = u64::from(spec.array_layers.max(1));
    let mip_levels = spec.mip_levels.max(1);

    let mut total_bytes = 0_u64;
    let mut mip_w = u64::from(spec.resolved_extent.0.max(1));
    let mut mip_h = u64::from(spec.resolved_extent.1.max(1));
    let mut mip_d = u64::from(spec.resolved_extent.2.max(1));

    for _ in 0..mip_levels {
        let level_texels = mip_w
            .saturating_mul(mip_h)
            .saturating_mul(mip_d)
            .saturating_mul(layers)
            .saturating_mul(samples);
        total_bytes = total_bytes.saturating_add(level_texels.saturating_mul(bpp));
        mip_w = (mip_w >> 1).max(1);
        mip_h = (mip_h >> 1).max(1);
        mip_d = (mip_d >> 1).max(1);
    }

    let alignment = DEFAULT_TRANSIENT_IMAGE_ALIGNMENT;
    let aligned_size = align_up(total_bytes.max(alignment), alignment);
    (aligned_size, alignment)
}

#[derive(Debug, Clone)]
struct PlacedBlock {
    resource: ResourceId,
    name: String,
    kind: TransientResourceKind,
    offset_bytes: u64,
    size_bytes: u64,
    alignment_bytes: u64,
    first_pass: u32,
    last_pass: u32,
}

#[derive(Debug, Clone)]
struct HeapBuilder {
    memory_pool_key: u32,
    memory_type_bits: u32,
    total_size_bytes: u64,
    max_alignment_bytes: u64,
    blocks: Vec<PlacedBlock>,
}

impl HeapBuilder {
    fn find_lowest_fit_offset(
        &self,
        first_pass: u32,
        last_pass: u32,
        size: u64,
        align: u64,
    ) -> u64 {
        let mut conflicts: Vec<(u64, u64)> = self
            .blocks
            .iter()
            .filter(|b| lifetimes_overlap(b.first_pass, b.last_pass, first_pass, last_pass))
            .map(|b| (b.offset_bytes, b.offset_bytes.saturating_add(b.size_bytes)))
            .collect();

        if conflicts.is_empty() {
            return 0;
        }

        conflicts.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(conflicts.len());
        for (start, end) in conflicts {
            if let Some(last) = merged.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                merged.push((start, end));
            }
        }

        let mut candidate = 0_u64;
        for (c_start, c_end) in merged {
            let aligned = align_up(candidate, align);
            if aligned.saturating_add(size) <= c_start {
                return aligned;
            }
            if c_end > candidate {
                candidate = c_end;
            }
        }

        align_up(candidate, align)
    }
}

fn compute_minimal_predecessors(
    target: &PlacedBlock,
    heap_blocks: &[PlacedBlock],
) -> Vec<ResourceId> {
    let mut candidates: Vec<&PlacedBlock> = heap_blocks
        .iter()
        .filter(|other| {
            other.resource != target.resource
                && other.last_pass < target.first_pass
                && byte_ranges_overlap(
                    target.offset_bytes,
                    target.size_bytes,
                    other.offset_bytes,
                    other.size_bytes,
                )
        })
        .collect();

    if candidates.is_empty() {
        return Vec::new();
    }

    candidates.sort_by(|a, b| {
        b.last_pass
            .cmp(&a.last_pass)
            .then_with(|| a.resource.cmp(&b.resource))
    });

    let target_start = target.offset_bytes;
    let target_end = target.offset_bytes.saturating_add(target.size_bytes);
    let mut uncovered: Vec<(u64, u64)> = vec![(target_start, target_end)];
    let mut selected: Vec<(u32, ResourceId)> = Vec::new();

    for cand in candidates {
        if uncovered.is_empty() {
            break;
        }
        let c_start = cand.offset_bytes.max(target_start);
        let c_end = cand
            .offset_bytes
            .saturating_add(cand.size_bytes)
            .min(target_end);
        if c_start >= c_end {
            continue;
        }

        let mut contributed = false;
        let mut next_uncovered = Vec::with_capacity(uncovered.len() + 1);
        for (u_start, u_end) in uncovered {
            if c_end <= u_start || c_start >= u_end {
                next_uncovered.push((u_start, u_end));
                continue;
            }
            contributed = true;
            if c_start > u_start {
                next_uncovered.push((u_start, c_start));
            }
            if c_end < u_end {
                next_uncovered.push((c_end, u_end));
            }
        }
        uncovered = next_uncovered;
        if contributed {
            selected.push((cand.last_pass, cand.resource));
        }
    }

    selected.sort_by_key(|&(last_pass, res)| (last_pass, res));
    let mut deduped = Vec::with_capacity(selected.len());
    let mut seen = BTreeSet::new();
    for (_, res) in selected {
        if seen.insert(res) {
            deduped.push(res);
        }
    }
    deduped
}

#[must_use]
pub fn plan_transient_memory_aliasing(inputs: &[MemoryAliasingInput]) -> MemoryAliasingPlan {
    if inputs.is_empty() {
        return MemoryAliasingPlan::default();
    }

    let mut buckets: BTreeMap<u32, Vec<&MemoryAliasingInput>> = BTreeMap::new();
    let mut unaliased_total_bytes = 0_u64;
    let mut transient_resource_count = 0_usize;

    for item in inputs {
        if item.size_bytes == 0 {
            continue;
        }
        transient_resource_count += 1;
        unaliased_total_bytes = unaliased_total_bytes.saturating_add(item.size_bytes);
        buckets.entry(item.memory_pool_key).or_default().push(item);
    }

    if transient_resource_count == 0 {
        return MemoryAliasingPlan::default();
    }

    let mut heap_builders: Vec<HeapBuilder> = Vec::new();

    for (pool_key, mut items) in buckets {
        items.sort_by_key(|item| {
            (
                Reverse(item.size_bytes),
                item.first_pass,
                item.last_pass,
                item.resource,
            )
        });

        let pool_heap_start = heap_builders.len();
        for item in items {
            let align = item.alignment_bytes.max(1);
            let item_type_bits = if item.memory_type_bits == 0 {
                u32::MAX
            } else {
                item.memory_type_bits
            };

            let mut best_choice: Option<(usize, u64, u64)> = None;
            for (heap_idx, heap) in heap_builders[pool_heap_start..].iter().enumerate() {
                let compat_bits = heap.memory_type_bits & item_type_bits;
                if compat_bits == 0 {
                    continue;
                }
                let offset = heap.find_lowest_fit_offset(
                    item.first_pass,
                    item.last_pass,
                    item.size_bytes,
                    align,
                );
                let new_total = heap
                    .total_size_bytes
                    .max(offset.saturating_add(item.size_bytes));
                let growth = new_total.saturating_sub(heap.total_size_bytes);
                let global_idx = pool_heap_start + heap_idx;
                let better = match best_choice {
                    None => true,
                    Some((best_idx, best_growth, best_offset)) => {
                        (growth, offset, global_idx) < (best_growth, best_offset, best_idx)
                    }
                };
                if better {
                    best_choice = Some((global_idx, growth, offset));
                }
            }

            if let Some((heap_idx, _, offset)) = best_choice {
                let heap = &mut heap_builders[heap_idx];
                heap.memory_type_bits &= item_type_bits;
                heap.max_alignment_bytes = heap.max_alignment_bytes.max(align);
                heap.total_size_bytes = heap
                    .total_size_bytes
                    .max(offset.saturating_add(item.size_bytes));
                heap.blocks.push(PlacedBlock {
                    resource: item.resource,
                    name: item.name.clone(),
                    kind: item.kind,
                    offset_bytes: offset,
                    size_bytes: item.size_bytes,
                    alignment_bytes: align,
                    first_pass: item.first_pass,
                    last_pass: item.last_pass,
                });
            } else {
                heap_builders.push(HeapBuilder {
                    memory_pool_key: pool_key,
                    memory_type_bits: item_type_bits,
                    total_size_bytes: item.size_bytes,
                    max_alignment_bytes: align,
                    blocks: vec![PlacedBlock {
                        resource: item.resource,
                        name: item.name.clone(),
                        kind: item.kind,
                        offset_bytes: 0,
                        size_bytes: item.size_bytes,
                        alignment_bytes: align,
                        first_pass: item.first_pass,
                        last_pass: item.last_pass,
                    }],
                });
            }
        }
    }

    let mut heaps = Vec::with_capacity(heap_builders.len());
    let mut allocations = Vec::with_capacity(transient_resource_count);
    let mut aliased_peak_bytes = 0_u64;
    let mut aliased_resources = BTreeSet::new();

    for (idx, heap) in heap_builders.into_iter().enumerate() {
        let heap_id = idx as u32;
        aliased_peak_bytes = aliased_peak_bytes.saturating_add(heap.total_size_bytes);

        let mut member_resources: Vec<ResourceId> =
            heap.blocks.iter().map(|b| b.resource).collect();
        member_resources.sort_unstable();

        for block in &heap.blocks {
            let predecessors = compute_minimal_predecessors(block, &heap.blocks);
            if !predecessors.is_empty() {
                aliased_resources.insert(block.resource);
                for &pred in &predecessors {
                    aliased_resources.insert(pred);
                }
            }
            allocations.push(AliasedAllocation {
                resource: block.resource,
                name: block.name.clone(),
                kind: block.kind,
                heap_id,
                offset_bytes: block.offset_bytes,
                size_bytes: block.size_bytes,
                alignment_bytes: block.alignment_bytes,
                first_pass: block.first_pass,
                last_pass: block.last_pass,
                aliased_predecessors: predecessors,
            });
        }

        heaps.push(AliasedHeapPlan {
            heap_id,
            memory_pool_key: heap.memory_pool_key,
            memory_type_bits: heap.memory_type_bits,
            total_size_bytes: heap.total_size_bytes,
            max_alignment_bytes: heap.max_alignment_bytes,
            member_resources,
        });
    }

    allocations.sort_by_key(|a| (a.first_pass, a.last_pass, a.resource));

    let saved_bytes = unaliased_total_bytes.saturating_sub(aliased_peak_bytes);
    let savings_permille = if unaliased_total_bytes == 0 {
        0
    } else {
        ((saved_bytes as u128 * 1000) / unaliased_total_bytes as u128) as u32
    };

    let stats = MemoryAliasingStats {
        transient_resource_count,
        aliased_resource_count: aliased_resources.len(),
        heap_count: heaps.len(),
        unaliased_total_bytes,
        aliased_peak_bytes,
        saved_bytes,
        savings_permille,
    };

    MemoryAliasingPlan {
        heaps,
        allocations,
        stats,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MemoryAliasingInput, TransientResourceKind, align_up, byte_ranges_overlap,
        lifetimes_overlap, plan_transient_memory_aliasing,
    };
    use crate::render_graph::ResourceId;

    #[allow(clippy::too_many_arguments)]
    fn make_input(
        id: u32,
        kind: TransientResourceKind,
        first_pass: u32,
        last_pass: u32,
        size_bytes: u64,
        alignment_bytes: u64,
        memory_type_bits: u32,
        memory_pool_key: u32,
    ) -> MemoryAliasingInput {
        MemoryAliasingInput {
            resource: ResourceId(id),
            name: format!("res_{id}"),
            kind,
            first_pass,
            last_pass,
            size_bytes,
            alignment_bytes,
            memory_type_bits,
            memory_pool_key,
        }
    }

    #[test]
    fn non_overlapping_lifetimes_alias_same_offset_and_report_savings() {
        let inputs = vec![
            make_input(
                0,
                TransientResourceKind::Image,
                0,
                1,
                1024 * 1024,
                65536,
                0b11,
                0,
            ),
            make_input(
                1,
                TransientResourceKind::Image,
                2,
                3,
                512 * 1024,
                65536,
                0b11,
                0,
            ),
            make_input(
                2,
                TransientResourceKind::Image,
                4,
                5,
                1024 * 1024,
                65536,
                0b11,
                0,
            ),
        ];

        let plan = plan_transient_memory_aliasing(&inputs);
        assert_eq!(plan.heaps.len(), 1);
        assert_eq!(plan.stats.unaliased_total_bytes, 2_621_440);
        assert_eq!(plan.stats.aliased_peak_bytes, 1_048_576);
        assert_eq!(plan.stats.saved_bytes, 1_572_864);
        assert_eq!(plan.stats.aliased_resource_count, 3);
        assert!(plan.stats.savings_permille >= 600);

        let a0 = plan.allocation_of(ResourceId(0)).expect("res 0 allocated");
        let a1 = plan.allocation_of(ResourceId(1)).expect("res 1 allocated");
        let a2 = plan.allocation_of(ResourceId(2)).expect("res 2 allocated");
        assert_eq!(a0.offset_bytes, 0);
        assert_eq!(a1.offset_bytes, 0);
        assert_eq!(a2.offset_bytes, 0);
        assert!(a0.aliased_predecessors.is_empty());
        assert_eq!(a1.aliased_predecessors, vec![ResourceId(0)]);
        assert_eq!(a2.aliased_predecessors, vec![ResourceId(0), ResourceId(1)]);
    }

    #[test]
    fn overlapping_lifetimes_never_overlap_in_memory_and_respect_alignment() {
        let inputs = vec![
            make_input(0, TransientResourceKind::Buffer, 0, 3, 300, 256, 0b1, 1),
            make_input(1, TransientResourceKind::Buffer, 1, 2, 500, 512, 0b1, 1),
            make_input(2, TransientResourceKind::Buffer, 3, 4, 400, 256, 0b1, 1),
        ];

        let plan = plan_transient_memory_aliasing(&inputs);
        assert_eq!(plan.heaps.len(), 1);

        for i in 0..plan.allocations.len() {
            let a = &plan.allocations[i];
            assert_eq!(a.offset_bytes % a.alignment_bytes, 0);
            for b in &plan.allocations[i + 1..] {
                if a.heap_id == b.heap_id
                    && lifetimes_overlap(a.first_pass, a.last_pass, b.first_pass, b.last_pass)
                {
                    assert!(
                        !byte_ranges_overlap(
                            a.offset_bytes,
                            a.size_bytes,
                            b.offset_bytes,
                            b.size_bytes
                        ),
                        "overlapping lifetimes must not share memory range"
                    );
                }
            }
        }

        let a2 = plan.allocation_of(ResourceId(2)).expect("res 2 allocated");
        assert_eq!(a2.offset_bytes, 0);
        assert_eq!(a2.aliased_predecessors, vec![ResourceId(1)]);
    }

    #[test]
    fn incompatible_memory_types_split_into_separate_heaps_deterministically() {
        let inputs = vec![
            make_input(
                0,
                TransientResourceKind::Image,
                0,
                1,
                65536,
                65536,
                0b0010,
                0,
            ),
            make_input(
                1,
                TransientResourceKind::Image,
                2,
                3,
                65536,
                65536,
                0b0100,
                0,
            ),
        ];

        let plan_a = plan_transient_memory_aliasing(&inputs);
        let plan_b = plan_transient_memory_aliasing(&inputs);
        assert_eq!(plan_a, plan_b);
        assert_eq!(plan_a.heaps.len(), 2);
        assert_eq!(plan_a.stats.saved_bytes, 0);
        assert_eq!(plan_a.stats.aliased_resource_count, 0);
        assert_eq!(align_up(65537, 65536), 131_072);
    }
}
