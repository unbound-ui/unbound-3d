use std::collections::VecDeque;

use ash::vk;

use crate::error::{RenderError, RenderResult};
use crate::vk_helpers::{DeviceContext, GpuBuffer};

pub const DEFAULT_FRAMES_IN_FLIGHT: usize = 2;
pub const MIN_FRAMES_IN_FLIGHT: usize = 2;
pub const MAX_FRAMES_IN_FLIGHT: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameInFlightConfig {
    pub frames_in_flight: usize,
}

impl Default for FrameInFlightConfig {
    fn default() -> Self {
        Self {
            frames_in_flight: DEFAULT_FRAMES_IN_FLIGHT,
        }
    }
}

impl FrameInFlightConfig {
    #[must_use]
    pub const fn new(frames_in_flight: usize) -> Self {
        Self { frames_in_flight }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if !(MIN_FRAMES_IN_FLIGHT..=MAX_FRAMES_IN_FLIGHT).contains(&self.frames_in_flight) {
            return Err(RenderError::InvalidInput(format!(
                "frames_in_flight must be in {MIN_FRAMES_IN_FLIGHT}..={MAX_FRAMES_IN_FLIGHT}, got {}",
                self.frames_in_flight
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameSlotTicket {
    pub slot_index: usize,
    pub frame_index: u64,
    pub signal_value: u64,
    pub completed_value: u64,
}

pub struct FrameInFlightRing {
    timeline_semaphore: vk::Semaphore,
    frames_in_flight: usize,
    next_frame_index: u64,
    last_timeline_value: u64,
    slot_signal_values: Vec<u64>,
}

impl FrameInFlightRing {
    pub fn new(ctx: &DeviceContext, config: FrameInFlightConfig) -> RenderResult<Self> {
        config.validate()?;
        if !ctx.timeline_semaphore_enabled {
            return Err(RenderError::InvalidInput(
                "timeline semaphore feature must be enabled on DeviceContext".to_owned(),
            ));
        }

        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: DeviceContext holds a valid Vulkan 1.2+ logical device with timelineSemaphore enabled.
        let timeline_semaphore = unsafe { ctx.device.create_semaphore(&create_info, None)? };

        Ok(Self {
            timeline_semaphore,
            frames_in_flight: config.frames_in_flight,
            next_frame_index: 0,
            last_timeline_value: 0,
            slot_signal_values: vec![0; config.frames_in_flight],
        })
    }

    #[must_use]
    pub const fn semaphore(&self) -> vk::Semaphore {
        self.timeline_semaphore
    }

    #[must_use]
    pub const fn frames_in_flight(&self) -> usize {
        self.frames_in_flight
    }

    #[must_use]
    pub const fn next_frame_index(&self) -> u64 {
        self.next_frame_index
    }

    #[must_use]
    pub const fn last_timeline_value(&self) -> u64 {
        self.last_timeline_value
    }

    #[must_use]
    pub fn signal_value_for_slot(&self, slot_index: usize) -> Option<u64> {
        self.slot_signal_values.get(slot_index).copied()
    }

    fn ensure_alive(&self) -> RenderResult<()> {
        if self.timeline_semaphore == vk::Semaphore::null() {
            return Err(RenderError::InvalidInput(
                "FrameInFlightRing has been destroyed".to_owned(),
            ));
        }
        Ok(())
    }

    pub fn poll_completed_value(&self, device: &ash::Device) -> RenderResult<u64> {
        self.ensure_alive()?;
        // SAFETY: timeline_semaphore is non-null and created on this logical device.
        let value = unsafe { device.get_semaphore_counter_value(self.timeline_semaphore)? };
        Ok(value)
    }

    pub fn wait_for_value(
        &self,
        device: &ash::Device,
        target_value: u64,
        timeout_ns: u64,
    ) -> RenderResult<()> {
        self.ensure_alive()?;
        if target_value == 0 {
            return Ok(());
        }
        let semaphores = [self.timeline_semaphore];
        let values = [target_value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: semaphores and values slices stay alive for the duration of wait_semaphores.
        unsafe { device.wait_semaphores(&wait_info, timeout_ns)? };
        Ok(())
    }

    pub fn wait_for_slot(
        &self,
        device: &ash::Device,
        slot_index: usize,
        timeout_ns: u64,
    ) -> RenderResult<u64> {
        self.ensure_alive()?;
        let required = self
            .slot_signal_values
            .get(slot_index)
            .copied()
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "frame slot index {slot_index} out of range for frames_in_flight={}",
                    self.frames_in_flight
                ))
            })?;
        self.wait_for_value(device, required, timeout_ns)?;
        self.poll_completed_value(device)
    }

    pub fn begin_frame(
        &mut self,
        device: &ash::Device,
        timeout_ns: u64,
    ) -> RenderResult<FrameSlotTicket> {
        self.ensure_alive()?;
        let slot_index = (self.next_frame_index % self.frames_in_flight as u64) as usize;
        let completed_value = self.wait_for_slot(device, slot_index, timeout_ns)?;
        let signal_value = self.last_timeline_value.checked_add(1).ok_or_else(|| {
            RenderError::InvalidInput("timeline semaphore counter overflow".to_owned())
        })?;
        let frame_index = self.next_frame_index;
        let next_frame_index = self
            .next_frame_index
            .checked_add(1)
            .ok_or_else(|| RenderError::InvalidInput("frame index counter overflow".to_owned()))?;

        self.last_timeline_value = signal_value;
        self.slot_signal_values[slot_index] = signal_value;
        self.next_frame_index = next_frame_index;

        Ok(FrameSlotTicket {
            slot_index,
            frame_index,
            signal_value,
            completed_value,
        })
    }

    pub fn signal_submit_info(
        &self,
        signal_value: u64,
        stage_mask: vk::PipelineStageFlags2,
    ) -> RenderResult<vk::SemaphoreSubmitInfo<'static>> {
        self.ensure_alive()?;
        if signal_value == 0 {
            return Err(RenderError::InvalidInput(
                "timeline signal_value must be greater than zero".to_owned(),
            ));
        }
        Ok(vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline_semaphore)
            .value(signal_value)
            .stage_mask(stage_mask))
    }

    pub fn wait_submit_info(
        &self,
        wait_value: u64,
        stage_mask: vk::PipelineStageFlags2,
    ) -> RenderResult<vk::SemaphoreSubmitInfo<'static>> {
        self.ensure_alive()?;
        Ok(vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline_semaphore)
            .value(wait_value)
            .stage_mask(stage_mask))
    }

    pub fn wait_idle(&self, device: &ash::Device, timeout_ns: u64) -> RenderResult<u64> {
        self.wait_for_value(device, self.last_timeline_value, timeout_ns)?;
        self.poll_completed_value(device)
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        if self.timeline_semaphore != vk::Semaphore::null() {
            // SAFETY: Caller guarantees GPU work referencing this semaphore has completed before destroy.
            unsafe {
                device.destroy_semaphore(self.timeline_semaphore, None);
            }
            self.timeline_semaphore = vk::Semaphore::null();
        }
        self.slot_signal_values.fill(0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingAllocation {
    pub buffer: vk::Buffer,
    pub offset: vk::DeviceSize,
    pub size: vk::DeviceSize,
    pub timeline_value: u64,
    pub wrapped: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StagingRingSegment {
    end_offset: vk::DeviceSize,
    consumed_bytes: vk::DeviceSize,
    timeline_value: u64,
}

fn align_up(value: vk::DeviceSize, align: vk::DeviceSize) -> RenderResult<vk::DeviceSize> {
    if align == 0 || !align.is_power_of_two() {
        return Err(RenderError::InvalidInput(format!(
            "staging alignment must be a non-zero power of two, got {align}"
        )));
    }
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| RenderError::InvalidInput("staging alignment offset overflow".to_owned()))
}

pub struct StagingRingAllocator {
    buffer: GpuBuffer,
    capacity: vk::DeviceSize,
    head: vk::DeviceSize,
    tail: vk::DeviceSize,
    in_flight_bytes: vk::DeviceSize,
    last_allocated_timeline: u64,
    segments: VecDeque<StagingRingSegment>,
}

impl StagingRingAllocator {
    pub fn new(ctx: &DeviceContext, capacity: vk::DeviceSize) -> RenderResult<Self> {
        if capacity == 0 {
            return Err(RenderError::InvalidInput(
                "staging ring capacity must be greater than zero".to_owned(),
            ));
        }
        let mut buffer = GpuBuffer::new(
            ctx,
            capacity,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        if !buffer.is_persistently_mapped() {
            buffer.destroy(&ctx.device);
            return Err(RenderError::InvalidInput(
                "staging ring buffer must be persistently mapped".to_owned(),
            ));
        }

        Ok(Self {
            buffer,
            capacity,
            head: 0,
            tail: 0,
            in_flight_bytes: 0,
            last_allocated_timeline: 0,
            segments: VecDeque::new(),
        })
    }

    #[must_use]
    pub const fn buffer(&self) -> vk::Buffer {
        self.buffer.buffer
    }

    #[must_use]
    pub const fn capacity(&self) -> vk::DeviceSize {
        self.capacity
    }

    #[must_use]
    pub const fn head(&self) -> vk::DeviceSize {
        self.head
    }

    #[must_use]
    pub const fn tail(&self) -> vk::DeviceSize {
        self.tail
    }

    #[must_use]
    pub const fn in_flight_bytes(&self) -> vk::DeviceSize {
        self.in_flight_bytes
    }

    #[must_use]
    pub const fn available_bytes(&self) -> vk::DeviceSize {
        self.capacity.saturating_sub(self.in_flight_bytes)
    }

    #[must_use]
    pub fn pending_segment_count(&self) -> usize {
        self.segments.len()
    }

    #[must_use]
    pub const fn is_persistently_mapped(&self) -> bool {
        self.buffer.is_persistently_mapped()
    }

    pub fn allocate(
        &mut self,
        size: vk::DeviceSize,
        align: vk::DeviceSize,
        timeline_value: u64,
    ) -> RenderResult<StagingAllocation> {
        if self.buffer.buffer == vk::Buffer::null() {
            return Err(RenderError::InvalidInput(
                "StagingRingAllocator has been destroyed".to_owned(),
            ));
        }
        if size == 0 {
            return Err(RenderError::InvalidInput(
                "staging allocation size must be greater than zero".to_owned(),
            ));
        }
        if timeline_value == 0 {
            return Err(RenderError::InvalidInput(
                "staging allocation timeline_value must be greater than zero".to_owned(),
            ));
        }
        if timeline_value < self.last_allocated_timeline {
            return Err(RenderError::InvalidInput(format!(
                "staging allocation timeline_value {timeline_value} regressed below {}",
                self.last_allocated_timeline
            )));
        }
        if size > self.capacity {
            return Err(RenderError::InvalidInput(format!(
                "staging allocation size {size} exceeds ring capacity {}",
                self.capacity
            )));
        }

        let aligned_head = align_up(self.head, align)?;
        let free_bytes = self.available_bytes();
        let linear_end = aligned_head.checked_add(size).ok_or_else(|| {
            RenderError::InvalidInput("staging allocation end offset overflow".to_owned())
        })?;

        let (offset, new_head, consumed_bytes, wrapped) = if linear_end <= self.capacity {
            let padding = aligned_head - self.head;
            let consumed = padding.checked_add(size).ok_or_else(|| {
                RenderError::InvalidInput("staging consumed bytes overflow".to_owned())
            })?;
            if consumed > free_bytes {
                return Err(RenderError::InvalidInput(format!(
                    "staging ring exhausted: need {consumed} bytes, only {free_bytes} bytes available"
                )));
            }
            let next_head = if linear_end == self.capacity {
                0
            } else {
                linear_end
            };
            (aligned_head, next_head, consumed, false)
        } else {
            let tail_waste = self.capacity - self.head;
            let consumed = tail_waste.checked_add(size).ok_or_else(|| {
                RenderError::InvalidInput("staging wrap-around consumed bytes overflow".to_owned())
            })?;
            if consumed > free_bytes {
                return Err(RenderError::InvalidInput(format!(
                    "staging ring exhausted on wrap-around: need {consumed} bytes, only {free_bytes} bytes available"
                )));
            }
            let next_head = if size == self.capacity { 0 } else { size };
            (0, next_head, consumed, true)
        };

        self.head = new_head;
        self.in_flight_bytes += consumed_bytes;
        self.last_allocated_timeline = timeline_value;
        self.segments.push_back(StagingRingSegment {
            end_offset: new_head,
            consumed_bytes,
            timeline_value,
        });

        Ok(StagingAllocation {
            buffer: self.buffer.buffer,
            offset,
            size,
            timeline_value,
            wrapped,
        })
    }

    pub fn write(
        &self,
        device: &ash::Device,
        allocation: StagingAllocation,
        data: &[u8],
    ) -> RenderResult<()> {
        if self.buffer.buffer == vk::Buffer::null() {
            return Err(RenderError::InvalidInput(
                "StagingRingAllocator has been destroyed".to_owned(),
            ));
        }
        if allocation.buffer != self.buffer.buffer {
            return Err(RenderError::InvalidInput(
                "staging allocation does not belong to this StagingRingAllocator".to_owned(),
            ));
        }
        let byte_len = data.len() as vk::DeviceSize;
        if byte_len > allocation.size {
            return Err(RenderError::InvalidInput(format!(
                "staging write length {byte_len} exceeds allocation size {}",
                allocation.size
            )));
        }
        self.buffer.write_bytes_at(device, allocation.offset, data)
    }

    pub fn allocate_and_write(
        &mut self,
        device: &ash::Device,
        data: &[u8],
        align: vk::DeviceSize,
        timeline_value: u64,
    ) -> RenderResult<StagingAllocation> {
        let allocation = self.allocate(data.len() as vk::DeviceSize, align, timeline_value)?;
        self.write(device, allocation, data)?;
        Ok(allocation)
    }

    pub fn reclaim_up_to(&mut self, completed_timeline: u64) -> vk::DeviceSize {
        let mut reclaimed: vk::DeviceSize = 0;
        while let Some(front) = self.segments.front().copied() {
            if front.timeline_value > completed_timeline {
                break;
            }
            self.segments.pop_front();
            self.in_flight_bytes = self.in_flight_bytes.saturating_sub(front.consumed_bytes);
            self.tail = front.end_offset;
            reclaimed += front.consumed_bytes;
        }
        if self.segments.is_empty() {
            self.head = 0;
            self.tail = 0;
            self.in_flight_bytes = 0;
        }
        reclaimed
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.buffer.destroy(device);
        self.segments.clear();
        self.head = 0;
        self.tail = 0;
        self.in_flight_bytes = 0;
        self.capacity = 0;
    }
}

#[derive(Debug)]
struct RetiredEntry<T> {
    retire_at_timeline: u64,
    resource: T,
}

#[derive(Debug)]
pub struct DeferredResourceRetireQueue<T> {
    entries: Vec<RetiredEntry<T>>,
}

impl<T> Default for DeferredResourceRetireQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> DeferredResourceRetireQueue<T> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn push(&mut self, retire_at_timeline: u64, resource: T) {
        self.entries.push(RetiredEntry {
            retire_at_timeline,
            resource,
        });
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn min_pending_timeline(&self) -> Option<u64> {
        self.entries
            .iter()
            .map(|entry| entry.retire_at_timeline)
            .min()
    }

    #[must_use]
    pub fn max_pending_timeline(&self) -> Option<u64> {
        self.entries
            .iter()
            .map(|entry| entry.retire_at_timeline)
            .max()
    }

    pub fn drain_completed(&mut self, completed_timeline: u64) -> Vec<T> {
        if !self
            .entries
            .iter()
            .any(|entry| entry.retire_at_timeline <= completed_timeline)
        {
            return Vec::new();
        }
        let mut ready = Vec::new();
        let mut remaining = Vec::with_capacity(self.entries.len());
        for entry in self.entries.drain(..) {
            if entry.retire_at_timeline <= completed_timeline {
                ready.push(entry.resource);
            } else {
                remaining.push(entry);
            }
        }
        self.entries = remaining;
        ready
    }

    pub fn drain_completed_with<F>(&mut self, completed_timeline: u64, mut on_retire: F) -> usize
    where
        F: FnMut(T),
    {
        let retired = self.drain_completed(completed_timeline);
        let count = retired.len();
        for resource in retired {
            on_retire(resource);
        }
        count
    }

    pub fn drain_all(&mut self) -> Vec<T> {
        self.entries.drain(..).map(|entry| entry.resource).collect()
    }

    pub fn drain_all_with<F>(&mut self, mut on_retire: F) -> usize
    where
        F: FnMut(T),
    {
        let mut count = 0;
        for entry in self.entries.drain(..) {
            on_retire(entry.resource);
            count += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_in_flight_config_enforces_range() {
        assert_eq!(FrameInFlightConfig::default().frames_in_flight, 2);
        assert!(FrameInFlightConfig::new(2).validate().is_ok());
        assert!(FrameInFlightConfig::new(3).validate().is_ok());
        assert!(FrameInFlightConfig::new(0).validate().is_err());
        assert!(FrameInFlightConfig::new(1).validate().is_err());
        assert!(FrameInFlightConfig::new(4).validate().is_err());
    }

    #[test]
    fn align_up_handles_powers_of_two_and_rejects_invalid() {
        assert_eq!(align_up(0, 16).ok(), Some(0));
        assert_eq!(align_up(1, 16).ok(), Some(16));
        assert_eq!(align_up(16, 16).ok(), Some(16));
        assert_eq!(align_up(17, 64).ok(), Some(64));
        assert!(align_up(16, 0).is_err());
        assert!(align_up(16, 3).is_err());
        assert!(align_up(u64::MAX, 16).is_err());
    }

    #[test]
    fn deferred_retire_queue_releases_exact_timeline_entries() {
        let mut queue = DeferredResourceRetireQueue::new();
        assert!(queue.is_empty());
        assert_eq!(queue.min_pending_timeline(), None);

        queue.push(3, "c");
        queue.push(1, "a1");
        queue.push(2, "b");
        queue.push(1, "a2");
        assert_eq!(queue.len(), 4);
        assert_eq!(queue.min_pending_timeline(), Some(1));
        assert_eq!(queue.max_pending_timeline(), Some(3));

        assert!(queue.drain_completed(0).is_empty());
        assert_eq!(queue.drain_completed(1), vec!["a1", "a2"]);
        assert_eq!(queue.len(), 2);
        assert_eq!(queue.min_pending_timeline(), Some(2));

        let mut seen = Vec::new();
        let retired = queue.drain_completed_with(2, |item| seen.push(item));
        assert_eq!(retired, 1);
        assert_eq!(seen, vec!["b"]);
        assert_eq!(queue.len(), 1);

        assert_eq!(queue.drain_all(), vec!["c"]);
        assert!(queue.is_empty());
    }
}
