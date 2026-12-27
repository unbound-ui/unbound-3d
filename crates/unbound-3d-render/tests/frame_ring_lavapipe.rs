use ash::vk;
use unbound_3d_render::vk_helpers::frame_ring::{
    DeferredResourceRetireQueue, FrameInFlightConfig, FrameInFlightRing, StagingRingAllocator,
};
use unbound_3d_render::vk_helpers::{BufferBarrierDesc, GpuBuffer, cmd_pipeline_buffer_barriers};
use unbound_3d_render::vvl_test_support::{
    VvlHarnessConfig, VvlLavapipeHarness, vvl_is_strictly_required,
};

#[test]
fn frame_in_flight_config_validates_bounds_and_default() {
    let default_cfg = FrameInFlightConfig::default();
    assert_eq!(default_cfg.frames_in_flight, 2);
    assert!(default_cfg.validate().is_ok());
    assert!(FrameInFlightConfig::new(2).validate().is_ok());
    assert!(FrameInFlightConfig::new(3).validate().is_ok());
    assert!(FrameInFlightConfig::new(0).validate().is_err());
    assert!(FrameInFlightConfig::new(1).validate().is_err());
    assert!(FrameInFlightConfig::new(4).validate().is_err());
}

#[test]
fn deferred_retire_queue_drains_precisely_and_supports_drain_all() {
    let mut queue = DeferredResourceRetireQueue::new();
    assert!(queue.is_empty());

    queue.push(5, 50_u32);
    queue.push(2, 20_u32);
    queue.push(2, 21_u32);
    queue.push(4, 40_u32);

    assert_eq!(queue.len(), 4);
    assert_eq!(queue.min_pending_timeline(), Some(2));
    assert_eq!(queue.max_pending_timeline(), Some(5));

    assert!(queue.drain_completed(1).is_empty());
    assert_eq!(queue.drain_completed(2), vec![20, 21]);
    assert_eq!(queue.len(), 2);
    assert_eq!(queue.min_pending_timeline(), Some(4));

    assert_eq!(queue.drain_completed(4), vec![40]);
    assert_eq!(queue.len(), 1);

    assert_eq!(queue.drain_all(), vec![50]);
    assert!(queue.is_empty());
    assert_eq!(queue.min_pending_timeline(), None);
}

#[test]
fn lavapipe_frame_in_flight_ring_multiframe_submit2_timeline_progression() {
    let cfg = VvlHarnessConfig::new("frame_ring_multiframe").with_timeline_semaphore(true);
    let Some(harness) = VvlLavapipeHarness::try_new(cfg) else {
        return;
    };

    if vvl_is_strictly_required() {
        assert!(harness.validation_enabled());
        assert!(harness.sync_validation_enabled());
    }

    let ctx = harness.device_context();
    assert!(ctx.timeline_semaphore_enabled);

    for frames_in_flight in [2_usize, 3_usize] {
        let mut ring = FrameInFlightRing::new(ctx, FrameInFlightConfig::new(frames_in_flight))
            .expect("create FrameInFlightRing");
        assert_eq!(ring.frames_in_flight(), frames_in_flight);
        assert_eq!(
            ring.poll_completed_value(&ctx.device)
                .expect("poll initial timeline"),
            0
        );

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(harness.command_pool())
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(frames_in_flight as u32);
        // SAFETY: Valid command pool on active Vulkan logical device.
        let cmd_bufs = unsafe {
            ctx.device
                .allocate_command_buffers(&alloc_info)
                .expect("allocate per-slot command buffers")
        };

        let total_frames = 8_u64;
        for frame in 0..total_frames {
            let ticket = ring
                .begin_frame(&ctx.device, u64::MAX)
                .expect("begin_frame must succeed");
            assert_eq!(ticket.frame_index, frame);
            assert_eq!(ticket.slot_index, (frame as usize) % frames_in_flight);
            assert_eq!(ticket.signal_value, frame + 1);
            assert_eq!(
                ring.signal_value_for_slot(ticket.slot_index),
                Some(ticket.signal_value)
            );
            if frame >= frames_in_flight as u64 {
                assert!(ticket.completed_value >= frame + 1 - frames_in_flight as u64);
            }

            let cmd = cmd_bufs[ticket.slot_index];
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: Previous submission using this slot has completed via begin_frame wait.
            unsafe {
                ctx.device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .expect("reset slot command buffer");
                ctx.device
                    .begin_command_buffer(cmd, &begin_info)
                    .expect("begin slot command buffer");
                ctx.device
                    .end_command_buffer(cmd)
                    .expect("end slot command buffer");
            }

            let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
            let signal_info = ring
                .signal_submit_info(ticket.signal_value, vk::PipelineStageFlags2::ALL_COMMANDS)
                .expect("build timeline signal submit info");
            let submit_info = vk::SubmitInfo2::default()
                .command_buffer_infos(std::slice::from_ref(&cmd_info))
                .signal_semaphore_infos(std::slice::from_ref(&signal_info));
            // SAFETY: Command buffer and timeline semaphore are valid and live until wait_idle.
            unsafe {
                ctx.device
                    .queue_submit2(
                        ctx.graphics_queue,
                        std::slice::from_ref(&submit_info),
                        vk::Fence::null(),
                    )
                    .expect("queue_submit2 timeline signal");
            }
        }

        let completed = ring
            .wait_idle(&ctx.device, u64::MAX)
            .expect("wait_idle timeline ring");
        assert_eq!(completed, total_frames);
        assert_eq!(ring.last_timeline_value(), total_frames);

        // SAFETY: All submissions referencing cmd_bufs have completed.
        unsafe {
            ctx.device
                .free_command_buffers(harness.command_pool(), &cmd_bufs);
        }
        ring.destroy(&ctx.device);
        ring.destroy(&ctx.device);
        assert!(ring.poll_completed_value(&ctx.device).is_err());
    }

    harness.assert_zero_vvl_errors("multiframe timeline submit2 progression");
    let (errors, _warnings) = harness.destroy_device_and_assert_clean();
    assert_eq!(errors, 0);
}

#[test]
fn lavapipe_staging_ring_copy_readback_wraparound_and_exhaustion() {
    let cfg = VvlHarnessConfig::new("staging_ring_lavapipe").with_timeline_semaphore(true);
    let Some(harness) = VvlLavapipeHarness::try_new(cfg) else {
        return;
    };

    let ctx = harness.device_context();
    let mut ring =
        FrameInFlightRing::new(ctx, FrameInFlightConfig::new(2)).expect("create FrameInFlightRing");
    let mut staging = StagingRingAllocator::new(ctx, 512).expect("create StagingRingAllocator");
    assert!(staging.is_persistently_mapped());
    assert_eq!(staging.capacity(), 512);
    assert_eq!(staging.available_bytes(), 512);

    assert!(staging.allocate(0, 16, 1).is_err());
    assert!(staging.allocate(16, 3, 1).is_err());
    assert!(staging.allocate(1024, 16, 1).is_err());
    assert!(staging.allocate(16, 16, 0).is_err());

    let mut device_bufs = [
        GpuBuffer::new(
            ctx,
            256,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("create device buffer 0"),
        GpuBuffer::new(
            ctx,
            256,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("create device buffer 1"),
    ];
    let mut readback_bufs = [
        GpuBuffer::new(
            ctx,
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create readback buffer 0"),
        GpuBuffer::new(
            ctx,
            256,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create readback buffer 1"),
    ];
    let mut pending_payloads: [Option<Vec<u8>>; 2] = [None, None];
    let mut prev_slot_signals = [0_u64; 2];

    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(harness.command_pool())
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(2);
    // SAFETY: Valid command pool on active Vulkan logical device.
    let cmd_bufs = unsafe {
        ctx.device
            .allocate_command_buffers(&alloc_info)
            .expect("allocate command buffers")
    };

    let mut saw_wrap = false;
    let test_cases: &[(usize, vk::DeviceSize, u8)] = &[
        (180, 16, 0x11),
        (180, 64, 0x22),
        (180, 32, 0x33),
        (128, 64, 0x44),
        (180, 16, 0x55),
    ];

    for &(len, align, seed) in test_cases {
        let ticket = ring
            .begin_frame(&ctx.device, u64::MAX)
            .expect("begin_frame");
        if let Some(expected) = pending_payloads[ticket.slot_index].take() {
            let readback = readback_bufs[ticket.slot_index]
                .read_bytes(&ctx.device, expected.len())
                .expect("read back completed slot bytes");
            assert_eq!(readback, expected);
        }
        let reclaim_limit = ticket.signal_value.saturating_sub(2);
        if reclaim_limit > 0 {
            let _ = staging.reclaim_up_to(reclaim_limit.min(ticket.completed_value));
        }

        let payload: Vec<u8> = (0..len)
            .map(|idx| seed.wrapping_add((idx as u8).wrapping_mul(7)))
            .collect();
        let alloc = staging
            .allocate_and_write(&ctx.device, &payload, align, ticket.signal_value)
            .expect("staging allocate_and_write");
        assert_eq!(alloc.offset % align, 0);
        assert_eq!(alloc.size, len as vk::DeviceSize);
        if alloc.wrapped {
            saw_wrap = true;
            assert_eq!(alloc.offset, 0);
        }

        let cmd = cmd_bufs[ticket.slot_index];
        let device_buf = &device_bufs[ticket.slot_index];
        let readback_buf = &readback_bufs[ticket.slot_index];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: Slot command buffer and slot buffers are idle after begin_frame wait.
        unsafe {
            ctx.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .expect("reset cmd");
            ctx.device
                .begin_command_buffer(cmd, &begin_info)
                .expect("begin cmd");
            let upload_copy = vk::BufferCopy::default()
                .src_offset(alloc.offset)
                .dst_offset(0)
                .size(alloc.size);
            ctx.device
                .cmd_copy_buffer(cmd, alloc.buffer, device_buf.buffer, &[upload_copy]);
            cmd_pipeline_buffer_barriers(
                &ctx.device,
                cmd,
                &[BufferBarrierDesc {
                    buffer: device_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COPY,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    offset: 0,
                    size: alloc.size,
                }],
            );
            let readback_copy = vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(0)
                .size(alloc.size);
            ctx.device.cmd_copy_buffer(
                cmd,
                device_buf.buffer,
                readback_buf.buffer,
                &[readback_copy],
            );
            ctx.device.end_command_buffer(cmd).expect("end cmd");
        }

        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let prev_wait = prev_slot_signals[ticket.slot_index];
        let wait_infos: Vec<vk::SemaphoreSubmitInfo<'static>> = if prev_wait > 0 {
            vec![
                ring.wait_submit_info(prev_wait, vk::PipelineStageFlags2::COPY)
                    .expect("wait_submit_info"),
            ]
        } else {
            Vec::new()
        };
        let signal_info = ring
            .signal_submit_info(ticket.signal_value, vk::PipelineStageFlags2::COPY)
            .expect("signal_submit_info");
        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal_info));
        // SAFETY: Valid command buffer, staging buffer, device buffer, and readback buffer.
        unsafe {
            ctx.device
                .queue_submit2(
                    ctx.graphics_queue,
                    std::slice::from_ref(&submit_info),
                    vk::Fence::null(),
                )
                .expect("queue_submit2 staging copy");
        }

        prev_slot_signals[ticket.slot_index] = ticket.signal_value;
        pending_payloads[ticket.slot_index] = Some(payload);
    }

    assert!(saw_wrap, "staging ring must exercise wrap-around reuse");

    let completed = ring.wait_idle(&ctx.device, u64::MAX).expect("wait_idle");
    for (slot_idx, slot_payload) in pending_payloads.iter_mut().enumerate() {
        if let Some(expected) = slot_payload.take() {
            let readback = readback_bufs[slot_idx]
                .read_bytes(&ctx.device, expected.len())
                .expect("read back final in-flight slot bytes");
            assert_eq!(readback, expected);
        }
    }
    let _ = staging.reclaim_up_to(completed);
    assert_eq!(staging.in_flight_bytes(), 0);
    assert_eq!(staging.available_bytes(), 512);

    let next_tl = completed + 1;
    let first = staging.allocate(300, 16, next_tl).expect("allocate 300B");
    assert_eq!(first.offset, 0);
    assert!(
        staging.allocate(250, 16, next_tl).is_err(),
        "unreclaimed in-flight region must block overflowing wrap-around allocation"
    );
    let reclaimed = staging.reclaim_up_to(next_tl);
    assert_eq!(reclaimed, 300);
    assert_eq!(staging.in_flight_bytes(), 0);
    let after_reclaim = staging
        .allocate(250, 16, next_tl + 1)
        .expect("allocation succeeds after reclaim");
    assert_eq!(after_reclaim.offset, 0);

    // SAFETY: All submissions have completed via wait_idle.
    unsafe {
        ctx.device
            .free_command_buffers(harness.command_pool(), &cmd_bufs);
    }
    for buf in &mut readback_bufs {
        buf.destroy(&ctx.device);
    }
    for buf in &mut device_bufs {
        buf.destroy(&ctx.device);
    }
    staging.destroy(&ctx.device);
    ring.destroy(&ctx.device);

    harness.assert_zero_vvl_errors("staging ring copy, wrap-around, and exhaustion");
    let (errors, _warnings) = harness.destroy_device_and_assert_clean();
    assert_eq!(errors, 0);
}

#[test]
fn lavapipe_deferred_retire_queue_releases_gpu_buffers_on_timeline() {
    let cfg = VvlHarnessConfig::new("deferred_retire_lavapipe").with_timeline_semaphore(true);
    let Some(harness) = VvlLavapipeHarness::try_new(cfg) else {
        return;
    };

    let ctx = harness.device_context();
    let mut ring =
        FrameInFlightRing::new(ctx, FrameInFlightConfig::new(2)).expect("create FrameInFlightRing");
    let mut retire_queue: DeferredResourceRetireQueue<GpuBuffer> =
        DeferredResourceRetireQueue::new();

    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(harness.command_pool())
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(2);
    // SAFETY: Valid command pool on active Vulkan logical device.
    let cmd_bufs = unsafe {
        ctx.device
            .allocate_command_buffers(&alloc_info)
            .expect("allocate command buffers")
    };

    let mut destroyed_count = 0_usize;
    let total_frames = 5_u64;
    for frame in 0..total_frames {
        let ticket = ring
            .begin_frame(&ctx.device, u64::MAX)
            .expect("begin_frame");
        destroyed_count += retire_queue.drain_completed_with(ticket.completed_value, |mut buf| {
            buf.destroy(&ctx.device);
        });

        let transient_buf = GpuBuffer::new(
            ctx,
            64,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("create transient GpuBuffer");

        let cmd = cmd_bufs[ticket.slot_index];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: Slot command buffer is idle after begin_frame wait.
        unsafe {
            ctx.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .expect("reset cmd");
            ctx.device
                .begin_command_buffer(cmd, &begin_info)
                .expect("begin cmd");
            ctx.device
                .cmd_fill_buffer(cmd, transient_buf.buffer, 0, 64, (frame as u32) + 1);
            ctx.device.end_command_buffer(cmd).expect("end cmd");
        }

        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let signal_info = ring
            .signal_submit_info(ticket.signal_value, vk::PipelineStageFlags2::CLEAR)
            .expect("signal_submit_info");
        let submit_info = vk::SubmitInfo2::default()
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal_info));
        // SAFETY: transient_buf remains alive in retire_queue until timeline >= ticket.signal_value.
        unsafe {
            ctx.device
                .queue_submit2(
                    ctx.graphics_queue,
                    std::slice::from_ref(&submit_info),
                    vk::Fence::null(),
                )
                .expect("queue_submit2 transient fill");
        }

        retire_queue.push(ticket.signal_value, transient_buf);
    }

    let completed = ring.wait_idle(&ctx.device, u64::MAX).expect("wait_idle");
    destroyed_count += retire_queue.drain_completed_with(completed, |mut buf| {
        buf.destroy(&ctx.device);
    });
    assert_eq!(destroyed_count, total_frames as usize);
    assert!(retire_queue.is_empty());

    // SAFETY: All submissions referencing cmd_bufs have completed.
    unsafe {
        ctx.device
            .free_command_buffers(harness.command_pool(), &cmd_bufs);
    }
    ring.destroy(&ctx.device);

    harness.assert_zero_vvl_errors("deferred GPU resource retirement on timeline");
    let (errors, _warnings) = harness.destroy_device_and_assert_clean();
    assert_eq!(errors, 0);
}

#[test]
fn lavapipe_frame_in_flight_ring_rejects_disabled_timeline_semaphore() {
    let cfg = VvlHarnessConfig::new("frame_ring_no_timeline").with_timeline_semaphore(false);
    let Some(harness) = VvlLavapipeHarness::try_new(cfg) else {
        return;
    };

    let ctx = harness.device_context();
    assert!(!ctx.timeline_semaphore_enabled);
    assert!(FrameInFlightRing::new(ctx, FrameInFlightConfig::default()).is_err());

    let (errors, _warnings) = harness.destroy_device_and_assert_clean();
    assert_eq!(errors, 0);
}
