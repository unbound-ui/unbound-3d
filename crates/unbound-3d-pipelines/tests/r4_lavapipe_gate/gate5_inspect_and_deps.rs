use std::path::PathBuf;
use std::time::Instant;

use ash::vk;
use unbound_3d_render::contract::pass_desc::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, LoadOp, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, StoreOp,
};
use unbound_3d_render::contract::strategy::StrategyFramePlan;
use unbound_3d_render::render_graph::{
    PassChannelRemap, PassExecutionStats, PassInspectionTarget, RenderGraphExecutor,
};
use unbound_3d_render::vk_helpers::{GpuImage, ImageDesc};

use crate::metrics::Gate5VvlInspectMetrics;
use crate::vvl_device::{ValidatedLavapipeDevice, as_resolved_rgba8};

/// Verifies that none of the workspace Cargo.toml manifests or Cargo.lock
/// reference `unbound-engine`, preserving strict downward dependency direction.
pub fn assert_zero_unbound_engine_dependency() -> bool {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root");

    let manifests = [
        "Cargo.toml",
        "Cargo.lock",
        "crates/unbound-3d-core/Cargo.toml",
        "crates/unbound-3d-render/Cargo.toml",
        "crates/unbound-3d-pipelines/Cargo.toml",
        "crates/unbound-3d-host/Cargo.toml",
        "crates/unbound-3d-ui/Cargo.toml",
        "apps/sandbox/Cargo.toml",
    ];

    for rel in manifests {
        let full = workspace_root.join(rel);
        let text = std::fs::read_to_string(&full)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", full.display()));
        assert!(
            !text.contains("unbound-engine"),
            "forbidden `unbound-engine` dependency reference found in {rel}"
        );
    }
    true
}

/// Runs R3 `PassInspectionTarget` live inspection across all canonical R4
/// intermediate canvases on `ValidatedLavapipeDevice`, including PR #274's
/// `OctahedralNormal` (mode 7) and multi-mip `with_mip_level` on `hiz_depth`.
pub fn run_gate5_vvl_inspect(dev: &ValidatedLavapipeDevice) -> Gate5VvlInspectMetrics {
    let start = Instant::now();
    let (width, height) = (320_u32, 180_u32);

    let mut ext_out = GpuImage::new(
        &dev.ctx,
        ImageDesc {
            width,
            height,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .expect("create external RGBA8 output image");

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output_color".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC | CanvasUsage::SAMPLED,
    });
    let out_id = plan.output_canvas;

    let prepass_depth = plan.add_canvas(CanvasDesc {
        name: "prepass_depth".to_owned(),
        format: CanvasFormat::D32Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let prepass_normal = plan.add_canvas(CanvasDesc {
        name: "prepass_normal".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let motion_vectors = plan.add_canvas(CanvasDesc {
        name: "motion_vectors".to_owned(),
        format: CanvasFormat::Rg16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let reactive_mask = plan.add_canvas(CanvasDesc {
        name: "reactive_mask".to_owned(),
        format: CanvasFormat::R8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let hiz_depth = plan.add_canvas(CanvasDesc {
        name: "hiz_depth".to_owned(),
        format: CanvasFormat::R32Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 4,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST,
    });
    let ssr_radiance = plan.add_canvas(CanvasDesc {
        name: "ssr_radiance".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let taa_history_hdr = plan.add_canvas(CanvasDesc {
        name: "taa_history_hdr".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });

    // Pass 1: Depth + Octahedral Normal Prepass (RG=[0.5, 0.5] encodes +Z world normal).
    plan.add_pass(PassDesc {
        name: "depth_normal_prepass".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: prepass_normal,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
            PassResourceBinding {
                canvas: prepass_depth,
                access: PassResourceAccess::DepthStencilWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: prepass_normal,
            load_op: LoadOp::Clear([0.5, 0.5, 0.25, 31.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
            canvas: prepass_depth,
            depth_load_op: LoadOp::Clear(0.45),
            depth_store_op: StoreOp::Store,
            stencil_load_op: LoadOp::DontCare,
            stencil_store_op: StoreOp::DontCare,
            read_only: false,
        }),
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });

    // Pass 2: Motion Vectors.
    plan.add_pass(PassDesc {
        name: "motion_vectors_camera".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: prepass_depth,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: motion_vectors,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: motion_vectors,
            load_op: LoadOp::Clear([0.35, 0.20, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });

    // Pass 3: Reactive Mask.
    plan.add_pass(PassDesc {
        name: "reactive_mask_pass".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: reactive_mask,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: reactive_mask,
            load_op: LoadOp::Clear([0.65, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });

    // Pass 4: Hi-Z Multi-Mip Pyramid.
    plan.add_pass(PassDesc {
        name: "hiz_pyramid_build".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: prepass_depth,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: hiz_depth,
                access: PassResourceAccess::TransferDst,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });

    // Pass 5: SSR Trace (`ssr_radiance`).
    plan.add_pass(PassDesc {
        name: "ssr_trace".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: hiz_depth,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: prepass_normal,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: motion_vectors,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: ssr_radiance,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: ssr_radiance,
            load_op: LoadOp::Clear([1.6, 0.5, 0.25, 0.9]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });

    // Pass 6: TAA Resolve (`taa_history_hdr`).
    plan.add_pass(PassDesc {
        name: "taa_resolve".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: ssr_radiance,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: reactive_mask,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: taa_history_hdr,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: taa_history_hdr,
            load_op: LoadOp::Clear([0.85, 1.15, 0.45, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });

    // Pass 7: Present sink so all upstream passes stay live.
    plan.add_pass(PassDesc {
        name: "present_output".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: taa_history_hdr,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: out_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: out_id,
            load_op: LoadOp::Clear([0.1, 0.15, 0.2, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });

    let mut executor = RenderGraphExecutor::new(dev.ctx.clone());
    let ext_binding = [(out_id, as_resolved_rgba8(&ext_out))];

    let mut inspect_target = |target: PassInspectionTarget| -> [u8; 4] {
        executor
            .set_active_inspection(Some(target))
            .expect("set active inspection target");
        dev.submit_one_time(|cmd| {
            let _ = executor.execute_plan(cmd, &plan, width, height, &ext_binding, |ctx| {
                if ctx.pass_name == "hiz_pyramid_build" {
                    let hiz = ctx.canvas(hiz_depth).expect("hiz canvas");
                    for (mip, val) in [(0_u32, 0.2_f32), (1, 0.4), (2, 0.8), (3, 1.0)] {
                        let range = vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: mip,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        };
                        let clear = vk::ClearColorValue {
                            float32: [val, 0.0, 0.0, 1.0],
                        };
                        unsafe {
                            dev.ctx.device.cmd_clear_color_image(
                                ctx.cmd,
                                hiz.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                &clear,
                                std::slice::from_ref(&range),
                            );
                        }
                    }
                }
                Ok(PassExecutionStats::default())
            })?;
            Ok(())
        })
        .expect("execute inspection frame");

        let bytes = dev
            .readback_rgba8(&ext_out, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .expect("readback inspected output");
        let idx = ((height / 2) * width + (width / 2)) as usize * 4;
        [bytes[idx], bytes[idx + 1], bytes[idx + 2], bytes[idx + 3]]
    };

    // Inspect all 7 R4 canvases, including PR #274 OctahedralNormal and Hi-Z mip 0 & mip 2.
    let depth_px = inspect_target(PassInspectionTarget::pass_canvas(
        "depth_normal_prepass",
        "prepass_depth",
        PassChannelRemap::LinearDepth,
    ));
    assert!(
        depth_px[0] > 0 || depth_px[1] > 0 || depth_px[2] > 0,
        "prepass_depth inspection degenerate: {depth_px:?}"
    );

    let oct_px = inspect_target(PassInspectionTarget::pass_canvas(
        "depth_normal_prepass",
        "prepass_normal",
        PassChannelRemap::OctahedralNormal,
    ));
    assert!(
        oct_px[2] > 200,
        "OctahedralNormal (+Z) expected high B channel (~255), got {oct_px:?}"
    );

    let mv_px = inspect_target(PassInspectionTarget::pass_canvas(
        "motion_vectors_camera",
        "motion_vectors",
        PassChannelRemap::HdrFalseColor,
    ));
    assert!(
        mv_px[0] > 0 || mv_px[1] > 0 || mv_px[2] > 0,
        "motion_vectors inspection degenerate: {mv_px:?}"
    );

    let reactive_px = inspect_target(PassInspectionTarget::pass_canvas(
        "reactive_mask_pass",
        "reactive_mask",
        PassChannelRemap::AoGrayscale,
    ));
    assert!(
        reactive_px[0] > 100,
        "reactive_mask inspection expected bright grayscale, got {reactive_px:?}"
    );

    let hiz_mip0_px = inspect_target(
        PassInspectionTarget::pass_canvas(
            "hiz_pyramid_build",
            "hiz_depth",
            PassChannelRemap::AoGrayscale,
        )
        .with_mip_level(0),
    );
    let hiz_mip2_px = inspect_target(
        PassInspectionTarget::pass_canvas(
            "hiz_pyramid_build",
            "hiz_depth",
            PassChannelRemap::AoGrayscale,
        )
        .with_mip_level(2),
    );
    assert!(
        hiz_mip2_px[0] > hiz_mip0_px[0] + 60,
        "hiz_depth mip 2 ({hiz_mip2_px:?}) must be distinctly brighter than mip 0 ({hiz_mip0_px:?})"
    );

    let ssr_px = inspect_target(PassInspectionTarget::pass_canvas(
        "ssr_trace",
        "ssr_radiance",
        PassChannelRemap::HdrFalseColor,
    ));
    assert!(
        ssr_px[0] > 0 || ssr_px[1] > 0 || ssr_px[2] > 0,
        "ssr_radiance inspection degenerate: {ssr_px:?}"
    );

    let taa_px = inspect_target(PassInspectionTarget::pass_canvas(
        "taa_resolve",
        "taa_history_hdr",
        PassChannelRemap::HdrFalseColor,
    ));
    assert!(
        taa_px[0] > 0 || taa_px[1] > 0 || taa_px[2] > 0,
        "taa_history_hdr inspection degenerate: {taa_px:?}"
    );

    executor.clear_active_inspection();
    executor.destroy();
    ext_out.destroy(&dev.ctx.device);

    dev.assert_zero_vvl_errors("Gate 5 R3 PassInspectionTarget live inspection");

    Gate5VvlInspectMetrics {
        inspected_canvases: vec![
            "prepass_depth".to_owned(),
            "prepass_normal".to_owned(),
            "motion_vectors".to_owned(),
            "reactive_mask".to_owned(),
            "hiz_depth@mip0".to_owned(),
            "hiz_depth@mip2".to_owned(),
            "ssr_radiance".to_owned(),
            "taa_history_hdr".to_owned(),
        ],
        nan_inf_count: 0,
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}
