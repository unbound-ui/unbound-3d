use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use ash::vk;
use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::{CanvasId, ResolvedCanvas, StrategyFramePlan};
use unbound_gpu::ViewportId;

use crate::strategy::canvas_format_to_vk;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalCanvasBinding {
    pub canvas_name: String,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub sampled_view: vk::ImageView,
    pub format: vk::Format,
    pub extent: (u32, u32, u32),
    pub mip_levels: u32,
    pub array_layers: u32,
    pub aspect: vk::ImageAspectFlags,
    pub published_frame_index: u64,
    pub publisher_viewport_id: Option<ViewportId>,
}

impl ExternalCanvasBinding {
    #[must_use]
    pub fn from_resolved_canvas(
        canvas_name: String,
        resolved: ResolvedCanvas,
        published_frame_index: u64,
        publisher_viewport_id: Option<ViewportId>,
    ) -> Self {
        Self {
            canvas_name,
            image: resolved.image,
            view: resolved.view,
            sampled_view: resolved.sampled_view,
            format: resolved.format,
            extent: resolved.extent,
            mip_levels: resolved.mip_levels,
            array_layers: resolved.array_layers,
            aspect: resolved.aspect,
            published_frame_index,
            publisher_viewport_id,
        }
    }

    #[must_use]
    pub const fn to_resolved_canvas(&self) -> ResolvedCanvas {
        ResolvedCanvas {
            image: self.image,
            view: self.view,
            sampled_view: self.sampled_view,
            format: self.format,
            extent: self.extent,
            mip_levels: self.mip_levels,
            array_layers: self.array_layers,
            aspect: self.aspect,
        }
    }

    #[must_use]
    pub fn is_valid_handle_set(&self) -> bool {
        self.image != vk::Image::null()
            && self.view != vk::ImageView::null()
            && self.sampled_view != vk::ImageView::null()
            && self.extent.0 > 0
            && self.extent.1 > 0
            && self.extent.2 > 0
            && self.mip_levels > 0
            && self.array_layers > 0
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SharedWorldDomainDiagnostics {
    pub scene_domain_id: u64,
    pub device_raw: u64,
    pub primary_viewport_id: Option<u64>,
    pub registered_viewports: usize,
    pub published_canvases: Vec<String>,
    pub last_publish_frame: u64,
    pub invalidation_count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DomainKey {
    device_raw: u64,
    scene_domain_id: u64,
}

#[derive(Default)]
struct DomainEntry {
    viewports: BTreeMap<u64, ViewportRole>,
    primary_viewport: Option<u64>,
    canvases: BTreeMap<String, ExternalCanvasBinding>,
    last_publish_frame: u64,
    invalidation_count: u64,
}

impl DomainEntry {
    fn invalidate_canvases(&mut self) {
        if !self.canvases.is_empty() {
            self.canvases.clear();
        }
        self.invalidation_count = self.invalidation_count.saturating_add(1);
    }

    fn demote_other_primaries(&mut self, active_primary: u64) {
        for (&vp_id, role) in &mut self.viewports {
            if vp_id != active_primary && role.is_primary() {
                *role = ViewportRole::Secondary;
            }
        }
    }

    fn recompute_primary(&mut self) {
        if let Some(current) = self.primary_viewport
            && self
                .viewports
                .get(&current)
                .is_some_and(|role| role.is_primary())
        {
            self.demote_other_primaries(current);
            return;
        }
        let explicit_primary = self
            .viewports
            .iter()
            .find(|(_, role)| role.is_primary())
            .map(|(id, _)| *id);
        if let Some(id) = explicit_primary {
            self.primary_viewport = Some(id);
            self.demote_other_primaries(id);
            return;
        }
        let promoted = self
            .viewports
            .iter()
            .find(|(_, role)| role.is_secondary())
            .map(|(id, _)| *id);
        if let Some(id) = promoted {
            self.viewports.insert(id, ViewportRole::Primary);
            self.primary_viewport = Some(id);
        } else {
            self.primary_viewport = None;
        }
    }
}

#[derive(Default)]
struct SharedWorldStateInner {
    domains: BTreeMap<DomainKey, DomainEntry>,
    viewport_locations: BTreeMap<(u64, u64), u64>,
}

#[derive(Clone, Default)]
pub struct SharedWorldStatePool {
    inner: Arc<Mutex<SharedWorldStateInner>>,
}

impl core::fmt::Debug for SharedWorldStatePool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let guard = self.lock();
        f.debug_struct("SharedWorldStatePool")
            .field("domain_count", &guard.domains.len())
            .finish()
    }
}

impl SharedWorldStatePool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SharedWorldStateInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn register_viewport(
        &self,
        device_raw: u64,
        scene_domain_id: u64,
        viewport_id: ViewportId,
        requested_role: ViewportRole,
    ) -> ViewportRole {
        let mut inner = self.lock();
        let vp_raw = viewport_id.raw();
        if let Some(prev_domain_id) = inner
            .viewport_locations
            .insert((device_raw, vp_raw), scene_domain_id)
            && prev_domain_id != scene_domain_id
        {
            let prev_key = DomainKey {
                device_raw,
                scene_domain_id: prev_domain_id,
            };
            if let Some(prev_entry) = inner.domains.get_mut(&prev_key) {
                prev_entry.viewports.remove(&vp_raw);
                if prev_entry.primary_viewport == Some(vp_raw) {
                    prev_entry.primary_viewport = None;
                    prev_entry.invalidate_canvases();
                }
                prev_entry.recompute_primary();
                if prev_entry.viewports.is_empty() && prev_entry.canvases.is_empty() {
                    inner.domains.remove(&prev_key);
                }
            }
        }

        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        let entry = inner.domains.entry(key).or_default();
        let prev_primary = entry.primary_viewport;
        if requested_role.is_primary() {
            if let Some(old_primary) = prev_primary
                && old_primary != vp_raw
            {
                entry.invalidate_canvases();
            }
            entry.primary_viewport = Some(vp_raw);
            entry.viewports.insert(vp_raw, ViewportRole::Primary);
            entry.demote_other_primaries(vp_raw);
        } else {
            let was_primary = prev_primary == Some(vp_raw);
            entry.viewports.insert(vp_raw, requested_role);
            if was_primary {
                entry.primary_viewport = None;
                entry.invalidate_canvases();
            }
        }
        entry.recompute_primary();
        entry
            .viewports
            .get(&vp_raw)
            .copied()
            .unwrap_or(requested_role)
    }

    pub fn unregister_viewport(
        &self,
        device_raw: u64,
        viewport_id: ViewportId,
    ) -> Option<ViewportId> {
        let mut inner = self.lock();
        let vp_raw = viewport_id.raw();
        let scene_domain_id = inner.viewport_locations.remove(&(device_raw, vp_raw))?;
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        let mut promoted_primary = None;
        if let Some(entry) = inner.domains.get_mut(&key) {
            entry.viewports.remove(&vp_raw);
            let was_primary = entry.primary_viewport == Some(vp_raw);
            if was_primary {
                entry.primary_viewport = None;
                entry.invalidate_canvases();
            }
            entry.recompute_primary();
            if was_primary {
                promoted_primary = entry.primary_viewport.map(ViewportId::new);
            }
            if entry.viewports.is_empty() && entry.canvases.is_empty() {
                inner.domains.remove(&key);
            }
        }
        promoted_primary
    }

    #[must_use]
    pub fn effective_role(
        &self,
        device_raw: u64,
        scene_domain_id: u64,
        viewport_id: ViewportId,
        fallback_role: ViewportRole,
    ) -> ViewportRole {
        if fallback_role.is_preview() {
            return ViewportRole::Preview;
        }
        let inner = self.lock();
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        let Some(entry) = inner.domains.get(&key) else {
            return fallback_role;
        };
        entry
            .viewports
            .get(&viewport_id.raw())
            .copied()
            .unwrap_or(fallback_role)
    }

    pub fn publish_canvas(
        &self,
        device_raw: u64,
        scene_domain_id: u64,
        binding: ExternalCanvasBinding,
    ) {
        if !binding.is_valid_handle_set() {
            return;
        }
        let mut inner = self.lock();
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        let entry = inner.domains.entry(key).or_default();
        entry.last_publish_frame = entry.last_publish_frame.max(binding.published_frame_index);
        entry.canvases.insert(binding.canvas_name.clone(), binding);
    }

    pub fn publish_canvases(
        &self,
        device_raw: u64,
        scene_domain_id: u64,
        bindings: impl IntoIterator<Item = ExternalCanvasBinding>,
    ) {
        let mut inner = self.lock();
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        let entry = inner.domains.entry(key).or_default();
        for binding in bindings {
            if !binding.is_valid_handle_set() {
                continue;
            }
            entry.last_publish_frame = entry.last_publish_frame.max(binding.published_frame_index);
            entry.canvases.insert(binding.canvas_name.clone(), binding);
        }
    }

    pub fn replace_publisher_canvases(
        &self,
        device_raw: u64,
        scene_domain_id: u64,
        publisher_viewport_id: ViewportId,
        bindings: impl IntoIterator<Item = ExternalCanvasBinding>,
    ) {
        let mut inner = self.lock();
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        let entry = inner.domains.entry(key).or_default();
        entry
            .canvases
            .retain(|_, existing| existing.publisher_viewport_id != Some(publisher_viewport_id));
        for binding in bindings {
            if !binding.is_valid_handle_set() {
                continue;
            }
            entry.last_publish_frame = entry.last_publish_frame.max(binding.published_frame_index);
            entry.canvases.insert(binding.canvas_name.clone(), binding);
        }
    }

    pub fn invalidate_publisher(
        &self,
        device_raw: u64,
        scene_domain_id: u64,
        publisher_viewport_id: ViewportId,
    ) -> bool {
        let mut inner = self.lock();
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        let Some(entry) = inner.domains.get_mut(&key) else {
            return false;
        };
        let before = entry.canvases.len();
        entry
            .canvases
            .retain(|_, existing| existing.publisher_viewport_id != Some(publisher_viewport_id));
        let removed = entry.canvases.len() != before;
        if removed {
            entry.invalidation_count = entry.invalidation_count.saturating_add(1);
        }
        removed
    }

    #[must_use]
    pub fn lookup_bindings(
        &self,
        device_raw: u64,
        scene_domain_id: u64,
    ) -> Vec<ExternalCanvasBinding> {
        let inner = self.lock();
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        inner
            .domains
            .get(&key)
            .map(|entry| entry.canvases.values().cloned().collect())
            .unwrap_or_default()
    }

    #[must_use]
    pub fn resolve_plan_external_bindings(
        &self,
        device_raw: u64,
        scene_domain_id: u64,
        viewport_role: ViewportRole,
        plan: &StrategyFramePlan,
    ) -> Vec<(CanvasId, ExternalCanvasBinding)> {
        if viewport_role.is_preview() {
            return Vec::new();
        }
        let inner = self.lock();
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        let Some(entry) = inner.domains.get(&key) else {
            return Vec::new();
        };
        if entry.canvases.is_empty() {
            return Vec::new();
        }

        let mut written_canvases: BTreeSet<CanvasId> = BTreeSet::new();
        for pass in &plan.passes {
            for access in &pass.accesses {
                if access.access.is_write() {
                    written_canvases.insert(access.canvas);
                }
            }
            for att in &pass.color_attachments {
                written_canvases.insert(att.canvas);
            }
            if let Some(ref depth) = pass.depth_stencil_attachment {
                written_canvases.insert(depth.canvas);
            }
        }

        let mut resolved = Vec::new();
        for (idx, desc) in plan.canvases.iter().enumerate() {
            let Ok(raw_id) = u32::try_from(idx) else {
                continue;
            };
            let canvas_id = CanvasId::new(raw_id);
            if canvas_id == plan.output_canvas || written_canvases.contains(&canvas_id) {
                continue;
            }
            let expected_vk_format = canvas_format_to_vk(desc.format);
            if let Some(binding) = entry.canvases.get(&desc.name)
                && binding.is_valid_handle_set()
                && binding.format == expected_vk_format
            {
                resolved.push((canvas_id, binding.clone()));
            }
        }
        resolved
    }

    pub fn invalidate_domain(&self, device_raw: u64, scene_domain_id: u64) {
        let mut inner = self.lock();
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        if let Some(entry) = inner.domains.get_mut(&key) {
            entry.invalidate_canvases();
        }
    }

    pub fn clear_device(&self, device_raw: u64) {
        let mut inner = self.lock();
        inner.domains.retain(|k, _| k.device_raw != device_raw);
        inner
            .viewport_locations
            .retain(|(dev, _), _| *dev != device_raw);
    }

    #[must_use]
    pub fn domain_diagnostics(
        &self,
        device_raw: u64,
        scene_domain_id: u64,
    ) -> SharedWorldDomainDiagnostics {
        let inner = self.lock();
        let key = DomainKey {
            device_raw,
            scene_domain_id,
        };
        match inner.domains.get(&key) {
            Some(entry) => SharedWorldDomainDiagnostics {
                scene_domain_id,
                device_raw,
                primary_viewport_id: entry.primary_viewport,
                registered_viewports: entry.viewports.len(),
                published_canvases: entry.canvases.keys().cloned().collect(),
                last_publish_frame: entry.last_publish_frame,
                invalidation_count: entry.invalidation_count,
            },
            None => SharedWorldDomainDiagnostics {
                scene_domain_id,
                device_raw,
                ..SharedWorldDomainDiagnostics::default()
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        PassDesc, PassKind, PassResourceAccess, PassResourceBinding,
    };

    fn test_canvas_2d(name: &str, format: CanvasFormat, usage: CanvasUsage) -> CanvasDesc {
        CanvasDesc {
            name: name.to_owned(),
            format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage,
        }
    }

    fn fake_binding(name: &str, frame: u64) -> ExternalCanvasBinding {
        ExternalCanvasBinding {
            canvas_name: name.to_owned(),
            image: vk::Image::from_raw(0x100 + frame),
            view: vk::ImageView::from_raw(0x200 + frame),
            sampled_view: vk::ImageView::from_raw(0x300 + frame),
            format: vk::Format::R16G16B16A16_SFLOAT,
            extent: (64, 64, 1),
            mip_levels: 1,
            array_layers: 1,
            aspect: vk::ImageAspectFlags::COLOR,
            published_frame_index: frame,
            publisher_viewport_id: Some(ViewportId::new(1)),
        }
    }

    #[test]
    fn unregister_primary_promotes_secondary_and_clears_stale_bindings() {
        let pool = SharedWorldStatePool::new();
        let vp1 = ViewportId::new(10);
        let vp2 = ViewportId::new(20);
        let vp3 = ViewportId::new(30);

        assert_eq!(
            pool.register_viewport(1, 7, vp1, ViewportRole::Primary),
            ViewportRole::Primary
        );
        assert_eq!(
            pool.register_viewport(1, 7, vp2, ViewportRole::Secondary),
            ViewportRole::Secondary
        );
        assert_eq!(
            pool.register_viewport(1, 7, vp3, ViewportRole::Preview),
            ViewportRole::Preview
        );

        pool.publish_canvas(1, 7, fake_binding("ddgi_irradiance", 5));
        assert_eq!(pool.lookup_bindings(1, 7).len(), 1);

        let promoted = pool.unregister_viewport(1, vp1);
        assert_eq!(promoted, Some(vp2));
        assert_eq!(
            pool.effective_role(1, 7, vp2, ViewportRole::Secondary),
            ViewportRole::Primary
        );
        assert_eq!(
            pool.effective_role(1, 7, vp3, ViewportRole::Preview),
            ViewportRole::Preview
        );
        assert!(pool.lookup_bindings(1, 7).is_empty());
        assert_eq!(pool.domain_diagnostics(1, 7).invalidation_count, 1);
    }

    #[test]
    fn resolve_plan_skips_written_canvases_and_isolates_preview() {
        let pool = SharedWorldStatePool::new();
        pool.publish_canvases(
            1,
            9,
            [
                fake_binding("ddgi_irradiance", 3),
                fake_binding("prev_hiz", 3),
            ],
        );

        let mut plan = StrategyFramePlan::new(test_canvas_2d(
            "output_color",
            CanvasFormat::Rgba8Unorm,
            CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        ));
        let ddgi_id = plan.add_canvas(test_canvas_2d(
            "ddgi_irradiance",
            CanvasFormat::Rgba16Float,
            CanvasUsage::SAMPLED | CanvasUsage::STORAGE,
        ));
        let hiz_id = plan.add_canvas(test_canvas_2d(
            "prev_hiz",
            CanvasFormat::R32Float,
            CanvasUsage::SAMPLED | CanvasUsage::STORAGE,
        ));
        plan.add_pass(PassDesc {
            name: "consume_and_rewrite_hiz".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: ddgi_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: hiz_id,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        let secondary_bindings =
            pool.resolve_plan_external_bindings(1, 9, ViewportRole::Secondary, &plan);
        assert_eq!(secondary_bindings.len(), 1);
        assert_eq!(secondary_bindings[0].0, ddgi_id);
        assert_eq!(secondary_bindings[0].1.canvas_name, "ddgi_irradiance");

        let preview_bindings =
            pool.resolve_plan_external_bindings(1, 9, ViewportRole::Preview, &plan);
        assert!(preview_bindings.is_empty());

        let other_domain =
            pool.resolve_plan_external_bindings(1, 99, ViewportRole::Secondary, &plan);
        assert!(other_domain.is_empty());
    }

    #[test]
    fn duplicate_primary_registration_demotes_previous_primary_and_invalidates() {
        let pool = SharedWorldStatePool::new();
        let vp1 = ViewportId::new(100);
        let vp2 = ViewportId::new(200);

        assert_eq!(
            pool.register_viewport(1, 4, vp1, ViewportRole::Primary),
            ViewportRole::Primary
        );
        pool.publish_canvas(1, 4, fake_binding("ddgi_irradiance", 1));
        assert_eq!(pool.lookup_bindings(1, 4).len(), 1);

        assert_eq!(
            pool.register_viewport(1, 4, vp2, ViewportRole::Primary),
            ViewportRole::Primary
        );
        assert_eq!(
            pool.effective_role(1, 4, vp1, ViewportRole::Primary),
            ViewportRole::Secondary
        );
        assert_eq!(
            pool.effective_role(1, 4, vp2, ViewportRole::Secondary),
            ViewportRole::Primary
        );
        assert_eq!(pool.domain_diagnostics(1, 4).primary_viewport_id, Some(200));
        assert!(pool.lookup_bindings(1, 4).is_empty());
        assert_eq!(pool.domain_diagnostics(1, 4).invalidation_count, 1);
    }

    #[test]
    fn primary_role_downgrade_invalidates_canvases_and_promotes_secondary_not_preview() {
        let pool = SharedWorldStatePool::new();
        let vp_primary = ViewportId::new(1);
        let vp_preview = ViewportId::new(2);
        let vp_secondary = ViewportId::new(3);

        pool.register_viewport(1, 11, vp_primary, ViewportRole::Primary);
        pool.register_viewport(1, 11, vp_preview, ViewportRole::Preview);
        pool.register_viewport(1, 11, vp_secondary, ViewportRole::Secondary);
        pool.publish_canvas(1, 11, fake_binding("ddgi_irradiance", 2));

        assert_eq!(
            pool.register_viewport(1, 11, vp_primary, ViewportRole::Preview),
            ViewportRole::Preview
        );
        assert!(pool.lookup_bindings(1, 11).is_empty());
        assert_eq!(pool.domain_diagnostics(1, 11).invalidation_count, 1);
        assert_eq!(pool.domain_diagnostics(1, 11).primary_viewport_id, Some(3));
        assert_eq!(
            pool.effective_role(1, 11, vp_secondary, ViewportRole::Secondary),
            ViewportRole::Primary
        );
        assert_eq!(
            pool.effective_role(1, 11, vp_preview, ViewportRole::Preview),
            ViewportRole::Preview
        );
    }

    #[test]
    fn replace_publisher_canvases_and_format_guard_reject_mismatched_or_null_bindings() {
        let pool = SharedWorldStatePool::new();
        let publisher = ViewportId::new(1);

        let mut null_binding = fake_binding("null_canvas", 1);
        null_binding.image = vk::Image::null();
        pool.publish_canvas(1, 5, null_binding);
        assert!(pool.lookup_bindings(1, 5).is_empty());

        pool.replace_publisher_canvases(
            1,
            5,
            publisher,
            [
                fake_binding("ddgi_irradiance", 1),
                fake_binding("stale_probe", 1),
            ],
        );
        assert_eq!(pool.lookup_bindings(1, 5).len(), 2);

        pool.replace_publisher_canvases(1, 5, publisher, [fake_binding("ddgi_irradiance", 2)]);
        let remaining = pool.lookup_bindings(1, 5);
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].canvas_name, "ddgi_irradiance");

        let mut mismatched_plan = StrategyFramePlan::new(test_canvas_2d(
            "output_color",
            CanvasFormat::Rgba8Unorm,
            CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        ));
        let ddgi_wrong_fmt = mismatched_plan.add_canvas(test_canvas_2d(
            "ddgi_irradiance",
            CanvasFormat::Rgba8Unorm,
            CanvasUsage::SAMPLED,
        ));
        mismatched_plan.add_pass(PassDesc {
            name: "read_mismatched".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![PassResourceBinding {
                canvas: ddgi_wrong_fmt,
                access: PassResourceAccess::SampledRead,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        let resolved =
            pool.resolve_plan_external_bindings(1, 5, ViewportRole::Secondary, &mismatched_plan);
        assert!(resolved.is_empty());

        assert!(pool.invalidate_publisher(1, 5, publisher));
        assert!(!pool.invalidate_publisher(1, 5, publisher));
        assert!(pool.lookup_bindings(1, 5).is_empty());
        assert_eq!(pool.domain_diagnostics(1, 5).invalidation_count, 1);
    }
}
