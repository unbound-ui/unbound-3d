pub mod shared_assets;
pub mod shared_world_state;
pub mod strategy;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ash::vk;
pub use shared_assets::{SharedAssetDiagnostics, SharedHostAssetPool};
pub use shared_world_state::{
    ExternalCanvasBinding, SharedWorldDomainDiagnostics, SharedWorldStatePool,
};
use strategy::{
    CustomStrategyRunner, ViewportTransientCanvases, build_strategy_diagnostics,
    enumerate_plan_inspectable_passes, extract_output_clear_color_srgb,
    validate_strategy_output_contract,
};
pub use strategy::{DEFAULT_PBR_STRATEGY_NAME, DefaultPbrStrategy, StrategyExecutionRouting};
pub use unbound_3d_core::{BoundsMode, Mat3x4, SkinVertex};
use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, DebugShadingMode, EnvironmentSource,
    FrameVertexUpdate, FrontFace, LightingConfig, MeshData, OrbitCamera, RenderQualityTier, UpAxis,
};
pub use unbound_3d_pipelines::PbrExecutionBackend;
use unbound_3d_pipelines::{PbrRenderer, RenderPassInput};
pub use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::math::camera_view_and_proj;
pub use unbound_3d_render::render_graph::{
    InspectablePassEntry, PassChannelRemap, PassInspectionTarget,
};
pub use unbound_3d_render::shader_toolchain::{
    ShaderDependencyGraph, ShaderEntryReloadStatus, ShaderHotReloadStatus, ShaderReloadErrorSummary,
};
pub use unbound_3d_render::{
    AsyncComputeDiagnostics, BindlessBufferHandle, BindlessResourcePool, BindlessSamplerHandle,
    BindlessTextureHandle, CapturedCanvas, CapturedCanvasSummary, CullingDiagnostics,
    FrameGeneration, MaterialHandle, MeshId, OutputColorContract, PassCaptureTarget,
    PipelineCacheLoadOutcome, RenderDiagnosticsSnapshot, RenderLayerMask, RenderPassDiagnostics,
    RenderPassStatus, RenderResourceDiagnostics, RenderResult, RenderStrategy, SceneInstance,
    ShaderDiagnostic, ShaderHotReloader, ShaderModuleDesc, ShaderReloadEvent, ShaderReloadPolicy,
    ShaderStage, ShaderToolchainError, ShaderWatchSpec, SlangOptimizationLevel, SlangcToolchain,
    StrategyFrameInput, StrategyFramePlan,
};
use unbound_3d_render::{
    CanvasFormat, DeviceContext, HistoryResetReason, RenderError, TextureRgba8,
};
use unbound_app::ViewportPassFactory;
use unbound_gpu::{
    CustomViewportPass, GpuError, RenderTargetMode, ViewportColorSpace, ViewportDeviceContext,
    ViewportId, ViewportPassContext, ViewportPrePassContext, ViewportRenderPassDesc,
};
use unbound_ui::desktop::ViewportPassRegistrar;

pub type Scene3DHandle = Viewport3DHostController;

#[derive(Debug, Clone)]
pub struct PassCaptureSnapshot {
    pub request_id: u64,
    pub frame_index: u64,
    pub canvas: CapturedCanvas,
    pub summary: CapturedCanvasSummary,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostDiagnosticsSnapshot {
    pub attach_count: u64,
    pub detach_count: u64,
    pub rendered_frames: u64,
    pub last_vram_bytes: u64,
    pub last_shadow_resolution: u32,
    pub last_hdr_extent: Option<(u32, u32)>,
    pub shared_vram_bytes: u64,
    pub strategy_swap_count: u64,
}

pub const MIN_HOST_RENDER_SCALE: f32 = 0.25;

pub const MAX_HOST_RENDER_SCALE: f32 = 2.0;

pub const MIN_HOST_DPI_SCALE: f32 = 0.125;

pub const MAX_HOST_DPI_SCALE: f32 = 64.0;

pub const MAX_HOST_VIEWPORT_DIMENSION: u32 = 16_384;

const MAX_GROUND_ELEVATION: f32 = 1_000_000.0;
const MIN_CAMERA_NEAR: f32 = 1e-6;
const MAX_CAMERA_NEAR: f32 = 1_000_000.0;
const MAX_CAMERA_FAR: f32 = 1_000_000_000.0;
const MIN_CAMERA_FOV_RAD: f32 = 0.017_453_292;
const MAX_CAMERA_FOV_RAD: f32 = 3.054_326_2;
const MIN_ORTHO_HALF_HEIGHT: f32 = 1e-5;
const MAX_ORTHO_HALF_HEIGHT: f32 = 1_000_000.0;

#[inline]
fn normalize_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[must_use]
pub fn sanitize_dpi_scale(dpi_scale: f32) -> f32 {
    if dpi_scale.is_finite() && dpi_scale > 0.0 {
        dpi_scale.clamp(MIN_HOST_DPI_SCALE, MAX_HOST_DPI_SCALE)
    } else {
        1.0
    }
}

#[must_use]
pub fn sanitize_render_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale.clamp(MIN_HOST_RENDER_SCALE, MAX_HOST_RENDER_SCALE)
    } else {
        1.0
    }
}

#[must_use]
pub fn compute_physical_viewport_extent(
    logical_size: (f32, f32),
    dpi_scale: f32,
    render_scale: f32,
) -> Option<(u32, u32)> {
    let (logical_w, logical_h) = logical_size;
    if !logical_w.is_finite() || !logical_h.is_finite() || logical_w <= 0.0 || logical_h <= 0.0 {
        return None;
    }
    let factor =
        f64::from(sanitize_dpi_scale(dpi_scale)) * f64::from(sanitize_render_scale(render_scale));
    let raw_w = (f64::from(logical_w) * factor).round();
    let raw_h = (f64::from(logical_h) * factor).round();
    if !raw_w.is_finite() || !raw_h.is_finite() {
        return None;
    }
    let max_dim = f64::from(MAX_HOST_VIEWPORT_DIMENSION);
    let w = raw_w.clamp(1.0, max_dim) as u32;
    let h = raw_h.clamp(1.0, max_dim) as u32;
    Some((w, h))
}

fn sanitize_render_scale_override(scale: Option<f32>) -> Option<f32> {
    scale
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.clamp(MIN_HOST_RENDER_SCALE, MAX_HOST_RENDER_SCALE))
}

fn sanitize_msaa_samples(samples: Option<u32>) -> Option<u32> {
    match samples {
        None | Some(0) => None,
        Some(1..=3) => Some(1),
        Some(_) => Some(4),
    }
}

fn sanitize_clear_color(color: [f32; 4]) -> [f32; 4] {
    [
        if color[0].is_finite() {
            normalize_zero(color[0].clamp(0.0, 1.0))
        } else {
            0.0
        },
        if color[1].is_finite() {
            normalize_zero(color[1].clamp(0.0, 1.0))
        } else {
            0.0
        },
        if color[2].is_finite() {
            normalize_zero(color[2].clamp(0.0, 1.0))
        } else {
            0.0
        },
        if color[3].is_finite() {
            normalize_zero(color[3].clamp(0.0, 1.0))
        } else {
            1.0
        },
    ]
}

fn sanitize_ground_elevation(elevation: f32) -> f32 {
    if elevation.is_finite() {
        normalize_zero(elevation.clamp(-MAX_GROUND_ELEVATION, MAX_GROUND_ELEVATION))
    } else {
        0.0
    }
}

fn sanitize_lighting_config(lighting: LightingConfig) -> LightingConfig {
    let defaults = LightingConfig::default();
    let dir_len_sq = f64::from(lighting.key_light_direction[0]).powi(2)
        + f64::from(lighting.key_light_direction[1]).powi(2)
        + f64::from(lighting.key_light_direction[2]).powi(2);
    let key_light_direction = if lighting.key_light_direction.iter().all(|v| v.is_finite())
        && dir_len_sq.is_finite()
        && dir_len_sq > 1e-12
    {
        lighting.key_light_direction.map(normalize_zero)
    } else {
        defaults.key_light_direction
    };
    let key_light_color = [
        if lighting.key_light_color[0].is_finite() {
            normalize_zero(lighting.key_light_color[0].clamp(0.0, 1.0))
        } else {
            defaults.key_light_color[0]
        },
        if lighting.key_light_color[1].is_finite() {
            normalize_zero(lighting.key_light_color[1].clamp(0.0, 1.0))
        } else {
            defaults.key_light_color[1]
        },
        if lighting.key_light_color[2].is_finite() {
            normalize_zero(lighting.key_light_color[2].clamp(0.0, 1.0))
        } else {
            defaults.key_light_color[2]
        },
    ];
    let key_light_intensity = if lighting.key_light_intensity.is_finite() {
        normalize_zero(lighting.key_light_intensity.clamp(0.0, 100.0))
    } else {
        defaults.key_light_intensity
    };
    let exposure = if lighting.exposure.is_finite() && lighting.exposure > 0.0 {
        lighting.exposure.clamp(0.05, 16.0)
    } else {
        defaults.exposure
    };
    let sanitize_rot = |rad: f32| {
        if rad.is_finite() {
            normalize_zero(rad.rem_euclid(core::f32::consts::TAU))
        } else {
            0.0
        }
    };
    let sanitize_env_intensity = |intensity: f32| {
        if intensity.is_finite() {
            normalize_zero(intensity.clamp(0.0, 20.0))
        } else {
            1.0
        }
    };
    let environment = match lighting.environment {
        EnvironmentSource::ProceduralStudio {
            intensity,
            rotation_rad,
        } => EnvironmentSource::ProceduralStudio {
            intensity: sanitize_env_intensity(intensity),
            rotation_rad: sanitize_rot(rotation_rad),
        },
        EnvironmentSource::ExternalCubemap {
            cubemap_id,
            intensity,
            rotation_rad,
        } => EnvironmentSource::ExternalCubemap {
            cubemap_id,
            intensity: sanitize_env_intensity(intensity),
            rotation_rad: sanitize_rot(rotation_rad),
        },
    };
    LightingConfig {
        key_light_direction,
        key_light_color,
        key_light_intensity,
        environment,
        exposure,
    }
}

fn sanitize_camera_state(camera: CameraState) -> CameraState {
    let defaults = CameraState::default();
    let target = if camera.target.iter().all(|v| v.is_finite()) {
        camera.target.map(normalize_zero)
    } else {
        defaults.target
    };
    let mut position = if camera.position.iter().all(|v| v.is_finite()) {
        camera.position.map(normalize_zero)
    } else {
        defaults.position
    };
    let dx = f64::from(target[0]) - f64::from(position[0]);
    let dy = f64::from(target[1]) - f64::from(position[1]);
    let dz = f64::from(target[2]) - f64::from(position[2]);
    let dist_sq = dx * dx + dy * dy + dz * dz;
    if !dist_sq.is_finite() || dist_sq <= 1e-12 {
        position = [
            normalize_zero(target[0]),
            normalize_zero(target[1]),
            normalize_zero(target[2] + 4.0),
        ];
    }
    let up_len_sq = f64::from(camera.up[0]).powi(2)
        + f64::from(camera.up[1]).powi(2)
        + f64::from(camera.up[2]).powi(2);
    let up =
        if camera.up.iter().all(|v| v.is_finite()) && up_len_sq.is_finite() && up_len_sq > 1e-12 {
            camera.up.map(normalize_zero)
        } else {
            defaults.up
        };
    let near = if camera.near.is_finite() && camera.near > 0.0 {
        camera.near.clamp(MIN_CAMERA_NEAR, MAX_CAMERA_NEAR)
    } else {
        defaults.near
    };
    let far = if camera.far.is_finite() && camera.far > near {
        camera.far.clamp(near + MIN_CAMERA_NEAR, MAX_CAMERA_FAR)
    } else {
        (near * 1000.0).max(near + 1.0).min(MAX_CAMERA_FAR)
    };
    let projection = match camera.projection {
        CameraProjection::Perspective { fov_y_rad } => {
            let safe_fov = if fov_y_rad.is_finite() && fov_y_rad > 0.0 {
                fov_y_rad.clamp(MIN_CAMERA_FOV_RAD, MAX_CAMERA_FOV_RAD)
            } else {
                core::f32::consts::FRAC_PI_4
            };
            CameraProjection::Perspective {
                fov_y_rad: safe_fov,
            }
        }
        CameraProjection::Orthographic { half_height } => {
            let safe_half = if half_height.is_finite() && half_height > 0.0 {
                half_height.clamp(MIN_ORTHO_HALF_HEIGHT, MAX_ORTHO_HALF_HEIGHT)
            } else {
                2.0
            };
            CameraProjection::Orthographic {
                half_height: safe_half,
            }
        }
    };
    CameraState {
        position,
        target,
        up,
        near,
        far,
        projection,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HostSceneSnapshot {
    pub mesh_revision: u64,
    pub vertex_revision: u64,
    pub pool_mesh_count: usize,
    pub instance_count: usize,
    pub instances_revision: u64,
    pub skin_matrix_count: usize,
    pub skin_matrices_revision: u64,
    pub texture_ids: Vec<u32>,
    pub lighting: LightingConfig,
    pub quality_tier: RenderQualityTier,
    pub shadows_enabled: bool,
    pub debug_mode: DebugShadingMode,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub matcap_texture_id: Option<u32>,
    pub show_ground_grid: bool,
    pub show_aabb_bounds: bool,
    pub up_axis: UpAxis,
    pub ground_elevation: f32,
    pub clear_color: [f32; 4],
    pub camera_override: Option<CameraState>,
    pub render_scale_override: Option<f32>,
    pub requested_msaa_override: Option<u32>,
    pub wireframe_color: [f32; 4],
    pub wireframe_opacity: f32,
    pub roughness_override: Option<f32>,
    pub metallic_override: Option<f32>,
    pub active_strategy_name: String,
    pub strategy_revision: u64,
    pub material_count: usize,
    pub debug_layer_visibility_mask: RenderLayerMask,
    pub active_pass_inspection: Option<PassInspectionTarget>,
}

pub(crate) struct HostSceneState {
    mesh: Option<MeshData>,
    mesh_revision: u64,
    latest_vertex_update: Option<Arc<FrameVertexUpdate>>,
    vertex_revision: u64,
    instances: Arc<Vec<SceneInstance>>,
    instances_revision: u64,
    lighting: LightingConfig,
    quality_tier: RenderQualityTier,
    shadows_enabled: bool,
    debug_mode: DebugShadingMode,
    cull_mode: CullMode,
    front_face: FrontFace,
    matcap_texture_id: Option<u32>,
    show_ground_grid: bool,
    show_aabb_bounds: bool,
    up_axis: UpAxis,
    ground_elevation: f32,
    clear_color: [f32; 4],
    camera_override: Option<CameraState>,
    render_scale_override: Option<f32>,
    requested_msaa_override: Option<u32>,
    wireframe_color: [f32; 4],
    wireframe_opacity: f32,
    roughness_override: Option<f32>,
    metallic_override: Option<f32>,
    debug_layer_visibility_mask: RenderLayerMask,
    active_pass_inspection: Option<PassInspectionTarget>,
    last_viewport_extent: Option<(u32, u32)>,
    next_capture_request_id: u64,
    pending_capture_requests: Vec<(u64, PassCaptureTarget)>,
    completed_captures: Vec<PassCaptureSnapshot>,
    last_captured_snapshot: Option<PassCaptureSnapshot>,
    shader_reloader: Option<ShaderHotReloader>,
    hot_reloaded_shaders: BTreeMap<String, ShaderModuleDesc>,
    last_shader_reload_status: ShaderHotReloadStatus,
    strategy: Box<dyn RenderStrategy>,
    is_default_pbr_strategy: bool,
    strategy_revision: u64,
    last_strategy_plan: Option<StrategyFramePlan>,
    viewport_role: ViewportRole,
    scene_domain_id: u64,
    routing_revision: u64,
    scene_reset_revision: u64,
    pub(crate) pipeline_cache_path: Option<PathBuf>,
    pub(crate) pbr_execution_backend: PbrExecutionBackend,
    pub(crate) last_async_compute_diagnostics: Option<AsyncComputeDiagnostics>,
    pub(crate) last_pipeline_cache_load_outcome: Option<PipelineCacheLoadOutcome>,
    diagnostics: HostDiagnosticsSnapshot,
    last_render_diagnostics: RenderDiagnosticsSnapshot,
    last_error: Option<String>,
}

fn empty_shader_reload_status() -> ShaderHotReloadStatus {
    ShaderHotReloadStatus {
        watched_count: 0,
        pending_compilations: 0,
        total_reloads_succeeded: 0,
        total_reloads_failed: 0,
        last_compile_duration_ms: None,
        last_error: None,
        entries: Vec::new(),
    }
}

fn filter_instances_by_layer_mask(
    instances: &[SceneInstance],
    mask: RenderLayerMask,
) -> Vec<SceneInstance> {
    if mask == RenderLayerMask::ALL {
        instances.to_vec()
    } else {
        instances
            .iter()
            .filter(|inst| inst.layer_mask.intersects(mask))
            .cloned()
            .collect()
    }
}

pub(crate) fn lock_state(
    state: &Mutex<HostSceneState>,
) -> std::sync::MutexGuard<'_, HostSceneState> {
    state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Default for HostSceneState {
    fn default() -> Self {
        Self {
            mesh: None,
            mesh_revision: 0,
            latest_vertex_update: None,
            vertex_revision: 0,
            instances: Arc::new(Vec::new()),
            instances_revision: 0,
            lighting: LightingConfig::default(),
            quality_tier: RenderQualityTier::Studio,
            shadows_enabled: true,
            debug_mode: DebugShadingMode::SolidLit,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            matcap_texture_id: None,
            show_ground_grid: false,
            show_aabb_bounds: false,
            up_axis: UpAxis::YUp,
            ground_elevation: 0.0,
            clear_color: [0.02, 0.02, 0.03, 1.0],
            camera_override: None,
            render_scale_override: None,
            requested_msaa_override: None,
            wireframe_color: [0.10, 0.85, 0.95, 1.0],
            wireframe_opacity: 0.75,
            roughness_override: None,
            metallic_override: None,
            debug_layer_visibility_mask: RenderLayerMask::ALL,
            active_pass_inspection: None,
            last_viewport_extent: None,
            next_capture_request_id: 1,
            pending_capture_requests: Vec::new(),
            completed_captures: Vec::new(),
            last_captured_snapshot: None,
            shader_reloader: None,
            hot_reloaded_shaders: BTreeMap::new(),
            last_shader_reload_status: empty_shader_reload_status(),
            strategy: Box::new(DefaultPbrStrategy::new()),
            is_default_pbr_strategy: true,
            strategy_revision: 0,
            last_strategy_plan: None,
            viewport_role: ViewportRole::Primary,
            scene_domain_id: 0,
            routing_revision: 0,
            scene_reset_revision: 0,
            pipeline_cache_path: None,
            pbr_execution_backend: PbrExecutionBackend::RenderGraphUnified,
            last_async_compute_diagnostics: None,
            last_pipeline_cache_load_outcome: None,
            diagnostics: HostDiagnosticsSnapshot::default(),
            last_render_diagnostics: RenderDiagnosticsSnapshot::default(),
            last_error: None,
        }
    }
}

#[derive(Clone)]
pub struct Viewport3DHostController {
    viewport_id: ViewportId,
    debug_label: Arc<String>,
    asset_pool: SharedHostAssetPool,
    world_state_pool: SharedWorldStatePool,
    owns_private_asset_pool: bool,
    pub(crate) state: Arc<Mutex<HostSceneState>>,
}

impl core::fmt::Debug for Viewport3DHostController {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Viewport3DHostController")
            .field("viewport_id", &self.viewport_id)
            .field("debug_label", &self.debug_label)
            .field("active_strategy", &self.active_strategy_name())
            .finish_non_exhaustive()
    }
}

impl Viewport3DHostController {
    #[must_use]
    pub fn new(viewport_id: ViewportId) -> Self {
        let label = format!("unbound-3d-viewport-{}", viewport_id.raw());
        Self {
            viewport_id,
            debug_label: Arc::new(label),
            asset_pool: SharedHostAssetPool::new(),
            world_state_pool: SharedWorldStatePool::new(),
            owns_private_asset_pool: true,
            state: Arc::new(Mutex::new(HostSceneState::default())),
        }
    }

    #[must_use]
    pub fn with_shared_assets(viewport_id: ViewportId, asset_pool: SharedHostAssetPool) -> Self {
        let label = format!("unbound-3d-viewport-{}", viewport_id.raw());
        Self {
            viewport_id,
            debug_label: Arc::new(label),
            asset_pool,
            world_state_pool: SharedWorldStatePool::new(),
            owns_private_asset_pool: false,
            state: Arc::new(Mutex::new(HostSceneState::default())),
        }
    }

    #[must_use]
    pub fn with_shared_pools(
        viewport_id: ViewportId,
        asset_pool: SharedHostAssetPool,
        world_state_pool: SharedWorldStatePool,
    ) -> Self {
        let label = format!("unbound-3d-viewport-{}", viewport_id.raw());
        Self {
            viewport_id,
            debug_label: Arc::new(label),
            asset_pool,
            world_state_pool,
            owns_private_asset_pool: false,
            state: Arc::new(Mutex::new(HostSceneState::default())),
        }
    }

    #[must_use]
    pub const fn shared_assets(&self) -> &SharedHostAssetPool {
        &self.asset_pool
    }

    #[must_use]
    pub const fn shared_world_state(&self) -> &SharedWorldStatePool {
        &self.world_state_pool
    }

    pub fn set_viewport_role(&self, role: ViewportRole) {
        let mut state = lock_state(&self.state);
        if state.viewport_role != role {
            state.viewport_role = role;
            state.routing_revision = state.routing_revision.wrapping_add(1);
        }
    }

    #[must_use]
    pub fn viewport_role(&self) -> ViewportRole {
        lock_state(&self.state).viewport_role
    }

    pub fn set_scene_domain_id(&self, scene_domain_id: u64) {
        let mut state = lock_state(&self.state);
        if state.scene_domain_id != scene_domain_id {
            state.scene_domain_id = scene_domain_id;
            state.routing_revision = state.routing_revision.wrapping_add(1);
        }
    }

    #[must_use]
    pub fn scene_domain_id(&self) -> u64 {
        lock_state(&self.state).scene_domain_id
    }

    #[must_use]
    pub fn shared_asset_diagnostics(&self) -> SharedAssetDiagnostics {
        self.asset_pool.diagnostics()
    }

    pub fn set_render_strategy<S: RenderStrategy>(&self, strategy: S) {
        let mut state = lock_state(&self.state);
        state.strategy.on_detach();
        state.strategy = Box::new(strategy);
        state.is_default_pbr_strategy = false;
        state.strategy_revision = state.strategy_revision.wrapping_add(1);
        state.last_strategy_plan = None;
        state.diagnostics.strategy_swap_count =
            state.diagnostics.strategy_swap_count.saturating_add(1);
    }

    pub fn reset_default_render_strategy(&self) {
        let mut state = lock_state(&self.state);
        state.strategy.on_detach();
        state.strategy = Box::new(DefaultPbrStrategy::new());
        state.is_default_pbr_strategy = true;
        state.strategy_revision = state.strategy_revision.wrapping_add(1);
        state.last_strategy_plan = None;
        state.diagnostics.strategy_swap_count =
            state.diagnostics.strategy_swap_count.saturating_add(1);
    }

    #[must_use]
    pub fn active_strategy_name(&self) -> String {
        lock_state(&self.state).strategy.name().to_owned()
    }

    #[must_use]
    pub fn output_color_contract(&self) -> OutputColorContract {
        lock_state(&self.state).strategy.output_color_contract()
    }

    #[must_use]
    pub fn last_strategy_plan(&self) -> Option<StrategyFramePlan> {
        lock_state(&self.state).last_strategy_plan.clone()
    }

    #[must_use]
    pub fn list_inspectable_passes(&self) -> Vec<InspectablePassEntry> {
        let mut state = lock_state(&self.state);
        let extent = state.last_viewport_extent.unwrap_or((1280, 720));
        if let Some(ref plan) = state.last_strategy_plan {
            return enumerate_plan_inspectable_passes(plan, extent).unwrap_or_default();
        }
        let camera = state.camera_override.unwrap_or_default();
        let render_scale =
            sanitize_render_scale_override(state.render_scale_override).unwrap_or(1.0);
        let input = StrategyFrameInput {
            viewport_width: extent.0.max(1),
            viewport_height: extent.1.max(1),
            render_scale,
            frame_index: 0,
            frame_generation: FrameGeneration::new(0),
            delta_seconds: 0.0,
            camera,
            output_canvas_name: "output_color".to_owned(),
            output_format: CanvasFormat::Rgba8Unorm,
            prev_view_proj: None,
            jitter_ndc: [0.0, 0.0],
            prev_jitter_ndc: [0.0, 0.0],
            history_valid: false,
            viewport_role: state.viewport_role,
            scene_domain_id: state.scene_domain_id,
        };
        let Ok(plan) = state.strategy.build_frame_plan(&input) else {
            return Vec::new();
        };
        if plan.validate().is_err() {
            return Vec::new();
        }
        enumerate_plan_inspectable_passes(&plan, extent).unwrap_or_default()
    }

    pub fn set_pass_inspection(&self, target: Option<PassInspectionTarget>) -> RenderResult<()> {
        if let Some(ref spec) = target {
            spec.validate()?;
        }
        let mut state = lock_state(&self.state);
        state.active_pass_inspection = target;
        Ok(())
    }

    #[must_use]
    pub fn active_pass_inspection(&self) -> Option<PassInspectionTarget> {
        lock_state(&self.state).active_pass_inspection.clone()
    }

    pub fn capture_pass_snapshot(&self, target: PassCaptureTarget) -> RenderResult<u64> {
        if target.pass_name.trim().is_empty() {
            return Err(RenderError::InvalidInput(
                "capture target pass_name must not be empty".to_owned(),
            ));
        }
        if let Some(ref canvas_name) = target.canvas_name
            && canvas_name.trim().is_empty()
        {
            return Err(RenderError::InvalidInput(
                "capture target canvas_name must not be empty".to_owned(),
            ));
        }
        let mut state = lock_state(&self.state);
        let request_id = state.next_capture_request_id;
        state.next_capture_request_id = state.next_capture_request_id.saturating_add(1);
        state.pending_capture_requests.push((request_id, target));
        Ok(request_id)
    }

    #[must_use]
    pub fn poll_captured_snapshots(&self) -> Vec<PassCaptureSnapshot> {
        let mut state = lock_state(&self.state);
        core::mem::take(&mut state.completed_captures)
    }

    #[must_use]
    pub fn last_captured_snapshot(&self) -> Option<PassCaptureSnapshot> {
        lock_state(&self.state).last_captured_snapshot.clone()
    }

    #[must_use]
    pub fn pending_capture_count(&self) -> usize {
        lock_state(&self.state).pending_capture_requests.len()
    }

    pub fn set_debug_layer_visibility_mask(&self, mask: RenderLayerMask) {
        let mut state = lock_state(&self.state);
        if state.debug_layer_visibility_mask != mask {
            state.debug_layer_visibility_mask = mask;
            state.instances_revision = state.instances_revision.wrapping_add(1);
        }
    }

    #[must_use]
    pub fn debug_layer_visibility_mask(&self) -> RenderLayerMask {
        lock_state(&self.state).debug_layer_visibility_mask
    }

    #[must_use]
    pub fn visible_instances_for_debug_mask(&self) -> Vec<SceneInstance> {
        let state = lock_state(&self.state);
        filter_instances_by_layer_mask(&state.instances, state.debug_layer_visibility_mask)
    }

    pub fn attach_shader_hot_reloader(&self, reloader: ShaderHotReloader) {
        let mut state = lock_state(&self.state);
        state.hot_reloaded_shaders.clear();
        state.last_shader_reload_status = reloader.status();
        state.shader_reloader = Some(reloader);
    }

    pub fn configure_shader_hot_reload(&self, toolchain: SlangcToolchain) {
        self.attach_shader_hot_reloader(ShaderHotReloader::new(toolchain));
    }

    pub fn detach_shader_hot_reloader(&self) {
        let mut state = lock_state(&self.state);
        state.shader_reloader = None;
        state.hot_reloaded_shaders.clear();
        state.last_shader_reload_status = empty_shader_reload_status();
    }

    pub fn register_watched_shader(
        &self,
        spec: ShaderWatchSpec,
    ) -> Result<u64, ShaderToolchainError> {
        let mut state = lock_state(&self.state);
        let reloader = state.shader_reloader.as_mut().ok_or_else(|| {
            ShaderToolchainError::InvalidRequest("shader hot reloader is not attached".to_owned())
        })?;
        let shader_id = spec.id.clone();
        let _ = reloader.register_and_compile(spec)?;
        let ver = reloader.current_version(&shader_id).unwrap_or(1);
        state.last_shader_reload_status = reloader.status();
        Ok(ver)
    }

    pub fn register_watched_shader_with_initial(
        &self,
        spec: ShaderWatchSpec,
        initial_module: ShaderModuleDesc,
    ) -> Result<(), ShaderToolchainError> {
        let mut state = lock_state(&self.state);
        let reloader = state.shader_reloader.as_mut().ok_or_else(|| {
            ShaderToolchainError::InvalidRequest("shader hot reloader is not attached".to_owned())
        })?;
        reloader.register_with_initial_module(spec, initial_module)?;
        state.last_shader_reload_status = reloader.status();
        Ok(())
    }

    #[must_use]
    pub fn notify_shader_paths_changed(&self, changed_paths: &[PathBuf]) -> Vec<String> {
        let mut state = lock_state(&self.state);
        let Some(reloader) = state.shader_reloader.as_mut() else {
            return Vec::new();
        };
        let queued = reloader.notify_paths_changed(changed_paths);
        state.last_shader_reload_status = reloader.status();
        queued
    }

    pub fn trigger_shader_reload(&self, id: &str) -> Result<u64, ShaderToolchainError> {
        let mut state = lock_state(&self.state);
        let reloader = state.shader_reloader.as_mut().ok_or_else(|| {
            ShaderToolchainError::InvalidRequest("shader hot reloader is not attached".to_owned())
        })?;
        let ver = reloader.enqueue_async_reload(id)?;
        state.last_shader_reload_status = reloader.status();
        Ok(ver)
    }

    #[must_use]
    pub fn trigger_shader_reload_all(&self) -> Vec<String> {
        let mut state = lock_state(&self.state);
        let Some(reloader) = state.shader_reloader.as_mut() else {
            return Vec::new();
        };
        let ids: Vec<String> = reloader
            .status()
            .entries
            .into_iter()
            .map(|entry| entry.id)
            .collect();
        let mut queued = Vec::new();
        for id in ids {
            if reloader.enqueue_async_reload(&id).is_ok() {
                queued.push(id);
            }
        }
        state.last_shader_reload_status = reloader.status();
        queued
    }

    #[must_use]
    pub fn poll_shader_hot_reload(&self) -> Vec<ShaderReloadEvent> {
        let mut state = lock_state(&self.state);
        let Some(reloader) = state.shader_reloader.as_mut() else {
            return Vec::new();
        };
        let events = reloader.poll_async_results();
        let status = reloader.status();
        for event in &events {
            if let ShaderReloadEvent::Updated { id, module, .. } = event {
                state
                    .hot_reloaded_shaders
                    .insert(id.clone(), module.clone());
            }
        }
        state.last_shader_reload_status = status;
        events
    }

    #[must_use]
    pub fn shader_reload_status(&self) -> ShaderHotReloadStatus {
        let state = lock_state(&self.state);
        if let Some(ref reloader) = state.shader_reloader {
            reloader.status()
        } else {
            state.last_shader_reload_status.clone()
        }
    }

    #[must_use]
    pub fn active_shader_override(&self, id: &str) -> Option<ShaderModuleDesc> {
        lock_state(&self.state)
            .hot_reloaded_shaders
            .get(id)
            .cloned()
    }

    #[must_use]
    pub fn active_shader_override_count(&self) -> usize {
        lock_state(&self.state).hot_reloaded_shaders.len()
    }

    #[must_use]
    pub fn with_debug_label(mut self, label: impl Into<String>) -> Self {
        self.debug_label = Arc::new(label.into());
        self
    }

    #[must_use]
    pub const fn viewport_id(&self) -> ViewportId {
        self.viewport_id
    }

    #[must_use]
    pub fn debug_label(&self) -> &str {
        self.debug_label.as_str()
    }

    pub fn set_mesh(&self, mesh: MeshData) {
        let mut state = lock_state(&self.state);
        state.mesh = Some(mesh);
        state.mesh_revision = state.mesh_revision.wrapping_add(1);
        state.latest_vertex_update = None;
    }

    pub fn clear_mesh(&self) {
        let mut state = lock_state(&self.state);
        state.mesh = None;
        state.mesh_revision = state.mesh_revision.wrapping_add(1);
        state.latest_vertex_update = None;
    }

    pub fn update_frame_vertices(&self, update: FrameVertexUpdate) {
        let mut state = lock_state(&self.state);
        state.latest_vertex_update = Some(Arc::new(update));
        state.vertex_revision = state.vertex_revision.wrapping_add(1);
    }

    pub fn set_pool_mesh(&self, mesh_id: MeshId, mesh: MeshData) {
        self.asset_pool.set_pool_mesh(mesh_id, mesh);
    }

    pub fn remove_pool_mesh(&self, mesh_id: MeshId) -> bool {
        self.asset_pool.remove_pool_mesh(mesh_id)
    }

    pub fn clear_pool_meshes(&self) {
        self.asset_pool.clear_pool_meshes();
    }

    pub fn update_pool_mesh_vertices(&self, mesh_id: MeshId, update: FrameVertexUpdate) -> bool {
        self.asset_pool.update_pool_mesh_vertices(mesh_id, update)
    }

    pub fn set_instances(&self, instances: Vec<SceneInstance>) {
        let mut state = lock_state(&self.state);
        state.instances = Arc::new(instances);
        state.instances_revision = state.instances_revision.wrapping_add(1);
    }

    pub fn clear_instances(&self) {
        let mut state = lock_state(&self.state);
        state.instances = Arc::new(Vec::new());
        state.instances_revision = state.instances_revision.wrapping_add(1);
    }

    pub fn set_skin_matrices(&self, matrices: Vec<Mat3x4>) {
        self.asset_pool.set_skin_matrices(matrices);
    }

    pub fn clear_skin_matrices(&self) {
        self.asset_pool.clear_skin_matrices();
    }

    pub fn upload_texture(&self, texture_id: u32, texture: TextureRgba8) {
        let _ = self.asset_pool.upload_texture(texture_id, texture);
    }

    pub fn set_material_bytes(&self, handle: MaterialHandle, bytes: Vec<u8>) {
        self.asset_pool.set_material_bytes(handle, bytes);
    }

    pub fn remove_material(&self, handle: MaterialHandle) -> bool {
        self.asset_pool.remove_material(handle)
    }

    pub fn clear_materials(&self) {
        self.asset_pool.clear_materials();
    }

    pub fn set_lighting(&self, lighting: LightingConfig) {
        let mut state = lock_state(&self.state);
        state.lighting = sanitize_lighting_config(lighting);
    }

    pub fn set_quality_tier(&self, tier: RenderQualityTier) {
        let mut state = lock_state(&self.state);
        state.quality_tier = tier;
    }

    pub fn set_shadows_enabled(&self, enabled: bool) {
        let mut state = lock_state(&self.state);
        state.shadows_enabled = enabled;
    }

    pub fn set_debug_mode(&self, mode: DebugShadingMode) {
        let mut state = lock_state(&self.state);
        state.debug_mode = mode;
    }

    pub fn set_cull_mode(&self, mode: CullMode) {
        let mut state = lock_state(&self.state);
        state.cull_mode = mode;
    }

    pub fn set_front_face(&self, face: FrontFace) {
        let mut state = lock_state(&self.state);
        state.front_face = face;
    }

    pub fn set_matcap_texture_id(&self, texture_id: Option<u32>) {
        let mut state = lock_state(&self.state);
        state.matcap_texture_id = texture_id;
    }

    pub fn set_ground_grid(&self, visible: bool, up_axis: UpAxis, elevation: f32) {
        let mut state = lock_state(&self.state);
        state.show_ground_grid = visible;
        state.up_axis = up_axis;
        state.ground_elevation = sanitize_ground_elevation(elevation);
    }

    pub fn set_aabb_bounds(&self, visible: bool) {
        let mut state = lock_state(&self.state);
        state.show_aabb_bounds = visible;
    }

    pub fn set_clear_color(&self, clear_color: [f32; 4]) {
        let mut state = lock_state(&self.state);
        state.clear_color = sanitize_clear_color(clear_color);
    }

    pub fn set_camera(&self, camera: Option<CameraState>) {
        let mut state = lock_state(&self.state);
        state.camera_override = camera.map(sanitize_camera_state);
    }

    pub fn set_orbit_camera(&self, camera: &OrbitCamera) {
        let mut state = lock_state(&self.state);
        state.camera_override = Some(sanitize_camera_state(camera.to_camera_state()));
        state.up_axis = camera.up_axis;
    }

    pub fn set_render_scale(&self, scale: Option<f32>) {
        let mut state = lock_state(&self.state);
        state.render_scale_override = sanitize_render_scale_override(scale);
    }

    pub fn set_requested_msaa(&self, samples: Option<u32>) {
        let mut state = lock_state(&self.state);
        state.requested_msaa_override = sanitize_msaa_samples(samples);
    }

    pub fn set_wireframe_color(&self, color: [f32; 4]) {
        let mut state = lock_state(&self.state);
        state.wireframe_color = color.map(|c| {
            if c.is_finite() {
                normalize_zero(c.clamp(0.0, 1.0))
            } else {
                0.0
            }
        });
    }

    pub fn set_wireframe_opacity(&self, opacity: f32) {
        let mut state = lock_state(&self.state);
        state.wireframe_opacity = if opacity.is_finite() {
            normalize_zero(opacity.clamp(0.0, 1.0))
        } else {
            1.0
        };
    }

    pub fn set_roughness_override(&self, roughness: Option<f32>) {
        let mut state = lock_state(&self.state);
        state.roughness_override = roughness
            .filter(|v| v.is_finite())
            .map(|v| normalize_zero(v.clamp(0.04, 1.0)));
    }

    pub fn set_metallic_override(&self, metallic: Option<f32>) {
        let mut state = lock_state(&self.state);
        state.metallic_override = metallic
            .filter(|v| v.is_finite())
            .map(|v| normalize_zero(v.clamp(0.0, 1.0)));
    }

    #[must_use]
    pub fn build_pass(&self) -> Unbound3DViewportPass {
        Unbound3DViewportPass {
            viewport_id: self.viewport_id,
            debug_label: Arc::clone(&self.debug_label),
            asset_pool: self.asset_pool.clone(),
            world_state_pool: self.world_state_pool.clone(),
            state: Arc::clone(&self.state),
            attached_device_raw: None,
            device_ctx: None,
            renderer: None,
            custom_runner: None,
            transient_canvases: ViewportTransientCanvases::default(),
            last_extent: None,
            last_render_scale: None,
            last_effective_role: None,
            last_scene_domain_id: None,
            prev_view_proj: None,
            synced_strategy_revision: u64::MAX,
            synced_routing_revision: u64::MAX,
            synced_scene_reset_revision: 0,
            last_frame_instant: None,
            last_custom_clear_srgb: None,
            last_frame_used_default_pbr: true,
            last_frame_used_custom_runner: false,
            last_frame_index: 0,
            synced_mesh_revision: 0,
            synced_vertex_revision: 0,
            synced_pool_meshes: BTreeMap::new(),
            synced_instances_revision: 0,
            synced_skin_matrices_revision: 0,
            synced_texture_revisions: BTreeMap::new(),
            last_exposure: 1.0,
        }
    }

    pub fn make_viewport_pass_factory(&self) -> ViewportPassFactory {
        let controller = self.clone();
        Box::new(move || Box::new(controller.build_pass()))
    }

    pub fn register_with_registrar(&self, registrar: &mut ViewportPassRegistrar) {
        let controller = self.clone();
        registrar.register(move || Box::new(controller.build_pass()));
    }

    #[must_use]
    pub fn diagnostics(&self) -> HostDiagnosticsSnapshot {
        lock_state(&self.state).diagnostics
    }

    #[must_use]
    pub fn render_diagnostics(&self) -> RenderDiagnosticsSnapshot {
        lock_state(&self.state).last_render_diagnostics.clone()
    }

    #[must_use]
    pub fn last_error(&self) -> Option<String> {
        lock_state(&self.state).last_error.clone()
    }

    pub fn clear_last_error(&self) {
        lock_state(&self.state).last_error = None;
    }

    #[must_use]
    pub fn scene_snapshot(&self) -> HostSceneSnapshot {
        let (
            pool_mesh_count,
            material_count,
            skin_matrix_count,
            skin_matrices_revision,
            texture_ids,
        ) = self.asset_pool.snapshot_summary();
        let state = lock_state(&self.state);
        HostSceneSnapshot {
            mesh_revision: state.mesh_revision,
            vertex_revision: state.vertex_revision,
            pool_mesh_count,
            instance_count: state.instances.len(),
            instances_revision: state.instances_revision,
            skin_matrix_count,
            skin_matrices_revision,
            texture_ids,
            lighting: state.lighting,
            quality_tier: state.quality_tier,
            shadows_enabled: state.shadows_enabled,
            debug_mode: state.debug_mode,
            cull_mode: state.cull_mode,
            front_face: state.front_face,
            matcap_texture_id: state.matcap_texture_id,
            show_ground_grid: state.show_ground_grid,
            show_aabb_bounds: state.show_aabb_bounds,
            up_axis: state.up_axis,
            ground_elevation: state.ground_elevation,
            clear_color: state.clear_color,
            camera_override: state.camera_override,
            render_scale_override: state.render_scale_override,
            requested_msaa_override: state.requested_msaa_override,
            wireframe_color: state.wireframe_color,
            wireframe_opacity: state.wireframe_opacity,
            roughness_override: state.roughness_override,
            metallic_override: state.metallic_override,
            active_strategy_name: state.strategy.name().to_owned(),
            strategy_revision: state.strategy_revision,
            material_count,
            debug_layer_visibility_mask: state.debug_layer_visibility_mask,
            active_pass_inspection: state.active_pass_inspection.clone(),
        }
    }

    pub fn reset_scene_state(&self) {
        if self.owns_private_asset_pool {
            self.asset_pool.reset_shadow_assets();
        }
        let mut state = lock_state(&self.state);
        state.strategy.on_detach();
        let defaults = HostSceneState::default();
        let next_mesh_rev = state.mesh_revision.wrapping_add(1);
        let next_vert_rev = state.vertex_revision.wrapping_add(1);
        let next_inst_rev = state.instances_revision.wrapping_add(1);
        let next_strategy_rev = state.strategy_revision.wrapping_add(1);
        let next_routing_rev = state.routing_revision.wrapping_add(1);
        let next_scene_reset_rev = state.scene_reset_revision.wrapping_add(1);
        let diagnostics = state.diagnostics;
        let last_render_diagnostics = state.last_render_diagnostics.clone();

        *state = HostSceneState {
            mesh_revision: next_mesh_rev,
            vertex_revision: next_vert_rev,
            instances_revision: next_inst_rev,
            strategy_revision: next_strategy_rev,
            routing_revision: next_routing_rev,
            scene_reset_revision: next_scene_reset_rev,
            diagnostics,
            last_render_diagnostics,
            ..defaults
        };
    }
}

pub struct Unbound3DViewportPass {
    viewport_id: ViewportId,
    debug_label: Arc<String>,
    asset_pool: SharedHostAssetPool,
    world_state_pool: SharedWorldStatePool,
    state: Arc<Mutex<HostSceneState>>,
    attached_device_raw: Option<u64>,
    device_ctx: Option<DeviceContext>,
    renderer: Option<PbrRenderer>,
    custom_runner: Option<CustomStrategyRunner>,
    transient_canvases: ViewportTransientCanvases,
    last_extent: Option<(u32, u32)>,
    last_render_scale: Option<f32>,
    last_effective_role: Option<ViewportRole>,
    last_scene_domain_id: Option<u64>,
    prev_view_proj: Option<[[f32; 4]; 4]>,
    synced_strategy_revision: u64,
    synced_routing_revision: u64,
    synced_scene_reset_revision: u64,
    last_frame_instant: Option<Instant>,
    last_custom_clear_srgb: Option<[f32; 4]>,
    last_frame_used_default_pbr: bool,
    last_frame_used_custom_runner: bool,
    last_frame_index: u64,
    synced_mesh_revision: u64,
    synced_vertex_revision: u64,
    synced_pool_meshes: BTreeMap<MeshId, (u64, u64)>,
    synced_instances_revision: u64,
    synced_skin_matrices_revision: u64,
    synced_texture_revisions: BTreeMap<u32, u64>,
    last_exposure: f32,
}

impl core::fmt::Debug for Unbound3DViewportPass {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Unbound3DViewportPass")
            .field("viewport_id", &self.viewport_id)
            .field("debug_label", &self.debug_label)
            .field("attached", &self.attached_device_raw.is_some())
            .field("transient_canvas_count", &self.transient_canvases.len())
            .field("synced_mesh_revision", &self.synced_mesh_revision)
            .field("synced_vertex_revision", &self.synced_vertex_revision)
            .finish()
    }
}

impl CustomViewportPass for Unbound3DViewportPass {
    fn viewport_id(&self) -> ViewportId {
        self.viewport_id
    }

    fn debug_label(&self) -> Option<&str> {
        Some(self.debug_label.as_str())
    }

    fn render_pass_desc(&self) -> ViewportRenderPassDesc {
        let mut desc = ViewportRenderPassDesc::new(self.viewport_id);
        desc.color_space = ViewportColorSpace::SrgbEncodedUnorm8;
        desc.target_mode = RenderTargetMode::HostManaged;
        let state = lock_state(&self.state);
        desc.clear_color = state.clear_color;
        desc
    }

    fn on_attach(&mut self, dev: &ViewportDeviceContext<'_>) -> Result<(), GpuError> {
        if let Some(mut runner) = self.custom_runner.take() {
            runner.destroy();
        }
        if let Some(ref device_ctx) = self.device_ctx {
            self.transient_canvases.destroy(&device_ctx.device);
        }
        if let Some(mut old) = self.renderer.take() {
            old.destroy();
        }
        self.device_ctx = None;
        if let Some(old_device_raw) = self.attached_device_raw.take() {
            let _ = self
                .world_state_pool
                .unregister_viewport(old_device_raw, self.viewport_id);
            let _ = self
                .asset_pool
                .detach_viewport(self.viewport_id, old_device_raw);
        }
        self.synced_mesh_revision = 0;
        self.synced_vertex_revision = 0;
        self.synced_pool_meshes.clear();
        self.synced_instances_revision = 0;
        self.synced_skin_matrices_revision = 0;
        self.synced_texture_revisions.clear();
        self.last_extent = None;
        self.last_render_scale = None;
        self.last_effective_role = None;
        self.last_scene_domain_id = None;
        self.prev_view_proj = None;
        self.synced_strategy_revision = u64::MAX;
        self.synced_routing_revision = u64::MAX;
        self.synced_scene_reset_revision = 0;
        self.last_frame_instant = None;
        self.last_custom_clear_srgb = None;
        self.last_frame_used_custom_runner = false;
        self.last_frame_index = 0;

        let (device_raw, shared_vram) = self.asset_pool.attach_viewport(self.viewport_id, dev)?;

        let ctx = unsafe {
            DeviceContext::from_external(
                dev.instance,
                dev.physical,
                dev.device.clone(),
                dev.graphics_queue_family,
            )
        };
        let renderer_ctx = unsafe {
            DeviceContext::from_external(
                dev.instance,
                dev.physical,
                dev.device.clone(),
                dev.graphics_queue_family,
            )
        };

        let (pipeline_cache_path, initial_backend) = {
            let state = lock_state(&self.state);
            (
                state.pipeline_cache_path.clone(),
                state.pbr_execution_backend,
            )
        };
        let mut submit_attach = |record: &mut dyn FnMut(vk::CommandBuffer)| {
            dev.with_single_time_cmd(|_device, cmd| {
                record(cmd);
                Ok(())
            })
            .map_err(map_gpu_to_render_error)
        };
        let renderer_result = if let Some(ref cache_path) = pipeline_cache_path {
            PbrRenderer::new_with_submit_and_pipeline_cache_path(
                renderer_ctx,
                ViewportColorSpace::SrgbEncodedUnorm8.vk_format(),
                cache_path,
                &mut submit_attach,
            )
        } else {
            PbrRenderer::new_with_submit(
                renderer_ctx,
                ViewportColorSpace::SrgbEncodedUnorm8.vk_format(),
                &mut submit_attach,
            )
        };
        let mut renderer = match renderer_result {
            Ok(mut r) => {
                r.set_execution_backend(initial_backend);
                r
            }
            Err(err) => {
                let _ = self
                    .asset_pool
                    .detach_viewport(self.viewport_id, device_raw);
                return Err(map_render_error(err));
            }
        };

        let (
            is_default_pbr,
            mesh_snapshot,
            mesh_rev,
            vert_snapshot,
            vert_rev,
            instances_snapshot,
            instances_rev,
            debug_layer_mask,
        ) = {
            let state = lock_state(&self.state);
            (
                state.is_default_pbr_strategy,
                state.mesh.clone(),
                state.mesh_revision,
                state.latest_vertex_update.as_ref().map(Arc::clone),
                state.vertex_revision,
                Arc::clone(&state.instances),
                state.instances_revision,
                state.debug_layer_visibility_mask,
            )
        };

        if is_default_pbr {
            let (
                textures_snapshot,
                pool_meshes_snapshot,
                skin_matrices_snapshot,
                skin_matrices_rev,
            ) = self.asset_pool.collect_shadow_assets_for_attach();

            let replay_res: Result<(), GpuError> = (|| {
                for (tex_id, tex_rev, tex_data) in textures_snapshot {
                    renderer
                        .upload_texture_with_submit(tex_id, &tex_data, &mut |record| {
                            dev.with_single_time_cmd(|_device, cmd| {
                                record(cmd);
                                Ok(())
                            })
                            .map_err(map_gpu_to_render_error)
                        })
                        .map_err(map_render_error)?;
                    self.synced_texture_revisions.insert(tex_id, tex_rev);
                }

                if let Some(mesh) = mesh_snapshot {
                    renderer.upload_mesh(mesh).map_err(map_render_error)?;
                    self.synced_mesh_revision = mesh_rev;
                    if let Some(update) = vert_snapshot {
                        let _ = renderer
                            .update_frame_vertices(&update)
                            .map_err(map_render_error)?;
                        self.synced_vertex_revision = vert_rev;
                    }
                } else {
                    self.synced_mesh_revision = mesh_rev;
                    self.synced_vertex_revision = vert_rev;
                }

                for (mesh_id, entry) in pool_meshes_snapshot {
                    renderer
                        .upload_pool_mesh(mesh_id, entry.mesh)
                        .map_err(map_render_error)?;
                    if let Some(update) = entry.latest_vertex_update {
                        let _ = renderer
                            .update_pool_mesh_vertices(mesh_id, &update)
                            .map_err(map_render_error)?;
                    }
                    self.synced_pool_meshes
                        .insert(mesh_id, (entry.mesh_revision, entry.vertex_revision));
                }
                let filtered_instances =
                    filter_instances_by_layer_mask(&instances_snapshot, debug_layer_mask);
                if !filtered_instances.is_empty() {
                    renderer.set_instances(&filtered_instances);
                }
                self.synced_instances_revision = instances_rev;
                if !skin_matrices_snapshot.is_empty() {
                    renderer.set_skin_matrices(&skin_matrices_snapshot);
                }
                self.synced_skin_matrices_revision = skin_matrices_rev;
                Ok(())
            })();

            if let Err(err) = replay_res {
                renderer.destroy();
                let _ = self
                    .asset_pool
                    .detach_viewport(self.viewport_id, device_raw);
                return Err(err);
            }
        }

        let custom_runner = match CustomStrategyRunner::new_with_pipeline_cache_path(
            ctx.clone(),
            pipeline_cache_path.as_deref(),
        ) {
            Ok(runner) => runner,
            Err(err) => {
                renderer.destroy();
                let _ = self
                    .asset_pool
                    .detach_viewport(self.viewport_id, device_raw);
                return Err(map_render_error(err));
            }
        };

        let renderer_cache_outcome = renderer.pipeline_cache_load_outcome();
        let renderer_async_diag = renderer.async_compute_diagnostics();
        let vram = renderer.vram_bytes()
            + self.transient_canvases.vram_bytes()
            + custom_runner.vram_bytes();
        self.attached_device_raw = Some(device_raw);
        self.device_ctx = Some(ctx);
        self.renderer = Some(renderer);
        self.custom_runner = Some(custom_runner);
        self.last_frame_used_default_pbr = is_default_pbr;
        self.last_frame_used_custom_runner = false;

        let mut state = lock_state(&self.state);
        let registered_role = self.world_state_pool.register_viewport(
            device_raw,
            state.scene_domain_id,
            self.viewport_id,
            state.viewport_role,
        );
        state.viewport_role = registered_role;
        self.synced_routing_revision = state.routing_revision;
        self.synced_scene_reset_revision = state.scene_reset_revision;
        self.last_effective_role = Some(registered_role);
        self.last_scene_domain_id = Some(state.scene_domain_id);
        state.last_pipeline_cache_load_outcome = Some(renderer_cache_outcome);
        state.last_async_compute_diagnostics = Some(renderer_async_diag);
        state.diagnostics.attach_count = state.diagnostics.attach_count.saturating_add(1);
        state.diagnostics.last_vram_bytes = vram;
        state.diagnostics.shared_vram_bytes = shared_vram;
        state.last_error = None;
        Ok(())
    }

    fn on_detach(&mut self, _dev: &ViewportDeviceContext<'_>) {
        let cache_flush_path = lock_state(&self.state).pipeline_cache_path.clone();
        let mut cache_flush_error: Option<String> = None;
        let mut flushed_via_renderer = false;
        if let Some(mut renderer) = self.renderer.take() {
            if let Some(ref path) = cache_flush_path {
                flushed_via_renderer = true;
                if let Err(err) = renderer.save_pipeline_cache_to_path(path) {
                    cache_flush_error = Some(format!(
                        "failed to flush pipeline cache to {}: {err}",
                        path.display()
                    ));
                }
            }
            renderer.destroy();
        }
        let mut drained_captures = Vec::new();
        if let Some(mut runner) = self.custom_runner.take() {
            if !flushed_via_renderer
                && let Some(ref path) = cache_flush_path
                && let Err(err) = runner.save_pipeline_cache_to_path(path)
            {
                cache_flush_error = Some(format!(
                    "failed to flush custom runner pipeline cache to {}: {err}",
                    path.display()
                ));
            }
            drained_captures = runner.drain_all_captures_idle();
            runner.destroy();
        }
        if let Some(ref device_ctx) = self.device_ctx {
            self.transient_canvases.destroy(&device_ctx.device);
        }
        self.device_ctx = None;
        let remaining_shared_vram = if let Some(device_raw) = self.attached_device_raw.take() {
            let _ = self
                .world_state_pool
                .unregister_viewport(device_raw, self.viewport_id);
            self.asset_pool
                .detach_viewport(self.viewport_id, device_raw)
        } else {
            self.asset_pool.shared_vram_bytes()
        };

        self.synced_mesh_revision = 0;
        self.synced_vertex_revision = 0;
        self.synced_pool_meshes.clear();
        self.synced_instances_revision = 0;
        self.synced_skin_matrices_revision = 0;
        self.synced_texture_revisions.clear();
        self.last_extent = None;
        self.last_render_scale = None;
        self.last_effective_role = None;
        self.last_scene_domain_id = None;
        self.prev_view_proj = None;
        self.synced_strategy_revision = u64::MAX;
        self.synced_routing_revision = u64::MAX;
        self.synced_scene_reset_revision = 0;
        self.last_frame_instant = None;
        self.last_custom_clear_srgb = None;
        self.last_frame_used_custom_runner = false;
        self.last_frame_index = 0;

        let mut state = lock_state(&self.state);
        for (request_id, frame_index, result) in drained_captures {
            if let Ok(canvas) = result {
                let summary = canvas.summary();
                let snapshot = PassCaptureSnapshot {
                    request_id,
                    frame_index,
                    canvas,
                    summary,
                };
                state.last_captured_snapshot = Some(snapshot.clone());
                state.completed_captures.push(snapshot);
            }
        }
        state.strategy.on_detach();
        state.diagnostics.detach_count = state.diagnostics.detach_count.saturating_add(1);
        state.diagnostics.last_vram_bytes = 0;
        state.diagnostics.shared_vram_bytes = remaining_shared_vram;
        if let Some(err) = cache_flush_error {
            state.last_error = Some(err);
        }
        state.last_render_diagnostics = RenderDiagnosticsSnapshot::default();
    }

    fn vram_bytes(&self) -> u64 {
        self.renderer.as_ref().map_or(0, PbrRenderer::vram_bytes)
            + self.transient_canvases.vram_bytes()
            + self
                .custom_runner
                .as_ref()
                .map_or(0, CustomStrategyRunner::vram_bytes)
    }

    fn pre_render(&mut self, ctx: &ViewportPrePassContext<'_>) {
        let Some(device_raw) = self.attached_device_raw else {
            return;
        };
        if ctx.extent.0 == 0 || ctx.extent.1 == 0 {
            if let Some(runner) = self.custom_runner.as_mut() {
                runner.clear_last_output();
            }
            self.last_custom_clear_srgb = None;
            self.last_frame_used_custom_runner = false;
            return;
        }
        if ctx.extent.0 > MAX_HOST_VIEWPORT_DIMENSION || ctx.extent.1 > MAX_HOST_VIEWPORT_DIMENSION
        {
            if let Some(runner) = self.custom_runner.as_mut() {
                runner.clear_last_output();
            }
            self.last_custom_clear_srgb = None;
            self.last_frame_used_custom_runner = false;
            self.prev_view_proj = None;
            let mut state = lock_state(&self.state);
            if state.viewport_role.is_primary() {
                let _ = self.world_state_pool.invalidate_publisher(
                    device_raw,
                    state.scene_domain_id,
                    self.viewport_id,
                );
            }
            state.last_error = Some(format!(
                "viewport extent {}x{} exceeds maximum supported dimension {}",
                ctx.extent.0, ctx.extent.1, MAX_HOST_VIEWPORT_DIMENSION
            ));
            return;
        }

        let (shared_vram, shared_error) = self.asset_pool.sync_on_pre_render(
            device_raw,
            ctx.cmd,
            ctx.frame.frame_index,
            ctx.frame.completed_generation,
        );

        let now = Instant::now();
        let delta_seconds = self.last_frame_instant.map_or(0.0, |prev| {
            now.saturating_duration_since(prev).as_secs_f32()
        });
        self.last_frame_instant = Some(now);

        if let Some(runner) = self.custom_runner.as_mut() {
            let ready_captures = runner.drain_completed_captures(ctx.frame.completed_generation);
            if !ready_captures.is_empty() {
                let mut state = lock_state(&self.state);
                for (request_id, frame_index, result) in ready_captures {
                    match result {
                        Ok(canvas) => {
                            let summary = canvas.summary();
                            let snapshot = PassCaptureSnapshot {
                                request_id,
                                frame_index,
                                canvas,
                                summary,
                            };
                            state.last_captured_snapshot = Some(snapshot.clone());
                            state.completed_captures.push(snapshot);
                        }
                        Err(err) => {
                            state.last_error = Some(format!(
                                "pass capture readback (request #{request_id}) failed: {err}"
                            ));
                        }
                    }
                }
            }
        }

        let (
            is_default_pbr,
            strategy_rev,
            routing_rev,
            scene_reset_rev,
            plan_result,
            render_input,
            pending_mesh,
            mesh_rev,
            pending_vertices,
            vert_rev,
            pending_instances,
            debug_layer_mask,
            active_inspection,
            effective_viewport_role,
            active_scene_domain_id,
            current_view_proj,
            should_invalidate_world_state,
        ) = {
            let mut state = lock_state(&self.state);
            state.last_viewport_extent = Some(ctx.extent);
            let scene_domain_id = state.scene_domain_id;
            let requested_role = state.viewport_role;
            let routing_changed = self.synced_routing_revision != state.routing_revision;
            let effective_role = if routing_changed {
                self.world_state_pool.register_viewport(
                    device_raw,
                    scene_domain_id,
                    self.viewport_id,
                    requested_role,
                )
            } else {
                self.world_state_pool.effective_role(
                    device_raw,
                    scene_domain_id,
                    self.viewport_id,
                    requested_role,
                )
            };
            state.viewport_role = effective_role;
            let camera = state.camera_override.unwrap_or_default();
            let render_scale =
                sanitize_render_scale_override(state.render_scale_override).unwrap_or(1.0);
            let requested_msaa = state
                .requested_msaa_override
                .unwrap_or_else(|| state.quality_tier.msaa_samples());

            let extent_changed = self.last_extent != Some(ctx.extent);
            let strategy_changed = self.synced_strategy_revision != state.strategy_revision;
            let render_scale_changed = self
                .last_render_scale
                .is_some_and(|prev| (prev - render_scale).abs() > 1e-6);
            let domain_changed = self
                .last_scene_domain_id
                .is_some_and(|prev| prev != scene_domain_id);
            let role_changed = self
                .last_effective_role
                .is_some_and(|prev| prev != effective_role);
            let scene_reset = self.synced_scene_reset_revision != state.scene_reset_revision;

            let mut reset_reason = HistoryResetReason::NONE;
            if extent_changed || render_scale_changed {
                reset_reason |= HistoryResetReason::RESIZE;
            }
            if strategy_changed || scene_reset || domain_changed || role_changed {
                reset_reason |= HistoryResetReason::MANUAL_RESET;
            }
            if strategy_changed {
                if let Some(runner) = self.custom_runner.as_mut() {
                    runner.reset_strategy_state(reset_reason);
                }
            } else if !reset_reason.is_empty()
                && let Some(runner) = self.custom_runner.as_mut()
            {
                runner.invalidate_history(reset_reason);
            }
            if !reset_reason.is_empty() {
                self.prev_view_proj = None;
            }
            if extent_changed || strategy_changed {
                state.strategy.on_resize(ctx.extent.0, ctx.extent.1);
            }

            let history_valid = reset_reason.is_empty()
                && self
                    .custom_runner
                    .as_ref()
                    .is_some_and(CustomStrategyRunner::is_history_valid);
            let aspect = (ctx.extent.0 as f32) / (ctx.extent.1 as f32);
            let (_, current_view_proj) = camera_view_and_proj(&camera, aspect);
            let strategy_input = StrategyFrameInput {
                viewport_width: ctx.extent.0,
                viewport_height: ctx.extent.1,
                render_scale,
                frame_index: ctx.frame.frame_index,
                frame_generation: FrameGeneration::new(ctx.frame.frame_index),
                delta_seconds,
                camera,
                output_canvas_name: "output_color".to_owned(),
                output_format: CanvasFormat::Rgba8Unorm,
                prev_view_proj: self.prev_view_proj,
                jitter_ndc: [0.0, 0.0],
                prev_jitter_ndc: [0.0, 0.0],
                history_valid,
                viewport_role: effective_role,
                scene_domain_id,
            };

            let plan_res = state
                .strategy
                .build_frame_plan(&strategy_input)
                .and_then(|plan| {
                    plan.validate()?;
                    validate_strategy_output_contract(state.strategy.as_ref(), &plan)?;
                    Ok(plan)
                });
            if let Ok(ref plan) = plan_res {
                state.last_strategy_plan = Some(plan.clone());
            }

            let mesh_change = if state.mesh_revision != self.synced_mesh_revision {
                Some(state.mesh.clone())
            } else {
                None
            };
            let vert_change = if state.vertex_revision != self.synced_vertex_revision {
                state.latest_vertex_update.as_ref().map(Arc::clone)
            } else {
                None
            };
            let instances_change = if state.instances_revision != self.synced_instances_revision {
                Some((Arc::clone(&state.instances), state.instances_revision))
            } else {
                None
            };

            let input = RenderPassInput {
                camera,
                lighting: state.lighting,
                quality_tier: state.quality_tier,
                shadows_enabled: state.shadows_enabled,
                debug_mode: state.debug_mode,
                cull_mode: state.cull_mode,
                front_face: state.front_face,
                matcap_texture_id: state.matcap_texture_id,
                show_ground_grid: state.show_ground_grid,
                show_aabb_bounds: state.show_aabb_bounds,
                up_axis: state.up_axis,
                ground_elevation: state.ground_elevation,
                clear_color: state.clear_color,
                target_width: ctx.extent.0,
                target_height: ctx.extent.1,
                render_scale,
                requested_msaa,
                roughness_override: state.roughness_override,
                metallic_override: state.metallic_override,
                wireframe_color: state.wireframe_color,
                wireframe_opacity: state.wireframe_opacity,
            };
            let invalidate_world = effective_role.is_primary()
                && (extent_changed
                    || strategy_changed
                    || scene_reset
                    || domain_changed
                    || state.is_default_pbr_strategy);
            (
                state.is_default_pbr_strategy,
                state.strategy_revision,
                state.routing_revision,
                state.scene_reset_revision,
                plan_res,
                input,
                mesh_change,
                state.mesh_revision,
                vert_change,
                state.vertex_revision,
                instances_change,
                state.debug_layer_visibility_mask,
                state.active_pass_inspection.clone(),
                effective_role,
                scene_domain_id,
                current_view_proj,
                invalidate_world,
            )
        };

        self.last_extent = Some(ctx.extent);
        self.last_render_scale = Some(render_input.render_scale);
        self.last_effective_role = Some(effective_viewport_role);
        self.last_scene_domain_id = Some(active_scene_domain_id);
        self.synced_strategy_revision = strategy_rev;
        self.synced_routing_revision = routing_rev;
        self.synced_scene_reset_revision = scene_reset_rev;
        self.last_frame_used_default_pbr = is_default_pbr;
        self.last_frame_index = ctx.frame.frame_index;
        if should_invalidate_world_state {
            let _ = self.world_state_pool.invalidate_publisher(
                device_raw,
                active_scene_domain_id,
                self.viewport_id,
            );
        }

        let mut frame_error: Option<String> = shared_error;

        if !is_default_pbr {
            let plan = match plan_result {
                Ok(plan) => plan,
                Err(err) => {
                    if let Some(runner) = self.custom_runner.as_mut() {
                        runner.clear_last_output();
                    }
                    if effective_viewport_role.is_primary() {
                        let _ = self.world_state_pool.invalidate_publisher(
                            device_raw,
                            active_scene_domain_id,
                            self.viewport_id,
                        );
                    }
                    self.prev_view_proj = None;
                    let mut state = lock_state(&self.state);
                    state.diagnostics.shared_vram_bytes = shared_vram;
                    state.last_error = Some(format!("render strategy plan failed: {err}"));
                    self.last_custom_clear_srgb = None;
                    self.last_frame_used_custom_runner = false;
                    return;
                }
            };

            let has_gpu_commands =
                !plan.pipelines.is_empty() && plan.passes.iter().any(|p| !p.commands.is_empty());

            if has_gpu_commands {
                if let Some(ref device_ctx) = self.device_ctx {
                    self.transient_canvases.retire_all(ctx.frame.frame_index);
                    self.transient_canvases
                        .reclaim_retired(&device_ctx.device, ctx.frame.completed_generation);
                }
                self.last_custom_clear_srgb = None;

                let (current_instances, capture_requests, shader_overrides) = {
                    let mut state = lock_state(&self.state);
                    (
                        Arc::clone(&state.instances),
                        core::mem::take(&mut state.pending_capture_requests),
                        state.hot_reloaded_shaders.clone(),
                    )
                };
                let filtered_instances =
                    filter_instances_by_layer_mask(&current_instances, debug_layer_mask);
                let resource_table = self
                    .asset_pool
                    .build_draw_resource_table(device_raw, &filtered_instances);

                if let Some(runner) = self.custom_runner.as_mut() {
                    if let Err(err) = runner.set_active_inspection(active_inspection) {
                        frame_error = Some(format!("pass inspection setup failed: {err}"));
                    }
                    let routing = StrategyExecutionRouting {
                        viewport_id: self.viewport_id,
                        viewport_role: effective_viewport_role,
                        scene_domain_id: active_scene_domain_id,
                        world_state_pool: Some(&self.world_state_pool),
                    };
                    match runner.execute_plan(
                        ctx.cmd,
                        &plan,
                        ctx.extent,
                        &resource_table,
                        &capture_requests,
                        &shader_overrides,
                        ctx.frame.frame_index,
                        ctx.frame.completed_generation,
                        Some(routing),
                    ) {
                        Ok((render_diag, hot_swap_warning)) => {
                            if let Some(warn) = hot_swap_warning {
                                frame_error = Some(warn);
                            }
                            self.last_frame_used_custom_runner = true;
                            self.prev_view_proj = Some(current_view_proj);
                            let vram = self.vram_bytes();
                            let mut state = lock_state(&self.state);
                            state.diagnostics.last_vram_bytes = vram;
                            state.diagnostics.shared_vram_bytes = shared_vram;
                            state.diagnostics.last_shadow_resolution =
                                render_diag.shadow_resolution;
                            state.diagnostics.last_hdr_extent = render_diag.target_extent;
                            state.last_render_diagnostics = render_diag;
                            state.last_error = frame_error;
                        }
                        Err(err) => {
                            self.last_frame_used_custom_runner = false;
                            self.prev_view_proj = None;
                            let mut state = lock_state(&self.state);
                            state.diagnostics.shared_vram_bytes = shared_vram;
                            state.last_error =
                                Some(format!("custom strategy execution failed: {err}"));
                        }
                    }
                }
                return;
            }

            self.last_frame_used_custom_runner = false;
            if let Some(runner) = self.custom_runner.as_mut() {
                runner.reclaim_retired(ctx.frame.completed_generation);
                runner.clear_last_output();
            }

            if let Some(ref device_ctx) = self.device_ctx
                && let Err(err) = self.transient_canvases.sync_plan(
                    device_ctx,
                    &plan,
                    ctx.extent,
                    render_input.render_scale,
                    ctx.frame.frame_index,
                    ctx.frame.completed_generation,
                )
            {
                frame_error = Some(format!("transient canvas sync failed: {err}"));
            }

            let clear_srgb = extract_output_clear_color_srgb(&plan, render_input.clear_color);
            self.last_custom_clear_srgb = Some(clear_srgb);
            self.prev_view_proj = Some(current_view_proj);

            let vram = self.vram_bytes();
            let render_diag = build_strategy_diagnostics(
                &plan,
                ctx.extent.0,
                ctx.extent.1,
                render_input.render_scale,
                vram,
            );
            let mut state = lock_state(&self.state);
            state.diagnostics.last_vram_bytes = vram;
            state.diagnostics.shared_vram_bytes = shared_vram;
            state.diagnostics.last_shadow_resolution = render_diag.shadow_resolution;
            state.diagnostics.last_hdr_extent = render_diag.hdr_extent;
            state.last_render_diagnostics = render_diag;
            if let Some(err) = frame_error {
                state.last_error = Some(err);
            }
            return;
        }

        self.last_frame_used_custom_runner = false;
        if let Some(runner) = self.custom_runner.as_mut() {
            runner.reclaim_retired(ctx.frame.completed_generation);
            runner.clear_last_output();
        }
        if let Some(ref device_ctx) = self.device_ctx {
            self.transient_canvases.retire_all(ctx.frame.frame_index);
            self.transient_canvases
                .reclaim_retired(&device_ctx.device, ctx.frame.completed_generation);
        }
        self.last_custom_clear_srgb = None;

        if let Err(err) = plan_result {
            frame_error = Some(format!("default pbr strategy plan failed: {err}"));
        }

        let desired_backend = lock_state(&self.state).pbr_execution_backend;
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        if renderer.execution_backend() != desired_backend {
            renderer.set_execution_backend(desired_backend);
        }
        renderer.set_frame_generation(ctx.frame.frame_index, ctx.frame.completed_generation);

        let (
            pending_textures,
            removed_pool_meshes,
            pending_pool_meshes,
            pending_pool_vertices,
            pending_skin_matrices,
        ) = self.asset_pool.collect_pending_assets_for_viewport(
            &self.synced_texture_revisions,
            &self.synced_pool_meshes,
            self.synced_skin_matrices_revision,
        );

        for (tex_id, tex_rev, tex_data) in pending_textures {
            match renderer.upload_texture_on_cmd(ctx.cmd, tex_id, &tex_data) {
                Ok(()) => {
                    self.synced_texture_revisions.insert(tex_id, tex_rev);
                }
                Err(err) => {
                    frame_error = Some(format!("texture upload ({tex_id}) failed: {err}"));
                }
            }
        }

        if let Some(maybe_mesh) = pending_mesh {
            match maybe_mesh {
                Some(mesh) => match renderer.upload_mesh(mesh) {
                    Ok(()) => {
                        self.synced_mesh_revision = mesh_rev;
                    }
                    Err(err) => {
                        frame_error = Some(format!("mesh upload failed: {err}"));
                    }
                },
                None => {
                    renderer.clear_mesh();
                    self.synced_mesh_revision = mesh_rev;
                }
            }
        }

        if let Some(update) = pending_vertices {
            match renderer.update_frame_vertices(&update) {
                Ok(_) => {
                    self.synced_vertex_revision = vert_rev;
                }
                Err(err) => {
                    frame_error = Some(format!("frame vertex update failed: {err}"));
                }
            }
        }

        for mesh_id in removed_pool_meshes {
            renderer.remove_pool_mesh(mesh_id);
            self.synced_pool_meshes.remove(&mesh_id);
        }

        for (mesh_id, entry) in pending_pool_meshes {
            match renderer.upload_pool_mesh(mesh_id, entry.mesh) {
                Ok(()) => {
                    let mut synced_vrev = 0;
                    if let Some(update) = entry.latest_vertex_update {
                        match renderer.update_pool_mesh_vertices(mesh_id, &update) {
                            Ok(_) => {
                                synced_vrev = entry.vertex_revision;
                            }
                            Err(err) => {
                                frame_error = Some(format!(
                                    "pool mesh ({}) vertex update failed: {err}",
                                    mesh_id.raw()
                                ));
                            }
                        }
                    }
                    self.synced_pool_meshes
                        .insert(mesh_id, (entry.mesh_revision, synced_vrev));
                }
                Err(err) => {
                    frame_error = Some(format!(
                        "pool mesh ({}) upload failed: {err}",
                        mesh_id.raw()
                    ));
                }
            }
        }

        for (mesh_id, mrev, vrev, update) in pending_pool_vertices {
            match renderer.update_pool_mesh_vertices(mesh_id, &update) {
                Ok(_) => {
                    self.synced_pool_meshes.insert(mesh_id, (mrev, vrev));
                }
                Err(err) => {
                    frame_error = Some(format!(
                        "pool mesh ({}) vertex update failed: {err}",
                        mesh_id.raw()
                    ));
                }
            }
        }

        if let Some((instances, rev)) = pending_instances {
            let filtered = filter_instances_by_layer_mask(instances.as_slice(), debug_layer_mask);
            if filtered.is_empty() {
                renderer.clear_instances();
            } else {
                renderer.set_instances(&filtered);
            }
            self.synced_instances_revision = rev;
        }

        if let Some((matrices, rev)) = pending_skin_matrices {
            if matrices.is_empty() {
                renderer.clear_skin_matrices();
            } else {
                renderer.set_skin_matrices(&matrices);
            }
            self.synced_skin_matrices_revision = rev;
        }

        self.last_exposure = render_input.lighting.exposure;
        match renderer.pre_render(ctx.cmd, &render_input) {
            Ok(()) => {
                self.prev_view_proj = Some(current_view_proj);
                let vram = renderer.vram_bytes() + self.transient_canvases.vram_bytes();
                let shadow_res = renderer.shadow_map_resolution();
                let hdr_extent = renderer.hdr_extent();
                let render_diag = renderer.diagnostics_snapshot().clone();
                let mut state = lock_state(&self.state);
                state.diagnostics.last_vram_bytes = vram;
                state.diagnostics.shared_vram_bytes = shared_vram;
                state.diagnostics.last_shadow_resolution = shadow_res;
                state.diagnostics.last_hdr_extent = hdr_extent;
                state.last_render_diagnostics = render_diag;
                if let Some(err) = frame_error {
                    state.last_error = Some(err);
                }
            }
            Err(err) => {
                let mut state = lock_state(&self.state);
                state.diagnostics.shared_vram_bytes = shared_vram;
                state.last_error = Some(format!("pre_render failed: {err}"));
            }
        }
    }

    fn record_pass(&mut self, ctx: &ViewportPassContext<'_>) {
        if ctx.extent.0 == 0
            || ctx.extent.1 == 0
            || ctx.extent.0 > MAX_HOST_VIEWPORT_DIMENSION
            || ctx.extent.1 > MAX_HOST_VIEWPORT_DIMENSION
        {
            return;
        }

        if !self.last_frame_used_default_pbr {
            if self.last_frame_used_custom_runner {
                if let Some(runner) = self.custom_runner.as_mut() {
                    match runner.record_present(
                        ctx.cmd,
                        ctx.color_format,
                        ctx.depth_format,
                        ctx.sample_count.vk_sample_count(),
                        ctx.extent,
                        self.last_frame_index,
                    ) {
                        Ok(()) => {
                            let mut state = lock_state(&self.state);
                            state.diagnostics.rendered_frames =
                                state.diagnostics.rendered_frames.saturating_add(1);
                        }
                        Err(err) => {
                            let mut state = lock_state(&self.state);
                            state.last_error = Some(format!("custom record_pass failed: {err}"));
                        }
                    }
                }
                return;
            }
            if let Some(clear_srgb) = self.last_custom_clear_srgb {
                let clear_attachment = vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: 0,
                    clear_value: vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: clear_srgb,
                        },
                    },
                };
                let clear_rect = vk::ClearRect {
                    rect: vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: ctx.extent.0,
                            height: ctx.extent.1,
                        },
                    },
                    base_array_layer: 0,
                    layer_count: 1,
                };
                // SAFETY: 宿主 `HostManaged` 动态渲染通道已开启，附件 0 绑定至本视口 `R8G8B8A8_UNORM` 输出目标。
                unsafe {
                    ctx.device
                        .cmd_clear_attachments(ctx.cmd, &[clear_attachment], &[clear_rect]);
                }
                let mut state = lock_state(&self.state);
                state.diagnostics.rendered_frames =
                    state.diagnostics.rendered_frames.saturating_add(1);
            }
            return;
        }

        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };

        let extent = vk::Extent2D {
            width: ctx.extent.0,
            height: ctx.extent.1,
        };
        match renderer.record_tonemap_draw_in_active_pass(
            ctx.cmd,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count.vk_sample_count(),
            extent,
            self.last_exposure,
        ) {
            Ok(()) => {
                let render_diag = renderer.diagnostics_snapshot().clone();
                let mut state = lock_state(&self.state);
                state.diagnostics.rendered_frames =
                    state.diagnostics.rendered_frames.saturating_add(1);
                state.last_render_diagnostics = render_diag;
            }
            Err(err) => {
                let mut state = lock_state(&self.state);
                state.last_error = Some(format!("record_pass failed: {err}"));
            }
        }
    }
}

#[must_use]
pub fn map_render_error(err: RenderError) -> GpuError {
    match err {
        RenderError::Vulkan(vk::Result::ERROR_DEVICE_LOST) => GpuError::DeviceLost,
        RenderError::Vulkan(res) => GpuError::Vulkan(res),
        RenderError::NoSuitableDevice(msg) => GpuError::NoSuitableDevice(msg),
        RenderError::NoSuitableMemoryType {
            type_bits,
            properties,
        } => GpuError::Allocation(format!(
            "no suitable Vulkan memory type (bits=0x{type_bits:x}, props={properties:?})"
        )),
        RenderError::InvalidInput(msg) => GpuError::InvalidArgument(msg),
        RenderError::VulkanLoad(msg) => GpuError::Loader(msg),
        RenderError::Geometry(err) => GpuError::InvalidArgument(err.to_string()),
        RenderError::RenderGraph(err) => GpuError::InvalidArgument(err.to_string()),
    }
}

fn map_gpu_to_render_error(err: GpuError) -> RenderError {
    match err {
        GpuError::DeviceLost => RenderError::Vulkan(vk::Result::ERROR_DEVICE_LOST),
        GpuError::Vulkan(res) => RenderError::Vulkan(res),
        GpuError::NoSuitableDevice(msg) => RenderError::NoSuitableDevice(msg),
        GpuError::Allocation(msg) => RenderError::InvalidInput(msg),
        GpuError::InvalidArgument(msg) => RenderError::InvalidInput(msg),
        GpuError::Loader(msg) => RenderError::VulkanLoad(msg),
        GpuError::UnsupportedFeatures(feats) => {
            RenderError::NoSuitableDevice(format!("unsupported Vulkan features: {feats:?}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::ProjectionMode;

    use super::*;

    #[test]
    fn set_orbit_camera_updates_camera_state_and_up_axis_without_ui_dependency() {
        let vp_id = ViewportId::new(9);
        let controller = Viewport3DHostController::new(vp_id);
        let cam = OrbitCamera {
            distance: 4.0,
            projection: ProjectionMode::Orthographic,
            up_axis: UpAxis::ZUp,
            ..OrbitCamera::default()
        };

        controller.set_orbit_camera(&cam);
        let state = controller.state.lock().expect("lock");
        assert_eq!(state.up_axis, UpAxis::ZUp);
        let snap = state.camera_override.expect("camera override must be set");
        assert_eq!(snap.position, cam.eye_position());
        assert_eq!(snap.target, cam.target);
        assert!(matches!(
            snap.projection,
            CameraProjection::Orthographic { half_height } if half_height > 0.1
        ));
    }

    #[test]
    fn host_controller_tracks_and_clears_last_error_without_poison_panic() {
        let controller = Viewport3DHostController::new(ViewportId::new(42));
        assert_eq!(controller.last_error(), None);

        {
            let mut state = lock_state(&controller.state);
            state.last_error = Some("simulated upload failure".to_owned());
        }
        assert_eq!(
            controller.last_error().as_deref(),
            Some("simulated upload failure")
        );

        controller.clear_last_error();
        assert_eq!(controller.last_error(), None);

        let shared = Arc::clone(&controller.state);
        let _ = std::thread::spawn(move || {
            let _guard = shared.lock().expect("acquire lock to poison");
            panic!("intentional poison for resilience test");
        })
        .join();

        controller.set_shadows_enabled(false);
        assert_eq!(controller.diagnostics().rendered_frames, 0);
        assert_eq!(controller.last_error(), None);
    }

    #[test]
    fn host_controller_manages_pool_meshes_and_scene_instances_shadow_state() {
        let controller = Viewport3DHostController::new(ViewportId::new(150));
        let mesh_a = MeshId::new(1);
        let mesh_b = MeshId::new(2);

        let dummy_mesh = MeshData::new(
            vec![
                unbound_3d_core::PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                unbound_3d_core::PbrVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                unbound_3d_core::PbrVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ],
            vec![0, 1, 2],
            vec![unbound_3d_core::Submesh::new(0, 3, 0)],
            vec![unbound_3d_core::PbrMaterial::default()],
        );

        controller.set_pool_mesh(mesh_a, dummy_mesh.clone());
        controller.set_pool_mesh(mesh_b, dummy_mesh);
        assert!(controller.update_pool_mesh_vertices(
            mesh_a,
            FrameVertexUpdate::new(vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
        ));
        assert!(!controller.update_pool_mesh_vertices(
            MeshId::new(99),
            FrameVertexUpdate::new(vec![[0.0, 0.0, 0.0]]),
        ));

        controller.set_instances(vec![
            SceneInstance::new(1, mesh_a, unbound_3d_core::Mat4::IDENTITY),
            SceneInstance::new(2, mesh_b, unbound_3d_core::Mat4::IDENTITY)
                .with_color_tint([0.2, 0.8, 0.4, 1.0]),
        ]);

        {
            let snap = controller.scene_snapshot();
            assert_eq!(snap.pool_mesh_count, 2);
            assert_eq!(snap.instance_count, 2);
            assert_eq!(snap.instances_revision, 1);
            assert_eq!(controller.shared_asset_diagnostics().pool_mesh_count, 2);
        }

        assert!(controller.remove_pool_mesh(mesh_b));
        assert!(!controller.remove_pool_mesh(mesh_b));
        controller.clear_instances();
        controller.clear_pool_meshes();

        {
            let snap = controller.scene_snapshot();
            assert_eq!(snap.pool_mesh_count, 0);
            assert_eq!(snap.instance_count, 0);
            assert_eq!(snap.instances_revision, 2);
        }
    }

    #[test]
    fn shared_asset_pool_shares_meshes_textures_materials_and_isolates_strategies() {
        use std::sync::atomic::{AtomicU64, Ordering};

        use unbound_3d_render::{
            CanvasDesc, CanvasDimension, CanvasExtent, CanvasLifetime, CanvasUsage,
            ColorAttachmentDesc, LoadOp, PassDesc, PassKind, PassResourceAccess,
            PassResourceBinding, RenderResult, StoreOp,
        };

        struct StubCustomStrategy {
            label: &'static str,
            detach_counter: Arc<AtomicU64>,
        }

        impl RenderStrategy for StubCustomStrategy {
            fn name(&self) -> &str {
                self.label
            }

            fn on_detach(&mut self) {
                self.detach_counter.fetch_add(1, Ordering::Relaxed);
            }

            fn build_frame_plan(
                &mut self,
                input: &StrategyFrameInput,
            ) -> RenderResult<StrategyFramePlan> {
                let output_desc = CanvasDesc {
                    name: input.output_canvas_name.clone(),
                    format: input.output_format,
                    dimension: CanvasDimension::D2,
                    extent: CanvasExtent::FULL_VIEWPORT,
                    msaa_samples: 1,
                    mip_levels: 1,
                    lifetime: CanvasLifetime::Transient,
                    usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
                };
                let mut plan = StrategyFramePlan::new(output_desc);
                let out_id = plan.output_canvas;
                plan.add_pass(PassDesc {
                    name: "custom_clear".to_owned(),
                    kind: PassKind::Graphics,
                    accesses: vec![PassResourceBinding {
                        canvas: out_id,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    }],
                    buffer_accesses: Vec::new(),
                    color_attachments: vec![ColorAttachmentDesc {
                        canvas: out_id,
                        load_op: LoadOp::Clear([0.1, 0.7, 0.3, 1.0]),
                        store_op: StoreOp::Store,
                        resolve_target: None,
                    }],
                    depth_stencil_attachment: None,
                    side_effect: true,
                    capture_output: true,
                    commands: Vec::new(),
                });
                plan.validate()?;
                Ok(plan)
            }
        }

        let shared_pool = SharedHostAssetPool::new();
        let vp_a = shared_pool.create_viewport_controller(ViewportId::new(201));
        let vp_b = Viewport3DHostController::with_shared_assets(
            ViewportId::new(202),
            vp_a.shared_assets().clone(),
        );

        assert_eq!(vp_a.active_strategy_name(), DEFAULT_PBR_STRATEGY_NAME);
        assert_eq!(vp_b.active_strategy_name(), DEFAULT_PBR_STRATEGY_NAME);
        assert_eq!(
            vp_a.output_color_contract(),
            OutputColorContract::SrgbEncodedUnorm8
        );
        assert_eq!(
            vp_b.output_color_contract(),
            OutputColorContract::SrgbEncodedUnorm8
        );

        let mesh = MeshData::new(
            vec![
                unbound_3d_core::PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                unbound_3d_core::PbrVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                unbound_3d_core::PbrVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ],
            vec![0, 1, 2],
            vec![unbound_3d_core::Submesh::new(0, 3, 0)],
            vec![unbound_3d_core::PbrMaterial::default()],
        );
        vp_a.set_pool_mesh(MeshId::new(10), mesh);
        let tex = TextureRgba8::new(2, 2, vec![255; 16]).expect("valid 2x2 texture");
        let tex_handle = shared_pool.upload_texture(42, tex);
        let mat_handle = MaterialHandle::new(7);
        vp_a.set_material_bytes(mat_handle, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        vp_a.set_skin_matrices(vec![Mat3x4::IDENTITY]);

        assert!(shared_pool.is_texture_valid(tex_handle));
        assert!(shared_pool.is_material_valid(mat_handle));
        assert!(shared_pool.is_buffer_valid(BindlessBufferHandle::new(0)));
        assert!(shared_pool.is_sampler_valid(BindlessSamplerHandle::new(0)));
        assert_eq!(vp_b.scene_snapshot().pool_mesh_count, 1);
        assert_eq!(vp_b.scene_snapshot().texture_ids, vec![42]);
        assert_eq!(vp_b.scene_snapshot().material_count, 1);
        assert_eq!(vp_b.scene_snapshot().skin_matrix_count, 1);

        let detach_a = Arc::new(AtomicU64::new(0));
        vp_b.set_render_strategy(StubCustomStrategy {
            label: "stylized_toon_v1",
            detach_counter: Arc::clone(&detach_a),
        });
        assert_eq!(vp_a.active_strategy_name(), DEFAULT_PBR_STRATEGY_NAME);
        assert_eq!(vp_b.active_strategy_name(), "stylized_toon_v1");
        assert_eq!(vp_b.diagnostics().strategy_swap_count, 1);
        assert_eq!(vp_a.diagnostics().strategy_swap_count, 0);

        vp_b.reset_default_render_strategy();
        assert_eq!(detach_a.load(Ordering::Relaxed), 1);
        assert_eq!(vp_b.active_strategy_name(), DEFAULT_PBR_STRATEGY_NAME);
        assert_eq!(vp_b.diagnostics().strategy_swap_count, 2);

        vp_b.reset_scene_state();
        assert_eq!(vp_a.scene_snapshot().pool_mesh_count, 1);
        assert_eq!(vp_a.scene_snapshot().texture_ids, vec![42]);
        assert_eq!(vp_a.scene_snapshot().material_count, 1);

        shared_pool.clear_all_assets();
        assert_eq!(vp_a.scene_snapshot().pool_mesh_count, 0);
        assert_eq!(vp_b.scene_snapshot().material_count, 0);
    }

    #[test]
    fn multi_viewport_camera_layer_and_routing_isolation_on_shared_pools() {
        let assets = SharedHostAssetPool::new();
        let world_state = SharedWorldStatePool::new();
        let primary = Viewport3DHostController::with_shared_pools(
            ViewportId::new(301),
            assets.clone(),
            world_state.clone(),
        );
        let secondary = Viewport3DHostController::with_shared_pools(
            ViewportId::new(302),
            assets.clone(),
            world_state.clone(),
        );
        let preview =
            Viewport3DHostController::with_shared_pools(ViewportId::new(303), assets, world_state);

        primary.set_viewport_role(ViewportRole::Primary);
        primary.set_scene_domain_id(10);
        secondary.set_viewport_role(ViewportRole::Secondary);
        secondary.set_scene_domain_id(10);
        preview.set_viewport_role(ViewportRole::Preview);
        preview.set_scene_domain_id(10);

        let cam_primary = CameraState {
            position: [0.0, 2.0, 5.0],
            target: [0.0, 0.0, 0.0],
            ..CameraState::default()
        };
        let cam_secondary = CameraState {
            position: [8.0, 4.0, -3.0],
            target: [1.0, 0.5, 0.0],
            ..CameraState::default()
        };
        let cam_preview = CameraState {
            position: [-4.0, 1.0, 2.0],
            target: [0.0, 1.0, 0.0],
            ..CameraState::default()
        };

        primary.set_camera(Some(cam_primary));
        secondary.set_camera(Some(cam_secondary));
        preview.set_camera(Some(cam_preview));

        let layer0 = RenderLayerMask::from_layer_index(0).expect("layer 0");
        let layer1 = RenderLayerMask::from_layer_index(1).expect("layer 1");
        primary.set_debug_layer_visibility_mask(layer0);
        secondary.set_debug_layer_visibility_mask(layer1);
        preview.set_debug_layer_visibility_mask(RenderLayerMask::ALL);

        assert_eq!(primary.scene_snapshot().camera_override, Some(cam_primary));
        assert_eq!(
            secondary.scene_snapshot().camera_override,
            Some(cam_secondary)
        );
        assert_eq!(preview.scene_snapshot().camera_override, Some(cam_preview));
        assert_eq!(primary.debug_layer_visibility_mask(), layer0);
        assert_eq!(secondary.debug_layer_visibility_mask(), layer1);
        assert_eq!(preview.debug_layer_visibility_mask(), RenderLayerMask::ALL);

        primary.reset_scene_state();
        assert_eq!(primary.scene_snapshot().camera_override, None);
        assert_eq!(
            secondary.scene_snapshot().camera_override,
            Some(cam_secondary)
        );
        assert_eq!(preview.scene_snapshot().camera_override, Some(cam_preview));
    }

    #[test]
    fn shader_hot_reloader_lifecycle_and_override_inspection_reset_cleanly() {
        let controller = Viewport3DHostController::new(ViewportId::new(304));
        assert_eq!(controller.active_shader_override_count(), 0);
        assert!(controller.active_shader_override("missing").is_none());

        {
            let mut state = lock_state(&controller.state);
            state.hot_reloaded_shaders.insert(
                "stylized_tint.frag".to_owned(),
                ShaderModuleDesc {
                    stage: ShaderStage::Fragment,
                    entry_point: "main".to_owned(),
                    spirv_words: vec![0x0723_0203],
                    source_label: "stylized_tint.frag".to_owned(),
                    reflection: unbound_3d_render::ShaderReflectionDesc::default(),
                },
            );
        }
        assert_eq!(controller.active_shader_override_count(), 1);
        assert!(
            controller
                .active_shader_override("stylized_tint.frag")
                .is_some()
        );

        controller.detach_shader_hot_reloader();
        assert_eq!(controller.active_shader_override_count(), 0);
        assert!(
            controller
                .active_shader_override("stylized_tint.frag")
                .is_none()
        );
    }
}
