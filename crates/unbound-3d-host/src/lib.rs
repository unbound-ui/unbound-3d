//! `unbound-3d-host`：`unbound-ui` `CustomViewportPass` v2 宿主桥接层。
//!
//! 负责将纯 Vulkan 1.3 PBR 渲染内核 [`PbrRenderer`] 无缝接入 `unbound-ui` 宿主帧管线：
//! - 通过线程安全的 [`Viewport3DHostController`]（别名 [`Scene3DHandle`]）维护权威 CPU 影子状态
//!   （网格、最新动画顶点、外部 RGBA8 纹理、光照、画质档位、阴影、调试模式、动态光栅态与辅助线框）；
//! - 实现 [`CustomViewportPass`] v2 全部生命周期钩子（`on_attach`、`on_detach`、`vram_bytes`、
//!   `pre_render`、`record_pass`），遵循 `ViewportColorSpace::SrgbEncodedUnorm8` 与
//!   `RenderTargetMode::HostManaged` 契约；
//! - 通过 [`Viewport3DHostController::make_viewport_pass_factory`] /
//!   [`Viewport3DHostController::register_with_registrar`] 与 `UnboundApp::register_viewport_pass_factory`
//!   无缝对接，在 `DeviceLost` 恢复时确定性释放旧资源并在新设备上完整重放 CPU 影子场景。

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use ash::vk;
use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, DebugShadingMode, FrameVertexUpdate, FrontFace,
    LightingConfig, MeshData, RenderQualityTier,
};
use unbound_3d_render::{
    DeviceContext, PbrRenderer, RenderError, RenderPassInput, TextureRgba8, UpAxis,
};
use unbound_app::{Viewport3DState, ViewportPassFactory};
use unbound_gpu::{
    CustomViewportPass, GpuError, MeshShadingMode, ProjectionMode, RenderTargetMode,
    ViewportCamera3D, ViewportColorSpace, ViewportDeviceContext, ViewportId, ViewportPassContext,
    ViewportPrePassContext, ViewportRenderPassDesc, ViewportUpAxis,
};
use unbound_ui::ViewportPassRegistrar;

/// 宿主 3D 视口场景共享句柄别名（等价于 [`Viewport3DHostController`]）。
pub type Scene3DHandle = Viewport3DHostController;

/// 宿主桥接运行时诊断快照（用于 VRAM 观测与 `DeviceLost` 恢复验证）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostDiagnosticsSnapshot {
    /// 累计成功执行的 `on_attach` 次数（每次 `DeviceLost` 恢复后递增）。
    pub attach_count: u64,
    /// 累计执行的 `on_detach` 次数。
    pub detach_count: u64,
    /// 累计完成录制的有效帧数。
    pub rendered_frames: u64,
    /// 最近一次观测到的 GPU 显存占用（字节；`on_detach` 后归零）。
    pub last_vram_bytes: u64,
    /// 最近一帧实际生效的主光阴影贴图分辨率（关闭时为 `0`）。
    pub last_shadow_resolution: u32,
    /// 最近一帧内部 HDR 缓冲实际像素尺寸 `(width, height)`。
    pub last_hdr_extent: Option<(u32, u32)>,
}

#[derive(Clone)]
struct ShadowTextureEntry {
    data: TextureRgba8,
    revision: u64,
}

struct HostSceneState {
    mesh: Option<MeshData>,
    mesh_revision: u64,
    latest_vertex_update: Option<FrameVertexUpdate>,
    vertex_revision: u64,
    textures: BTreeMap<u32, ShadowTextureEntry>,
    texture_revision_seq: u64,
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
    diagnostics: HostDiagnosticsSnapshot,
}

impl Default for HostSceneState {
    fn default() -> Self {
        Self {
            mesh: None,
            mesh_revision: 0,
            latest_vertex_update: None,
            vertex_revision: 0,
            textures: BTreeMap::new(),
            texture_revision_seq: 0,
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
            diagnostics: HostDiagnosticsSnapshot::default(),
        }
    }
}

/// 线程安全的 3D 视口宿主控制器：维护 CPU 影子状态并驱动 [`Unbound3DViewportPass`]。
///
/// 下游应用可在 UI 线程或后台加载线程随时提交网格、纹理、动画顶点热更新与渲染参数；
/// 即使发生 `DeviceLost`，新重建的 Pass 实例也会在 `on_attach` 阶段自动重放全部影子状态。
#[derive(Clone)]
pub struct Viewport3DHostController {
    viewport_id: ViewportId,
    debug_label: Arc<String>,
    state: Arc<Mutex<HostSceneState>>,
}

impl core::fmt::Debug for Viewport3DHostController {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Viewport3DHostController")
            .field("viewport_id", &self.viewport_id)
            .field("debug_label", &self.debug_label)
            .finish_non_exhaustive()
    }
}

impl Viewport3DHostController {
    /// 为指定 [`ViewportId`] 创建新的宿主控制器。
    #[must_use]
    pub fn new(viewport_id: ViewportId) -> Self {
        let label = format!("unbound-3d-viewport-{}", viewport_id.raw());
        Self {
            viewport_id,
            debug_label: Arc::new(label),
            state: Arc::new(Mutex::new(HostSceneState::default())),
        }
    }

    /// 自定义 DevTools VRAM 盘点使用的调试标签。
    #[must_use]
    pub fn with_debug_label(mut self, label: impl Into<String>) -> Self {
        self.debug_label = Arc::new(label.into());
        self
    }

    /// 返回关联的视口唯一标识。
    #[must_use]
    pub const fn viewport_id(&self) -> ViewportId {
        self.viewport_id
    }

    /// 返回调试标签字符串。
    #[must_use]
    pub fn debug_label(&self) -> &str {
        self.debug_label.as_str()
    }

    /// 提交或替换当前视口渲染的完整 PBR 网格（同时存入 CPU 影子状态以支持设备丢失重建）。
    pub fn set_mesh(&self, mesh: MeshData) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.mesh = Some(mesh);
        state.mesh_revision = state.mesh_revision.wrapping_add(1);
        state.latest_vertex_update = None;
    }

    /// 清空当前视口网格。
    pub fn clear_mesh(&self) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.mesh = None;
        state.mesh_revision = state.mesh_revision.wrapping_add(1);
        state.latest_vertex_update = None;
    }

    /// 提交帧间动画顶点热更新（零重建 IBO，轮转 `vbo_ring`；同时保留最新帧快照供设备丢失重放）。
    pub fn update_frame_vertices(&self, update: FrameVertexUpdate) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.latest_vertex_update = Some(update);
        state.vertex_revision = state.vertex_revision.wrapping_add(1);
    }

    /// 提交或替换指定逻辑 ID 的 RGBA8 纹理（可用于 PBR 贴图槽或单槽 `MatCap`）。
    pub fn upload_texture(&self, texture_id: u32, texture: TextureRgba8) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.texture_revision_seq = state.texture_revision_seq.wrapping_add(1);
        let rev = state.texture_revision_seq;
        state.textures.insert(
            texture_id,
            ShadowTextureEntry {
                data: texture,
                revision: rev,
            },
        );
    }

    /// 设置光照、环境与曝光配置。
    pub fn set_lighting(&self, lighting: LightingConfig) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.lighting = lighting;
    }

    /// 设置渲染画质档位（控制阴影分辨率与默认 MSAA 档位）。
    pub fn set_quality_tier(&self, tier: RenderQualityTier) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.quality_tier = tier;
    }

    /// 开关单向主光阴影贴图。
    pub fn set_shadows_enabled(&self, enabled: bool) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.shadows_enabled = enabled;
    }

    /// 切换调试着色模式（全 11 种诊断模式 + `MatCap`）。
    pub fn set_debug_mode(&self, mode: DebugShadingMode) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.debug_mode = mode;
    }

    /// 设置动态面剔除模式。
    pub fn set_cull_mode(&self, mode: CullMode) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.cull_mode = mode;
    }

    /// 设置动态正面绕序约定。
    pub fn set_front_face(&self, face: FrontFace) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.front_face = face;
    }

    /// 绑定或清空单槽 `MatCap` 纹理逻辑 ID（`None` 时使用内置程序化陶瓷球面 MatCap）。
    pub fn set_matcap_texture_id(&self, texture_id: Option<u32>) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.matcap_texture_id = texture_id;
    }

    /// 配置世界地面参考网格显隐、上轴方向与高程。
    pub fn set_ground_grid(&self, visible: bool, up_axis: UpAxis, elevation: f32) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.show_ground_grid = visible;
        state.up_axis = up_axis;
        state.ground_elevation = elevation;
    }

    /// 开关模型 AABB 包围盒框线叠加。
    pub fn set_aabb_bounds(&self, visible: bool) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.show_aabb_bounds = visible;
    }

    /// 设置 HDR 离屏背景清屏颜色（线性 RGBA）。
    pub fn set_clear_color(&self, clear_color: [f32; 4]) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.clear_color = clear_color;
    }

    /// 显式覆盖渲染相机（`None` 时自动跟随宿主 `ViewportRenderPassDesc::camera`）。
    pub fn set_camera(&self, camera: Option<CameraState>) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.camera_override = camera;
    }

    /// 显式覆盖内部 HDR 渲染缩放系数（`None` 时跟随宿主 `ViewportRenderPassDesc::render_scale`）。
    pub fn set_render_scale(&self, scale: Option<f32>) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.render_scale_override = scale;
    }

    /// 显式覆盖期望的 MSAA 采样数（`1` 或 `4`；`None` 时跟随画质档位默认采样数）。
    pub fn set_requested_msaa(&self, samples: Option<u32>) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.requested_msaa_override = samples;
    }

    /// 从 `unbound-app` 权威 3D 视口状态机 [`Viewport3DState`] 同步相机、上轴、光照、网格与动态分辨率缩放。
    pub fn sync_from_viewport_3d_state(&self, vp: &Viewport3DState) {
        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.camera_override = Some(camera_state_from_viewport_camera(&vp.camera));
        state.debug_mode = debug_mode_from_mesh_shading(vp.params.shading_mode);
        state.show_ground_grid = vp.params.show_grid;
        state.show_aabb_bounds = vp.params.show_aabb;
        state.up_axis = up_axis_from_viewport_up_axis(vp.params.up_axis);
        state.lighting.key_light_direction = vp.params.key_light_dir;
        state.lighting.key_light_intensity = vp.params.key_light_intensity;
        state.lighting.key_light_color = vp.params.key_light_color;
        state.render_scale_override = Some(vp.active_render_scale);
    }

    /// 构造一个绑定当前控制器的 [`Unbound3DViewportPass`] 实例。
    #[must_use]
    pub fn build_pass(&self) -> Unbound3DViewportPass {
        Unbound3DViewportPass {
            viewport_id: self.viewport_id,
            debug_label: Arc::clone(&self.debug_label),
            state: Arc::clone(&self.state),
            renderer: None,
            synced_mesh_revision: 0,
            synced_vertex_revision: 0,
            synced_texture_revisions: HashMap::new(),
            last_exposure: 1.0,
        }
    }

    /// 生成可重复调用的 Pass 工厂（供 `AppRuntime::register_viewport_pass_factory` 与 `DeviceLost` 恢复重放）。
    pub fn make_viewport_pass_factory(&self) -> ViewportPassFactory {
        let controller = self.clone();
        Box::new(move || Box::new(controller.build_pass()))
    }

    /// 直接向 `unbound-ui` 的 [`ViewportPassRegistrar`] 注册当前视口的 PBR Pass 工厂。
    pub fn register_with_registrar(&self, registrar: &mut ViewportPassRegistrar) {
        let controller = self.clone();
        registrar.register(move || Box::new(controller.build_pass()));
    }

    /// 读取当前桥接诊断快照（含 attach/detach 次数、已渲染帧数与最新显存统计）。
    #[must_use]
    pub fn diagnostics(&self) -> HostDiagnosticsSnapshot {
        self.state
            .lock()
            .expect("host scene lock poisoned")
            .diagnostics
    }
}

/// 接入 `unbound-ui` 离屏 3D 视口管线的 PBR [`CustomViewportPass`] v2 实现。
pub struct Unbound3DViewportPass {
    viewport_id: ViewportId,
    debug_label: Arc<String>,
    state: Arc<Mutex<HostSceneState>>,
    renderer: Option<PbrRenderer>,
    synced_mesh_revision: u64,
    synced_vertex_revision: u64,
    synced_texture_revisions: HashMap<u32, u64>,
    last_exposure: f32,
}

impl core::fmt::Debug for Unbound3DViewportPass {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Unbound3DViewportPass")
            .field("viewport_id", &self.viewport_id)
            .field("debug_label", &self.debug_label)
            .field("attached", &self.renderer.is_some())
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
        let state = self.state.lock().expect("host scene lock poisoned");
        desc.clear_color = state.clear_color;
        desc
    }

    fn on_attach(&mut self, dev: &ViewportDeviceContext<'_>) -> Result<(), GpuError> {
        // 如重复挂载，先幂等释放旧渲染器资源。
        if let Some(mut old) = self.renderer.take() {
            old.destroy();
        }
        self.synced_mesh_revision = 0;
        self.synced_vertex_revision = 0;
        self.synced_texture_revisions.clear();

        let ctx = unsafe {
            DeviceContext::from_external(
                dev.instance,
                dev.physical,
                dev.device.clone(),
                dev.graphics_queue_family,
            )
        };

        let mut renderer = PbrRenderer::new_with_submit(
            ctx,
            ViewportColorSpace::SrgbEncodedUnorm8.vk_format(),
            &mut |record| {
                dev.with_single_time_cmd(|_device, cmd| {
                    record(cmd);
                    Ok(())
                })
                .map_err(map_gpu_to_render_error)
            },
        )
        .map_err(map_render_error)?;

        // 从 CPU 影子状态提取快照，避免持锁期间执行 Vulkan 上传。
        let (textures_snapshot, mesh_snapshot, mesh_rev, vert_snapshot, vert_rev) = {
            let state = self.state.lock().expect("host scene lock poisoned");
            let textures: Vec<(u32, u64, TextureRgba8)> = state
                .textures
                .iter()
                .map(|(&id, entry)| (id, entry.revision, entry.data.clone()))
                .collect();
            (
                textures,
                state.mesh.clone(),
                state.mesh_revision,
                state.latest_vertex_update.clone(),
                state.vertex_revision,
            )
        };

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

        let vram = renderer.vram_bytes();
        self.renderer = Some(renderer);

        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.diagnostics.attach_count = state.diagnostics.attach_count.saturating_add(1);
        state.diagnostics.last_vram_bytes = vram;
        Ok(())
    }

    fn on_detach(&mut self, _dev: &ViewportDeviceContext<'_>) {
        if let Some(mut renderer) = self.renderer.take() {
            renderer.destroy();
        }
        self.synced_mesh_revision = 0;
        self.synced_vertex_revision = 0;
        self.synced_texture_revisions.clear();

        let mut state = self.state.lock().expect("host scene lock poisoned");
        state.diagnostics.detach_count = state.diagnostics.detach_count.saturating_add(1);
        state.diagnostics.last_vram_bytes = 0;
    }

    fn vram_bytes(&self) -> u64 {
        self.renderer.as_ref().map_or(0, PbrRenderer::vram_bytes)
    }

    fn pre_render(&mut self, ctx: &ViewportPrePassContext<'_>) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        if ctx.extent.0 == 0 || ctx.extent.1 == 0 {
            return;
        }

        renderer.set_frame_generation(ctx.frame.frame_index, ctx.frame.completed_generation);

        let (pending_textures, pending_mesh, mesh_rev, pending_vertices, vert_rev, render_input) = {
            let state = self.state.lock().expect("host scene lock poisoned");
            let mut textures = Vec::new();
            for (&tex_id, entry) in &state.textures {
                if self.synced_texture_revisions.get(&tex_id).copied() != Some(entry.revision) {
                    textures.push((tex_id, entry.revision, entry.data.clone()));
                }
            }
            let mesh_change = if state.mesh_revision != self.synced_mesh_revision {
                Some(state.mesh.clone())
            } else {
                None
            };
            let vert_change = if state.vertex_revision != self.synced_vertex_revision {
                state.latest_vertex_update.clone()
            } else {
                None
            };

            let camera = state
                .camera_override
                .unwrap_or_else(|| camera_state_from_viewport_camera(&ctx.desc.camera));
            let render_scale = state
                .render_scale_override
                .unwrap_or_else(|| ctx.desc.clamped_render_scale());
            let requested_msaa = state
                .requested_msaa_override
                .unwrap_or_else(|| state.quality_tier.msaa_samples());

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
            };
            (
                textures,
                mesh_change,
                state.mesh_revision,
                vert_change,
                state.vertex_revision,
                input,
            )
        };

        for (tex_id, tex_rev, tex_data) in pending_textures {
            if renderer
                .upload_texture_on_cmd(ctx.cmd, tex_id, &tex_data)
                .is_ok()
            {
                self.synced_texture_revisions.insert(tex_id, tex_rev);
            }
        }

        if let Some(maybe_mesh) = pending_mesh {
            match maybe_mesh {
                Some(mesh) => {
                    if renderer.upload_mesh(mesh).is_ok() {
                        self.synced_mesh_revision = mesh_rev;
                    }
                }
                None => {
                    renderer.clear_mesh();
                    self.synced_mesh_revision = mesh_rev;
                }
            }
        }

        if let Some(update) = pending_vertices
            && renderer.update_frame_vertices(&update).is_ok()
        {
            self.synced_vertex_revision = vert_rev;
        }

        self.last_exposure = render_input.lighting.exposure;
        if renderer.pre_render(ctx.cmd, &render_input).is_ok() {
            let vram = renderer.vram_bytes();
            let shadow_res = renderer.shadow_map_resolution();
            let hdr_extent = renderer.hdr_extent();
            let mut state = self.state.lock().expect("host scene lock poisoned");
            state.diagnostics.last_vram_bytes = vram;
            state.diagnostics.last_shadow_resolution = shadow_res;
            state.diagnostics.last_hdr_extent = hdr_extent;
        }
    }

    fn record_pass(&mut self, ctx: &ViewportPassContext<'_>) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        if ctx.extent.0 == 0 || ctx.extent.1 == 0 {
            return;
        }

        let extent = vk::Extent2D {
            width: ctx.extent.0,
            height: ctx.extent.1,
        };
        let draw_res = renderer.record_tonemap_draw_in_active_pass(
            ctx.cmd,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count.vk_sample_count(),
            extent,
            self.last_exposure,
        );
        if draw_res.is_ok() {
            let mut state = self.state.lock().expect("host scene lock poisoned");
            state.diagnostics.rendered_frames = state.diagnostics.rendered_frames.saturating_add(1);
        }
    }
}

/// 将 `unbound-gpu` 的轨道相机 [`ViewportCamera3D`] 转换为 `unbound-3d-core` 的 [`CameraState`]。
#[must_use]
pub fn camera_state_from_viewport_camera(cam: &ViewportCamera3D) -> CameraState {
    let (_, up, _) = cam.basis_vectors();
    let fov_y = if cam.fov_y_rad.is_finite() {
        cam.fov_y_rad.clamp(0.05, core::f32::consts::PI - 0.05)
    } else {
        core::f32::consts::FRAC_PI_4
    };
    let projection = match cam.projection {
        ProjectionMode::Perspective => CameraProjection::Perspective { fov_y_rad: fov_y },
        ProjectionMode::Orthographic => {
            let safe_dist = if cam.distance.is_finite() && cam.distance > 1e-4 {
                cam.distance
            } else {
                3.5
            };
            CameraProjection::Orthographic {
                half_height: (safe_dist * (fov_y * 0.5).tan()).max(1e-3),
            }
        }
    };
    CameraState {
        position: cam.eye_position(),
        target: cam.target,
        up,
        near: cam.near,
        far: cam.far,
        projection,
    }
}

/// 将 `unbound-gpu` 轻量着色模式 [`MeshShadingMode`] 映射至 `unbound-3d-core` 的 [`DebugShadingMode`]。
#[must_use]
pub const fn debug_mode_from_mesh_shading(mode: MeshShadingMode) -> DebugShadingMode {
    match mode {
        MeshShadingMode::SolidLit => DebugShadingMode::SolidLit,
        MeshShadingMode::Faceted => DebugShadingMode::Faceted,
        MeshShadingMode::Normals => DebugShadingMode::Normals,
        MeshShadingMode::Wireframe => DebugShadingMode::Wireframe,
        MeshShadingMode::SolidWithWireframe => DebugShadingMode::SolidWithWireframe,
        MeshShadingMode::PointCloud => DebugShadingMode::PointCloud,
    }
}

/// 将 `unbound-gpu` 上轴约定 [`ViewportUpAxis`] 映射至 `unbound-3d-render` 的 [`UpAxis`]。
#[must_use]
pub const fn up_axis_from_viewport_up_axis(axis: ViewportUpAxis) -> UpAxis {
    match axis {
        ViewportUpAxis::YUp => UpAxis::YUp,
        ViewportUpAxis::ZUp => UpAxis::ZUp,
    }
}

/// 将 [`RenderError`] 映射为宿主 [`GpuError`]。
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
    use super::*;

    #[test]
    fn viewport_camera_conversion_preserves_perspective_and_orthographic_modes() {
        let mut cam = ViewportCamera3D {
            distance: 4.0,
            projection: ProjectionMode::Perspective,
            ..ViewportCamera3D::default()
        };
        let persp = camera_state_from_viewport_camera(&cam);
        assert!(matches!(
            persp.projection,
            CameraProjection::Perspective { .. }
        ));
        assert_eq!(persp.target, cam.target);
        assert_eq!(persp.position, cam.eye_position());

        cam.projection = ProjectionMode::Orthographic;
        let ortho = camera_state_from_viewport_camera(&cam);
        assert!(matches!(
            ortho.projection,
            CameraProjection::Orthographic { half_height } if half_height > 0.1
        ));
    }

    #[test]
    fn sync_from_viewport_3d_state_updates_shadow_camera_and_params() {
        let vp_id = ViewportId::new(9);
        let controller = Viewport3DHostController::new(vp_id);
        let mut vp_state = Viewport3DState::new(vp_id);
        vp_state.params.shading_mode = MeshShadingMode::Normals;
        vp_state.params.show_grid = true;
        vp_state.params.show_aabb = true;
        vp_state.params.up_axis = ViewportUpAxis::ZUp;
        vp_state.active_render_scale = 0.75;

        controller.sync_from_viewport_3d_state(&vp_state);
        let state = controller.state.lock().expect("lock");
        assert_eq!(state.debug_mode, DebugShadingMode::Normals);
        assert!(state.show_ground_grid);
        assert!(state.show_aabb_bounds);
        assert_eq!(state.up_axis, UpAxis::ZUp);
        assert_eq!(state.render_scale_override, Some(0.75));
        assert!(state.camera_override.is_some());
    }
}
