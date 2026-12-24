//! `unbound-3d-host`：`unbound-ui` `CustomViewportPass` v2 宿主桥接层。
//!
//! 负责将纯 Vulkan 1.3 PBR 渲染内核 [`PbrRenderer`] 无缝接入 `unbound-ui` 宿主帧管线：
//! - 通过线程安全的 [`Viewport3DHostController`]（别名 [`Scene3DHandle`]）维护权威 CPU 影子状态
//!   （网格、最新动画顶点、外部 RGBA8 纹理、光照、画质档位、阴影、调试模式、动态光栅态与辅助线框）；
//! - 仅消费 `unbound-3d-core` 单一事实源类型（不反向依赖任何 3D UI 套件）；
//! - 实现 [`CustomViewportPass`] v2 全部生命周期钩子（`on_attach`、`on_detach`、`vram_bytes`、
//!   `pre_render`、`record_pass`），遵循 `ViewportColorSpace::SrgbEncodedUnorm8` 与
//!   `RenderTargetMode::HostManaged` 契约；
//! - 通过 [`Viewport3DHostController::make_viewport_pass_factory`] /
//!   [`Viewport3DHostController::register_with_registrar`] 与 `UnboundApp::register_viewport_pass_factory`
//!   及 `AppRuntime::register_viewport_pass_factory` 无缝对接，在 `DeviceLost` 恢复时确定性释放旧资源
//!   并在新设备上完整重放 CPU 影子场景。

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use ash::vk;
pub use unbound_3d_core::{BoundsMode, Mat3x4, SkinVertex};
use unbound_3d_core::{
    CameraState, CullMode, DebugShadingMode, FrameVertexUpdate, FrontFace, LightingConfig,
    MeshData, OrbitCamera, RenderQualityTier, UpAxis,
};
pub use unbound_3d_render::{
    CullingDiagnostics, MeshId, RenderDiagnosticsSnapshot, RenderPassDiagnostics, RenderPassStatus,
    RenderResourceDiagnostics, SceneInstance,
};
use unbound_3d_render::{DeviceContext, PbrRenderer, RenderError, RenderPassInput, TextureRgba8};
use unbound_app::ViewportPassFactory;
use unbound_gpu::{
    CustomViewportPass, GpuError, RenderTargetMode, ViewportColorSpace, ViewportDeviceContext,
    ViewportId, ViewportPassContext, ViewportPrePassContext, ViewportRenderPassDesc,
};
use unbound_ui::desktop::ViewportPassRegistrar;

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
    data: Arc<TextureRgba8>,
    revision: u64,
}

#[derive(Clone)]
struct ShadowPoolMeshEntry {
    mesh: MeshData,
    mesh_revision: u64,
    latest_vertex_update: Option<Arc<FrameVertexUpdate>>,
    vertex_revision: u64,
}

struct HostSceneState {
    mesh: Option<MeshData>,
    mesh_revision: u64,
    latest_vertex_update: Option<Arc<FrameVertexUpdate>>,
    vertex_revision: u64,
    pool_meshes: BTreeMap<MeshId, ShadowPoolMeshEntry>,
    pool_mesh_revision_seq: u64,
    instances: Arc<Vec<SceneInstance>>,
    instances_revision: u64,
    skin_matrices: Arc<Vec<Mat3x4>>,
    skin_matrices_revision: u64,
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
    wireframe_color: [f32; 4],
    wireframe_opacity: f32,
    roughness_override: Option<f32>,
    metallic_override: Option<f32>,
    diagnostics: HostDiagnosticsSnapshot,
    last_render_diagnostics: RenderDiagnosticsSnapshot,
    last_error: Option<String>,
}

fn lock_state(state: &Mutex<HostSceneState>) -> std::sync::MutexGuard<'_, HostSceneState> {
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
            pool_meshes: BTreeMap::new(),
            pool_mesh_revision_seq: 0,
            instances: Arc::new(Vec::new()),
            instances_revision: 0,
            skin_matrices: Arc::new(Vec::new()),
            skin_matrices_revision: 0,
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
            wireframe_color: [0.10, 0.85, 0.95, 1.0],
            wireframe_opacity: 0.75,
            roughness_override: None,
            metallic_override: None,
            diagnostics: HostDiagnosticsSnapshot::default(),
            last_render_diagnostics: RenderDiagnosticsSnapshot::default(),
            last_error: None,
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
        let mut state = lock_state(&self.state);
        state.mesh = Some(mesh);
        state.mesh_revision = state.mesh_revision.wrapping_add(1);
        state.latest_vertex_update = None;
    }

    /// 清空当前视口网格。
    pub fn clear_mesh(&self) {
        let mut state = lock_state(&self.state);
        state.mesh = None;
        state.mesh_revision = state.mesh_revision.wrapping_add(1);
        state.latest_vertex_update = None;
    }

    /// 提交帧间动画顶点热更新（零重建 IBO，轮转 `vbo_ring`；同时保留最新帧快照供设备丢失重放）。
    pub fn update_frame_vertices(&self, update: FrameVertexUpdate) {
        let mut state = lock_state(&self.state);
        state.latest_vertex_update = Some(Arc::new(update));
        state.vertex_revision = state.vertex_revision.wrapping_add(1);
    }

    /// 向多物体网格池注册或替换指定 [`MeshId`] 的网格资产（存入 CPU 影子状态供 `DeviceLost` 重放）。
    pub fn set_pool_mesh(&self, mesh_id: MeshId, mesh: MeshData) {
        let mut state = lock_state(&self.state);
        state.pool_mesh_revision_seq = state.pool_mesh_revision_seq.wrapping_add(1);
        let rev = state.pool_mesh_revision_seq;
        state.pool_meshes.insert(
            mesh_id,
            ShadowPoolMeshEntry {
                mesh,
                mesh_revision: rev,
                latest_vertex_update: None,
                vertex_revision: 0,
            },
        );
    }

    /// 从多物体网格池移除指定 [`MeshId`] 的网格资产；若存在则返回 `true`。
    pub fn remove_pool_mesh(&self, mesh_id: MeshId) -> bool {
        let mut state = lock_state(&self.state);
        state.pool_meshes.remove(&mesh_id).is_some()
    }

    /// 清空多物体网格池中的全部网格资产。
    pub fn clear_pool_meshes(&self) {
        let mut state = lock_state(&self.state);
        state.pool_meshes.clear();
    }

    /// 对多物体网格池中指定 [`MeshId`] 的网格提交帧间动画顶点热更新。
    pub fn update_pool_mesh_vertices(&self, mesh_id: MeshId, update: FrameVertexUpdate) -> bool {
        let mut state = lock_state(&self.state);
        let Some(entry) = state.pool_meshes.get_mut(&mesh_id) else {
            return false;
        };
        entry.latest_vertex_update = Some(Arc::new(update));
        entry.vertex_revision = entry.vertex_revision.wrapping_add(1);
        true
    }

    /// 提交多物体 / GPU 实例化场景实例列表（非空时启用 BVH 视锥剔除与实例化合批渲染）。
    pub fn set_instances(&self, instances: Vec<SceneInstance>) {
        let mut state = lock_state(&self.state);
        state.instances = Arc::new(instances);
        state.instances_revision = state.instances_revision.wrapping_add(1);
    }

    /// 清空多物体实例列表（清空后若存在单物体网格则自动回退单物体兼容路径）。
    pub fn clear_instances(&self) {
        let mut state = lock_state(&self.state);
        state.instances = Arc::new(Vec::new());
        state.instances_revision = state.instances_revision.wrapping_add(1);
    }

    /// 提交本帧全局 SSBO 48B [`Mat3x4`] 骨骼矩阵池（存入 CPU 影子状态供 `DeviceLost` 重放）。
    pub fn set_skin_matrices(&self, matrices: Vec<Mat3x4>) {
        let mut state = lock_state(&self.state);
        state.skin_matrices = Arc::new(matrices);
        state.skin_matrices_revision = state.skin_matrices_revision.wrapping_add(1);
    }

    /// 清空全局骨骼矩阵池。
    pub fn clear_skin_matrices(&self) {
        let mut state = lock_state(&self.state);
        state.skin_matrices = Arc::new(Vec::new());
        state.skin_matrices_revision = state.skin_matrices_revision.wrapping_add(1);
    }

    /// 提交或替换指定逻辑 ID 的 RGBA8 纹理（可用于 PBR 贴图槽或单槽 `MatCap`）。
    pub fn upload_texture(&self, texture_id: u32, texture: TextureRgba8) {
        let mut state = lock_state(&self.state);
        state.texture_revision_seq = state.texture_revision_seq.wrapping_add(1);
        let rev = state.texture_revision_seq;
        state.textures.insert(
            texture_id,
            ShadowTextureEntry {
                data: Arc::new(texture),
                revision: rev,
            },
        );
    }

    /// 设置光照、环境与曝光配置。
    pub fn set_lighting(&self, lighting: LightingConfig) {
        let mut state = lock_state(&self.state);
        state.lighting = lighting;
    }

    /// 设置渲染画质档位（控制阴影分辨率与默认 MSAA 档位）。
    pub fn set_quality_tier(&self, tier: RenderQualityTier) {
        let mut state = lock_state(&self.state);
        state.quality_tier = tier;
    }

    /// 开关单向主光阴影贴图。
    pub fn set_shadows_enabled(&self, enabled: bool) {
        let mut state = lock_state(&self.state);
        state.shadows_enabled = enabled;
    }

    /// 切换调试着色模式（全 11 种诊断模式 + `MatCap`）。
    pub fn set_debug_mode(&self, mode: DebugShadingMode) {
        let mut state = lock_state(&self.state);
        state.debug_mode = mode;
    }

    /// 设置动态面剔除模式。
    pub fn set_cull_mode(&self, mode: CullMode) {
        let mut state = lock_state(&self.state);
        state.cull_mode = mode;
    }

    /// 设置动态正面绕序约定。
    pub fn set_front_face(&self, face: FrontFace) {
        let mut state = lock_state(&self.state);
        state.front_face = face;
    }

    /// 绑定或清空单槽 `MatCap` 纹理逻辑 ID（`None` 时使用内置程序化陶瓷球面 MatCap）。
    pub fn set_matcap_texture_id(&self, texture_id: Option<u32>) {
        let mut state = lock_state(&self.state);
        state.matcap_texture_id = texture_id;
    }

    /// 配置世界地面参考网格显隐、上轴方向与高程。
    pub fn set_ground_grid(&self, visible: bool, up_axis: UpAxis, elevation: f32) {
        let mut state = lock_state(&self.state);
        state.show_ground_grid = visible;
        state.up_axis = up_axis;
        state.ground_elevation = elevation;
    }

    /// 开关模型 AABB 包围盒框线叠加。
    pub fn set_aabb_bounds(&self, visible: bool) {
        let mut state = lock_state(&self.state);
        state.show_aabb_bounds = visible;
    }

    /// 设置 HDR 离屏背景清屏颜色（线性 RGBA）。
    pub fn set_clear_color(&self, clear_color: [f32; 4]) {
        let mut state = lock_state(&self.state);
        state.clear_color = clear_color;
    }

    /// 显式设置渲染相机状态快照（`None` 时回退至默认 [`CameraState`]）。
    pub fn set_camera(&self, camera: Option<CameraState>) {
        let mut state = lock_state(&self.state);
        state.camera_override = camera;
    }

    /// 从 [`OrbitCamera`] 单一事实源直接同步渲染相机快照与世界坐标系上轴。
    pub fn set_orbit_camera(&self, camera: &OrbitCamera) {
        let mut state = lock_state(&self.state);
        state.camera_override = Some(camera.to_camera_state());
        state.up_axis = camera.up_axis;
    }

    /// 显式覆盖内部 HDR 渲染缩放系数（`None` 时默认使用 `1.0`，不再回退读取宿主 `ViewportRenderPassDesc::render_scale`）。
    pub fn set_render_scale(&self, scale: Option<f32>) {
        let mut state = lock_state(&self.state);
        state.render_scale_override = scale;
    }

    /// 显式覆盖期望的 MSAA 采样数（`1` 或 `4`；`None` 时跟随画质档位默认采样数）。
    pub fn set_requested_msaa(&self, samples: Option<u32>) {
        let mut state = lock_state(&self.state);
        state.requested_msaa_override = samples;
    }

    /// 设置线框高亮颜色（线性 RGBA，同步至 `Wireframe` 与 `SolidWithWireframe` 管线）。
    pub fn set_wireframe_color(&self, color: [f32; 4]) {
        let mut state = lock_state(&self.state);
        state.wireframe_color = color.map(|c| {
            if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
    }

    /// 设置线框叠加不透明度（自动钳制至 `0.0..=1.0`）。
    pub fn set_wireframe_opacity(&self, opacity: f32) {
        let mut state = lock_state(&self.state);
        state.wireframe_opacity = if opacity.is_finite() {
            opacity.clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    /// 设置或清除全局 PBR 粗糙度调试覆盖（`None` 回退网格原生材质，`Some(r)` 钳制至 `0.04..=1.0`）。
    pub fn set_roughness_override(&self, roughness: Option<f32>) {
        let mut state = lock_state(&self.state);
        state.roughness_override = roughness
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.04, 1.0));
    }

    /// 设置或清除全局 PBR 金属度调试覆盖（`None` 回退网格原生材质，`Some(m)` 钳制至 `0.0..=1.0`）。
    pub fn set_metallic_override(&self, metallic: Option<f32>) {
        let mut state = lock_state(&self.state);
        state.metallic_override = metallic
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 1.0));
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
            synced_pool_meshes: BTreeMap::new(),
            synced_instances_revision: 0,
            synced_skin_matrices_revision: 0,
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
        lock_state(&self.state).diagnostics
    }

    /// 读取最近一帧由 Render Graph 导出的纯数据可序列化渲染诊断快照。
    #[must_use]
    pub fn render_diagnostics(&self) -> RenderDiagnosticsSnapshot {
        lock_state(&self.state).last_render_diagnostics.clone()
    }

    /// 读取最近一次在 `pre_render` 或 `record_pass` 中捕获的渲染或上传错误（无错误时返回 `None`）。
    #[must_use]
    pub fn last_error(&self) -> Option<String> {
        lock_state(&self.state).last_error.clone()
    }

    /// 清空已记录的最近一次桥接错误。
    pub fn clear_last_error(&self) {
        lock_state(&self.state).last_error = None;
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
    synced_pool_meshes: BTreeMap<MeshId, (u64, u64)>,
    synced_instances_revision: u64,
    synced_skin_matrices_revision: u64,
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
        let state = lock_state(&self.state);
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
        self.synced_pool_meshes.clear();
        self.synced_instances_revision = 0;
        self.synced_skin_matrices_revision = 0;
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

        // 从 CPU 影子状态提取零拷贝纹理/顶点/实例句柄快照，避免持锁期间执行 Vulkan 上传。
        let (
            textures_snapshot,
            mesh_snapshot,
            mesh_rev,
            vert_snapshot,
            vert_rev,
            pool_meshes_snapshot,
            instances_snapshot,
            instances_rev,
            skin_matrices_snapshot,
            skin_matrices_rev,
        ) = {
            let state = lock_state(&self.state);
            let textures: Vec<(u32, u64, Arc<TextureRgba8>)> = state
                .textures
                .iter()
                .map(|(&id, entry)| (id, entry.revision, Arc::clone(&entry.data)))
                .collect();
            let pool_meshes: Vec<(MeshId, ShadowPoolMeshEntry)> = state
                .pool_meshes
                .iter()
                .map(|(&id, entry)| (id, entry.clone()))
                .collect();
            (
                textures,
                state.mesh.clone(),
                state.mesh_revision,
                state.latest_vertex_update.as_ref().map(Arc::clone),
                state.vertex_revision,
                pool_meshes,
                Arc::clone(&state.instances),
                state.instances_revision,
                Arc::clone(&state.skin_matrices),
                state.skin_matrices_revision,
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
        if !instances_snapshot.is_empty() {
            renderer.set_instances(&instances_snapshot);
        }
        self.synced_instances_revision = instances_rev;
        if !skin_matrices_snapshot.is_empty() {
            renderer.set_skin_matrices(&skin_matrices_snapshot);
        }
        self.synced_skin_matrices_revision = skin_matrices_rev;

        let vram = renderer.vram_bytes();
        self.renderer = Some(renderer);

        let mut state = lock_state(&self.state);
        state.diagnostics.attach_count = state.diagnostics.attach_count.saturating_add(1);
        state.diagnostics.last_vram_bytes = vram;
        state.last_error = None;
        Ok(())
    }

    fn on_detach(&mut self, _dev: &ViewportDeviceContext<'_>) {
        if let Some(mut renderer) = self.renderer.take() {
            renderer.destroy();
        }
        self.synced_mesh_revision = 0;
        self.synced_vertex_revision = 0;
        self.synced_pool_meshes.clear();
        self.synced_instances_revision = 0;
        self.synced_skin_matrices_revision = 0;
        self.synced_texture_revisions.clear();

        let mut state = lock_state(&self.state);
        state.diagnostics.detach_count = state.diagnostics.detach_count.saturating_add(1);
        state.diagnostics.last_vram_bytes = 0;
        state.last_render_diagnostics = RenderDiagnosticsSnapshot::default();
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

        let (
            pending_textures,
            pending_mesh,
            mesh_rev,
            pending_vertices,
            vert_rev,
            removed_pool_meshes,
            pending_pool_meshes,
            pending_pool_vertices,
            pending_instances,
            pending_skin_matrices,
            render_input,
        ) = {
            let state = lock_state(&self.state);
            let mut textures = Vec::new();
            for (&tex_id, entry) in &state.textures {
                if self.synced_texture_revisions.get(&tex_id).copied() != Some(entry.revision) {
                    textures.push((tex_id, entry.revision, Arc::clone(&entry.data)));
                }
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

            let removed_pools: Vec<MeshId> = self
                .synced_pool_meshes
                .keys()
                .copied()
                .filter(|id| !state.pool_meshes.contains_key(id))
                .collect();
            let mut pool_uploads = Vec::new();
            let mut pool_vert_updates = Vec::new();
            for (&mesh_id, entry) in &state.pool_meshes {
                match self.synced_pool_meshes.get(&mesh_id).copied() {
                    Some((synced_mrev, synced_vrev)) if synced_mrev == entry.mesh_revision => {
                        if synced_vrev != entry.vertex_revision
                            && let Some(update) = entry.latest_vertex_update.as_ref()
                        {
                            pool_vert_updates.push((
                                mesh_id,
                                entry.mesh_revision,
                                entry.vertex_revision,
                                Arc::clone(update),
                            ));
                        }
                    }
                    _ => {
                        pool_uploads.push((mesh_id, entry.clone()));
                    }
                }
            }
            let instances_change = if state.instances_revision != self.synced_instances_revision {
                Some((Arc::clone(&state.instances), state.instances_revision))
            } else {
                None
            };
            let skin_matrices_change =
                if state.skin_matrices_revision != self.synced_skin_matrices_revision {
                    Some((
                        Arc::clone(&state.skin_matrices),
                        state.skin_matrices_revision,
                    ))
                } else {
                    None
                };

            let camera = state.camera_override.unwrap_or_default();
            let render_scale = state
                .render_scale_override
                .filter(|scale| scale.is_finite() && *scale > 0.0)
                .unwrap_or(1.0);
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
                roughness_override: state.roughness_override,
                metallic_override: state.metallic_override,
                wireframe_color: state.wireframe_color,
                wireframe_opacity: state.wireframe_opacity,
            };
            (
                textures,
                mesh_change,
                state.mesh_revision,
                vert_change,
                state.vertex_revision,
                removed_pools,
                pool_uploads,
                pool_vert_updates,
                instances_change,
                skin_matrices_change,
                input,
            )
        };

        let mut frame_error: Option<String> = None;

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
            if instances.is_empty() {
                renderer.clear_instances();
            } else {
                renderer.set_instances(&instances);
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
                let vram = renderer.vram_bytes();
                let shadow_res = renderer.shadow_map_resolution();
                let hdr_extent = renderer.hdr_extent();
                let render_diag = renderer.diagnostics_snapshot().clone();
                let mut state = lock_state(&self.state);
                state.diagnostics.last_vram_bytes = vram;
                state.diagnostics.last_shadow_resolution = shadow_res;
                state.diagnostics.last_hdr_extent = hdr_extent;
                state.last_render_diagnostics = render_diag;
                if let Some(err) = frame_error {
                    state.last_error = Some(err);
                }
            }
            Err(err) => {
                let mut state = lock_state(&self.state);
                state.last_error = Some(format!("pre_render failed: {err}"));
            }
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
    use unbound_3d_core::{CameraProjection, ProjectionMode};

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

        // 模拟其他线程持锁 panic 导致 Mutex 中毒后，控制器读写仍应平滑恢复而非级联 panic。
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
            let state = lock_state(&controller.state);
            assert_eq!(state.pool_meshes.len(), 2);
            assert_eq!(state.instances.len(), 2);
            assert_eq!(state.instances_revision, 1);
            assert_eq!(state.pool_meshes[&mesh_a].vertex_revision, 1);
        }

        assert!(controller.remove_pool_mesh(mesh_b));
        assert!(!controller.remove_pool_mesh(mesh_b));
        controller.clear_instances();
        controller.clear_pool_meshes();

        {
            let state = lock_state(&controller.state);
            assert!(state.pool_meshes.is_empty());
            assert!(state.instances.is_empty());
            assert_eq!(state.instances_revision, 2);
        }
    }
}
