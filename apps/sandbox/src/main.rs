//! `unbound-3d-sandbox`：基于 `unbound-3d-host` + `unbound-ui` 的交互式 3D PBR 展台示例应用。
//!
//! 展示完整引擎能力闭环：
//! - Vulkan 1.3 PBR + 程序化棚拍 IBL + ACES Filmic 色调映射；
//! - 3 档画质与主光阴影切换（`Preview` / `Studio` 1024² / `Ultra` 2048²）；
//! - 全套 11 种调试着色模式 + 单槽 `MatCap`；
//! - 帧间动画顶点热更新（`FrameVertexUpdate` 零重建 IBO）；
//! - 动态光栅化状态（`CullMode` / `FrontFace`）与地面网格 / AABB 框线叠加；
//! - 通过 `UnboundApp::register_viewport_pass_factory` 自动接入 `DeviceLost` 恢复闭环。

use std::f32::consts::PI;

use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, DebugShadingMode, FrameVertexUpdate, FrontFace,
    LightingConfig, MeshData, PbrMaterial, PbrVertex, RenderQualityTier, Submesh, TextureSlot,
    generate_tangents,
};
use unbound_3d_host::Viewport3DHostController;
use unbound_3d_render::{TextureRgba8, UpAxis};
use unbound_app::Viewport3DState;
use unbound_gpu::ViewportId;
use unbound_ui::{
    AppConfig, AppContext, Modifiers, PlatformKey, Rect, Token, UiCanvas, UnboundApp, Vec2,
    ViewportPassRegistrar, run_app,
};

const SANDBOX_VIEWPORT_ID: ViewportId = ViewportId::new(1);
const SIDEBAR_WIDTH: f32 = 260.0;

struct SandboxApp {
    controller: Viewport3DHostController,
    viewport_state: Viewport3DState,
    base_positions: Vec<[f32; 3]>,
    base_normals: Vec<[f32; 3]>,
    debug_mode_index: usize,
    quality_tier: RenderQualityTier,
    shadows_enabled: bool,
    cull_mode: CullMode,
    front_face: FrontFace,
    show_grid: bool,
    show_aabb: bool,
    animate_vertices: bool,
    anim_phase: f32,
}

impl SandboxApp {
    fn new() -> Self {
        let controller = Viewport3DHostController::new(SANDBOX_VIEWPORT_ID)
            .with_debug_label("unbound-3d-sandbox-viewport");
        let mut viewport_state = Viewport3DState::new(SANDBOX_VIEWPORT_ID);
        viewport_state.params.show_grid = true;
        viewport_state.params.show_aabb = true;

        let mesh = build_showcase_scene();
        let base_positions: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.position).collect();
        let base_normals: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.normal).collect();

        controller.upload_texture(1, build_albedo_checker(64));
        controller.set_mesh(mesh);
        controller.set_lighting(LightingConfig::default());
        controller.set_quality_tier(RenderQualityTier::Studio);
        controller.set_shadows_enabled(true);
        controller.set_ground_grid(true, UpAxis::YUp, -1.0);
        controller.set_aabb_bounds(true);
        controller.set_camera(Some(CameraState {
            position: [0.0, 1.2, 3.6],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 100.0,
            projection: CameraProjection::Perspective {
                fov_y_rad: 45.0_f32.to_radians(),
            },
        }));

        Self {
            controller,
            viewport_state,
            base_positions,
            base_normals,
            debug_mode_index: 0,
            quality_tier: RenderQualityTier::Studio,
            shadows_enabled: true,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            show_grid: true,
            show_aabb: true,
            animate_vertices: true,
            anim_phase: 0.0,
        }
    }

    fn current_debug_mode(&self) -> DebugShadingMode {
        DebugShadingMode::ALL[self.debug_mode_index % DebugShadingMode::ALL.len()]
    }

    fn cycle_debug_mode(&mut self) {
        self.debug_mode_index = (self.debug_mode_index + 1) % DebugShadingMode::ALL.len();
        self.controller.set_debug_mode(self.current_debug_mode());
    }

    fn cycle_quality_tier(&mut self) {
        self.quality_tier = match self.quality_tier {
            RenderQualityTier::Preview => RenderQualityTier::Studio,
            RenderQualityTier::Studio => RenderQualityTier::Ultra,
            RenderQualityTier::Ultra => RenderQualityTier::Preview,
        };
        self.controller.set_quality_tier(self.quality_tier);
    }

    fn toggle_shadows(&mut self) {
        self.shadows_enabled = !self.shadows_enabled;
        self.controller.set_shadows_enabled(self.shadows_enabled);
    }

    fn cycle_cull_mode(&mut self) {
        self.cull_mode = match self.cull_mode {
            CullMode::Back => CullMode::Front,
            CullMode::Front => CullMode::None,
            CullMode::None => CullMode::Back,
        };
        self.controller.set_cull_mode(self.cull_mode);
    }

    fn toggle_front_face(&mut self) {
        self.front_face = match self.front_face {
            FrontFace::CounterClockwise => FrontFace::Clockwise,
            FrontFace::Clockwise => FrontFace::CounterClockwise,
        };
        self.controller.set_front_face(self.front_face);
    }

    fn toggle_grid(&mut self) {
        self.show_grid = !self.show_grid;
        self.viewport_state.params.show_grid = self.show_grid;
        self.controller
            .set_ground_grid(self.show_grid, UpAxis::YUp, -1.0);
    }

    fn toggle_aabb(&mut self) {
        self.show_aabb = !self.show_aabb;
        self.viewport_state.params.show_aabb = self.show_aabb;
        self.controller.set_aabb_bounds(self.show_aabb);
    }

    fn step_vertex_animation(&mut self, dt_rad: f32) {
        if !self.animate_vertices || self.base_positions.is_empty() {
            return;
        }
        self.anim_phase += dt_rad;
        let pulse = 1.0 + 0.08 * self.anim_phase.sin();
        let animated: Vec<[f32; 3]> = self
            .base_positions
            .iter()
            .zip(self.base_normals.iter())
            .map(|(p, n)| {
                let wave = 0.04 * (p[1] * 4.0 + self.anim_phase).sin();
                [
                    p[0] * pulse + n[0] * wave,
                    p[1] + n[1] * wave,
                    p[2] * pulse + n[2] * wave,
                ]
            })
            .collect();
        self.controller
            .update_frame_vertices(FrameVertexUpdate::new(animated));
    }
}

impl UnboundApp for SandboxApp {
    fn title(&self) -> &str {
        "Unbound 3D Sandbox"
    }

    fn subtitle(&self) -> &str {
        "Vulkan 1.3 PBR / IBL / Shadows / Debug Modes"
    }

    fn register_viewport_pass_factory(&mut self, registrar: &mut ViewportPassRegistrar) {
        self.controller.register_with_registrar(registrar);
    }

    fn draw(&mut self, ctx: &AppContext, canvas: &mut UiCanvas<'_>) {
        let content = ctx.content_rect();
        let sidebar = Rect::new(
            content.origin.x,
            content.origin.y,
            SIDEBAR_WIDTH.min(content.size.x),
            content.size.y,
        );
        canvas.rect(sidebar, 0.0, Token::SURFACE_RAISED);

        let diag = self.controller.diagnostics();
        let lines = [
            "Unbound 3D Showcase".to_owned(),
            format!("Mode [M]: {:?}", self.current_debug_mode()),
            format!("Tier [Q]: {:?}", self.quality_tier),
            format!(
                "Shadows [S]: {} ({}px)",
                if self.shadows_enabled { "ON" } else { "OFF" },
                diag.last_shadow_resolution
            ),
            format!("Cull [C]: {:?}", self.cull_mode),
            format!("FrontFace [F]: {:?}", self.front_face),
            format!("Grid [G]: {}", if self.show_grid { "ON" } else { "OFF" }),
            format!("AABB [B]: {}", if self.show_aabb { "ON" } else { "OFF" }),
            format!(
                "Anim [Space]: {}",
                if self.animate_vertices {
                    "RUN"
                } else {
                    "PAUSE"
                }
            ),
            format!("VRAM: {} KB", diag.last_vram_bytes / 1024),
            format!("Frames: {}", diag.rendered_frames),
        ];

        for (idx, line) in lines.iter().enumerate() {
            let y = content.origin.y + 18.0 + (idx as f32) * 24.0;
            let color = if idx == 0 {
                Token::TEXT_PRIMARY
            } else {
                Token::TEXT_SECONDARY
            };
            canvas.text(Vec2::new(16.0, y), line, 13.0, color);
        }

        if self.animate_vertices {
            self.step_vertex_animation(0.05);
        }
    }

    fn on_key(&mut self, ctx: &mut AppContext, key: &PlatformKey, _mods: Modifiers, _repeat: bool) {
        match key {
            PlatformKey::Character(ref ch) if ch.eq_ignore_ascii_case("m") => {
                self.cycle_debug_mode();
                ctx.invalidate();
            }
            PlatformKey::Character(ref ch) if ch.eq_ignore_ascii_case("q") => {
                self.cycle_quality_tier();
                ctx.invalidate();
            }
            PlatformKey::Character(ref ch) if ch.eq_ignore_ascii_case("s") => {
                self.toggle_shadows();
                ctx.invalidate();
            }
            PlatformKey::Character(ref ch) if ch.eq_ignore_ascii_case("c") => {
                self.cycle_cull_mode();
                ctx.invalidate();
            }
            PlatformKey::Character(ref ch) if ch.eq_ignore_ascii_case("f") => {
                self.toggle_front_face();
                ctx.invalidate();
            }
            PlatformKey::Character(ref ch) if ch.eq_ignore_ascii_case("g") => {
                self.toggle_grid();
                ctx.invalidate();
            }
            PlatformKey::Character(ref ch) if ch.eq_ignore_ascii_case("b") => {
                self.toggle_aabb();
                ctx.invalidate();
            }
            PlatformKey::Named(ref name) if name == "Space" => {
                self.animate_vertices = !self.animate_vertices;
                ctx.invalidate();
            }
            PlatformKey::Character(ref ch) if ch == " " => {
                self.animate_vertices = !self.animate_vertices;
                ctx.invalidate();
            }
            _ => {}
        }
    }
}

fn build_showcase_scene() -> MeshData {
    let stacks = 20_u32;
    let slices = 32_u32;
    let radius = 0.95_f32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=stacks {
        let v = (i as f32) / (stacks as f32);
        let phi = v * PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for j in 0..=slices {
            let u = (j as f32) / (slices as f32);
            let theta = u * 2.0 * PI;
            let nx = sin_phi * theta.cos();
            let ny = cos_phi;
            let nz = sin_phi * theta.sin();
            vertices.push(
                PbrVertex::new([nx * radius, ny * radius, nz * radius], [nx, ny, nz])
                    .with_uv0([u, v])
                    .with_color([1.0, 0.92, 0.85]),
            );
        }
    }

    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + (j + 1);
            let d = i * stride + (j + 1);
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }

    generate_tangents(&mut vertices, &indices);
    let mat = PbrMaterial::default()
        .with_base_color([0.96, 0.78, 0.48, 1.0])
        .with_metallic(0.65)
        .with_roughness(0.28)
        .with_base_color_texture(TextureSlot::srgb(1));

    let submeshes = vec![Submesh::new(0, indices.len() as u32, 0)];
    MeshData::new(vertices, indices, submeshes, vec![mat])
}

fn build_albedo_checker(size: u32) -> TextureRgba8 {
    let mut pixels = vec![0_u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let tile = ((x / 8) + (y / 8)) % 2 == 0;
            if tile {
                pixels[idx..idx + 4].copy_from_slice(&[235, 228, 215, 255]);
            } else {
                pixels[idx..idx + 4].copy_from_slice(&[72, 130, 196, 255]);
            }
        }
    }
    TextureRgba8::new(size, size, pixels).expect("valid albedo checker texture")
}

fn main() {
    let config = AppConfig {
        title: "Unbound 3D Sandbox".to_owned(),
        width: 1280,
        height: 800,
        ..AppConfig::default()
    };
    if let Err(err) = run_app(config, SandboxApp::new()) {
        eprintln!("unbound-3d-sandbox exited with error: {err}");
    }
}

#[cfg(test)]
mod tests {
    use unbound_ui::collect_app_viewport_pass_factories;

    use super::*;

    #[test]
    fn sandbox_app_initializes_scene_and_registers_viewport_pass_factory() {
        let mut app = SandboxApp::new();
        assert!(!app.base_positions.is_empty());
        assert_eq!(app.base_positions.len(), app.base_normals.len());

        let factories = collect_app_viewport_pass_factories(&mut app);
        assert_eq!(factories.len(), 1);
        let pass = factories[0]();
        assert_eq!(pass.viewport_id(), SANDBOX_VIEWPORT_ID);
    }

    #[test]
    fn sandbox_app_cycles_modes_tiers_and_steps_animation_cleanly() {
        let mut app = SandboxApp::new();
        let initial_mode = app.current_debug_mode();
        app.cycle_debug_mode();
        assert_ne!(app.current_debug_mode(), initial_mode);

        app.cycle_quality_tier();
        assert_eq!(app.quality_tier, RenderQualityTier::Ultra);
        app.cycle_quality_tier();
        assert_eq!(app.quality_tier, RenderQualityTier::Preview);

        app.toggle_shadows();
        assert!(!app.shadows_enabled);

        app.cycle_cull_mode();
        assert_eq!(app.cull_mode, CullMode::Front);
        app.toggle_front_face();
        assert_eq!(app.front_face, FrontFace::Clockwise);

        app.step_vertex_animation(0.25);
        assert!(app.anim_phase > 0.0);
    }
}
