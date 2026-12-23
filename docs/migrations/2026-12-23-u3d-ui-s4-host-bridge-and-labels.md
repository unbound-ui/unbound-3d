---
id: 2026-12-23-u3d-ui-s4-host-bridge-and-labels
kind: breaking
crates:
  - unbound-3d-ui
  - unbound-3d-host
adrs: []
summary: 补齐 sync_state_to_host_controller 线框/材质覆盖同步与标签结构体新字段（BG-01..BG-10）。
verification:
  - just check
  - cargo nextest run -p unbound-3d-ui -p unbound-3d-sandbox
---

# `unbound-3d-ui` S1–S4 Host Bridge & Label Struct Additions

- **Scope**: `crates/unbound-3d-ui` (`host_bridge.rs`, `viewport_3d_toolbar.rs`, `viewport_3d_camera_inspector.rs`, `light_direction_pad_3d.rs`, `state.rs`, `controller.rs`)
- **Related Issue**: `#117` / `#121` / `#123`

## Summary of Changes

1. **`sync_state_to_host_controller` (`host_bridge.rs`)**
   - Now synchronizes `wireframe_color`, `wireframe_opacity`, `roughness_override`, and `metallic_override` from `Viewport3DDisplaySettings` to `Viewport3DHostController` (`BG-01`).
2. **Label structs extended with new fields (`BG-02`, `BG-04`, `BG-07`, `BG-10`)**
   - `Viewport3DToolbarLabels`: added `shading_picker_label`, `shading_prev`, `shading_next`.
   - `Viewport3DCameraInspectorLabels`: added `reset_camera`, `clip_clamp_near_warning`, `clip_clamp_far_warning`, `unit_deg`, `not_available`.
   - `LightDirectionPad3DLabels`: added `key_light_intensity`, `key_light_color`, `azimuth`, `elevation`, `clear_override`, `overridden_badge`, `reset_lighting`, `reset_material`, `native_value`, `unit_deg`.
   - Downstream callers constructing these structs directly should populate every new field.
3. **Undo/Redo, Escape rollback & shortcut scoping (`BG-03`, `BG-09`)**
   - `Viewport3DState` adds `snapshot`, `restore_snapshot`, `begin_edit_gesture`, `commit_edit_gesture`, `cancel_edit_gesture`, `undo`, `redo`, and `handle_escape`.
   - `controller` adds `translate_viewport_shortcut_with_state` and `translate_viewport_shortcut_with_scope` (3 args: `key`, `modifiers`, `text_input_focused`).
