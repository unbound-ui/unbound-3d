# unbound-3d

面向 `unbound-ui` 生态的独立跨平台 Rust + Vulkan 1.3 3D 渲染引擎工作区。

## 工作区规划

- `crates/unbound-3d-core`：纯 CPU 数据模型、PBR 材质、光照、画质档位与包围体（零 Vulkan 依赖）。
- `crates/unbound-3d-render`（后续迭代）：Vulkan 1.3 渲染内核与无头回归测试支持。
- `crates/unbound-3d-host`（后续迭代）：对接 `unbound-ui` 宿主视口契约的薄桥接层。
- `apps/sandbox`（后续迭代）：3D 交互演示与视觉回归展台。

## 工具链与门禁

- Rust `nightly` · `edition = "2024"` · `cargo-nextest`
- CI 与提交门禁由 `.github/workflows/gate.yml` 与 `.github/workflows/ci.yml` 托管。
