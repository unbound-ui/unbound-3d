//! Slang 异步依赖图热重载与 `ShaderPipelineCache` 安全 PSO 热替换集成测试。
//!
//! 覆盖验收项：
//! 1. 修改 `unbound/*.slang` 共享模块或传递 `#include` 头文件时，依赖图仅触发实际引用该模块的
//!    入口着色器重编，不误触发无关着色器；
//! 2. 后台编译线程异步执行 `slangc`，主线程 `notify_paths_changed` / `poll_async_results`
//!    严格零阻塞，并输出结构化 `ShaderHotReloadStatus`（版本号、耗时、最后一次错误诊断）；
//! 3. 注入 Slang 语法错误或破坏性反射布局变更时，热重载与 `ShaderPipelineCache` 自动保留
//!    上一版有效 `vk::Pipeline`（零黑屏、零崩溃、零 VVL 报错），修复后自动恢复；
//! 4. 成功热替换后旧 `vk::Pipeline` 进入 Fence 延迟释放队列：Fence 未触发前不提前销毁，
//!    Fence 触发后经 `reclaim_retired_pipelines` 安全释放且零泄漏。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use unbound_3d_core::{CullMode, FrontFace};
use unbound_3d_render::shader_pipeline::{
    PipelineHotSwapError, validate_reflection_layout_compatibility,
};
use unbound_3d_render::shader_toolchain::{
    DiagnosticSeverity, SPIRV_MAGIC_NUMBER, ShaderHotReloader, ShaderReloadEvent,
    ShaderReloadPolicy, ShaderToolchainError, ShaderWatchSpec, SlangOptimizationLevel,
    SlangcToolchain, resolve_transitive_dependencies, spirv_words_to_bytes, stage_mask_for,
};
use unbound_3d_render::{
    BlendState, CanvasFormat, DepthState, GraphicsPipelineDesc, HeadlessDevice, PolygonMode,
    PrimitiveTopology, ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineCache,
    ShaderPipelineDesc, ShaderReflectionDesc, ShaderStage, StencilState, VertexInputLayout,
    build_pipeline_layout,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "unbound_3d_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&path).expect("create test temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// 经 `spirv-val --target-env vulkan1.3` 校验的最小全屏三角形顶点着色器（入口 `main`）。
const FULLSCREEN_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x00000030, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001f, 0x00000029,
    0x0000002c, 0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00050048, 0x0000001d, 0x00000000,
    0x0000000b, 0x00000000, 0x00050048, 0x0000001d, 0x00000001, 0x0000000b, 0x00000001, 0x00050048,
    0x0000001d, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000001d, 0x00000003, 0x0000000b,
    0x00000004, 0x00030047, 0x0000001d, 0x00000002, 0x00040047, 0x00000029, 0x0000001e, 0x00000000,
    0x00050048, 0x0000002a, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000002a, 0x00000002,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e, 0x00000001,
    0x00020014, 0x0000000f, 0x0004002b, 0x00000006, 0x00000011, 0x40400000, 0x0004002b, 0x00000006,
    0x00000012, 0xbf800000, 0x0004002b, 0x0000000a, 0x00000015, 0x00000002, 0x00040017, 0x00000019,
    0x00000006, 0x00000004, 0x00040015, 0x0000001a, 0x00000020, 0x00000000, 0x0004002b, 0x0000001a,
    0x0000001b, 0x00000001, 0x0004001c, 0x0000001c, 0x00000006, 0x0000001b, 0x0006001e, 0x0000001d,
    0x00000019, 0x00000006, 0x0000001c, 0x0000001c, 0x00040020, 0x0000001e, 0x00000003, 0x0000001d,
    0x0004003b, 0x0000001e, 0x0000001f, 0x00000003, 0x0004002b, 0x0000000a, 0x00000020, 0x00000000,
    0x0004002b, 0x00000006, 0x00000022, 0x3f000000, 0x0004002b, 0x00000006, 0x00000023, 0x3f800000,
    0x00040020, 0x00000027, 0x00000003, 0x00000019, 0x0004003b, 0x00000027, 0x00000029, 0x00000003,
    0x0003001e, 0x0000002a, 0x00000019, 0x00040020, 0x0000002b, 0x00000009, 0x0000002a, 0x0004003b,
    0x0000002b, 0x0000002c, 0x00000009, 0x00040020, 0x0000002d, 0x00000009, 0x00000019, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000a,
    0x0000000d, 0x0000000c, 0x000500aa, 0x0000000f, 0x00000010, 0x0000000d, 0x0000000e, 0x000600a9,
    0x00000006, 0x00000013, 0x00000010, 0x00000011, 0x00000012, 0x000500aa, 0x0000000f, 0x00000016,
    0x0000000d, 0x00000015, 0x000600a9, 0x00000006, 0x00000017, 0x00000016, 0x00000011, 0x00000012,
    0x00070050, 0x00000019, 0x00000026, 0x00000013, 0x00000017, 0x00000022, 0x00000023, 0x00050041,
    0x00000027, 0x00000028, 0x0000001f, 0x00000020, 0x0003003e, 0x00000028, 0x00000026, 0x00050041,
    0x0000002d, 0x0000002e, 0x0000002c, 0x00000020, 0x0004003d, 0x00000019, 0x0000002f, 0x0000002e,
    0x0003003e, 0x00000029, 0x0000002f, 0x000100fd, 0x00010038,
];

/// 经 `spirv-val --target-env vulkan1.3` 校验的最小片元着色器（入口 `main`，透传 location 0 颜色）。
const PASSTHROUGH_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000000d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000b, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000b,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040020, 0x0000000a,
    0x00000001, 0x00000007, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000007, 0x0000000c,
    0x0000000b, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd, 0x00010038,
];

fn make_graphics_desc(
    frag_label: &str,
    frag_words: Vec<u32>,
    frag_reflection: ShaderReflectionDesc,
    push_constant_size: u32,
) -> ShaderPipelineDesc {
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: FULLSCREEN_VERT_SPV.to_vec(),
            source_label: "fullscreen.vert".to_owned(),
            reflection: ShaderReflectionDesc {
                push_constant_size: 16,
                workgroup_size: [0, 0, 0],
                bindings: Vec::new(),
            },
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: frag_words,
            source_label: frag_label.to_owned(),
            reflection: frag_reflection,
        }),
        vertex_layout: VertexInputLayout::default(),
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::DISABLED,
        stencil_state: StencilState::default(),
        blend_states: vec![BlendState::OPAQUE],
        color_formats: vec![CanvasFormat::Rgba8Unorm],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size,
    })
}

#[test]
fn dependency_graph_tracks_transitive_imports_and_includes_without_false_positives() {
    let dir = TestTempDir::new("dep_graph_precision");
    let modules_root = dir.path().join("modules");
    let unbound_dir = modules_root.join("unbound");
    fs::create_dir_all(&unbound_dir).expect("create unbound modules dir");

    let nested_header = unbound_dir.join("toon_math.slangh");
    fs::write(&nested_header, "float step_band(float x) { return x; }\n").expect("write header");

    let shared_toon = unbound_dir.join("toon_shading.slang");
    fs::write(
        &shared_toon,
        "module toon_shading;\n#include \"toon_math.slangh\"\npublic float eval_toon() { return 1.0; }\n",
    )
    .expect("write toon_shading");

    let shared_fog = unbound_dir.join("fog.slang");
    fs::write(
        &shared_fog,
        "module fog;\npublic float eval_fog() { return 0.5; }\n",
    )
    .expect("write fog");

    let entry_toon = dir.path().join("toon.frag.slang");
    fs::write(
        &entry_toon,
        "// import unbound.fog;\nimport unbound.toon_shading;\nfloat4 main() { return float4(1); }\n",
    )
    .expect("write entry_toon");

    let entry_pbr = dir.path().join("pbr.frag.slang");
    fs::write(
        &entry_pbr,
        "import unbound.fog;\nfloat4 main() { return float4(0); }\n",
    )
    .expect("write entry_pbr");

    let entry_standalone = dir.path().join("standalone.frag.slang");
    fs::write(&entry_standalone, "float4 main() { return float4(0.5); }\n")
        .expect("write entry_standalone");

    let policy = ShaderReloadPolicy {
        include_dirs: vec![modules_root],
        defines: Vec::new(),
        optimization: SlangOptimizationLevel::None,
        validate_spirv: false,
    };

    let spec_toon = ShaderWatchSpec {
        id: "toon.frag".to_owned(),
        source_path: entry_toon.clone(),
        stage: ShaderStage::Fragment,
        entry_point: "main".to_owned(),
        policy: policy.clone(),
    };
    let spec_pbr = ShaderWatchSpec {
        id: "pbr.frag".to_owned(),
        source_path: entry_pbr.clone(),
        stage: ShaderStage::Fragment,
        entry_point: "main".to_owned(),
        policy: policy.clone(),
    };
    let spec_standalone = ShaderWatchSpec {
        id: "standalone.frag".to_owned(),
        source_path: entry_standalone.clone(),
        stage: ShaderStage::Fragment,
        entry_point: "main".to_owned(),
        policy,
    };

    // 验证传递依赖解析：toon -> toon_shading.slang -> toon_math.slangh（不含被注释的 fog）。
    let toon_deps = resolve_transitive_dependencies(&spec_toon);
    assert_eq!(toon_deps.len(), 3);

    let dummy_module = ShaderModuleDesc {
        stage: ShaderStage::Fragment,
        entry_point: "main".to_owned(),
        spirv_words: PASSTHROUGH_FRAG_SPV.to_vec(),
        source_label: "initial".to_owned(),
        reflection: ShaderReflectionDesc::default(),
    };

    let mut reloader = ShaderHotReloader::new(SlangcToolchain::new(PathBuf::from("slangc"), None));
    reloader
        .register_with_initial_module(spec_toon, dummy_module.clone())
        .expect("register toon");
    reloader
        .register_with_initial_module(spec_pbr, dummy_module.clone())
        .expect("register pbr");
    reloader
        .register_with_initial_module(spec_standalone, dummy_module)
        .expect("register standalone");

    // 修改 `unbound/toon_shading.slang` 或其传递 `#include` 头文件仅命中 `toon.frag`。
    assert_eq!(reloader.dependents_of(&shared_toon), vec!["toon.frag"]);
    assert_eq!(reloader.dependents_of(&nested_header), vec!["toon.frag"]);
    // 修改 `unbound/fog.slang` 仅命中 `pbr.frag`，绝不误命中 `toon.frag` 或 `standalone.frag`。
    assert_eq!(reloader.dependents_of(&shared_fog), vec!["pbr.frag"]);
    assert_eq!(
        reloader.dependents_of(&entry_standalone),
        vec!["standalone.frag"]
    );
}

#[cfg(unix)]
#[test]
fn async_hot_reload_is_non_blocking_selective_and_recovers_after_syntax_error() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TestTempDir::new("async_hot_reload");
    let modules_root = dir.path().join("modules");
    let unbound_dir = modules_root.join("unbound");
    fs::create_dir_all(&unbound_dir).expect("create unbound dir");

    let shared_a = unbound_dir.join("shared_a.slang");
    let shared_b = unbound_dir.join("shared_b.slang");
    let entry_a = dir.path().join("entry_a.frag.slang");
    let entry_b = dir.path().join("entry_b.frag.slang");

    fs::write(&shared_a, "module shared_a;\n// v1\n").expect("write shared_a");
    fs::write(&shared_b, "module shared_b;\n// v1\n").expect("write shared_b");
    fs::write(&entry_a, "import unbound.shared_a;\n// ok v1\n").expect("write entry_a");
    fs::write(&entry_b, "import unbound.shared_b;\n// ok v1\n").expect("write entry_b");

    // 预落盘一份合法 Vulkan 1.3 SPIR-V 样本，供 mock `slangc` 快速产出有效模块。
    let spv_fixture = dir.path().join("valid.frag.spv");
    fs::write(&spv_fixture, spirv_words_to_bytes(PASSTHROUGH_FRAG_SPV)).expect("write spv fixture");

    let compile_log = dir.path().join("compile_invocations.log");
    let shim_path = dir.path().join("mock_async_slangc.sh");
    let shim_script = format!(
        r#"#!/bin/sh
set -eu
REFL_OUT=""
SPV_OUT=""
SRC=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -reflection-json) REFL_OUT="$2"; shift 2 ;;
    -o) SPV_OUT="$2"; shift 2 ;;
    -target|-profile|-entry|-stage|-I) shift 2 ;;
    -*) shift ;;
    *) SRC="$1"; shift ;;
  esac
done
printf '%s\n' "$SRC" >> "{log}"
if grep -q "SLOW_COMPILE" "$SRC"; then
  sleep 0.15
fi
if grep -q "SYNTAX_ERROR" "$SRC"; then
  echo "error[E30015]: undefined identifier 'bad_symbol'" >&2
  echo " --> ${{SRC}}:3:9" >&2
  exit 1
fi
cp "{spv}" "$SPV_OUT"
cat > "$REFL_OUT" << 'JSON'
{{
  "version": "1.1",
  "parameters": [],
  "entryPoints": [{{ "name": "main", "stage": "fragment" }}]
}}
JSON
"#,
        log = compile_log.display(),
        spv = spv_fixture.display(),
    );
    let tmp_shim = dir.path().join("mock_async_slangc.sh.tmp");
    fs::write(&tmp_shim, shim_script).expect("write mock shim");
    fs::set_permissions(&tmp_shim, fs::Permissions::from_mode(0o755)).expect("chmod shim");
    fs::rename(&tmp_shim, &shim_path).expect("rename shim");

    let toolchain = SlangcToolchain::new(shim_path, None);
    let mut reloader = ShaderHotReloader::new(toolchain);
    let policy = ShaderReloadPolicy {
        include_dirs: vec![modules_root],
        defines: Vec::new(),
        optimization: SlangOptimizationLevel::None,
        validate_spirv: false,
    };

    let spec_a = ShaderWatchSpec {
        id: "entry_a".to_owned(),
        source_path: entry_a.clone(),
        stage: ShaderStage::Fragment,
        entry_point: "main".to_owned(),
        policy: policy.clone(),
    };
    let spec_b = ShaderWatchSpec {
        id: "entry_b".to_owned(),
        source_path: entry_b.clone(),
        stage: ShaderStage::Fragment,
        entry_point: "main".to_owned(),
        policy,
    };

    // 首次注册使用离线模块，避免并行测试下刚写入脚本的 ETXTBSY 抖动。
    let initial_mod = ShaderModuleDesc {
        stage: ShaderStage::Fragment,
        entry_point: "main".to_owned(),
        spirv_words: PASSTHROUGH_FRAG_SPV.to_vec(),
        source_label: "initial".to_owned(),
        reflection: ShaderReflectionDesc::default(),
    };
    reloader
        .register_with_initial_module(spec_a, initial_mod.clone())
        .expect("register entry_a");
    reloader
        .register_with_initial_module(spec_b, initial_mod.clone())
        .expect("register entry_b");

    // 1. 修改 `shared_a.slang` 并在 `entry_a` 加入 SLOW_COMPILE 标记，验证异步非阻塞派发且不误编 `entry_b`。
    fs::write(&entry_a, "import unbound.shared_a;\n// SLOW_COMPILE\n").expect("update entry_a");
    fs::write(&shared_a, "module shared_a;\n// v2\n").expect("update shared_a");

    let dispatch_start = Instant::now();
    let dispatched = reloader.notify_paths_changed(std::slice::from_ref(&shared_a));
    assert_eq!(dispatched, vec!["entry_a"]);
    assert!(
        dispatch_start.elapsed() < Duration::from_millis(80),
        "notify_paths_changed must not block waiting for slangc"
    );
    assert!(reloader.has_pending_compilations());
    assert_eq!(reloader.pending_compilation_count(), 1);

    // 立即轮询必须零阻塞返回。
    let poll_start = Instant::now();
    let immediate_events = reloader.poll_async_results();
    assert!(
        poll_start.elapsed() < Duration::from_millis(50),
        "poll_async_results must be strictly non-blocking"
    );
    assert!(
        immediate_events.is_empty(),
        "slow compile should still be running on background worker"
    );

    let events = wait_for_async_events(&mut reloader, 1, Duration::from_secs(5));
    assert_eq!(events.len(), 1);
    assert!(matches!(
        &events[0],
        ShaderReloadEvent::Updated { id, version: 2, .. } if id == "entry_a"
    ));
    assert_eq!(reloader.current_version("entry_a"), Some(2));
    assert_eq!(reloader.current_version("entry_b"), Some(1));

    // 校验后台编译日志：仅编译了 entry_a，从未编译 entry_b。
    let invoked = fs::read_to_string(&compile_log).expect("read compile log");
    assert_eq!(invoked.lines().count(), 1);
    assert!(invoked.contains("entry_a.frag.slang"));
    assert!(!invoked.contains("entry_b.frag.slang"));

    let status = reloader.status();
    assert_eq!(status.watched_count, 2);
    assert_eq!(status.pending_compilations, 0);
    assert_eq!(status.total_reloads_succeeded, 1);
    assert_eq!(status.total_reloads_failed, 0);
    assert!(status.last_compile_duration_ms.is_some());
    assert!(status.last_error.is_none());

    // 2. 注入语法错误：必须保留 v2 有效模块、输出精确第 3 行诊断并更新状态。
    let v2_module = reloader
        .current_module("entry_a")
        .expect("v2 module")
        .clone();
    fs::write(
        &entry_a,
        "import unbound.shared_a;\n// line 2\nSYNTAX_ERROR\n",
    )
    .expect("write broken entry_a");
    let dispatched_err = reloader.notify_paths_changed(std::slice::from_ref(&entry_a));
    assert_eq!(dispatched_err, vec!["entry_a"]);

    let err_events = wait_for_async_events(&mut reloader, 1, Duration::from_secs(5));
    assert_eq!(err_events.len(), 1);
    match &err_events[0] {
        ShaderReloadEvent::Failed {
            id,
            error: ShaderToolchainError::CompileFailed { diagnostics, .. },
            retained_version,
        } => {
            assert_eq!(id, "entry_a");
            assert_eq!(*retained_version, 2);
            assert!(
                diagnostics
                    .iter()
                    .any(|d| d.severity == DiagnosticSeverity::Error && d.line == Some(3)),
                "expected line 3 diagnostic, got {diagnostics:?}"
            );
        }
        other => panic!("expected CompileFailed event, got {other:?}"),
    }
    assert_eq!(reloader.current_version("entry_a"), Some(2));
    assert_eq!(reloader.current_module("entry_a"), Some(&v2_module));
    let failed_status = reloader.status();
    assert_eq!(failed_status.total_reloads_failed, 1);
    assert!(failed_status.last_error.is_some());
    assert!(
        reloader
            .entry_status("entry_a")
            .and_then(|s| s.last_error)
            .is_some()
    );

    // 3. 修复语法错误后自动恢复热重载并清空该条目错误状态。
    fs::write(&entry_a, "import unbound.shared_a;\n// fixed v3\n").expect("write fixed entry_a");
    assert_eq!(
        reloader.notify_paths_changed(std::slice::from_ref(&entry_a)),
        vec!["entry_a"]
    );
    let recovered = wait_for_async_events(&mut reloader, 1, Duration::from_secs(5));
    assert_eq!(recovered.len(), 1);
    assert!(matches!(
        &recovered[0],
        ShaderReloadEvent::Updated { id, version: 3, .. } if id == "entry_a"
    ));
    assert_eq!(reloader.current_version("entry_a"), Some(3));
    assert!(
        reloader
            .entry_status("entry_a")
            .and_then(|s| s.last_error)
            .is_none()
    );
}

#[cfg(unix)]
fn wait_for_async_events(
    reloader: &mut ShaderHotReloader,
    expected: usize,
    timeout: Duration,
) -> Vec<ShaderReloadEvent> {
    let deadline = Instant::now() + timeout;
    let mut collected = Vec::new();
    while collected.len() < expected && Instant::now() < deadline {
        collected.extend(reloader.poll_async_results());
        if collected.len() < expected {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    collected
}

#[test]
fn pipeline_cache_hot_swap_validates_layout_retains_old_pso_on_error_and_reclaims_via_fence() {
    let Ok(device_ctx) = HeadlessDevice::new() else {
        // 无可用 Vulkan 驱动/Lavapipe 的极端环境仅运行纯 CPU 兼容性断言。
        let old_desc = make_graphics_desc(
            "frag_v1",
            PASSTHROUGH_FRAG_SPV.to_vec(),
            ShaderReflectionDesc::default(),
            16,
        );
        let mut breaking_refl = ShaderReflectionDesc::default();
        breaking_refl.bindings.push(ShaderBindingDesc {
            set: 0,
            binding: 0,
            kind: ShaderBindingKind::UniformBuffer,
            count: 1,
            stage_mask: stage_mask_for(ShaderStage::Fragment),
        });
        let breaking_desc =
            make_graphics_desc("frag_bad", PASSTHROUGH_FRAG_SPV.to_vec(), breaking_refl, 16);
        assert!(matches!(
            validate_reflection_layout_compatibility(&old_desc, &breaking_desc),
            Err(PipelineHotSwapError::IncompatibleReflectionLayout { .. })
        ));
        return;
    };

    let ctx = device_ctx.device_context();
    let layout = build_pipeline_layout(
        &ctx.device,
        &[],
        16,
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
    )
    .expect("create pipeline layout");

    let mut cache = ShaderPipelineCache::new(&ctx.device).expect("create pipeline cache");

    // 1. 创建初始有效 PSO（v1）。
    let desc_v1 = make_graphics_desc(
        "hot_swap_v1.frag",
        PASSTHROUGH_FRAG_SPV.to_vec(),
        ShaderReflectionDesc::default(),
        16,
    );
    let info_v1 = cache
        .get_or_create(ctx, &desc_v1, layout)
        .expect("compile initial v1 PSO");
    assert_ne!(info_v1.pipeline, vk::Pipeline::null());
    assert_eq!(cache.pending_retired_pipeline_count(), 0);

    // 2. 注入破坏性反射布局变更（新增未声明的 descriptor binding）：必须失败且保留 v1 PSO。
    let breaking_refl = ShaderReflectionDesc {
        push_constant_size: 16,
        workgroup_size: [0, 0, 0],
        bindings: vec![ShaderBindingDesc {
            set: 0,
            binding: 0,
            kind: ShaderBindingKind::StorageBuffer,
            count: 1,
            stage_mask: stage_mask_for(ShaderStage::Fragment),
        }],
    };
    let desc_breaking = make_graphics_desc(
        "hot_swap_breaking.frag",
        PASSTHROUGH_FRAG_SPV.to_vec(),
        breaking_refl,
        16,
    );
    let breaking_res =
        cache.try_hot_swap_pipeline(ctx, info_v1.cache_key, layout, &desc_breaking, None);
    assert!(matches!(
        breaking_res,
        Err(PipelineHotSwapError::IncompatibleReflectionLayout { .. })
    ));
    assert_eq!(cache.lookup(info_v1.cache_key, layout), Some(info_v1));
    assert_eq!(cache.pending_retired_pipeline_count(), 0);

    // 3. 注入非法 SPIR-V（编译失败场景）：必须失败且完好保留 v1 PSO。
    let desc_corrupt = make_graphics_desc(
        "hot_swap_corrupt.frag",
        vec![0xdead_beef, 0, 0, 0, 0],
        ShaderReflectionDesc::default(),
        16,
    );
    let corrupt_res =
        cache.try_hot_swap_pipeline(ctx, info_v1.cache_key, layout, &desc_corrupt, None);
    assert!(matches!(
        corrupt_res,
        Err(PipelineHotSwapError::CompilationFailed { .. })
    ));
    assert_eq!(cache.lookup(info_v1.cache_key, layout), Some(info_v1));
    assert_eq!(cache.pending_retired_pipeline_count(), 0);

    // 4. 修复后传入兼容布局的新 SPIR-V 并绑定未触发的 Fence：热替换成功，旧 PSO 进入延迟释放队列。
    let fence = unsafe {
        ctx.device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .expect("create retire fence")
    };
    let mut v2_words = PASSTHROUGH_FRAG_SPV.to_vec();
    assert_eq!(v2_words[0], SPIRV_MAGIC_NUMBER);
    // 复用合法 SPIR-V，仅通过 source_label 形成新的确定性缓存键以验证完整热替换路径。
    let desc_v2 = make_graphics_desc(
        "hot_swap_v2.frag",
        std::mem::take(&mut v2_words),
        ShaderReflectionDesc::default(),
        16,
    );
    let swap_ok = cache
        .try_hot_swap_pipeline(ctx, info_v1.cache_key, layout, &desc_v2, Some(fence))
        .expect("compatible hot-swap must succeed");
    assert_ne!(swap_ok.active.pipeline, vk::Pipeline::null());
    assert_ne!(swap_ok.active.pipeline, info_v1.pipeline);
    assert_eq!(swap_ok.retired_pipeline, info_v1.pipeline);
    assert_eq!(swap_ok.pending_retired_count, 1);
    assert_eq!(cache.lookup(info_v1.cache_key, layout), None);
    assert_eq!(
        cache.lookup(swap_ok.active.cache_key, layout),
        Some(swap_ok.active)
    );

    // Fence 尚未触发时回收必须返回 0，防止销毁 GPU 仍在使用的旧管线。
    assert_eq!(
        cache
            .reclaim_retired_pipelines(&ctx.device)
            .expect("reclaim before fence signal"),
        0
    );
    assert_eq!(cache.pending_retired_pipeline_count(), 1);

    // 提交空队列以触发 Fence，等待 GPU 完成后再回收旧管线。
    unsafe {
        ctx.device
            .queue_submit(ctx.graphics_queue, &[], fence)
            .expect("signal fence via empty submit");
        ctx.device
            .wait_for_fences(&[fence], true, u64::MAX)
            .expect("wait for retire fence");
    }
    assert_eq!(
        cache
            .reclaim_retired_pipelines(&ctx.device)
            .expect("reclaim after fence signal"),
        1
    );
    assert_eq!(cache.pending_retired_pipeline_count(), 0);

    // 清理 Vulkan 对象，确保零泄漏与零 VVL 告警。
    unsafe {
        let _ = ctx.device.device_wait_idle();
        ctx.device.destroy_fence(fence, None);
    }
    cache.destroy(&ctx.device);
    unsafe {
        ctx.device.destroy_pipeline_layout(layout, None);
    }
}
