# .pengj-templates/just/rust-ci.just — 本机声明式测试分区配方（rust-ci 层托管）
# 列出所有声明式测试分区及其包含的 crate
list-partitions:
    @pengj-templates-cli test-part list --dir .

# 执行单个声明式测试分区（例如 just test-part core）
[windows]
test-part NAME *ARGS:
    @pengj-templates-cli test-part run --dir . --partition {{NAME}} --profile default -- {{ARGS}}
[unix]
test-part NAME *ARGS:
    @pengj-templates-cli test-part run --dir . --partition {{NAME}} --profile default -- {{ARGS}}

# 按需测试：基于 Cargo 反向依赖图自动只跑受本地改动影响的分区（支持 --dry-run / --base <ref> / --with-doc）
[windows]
test-affected *ARGS:
    @pengj-templates-cli test-part affected --dir . --profile fast {{ARGS}}
[unix]
test-affected *ARGS:
    @pengj-templates-cli test-part affected --dir . --profile fast {{ARGS}}