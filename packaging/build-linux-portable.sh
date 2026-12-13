#!/usr/bin/env bash
# 构建 Unbound 3D Showcase Linux x64 便携包（.tar.gz）与扁平增量根目录（delta_root）。
# 严格仅包含 apps/sandbox 产物（unbound-3d-showcase + unbound-3d-showcase-updater）。
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-${RELEASE_VERSION:-}}"
TARGET_DIR="${2:-${TARGET_DIR:-${REPO_ROOT}/target/${RUST_TARGET:-x86_64-unknown-linux-gnu}/release}}"
OUT_DIR="${3:-${RELEASE_OUT_DIR:-${REPO_ROOT}/dist}}"
DELTA_ROOT="${4:-${DELTA_ROOT:-${REPO_ROOT}/.release-delta/linux-x64}}"

CLEAN_VERSION="$(printf '%s' "$VERSION" | sed 's/^v//' | tr -d '[:space:]')"
if [ -z "$CLEAN_VERSION" ]; then
    echo "Error: version must be provided via argument 1 or RELEASE_VERSION." >&2
    exit 1
fi

SHOWCASE_BIN="${TARGET_DIR}/unbound-3d-showcase"
UPDATER_BIN="${TARGET_DIR}/unbound-3d-showcase-updater"
ICON_SVG="${REPO_ROOT}/assets/icons/unbound-3d-showcase.svg"
DESKTOP_TMPL="${REPO_ROOT}/packaging/linux/unbound-3d-showcase.desktop"
INSTALL_DESKTOP_SH="${REPO_ROOT}/packaging/linux/install-desktop-entry.sh"
NOTICES_FILE="${REPO_ROOT}/THIRD_PARTY_NOTICES.md"

for req in "$SHOWCASE_BIN" "$UPDATER_BIN" "$ICON_SVG" "$DESKTOP_TMPL" "$INSTALL_DESKTOP_SH"; do
    if [ ! -f "$req" ]; then
        echo "Error: required input file not found: $req" >&2
        exit 1
    fi
done

mkdir -p "$OUT_DIR"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

STAGE_ROOT="${WORK_DIR}/unbound-3d-showcase"
mkdir -p "$STAGE_ROOT"

install -m 0755 "$SHOWCASE_BIN" "${STAGE_ROOT}/unbound-3d-showcase"
install -m 0755 "$UPDATER_BIN" "${STAGE_ROOT}/unbound-3d-showcase-updater"
install -m 0644 "$ICON_SVG" "${STAGE_ROOT}/unbound-3d-showcase.svg"
install -m 0644 "$DESKTOP_TMPL" "${STAGE_ROOT}/unbound-3d-showcase.desktop"
install -m 0755 "$INSTALL_DESKTOP_SH" "${STAGE_ROOT}/install-desktop-entry.sh"
if [ -f "$NOTICES_FILE" ]; then
    install -m 0644 "$NOTICES_FILE" "${STAGE_ROOT}/THIRD_PARTY_NOTICES.md"
fi

# 写入便携模式标记文件，供运行时识别 Portable 布局
printf 'portable' > "${STAGE_ROOT}/.portable"

STABLE_TAR="${OUT_DIR}/unbound-3d-showcase-linux-x64.tar.gz"
VERSIONED_TAR="${OUT_DIR}/unbound-3d-showcase_${CLEAN_VERSION}_linux-x64_portable.tar.gz"

tar -czf "$STABLE_TAR" -C "$WORK_DIR" "unbound-3d-showcase"
cp "$STABLE_TAR" "$VERSIONED_TAR"

echo "Built Linux portable archives:"
echo "  - $STABLE_TAR"
echo "  - $VERSIONED_TAR"

# 准备扁平 delta_root（不含 .portable 标记，供 pengj-updater pack-manifest 扫描）
if [ -n "$DELTA_ROOT" ]; then
    rm -rf "$DELTA_ROOT"
    mkdir -p "$DELTA_ROOT"
    install -m 0755 "$SHOWCASE_BIN" "${DELTA_ROOT}/unbound-3d-showcase"
    install -m 0755 "$UPDATER_BIN" "${DELTA_ROOT}/unbound-3d-showcase-updater"
    install -m 0644 "$ICON_SVG" "${DELTA_ROOT}/unbound-3d-showcase.svg"
    install -m 0644 "$DESKTOP_TMPL" "${DELTA_ROOT}/unbound-3d-showcase.desktop"
    install -m 0755 "$INSTALL_DESKTOP_SH" "${DELTA_ROOT}/install-desktop-entry.sh"
    if [ -f "$NOTICES_FILE" ]; then
        install -m 0644 "$NOTICES_FILE" "${DELTA_ROOT}/THIRD_PARTY_NOTICES.md"
    fi
    echo "Prepared flat Linux delta root: $DELTA_ROOT"
fi
