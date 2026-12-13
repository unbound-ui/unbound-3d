#!/usr/bin/env bash
# 构建符合 FHS 规范的 Unbound 3D Showcase Linux amd64 Debian 安装包（.deb）。
# 安装布局：/usr/lib/unbound-3d-showcase/{unbound-3d-showcase,unbound-3d-showcase-updater}，软链至 /usr/bin/。
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-${RELEASE_VERSION:-}}"
TARGET_DIR="${2:-${TARGET_DIR:-${REPO_ROOT}/target/${RUST_TARGET:-x86_64-unknown-linux-gnu}/release}}"
OUT_DIR="${3:-${RELEASE_OUT_DIR:-${REPO_ROOT}/dist}}"

CLEAN_VERSION="$(printf '%s' "$VERSION" | sed 's/^v//' | tr -d '[:space:]')"
if [ -z "$CLEAN_VERSION" ]; then
    echo "Error: version must be provided via argument 1 or RELEASE_VERSION." >&2
    exit 1
fi

# Debian 版本规范：预发布连字符转为波浪号以确保排序正确（如 0.1.0-rc.1 -> 0.1.0~rc.1）
DEB_VERSION="$(printf '%s' "$CLEAN_VERSION" | sed 's/-/~/g')"

SHOWCASE_BIN="${TARGET_DIR}/unbound-3d-showcase"
UPDATER_BIN="${TARGET_DIR}/unbound-3d-showcase-updater"
ICON_SVG="${REPO_ROOT}/assets/icons/unbound-3d-showcase.svg"
DESKTOP_TMPL="${REPO_ROOT}/packaging/linux/unbound-3d-showcase.desktop"
NOTICES_FILE="${REPO_ROOT}/THIRD_PARTY_NOTICES.md"

for req in "$SHOWCASE_BIN" "$UPDATER_BIN" "$ICON_SVG" "$DESKTOP_TMPL"; do
    if [ ! -f "$req" ]; then
        echo "Error: required input file not found: $req" >&2
        exit 1
    fi
done

if ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "Error: dpkg-deb is required to build the .deb package." >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

PKG_ROOT="${WORK_DIR}/unbound-3d-showcase_${CLEAN_VERSION}_amd64"
mkdir -p \
    "${PKG_ROOT}/DEBIAN" \
    "${PKG_ROOT}/usr/lib/unbound-3d-showcase" \
    "${PKG_ROOT}/usr/bin" \
    "${PKG_ROOT}/usr/share/applications" \
    "${PKG_ROOT}/usr/share/icons/hicolor/scalable/apps" \
    "${PKG_ROOT}/usr/share/doc/unbound-3d-showcase"

install -m 0755 "$SHOWCASE_BIN" "${PKG_ROOT}/usr/lib/unbound-3d-showcase/unbound-3d-showcase"
install -m 0755 "$UPDATER_BIN" "${PKG_ROOT}/usr/lib/unbound-3d-showcase/unbound-3d-showcase-updater"

ln -sf /usr/lib/unbound-3d-showcase/unbound-3d-showcase "${PKG_ROOT}/usr/bin/unbound-3d-showcase"
ln -sf /usr/lib/unbound-3d-showcase/unbound-3d-showcase-updater "${PKG_ROOT}/usr/bin/unbound-3d-showcase-updater"

sed 's|@EXEC_PATH@|/usr/bin/unbound-3d-showcase|g' "$DESKTOP_TMPL" > "${PKG_ROOT}/usr/share/applications/unbound-3d-showcase.desktop"
chmod 0644 "${PKG_ROOT}/usr/share/applications/unbound-3d-showcase.desktop"

install -m 0644 "$ICON_SVG" "${PKG_ROOT}/usr/share/icons/hicolor/scalable/apps/unbound-3d-showcase.svg"
if [ -f "$NOTICES_FILE" ]; then
    install -m 0644 "$NOTICES_FILE" "${PKG_ROOT}/usr/share/doc/unbound-3d-showcase/THIRD_PARTY_NOTICES.md"
fi

INSTALLED_SIZE_KB="$(du -sk "${PKG_ROOT}/usr" | awk '{print $1}')"

cat > "${PKG_ROOT}/DEBIAN/control" << EOF
Package: unbound-3d-showcase
Version: ${DEB_VERSION}
Section: graphics
Priority: optional
Architecture: amd64
Installed-Size: ${INSTALLED_SIZE_KB}
Depends: libc6, libvulkan1
Maintainer: Unbound UI <maintainers@unbound-ui.dev>
Homepage: https://github.com/unbound-ui/unbound-3d
Description: Official interactive 3D PBR and viewport showcase for Unbound 3D
 Unbound 3D Showcase demonstrates Vulkan 1.3 PBR/IBL rendering, shadows,
 12 debug shading modes, DCC viewport navigation, and self-update workflows.
EOF
chmod 0644 "${PKG_ROOT}/DEBIAN/control"

DEB_OUT="${OUT_DIR}/unbound-3d-showcase_${CLEAN_VERSION}_amd64.deb"
dpkg-deb --build --root-owner-group "$PKG_ROOT" "$DEB_OUT"

echo "Built Linux .deb package: $DEB_OUT"
dpkg-deb --info "$DEB_OUT"
dpkg-deb --contents "$DEB_OUT"
