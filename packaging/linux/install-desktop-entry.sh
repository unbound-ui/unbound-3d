#!/usr/bin/env bash
# 为 Linux 便携版 Unbound 3D Showcase 安装或卸载当前用户的桌面入口（.desktop 与 SVG 图标）。
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP_BIN="${SCRIPT_DIR}/unbound-3d-showcase"
ICON_SRC="${SCRIPT_DIR}/unbound-3d-showcase.svg"
DESKTOP_SRC="${SCRIPT_DIR}/unbound-3d-showcase.desktop"

XDG_DATA_HOME="${XDG_DATA_HOME:-${HOME}/.local/share}"
APPS_DIR="${XDG_DATA_HOME}/applications"
ICONS_DIR="${XDG_DATA_HOME}/icons/hicolor/scalable/apps"
DESKTOP_DST="${APPS_DIR}/unbound-3d-showcase.desktop"
ICON_DST="${ICONS_DIR}/unbound-3d-showcase.svg"

if [ "${1:-}" = "--uninstall" ]; then
    rm -f "$DESKTOP_DST" "$ICON_DST"
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
    fi
    echo "Removed desktop entry and icon for Unbound 3D Showcase."
    exit 0
fi

if [ ! -x "$APP_BIN" ]; then
    echo "Error: unbound-3d-showcase binary not found or not executable at: $APP_BIN" >&2
    exit 1
fi
if [ ! -f "$ICON_SRC" ] || [ ! -f "$DESKTOP_SRC" ]; then
    echo "Error: desktop integration assets missing next to this script." >&2
    exit 1
fi

mkdir -p "$APPS_DIR" "$ICONS_DIR"
install -m 0644 "$ICON_SRC" "$ICON_DST"

ESCAPED_BIN="$(printf '%s\n' "$APP_BIN" | sed 's/[&/\]/\\&/g')"
sed "s|@EXEC_PATH@|${ESCAPED_BIN}|g" "$DESKTOP_SRC" > "$DESKTOP_DST"
chmod 0644 "$DESKTOP_DST"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
fi

echo "Installed desktop entry: $DESKTOP_DST"
echo "Installed icon: $ICON_DST"
