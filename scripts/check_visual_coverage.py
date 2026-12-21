#!/usr/bin/env python3
"""校验仓内 3D UI 控件模块与 Showcase 几何预设均已在 .github/visual-manifest.toml 中登记。"""

from __future__ import annotations

import pathlib
import re
import shlex
import sys
import tomllib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / ".github" / "visual-manifest.toml"
UI_SRC_DIR = REPO_ROOT / "crates" / "unbound-3d-ui" / "src"
SCENES_PATH = REPO_ROOT / "apps" / "sandbox" / "src" / "scenes.rs"

NON_WIDGET_UI_MODULES = {"lib", "controller", "host_bridge", "state"}


def discover_ui_widgets() -> list[str]:
    if not UI_SRC_DIR.is_dir():
        return []
    widgets: list[str] = []
    for path in sorted(UI_SRC_DIR.glob("*.rs")):
        stem = path.stem
        if stem in NON_WIDGET_UI_MODULES:
            continue
        widgets.append(stem)
    return widgets


def discover_geometry_presets() -> list[str]:
    if not SCENES_PATH.is_file():
        return []
    text = SCENES_PATH.read_text(encoding="utf-8")
    match = re.search(r"pub\s+enum\s+GeometryPreset\s*\{([^}]*)\}", text, re.DOTALL)
    if not match:
        return []
    body = match.group(1)
    presets: list[str] = []
    for line in body.splitlines():
        clean = line.strip()
        if not clean or clean.startswith("//"):
            continue
        variant = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*,", clean)
        if variant:
            presets.append(variant.group(1))
    return presets


def collect_surface_text(surfaces: list[dict]) -> str:
    parts: list[str] = []
    for surface in surfaces:
        for key in ("id", "name", "description"):
            val = surface.get(key)
            if isinstance(val, str):
                parts.append(val)
        for group_key in ("states", "flows"):
            items = surface.get(group_key) or []
            for item in items:
                if not isinstance(item, dict):
                    continue
                for key in ("id", "description"):
                    val = item.get(key)
                    if isinstance(val, str):
                        parts.append(val)
    return "\n".join(parts)


def check_script_exists(script_cmd: str, label: str, errors: list[str]) -> None:
    stripped = script_cmd.strip()
    if not stripped:
        errors.append(f"空脚本条目: {label}")
        return
    tokens = shlex.split(stripped)
    script_path: pathlib.Path | None = None
    for tok in tokens:
        if tok.endswith((".mjs", ".js", ".py", ".sh", ".ps1")):
            script_path = REPO_ROOT / tok
            break
    if script_path is None:
        return
    if not script_path.is_file():
        errors.append(f"脚本文件不存在 ({label}): {script_path.relative_to(REPO_ROOT)}")


def main() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"[coverage] 错误: 找不到清单文件 {MANIFEST_PATH}", file=sys.stderr)
        return 1

    with MANIFEST_PATH.open("rb") as fh:
        data = tomllib.load(fh)

    errors: list[str] = []

    if data.get("schema_version") != 2:
        errors.append(f"schema_version 必须为 2，当前为 {data.get('schema_version')!r}")

    platforms = data.get("platforms")
    if not isinstance(platforms, list) or not platforms:
        errors.append("platforms 必须为非空数组")

    boards = data.get("visual_boards") or []
    board_ids: set[str] = set()
    for board in boards:
        bid = str(board.get("id", "")).strip()
        bname = str(board.get("name", "")).strip()
        if not bid or not bname:
            errors.append(f"visual_boards 条目缺少 id 或 name: {board!r}")
            continue
        if bid in board_ids:
            errors.append(f"重复的 visual_boards.id: {bid}")
        board_ids.add(bid)

    if not board_ids:
        errors.append("至少需要声明一个 [[visual_boards]]")

    surfaces = data.get("surfaces") or []
    if not surfaces:
        errors.append("至少需要声明一个 [[surfaces]]")

    for surface in surfaces:
        sid = str(surface.get("id", "")).strip() or "<unnamed>"
        sboard = str(surface.get("board", "")).strip()
        if sboard not in board_ids:
            errors.append(f"surface {sid!r} 引用了未声明的 board {sboard!r}")
        states = surface.get("states") or []
        flows = surface.get("flows") or []
        if not states and not flows:
            errors.append(f"surface {sid!r} 至少需要包含一个 state 或 flow")
        for group_key, items in (("states", states), ("flows", flows)):
            for item in items:
                iid = str(item.get("id", "")).strip() or "<unnamed>"
                check_script_exists(
                    str(item.get("script", "")),
                    f"{sid}.{group_key}.{iid}",
                    errors,
                )

    surface_text = collect_surface_text(surfaces)
    widgets = discover_ui_widgets()
    missing_widgets = [w for w in widgets if w not in surface_text]
    for w in missing_widgets:
        errors.append(f"3D UI 控件模块未在 [[surfaces]] 中登记覆盖: {w}")

    presets = discover_geometry_presets()
    missing_presets = [p for p in presets if p not in surface_text]
    for p in missing_presets:
        errors.append(f"Showcase 几何预设未在 [[surfaces]] 中登记覆盖: {p}")

    if errors:
        print("[coverage] 视觉覆盖对账未通过:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"[coverage] 通过: boards={len(board_ids)}, surfaces={len(surfaces)}, "
        f"ui_widgets={len(widgets)}, geometry_presets={len(presets)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
