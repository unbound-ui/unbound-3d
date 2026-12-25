#!/usr/bin/env python3
"""Offline Slang compilation and ShaderReflectionDesc export helper.

Compiles `.slang` shaders via `slangc` CLI to SPIR-V 1.6 (`.spv`), validates with
optional `spirv-val --target-env vulkan1.3`, and converts `slangc -reflection-json`
into the normalized `ShaderReflectionDesc` JSON schema (`.refl.json`) consumed by
`unbound-3d-render` at runtime without any `libslang` FFI dependency.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

STAGE_MASKS = {
    "vertex": 1 << 0,
    "fragment": 1 << 1,
    "compute": 1 << 2,
}

BUILTIN_SHADERS = [
    ("pbr.vert", "vertex"),
    ("pbr_skinned.vert", "vertex"),
    ("pbr.frag", "fragment"),
    ("shadow.vert", "vertex"),
    ("shadow_skinned.vert", "vertex"),
    ("line.vert", "vertex"),
    ("line.frag", "fragment"),
    ("tonemap.vert", "vertex"),
    ("tonemap.frag", "fragment"),
]


def find_tool(env_var: str, name: str) -> str | None:
    explicit = os.environ.get(env_var, "").strip()
    if explicit and Path(explicit).is_file():
        return explicit
    sdk = os.environ.get("VULKAN_SDK", "").strip()
    if sdk:
        suffix = ".exe" if os.name == "nt" else ""
        candidate = Path(sdk) / "bin" / f"{name}{suffix}"
        if candidate.is_file():
            return str(candidate)
    return shutil.which(name)


def classify_type(type_node: dict[str, Any]) -> tuple[str, int]:
    kind = type_node.get("kind", "")
    if kind == "array":
        count = int(type_node.get("elementCount", 0))
        inner_kind, _ = classify_type(type_node["elementType"])
        return inner_kind, count
    if kind in ("constantBuffer", "parameterBlock"):
        return "UniformBuffer", 1
    if kind == "samplerState":
        return "Sampler", 1
    if kind == "resource":
        shape = type_node.get("baseShape", "")
        access = type_node.get("access", "read")
        if shape in ("structuredBuffer", "byteAddressBuffer"):
            return "StorageBuffer", 1
        if shape.startswith("texture"):
            if access in ("readWrite", "write", "rasterOrdered"):
                return "StorageImage", 1
            return "SampledImage", 1
        raise ValueError(f"unsupported resource baseShape: {shape}")
    raise ValueError(f"unsupported parameter type kind: {kind}")


def extract_push_constant_size(param: dict[str, Any]) -> int:
    type_node = param["type"]
    evl = type_node.get("elementVarLayout") or {}
    evl_binding = evl.get("binding") or {}
    if "size" in evl_binding:
        return int(evl_binding["size"])
    for entry in (type_node.get("elementType") or {}).get("sizes", []):
        if entry.get("kind") == "uniform" and "value" in entry:
            return int(entry["value"])
    raise ValueError("unable to determine pushConstantBuffer size")


def convert_reflection(raw: dict[str, Any], stage: str, entry_point: str) -> dict[str, Any]:
    entries = raw.get("entryPoints", [])
    matched = next((e for e in entries if e.get("name") == entry_point), None)
    if matched is None:
        raise ValueError(f"entry point {entry_point!r} not found in reflection JSON")
    if str(matched.get("stage", "")).lower() != stage:
        raise ValueError(
            f"entry point {entry_point!r} stage mismatch: expected {stage}, got {matched.get('stage')}"
        )

    workgroup = [0, 0, 0]
    if stage == "compute":
        wg = matched.get("threadGroupSize")
        if not isinstance(wg, list) or len(wg) != 3 or any(int(v) <= 0 for v in wg):
            raise ValueError(f"invalid compute threadGroupSize: {wg!r}")
        workgroup = [int(v) for v in wg]

    push_constant_size = 0
    bindings = []
    mask = STAGE_MASKS[stage]

    for param in raw.get("parameters", []):
        binding = param.get("binding")
        if not isinstance(binding, dict):
            continue
        bkind = binding.get("kind", "")
        if bkind == "pushConstantBuffer":
            push_constant_size = max(push_constant_size, extract_push_constant_size(param))
        elif bkind == "descriptorTableSlot":
            set_idx = int(binding.get("space", 0))
            slot_idx = int(binding["index"])
            kind, count = classify_type(param["type"])
            bindings.append(
                {
                    "set": set_idx,
                    "binding": slot_idx,
                    "kind": kind,
                    "count": count,
                    "stage_mask": mask,
                }
            )

    bindings.sort(key=lambda b: (b["set"], b["binding"]))
    return {
        "push_constant_size": push_constant_size,
        "workgroup_size": workgroup,
        "bindings": bindings,
    }


def compile_one(
    slangc: str,
    spirv_val: str | None,
    src: Path,
    stage: str,
    entry: str,
    spv_out: Path,
    refl_out: Path,
    include_dirs: list[Path],
    opt_flag: str,
    write_spv: bool = True,
) -> None:
    with tempfile.TemporaryDirectory(prefix="unbound_slang_") as tmpdir:
        tmp = Path(tmpdir)
        tmp_spv = tmp / "out.spv"
        tmp_refl = tmp / "out.slang_refl.json"
        cmd = [
            slangc,
            "-target",
            "spirv",
            "-profile",
            "spirv_1_6",
            "-entry",
            entry,
            "-stage",
            stage,
            "-matrix-layout-column-major",
            opt_flag,
            "-reflection-json",
            str(tmp_refl),
            "-o",
            str(tmp_spv),
        ]
        for inc in include_dirs:
            cmd.extend(["-I", str(inc)])
        cmd.append(str(src))

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            sys.stderr.write(res.stderr or res.stdout)
            raise SystemExit(res.returncode)

        if spirv_val:
            val = subprocess.run(
                [spirv_val, "--target-env", "vulkan1.3", str(tmp_spv)],
                capture_output=True,
                text=True,
            )
            if val.returncode != 0:
                sys.stderr.write(val.stderr or val.stdout)
                raise SystemExit(val.returncode)

        raw_refl = json.loads(tmp_refl.read_text(encoding="utf-8"))
        normalized = convert_reflection(raw_refl, stage, entry)

        if write_spv:
            spv_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp_spv, spv_out)
        refl_out.parent.mkdir(parents=True, exist_ok=True)
        refl_out.write_text(json.dumps(normalized, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile Slang shaders to SPIR-V + reflection JSON.")
    parser.add_argument("--builtin", action="store_true", help="Export builtin unbound-3d-pipelines shaders.")
    parser.add_argument("--reflection-only", action="store_true", help="Only refresh .refl.json without overwriting .spv.")
    parser.add_argument("--src", type=Path, help="Single .slang source file path.")
    parser.add_argument("--stage", choices=("vertex", "fragment", "compute"), help="Shader stage.")
    parser.add_argument("--entry", default="main", help="Entry point function name.")
    parser.add_argument("--spv-out", type=Path, help="Output .spv path.")
    parser.add_argument("--refl-out", type=Path, help="Output .refl.json path.")
    parser.add_argument("-I", "--include", action="append", default=[], type=Path, help="Include search directory.")
    parser.add_argument("--opt", default="-O3", choices=("-O0", "-O1", "-O2", "-O3"), help="Optimization flag.")
    args = parser.parse_args()

    slangc = find_tool("SLANGC", "slangc")
    if not slangc:
        sys.stderr.write("error: slangc not found (set SLANGC, VULKAN_SDK, or PATH)\n")
        return 1
    spirv_val = find_tool("SPIRV_VAL", "spirv-val")

    if args.builtin:
        repo_root = Path(__file__).resolve().parent.parent
        shader_dir = repo_root / "crates" / "unbound-3d-pipelines" / "shaders"
        modules_dir = repo_root / "crates" / "unbound-3d-render" / "shaders" / "modules"
        spv_dir = shader_dir / "spv"
        include_dirs = [modules_dir] + args.include
        for name, stage in BUILTIN_SHADERS:
            compile_one(
                slangc=slangc,
                spirv_val=spirv_val,
                src=shader_dir / f"{name}.slang",
                stage=stage,
                entry="main",
                spv_out=spv_dir / f"{name}.spv",
                refl_out=spv_dir / f"{name}.refl.json",
                include_dirs=include_dirs,
                opt_flag=args.opt,
                write_spv=not args.reflection_only,
            )
            print(f"exported {name}")
        return 0

    if not args.src or not args.stage or not args.spv_out or not args.refl_out:
        parser.error("single-file mode requires --src, --stage, --spv-out, and --refl-out")

    compile_one(
        slangc=slangc,
        spirv_val=spirv_val,
        src=args.src,
        stage=args.stage,
        entry=args.entry,
        spv_out=args.spv_out,
        refl_out=args.refl_out,
        include_dirs=args.include,
        opt_flag=args.opt,
        write_spv=not args.reflection_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
