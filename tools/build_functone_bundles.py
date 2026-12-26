#!/usr/bin/env python3
"""Build Functone ABI v1 WASM plugin bundles for Cymbalium (CY7a).

Supports building:
  - Unified bundle: org.cymbalium.cymbal (all 8 presets embedded)
  - Per-instrument split bundles: org.cymbalium.ride-natural, etc.
  - Both Scalar (`wasm32-unknown-unknown`) and SIMD128 (`+simd128`) variants.

Outputs strictly valid Manifest v1 bundles (`plugin.json` + `plugin.wasm`) with SHA-256.
Does NOT touch any Functone repository or user Plugin Store.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/home/ohashi/work/ftcymbal/cymbalium")
RUN_DEV = ROOT / "tools/run_dev.sh"
OUT_ROOT = ROOT / "outputs/functone-bundles"

VERSION = "0.4.0"

BUNDLES = [
    ("org.cymbalium.cymbal", "preset-all", "cy4_natural_ride", 0.62, True),
    ("org.cymbalium.ride-classic", "preset-cy3-classic-ride", "cy3_classic_ride", 0.62, False),
    ("org.cymbalium.ride-natural", "preset-cy4-natural-ride", "cy4_natural_ride", 0.62, False),
    ("org.cymbalium.ride-bright", "preset-cy5-bright-ride", "cy5_bright_ride", 0.62, False),
    ("org.cymbalium.crash-16-thin", "preset-cy5-crash-16-thin", "cy5_crash_16_thin", 0.93, False),
    ("org.cymbalium.crash-18-medium", "preset-cy5-crash-18-medium", "cy5_crash_18_medium", 0.93, False),
    ("org.cymbalium.hihat-14", "preset-cy5-hihat-14-pair", "cy5_hihat_14_pair", 0.78, True),
    ("org.cymbalium.plate-32", "preset-cy1-plate-32", "cy1_plate_32", 0.62, False),
    ("org.cymbalium.plate-128", "preset-cy1-plate-128", "cy1_plate_128", 0.62, False),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_manifest(plugin_id: str, wasm_sha256: str, default_preset: str, default_pos: float, include_hihat_state: bool) -> dict:
    params = [
        {"id": "preset", "value_type": "string", "required": False, "max_length": 64, "default": default_preset},
        {"id": "backend", "value_type": "string", "required": False, "max_length": 16, "default": "f32"},
        {"id": "quality", "value_type": "string", "required": False, "max_length": 24, "default": "standard"},
        {"id": "strike_position", "value_type": "f64", "required": False, "minimum": 0.08, "maximum": 0.98, "default": default_pos},
        {"id": "strike_angle", "value_type": "f64", "required": False, "minimum": -6.283185307179586, "maximum": 6.283185307179586, "default": 0.0},
        {"id": "stick_hardness", "value_type": "f64", "required": False, "minimum": 0.05, "maximum": 1.0, "default": 0.65},
        {"id": "exciter", "value_type": "string", "required": False, "max_length": 24, "default": "stick"},
        {"id": "stochastic_amount", "value_type": "f64", "required": False, "minimum": 0.0, "maximum": 1.5, "default": 0.0},
        {"id": "modal_drift", "value_type": "f64", "required": False, "minimum": 0.0, "maximum": 1.5, "default": 0.0},
        {"id": "shimmer", "value_type": "f64", "required": False, "minimum": 0.0, "maximum": 1.5, "default": 0.0},
        {"id": "sizzle_type", "value_type": "string", "required": False, "max_length": 16, "default": "off"},
        {"id": "sizzle_amount", "value_type": "f64", "required": False, "minimum": 0.0, "maximum": 1.0, "default": 0.0},
        {"id": "seed", "value_type": "i64", "required": False, "minimum": 0, "maximum": 9007199254740991, "default": 0},
        {"id": "gain", "value_type": "f64", "required": False, "minimum": 0.01, "maximum": 4.0, "default": 1.0},
    ]
    if include_hihat_state:
        params.append(
            {"id": "hihat_state", "value_type": "string", "required": False, "max_length": 16, "default": "closed"}
        )

    return {
        "manifest_version": 1,
        "plugin_id": plugin_id,
        "plugin_version": VERSION,
        "abi_version": 1,
        "module": "plugin.wasm",
        "sha256": wasm_sha256,
        "kind": "source",
        "reproducibility": "pure",
        "audio": {
            "inputs": [],
            "outputs": [{"id": "audio", "channels": [1]}],
        },
        "parameters": params,
        "capabilities": ["source"],
    }


def build_bundle(plugin_id: str, feature: str, default_preset: str, default_pos: float, include_hihat: bool, simd: bool, include_sav: bool) -> dict:
    variant = "simd128" if simd else "scalar"
    target_dir = ROOT / ("target-wasm-simd" if simd else "target")
    feat_list = feature + (",include-sav" if include_sav and feature != "preset-cy1-plate-32" and feature != "preset-cy1-plate-128" and feature != "preset-cy5-bright-ride" and feature != "preset-cy5-hihat-14-pair" else "")

    cmd_inner = (
        f"{'RUSTFLAGS=\"-C target-feature=+simd128\" ' if simd else ''}"
        f"cargo build -p cymbalium-functone --target wasm32-unknown-unknown --release "
        f"--no-default-features --features {feat_list} --target-dir {target_dir}"
    )
    subprocess.run([str(RUN_DEV), "bash", "-c", cmd_inner], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    wasm_src = target_dir / "wasm32-unknown-unknown/release/cymbalium_functone.wasm"
    bundle_dir = OUT_ROOT / variant / plugin_id
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    wasm_dst = bundle_dir / "plugin.wasm"
    shutil.copy2(wasm_src, wasm_dst)
    digest = sha256_file(wasm_dst)
    manifest = make_manifest(plugin_id, digest, default_preset, default_pos, include_hihat)
    (bundle_dir / "plugin.json").write_text(json.dumps(manifest, indent=2) + "\n")
    info = {
        "plugin_id": plugin_id,
        "variant": variant,
        "wasm_bytes": wasm_dst.stat().st_size,
        "sha256": digest,
        "bundle_dir": str(bundle_dir),
    }
    print(f"  [{variant}] {plugin_id:<30} {info['wasm_bytes']:>10,} bytes  sha256={digest[:16]}...")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="Comma-separated plugin IDs to build")
    ap.add_argument("--simd", action="store_true", help="Build SIMD128 variant")
    ap.add_argument("--both", action="store_true", help="Build both Scalar and SIMD128")
    ap.add_argument("--include-sav", action="store_true", help="Embed CMYN v1 SAV tensors")
    args = ap.parse_args()

    selected = BUNDLES
    if args.only:
        ids = set(args.only.split(","))
        selected = [b for b in BUNDLES if b[0] in ids]

    variants = [False, True] if args.both else ([True] if args.simd else [False])
    summary = []
    for simd in variants:
        for b in selected:
            summary.append(build_bundle(*b, simd=simd, include_sav=args.include_sav))

    meta_path = OUT_ROOT / "bundles_summary.json"
    existing = json.loads(meta_path.read_text()) if meta_path.exists() else []
    by_key = {(x["variant"], x["plugin_id"]): x for x in existing}
    for s in summary:
        by_key[(s["variant"], s["plugin_id"])] = s
    meta_path.write_text(json.dumps(list(by_key.values()), indent=2) + "\n")


if __name__ == "__main__":
    main()
