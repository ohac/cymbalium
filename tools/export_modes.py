#!/usr/bin/env python3
"""Export precomputed cymbal-lab modal artifacts into Cymbalium CMYM v1 format.

Reads precomputed/cached CY1 plate and CY3/CY4/CY5 Sanders-Koiter FEM artifacts
from the sibling `../cymbal-lab` repository and writes:
  - `assets/modes/<id>.cmym.json`      (manifest + provenance + normalization + SHA-256)
  - `assets/modes/<id>.cmym.bin`       (little-endian f64 CMYM v1 binary payload)
  - `assets/modes/<id>_base.cmym.json` (unhammered axisymmetric base bank for Minimal-Hertz)
  - `assets/modes/<id>_base.cmym.bin`
  - `presets/<id>.json`                (Preset JSON referencing active/base manifests & hertz_stick)

Strict safety:
  - Enforces single-thread BLAS/OMP before importing NumPy/SciPy.
  - Never copies any external audio recordings.
  - Preserves CY6a CMYM v1 binary compatibility 100%.
  - Explicitly tags provenance & pre-publication license review status per instrument.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

CYMBALIUM_ROOT = Path(__file__).resolve().parent.parent
CYMBAL_LAB_ROOT = CYMBALIUM_ROOT.parent / "cymbal-lab"
if str(CYMBAL_LAB_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(CYMBAL_LAB_ROOT / "src"))

from cymbal_lab.runtime import enforce_single_thread_blas

enforce_single_thread_blas(force=True)

import numpy as np

from cymbal_lab import __version__ as CYMBAL_LAB_VERSION
from cymbal_lab.asymmetry import PerturbedModalBank
from cymbal_lab.config import CymbalConfig
from cymbal_lab.engine import ComputeQualityConfig, build_cy5_preset_library, compile_cymbal
from cymbal_lab.modes import ModalBank, generate_modes

MODES_DIR = CYMBALIUM_ROOT / "assets" / "modes"
PRESETS_DIR = CYMBALIUM_ROOT / "presets"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_bytes(path, text.encode("utf-8"))


def pack_cmym_v1(bank: ModalBank) -> tuple[bytes, int, int, int]:
    """Serialize ModalBank or PerturbedModalBank into exact little-endian CMYM v1 bytes."""
    if isinstance(bank, PerturbedModalBank) and len(bank.mixing_blocks) > 0:
        spatial_src = bank.base_bank
        mixing_blocks = bank.mixing_blocks
    else:
        spatial_src = bank
        mixing_blocks = []

    m = int(bank.num_modes)
    g = int(spatial_src.radial_grid.shape[0])
    b_cnt = len(mixing_blocks)

    chunks: list[bytes] = []
    # 24-byte header: magic 'CMYM', version=1, flags=0, M, G, B
    chunks.append(struct.pack("<4sIIIII", b"CMYM", 1, 0, m, g, b_cnt))

    # Per-mode f64 arrays (from active/perturbed bank)
    for arr in (
        bank.frequencies_hz,
        bank.decay_rates,
        bank.excitation_gains,
        bank.initial_phases,
        bank.radiation_weights,
    ):
        a64 = np.ascontiguousarray(arr, dtype="<f8")
        assert a64.shape == (m,)
        chunks.append(a64.tobytes())

    # Spatial basis arrays (from base_bank when PerturbedModalBank, else bank itself)
    chunks.append(np.ascontiguousarray(spatial_src.nodal_diameters, dtype="<u4").tobytes())
    chunks.append(np.ascontiguousarray(spatial_src.nodal_circles, dtype="<u4").tobytes())
    chunks.append(np.ascontiguousarray(spatial_src.angular_parity, dtype="i1").tobytes())
    chunks.append(np.ascontiguousarray(spatial_src.radial_grid, dtype="<f8").tobytes())
    rp = np.ascontiguousarray(spatial_src.radial_profiles, dtype="<f8")
    assert rp.shape == (m, g)
    chunks.append(rp.tobytes())

    # Optional mixing blocks
    for blk_idx, c_blk in mixing_blocks:
        l_blk = int(blk_idx.shape[0])
        chunks.append(struct.pack("<I", l_blk))
        chunks.append(np.ascontiguousarray(blk_idx, dtype="<u4").tobytes())
        c64 = np.ascontiguousarray(c_blk, dtype="<f8")
        assert c64.shape == (l_blk, l_blk)
        chunks.append(c64.tobytes())

    payload = b"".join(chunks)
    return payload, m, g, b_cnt


def export_mode_bank(
    bank_id: str,
    display_name: str,
    family: str,
    description: str,
    bank: ModalBank,
    sample_rate: int,
    provenance: dict[str, str],
    geometry_material: dict[str, Any],
    normalization: dict[str, Any],
    source_meta_blob: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    bin_bytes, m, g, b_cnt = pack_cmym_v1(bank)
    bin_sha = hashlib.sha256(bin_bytes).hexdigest()
    src_hash = hashlib.sha256(
        json.dumps(source_meta_blob, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    bin_name = f"{bank_id}.cmym.bin"
    manifest_name = f"{bank_id}.cmym.json"

    _atomic_write_bytes(MODES_DIR / bin_name, bin_bytes)

    manifest = {
        "format_version": "cymbalium-modebank-v1",
        "instrument_id": bank_id,
        "display_name": display_name,
        "family": family,
        "description": description,
        "generator_version": f"cymbal-lab {CYMBAL_LAB_VERSION} -> export_modes.py v1",
        "source_artifact_hash": src_hash,
        "sample_rate_origin_hz": int(sample_rate),
        "mode_count": m,
        "radial_grid_len": g,
        "mixing_block_count": b_cnt,
        "binary_file": bin_name,
        "binary_endianness": "little",
        "binary_float_type": "f64",
        "binary_byte_length": len(bin_bytes),
        "binary_sha256": bin_sha,
        "provenance": provenance,
        "geometry_material": geometry_material,
        "normalization": normalization,
    }
    _atomic_write_json(MODES_DIR / manifest_name, manifest)
    print(
        f"  [EXPORT] {bank_id:27s} | M={m:4d} | G={g:3d} | blocks={b_cnt} "
        f"| bytes={len(bin_bytes):7d} | sha256={bin_sha[:12]}..."
    )
    return manifest_name, manifest


def write_preset_json(
    preset_id: str,
    display_name: str,
    family: str,
    description: str,
    manifest_name: str,
    base_manifest_name: str | None,
    normalization: dict[str, Any],
    provenance: dict[str, str],
    hertz_stick: dict[str, Any] | None = None,
) -> None:
    preset: dict[str, Any] = {
        "schema": "cymbalium-preset-v1",
        "preset_id": preset_id,
        "display_name": display_name,
        "family": family,
        "description": description,
        "mode_manifest": f"../assets/modes/{manifest_name}",
        "output_gain": normalization["output_gain"],
        "default_contact_time_ms": normalization["default_contact_time_ms"],
        "provenance_license_status": provenance["license_status"],
    }
    if base_manifest_name is not None:
        preset["base_mode_manifest"] = f"../assets/modes/{base_manifest_name}"
    if hertz_stick is not None:
        preset["hertz_stick"] = hertz_stick
    _atomic_write_json(PRESETS_DIR / f"{preset_id}.json", preset)


def main() -> None:
    print("=== Exporting CY1 / CY3 / CY4 / CY5 Mode Banks (Active + Minimal-Hertz Base) to CMYM v1 ===")
    sr = 48000

    # 1. CY1 Model B Plate (32 & 128 Modes — pure analytical Kirchhoff-Love plate, MIT clean!)
    cy1_cfg_base = CymbalConfig.load_json(CYMBAL_LAB_ROOT / "presets" / "jazz_ride_plate.json")
    for n_modes in (32, 128):
        cfg = CymbalConfig.from_dict(cy1_cfg_base.to_dict())
        cfg.synthesis.mode_count = n_modes
        bank = generate_modes(cfg)
        assert cfg.plate_physical is not None
        a_rad = 0.5 * cfg.plate_physical.diameter_m
        mass_kg = float(np.pi * a_rad * a_rad * cfg.plate_physical.thickness_m * cfg.plate_physical.density_kg_m3)
        inst_id = f"cy1_plate_{n_modes}"
        disp = f"CY1 Analytical Thin Plate ({n_modes} Modes)"
        desc = (
            f"CY1 Model B analytical free-edge Kirchhoff-Love circular plate ({n_modes} modes). "
            "Preserved for its clean musical metallic bell/percussion character."
        )
        prov = {
            "origin_phase": "CY1",
            "physical_model": "Analytical free-edge Kirchhoff-Love circular plate (Leissa 1969)",
            "calibration_basis": "Pure analytical PDE + textbook B20 bronze constants (no external recordings)",
            "license_status": "MIT_CLEAN",
            "redistribution_note": "Derived purely from analytical equations; safe for MIT redistribution.",
        }
        geom = {
            "profile_type": "flat_circular_plate",
            "diameter_m": float(cfg.plate_physical.diameter_m),
            "thickness_summary": f"uniform {cfg.plate_physical.thickness_m * 1e3:.2f} mm",
            "density_kg_m3": float(cfg.plate_physical.density_kg_m3),
            "youngs_modulus_pa": float(cfg.plate_physical.youngs_modulus_pa),
            "poissons_ratio": float(cfg.plate_physical.poissons_ratio),
            "shell_mass_kg": float(mass_kg),
        }
        norm = {
            "modal_mass": "unit_modal_mass",
            "output_gain": float(cfg.synthesis.output_gain),
            "reference_impulse_scale": 1.0,
            "default_contact_time_ms": float(cfg.strike_defaults.contact_time_ms_base),
            "bell_radius_norm": 0.18,
            "bow_radius_norm": 0.62,
            "edge_radius_norm": 0.96,
            "stick_hardness_scale": 1.0,
            "bell_hardness_scale": 1.0,
            "bell_level_trim_db": 0.0,
        }
        m_name, _ = export_mode_bank(
            inst_id, disp, "metallic_plate", desc, bank, sr, prov, geom, norm, cfg.to_dict()
        )
        write_preset_json(inst_id, disp, "metallic_plate", desc, m_name, None, norm, prov)

    # 2. All 7 CY3 / CY4 / CY5 Ride & Crash Shell Presets (Active Hammered + Unhammered Base!)
    presets = build_cy5_preset_library(CYMBAL_LAB_ROOT)
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)

    cy4_review_note = (
        "Inherits CY4 scalar damping/Fresnel basis; contains NO external audio. "
        "Review alongside cy4_natural_ride before public MIT release."
    )

    shell_exports = [
        (
            "cy3_classic_ride",
            "cy5_ride_cy3_classic",
            "CY3 Classic 20\" Ride (512 Modes)",
            "ride",
            {
                "origin_phase": "CY3 / CY5",
                "physical_model": "Axisymmetric Sanders-Koiter Shell FEM + Unbaffled Rayleigh radiation + Virtual Hammering",
                "calibration_basis": "Pure physical shell model + CY2 mount damping (no external recordings used)",
                "license_status": "MIT_CLEAN",
                "redistribution_note": "Generated solely from Sanders-Koiter FEM and analytical radiation; no reference recordings used.",
            },
        ),
        (
            "cy4_natural_ride",
            "cy5_ride_natural",
            "CY4 Natural 20\" Ride (512 Modes)",
            "ride",
            {
                "origin_phase": "CY4 / CY5",
                "physical_model": "Axisymmetric Sanders-Koiter Shell FEM + 3D Fresnel near-field radiation + Virtual Hammering",
                "calibration_basis": "Scalar damping & Fresnel mic geometry fitted against DRSKit (CC BY-NC 3.0) & AVL Drumkits (GPL) analysis",
                "license_status": "REVIEW_BEFORE_PUBLIC_MIT",
                "redistribution_note": (
                    "Contains NO audio samples or spectra from external recordings, only ~10 fitted scalar physical "
                    "parameters. Review commercial/MIT status before public GitHub release (or re-calibrate from CC0/original recordings)."
                ),
            },
        ),
        (
            "cy4_dark_jazz_ride",
            "cy5_ride_dark_jazz",
            "CY4 Dark Jazz 20\" Ride (512 Modes)",
            "ride",
            {
                "origin_phase": "CY4 / CY5",
                "physical_model": "Axisymmetric Sanders-Koiter Shell FEM + 3D Fresnel near-field (darker HF roll-off) + heavier Virtual Hammering",
                "calibration_basis": "Physical/damping variation building on CY4 scalar damping/Fresnel basis",
                "license_status": "REVIEW_BEFORE_PUBLIC_MIT",
                "redistribution_note": cy4_review_note,
            },
        ),
        (
            "cy4_defined_ride",
            "cy5_ride_defined",
            "CY4 Defined 20\" Ride (512 Modes)",
            "ride",
            {
                "origin_phase": "CY4 / CY5",
                "physical_model": "Axisymmetric Sanders-Koiter Shell FEM + closer 3D Fresnel mic + crisper stick definition + Virtual Hammering",
                "calibration_basis": "Physical/damping variation building on CY4 scalar damping/Fresnel basis",
                "license_status": "REVIEW_BEFORE_PUBLIC_MIT",
                "redistribution_note": cy4_review_note,
            },
        ),
        (
            "cy5_bright_ride",
            "cy5_ride_bright",
            "CY5 Bright 20\" Ride (512 Modes)",
            "ride",
            {
                "origin_phase": "CY5",
                "physical_model": "Axisymmetric Sanders-Koiter Shell FEM (thicker/steeper bell-bow) + 3D Fresnel + Virtual Hammering",
                "calibration_basis": "Physical geometry variation building on CY4 scalar damping/Fresnel basis",
                "license_status": "REVIEW_BEFORE_PUBLIC_MIT",
                "redistribution_note": cy4_review_note,
            },
        ),
        (
            "cy5_crash_16_thin",
            "cy5_crash_16_thin",
            "CY5 16\" Thin Crash (512 Modes)",
            "crash",
            {
                "origin_phase": "CY5",
                "physical_model": "Axisymmetric Sanders-Koiter Shell FEM (16\" thin tapered crash profile) + 3D Fresnel + Virtual Hammering",
                "calibration_basis": "Physical 16\" crash geometry building on CY4 scalar damping/Fresnel basis",
                "license_status": "REVIEW_BEFORE_PUBLIC_MIT",
                "redistribution_note": cy4_review_note,
            },
        ),
        (
            "cy5_crash_18_medium",
            "cy5_crash_18_medium",
            "CY5 18\" Medium Crash (512 Modes)",
            "crash",
            {
                "origin_phase": "CY5",
                "physical_model": "Axisymmetric Sanders-Koiter Shell FEM (18\" tapered crash profile) + 3D Fresnel + Virtual Hammering",
                "calibration_basis": "Physical 18\" crash geometry building on CY4 scalar damping/Fresnel basis",
                "license_status": "REVIEW_BEFORE_PUBLIC_MIT",
                "redistribution_note": cy4_review_note,
            },
        ),
    ]

    for inst_id, spec_key, disp_name, fam, prov in shell_exports:
        spec = presets[spec_key]
        art = compile_cymbal(spec, q_std, CYMBAL_LAB_ROOT, sample_rate=sr, build_nonlinear=False)
        sh = spec.shell
        sz = spec.strike_zones
        geom = {
            "profile_type": sh.profile_type,
            "diameter_m": float(sh.outer_diameter_m),
            "thickness_summary": (
                f"bell {sh.thickness_bell_m * 1e3:.2f} mm -> "
                f"bow {sh.thickness_bow_m * 1e3:.2f} mm -> "
                f"edge {sh.thickness_edge_m * 1e3:.2f} mm"
            ),
            "density_kg_m3": float(sh.density_kg_m3),
            "youngs_modulus_pa": float(sh.youngs_modulus_pa),
            "poissons_ratio": float(sh.poissons_ratio),
            "shell_mass_kg": float(art.shell_mass_kg),
        }
        norm = {
            "modal_mass": "unit_modal_mass",
            "output_gain": float(spec.musical.output_gain),
            "reference_impulse_scale": float(sz.reference_impulse_scale),
            "default_contact_time_ms": float(sz.unidirectional_contact_time_ms),
            "bell_radius_norm": float(sz.bell_radius_norm),
            "bow_radius_norm": float(sz.bow_radius_norm),
            "edge_radius_norm": float(sz.edge_radius_norm),
            "stick_hardness_scale": float(sz.stick_hardness_scale),
            "bell_hardness_scale": float(sz.bell_hardness_scale),
            "bell_level_trim_db": float(spec.musical.bell_level_trim_db),
        }
        src_blob = {
            "spec_name": spec.name,
            "compile_stats": art.compile_stats,
            "seed": spec.seed,
        }

        # Active (hammered) bank
        m_active, _ = export_mode_bank(
            inst_id, disp_name, fam, spec.description, art.bank_active, sr, prov, geom, norm, src_blob
        )

        # Unhammered base bank for Minimal-Hertz tier
        base_prov = dict(prov)
        base_prov["physical_model"] = prov["physical_model"].replace(" + Virtual Hammering", " (unhammered base)")
        m_base, _ = export_mode_bank(
            f"{inst_id}_base",
            f"{disp_name} [Minimal-Hertz Base]",
            fam,
            f"Unhammered axisymmetric base bank for {disp_name} (used by Minimal-Hertz quality tier).",
            art.bank_base,
            sr,
            base_prov,
            geom,
            norm,
            {**src_blob, "variant": "unhammered_base"},
        )

        write_preset_json(
            inst_id,
            disp_name,
            fam,
            spec.description,
            m_active,
            m_base,
            norm,
            prov,
            hertz_stick=asdict(spec.hertz_stick),
        )

    print("Done exporting all 9 CY6b presets (16 CMYM v1 mode banks including Minimal-Hertz bases).")


if __name__ == "__main__":
    main()
