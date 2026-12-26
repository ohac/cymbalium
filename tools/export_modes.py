#!/usr/bin/env python3
"""Export precomputed cymbal-lab modal & nonlinear artifacts into Cymbalium CMYM v1 / CMYN v1 format.

Reads precomputed/cached CY1 plate, CY3/CY4/CY5 Sanders-Koiter FEM artifacts, Dual-Shell Hi-Hat
Top/Bottom banks, and Full Nonlinear SAV coupling tensors from sibling `../cymbal-lab` and writes:
  - `assets/modes/<id>.cmym.json` / `.cmym.bin`      (linear mode banks + *_base for Minimal-Hertz)
  - `assets/modes/cy5_hihat_14_{top,bottom}.cmym.*`  (Dual-Shell 14" Hi-Hat Top & Bottom banks)
  - `assets/nonlinear/<id>.cmyn.json` / `.cmyn.bin`  (low-rank SVD von Karman SAV tensors)
  - `presets/<id>.json`                              (user-facing Preset JSONs)

Strict safety:
  - Enforces single-thread BLAS/OMP before importing NumPy/SciPy.
  - Never copies any external audio recordings.
  - Preserves CY6a/CY6b CMYM v1 binary compatibility 100%.
  - Explicitly tags provenance & pre-publication license review status per asset.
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
from cymbal_lab.hihat import HiHatPairParams, compile_hihat_pair
from cymbal_lab.modes import ModalBank, generate_modes
from cymbal_lab.nonlinear_modal import SparseNonlinearCoupling

MODES_DIR = CYMBALIUM_ROOT / "assets" / "modes"
NL_DIR = CYMBALIUM_ROOT / "assets" / "nonlinear"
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
    chunks.append(struct.pack("<4sIIIII", b"CMYM", 1, 0, m, g, b_cnt))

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

    chunks.append(np.ascontiguousarray(spatial_src.nodal_diameters, dtype="<u4").tobytes())
    chunks.append(np.ascontiguousarray(spatial_src.nodal_circles, dtype="<u4").tobytes())
    chunks.append(np.ascontiguousarray(spatial_src.angular_parity, dtype="i1").tobytes())
    chunks.append(np.ascontiguousarray(spatial_src.radial_grid, dtype="<f8").tobytes())
    rp = np.ascontiguousarray(spatial_src.radial_profiles, dtype="<f8")
    assert rp.shape == (m, g)
    chunks.append(rp.tobytes())

    for blk_idx, c_blk in mixing_blocks:
        l_blk = int(blk_idx.shape[0])
        chunks.append(struct.pack("<I", l_blk))
        chunks.append(np.ascontiguousarray(blk_idx, dtype="<u4").tobytes())
        c64 = np.ascontiguousarray(c_blk, dtype="<f8")
        assert c64.shape == (l_blk, l_blk)
        chunks.append(c64.tobytes())

    return b"".join(chunks), m, g, b_cnt


def pack_cmyn_v1(coupling: SparseNonlinearCoupling) -> tuple[bytes, int, int]:
    """Serialize SparseNonlinearCoupling into exact little-endian CMYN v1 bytes."""
    n_nl = int(coupling.n_coupled)
    rank = int(coupling.rank)
    chunks: list[bytes] = []
    # 24-byte header: magic 'CMYN', version=1, flags=0, n_coupled, strain_rank, reserved=0
    chunks.append(struct.pack("<4sIIIII", b"CMYN", 1, 0, n_nl, rank, 0))
    idx_u32 = np.ascontiguousarray(coupling.coupled_indices, dtype="<u4")
    assert idx_u32.shape == (n_nl,)
    chunks.append(idx_u32.tobytes())
    l64 = np.ascontiguousarray(coupling.L_mat, dtype="<f8")
    assert l64.shape == (rank, n_nl)
    chunks.append(l64.tobytes())
    s64 = np.ascontiguousarray(coupling.S_tensor, dtype="<f8")
    assert s64.shape == (rank, n_nl, n_nl)
    chunks.append(s64.tobytes())
    return b"".join(chunks), n_nl, rank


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
        f"  [CMYM] {bank_id:27s} | M={m:4d} | G={g:3d} | blocks={b_cnt} "
        f"| bytes={len(bin_bytes):7d} | sha256={bin_sha[:12]}...",
        flush=True,
    )
    return manifest_name, manifest


def export_nonlinear_bank(
    inst_id: str,
    coupling: SparseNonlinearCoupling,
    exact_damped_prewarp: bool,
    provenance: dict[str, str],
    source_meta_blob: dict[str, Any],
) -> str:
    bin_bytes, n_nl, rank = pack_cmyn_v1(coupling)
    bin_sha = hashlib.sha256(bin_bytes).hexdigest()
    src_hash = hashlib.sha256(
        json.dumps(source_meta_blob, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    bin_name = f"{inst_id}.cmyn.bin"
    manifest_name = f"{inst_id}.cmyn.json"
    _atomic_write_bytes(NL_DIR / bin_name, bin_bytes)

    cfg = coupling.config
    nl_prov = dict(provenance)
    nl_prov["physical_model"] = (
        f"Rank-{rank} SVD von Karman + Sanders-Koiter membrane strain coupling ({n_nl} coupled modes)"
    )

    manifest = {
        "format_version": "cymbalium-nonlinear-v1",
        "instrument_id": inst_id,
        "generator_version": f"cymbal-lab {CYMBAL_LAB_VERSION} -> export_modes.py v1",
        "source_artifact_hash": src_hash,
        "n_coupled": n_nl,
        "strain_rank": rank,
        "oversample": int(cfg.oversample),
        "relaxation_factor": float(cfg.relaxation_factor),
        "include_quadratic": bool(cfg.include_quadratic),
        "include_cubic": bool(cfg.include_cubic),
        "physical_impulse_scale": float(cfg.physical_impulse_scale),
        "sav_shift_c0": float(cfg.sav_shift_c0),
        "exact_damped_prewarp": bool(exact_damped_prewarp),
        "svd_strain_energy_captured": float(coupling.metadata.get("svd_strain_energy_captured", 0.0)),
        "binary_file": bin_name,
        "binary_endianness": "little",
        "binary_float_type": "f64",
        "binary_byte_length": len(bin_bytes),
        "binary_sha256": bin_sha,
        "provenance": nl_prov,
    }
    _atomic_write_json(NL_DIR / manifest_name, manifest)
    print(
        f"  [CMYN] {inst_id:27s} | N_nl={n_nl:2d} | R={rank:2d} | ov={cfg.oversample} "
        f"| bytes={len(bin_bytes):7d} | sha256={bin_sha[:12]}...",
        flush=True,
    )
    return manifest_name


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
    nonlinear_manifest_name: str | None = None,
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
    if nonlinear_manifest_name is not None:
        preset["nonlinear_manifest"] = f"../assets/nonlinear/{nonlinear_manifest_name}"
    if hertz_stick is not None:
        preset["hertz_stick"] = hertz_stick
    _atomic_write_json(PRESETS_DIR / f"{preset_id}.json", preset)


def main() -> None:
    print("=== Exporting CY1 / CY3 / CY4 / CY5 Mode Banks, Hi-Hat Pair, & Nonlinear SAV Couplings ===")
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

    # 2. All 7 CY3 / CY4 / CY5 Ride & Crash Shell Presets (+ Minimal-Hertz Base + Optional CMYN SAV!)
    presets = build_cy5_preset_library(CYMBAL_LAB_ROOT)
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    q_full = ComputeQualityConfig(tier="full", linear_mode_count=512, nonlinear_mode_count=48, svd_rank=20, oversample=2)

    cy4_reviewed_note = (
        "MIT-licensed independent physical model (reviewed 2026-12-26). "
        "Contains ZERO audio waveforms, fragments, IRs, or recording-specific spectral arrays from external recordings; "
        "stores only ~13 scalar physical model coefficients and independently solved FEM eigenmodes/couplings. "
        "Reference recordings (DRSKit CC BY-NC 3.0, AVL GPL) are NOT included and NOT licensed for redistribution."
    )

    nl_enabled_ids = {"cy3_classic_ride", "cy4_natural_ride", "cy5_crash_16_thin", "cy5_crash_18_medium"}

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
                "license_status": "MIT_CALIBRATED_REVIEWED",
                "redistribution_note": cy4_reviewed_note,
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
                "license_status": "MIT_CALIBRATED_REVIEWED",
                "redistribution_note": cy4_reviewed_note,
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
                "license_status": "MIT_CALIBRATED_REVIEWED",
                "redistribution_note": cy4_reviewed_note,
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
                "license_status": "MIT_CALIBRATED_REVIEWED",
                "redistribution_note": cy4_reviewed_note,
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
                "license_status": "MIT_CALIBRATED_REVIEWED",
                "redistribution_note": cy4_reviewed_note,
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
                "license_status": "MIT_CALIBRATED_REVIEWED",
                "redistribution_note": cy4_reviewed_note,
            },
        ),
    ]

    for inst_id, spec_key, disp_name, fam, prov in shell_exports:
        spec = presets[spec_key]
        need_nl = inst_id in nl_enabled_ids
        art = compile_cymbal(
            spec,
            q_full if need_nl else q_std,
            CYMBAL_LAB_ROOT,
            sample_rate=sr,
            build_nonlinear=need_nl,
        )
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

        m_active, _ = export_mode_bank(
            inst_id, disp_name, fam, spec.description, art.bank_active, sr, prov, geom, norm, src_blob
        )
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

        nl_manifest_name = None
        if need_nl and art.coupling is not None:
            nl_manifest_name = export_nonlinear_bank(
                inst_id, art.coupling, spec.exact_damped_prewarp, prov, src_blob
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
            nonlinear_manifest_name=nl_manifest_name,
        )

    # 3. CY5/CY5.5 14" Dual-Shell Hi-Hat Pair (Top + Bottom CMYM v1 manifests + Pair Preset!)
    hh_params = HiHatPairParams()
    hh_pair = compile_hihat_pair(hh_params, CYMBAL_LAB_ROOT, sample_rate=sr)
    hh_prov = {
        "origin_phase": "CY5 / CY5.5",
        "physical_model": "Dual-Shell 14\" Axisymmetric Sanders-Koiter FEM (Top + Bottom) + 3D Fresnel + Virtual Hammering",
        "calibration_basis": "Physical 14\" Hi-Hat pair geometry building on CY4 scalar damping/Fresnel basis; improved CY5.5 Pedal Chick",
        "license_status": "MIT_CALIBRATED_REVIEWED",
        "redistribution_note": cy4_reviewed_note,
    }

    hh_manifests = {}
    for role, art_p in [("top", hh_pair.top), ("bottom", hh_pair.bottom)]:
        sh = art_p.spec.shell
        sz = art_p.spec.strike_zones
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
            "shell_mass_kg": float(art_p.shell_mass_kg),
        }
        norm = {
            "modal_mass": "unit_modal_mass",
            "output_gain": float(hh_params.output_gain),
            "reference_impulse_scale": float(sz.reference_impulse_scale),
            "default_contact_time_ms": float(sz.unidirectional_contact_time_ms),
            "bell_radius_norm": float(sz.bell_radius_norm),
            "bow_radius_norm": float(sz.bow_radius_norm),
            "edge_radius_norm": float(sz.edge_radius_norm),
            "stick_hardness_scale": float(sz.stick_hardness_scale),
            "bell_hardness_scale": float(sz.bell_hardness_scale),
            "bell_level_trim_db": 0.0,
        }
        m_name, _ = export_mode_bank(
            f"cy5_hihat_14_{role}",
            f"CY5 14\" Hi-Hat {role.capitalize()} Cymbal (256 Modes)",
            "hihat_plate",
            art_p.spec.description,
            art_p.bank_active,
            sr,
            hh_prov,
            geom,
            norm,
            {"spec_name": art_p.spec.name, "compile_stats": art_p.compile_stats},
        )
        hh_manifests[role] = m_name

    hh_params_dict = asdict(hh_params)
    hh_params_dict["default_pedal_chick_character"] = 1.0
    hh_params_dict["default_open_shimmer"] = 0.0
    hh_preset = {
        "schema": "cymbalium-hihat-preset-v1",
        "preset_id": "cy5_hihat_14_pair",
        "display_name": "CY5/CY5.5 14\" Dual-Shell Hi-Hat (2x256 Modes)",
        "family": "hihat",
        "description": (
            "14-inch Dual-Shell Hi-Hat (thinner Top + heavier Bottom) with 6-point unilateral Hertz rim "
            "collisions, pedal gap trajectory, improved CY5.5 progressive Pedal Chick (legacy compatible at 0.0), "
            "Open Shimmer, Choke, and Brush-on-Hi-Hat support."
        ),
        "top_mode_manifest": f"../assets/modes/{hh_manifests['top']}",
        "bottom_mode_manifest": f"../assets/modes/{hh_manifests['bottom']}",
        "hihat_params": hh_params_dict,
        "provenance_license_status": hh_prov["license_status"],
    }
    _atomic_write_json(PRESETS_DIR / "cy5_hihat_14_pair.json", hh_preset)
    print("  [PRESET] cy5_hihat_14_pair.json (Dual-Shell Top+Bottom CMYM v1)", flush=True)
    print("Done exporting all CY6c assets (10 presets: 18 CMYM v1 mode banks + 4 CMYN v1 SAV banks).")


if __name__ == "__main__":
    main()
