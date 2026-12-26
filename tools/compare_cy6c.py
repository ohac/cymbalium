#!/usr/bin/env python3
"""CY6c Python vs Rust numerical verification, listening WAV generation, f64 snapshot, and benchmarking.

Strict safety:
  - Enforces single-thread BLAS/OMP before importing NumPy/SciPy.
  - Runs sequentially under nice -n 15 via cymbal-lab/scripts/run_limited.sh.
  - Measures true standalone Rust CLI Peak RSS in an isolated minimal subprocess.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

CYMBALIUM_ROOT = Path(__file__).resolve().parent.parent
CYMBAL_LAB_ROOT = CYMBALIUM_ROOT.parent / "cymbal-lab"
if str(CYMBAL_LAB_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(CYMBAL_LAB_ROOT / "src"))

from cymbal_lab.runtime import enforce_single_thread_blas

enforce_single_thread_blas(force=True)

import numpy as np

from cymbal_lab import read_wav, save_wav
from cymbal_lab.engine import ComputeQualityConfig, build_cy5_preset_library, compile_cymbal, render_cymbal
from cymbal_lab.exciters import (
    BrushGesture,
    BrushParams,
    generate_mallet_roll_events,
    get_mallet_preset,
    render_brush_cymbal,
    render_brush_hihat,
    render_mallet_cymbal,
)
from cymbal_lab.external_excitation import (
    ExternalExcitationChannel,
    make_bandlimited_noise_burst,
    make_short_percussive_signal,
    make_sustained_musical_tone,
    render_with_external_excitation,
)
from cymbal_lab.hihat import HiHatPairParams, PedalControlPoint, compile_hihat_pair, render_hihat_events
from cymbal_lab.reference_analysis import analyze_cymbal_recording_detailed
from cymbal_lab.sizzle import SizzleConfig, get_sizzle_preset
from cymbal_lab.stochastic import StochasticConfig, render_cymbal_stochastic
from cymbal_lab.strike import StrikeEvent
from cymbal_lab.synth import normalize_audio

RUST_CLI = CYMBALIUM_ROOT / "target" / "release" / "cymbalium"
OUT_WAV_DIR = CYMBALIUM_ROOT / "outputs" / "wav" / "cy6c"
OUT_NORM_DIR = OUT_WAV_DIR / "normalized"
OUT_PY_DIR = OUT_WAV_DIR / "python_ref"
OUT_META_DIR = CYMBALIUM_ROOT / "outputs" / "metadata"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _run_rust_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(
        [str(RUST_CLI), *args],
        capture_output=True,
        text=True,
        cwd=str(CYMBALIUM_ROOT),
    )
    if p.returncode != 0:
        raise RuntimeError(
            f"Rust CLI failed (rc={p.returncode}): {' '.join(args)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p


def _measure_standalone_rust_bench(cli_args: list[str], audio_duration_s: float) -> dict[str, Any]:
    """Run Rust CLI in a fresh minimal Python child process so Peak RSS excludes NumPy/SciPy."""
    probe = (
        "import json, resource, subprocess, sys, time; "
        "cmd = json.loads(sys.argv[1]); "
        "t0 = time.perf_counter(); "
        "p = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); "
        "dt = time.perf_counter() - t0; "
        "rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0; "
        "print(json.dumps({'wall_s': dt, 'peak_rss_mb': rss, 'stdout': p.stdout.strip()}))"
    )
    full_cmd = ["nice", "-n", "15", str(RUST_CLI), *cli_args]
    res = subprocess.run(
        [sys.executable, "-c", probe, json.dumps(full_cmd)],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(CYMBALIUM_ROOT),
    )
    info = json.loads(res.stdout)
    wall_s = float(info["wall_s"])
    return {
        "wall_time_s": round(wall_s, 5),
        "rtf": round(wall_s / max(audio_duration_s, 1e-6), 5),
        "standalone_peak_rss_mb": round(float(info["peak_rss_mb"]), 2),
        "cli_stdout": info["stdout"],
    }


def _waveform_metrics(a: np.ndarray, b: np.ndarray, search_lag: int = 0) -> dict[str, float]:
    n = min(len(a), len(b))
    a = np.asarray(a[:n], dtype=np.float64)
    b = np.asarray(b[:n], dtype=np.float64)
    best_lag = 0
    if search_lag > 0 and n > 4 * search_lag:
        best_c = -2.0
        win = min(n - 2 * search_lag, 48000)
        for lag in range(-search_lag, search_lag + 1):
            if lag >= 0:
                aa, bb = a[lag : lag + win], b[:win]
            else:
                aa, bb = a[:win], b[-lag : -lag + win]
            c = float(np.dot(aa, bb) / (math.sqrt(float(np.dot(aa, aa) * np.dot(bb, bb))) + 1e-30))
            if c > best_c:
                best_c, best_lag = c, lag
        if best_lag > 0:
            a, b = a[best_lag:], b[: n - best_lag]
        elif best_lag < 0:
            a, b = a[: n + best_lag], b[-best_lag:]
        n = min(len(a), len(b))
    diff = a - b
    max_abs = float(np.max(np.abs(diff))) if n > 0 else 0.0
    rms_diff = float(np.sqrt(np.mean(diff * diff))) if n > 0 else 0.0
    rms_ref = float(np.sqrt(np.mean(b * b))) if n > 0 else 0.0
    if rms_diff == 0.0:
        snr_db = float("inf")
    elif rms_ref == 0.0:
        snr_db = 0.0
    else:
        snr_db = float(20.0 * math.log10(rms_ref / rms_diff))
    corr = (
        float(np.dot(a, b) / (math.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-30))
        if n > 0
        else 1.0
    )
    out = {
        "max_abs_diff": max_abs,
        "rms_diff": rms_diff,
        "snr_db": round(snr_db, 2) if math.isfinite(snr_db) else 999.0,
        "pearson_corr": round(corr, 6),
    }
    if search_lag > 0:
        out["aligned_lag_samples"] = best_lag
    return out


def _acoustic_summary(audio: np.ndarray, sr: int = 48_000, label: str = "sig") -> dict[str, Any]:
    y = np.asarray(audio, dtype=np.float64)
    if y.size == 0 or float(np.max(np.abs(y))) < 1e-12:
        return {
            "peak_dbfs": -120.0,
            "rms_dbfs": -120.0,
            "attack_ms": 0.0,
            "centroid_hz": 0.0,
            "band_energy_pct": [0.0, 0.0, 0.0, 0.0, 0.0],
            "t60_mid_s": 0.0,
            "tail_mod_pct": 0.0,
            "tail_autocorr_r": 0.0,
        }
    det = analyze_cymbal_recording_detailed(y, sr, label=label)
    basic = det.get("basic", {})
    att = det.get("attack", {})
    fwt = det.get("flux_wash_tail", {})
    mb = det.get("third_octave", {}).get("macro_bands", {})
    # Compute 5-band energy distribution (<500, 500-2k, 2k-6k, 6k-12k, >12k)
    n_fft = 1 << max(12, int(math.ceil(math.log2(min(len(y), 262144)))))
    spec = np.abs(np.fft.rfft(y[:n_fft] * np.hanning(min(len(y), n_fft)), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    tot = float(np.sum(spec)) + 1e-30
    edges = [(0.0, 500.0), (500.0, 2000.0), (2000.0, 6000.0), (6000.0, 12000.0), (12000.0, sr * 0.5)]
    bands = [round(100.0 * float(np.sum(spec[(freqs >= lo) & (freqs < hi)])) / tot, 2) for lo, hi in edges]
    centroid = float(np.sum(freqs * spec) / tot)
    t60_mid = mb.get("mid_500_2k", {}).get("t60_s") or mb.get("mid_1k_4k", {}).get("t60_s") or 0.0
    return {
        "peak_dbfs": round(float(basic.get("peak_dbfs", -120.0)), 3),
        "rms_dbfs": round(float(basic.get("rms_dbfs", -120.0)), 3),
        "attack_ms": round(float(att.get("attack_onset_to_peak_ms", 0.0) or 0.0), 3),
        "centroid_hz": round(centroid, 1),
        "band_energy_pct": bands,
        "t60_mid_s": round(float(t60_mid), 3) if t60_mid is not None else 0.0,
        "tail_mod_pct": round(float(fwt.get("tail_mod_rms_pct", 0.0) or 0.0), 2),
        "tail_autocorr_r": round(float(fwt.get("tail_max_autocorr_r", 0.0) or 0.0), 4),
    }


def _load_events_json(path: Path) -> list[StrikeEvent]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[StrikeEvent] = []
    zone_r = {"bell": 0.18, "bow": 0.62, "edge": 0.96}
    for e in data.get("events", []):
        z = e.get("zone")
        r = float(e.get("radius_norm", zone_r.get(z, 0.62)))
        out.append(
            StrikeEvent(
                time_s=float(e["time_s"]),
                radius_norm=r,
                angle_rad=float(e.get("angle_rad", 0.0)),
                velocity=float(e["velocity"]),
                stick_hardness=float(e.get("stick_hardness", 0.65)),
                position_name=z,
            )
        )
    return out


def verify_cy6a_cy6b_regression() -> dict[str, Any]:
    print("\n=== 1. CY6a / CY6b Bit-Exact Regression Protection ===", flush=True)
    cy6b_hashes = json.loads((OUT_META_DIR / "cy6b_wav_hashes.json").read_text(encoding="utf-8"))
    checks = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Check B01 Classic Ride Standard Jazz Swing (exact CY6b default duration!)
        b01_out = tmp / "B01.wav"
        _run_rust_cli(
            [
                "render-events",
                "--preset",
                "presets/cy3_classic_ride.json",
                "--quality",
                "standard",
                "--events",
                "examples/jazz_swing_ride.json",
                "--adapt-zones",
                "--out",
                str(b01_out),
            ]
        )
        h_b01 = _sha256_file(b01_out)
        ref_b01 = cy6b_hashes["outputs/wav/cy6b/B01_classic_ride_std_swing.wav"]
        ok_b01 = h_b01 == ref_b01
        checks.append({"case": "CY6b B01 Classic Ride Standard", "bit_exact": ok_b01, "sha256": h_b01})
        print(f"  B01 Classic Ride Standard bit-exact: {ok_b01}", flush=True)

        # Check B04 Natural Ride Stochastic Medium
        b04_out = tmp / "B04.wav"
        _run_rust_cli(
            [
                "render-events",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--stochastic",
                "medium",
                "--events",
                "examples/jazz_swing_ride.json",
                "--adapt-zones",
                "--out",
                str(b04_out),
            ]
        )
        h_b04 = _sha256_file(b04_out)
        ref_b04 = cy6b_hashes["outputs/wav/cy6b/B04_natural_ride_std_stoch_med_swing.wav"]
        ok_b04 = h_b04 == ref_b04
        checks.append({"case": "CY6b B04 Natural Ride Stoch Medium", "bit_exact": ok_b04, "sha256": h_b04})
        print(f"  B04 Natural Ride Stoch Medium bit-exact: {ok_b04}", flush=True)

        # Check Sizzle OFF bit-exact with B01
        b01_sz_off = tmp / "B01_sz_off.wav"
        _run_rust_cli(
            [
                "render-events",
                "--preset",
                "presets/cy3_classic_ride.json",
                "--quality",
                "standard",
                "--sizzle",
                "off",
                "--events",
                "examples/jazz_swing_ride.json",
                "--adapt-zones",
                "--out",
                str(b01_sz_off),
            ]
        )
        ok_sz_off = _sha256_file(b01_sz_off) == ref_b01
        checks.append({"case": "CY6c Sizzle OFF == CY6b B01", "bit_exact": ok_sz_off, "sha256": _sha256_file(b01_sz_off)})
        print(f"  Sizzle OFF bit-exact with B01: {ok_sz_off}", flush=True)

    assert all(c["bit_exact"] for c in checks), f"CY6b regression failed: {checks}"
    return {"all_bit_exact": True, "checks": checks}


def _write_seq_json(path: Path, obj: dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _to_py_brush_gestures(glist: list[dict[str, Any]]) -> list[BrushGesture]:
    out = []
    for g in glist:
        out.append(
            BrushGesture(
                kind=g["kind"],
                start_s=float(g["start_s"]),
                duration_s=float(g["duration_s"]),
                r_start=float(g["r_start"]),
                theta_start=float(g.get("theta_start", 0.0)),
                r_end=float(g.get("r_end", g["r_start"])),
                theta_end=float(g.get("theta_end", g.get("theta_start", 0.0))),
                velocity=float(g.get("velocity", 0.6)),
                pressure=float(g.get("pressure", 0.55)),
                sweep_speed=float(g.get("sweep_speed", 0.6)),
                fade_s=float(g.get("fade_s", 0.025)),
            )
        )
    return out


def _py_brush_params_for_preset(preset: str, seed: int) -> BrushParams:
    if preset == "ride_v2":
        return BrushParams(
            brush_density=0.88,
            wire_stiffness=0.40,
            pressure=0.66,
            sweep_speed=0.58,
            contact_spread_norm=0.13,
            noise_color="band_limited",
            direct_scrape_mix=0.30,
            seed=seed,
        )
    if preset == "ride_v1":
        return BrushParams(
            brush_density=0.72,
            wire_stiffness=0.52,
            pressure=0.55,
            sweep_speed=0.55,
            contact_spread_norm=0.10,
            noise_color="band_limited",
            direct_scrape_mix=0.22,
            seed=seed,
        )
    return BrushParams(
        brush_density=0.78,
        wire_stiffness=0.58,
        pressure=0.58,
        sweep_speed=0.55,
        contact_spread_norm=0.10,
        noise_color="band_limited",
        direct_scrape_mix=0.25,
        seed=seed,
    )


def main() -> None:
    assert RUST_CLI.exists(), f"Missing release binary: {RUST_CLI}"
    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NORM_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PY_DIR.mkdir(parents=True, exist_ok=True)
    OUT_META_DIR.mkdir(parents=True, exist_ok=True)

    t_start_all = time.perf_counter()

    # 1. Regression protection
    reg_report = verify_cy6a_cy6b_regression()

    # 2. Compile Python reference instruments (reuses disk cache in cymbal-lab!)
    print("\n=== 2. Loading Python Reference Instruments (Disk-Cached FEM) ===", flush=True)
    lib = build_cy5_preset_library(CYMBAL_LAB_ROOT)
    art_ride = compile_cymbal(
        lib["cy5_ride_natural"], ComputeQualityConfig(tier="standard"), CYMBAL_LAB_ROOT, sample_rate=48_000
    )
    art_bright = compile_cymbal(
        lib["cy5_ride_bright"], ComputeQualityConfig(tier="standard"), CYMBAL_LAB_ROOT, sample_rate=48_000
    )
    art_crash16_full = compile_cymbal(
        lib["cy5_crash_16_thin"],
        ComputeQualityConfig(tier="full", linear_mode_count=512, nonlinear_mode_count=48, svd_rank=20, oversample=2),
        CYMBAL_LAB_ROOT,
        sample_rate=48_000,
        build_nonlinear=True,
    )
    art_crash16_std = compile_cymbal(
        lib["cy5_crash_16_thin"], ComputeQualityConfig(tier="standard"), CYMBAL_LAB_ROOT, sample_rate=48_000
    )
    art_crash18 = compile_cymbal(
        lib["cy5_crash_18_medium"], ComputeQualityConfig(tier="standard"), CYMBAL_LAB_ROOT, sample_rate=48_000
    )
    hh_pair = compile_hihat_pair(HiHatPairParams(), CYMBAL_LAB_ROOT, sample_rate=48_000)
    print("  Compiled all Python reference artifacts cleanly.", flush=True)

    # 3. Generate all 20+ CY6c listening WAVs + Python comparisons
    print("\n=== 3. Rendering CY6c Listening WAVs & Python-vs-Rust Verification ===", flush=True)
    cases_report: dict[str, Any] = {}
    f64_reference: dict[str, Any] = {}

    jazz_events = _load_events_json(CYMBALIUM_ROOT / "examples/jazz_swing_ride.json")
    brush_jazz_doc = json.loads((CYMBALIUM_ROOT / "examples/brush_jazz_swing.json").read_text(encoding="utf-8"))
    hihat_groove_doc = json.loads((CYMBALIUM_ROOT / "examples/hihat_groove.json").read_text(encoding="utf-8"))
    hihat_chick_doc = json.loads((CYMBALIUM_ROOT / "examples/hihat_pedal_chick.json").read_text(encoding="utf-8"))
    ext_res_doc = json.loads((CYMBALIUM_ROOT / "examples/external_resonator.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def record_case(
            cid: str,
            title: str,
            wav_name: str,
            rust_cli_args: list[str],
            py_audio: np.ndarray | None,
            py_extra: dict[str, Any] | None = None,
            is_deterministic: bool = False,
            search_lag: int = 0,
        ) -> tuple[Path, np.ndarray, dict[str, Any]]:
            out_wav = OUT_WAV_DIR / wav_name
            diag_path = tmp / f"{cid}_diag.json"
            full_args = [*rust_cli_args, "--normalize", "-1", "--dump-diagnostics", str(diag_path), "--out", str(out_wav)]
            _run_rust_cli(full_args)
            rust_y, sr = read_wav(out_wav)
            rust_diag = json.loads(diag_path.read_text(encoding="utf-8"))
            rust_ac = _acoustic_summary(rust_y, sr, label=f"rust_{cid}")

            entry: dict[str, Any] = {
                "id": cid,
                "title": title,
                "wav_file": f"outputs/wav/cy6c/{wav_name}",
                "wav_sha256": _sha256_file(out_wav),
                "deterministic": is_deterministic,
                "rust_acoustic": rust_ac,
                "rust_diagnostics": rust_diag,
            }

            if py_audio is not None:
                py_wav = OUT_PY_DIR / f"py_{wav_name}"
                save_wav(py_wav, py_audio, 48_000)
                py_y_q, _ = read_wav(py_wav)
                py_ac = _acoustic_summary(py_y_q, 48_000, label=f"py_{cid}")
                entry["python_ref_wav"] = f"outputs/wav/cy6c/python_ref/py_{wav_name}"
                entry["python_acoustic"] = py_ac
                if py_extra:
                    entry["python_diagnostics"] = py_extra
                if is_deterministic:
                    entry["waveform_parity"] = _waveform_metrics(rust_y, py_y_q, search_lag=search_lag)
                entry["delta_summary"] = {
                    "rms_db_diff": round(rust_ac["rms_dbfs"] - py_ac["rms_dbfs"], 2),
                    "peak_db_diff": round(rust_ac["peak_dbfs"] - py_ac["peak_dbfs"], 2),
                    "centroid_hz_diff": round(rust_ac["centroid_hz"] - py_ac["centroid_hz"], 1),
                    "attack_ms_diff": round(rust_ac["attack_ms"] - py_ac["attack_ms"], 3),
                }

            cases_report[cid] = entry
            f64_reference[cid] = {
                "wav_sha256": entry["wav_sha256"],
                "peak": rust_diag["peak"],
                "rms": rust_diag["rms"],
                "centroid_hz": rust_ac["centroid_hz"],
                "band_energy_pct": rust_ac["band_energy_pct"],
                "render_time_s": rust_diag["render_time_s"],
                "rtf": rust_diag["rtf"],
            }
            parity_str = ""
            if "waveform_parity" in entry:
                wp = entry["waveform_parity"]
                parity_str = f" | SNR={wp['snr_db']:.1f} dB corr={wp['pearson_corr']:.5f}"
            elif "delta_summary" in entry:
                ds = entry["delta_summary"]
                parity_str = f" | dRMS={ds['rms_db_diff']:+.2f} dB dCent={ds['centroid_hz_diff']:+.0f} Hz"
            print(
                f"  [{cid}] {title:40s} | peak={rust_ac['peak_dbfs']:6.2f} dBFS | cent={rust_ac['centroid_hz']:6.0f} Hz | RTF={rust_diag['rtf']:.4f}x{parity_str}",
                flush=True,
            )
            return out_wav, rust_y, rust_diag

        # --- HI-HAT H01..H06 ---
        # H01: Closed Hi-Hat (Deterministic!)
        h01_seq = {
            "duration_s": 2.0,
            "pedal_chick_character": 0.0,
            "open_shimmer": 0.0,
            "pedal": [{"time_s": 0.0, "gap_mm": 0.0}],
            "events": [
                {"time_s": 0.02, "zone": "bow", "velocity": 0.78, "stick_hardness": 0.65, "angle_rad": 0.0},
                {"time_s": 0.42, "zone": "bow", "velocity": 0.55, "stick_hardness": 0.62, "angle_rad": 0.25},
                {"time_s": 0.82, "zone": "edge", "velocity": 0.82, "stick_hardness": 0.66, "angle_rad": 0.10},
            ],
        }
        h01_p = tmp / "h01.json"
        _write_seq_json(h01_p, h01_seq)
        py_h01 = render_hihat_events(
            hh_pair,
            _load_events_json(h01_p),
            [PedalControlPoint(0.0, 0.0)],
            2.0,
            pedal_chick_character=0.0,
            open_shimmer=0.0,
        )
        record_case(
            "H01",
            "Hi-Hat Closed",
            "H01_hihat_closed.wav",
            ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", str(h01_p)],
            py_h01["audio"],
            py_h01["diagnostics"],
            is_deterministic=True,
            search_lag=24,
        )

        # H02: Half-Open Hi-Hat (Deterministic!)
        h02_seq = {
            "duration_s": 2.6,
            "pedal_chick_character": 0.0,
            "open_shimmer": 0.0,
            "pedal": [{"time_s": 0.0, "gap_mm": 0.55}],
            "events": [
                {"time_s": 0.02, "zone": "edge", "velocity": 0.78, "stick_hardness": 0.65, "angle_rad": 0.0},
                {"time_s": 0.65, "zone": "edge", "velocity": 0.72, "stick_hardness": 0.65, "angle_rad": 0.35},
            ],
        }
        h02_p = tmp / "h02.json"
        _write_seq_json(h02_p, h02_seq)
        py_h02 = render_hihat_events(
            hh_pair,
            _load_events_json(h02_p),
            [PedalControlPoint(0.0, 0.55)],
            2.6,
            pedal_chick_character=0.0,
            open_shimmer=0.0,
        )
        record_case(
            "H02",
            "Hi-Hat Half-Open (Rim Sizzle)",
            "H02_hihat_half_open.wav",
            ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", str(h02_p)],
            py_h02["audio"],
            py_h02["diagnostics"],
            is_deterministic=True,
            search_lag=24,
        )

        # H03: Open Hi-Hat (+ Open Shimmer)
        h03_seq = {
            "duration_s": 3.2,
            "pedal_chick_character": 1.0,
            "open_shimmer": 0.35,
            "chick_seed": 5503,
            "pedal": [{"time_s": 0.0, "gap_mm": 14.0}],
            "events": [
                {"time_s": 0.02, "zone": "edge", "velocity": 0.82, "stick_hardness": 0.65, "angle_rad": 0.0},
            ],
        }
        h03_p = tmp / "h03.json"
        _write_seq_json(h03_p, h03_seq)
        py_h03 = render_hihat_events(
            hh_pair,
            _load_events_json(h03_p),
            [PedalControlPoint(0.0, 14.0)],
            3.2,
            pedal_chick_character=1.0,
            open_shimmer=0.35,
            chick_seed=5503,
        )
        record_case(
            "H03",
            "Hi-Hat Open + Open Shimmer",
            "H03_hihat_open.wav",
            ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", str(h03_p)],
            py_h03["audio"],
            py_h03["diagnostics"],
        )

        # H04: Improved CY5.5 Pedal Chick (+ Legacy 0.0 comparison)
        py_h04 = render_hihat_events(
            hh_pair,
            [],
            [PedalControlPoint(pt["time_s"], pt["gap_mm"]) for pt in hihat_chick_doc["pedal"]],
            float(hihat_chick_doc["duration_s"]),
            pedal_chick_character=1.0,
            open_shimmer=0.0,
            chick_seed=5504,
        )
        record_case(
            "H04",
            "Hi-Hat Improved CY5.5 Pedal Chick",
            "H04_hihat_pedal_chick.wav",
            ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", "examples/hihat_pedal_chick.json"],
            py_h04["audio"],
            py_h04["diagnostics"],
        )
        # Legacy Chick comparison (deterministic!)
        h04_leg_out = tmp / "H04_legacy.wav"
        _run_rust_cli(
            [
                "render-events",
                "--preset",
                "presets/cy5_hihat_14_pair.json",
                "--events",
                "examples/hihat_pedal_chick.json",
                "--chick",
                "0.0",
                "--out",
                str(h04_leg_out),
            ]
        )
        py_h04_leg = render_hihat_events(
            hh_pair,
            [],
            [PedalControlPoint(pt["time_s"], pt["gap_mm"]) for pt in hihat_chick_doc["pedal"]],
            float(hihat_chick_doc["duration_s"]),
            pedal_chick_character=0.0,
            open_shimmer=0.0,
        )
        rust_leg_y, _ = read_wav(h04_leg_out)
        cases_report["H04"]["legacy_vs_improved"] = {
            "legacy_rust_vs_python_parity": _waveform_metrics(rust_leg_y, py_h04_leg["audio"], search_lag=24),
            "legacy_rust_acoustic": _acoustic_summary(rust_leg_y, 48_000, "rust_h04_legacy"),
            "improved_rust_acoustic": cases_report["H04"]["rust_acoustic"],
        }

        # H05: Open to Closed / Choke
        h05_seq = {
            "duration_s": 2.4,
            "pedal_chick_character": 1.0,
            "open_shimmer": 0.30,
            "chick_seed": 5505,
            "choke_time_s": 1.65,
            "pedal": [
                {"time_s": 0.0, "gap_mm": 14.0},
                {"time_s": 0.65, "gap_mm": 14.0},
                {"time_s": 0.685, "gap_mm": 0.0},
                {"time_s": 1.05, "gap_mm": 0.0},
                {"time_s": 1.15, "gap_mm": 14.0},
                {"time_s": 2.4, "gap_mm": 14.0},
            ],
            "events": [
                {"time_s": 0.02, "zone": "edge", "velocity": 0.85, "stick_hardness": 0.65, "angle_rad": 0.0},
                {"time_s": 1.22, "zone": "edge", "velocity": 0.88, "stick_hardness": 0.66, "angle_rad": 0.2},
            ],
        }
        h05_p = tmp / "h05.json"
        _write_seq_json(h05_p, h05_seq)
        py_h05 = render_hihat_events(
            hh_pair,
            _load_events_json(h05_p),
            [PedalControlPoint(pt["time_s"], pt["gap_mm"]) for pt in h05_seq["pedal"]],
            2.4,
            choke_time_s=1.65,
            pedal_chick_character=1.0,
            open_shimmer=0.30,
            chick_seed=5505,
        )
        record_case(
            "H05",
            "Hi-Hat Open to Closed & Hand Choke",
            "H05_hihat_open_to_closed_choke.wav",
            ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", str(h05_p)],
            py_h05["audio"],
            py_h05["diagnostics"],
        )

        # H06: 8th / 16th Groove
        py_h06 = render_hihat_events(
            hh_pair,
            _load_events_json(CYMBALIUM_ROOT / "examples/hihat_groove.json"),
            [PedalControlPoint(pt["time_s"], pt["gap_mm"]) for pt in hihat_groove_doc["pedal"]],
            float(hihat_groove_doc["duration_s"]),
            pedal_chick_character=1.0,
            open_shimmer=0.32,
            chick_seed=5506,
        )
        h06_wav, h06_y, _ = record_case(
            "H06",
            "Hi-Hat 8th/16th Groove",
            "H06_hihat_groove.wav",
            ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", "examples/hihat_groove.json"],
            py_h06["audio"],
            py_h06["diagnostics"],
        )

        # --- MALLET & BRUSH X01..X07 ---
        mallet_hit = [StrikeEvent(time_s=0.02, radius_norm=0.62, angle_rad=0.0, velocity=0.78, stick_hardness=0.12, position_name="bow")]
        # X01: Ride Soft Felt Mallet Hertz (Deterministic!)
        py_x01 = render_mallet_cymbal(art_ride, mallet_hit, 3.6, mallet=get_mallet_preset("soft_felt", mode="hertz"))
        record_case(
            "X01",
            "Ride Soft Felt Mallet (Hertz)",
            "X01_ride_soft_felt_mallet_hertz.wav",
            [
                "render-hit",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--mallet",
                "soft_felt",
                "--mallet-mode",
                "hertz",
                "--zone",
                "bow",
                "--velocity",
                "0.78",
                "--hardness",
                "0.12",
                "--duration",
                "3.6",
            ],
            py_x01["audio"],
            is_deterministic=True,
        )

        # X02: Ride Hard Rubber Mallet Hertz (Deterministic!)
        hard_hit = [StrikeEvent(time_s=0.02, radius_norm=0.62, angle_rad=0.0, velocity=0.78, stick_hardness=0.66, position_name="bow")]
        py_x02 = render_mallet_cymbal(art_ride, hard_hit, 3.6, mallet=get_mallet_preset("hard_rubber", mode="hertz"))
        record_case(
            "X02",
            "Ride Hard Rubber Mallet (Hertz)",
            "X02_ride_hard_rubber_mallet_hertz.wav",
            [
                "render-hit",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--mallet",
                "hard_rubber",
                "--mallet-mode",
                "hertz",
                "--zone",
                "bow",
                "--velocity",
                "0.78",
                "--hardness",
                "0.66",
                "--duration",
                "3.6",
            ],
            py_x02["audio"],
            is_deterministic=True,
        )

        # X03: Ride Soft Felt Mallet Smooth Pulse (Deterministic!)
        py_x03 = render_mallet_cymbal(art_ride, mallet_hit, 3.6, mallet=get_mallet_preset("soft_felt", mode="smooth_pulse"))
        record_case(
            "X03",
            "Ride Soft Felt Mallet (Smooth Pulse)",
            "X03_ride_soft_felt_mallet_pulse.wav",
            [
                "render-hit",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--mallet",
                "soft_felt",
                "--mallet-mode",
                "smooth_pulse",
                "--zone",
                "bow",
                "--velocity",
                "0.78",
                "--hardness",
                "0.12",
                "--duration",
                "3.6",
            ],
            py_x03["audio"],
            is_deterministic=True,
        )

        # X04: 18" Crash Mallet Swell (Deterministic!)
        roll_evs = generate_mallet_roll_events(
            start_s=0.05,
            roll_duration_s=2.6,
            peak_time_frac=0.72,
            hits_per_sec=16.0,
            min_velocity=0.14,
            peak_velocity=0.88,
            end_velocity=0.10,
            radius_norm=0.85,
            mallet_hardness=0.12,
            seed=5507,
        )
        py_x04 = render_mallet_cymbal(art_crash18, roll_evs, 5.5, mallet=get_mallet_preset("soft_felt", mode="hertz"))
        record_case(
            "X04",
            "18\" Crash Soft Mallet Swell",
            "X04_crash18_mallet_swell.wav",
            [
                "render-events",
                "--preset",
                "presets/cy5_crash_18_medium.json",
                "--quality",
                "standard",
                "--events",
                "examples/mallet_swell.json",
            ],
            py_x04["audio"],
            is_deterministic=True,
        )

        # X05: Improved Brush Ride Jazz Swing (ride_v2 + ride_v1 comparison)
        py_x05_gestures = _to_py_brush_gestures(brush_jazz_doc["brush_gestures"])
        py_x05 = render_brush_cymbal(art_ride, py_x05_gestures, float(brush_jazz_doc["duration_s"]), brush=_py_brush_params_for_preset("ride_v2", 5508))
        record_case(
            "X05",
            "Brush Ride Jazz Swing (Improved v2)",
            "X05_ride_brush_jazz_swing.wav",
            [
                "render-events",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--events",
                "examples/brush_jazz_swing.json",
            ],
            py_x05["audio"],
        )
        # Also verify ride_v1 legacy brush preset works and differs cleanly
        x05_v1_out = tmp / "X05_v1.wav"
        _run_rust_cli(
            [
                "render-events",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--brush",
                "ride_v1",
                "--events",
                "examples/brush_jazz_swing.json",
                "--out",
                str(x05_v1_out),
            ]
        )
        x05_v1_y, _ = read_wav(x05_v1_out)
        cases_report["X05"]["ride_v1_legacy_acoustic"] = _acoustic_summary(x05_v1_y, 48_000, "rust_x05_v1")

        # X06: Brush Sweep / Swirl
        x06_seq = {
            "duration_s": 4.2,
            "brush": {"preset": "ride_v2", "seed": 5509},
            "brush_gestures": [
                {"kind": "sweep", "start_s": 0.05, "duration_s": 1.15, "r_start": 0.45, "theta_start": 0.0, "r_end": 0.88, "theta_end": 2.4, "velocity": 0.65, "pressure": 0.65, "sweep_speed": 0.85, "fade_s": 0.05},
                {"kind": "swirl", "start_s": 1.35, "duration_s": 1.55, "r_start": 0.68, "theta_start": 0.2, "r_end": 0.68, "theta_end": 7.2, "velocity": 0.60, "pressure": 0.58, "sweep_speed": 0.78, "fade_s": 0.06},
                {"kind": "scrape", "start_s": 2.95, "duration_s": 0.45, "r_start": 0.50, "theta_start": 1.0, "r_end": 0.92, "theta_end": 1.6, "velocity": 0.72, "pressure": 0.78, "sweep_speed": 1.0, "fade_s": 0.03},
            ],
        }
        x06_p = tmp / "x06.json"
        _write_seq_json(x06_p, x06_seq)
        py_x06 = render_brush_cymbal(art_ride, _to_py_brush_gestures(x06_seq["brush_gestures"]), 4.2, brush=_py_brush_params_for_preset("ride_v2", 5509))
        record_case(
            "X06",
            "Brush Ride Sweep / Swirl / Scrape",
            "X06_ride_brush_sweep_swirl.wav",
            ["render-events", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--events", str(x06_p)],
            py_x06["audio"],
        )

        # X07: Hi-Hat Brush Groove
        x07_seq = {
            "duration_s": 3.6,
            "brush": {"preset": "hihat", "seed": 5511},
            "pedal": [
                {"time_s": 0.0, "gap_mm": 0.0},
                {"time_s": 1.4, "gap_mm": 0.0},
                {"time_s": 1.48, "gap_mm": 0.8},
                {"time_s": 2.3, "gap_mm": 0.8},
                {"time_s": 2.36, "gap_mm": 0.0},
                {"time_s": 3.6, "gap_mm": 0.0},
            ],
            "brush_gestures": [
                {"kind": "tap", "start_s": 0.04, "duration_s": 0.025, "r_start": 0.72, "theta_start": 0.0, "velocity": 0.76},
                {"kind": "sweep", "start_s": 0.25, "duration_s": 0.35, "r_start": 0.58, "theta_start": 0.0, "r_end": 0.88, "theta_end": 1.5, "velocity": 0.62, "pressure": 0.60, "sweep_speed": 0.75, "fade_s": 0.03},
                {"kind": "tap", "start_s": 0.72, "duration_s": 0.025, "r_start": 0.74, "theta_start": 0.3, "velocity": 0.80},
                {"kind": "slap", "start_s": 1.10, "duration_s": 0.035, "r_start": 0.80, "theta_start": 0.6, "velocity": 0.85},
                {"kind": "sweep", "start_s": 1.50, "duration_s": 0.65, "r_start": 0.60, "theta_start": 0.2, "r_end": 0.90, "theta_end": 2.6, "velocity": 0.70, "pressure": 0.66, "sweep_speed": 0.85, "fade_s": 0.04},
                {"kind": "tap", "start_s": 2.42, "duration_s": 0.025, "r_start": 0.70, "theta_start": 0.1, "velocity": 0.78},
            ],
        }
        x07_p = tmp / "x07.json"
        _write_seq_json(x07_p, x07_seq)
        py_x07 = render_brush_hihat(
            hh_pair,
            _to_py_brush_gestures(x07_seq["brush_gestures"]),
            [PedalControlPoint(pt["time_s"], pt["gap_mm"]) for pt in x07_seq["pedal"]],
            3.6,
            brush=_py_brush_params_for_preset("hihat", 5511),
        )
        record_case(
            "X07",
            "Hi-Hat Brush Groove",
            "X07_hihat_brush_groove.wav",
            ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", str(x07_p)],
            py_x07["audio"],
        )

        # --- SIZZLE S01..S03 ---
        def _sizzle_json(preset_name: str, seed: int) -> str:
            p_sz = tmp / f"sz_{preset_name}_{seed}.json"
            _write_seq_json(p_sz, {"preset": preset_name, "seed": seed})
            return str(p_sz)

        # S01: Rivet Sizzle Ride (Medium)
        py_s01 = render_cymbal_stochastic(
            art_ride,
            jazz_events,
            4.8,
            StochasticConfig(enabled=False),
            sizzle=get_sizzle_preset("rivet_medium", seed=5504),
        )
        s01_wav, s01_y, _ = record_case(
            "S01",
            "Rivet Sizzle Ride (Jazz Swing)",
            "S01_ride_rivet_sizzle.wav",
            [
                "render-events",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--sizzle",
                _sizzle_json("rivet_medium", 5504),
                "--events",
                "examples/jazz_swing_ride.json",
                "--duration",
                "4.8",
                "--adapt-zones",
            ],
            py_s01["audio"],
            {"sizzle_diagnostics": py_s01.get("sizzle_diagnostics")},
        )

        # S02: Chain Sizzle Ride
        py_s02 = render_cymbal_stochastic(
            art_ride,
            jazz_events,
            4.8,
            StochasticConfig(enabled=False),
            sizzle=get_sizzle_preset("chain", seed=5505),
        )
        record_case(
            "S02",
            "Chain Sizzle Ride (Jazz Swing)",
            "S02_ride_chain_sizzle.wav",
            [
                "render-events",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--sizzle",
                _sizzle_json("chain", 5505),
                "--events",
                "examples/jazz_swing_ride.json",
                "--duration",
                "4.8",
                "--adapt-zones",
            ],
            py_s02["audio"],
            {"sizzle_diagnostics": py_s02.get("sizzle_diagnostics")},
        )

        # S03: Sizzle Ride + Brush
        py_s03 = render_brush_cymbal(
            art_ride,
            py_x05_gestures,
            float(brush_jazz_doc["duration_s"]),
            brush=_py_brush_params_for_preset("ride_v2", 5508),
            sizzle=get_sizzle_preset("rivet_mild", seed=5506),
        )
        record_case(
            "S03",
            "Rivet Sizzle Ride + Brush Jazz Swing",
            "S03_ride_sizzle_brush.wav",
            [
                "render-events",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--sizzle",
                _sizzle_json("rivet_mild", 5506),
                "--events",
                "examples/brush_jazz_swing.json",
            ],
            py_s03["audio"],
        )

        # --- EXTERNAL AUDIO E01..E02 ---
        # E01: External Percussive + Noise Burst + Built-in Strike
        py_e01_ch = [
            ExternalExcitationChannel(
                audio=make_short_percussive_signal(48_000, 0.25, seed=5501),
                sample_rate=48_000,
                radius_norm=0.62,
                angle_rad=0.0,
                gain=1.0,
                start_time_s=0.05,
                dc_remove=True,
                label="perc",
            ),
            ExternalExcitationChannel(
                audio=make_bandlimited_noise_burst(48_000, 0.65, 1800.0, 9500.0, seed=5502),
                sample_rate=48_000,
                radius_norm=0.86,
                angle_rad=2.1,
                gain=1.2,
                start_time_s=0.45,
                dc_remove=True,
                label="noise",
            ),
        ]
        py_e01 = render_with_external_excitation(
            art_ride,
            py_e01_ch,
            strike_events=_load_events_json(CYMBALIUM_ROOT / "examples/external_resonator.json"),
            duration_s=4.2,
            tier_override="standard",
        )
        record_case(
            "E01",
            "External Percussive+Noise + Built-in Strike",
            "E01_external_perc_noise_plus_strike.wav",
            [
                "render-events",
                "--preset",
                "presets/cy4_natural_ride.json",
                "--quality",
                "standard",
                "--events",
                "examples/external_resonator.json",
            ],
            py_e01["audio"],
        )

        # E02: Sustained Chord Resonator Effect (Deterministic! Preserved synth-like Resonator Effect!)
        e02_seq = {
            "duration_s": 4.2,
            "dry_mix": 0.0,
            "external_channels": [
                {
                    "signal": "chord",
                    "signal_duration_s": 2.2,
                    "radius_norm": 0.62,
                    "angle_rad": 0.4,
                    "gain": 12.0,
                    "start_time_s": 0.05,
                    "dc_remove": True,
                }
            ],
        }
        e02_p = tmp / "e02.json"
        _write_seq_json(e02_p, e02_seq)
        py_e02 = render_with_external_excitation(
            art_bright,
            [
                ExternalExcitationChannel(
                    audio=make_sustained_musical_tone(48_000, 2.2),
                    sample_rate=48_000,
                    radius_norm=0.62,
                    angle_rad=0.4,
                    gain=12.0,
                    start_time_s=0.05,
                    dc_remove=True,
                    label="chord",
                )
            ],
            strike_events=[],
            duration_s=4.2,
            tier_override="standard",
        )
        record_case(
            "E02",
            "Sustained Chord Resonator Effect",
            "E02_external_sustained_chord_resonator.wav",
            ["render-events", "--preset", "presets/cy5_bright_ride.json", "--quality", "standard", "--events", str(e02_p)],
            py_e02["audio"],
            is_deterministic=True,
        )

        # --- FULL NONLINEAR SAV N01..N02 ---
        # N01: 16" Thin Crash Full Nonlinear SAV Hard Strike (Deterministic!)
        crash_ev = _load_events_json(CYMBALIUM_ROOT / "examples/crash_hard_edge.json")
        py_n01 = render_cymbal(art_crash16_full, crash_ev, 4.0, tier_override="full")
        py_sav_res = py_n01.get("sav_result")
        py_sav_diag = (
            {
                "peak_v_nl_ratio": round(float(py_sav_res.peak_v_nl_ratio), 6),
                "rel_energy_balance_err": float(py_sav_res.rel_energy_balance_err),
                "sav_min_arg": round(float(py_sav_res.sav_min_arg), 6),
            }
            if py_sav_res is not None
            else {}
        )
        n01_wav, n01_y, n01_diag = record_case(
            "N01",
            "16\" Thin Crash Full Nonlinear SAV (Hard)",
            "N01_crash16_full_sav_hard.wav",
            [
                "render-events",
                "--preset",
                "presets/cy5_crash_16_thin.json",
                "--quality",
                "full",
                "--events",
                "examples/crash_hard_edge.json",
                "--duration",
                "4.0",
                "--adapt-zones",
            ],
            py_n01["audio"],
            py_sav_diag,
            is_deterministic=True,
            search_lag=24,
        )

        # N02: Same 16" Crash Hard Strike with Linear Standard + Stochastic Medium (for direct comparison!)
        py_sc_med = StochasticConfig(
            enabled=True,
            randomness=0.65,
            excitation_noise=0.40,
            strike_variation=0.45,
            modal_drift=0.45,
            modal_diffusion=0.65,
            shimmer=0.35,
        )
        py_n02 = render_cymbal_stochastic(art_crash16_std, crash_ev, 4.0, py_sc_med)
        n02_wav, n02_y, _ = record_case(
            "N02",
            "16\" Thin Crash Standard + Stochastic (Hard)",
            "N02_crash16_linear_stoch_hard.wav",
            [
                "render-events",
                "--preset",
                "presets/cy5_crash_16_thin.json",
                "--quality",
                "standard",
                "--stochastic",
                "medium",
                "--events",
                "examples/crash_hard_edge.json",
                "--duration",
                "4.0",
                "--adapt-zones",
            ],
            py_n02["audio"],
        )

        # --- COMBINED MIX M01: Ride (Sizzle) + 18" Crash + Hi-Hat Groove (Rust stems summed!) ---
        m01_crash_wav = tmp / "m01_crash18.wav"
        _run_rust_cli(
            [
                "render-hit",
                "--preset",
                "presets/cy5_crash_18_medium.json",
                "--quality",
                "standard",
                "--stochastic",
                "medium",
                "--zone",
                "edge",
                "--time",
                "2.27",
                "--velocity",
                "0.82",
                "--hardness",
                "0.68",
                "--duration",
                "5.2",
                "--adapt-zones",
                "--out",
                str(m01_crash_wav),
            ]
        )
        m01_c18, _ = read_wav(m01_crash_wav)
        n_m01 = max(len(h06_y), len(s01_y), len(m01_c18))
        mix = np.zeros(n_m01, dtype=np.float64)
        mix[: len(s01_y)] += 0.65 * s01_y
        mix[: len(h06_y)] += 0.55 * h06_y
        mix[: len(m01_c18)] += 0.48 * m01_c18
        m01_wav = OUT_WAV_DIR / "M01_combined_ride_crash_hihat.wav"
        save_wav(m01_wav, mix, 48_000)
        m01_norm = OUT_NORM_DIR / "M01_combined_ride_crash_hihat_norm_-1dBFS.wav"
        save_wav(m01_norm, normalize_audio(mix, -1.0), 48_000)
        m01_ac = _acoustic_summary(mix, 48_000, "rust_M01")
        cases_report["M01"] = {
            "id": "M01",
            "title": "Combined Ride(Sizzle) + 18\" Crash + Hi-Hat Groove",
            "wav_file": "outputs/wav/cy6c/M01_combined_ride_crash_hihat.wav",
            "wav_sha256": _sha256_file(m01_wav),
            "deterministic": False,
            "rust_acoustic": m01_ac,
            "rust_diagnostics": {"peak": float(np.max(np.abs(mix))), "rms": float(np.sqrt(np.mean(mix * mix)))},
        }
        print(
            f"  [M01] {'Combined Ride+Crash+HiHat Mix':40s} | peak={m01_ac['peak_dbfs']:6.2f} dBFS | cent={m01_ac['centroid_hz']:6.0f} Hz",
            flush=True,
        )

        # 4. Invariants: Multi-seed variation, Block-size invariance (64/512/4096), Long 12 s stability, SAV gamma=0
        print("\n=== 4. Additional CY6c Invariants & Multi-Seed Audit ===", flush=True)
        invariants: dict[str, Any] = {}

        # 4a. Block-size invariance via CLI (--block-size 64 vs 512 vs 4096) on Hi-Hat, Sizzle, Brush, Full SAV
        bs_checks = []
        for label, base_cmd in [
            ("hihat_groove", ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", "examples/hihat_groove.json", "--duration", "1.5"]),
            ("sizzle_rivet", ["render-events", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--sizzle", "rivet_medium", "--events", "examples/jazz_swing_ride.json", "--duration", "1.5"]),
            ("brush_ride", ["render-events", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--events", "examples/brush_jazz_swing.json", "--duration", "1.5"]),
            ("full_sav_crash", ["render-events", "--preset", "presets/cy5_crash_16_thin.json", "--quality", "full", "--events", "examples/crash_hard_edge.json", "--duration", "1.0"]),
        ]:
            hashes = {}
            for bs in (64, 512, 4096):
                p_out = tmp / f"bs_{label}_{bs}.wav"
                _run_rust_cli([*base_cmd, "--block-size", str(bs), "--out", str(p_out)])
                hashes[str(bs)] = _sha256_file(p_out)
            eq = len(set(hashes.values())) == 1
            bs_checks.append({"case": label, "bit_exact_64_512_4096": eq, "sha256": hashes["512"]})
            print(f"  Block-size invariance (64/512/4096) {label:16s}: {eq}", flush=True)
        assert all(x["bit_exact_64_512_4096"] for x in bs_checks)
        invariants["block_size_invariance"] = bs_checks

        # 4b. Multi-seed stability (3 seeds) for stochastic features
        def _brush_json(preset_name: str, seed: int) -> str:
            p_br = tmp / f"br_{preset_name}_{seed}.json"
            _write_seq_json(p_br, {"preset": preset_name, "seed": seed})
            return str(p_br)

        multiseed = {}
        for label, cmd_fn in [
            ("H04_pedal_chick", lambda s: ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", "examples/hihat_pedal_chick.json", "--chick-seed", str(s)]),
            ("S01_rivet_sizzle", lambda s: ["render-events", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--sizzle", _sizzle_json("rivet_medium", s), "--events", "examples/jazz_swing_ride.json", "--duration", "3.0"]),
            ("X05_brush_ride", lambda s: ["render-events", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--brush", _brush_json("ride_v2", s), "--events", "examples/brush_jazz_swing.json", "--duration", "3.0"]),
        ]:
            rms_vals, cent_vals = [], []
            for sd in (1001, 2002, 3003):
                p_out = tmp / f"ms_{label}_{sd}.wav"
                _run_rust_cli([*cmd_fn(sd), "--out", str(p_out)])
                yy, _ = read_wav(p_out)
                ac = _acoustic_summary(yy, 48_000, f"{label}_{sd}")
                rms_vals.append(ac["rms_dbfs"])
                cent_vals.append(ac["centroid_hz"])
            multiseed[label] = {
                "seeds": [1001, 2002, 3003],
                "rms_dbfs_span": round(max(rms_vals) - min(rms_vals), 3),
                "centroid_hz_span": round(max(cent_vals) - min(cent_vals), 1),
                "rms_dbfs_values": rms_vals,
                "centroid_hz_values": cent_vals,
            }
            print(
                f"  Multi-seed {label:18s}: dRMS_span={multiseed[label]['rms_dbfs_span']:.3f} dB | dCent_span={multiseed[label]['centroid_hz_span']:.1f} Hz",
                flush=True,
            )
        invariants["multiseed_stability"] = multiseed

        # 4c. Long 12 s stability check (Sizzle + Full SAV + Hi-Hat)
        long_checks = []
        for label, cmd in [
            ("sizzle_12s", ["render-hit", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--sizzle", "chain", "--zone", "bow", "--velocity", "0.85", "--duration", "12.0"]),
            ("hihat_open_12s", ["render-hit", "--preset", "presets/cy5_hihat_14_pair.json", "--gap-mm", "14.0", "--open-shimmer", "0.35", "--zone", "edge", "--velocity", "0.85", "--duration", "12.0"]),
            ("full_sav_10s", ["render-hit", "--preset", "presets/cy5_crash_16_thin.json", "--quality", "full", "--zone", "edge", "--velocity", "0.95", "--duration", "10.0"]),
        ]:
            p_out = tmp / f"long_{label}.wav"
            d_out = tmp / f"long_{label}_diag.json"
            _run_rust_cli([*cmd, "--dump-diagnostics", str(d_out), "--out", str(p_out)])
            yy, _ = read_wav(p_out)
            dd = json.loads(d_out.read_text(encoding="utf-8"))
            early_rms = float(np.sqrt(np.mean(yy[2000:24000] ** 2)))
            tail_rms = float(np.sqrt(np.mean(yy[-48000:] ** 2)))
            decayed = tail_rms < early_rms * 0.15
            long_checks.append(
                {
                    "case": label,
                    "all_finite": dd["all_finite"],
                    "early_rms": round(early_rms, 6),
                    "last_1s_rms": round(tail_rms, 6),
                    "cleanly_decayed": decayed,
                    "render_time_s": dd["render_time_s"],
                }
            )
            print(f"  Long stability {label:16s}: finite={dd['all_finite']} decayed={decayed} (early={early_rms:.4f} -> tail={tail_rms:.6f})", flush=True)
            assert dd["all_finite"] and decayed
        invariants["long_stability"] = long_checks

        # 4d. SAV gamma=0 linear limit check via CLI
        sav_lin_wav = tmp / "sav_gamma0.wav"
        sav_lin_diag = tmp / "sav_gamma0_diag.json"
        _run_rust_cli(
            [
                "render-events",
                "--preset",
                "presets/cy5_crash_16_thin.json",
                "--quality",
                "full",
                "--sav-gamma",
                "0.0",
                "--events",
                "examples/crash_hard_edge.json",
                "--duration",
                "2.0",
                "--adapt-zones",
                "--dump-diagnostics",
                str(sav_lin_diag),
                "--out",
                str(sav_lin_wav),
            ]
        )
        d_g0 = json.loads(sav_lin_diag.read_text(encoding="utf-8"))
        assert d_g0["sav"]["peak_v_nl_ratio"] == 0.0
        invariants["sav_gamma0_audit"] = d_g0["sav"]
        invariants["sav_n01_full_audit"] = n01_diag["sav"]

        # 5. Standalone Release Build Benchmarks (Single Thread, Isolated Peak RSS!)
        print("\n=== 5. Single-Thread Release Build Benchmarks (Standalone Peak RSS) ===", flush=True)
        benchmarks: dict[str, Any] = {}
        bench_specs = [
            ("hihat_groove_5.2s", 5.2, ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", "examples/hihat_groove.json", "--out", str(tmp / "b_hh.wav")]),
            ("hihat_pedal_chick_2.4s", 2.4, ["render-events", "--preset", "presets/cy5_hihat_14_pair.json", "--events", "examples/hihat_pedal_chick.json", "--out", str(tmp / "b_chk.wav")]),
            ("mallet_hertz_3.6s", 3.6, ["render-hit", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--mallet", "soft_felt", "--mallet-mode", "hertz", "--duration", "3.6", "--out", str(tmp / "b_mh.wav")]),
            ("mallet_smooth_pulse_3.6s", 3.6, ["render-hit", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--mallet", "soft_felt", "--mallet-mode", "smooth_pulse", "--duration", "3.6", "--out", str(tmp / "b_mp.wav")]),
            ("brush_ride_jazz_4.8s", 4.8, ["render-events", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--events", "examples/brush_jazz_swing.json", "--out", str(tmp / "b_br.wav")]),
            ("sizzle_rivet_ride_4.8s", 4.8, ["render-events", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--sizzle", "rivet_medium", "--events", "examples/jazz_swing_ride.json", "--duration", "4.8", "--out", str(tmp / "b_szr.wav")]),
            ("sizzle_chain_ride_4.8s", 4.8, ["render-events", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--sizzle", "chain", "--events", "examples/jazz_swing_ride.json", "--duration", "4.8", "--out", str(tmp / "b_szc.wav")]),
            ("external_audio_4.2s", 4.2, ["render-events", "--preset", "presets/cy4_natural_ride.json", "--quality", "standard", "--events", "examples/external_resonator.json", "--out", str(tmp / "b_ext.wav")]),
            ("crash16_full_sav_4.0s", 4.0, ["render-events", "--preset", "presets/cy5_crash_16_thin.json", "--quality", "full", "--events", "examples/crash_hard_edge.json", "--duration", "4.0", "--out", str(tmp / "b_sav.wav")]),
            ("crash16_std_stoch_4.0s", 4.0, ["render-events", "--preset", "presets/cy5_crash_16_thin.json", "--quality", "standard", "--stochastic", "medium", "--events", "examples/crash_hard_edge.json", "--duration", "4.0", "--out", str(tmp / "b_st.wav")]),
        ]
        for bname, dur, cmd in bench_specs:
            b = _measure_standalone_rust_bench(cmd, dur)
            benchmarks[bname] = {"audio_duration_s": dur, **b}
            print(
                f"  {bname:26s} | wall={b['wall_time_s']:.4f} s | RTF={b['rtf']:.4f}x | PeakRSS={b['standalone_peak_rss_mb']:.2f} MB",
                flush=True,
            )

    # 6. Collect SHA-256 hashes for all generated CY6c WAVs
    wav_hashes: dict[str, str] = {}
    for p in sorted(OUT_WAV_DIR.rglob("*.wav")):
        rel = p.relative_to(CYMBALIUM_ROOT).as_posix()
        wav_hashes[rel] = _sha256_file(p)

    full_report = {
        "phase": "CY6c",
        "elapsed_total_s": round(time.perf_counter() - t_start_all, 2),
        "regression_cy6a_cy6b": reg_report,
        "cases": cases_report,
        "invariants": invariants,
        "benchmarks_release_single_thread": benchmarks,
        "wav_count_total": len(wav_hashes),
    }
    _atomic_write_json(OUT_META_DIR / "cy6c_verification.json", full_report)
    _atomic_write_json(OUT_META_DIR / "cy6c_wav_hashes.json", wav_hashes)
    _atomic_write_json(
        OUT_META_DIR / "cy6c_f64_reference.json",
        {
            "purpose": "Fixed CY6c f64 scalar numerical reference snapshot for CY6d f32/SIMD & WASM regression verification.",
            "cases": f64_reference,
            "sav_n01_diagnostics": n01_diag["sav"],
        },
    )
    print(f"\nCY6c verification complete in {full_report['elapsed_total_s']:.1f} s ({len(wav_hashes)} WAVs hashed).", flush=True)


if __name__ == "__main__":
    main()
