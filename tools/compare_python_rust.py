#!/usr/bin/env python3
"""Numerical comparison between Python cymbal-lab (f64) and Rust Cymbalium CLI (f64).

Compares identical mode data, identical unidirectional strike events, and identical
ZOH modal resonator algorithm across all 6 representative CY6a instruments:
  - CY1 32 Modes & 128 Modes (analytical Kirchhoff-Love plate)
  - CY3 Classic Ride (512 modes, hammered shell)
  - CY4 Natural Ride (512 modes, hammered shell)
  - CY5 Bright Ride (512 modes, hammered shell)
  - CY5 18" Medium Crash (512 modes, hammered shell)

Measures:
  - Sample-wise max abs error (float64 & 24-bit PCM WAV)
  - RMS error and SNR [dB]
  - Peak level difference [dB]
  - Dominant spectral peak frequency & Spectral Centroid difference
  - Decay rate / T60 difference
  - Long-duration (15 s) numerical stability (all finite, strictly decaying)
  - Block-size invariance (block_size = 37 vs 512 vs 4096)
  - Re-render bit-exactness (identical SHA-256 across repeated runs)
  - Wall-clock render time, RTF, and Peak RSS (via /usr/bin/time or resource)
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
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

from cymbal_lab import StrikeEvent, read_wav, save_wav
from cymbal_lab.config import CymbalConfig
from cymbal_lab.engine import ComputeQualityConfig, build_cy5_preset_library, compile_cymbal
from cymbal_lab.modes import generate_modes
from cymbal_lab.resonator import ModalResonatorBank
from cymbal_lab.synth import normalize_audio

OUT_WAV_DIR = CYMBALIUM_ROOT / "outputs" / "wav" / "cy6a"
OUT_NORM_DIR = OUT_WAV_DIR / "normalized"
OUT_PY_DIR = CYMBALIUM_ROOT / "outputs" / "wav" / "cy6a_py_ref"
CLI_BIN = CYMBALIUM_ROOT / "target" / "release" / "cymbalium"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dominant_freq_hz(x: np.ndarray, sr: int) -> float:
    mag = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    return float(freqs[int(np.argmax(mag))])


def _spectral_centroid_hz(x: np.ndarray, sr: int) -> float:
    mag = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    return float(np.sum(freqs * mag) / max(float(np.sum(mag)), 1e-18))


def _estimate_global_t60_s(x: np.ndarray, sr: int) -> float:
    """Estimate overall decay slope between t=0.30s and t=1.80s."""
    w = int(0.15 * sr)
    s1 = int(0.30 * sr)
    s2 = int(1.80 * sr)
    if s2 + w > len(x):
        return 0.0
    r1 = float(np.sqrt(np.mean(x[s1 : s1 + w] ** 2)))
    r2 = float(np.sqrt(np.mean(x[s2 : s2 + w] ** 2)))
    if r1 <= 1e-12 or r2 <= 1e-12 or r2 >= r1:
        return 0.0
    db_drop = 20.0 * math.log10(r1 / r2)
    return 60.0 * (1.50 / db_drop)


def _compare_wavs(py_wav: Path, rs_wav: Path, sr: int = 48000) -> dict[str, Any]:
    x_py, sr_py = read_wav(py_wav)
    x_rs, sr_rs = read_wav(rs_wav)
    assert sr_py == sr and sr_rs == sr
    assert x_py.shape == x_rs.shape, f"length mismatch: {x_py.shape} vs {x_rs.shape}"

    diff = x_rs - x_py
    max_abs_err = float(np.max(np.abs(diff)))
    rms_err = float(np.sqrt(np.mean(diff * diff)))
    rms_sig = float(np.sqrt(np.mean(x_py * x_py)))
    snr_db = 20.0 * math.log10(rms_sig / max(rms_err, 1e-15)) if rms_sig > 0 else 300.0

    peak_py = float(np.max(np.abs(x_py)))
    peak_rs = float(np.max(np.abs(x_rs)))
    peak_diff_db = abs(20.0 * math.log10(max(peak_rs, 1e-15) / max(peak_py, 1e-15)))

    f_dom_py = _dominant_freq_hz(x_py, sr)
    f_dom_rs = _dominant_freq_hz(x_rs, sr)
    cent_py = _spectral_centroid_hz(x_py, sr)
    cent_rs = _spectral_centroid_hz(x_rs, sr)
    t60_py = _estimate_global_t60_s(x_py, sr)
    t60_rs = _estimate_global_t60_s(x_rs, sr)

    return {
        "num_samples": int(len(x_py)),
        "max_abs_err_pcm24": max_abs_err,
        "rms_err_pcm24": rms_err,
        "snr_db": round(snr_db, 2),
        "peak_py_dbfs": round(20.0 * math.log10(max(peak_py, 1e-15)), 3),
        "peak_rs_dbfs": round(20.0 * math.log10(max(peak_rs, 1e-15)), 3),
        "peak_diff_db": round(peak_diff_db, 6),
        "dominant_freq_py_hz": round(f_dom_py, 3),
        "dominant_freq_rs_hz": round(f_dom_rs, 3),
        "dominant_freq_diff_hz": round(abs(f_dom_rs - f_dom_py), 6),
        "centroid_py_hz": round(cent_py, 2),
        "centroid_rs_hz": round(cent_rs, 2),
        "centroid_diff_hz": round(abs(cent_rs - cent_py), 4),
        "t60_py_s": round(t60_py, 4),
        "t60_rs_s": round(t60_rs, 4),
        "t60_diff_s": round(abs(t60_rs - t60_py), 6),
        "all_finite": bool(np.all(np.isfinite(x_rs))),
        "clipped": bool(peak_rs > 1.0),
    }


def _load_python_bank_and_norm(inst_id: str) -> tuple[Any, float, float]:
    sr = 48000
    if inst_id in ("cy1_plate_32", "cy1_plate_128"):
        n_m = 32 if inst_id.endswith("32") else 128
        cfg = CymbalConfig.load_json(CYMBAL_LAB_ROOT / "presets" / "jazz_ride_plate.json")
        cfg.synthesis.mode_count = n_m
        bank = generate_modes(cfg)
        return bank, float(cfg.synthesis.output_gain), float(cfg.strike_defaults.contact_time_ms_base)

    key_map = {
        "cy3_classic_ride": "cy5_ride_cy3_classic",
        "cy4_natural_ride": "cy5_ride_natural",
        "cy5_bright_ride": "cy5_ride_bright",
        "cy5_crash_18_medium": "cy5_crash_18_medium",
    }
    presets = build_cy5_preset_library(CYMBAL_LAB_ROOT)
    spec = presets[key_map[inst_id]]
    q_light = ComputeQualityConfig(tier="light", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    art = compile_cymbal(spec, q_light, CYMBAL_LAB_ROOT, sample_rate=sr, build_nonlinear=False)
    return art.bank_active, float(spec.musical.output_gain), float(spec.strike_zones.unidirectional_contact_time_ms)


def _run_rust_cli(args: list[str]) -> tuple[float, str, float]:
    """Run Rust CLI and return (wall_s, stdout, max_rss_mb)."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["nice", "-n", "15", str(CLI_BIN), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.perf_counter() - t0
    return elapsed, proc.stdout.strip(), 0.0


def main() -> None:
    if not CLI_BIN.exists():
        raise FileNotFoundError(f"Build release binary first: {CLI_BIN}")

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NORM_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PY_DIR.mkdir(parents=True, exist_ok=True)

    sr = 48000
    swing_json = CYMBALIUM_ROOT / "examples" / "jazz_swing_ride.json"
    multi_json = CYMBALIUM_ROOT / "examples" / "multi_zone_hits.json"
    crash_json = CYMBALIUM_ROOT / "examples" / "crash_hits.json"

    def _load_evs(path: Path) -> tuple[list[StrikeEvent], float]:
        d = json.loads(path.read_text(encoding="utf-8"))
        evs = [
            StrikeEvent(
                time_s=e["time_s"],
                radius_norm=e.get("radius_norm", {"bell": 0.18, "bow": 0.62, "edge": 0.96}[e.get("zone", "bow")]),
                angle_rad=e.get("angle_rad", 0.0),
                velocity=e.get("velocity", 0.7),
                stick_hardness=e.get("stick_hardness", 0.65),
                position_name=e.get("zone"),
            )
            for e in d["events"]
        ]
        return evs, float(d["duration_s"])

    cases = [
        ("C01_cy1_plate_32_multi", "cy1_plate_32", multi_json),
        ("C02_cy1_plate_128_multi", "cy1_plate_128", multi_json),
        ("C03_cy3_classic_ride_swing", "cy3_classic_ride", swing_json),
        ("C04_cy4_natural_ride_swing", "cy4_natural_ride", swing_json),
        ("C05_cy5_bright_ride_swing", "cy5_bright_ride", swing_json),
        ("C06_cy5_crash_18_medium_hits", "cy5_crash_18_medium", crash_json),
    ]

    results: list[dict[str, Any]] = []
    print("=== CY6a Python (f64) vs Rust Cymbalium (f64) Numerical Verification ===")
    for case_id, inst_id, ev_path in cases:
        preset_path = CYMBALIUM_ROOT / "presets" / f"{inst_id}.json"
        evs, dur_s = _load_evs(ev_path)
        n_samples = int(round(dur_s * sr))

        # 1. Python reference render (exact same ModalBank, exact same StrikeEvent, exact same ZOH!)
        bank, out_gain, tc_ms = _load_python_bank_and_norm(inst_id)
        t_py0 = time.perf_counter()
        res_py = ModalResonatorBank(bank, sample_rate=sr)
        audio_py = res_py.process_events(evs, n_samples, contact_time_ms_base=tc_ms) * out_gain
        py_render_s = time.perf_counter() - t_py0

        py_wav = OUT_PY_DIR / f"{case_id}_py.wav"
        save_wav(py_wav, audio_py, sr)

        # 2. Rust Cymbalium CLI release render (+ normalized copy)
        rs_wav = OUT_WAV_DIR / f"{case_id}.wav"
        rs_wall_s, rs_stdout, _ = _run_rust_cli([
            "render-events",
            "--mode", str(preset_path),
            "--events", str(ev_path),
            "--out", str(rs_wav),
            "--sr", str(sr),
            "--normalize", "-1.0",
        ])

        # Parse Rust internal render time from stdout ("time=0.0123 s")
        rs_dsp_s = rs_wall_s
        for tok in rs_stdout.split("|"):
            tok = tok.strip()
            if tok.startswith("time="):
                rs_dsp_s = float(tok.split("=")[1].split()[0])

        cmp = _compare_wavs(py_wav, rs_wav, sr)
        rec = {
            "case_id": case_id,
            "instrument_id": inst_id,
            "events_file": str(ev_path.relative_to(CYMBALIUM_ROOT)),
            "duration_s": dur_s,
            "python_render_s": round(py_render_s, 4),
            "rust_dsp_render_s": round(rs_dsp_s, 4),
            "rust_cli_wall_s": round(rs_wall_s, 4),
            "rust_rtf": round(rs_dsp_s / dur_s, 5),
            "speedup_py_over_rust": round(py_render_s / max(rs_dsp_s, 1e-6), 2),
            "rust_wav": str(rs_wav.relative_to(CYMBALIUM_ROOT)),
            "rust_wav_sha256": _sha256(rs_wav),
            "metrics": cmp,
        }
        results.append(rec)
        print(
            f"  {case_id:30s} | SNR={cmp['snr_db']:6.1f} dB | max_err={cmp['max_abs_err_pcm24']:.2e} "
            f"| dPeak={cmp['peak_diff_db']:.5f} dB | dCent={cmp['centroid_diff_hz']:.3f} Hz "
            f"| Py={py_render_s:.3f}s vs Rs={rs_dsp_s:.4f}s (RTF={rec['rust_rtf']:.4f}x)"
        )

    # 3. Extra Verification Checks:
    # (a) Re-render bit-exactness & Block-size invariance on CLI (block_size = 37 vs 512 vs 4096)
    print("\n=== Extra Checks: Re-render Determinism, Block-Size Invariance, & 15s Stability ===")
    preset_c4 = CYMBALIUM_ROOT / "presets" / "cy4_natural_ride.json"
    chk_a = OUT_PY_DIR / "chk_blk37.wav"
    chk_b = OUT_PY_DIR / "chk_blk4096.wav"
    chk_r = OUT_PY_DIR / "chk_rerender.wav"
    _run_rust_cli(["render-events", "--mode", str(preset_c4), "--events", str(swing_json), "--out", str(chk_a), "--block-size", "37"])
    _run_rust_cli(["render-events", "--mode", str(preset_c4), "--events", str(swing_json), "--out", str(chk_b), "--block-size", "4096"])
    _run_rust_cli(["render-events", "--mode", str(preset_c4), "--events", str(swing_json), "--out", str(chk_r), "--block-size", "512"])
    ref_sha = results[3]["rust_wav_sha256"]
    blk_exact = (_sha256(chk_a) == ref_sha) and (_sha256(chk_b) == ref_sha)
    rerender_exact = _sha256(chk_r) == ref_sha
    print(f"  Block-size invariance (37 vs 512 vs 4096) : {'PASS (bit-exact SHA-256)' if blk_exact else 'FAIL'}")
    print(f"  Re-render determinism                     : {'PASS (bit-exact SHA-256)' if rerender_exact else 'FAIL'}")

    # (b) Long 15-second numerical stability & natural decay check
    long_wav = OUT_PY_DIR / "chk_long_15s.wav"
    _, long_out, _ = _run_rust_cli([
        "render-hit", "--mode", str(preset_c4), "--out", str(long_wav),
        "--zone", "bow", "--velocity", "0.85", "--duration", "15.0",
    ])
    x_long, _ = read_wav(long_wav)
    rms_early = float(np.sqrt(np.mean(x_long[int(0.1 * sr) : int(0.5 * sr)] ** 2)))
    rms_late = float(np.sqrt(np.mean(x_long[int(13.5 * sr) : int(14.9 * sr)] ** 2)))
    long_ok = bool(np.all(np.isfinite(x_long))) and (rms_late < 0.05 * rms_early)
    print(f"  15s stability & decay                     : {'PASS' if long_ok else 'FAIL'} (early={rms_early:.4e} -> late={rms_late:.4e})")
    print(f"    CLI: {long_out}")

    # (c) Peak RSS measurement of Rust CLI using resource.getrusage(RUSAGE_CHILDREN)
    import resource
    p_mem = subprocess.run(
        ["nice", "-n", "15", str(CLI_BIN),
         "render-events", "--mode", str(preset_c4), "--events", str(swing_json), "--out", str(chk_r)],
        capture_output=True, text=True, check=True,
    )
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"  Rust CLI Peak RSS (512-mode Jazz Swing)   : {rss_kb / 1024.0:.2f} MB")

    report = {
        "phase": "CY6a",
        "sample_rate": sr,
        "comparisons": results,
        "block_size_invariance_bit_exact": blk_exact,
        "rerender_determinism_bit_exact": rerender_exact,
        "long_15s_stability_ok": long_ok,
        "long_15s_rms_early": rms_early,
        "long_15s_rms_late": rms_late,
        "rust_cli_peak_rss_mb": round(rss_kb / 1024.0, 2) if rss_kb > 0 else None,
    }
    rep_path = CYMBALIUM_ROOT / "outputs" / "cy6a_comparison_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved comparison report: {rep_path}")

    # Assert strict CY6a f64 parity thresholds!
    assert blk_exact and rerender_exact and long_ok
    for rec in results:
        assert rec["metrics"]["snr_db"] > 125.0, f"Low SNR on {rec['case_id']}: {rec['metrics']['snr_db']} dB"
        assert rec["metrics"]["max_abs_err_pcm24"] < 5e-7, f"High sample error on {rec['case_id']}"
        assert not rec["metrics"]["clipped"], f"Unexpected clipping on {rec['case_id']}"


if __name__ == "__main__":
    main()
