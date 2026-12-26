#!/usr/bin/env python3
"""CY6b Python vs Rust numerical verification, listening WAV generation, and benchmarking.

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
from cymbal_lab.reference_analysis import analyze_cymbal_recording_detailed
from cymbal_lab.stochastic import StochasticConfig, _event_uniform, _splitmix64_next, render_cymbal_stochastic
from cymbal_lab.strike import StrikeEvent
from cymbal_lab.synth import normalize_audio

RUST_CLI = CYMBALIUM_ROOT / "target" / "release" / "cymbalium"
OUT_WAV_DIR = CYMBALIUM_ROOT / "outputs" / "wav" / "cy6b"
OUT_PY_DIR = OUT_WAV_DIR / "python_ref"
OUT_META_DIR = CYMBALIUM_ROOT / "outputs" / "metadata"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _rotl64(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & 0xFFFFFFFFFFFFFFFF


def _py_splitmix64_step(state: int) -> tuple[int, int]:
    s = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return s, z


def _py_xoshiro256pp_seq(seed: int, count: int) -> list[str]:
    s_sm = seed & 0xFFFFFFFFFFFFFFFF
    st = []
    for _ in range(4):
        s_sm, z = _py_splitmix64_step(s_sm)
        st.append(z)
    if st == [0, 0, 0, 0]:
        st[0] = 1
    out = []
    for _ in range(count):
        res = (_rotl64((st[0] + st[3]) & 0xFFFFFFFFFFFFFFFF, 23) + st[0]) & 0xFFFFFFFFFFFFFFFF
        t = (st[1] << 17) & 0xFFFFFFFFFFFFFFFF
        st[2] ^= st[0]
        st[3] ^= st[1]
        st[1] ^= st[2]
        st[0] ^= st[3]
        st[2] ^= t
        st[3] = _rotl64(st[3], 45)
        out.append(f"{res:016x}")
    return out


def verify_prng_parity() -> dict[str, Any]:
    print("\n=== 1. PRNG Exact 64-bit Integer Parity (Python vs Rust CLI) ===", flush=True)
    results = []
    all_exact = True
    for seed in (0, 101, 202, 303, 99999):
        proc = subprocess.run(
            [str(RUST_CLI), "prng-vectors", str(seed), "32"],
            check=True,
            capture_output=True,
            text=True,
        )
        rust_vec = json.loads(proc.stdout)

        # Reference SplitMix64
        s = seed
        py_sm = []
        for _ in range(32):
            s, z = _py_splitmix64_step(s)
            py_sm.append(f"{z:016x}")
        sm_ok = rust_vec["splitmix64_u64"] == py_sm

        # Reference Xoshiro256++
        py_xo = _py_xoshiro256pp_seq(seed, 32)
        xo_ok = rust_vec["xoshiro256pp_u64"] == py_xo

        # Reference event_uniform_signed (from cymbal_lab.stochastic._event_uniform!)
        py_ev = [_event_uniform(seed, i, (i % 5) + 1) for i in range(32)]
        ev_max_diff = max(abs(a - b) for a, b in zip(rust_vec["event_uniform_signed"], py_ev))
        ev_ok = ev_max_diff == 0.0

        ok = sm_ok and xo_ok and ev_ok
        all_exact = all_exact and ok
        results.append(
            {
                "seed": seed,
                "splitmix64_exact": sm_ok,
                "xoshiro256pp_exact": xo_ok,
                "event_uniform_max_diff": ev_max_diff,
                "all_exact": ok,
            }
        )
        print(
            f"  seed={seed:5d} | SplitMix64={sm_ok} | Xoshiro256++={xo_ok} | event_uniform_diff={ev_max_diff:.2e}",
            flush=True,
        )
    assert all_exact, "PRNG parity mismatch!"
    return {"all_exact": all_exact, "seeds_tested": results}


def _load_events_json(path: Path) -> tuple[list[StrikeEvent], float, bool]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    dur = float(obj["duration_s"])
    adapt = bool(obj.get("adapt_zones", False))
    evs = []
    for item in obj["events"]:
        zone = item.get("zone")
        r = item.get("radius_norm")
        if r is None:
            r = {"bell": 0.18, "bow": 0.62, "edge": 0.96}.get(zone or "bow", 0.62)
        evs.append(
            StrikeEvent(
                time_s=float(item["time_s"]),
                radius_norm=float(r),
                angle_rad=float(item.get("angle_rad", 0.0)),
                velocity=float(item.get("velocity", 0.70)),
                stick_hardness=float(item.get("stick_hardness", 0.65)),
                position_name=zone,
            )
        )
    return evs, dur, adapt


def _waveform_diff_metrics(py_audio: np.ndarray, rs_audio: np.ndarray) -> dict[str, float]:
    n = min(len(py_audio), len(rs_audio))
    a = py_audio[:n]
    b = rs_audio[:n]
    diff = a - b
    max_abs = float(np.max(np.abs(diff)))
    rms_err = float(np.sqrt(np.mean(diff * diff)))
    sig_rms = float(np.sqrt(np.mean(a * a)))
    snr_db = 20.0 * math.log10(max(sig_rms, 1e-15) / max(rms_err, 1e-15))
    return {
        "max_abs_err": max_abs,
        "rms_err": rms_err,
        "snr_db": round(snr_db, 2),
    }


def _acoustic_summary(audio: np.ndarray, sr: int = 48000) -> dict[str, Any]:
    det = analyze_cymbal_recording_detailed(audio, sr, run_esprit=False)
    basic = det["basic"]
    fwt = det["flux_wash_tail"]
    mb = det["third_octave"]["macro_bands"]
    t60_vals = [v.get("median_t60_s") for v in mb.values() if v.get("median_t60_s") is not None]
    mean_t60 = float(np.mean(t60_vals)) if t60_vals else 0.0
    return {
        "peak_dbfs": round(float(basic["peak_dbfs"]), 3),
        "rms_dbfs": round(float(basic["rms_dbfs"]), 3),
        "centroid_hz": round(float(basic["global_spectral_centroid_hz"]), 1),
        "mean_t60_s": round(mean_t60, 3),
        "tail_mod_rms_pct": round(float(fwt.get("tail_mod_rms_pct", 0.0)), 2),
        "tail_autocorr_max": round(float(fwt.get("tail_max_autocorr_r", 0.0)), 4),
        "band_energy_pct": {k: round(float(v["energy_share_pct"]), 2) for k, v in mb.items()},
    }


def _run_rust_cli(
    preset_json: Path,
    events_json: Path,
    out_wav: Path,
    quality: str,
    stochastic: str,
    adapt_zones: bool = True,
    normalize: bool = True,
    block_size: int = 512,
    diag_json: Path | None = None,
    extra_args: list[str] | None = None,
) -> tuple[float, str]:
    cmd = [
        str(RUST_CLI),
        "render-events",
        "--mode",
        str(preset_json),
        "--events",
        str(events_json),
        "--out",
        str(out_wav),
        "--quality",
        quality,
        "--stochastic",
        stochastic,
        "--block-size",
        str(block_size),
    ]
    if adapt_zones:
        cmd.append("--adapt-zones")
    if normalize:
        cmd.extend(["--normalize", "-1.0"])
    if diag_json is not None:
        cmd.extend(["--dump-diagnostics", str(diag_json)])
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    return elapsed, proc.stdout.strip()


def _measure_standalone_peak_rss_mb(cmd: list[str]) -> float:
    """Measure true standalone child Peak RSS [MB] in a fresh minimal Python interpreter."""
    snippet = (
        "import resource, subprocess, sys; "
        "subprocess.run(sys.argv[1:], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", snippet, *cmd],
        check=True,
        capture_output=True,
        text=True,
    )
    return round(float(proc.stdout.strip()), 2)


def main() -> None:
    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PY_DIR.mkdir(parents=True, exist_ok=True)
    OUT_META_DIR.mkdir(parents=True, exist_ok=True)

    # 1. PRNG exact 64-bit parity
    prng_report = verify_prng_parity()

    # 2. Load cymbal-lab presets & compile once (cached FEM)
    print("\n=== 2. Compiling Python Reference Artifacts (Cached FEM) ===", flush=True)
    py_presets = build_cy5_preset_library(CYMBAL_LAB_ROOT)
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    arts = {
        "cy3_classic_ride": compile_cymbal(py_presets["cy5_ride_cy3_classic"], q_std, CYMBAL_LAB_ROOT, build_nonlinear=False),
        "cy4_natural_ride": compile_cymbal(py_presets["cy5_ride_natural"], q_std, CYMBAL_LAB_ROOT, build_nonlinear=False),
        "cy5_bright_ride": compile_cymbal(py_presets["cy5_ride_bright"], q_std, CYMBAL_LAB_ROOT, build_nonlinear=False),
        "cy5_crash_16_thin": compile_cymbal(py_presets["cy5_crash_16_thin"], q_std, CYMBAL_LAB_ROOT, build_nonlinear=False),
        "cy5_crash_18_medium": compile_cymbal(py_presets["cy5_crash_18_medium"], q_std, CYMBAL_LAB_ROOT, build_nonlinear=False),
    }

    swing_json = CYMBALIUM_ROOT / "examples" / "jazz_swing_ride.json"
    restrikes_json = CYMBALIUM_ROOT / "examples" / "lingering_restrikes.json"
    crash_hard_json = CYMBALIUM_ROOT / "examples" / "crash_hard_edge.json"
    crash_soft_json = CYMBALIUM_ROOT / "examples" / "crash_soft_edge.json"

    # 3. 10 Representative Listening WAVs + Deterministic & Stochastic Comparisons
    print("\n=== 3. Rendering & Comparing 10 Representative CY6b Listening WAV Pairs ===", flush=True)
    sc_off = StochasticConfig(enabled=False)
    sc_med = StochasticConfig(
        enabled=True, randomness=0.65, excitation_noise=0.40, strike_variation=0.45,
        modal_drift=0.45, modal_diffusion=0.65, shimmer=0.35,
    )
    sc_drift = StochasticConfig(
        enabled=True, randomness=1.0, modal_drift=0.65, drift_shared_fraction=0.0,
    )
    sc_givens = StochasticConfig(
        enabled=True, randomness=1.0, modal_diffusion=0.75,
    )
    sc_c16 = StochasticConfig(
        enabled=True, randomness=0.85, excitation_noise=0.55, wash=0.70, shimmer=0.60,
        modal_diffusion=0.80, modal_drift=0.45, strike_variation=0.35,
        noise_band_gains=(0.08, 0.30, 1.0), noise_num_points=4, shimmer_band_hz=(4500.0, 16500.0),
    )
    sc_c18 = StochasticConfig(
        enabled=True, randomness=0.50, excitation_noise=0.35, wash=0.40, shimmer=0.35,
        modal_diffusion=0.55, modal_drift=0.35, strike_variation=0.25,
        noise_band_gains=(0.10, 0.35, 1.0), noise_num_points=3,
    )

    jobs = [
        ("B01_classic_ride_std_swing.wav", "cy3_classic_ride", swing_json, "standard", "off", sc_off, True, "Classic Ride Standard Jazz Swing (Deterministic Hertz)"),
        ("B02_bright_ride_std_swing.wav", "cy5_bright_ride", swing_json, "standard", "off", sc_off, True, "Bright Ride Standard Jazz Swing (Deterministic Hertz)"),
        ("B03_natural_ride_std_off_swing.wav", "cy4_natural_ride", swing_json, "standard", "off", sc_off, True, "Natural Ride Standard Stochastic OFF Jazz Swing (Deterministic Hertz)"),
        ("B04_natural_ride_std_stoch_med_swing.wav", "cy4_natural_ride", swing_json, "standard", "medium", sc_med, False, "Natural Ride Standard + Medium Stochastic Jazz Swing"),
        ("B05_natural_ride_std_drift_only_swing.wav", "cy4_natural_ride", swing_json, "standard", "drift-only", sc_drift, False, "Natural Ride Standard + Independent OU Drift ONLY Jazz Swing"),
        ("B06_natural_ride_std_givens_only_swing.wav", "cy4_natural_ride", swing_json, "standard", "givens-only", sc_givens, False, "Natural Ride Standard + Givens Diffusion ONLY Jazz Swing"),
        ("B07_natural_ride_std_stoch_restrikes.wav", "cy4_natural_ride", restrikes_json, "standard", "medium", sc_med, False, "Natural Ride Standard + Medium Stochastic Lingering Restrikes"),
        ("B08_crash16_thin_stoch_hard.wav", "cy5_crash_16_thin", crash_hard_json, "standard", "crash-thin", sc_c16, False, "16\" Thin Crash Standard + Stochastic Hard Edge"),
        ("B09_crash16_thin_stoch_soft.wav", "cy5_crash_16_thin", crash_soft_json, "standard", "crash-thin", sc_c16, False, "16\" Thin Crash Standard + Stochastic Soft Edge"),
        ("B10_crash18_med_stoch_hard.wav", "cy5_crash_18_medium", crash_hard_json, "standard", "crash-medium", sc_c18, False, "18\" Medium Crash Standard + Stochastic Hard Edge"),
    ]

    wav_comparisons = []
    wav_hashes: dict[str, str] = {}
    hertz_diag_comparisons = []

    for fname, preset_id, ev_path, quality, rs_stoch_name, py_scfg, is_det, desc in jobs:
        preset_json = CYMBALIUM_ROOT / "presets" / f"{preset_id}.json"
        evs, dur_s, _ = _load_events_json(ev_path)
        rs_wav = OUT_WAV_DIR / fname
        py_wav = OUT_PY_DIR / f"{Path(fname).stem}_py.wav"
        diag_path = OUT_META_DIR / f"diag_{Path(fname).stem}.json"

        # Rust render
        rs_wall, _ = _run_rust_cli(
            preset_json, ev_path, rs_wav, quality=quality, stochastic=rs_stoch_name,
            adapt_zones=True, normalize=True, diag_json=diag_path,
        )
        rs_diag = json.loads(diag_path.read_text(encoding="utf-8"))
        rs_audio, _ = read_wav(rs_wav)

        # Python reference render (exact same events, adapt_zones=True via render_cymbal/render_cymbal_stochastic)
        py_t0 = time.perf_counter()
        py_res = render_cymbal_stochastic(arts[preset_id], evs, dur_s, py_scfg, tier_override=quality)  # type: ignore[arg-type]
        py_elapsed = time.perf_counter() - py_t0
        py_audio_raw = py_res["audio"]
        save_wav(py_wav, py_audio_raw, 48000)
        py_audio_q, _ = read_wav(py_wav)  # compare at PCM24 quantized level for fair WAV diff

        py_ac = _acoustic_summary(py_audio_q)
        rs_ac = _acoustic_summary(rs_audio)

        rec: dict[str, Any] = {
            "file": f"outputs/wav/cy6b/{fname}",
            "normalized_copy": f"outputs/wav/cy6b/normalized/{Path(fname).stem}_norm_-1dBFS.wav",
            "python_ref": f"outputs/wav/cy6b/python_ref/{Path(fname).stem}_py.wav",
            "description": desc,
            "preset_id": preset_id,
            "quality": quality,
            "stochastic": rs_stoch_name,
            "deterministic": is_det,
            "duration_s": round(dur_s, 3),
            "rust_render_s": round(float(rs_diag["render_time_s"]), 4),
            "rust_rtf": round(float(rs_diag["rtf"]), 4),
            "python_render_s": round(py_elapsed, 4),
            "speedup_x": round(py_elapsed / max(float(rs_diag["render_time_s"]), 1e-6), 2),
            "rust_acoustic": rs_ac,
            "python_acoustic": py_ac,
            "delta_rms_db": round(rs_ac["rms_dbfs"] - py_ac["rms_dbfs"], 3),
            "delta_peak_db": round(rs_ac["peak_dbfs"] - py_ac["peak_dbfs"], 3),
            "delta_centroid_hz": round(rs_ac["centroid_hz"] - py_ac["centroid_hz"], 1),
            "delta_t60_s": round(rs_ac["mean_t60_s"] - py_ac["mean_t60_s"], 3),
            "rust_stochastic_diag": rs_diag["stochastic"],
        }

        if is_det:
            wf = _waveform_diff_metrics(py_audio_q, rs_audio)
            rec["waveform_diff"] = wf

            # Compare every Hertz contact diagnostic between Python and Rust!
            py_sticks = py_res["stick_diagnostics"]
            rs_sticks = rs_diag["stick_diagnostics"]
            assert len(py_sticks) == len(rs_sticks), f"stick count mismatch on {fname}"
            max_dur_err = 0.0
            max_peak_rel = 0.0
            max_imp_rel = 0.0
            bounces_match = True
            min_f_all = 0.0
            for ps, rs in zip(py_sticks, rs_sticks):
                max_dur_err = max(max_dur_err, abs(ps.contact_duration_ms - rs["contact_duration_ms"]))
                max_peak_rel = max(max_peak_rel, abs(ps.peak_force_n - rs["peak_force_n"]) / max(ps.peak_force_n, 1e-12))
                max_imp_rel = max(max_imp_rel, abs(ps.total_impulse_ns - rs["total_impulse_ns"]) / max(ps.total_impulse_ns, 1e-12))
                bounces_match = bounces_match and (ps.num_contact_bounces == rs["num_contact_bounces"])
                min_f_all = min(min_f_all, rs["min_force_n"])
            hc = {
                "case": fname,
                "num_strikes": len(rs_sticks),
                "max_contact_duration_err_ms": max_dur_err,
                "max_peak_force_rel_err": max_peak_rel,
                "max_impulse_rel_err": max_imp_rel,
                "all_bounces_match": bounces_match,
                "min_force_n": min_f_all,
                "sample_strike0": rs_sticks[0],
            }
            rec["hertz_contact_parity"] = hc
            hertz_diag_comparisons.append(hc)
            print(
                f"  [DET]   {fname:42s} | SNR={wf['snr_db']:6.2f} dB | max_err={wf['max_abs_err']:.2e} "
                f"| imp_err={max_imp_rel:.2e} | bounces_ok={bounces_match} | Rust={rec['rust_render_s']:.3f}s ({rec['speedup_x']:.1f}x)",
                flush=True,
            )
        else:
            print(
                f"  [STOCH] {fname:42s} | dRMS={rec['delta_rms_db']:+.2f} dB | dCent={rec['delta_centroid_hz']:+.0f} Hz "
                f"| TailR py={py_ac['tail_autocorr_max']:.3f} rs={rs_ac['tail_autocorr_max']:.3f} | Rust={rec['rust_render_s']:.3f}s ({rec['speedup_x']:.1f}x)",
                flush=True,
            )

        wav_comparisons.append(rec)
        wav_hashes[f"outputs/wav/cy6b/{fname}"] = _sha256_file(rs_wav)
        norm_p = OUT_WAV_DIR / "normalized" / f"{Path(fname).stem}_norm_-1dBFS.wav"
        wav_hashes[f"outputs/wav/cy6b/normalized/{norm_p.name}"] = _sha256_file(norm_p)
        diag_path.unlink(missing_ok=True)

    # Also verify Deterministic Minimal-Hertz & Deterministic Vibrating Re-Strikes parity!
    print("\n=== 4. Additional Deterministic Parity: Minimal-Hertz & Vibrating Re-Strikes ===", flush=True)
    extra_det_cases = []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for label, preset_id, ev_path, quality in [
            ("minimal_hertz_natural_swing", "cy4_natural_ride", swing_json, "minimal-hertz"),
            ("standard_natural_restrikes_off", "cy4_natural_ride", restrikes_json, "standard"),
        ]:
            evs, dur_s, _ = _load_events_json(ev_path)
            rs_wav = tdp / f"{label}_rs.wav"
            py_wav = tdp / f"{label}_py.wav"
            diag_p = tdp / f"{label}_diag.json"
            _run_rust_cli(
                CYMBALIUM_ROOT / "presets" / f"{preset_id}.json",
                ev_path,
                rs_wav,
                quality=quality,
                stochastic="off",
                adapt_zones=True,
                normalize=False,
                diag_json=diag_p,
            )
            py_tier = "minimal_hertz" if quality == "minimal-hertz" else quality
            py_res = render_cymbal(arts[preset_id], evs, dur_s, tier_override=py_tier)  # type: ignore[arg-type]
            save_wav(py_wav, py_res["audio"], 48000)
            rs_a, _ = read_wav(rs_wav)
            py_a, _ = read_wav(py_wav)
            wf = _waveform_diff_metrics(py_a, rs_a)
            rs_d = json.loads(diag_p.read_text(encoding="utf-8"))
            py_s = py_res["stick_diagnostics"]
            rs_s = rs_d["stick_diagnostics"]
            max_imp_rel = max(
                abs(p.total_impulse_ns - r["total_impulse_ns"]) / max(p.total_impulse_ns, 1e-12)
                for p, r in zip(py_s, rs_s)
            )
            max_w_err = max(
                abs(p.cymbal_disp_at_impact_mm - r["cymbal_disp_at_impact_mm"])
                for p, r in zip(py_s, rs_s)
            )
            extra_det_cases.append(
                {
                    "case": label,
                    "quality": quality,
                    "waveform_diff": wf,
                    "max_impulse_rel_err": max_imp_rel,
                    "max_impact_disp_err_mm": max_w_err,
                    "all_bounces_match": all(p.num_contact_bounces == r["num_contact_bounces"] for p, r in zip(py_s, rs_s)),
                }
            )
            print(
                f"  [EXTRA-DET] {label:32s} | SNR={wf['snr_db']:6.2f} dB | max_err={wf['max_abs_err']:.2e} "
                f"| imp_err={max_imp_rel:.2e} | disp_err={max_w_err:.2e} mm",
                flush=True,
            )

    # 5. Invariants: Block-size invariance, Re-render determinism, Zero-input silence, Choke, 15 s stability
    print("\n=== 5. Runtime Invariants (Block-Size, Re-Render, Silence, Choke, 15s Stability) ===", flush=True)
    invariants: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        nat_preset = CYMBALIUM_ROOT / "presets" / "cy4_natural_ride.json"

        # Block-size invariance (64 vs 512 vs 4096) with Standard + Medium Stochastic
        hashes_blk = {}
        for bs in (64, 512, 4096):
            p = tdp / f"blk_{bs}.wav"
            _run_rust_cli(nat_preset, swing_json, p, "standard", "medium", True, False, block_size=bs)
            hashes_blk[bs] = _sha256_file(p)
        invariants["block_size_invariance_64_512_4096_exact"] = len(set(hashes_blk.values())) == 1

        # Re-render determinism
        p_r2 = tdp / "rerender.wav"
        _run_rust_cli(nat_preset, swing_json, p_r2, "standard", "medium", True, False, block_size=512)
        invariants["rerender_bit_exact"] = _sha256_file(p_r2) == hashes_blk[512]

        # Zero-input exact silence with Strong Stochastic
        empty_ev = tdp / "empty.json"
        empty_ev.write_text('{"duration_s": 1.0, "events": []}\n', encoding="utf-8")
        p_sil = tdp / "silence.wav"
        _run_rust_cli(nat_preset, empty_ev, p_sil, "standard", "strong", True, False)
        sil_a, _ = read_wav(p_sil)
        invariants["zero_input_exact_silence"] = bool(np.all(sil_a == 0.0))

        # Choke silencing test with Strong Stochastic (single hit at 0.02 s, choke at 0.60 s, check >= 1.00 s)
        p_choke = tdp / "choke.wav"
        _run_rust_cli(
            nat_preset, crash_hard_json, p_choke, "standard", "strong", True, False,
            extra_args=["--duration", "1.5", "--choke", "0.6"],
        )
        ch_a, _ = read_wav(p_choke)
        ch_tail_rms = float(np.sqrt(np.mean(ch_a[int(1.0 * 48000) :] ** 2)))
        invariants["choke_tail_rms_after_400ms"] = ch_tail_rms
        invariants["choke_silenced_cleanly"] = ch_tail_rms < 1e-5

        # 15-second stability & non-self-oscillation test with Strong Stochastic
        p_long = tdp / "long15s.wav"
        _run_rust_cli(
            nat_preset, swing_json, p_long, "standard", "strong", True, False,
            extra_args=["--duration", "15.0"],
        )
        long_a, _ = read_wav(p_long)
        pk_long = float(np.max(np.abs(long_a)))
        rms_late = float(np.sqrt(np.mean(long_a[int(13.0 * 48000) :] ** 2)))
        late_db_below_pk = 20.0 * math.log10(max(rms_late, 1e-12) / max(pk_long, 1e-12))
        invariants["long_15s_all_finite"] = bool(np.all(np.isfinite(long_a)))
        invariants["long_15s_late_db_below_peak"] = round(late_db_below_pk, 2)
        invariants["no_self_sustained_oscillation"] = late_db_below_pk < -45.0

    for k, v in invariants.items():
        print(f"  {k:44s}: {v}", flush=True)

    # 6. Single-Thread Release Build Performance Benchmark (Section 10)
    print("\n=== 6. Single-Thread Release Build Benchmarks (Rust vs Python) ===", flush=True)
    benchmarks = []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        nat_preset = CYMBALIUM_ROOT / "presets" / "cy4_natural_ride.json"
        c16_preset = CYMBALIUM_ROOT / "presets" / "cy5_crash_16_thin.json"
        evs_swing, dur_swing, _ = _load_events_json(swing_json)
        evs_c16, dur_c16, _ = _load_events_json(crash_hard_json)

        # Write minimal per-mechanism stochastic JSON configs for isolated benchmarking
        mech_jsons: dict[str, tuple[Path, StochasticConfig]] = {}
        mech_defs = [
            ("mech_a_noise_only", {"enabled": True, "randomness": 1.0, "excitation_noise": 0.45}, StochasticConfig(enabled=True, randomness=1.0, excitation_noise=0.45)),
            ("mech_b_strike_var_only", {"enabled": True, "randomness": 1.0, "strike_variation": 0.50}, StochasticConfig(enabled=True, randomness=1.0, strike_variation=0.50)),
            ("mech_c_ou_drift_only", {"enabled": True, "randomness": 1.0, "modal_drift": 0.65, "drift_shared_fraction": 0.0}, sc_drift),
            ("mech_d_givens_only", {"enabled": True, "randomness": 1.0, "modal_diffusion": 0.75}, sc_givens),
            ("mech_e_shimmer_only", {"enabled": True, "randomness": 1.0, "shimmer": 0.45}, StochasticConfig(enabled=True, randomness=1.0, shimmer=0.45)),
        ]
        for mname, mdict, py_cfg in mech_defs:
            mp = tdp / f"{mname}.json"
            mp.write_text(json.dumps(mdict), encoding="utf-8")
            mech_jsons[mname] = (mp, py_cfg)

        bench_specs = [
            ("Light (OFF)", nat_preset, swing_json, "light", "off", arts["cy4_natural_ride"], evs_swing, dur_swing, "light", sc_off),
            ("Minimal-Hertz (OFF)", nat_preset, swing_json, "minimal-hertz", "off", arts["cy4_natural_ride"], evs_swing, dur_swing, "minimal_hertz", sc_off),
            ("Standard (OFF)", nat_preset, swing_json, "standard", "off", arts["cy4_natural_ride"], evs_swing, dur_swing, "standard", sc_off),
            ("Standard + Mech A (Noise)", nat_preset, swing_json, "standard", str(mech_jsons["mech_a_noise_only"][0]), arts["cy4_natural_ride"], evs_swing, dur_swing, "standard", mech_jsons["mech_a_noise_only"][1]),
            ("Standard + Mech B (StrikeVar)", nat_preset, swing_json, "standard", str(mech_jsons["mech_b_strike_var_only"][0]), arts["cy4_natural_ride"], evs_swing, dur_swing, "standard", mech_jsons["mech_b_strike_var_only"][1]),
            ("Standard + Mech C (Indep OU)", nat_preset, swing_json, "standard", str(mech_jsons["mech_c_ou_drift_only"][0]), arts["cy4_natural_ride"], evs_swing, dur_swing, "standard", mech_jsons["mech_c_ou_drift_only"][1]),
            ("Standard + Mech D (Givens)", nat_preset, swing_json, "standard", str(mech_jsons["mech_d_givens_only"][0]), arts["cy4_natural_ride"], evs_swing, dur_swing, "standard", mech_jsons["mech_d_givens_only"][1]),
            ("Standard + Mech E (Shimmer)", nat_preset, swing_json, "standard", str(mech_jsons["mech_e_shimmer_only"][0]), arts["cy4_natural_ride"], evs_swing, dur_swing, "standard", mech_jsons["mech_e_shimmer_only"][1]),
            ("Standard + Combo Medium (A-E)", nat_preset, swing_json, "standard", "medium", arts["cy4_natural_ride"], evs_swing, dur_swing, "standard", sc_med),
            ("16\" Crash Linear+Stoch", c16_preset, crash_hard_json, "standard", "crash-thin", arts["cy5_crash_16_thin"], evs_c16, dur_c16, "standard", sc_c16),
        ]

        for label, p_json, e_json, q_rs, s_rs, art_py, evs_py, dur_py, q_py, sc_py in bench_specs:
            out_w = tdp / "bench.wav"
            diag_w = tdp / "bench_diag.json"
            # Run Rust CLI twice, keep best/median internal render time & measure standalone Peak RSS
            times_rs = []
            for _ in range(2):
                _run_rust_cli(p_json, e_json, out_w, q_rs, s_rs, True, False, diag_json=diag_w)
                d = json.loads(diag_w.read_text(encoding="utf-8"))
                times_rs.append(float(d["render_time_s"]))
            rs_render_s = min(times_rs)
            rs_rtf = rs_render_s / dur_py

            rss_mb = _measure_standalone_peak_rss_mb(
                [
                    str(RUST_CLI), "render-events", "--mode", str(p_json), "--events", str(e_json),
                    "--out", str(out_w), "--quality", q_rs, "--stochastic", s_rs, "--adapt-zones",
                ]
            )

            t0 = time.perf_counter()
            render_cymbal_stochastic(art_py, evs_py, dur_py, sc_py, tier_override=q_py)  # type: ignore[arg-type]
            py_render_s = time.perf_counter() - t0
            py_rtf = py_render_s / dur_py

            row = {
                "case": label,
                "duration_s": round(dur_py, 3),
                "rust_render_s": round(rs_render_s, 4),
                "rust_rtf": round(rs_rtf, 4),
                "rust_peak_rss_mb": rss_mb,
                "python_render_s": round(py_render_s, 4),
                "python_rtf": round(py_rtf, 4),
                "speedup_x": round(py_render_s / max(rs_render_s, 1e-6), 2),
            }
            benchmarks.append(row)
            print(
                f"  {label:30s} | Rust={rs_render_s:.4f}s (RTF={rs_rtf:.4f}x, RSS={rss_mb:5.2f} MB) "
                f"| Py={py_render_s:.4f}s (RTF={py_rtf:.4f}x) | Speedup={row['speedup_x']:5.1f}x",
                flush=True,
            )

    summary = {
        "phase": "CY6b",
        "prng_parity": prng_report,
        "listening_wavs": wav_comparisons,
        "hertz_contact_comparisons": hertz_diag_comparisons,
        "extra_deterministic_parity": extra_det_cases,
        "invariants": invariants,
        "benchmarks": benchmarks,
    }
    _atomic_write_json(OUT_META_DIR / "cy6b_verification.json", summary)
    _atomic_write_json(OUT_META_DIR / "cy6b_wav_hashes.json", wav_hashes)
    print(f"\nSaved verification summary -> {OUT_META_DIR / 'cy6b_verification.json'}")
    print(f"Saved 20 WAV SHA-256 hashes -> {OUT_META_DIR / 'cy6b_wav_hashes.json'}")


if __name__ == "__main__":
    main()
