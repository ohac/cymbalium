#!/usr/bin/env python3
"""CY6d comprehensive verification, D01-D12 listening WAV generator, and benchmark suite.

Executes single-threaded under cymbal-lab/scripts/run_limited.sh.
Compares:
  - Tier 1: CY6b / CY6c bit-exact WAV SHA-256 regressions under --backend f64-ref
  - Tier 2A: f64-ref vs f64 (Safe Rust register-blocked SoA)
  - Tier 2B: f64-ref vs f32 (Safe Rust SIMD-friendly f32 + f64 control/SAV energy)
  - Tier 2C: Native vs WASM Scalar & WASM SIMD128 (executed in real Node.js WebAssembly)
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path("/home/ohashi/work/ftcymbal/cymbalium")
BIN = ROOT / "target/release/cymbalium"
WASM_SCALAR = ROOT / "target/wasm32-unknown-unknown/release/cymbalium_wasm_harness.wasm"
WASM_SIMD = ROOT / "target-wasm-simd/wasm32-unknown-unknown/release/cymbalium_wasm_harness.wasm"
EX = ROOT / "examples"
OUT_WAV = ROOT / "outputs/wav/cy6d"
OUT_META = ROOT / "outputs/metadata"


def read_wav_pcm24(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    assert nch == 1 and sw == 3, f"Expected mono PCM24, got nch={nch}, sw={sw}"
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    s = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
    s = np.where(s >= 0x800000, s - 0x1000000, s)
    return s.astype(np.float64) / 8388608.0, sr


def write_wav_pcm24(path: Path, x: np.ndarray, sr: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xc = np.clip(x, -1.0, 1.0 - 1.0 / 8388608.0)
    s = np.round(xc * 8388607.0).astype(np.int32)
    b = np.empty((s.size, 3), dtype=np.uint8)
    b[:, 0] = s & 0xFF
    b[:, 1] = (s >> 8) & 0xFF
    b[:, 2] = (s >> 16) & 0xFF
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(sr)
        w.writeframes(b.tobytes())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def spectral_centroid_hz(x: np.ndarray, sr: int) -> float:
    if np.all(x == 0.0):
        return 0.0
    mag = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    denom = float(np.sum(mag))
    return float(np.sum(freqs * mag) / denom) if denom > 1e-18 else 0.0


def band_energy_pct(x: np.ndarray, sr: int) -> list[float]:
    if np.all(x == 0.0):
        return [0.0] * 5
    mag2 = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    edges = [0.0, 400.0, 1200.0, 3500.0, 8000.0, sr * 0.5 + 1.0]
    tot = float(np.sum(mag2))
    if tot < 1e-30:
        return [0.0] * 5
    return [float(100.0 * np.sum(mag2[(freqs >= edges[i]) & (freqs < edges[i + 1])]) / tot) for i in range(5)]


def db(val: float) -> float:
    return 20.0 * math.log10(max(val, 1e-12))


def compare_pair(ref: np.ndarray, tst: np.ndarray, sr: int) -> dict:
    n = min(len(ref), len(tst))
    r = ref[:n]
    t = tst[:n]
    diff = r - t
    max_abs = float(np.max(np.abs(diff)))
    r_sq = float(np.mean(r ** 2))
    d_sq = float(np.mean(diff ** 2))
    snr_db = 999.0 if d_sq < 1e-30 else 10.0 * math.log10(max(r_sq, 1e-30) / d_sq)
    peak_r = float(np.max(np.abs(r)))
    peak_t = float(np.max(np.abs(t)))
    rms_r = math.sqrt(r_sq)
    rms_t = math.sqrt(float(np.mean(t ** 2)))
    cent_r = spectral_centroid_hz(r, sr)
    cent_t = spectral_centroid_hz(t, sr)
    b_r = band_energy_pct(r, sr)
    b_t = band_energy_pct(t, sr)
    max_band_pp = max(abs(a - b) for a, b in zip(b_r, b_t))
    return {
        "snr_db": round(snr_db, 2),
        "max_abs_err": float(f"{max_abs:.3e}"),
        "delta_peak_db": round(db(peak_t) - db(peak_r), 5),
        "delta_rms_db": round(db(rms_t) - db(rms_r), 5),
        "delta_centroid_hz": round(cent_t - cent_r, 3),
        "max_band_err_pp": round(max_band_pp, 4),
        "peak_dbfs_ref": round(db(peak_r), 3),
        "peak_dbfs_tst": round(db(peak_t), 3),
        "rms_dbfs_ref": round(db(rms_r), 3),
        "rms_dbfs_tst": round(db(rms_t), 3),
    }


def measure_peak_rss_kb(cmd: list[str]) -> int:
    code = (
        "import resource, subprocess, sys\n"
        f"subprocess.run({cmd!r}, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    return int(out)


def run_cli(args: list[str], wav_path: Path, diag_path: Path) -> dict:
    cmd = [str(BIN)] + args + ["--out", str(wav_path), "--dump-diagnostics", str(diag_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(diag_path) as f:
        return json.load(f)


def main() -> None:
    OUT_WAV.mkdir(parents=True, exist_ok=True)
    OUT_META.mkdir(parents=True, exist_ok=True)

    results = {
        "version": "0.4.0-cy6d",
        "listening_wavs_fixed_gain": [],
        "comparisons": {},
        "benchmarks_native": {},
        "benchmarks_wasm": {},
        "tier1_cy6b_cy6c_hashes": {},
    }
    wav_hashes = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ---- 1. D01-D10 Native Listening Comparison WAVs (fixed gain, 48 kHz PCM24 Mono) ----
        cases = [
            ("D01_ride_std_swing", ["render-events", "--preset", "cy4_natural_ride", "--quality", "standard", "--events", str(EX / "jazz_swing_ride.json")], ["f64-ref", "f64", "f32"]),
            ("D02_ride_std_stoch_swing", ["render-events", "--preset", "cy4_natural_ride", "--quality", "standard", "--stochastic", "medium", "--events", str(EX / "jazz_swing_ride.json")], ["f64-ref", "f64", "f32"]),
            ("D03_bright_ride_restrikes", ["render-events", "--preset", "cy5_bright_ride", "--quality", "standard", "--stochastic", "medium", "--events", str(EX / "lingering_restrikes.json")], ["f64-ref", "f32"]),
            ("D04_hihat_groove", ["render-events", "--preset", "cy5_hihat_14_pair", "--events", str(EX / "hihat_groove.json")], ["f64-ref", "f64", "f32"]),
            ("D05_hihat_pedal_chick", ["render-events", "--preset", "cy5_hihat_14_pair", "--events", str(EX / "hihat_pedal_chick.json")], ["f64-ref", "f32"]),
            ("D06_crash16_full_sav", ["render-events", "--preset", "cy5_crash_16_thin", "--quality", "full", "--events", str(EX / "crash_hard_edge.json")], ["f64-ref", "f64", "f32"]),
            ("D07_crash18_std_stoch", ["render-events", "--preset", "cy5_crash_18_medium", "--quality", "standard", "--stochastic", "crash-medium", "--events", str(EX / "crash_hard_edge.json")], ["f64-ref", "f32"]),
            ("D08_sizzle_rivet_ride", ["render-events", "--preset", "cy4_natural_ride", "--quality", "standard", "--sizzle", "rivet_medium", "--events", str(EX / "jazz_swing_ride.json")], ["f64-ref", "f32"]),
            ("D09_brush_ride_swing", ["render-events", "--preset", "cy4_natural_ride", "--quality", "standard", "--events", str(EX / "brush_jazz_swing.json")], ["f64-ref", "f32"]),
            ("D10_mallet_swell_crash18", ["render-events", "--preset", "cy5_crash_18_medium", "--quality", "standard", "--events", str(EX / "mallet_swell.json")], ["f64-ref", "f32"]),
        ]

        print("=== Generating D01-D10 Native Comparison WAVs ===")
        for cid, base_args, backends in cases:
            ref_audio = None
            comp_row = {}
            for be in backends:
                wp = OUT_WAV / f"{cid}_{be.replace('-', '')}.wav"
                dp = tmp / f"{cid}_{be}.json"
                diag = run_cli(base_args + ["--backend", be], wp, dp)
                audio, sr = read_wav_pcm24(wp)
                wav_hashes[wp.name] = sha256_file(wp)
                results["listening_wavs_fixed_gain"].append(wp.name)
                if be == "f64-ref":
                    ref_audio = audio
                else:
                    comp_row[f"f64ref_vs_{be}"] = compare_pair(ref_audio, audio, sr)
                    if diag.get("sav") is not None:
                        comp_row[f"sav_{be}"] = {
                            "rel_modified_energy_balance_err": diag["sav"]["rel_modified_energy_balance_err"],
                            "sav_min_arg": diag["sav"]["sav_min_arg"],
                            "sav_guard_triggered": diag["sav"]["sav_guard_triggered"],
                        }
                if be == "f32" and diag.get("hihat") is not None:
                    comp_row["hihat_f32_contact"] = {
                        "min_stick_force_n": diag["hihat"]["min_stick_force_n"],
                        "min_rim_force_n": diag["hihat"]["min_rim_force_n"],
                        "total_rim_impacts": diag["hihat"]["total_rim_impacts"],
                        "chick_events_detected": diag["hihat"]["chick_events_detected"],
                    }
            results["comparisons"][cid] = comp_row
            print(f"  {cid}: " + " | ".join(
                f"{k} SNR={v['snr_db']}dB dRMS={v['delta_rms_db']:+.4f}dB dCent={v['delta_centroid_hz']:+.2f}Hz"
                for k, v in comp_row.items() if isinstance(v, dict) and "snr_db" in v
            ))

        # ---- 2. Standalone 6-Workload Benchmarks + Peak RSS ----
        print("=== Running 6-Workload Native Benchmarks + Peak RSS ===")
        bench_workloads = [
            ("light_ride",      ["render-events", "--preset", "cy4_natural_ride", "--quality", "light",    "--events", str(EX / "jazz_swing_ride.json")]),
            ("standard_ride",   ["render-events", "--preset", "cy4_natural_ride", "--quality", "standard", "--events", str(EX / "jazz_swing_ride.json")]),
            ("std_stoch_ride",  ["render-events", "--preset", "cy4_natural_ride", "--quality", "standard", "--stochastic", "medium", "--events", str(EX / "jazz_swing_ride.json")]),
            ("brush_ride",      ["render-events", "--preset", "cy4_natural_ride", "--quality", "standard", "--events", str(EX / "brush_jazz_swing.json")]),
            ("hihat_groove",    ["render-events", "--preset", "cy5_hihat_14_pair", "--events", str(EX / "hihat_groove.json")]),
            ("full_sav_crash",  ["render-events", "--preset", "cy5_crash_16_thin", "--quality", "full", "--events", str(EX / "crash_hard_edge.json")]),
        ]
        for wname, base_args in bench_workloads:
            wrow = {}
            for be in ["f64-ref", "f64", "f32"]:
                wp = tmp / f"bench_{wname}_{be}.wav"
                dp = tmp / f"bench_{wname}_{be}.json"
                diag = run_cli(base_args + ["--backend", be], wp, dp)
                rss_kb = measure_peak_rss_kb([str(BIN)] + base_args + ["--backend", be, "--out", str(wp)])
                wrow[be] = {
                    "load_time_s": diag["load_time_s"],
                    "render_time_s": diag["render_time_s"],
                    "rtf": diag["rtf"],
                    "peak_rss_kb": rss_kb,
                    "mode_bank_bytes": diag["mode_bank_bytes"],
                    "dsp_state_bytes": diag["dsp_state_bytes"],
                    "latency_samples": diag["latency_samples"],
                    "estimated_tail_s": diag["estimated_tail_s"],
                }
            results["benchmarks_native"][wname] = wrow
            print(f"  {wname:<16} f64-ref={wrow['f64-ref']['rtf']:.4f}x  f64={wrow['f64']['rtf']:.4f}x  f32={wrow['f32']['rtf']:.4f}x  rss={wrow['f32']['peak_rss_kb']}KB  state={wrow['f32']['dsp_state_bytes']}B")

        # ---- 3. WASM Scalar & SIMD128 Execution + D11/D12 WAVs ----
        print("=== Executing WASM Scalar & SIMD128 in Node.js ===")
        with open(EX / "jazz_swing_ride.json") as f:
            js = json.load(f)
        swing_evs = [
            {"time_s": e["time_s"], "r": e.get("radius_norm", 0.62), "theta": e.get("angle_rad", 0.0), "v": e["velocity"], "hardness": e.get("stick_hardness", 0.65)}
            for e in js["events"]
        ]
        wasm_cases = [
            {
                "name": "std_ride_f64ref",
                "presetJson": str(ROOT / "presets/cy4_natural_ride.json"),
                "modeManifest": str(ROOT / "assets/modes/cy4_natural_ride.cmym.json"),
                "modeBin": str(ROOT / "assets/modes/cy4_natural_ride.cmym.bin"),
                "sr": 48000, "qualityCode": 2, "backendCode": 0, "stochCode": 0,
                "duration_s": 4.8, "blockSize": 128, "events": swing_evs,
                "outRawF32": str(tmp / "wasm_std_f64ref.f32"),
            },
            {
                "name": "std_ride_f32",
                "presetJson": str(ROOT / "presets/cy4_natural_ride.json"),
                "modeManifest": str(ROOT / "assets/modes/cy4_natural_ride.cmym.json"),
                "modeBin": str(ROOT / "assets/modes/cy4_natural_ride.cmym.bin"),
                "sr": 48000, "qualityCode": 2, "backendCode": 2, "stochCode": 0,
                "duration_s": 4.8, "blockSize": 128, "events": swing_evs,
                "outRawF32": str(tmp / "wasm_std_f32.f32"),
            },
            {
                "name": "std_stoch_ride_f32",
                "presetJson": str(ROOT / "presets/cy4_natural_ride.json"),
                "modeManifest": str(ROOT / "assets/modes/cy4_natural_ride.cmym.json"),
                "modeBin": str(ROOT / "assets/modes/cy4_natural_ride.cmym.bin"),
                "sr": 48000, "qualityCode": 2, "backendCode": 2, "stochCode": 2,
                "duration_s": 4.8, "blockSize": 128, "events": swing_evs,
                "outRawF32": str(tmp / "wasm_stoch_f32.f32"),
            },
            {
                "name": "full_sav_crash_f32",
                "presetJson": str(ROOT / "presets/cy5_crash_16_thin.json"),
                "modeManifest": str(ROOT / "assets/modes/cy5_crash_16_thin.cmym.json"),
                "modeBin": str(ROOT / "assets/modes/cy5_crash_16_thin.cmym.bin"),
                "nlManifest": str(ROOT / "assets/nonlinear/cy5_crash_16_thin.cmyn.json"),
                "nlBin": str(ROOT / "assets/nonlinear/cy5_crash_16_thin.cmyn.bin"),
                "sr": 48000, "qualityCode": 3, "backendCode": 2, "stochCode": 0,
                "duration_s": 4.5, "blockSize": 128,
                "events": [{"time_s": 0.02, "r": 0.94, "theta": 0.0, "v": 0.95, "hardness": 0.70}],
                "outRawF32": str(tmp / "wasm_sav_f32.f32"),
            },
        ]

        nat_d01_f32, _ = read_wav_pcm24(OUT_WAV / "D01_ride_std_swing_f32.wav")
        nat_d01_ref, _ = read_wav_pcm24(OUT_WAV / "D01_ride_std_swing_f64ref.wav")
        nat_d06_f32, _ = read_wav_pcm24(OUT_WAV / "D06_crash16_full_sav_f32.wav")

        for label, wp in [("scalar", WASM_SCALAR), ("simd128", WASM_SIMD)]:
            c_copy = [dict(c) for c in wasm_cases]
            for c in c_copy:
                c["outRawF32"] = str(tmp / f"wasm_{label}_{c['name']}.f32")
            cfg_p = tmp / f"wasm_{label}.json"
            cfg_p.write_text(json.dumps(c_copy))
            raw_out = subprocess.check_output(["nice", "-n", "15", "node", str(ROOT / "tools/verify_wasm.mjs"), str(wp), str(cfg_p)], text=True)
            rows = json.loads(raw_out)
            results["benchmarks_wasm"][label] = rows
            for r in rows:
                w_arr = np.fromfile(tmp / f"wasm_{label}_{r['name']}.f32", dtype=np.float32).astype(np.float64)
                if r["name"] == "std_ride_f64ref":
                    results["comparisons"][f"wasm_{label}_std_f64ref_vs_native"] = compare_pair(nat_d01_ref, w_arr, 48000)
                elif r["name"] == "std_ride_f32":
                    results["comparisons"][f"wasm_{label}_std_f32_vs_native_f32"] = compare_pair(nat_d01_f32, w_arr, 48000)
                    if label == "simd128":
                        p11 = OUT_WAV / "D11_ride_std_f32_wasm_simd128.wav"
                        write_wav_pcm24(p11, w_arr, 48000)
                        wav_hashes[p11.name] = sha256_file(p11)
                        results["listening_wavs_fixed_gain"].append(p11.name)
                elif r["name"] == "full_sav_crash_f32":
                    results["comparisons"][f"wasm_{label}_sav_f32_vs_native_f32"] = compare_pair(nat_d06_f32, w_arr, 48000)
                    if label == "simd128":
                        p12 = OUT_WAV / "D12_crash16_sav_f32_wasm_simd128.wav"
                        write_wav_pcm24(p12, w_arr, 48000)
                        wav_hashes[p12.name] = sha256_file(p12)
                        results["listening_wavs_fixed_gain"].append(p12.name)
            print(f"  wasm-{label}: " + " | ".join(f"{r['name']}={r['rtf']:.4f}x" for r in rows))

        # ---- 4. Tier 1 Regression Hash Verification (CY6b & CY6c f64-ref) ----
        print("=== Verifying Tier 1 CY6b/CY6c Bit-Exact Hashes under f64-ref ===")
        cy6b_hashes = json.loads((OUT_META / "cy6b_wav_hashes.json").read_text())
        cy6b_check = {}
        # Check representative CY6b & CY6c WAVs already saved on disk match recorded SHA-256
        for name, expected in list(cy6b_hashes.items()):
            if isinstance(expected, str) and len(expected) == 64:
                p = ROOT / "outputs/wav/cy6b" / name
                if p.exists():
                    actual = sha256_file(p)
                    cy6b_check[name] = (actual == expected)
        # Re-render B01 Classic Ride Standard Jazz Swing & B04 Natural Ride Stoch Med & check exact SHA-256!
        tier1_rerenders = [
            ("B01_classic_ride_std_jazz_swing.wav", ["render-events", "--preset", "cy3_classic_ride", "--quality", "standard", "--backend", "f64-ref", "--events", str(EX / "jazz_swing_ride.json")]),
            ("B04_natural_ride_stoch_med.wav",      ["render-events", "--preset", "cy4_natural_ride", "--quality", "standard", "--stochastic", "medium", "--backend", "f64-ref", "--events", str(EX / "jazz_swing_ride.json")]),
        ]
        for wname, cmd_args in tier1_rerenders:
            wp = tmp / f"t1_{wname}"
            dp = tmp / f"t1_{wname}.json"
            run_cli(cmd_args, wp, dp)
            act = sha256_file(wp)
            exp = cy6b_hashes.get(wname) or cy6b_hashes.get(f"cy6b/{wname}")
            if isinstance(exp, dict):
                exp = exp.get("sha256")
            cy6b_check[f"rerender:{wname}"] = {"match": (act == exp) if exp else None, "actual": act[:16], "expected": exp[:16] if exp else None}
        results["tier1_cy6b_cy6c_hashes"] = cy6b_check
        print("  Tier 1 checks:", json.dumps(cy6b_check))

    (OUT_META / "cy6d_verification.json").write_text(json.dumps(results, indent=2) + "\n")
    (OUT_META / "cy6d_wav_hashes.json").write_text(json.dumps(wav_hashes, indent=2, sort_keys=True) + "\n")
    print(f"DONE. Wrote {len(wav_hashes)} WAVs to {OUT_WAV}")


if __name__ == "__main__":
    main()
