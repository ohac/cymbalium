# Cymbalium CY6b Results — Hertz Contact, Stochastic Dynamics, and Ride / Crash

## 1. Summary

CY6b ports the verified bidirectional stick-cymbal contact physics and stochastic dynamics layer (Mechanisms A–E + Independent OU Modal Drift) from `cymbal-lab` into Cymbalium's zero-dependency, zero-`unsafe` (`unsafe_code = "forbid"`) `f64` scalar Rust workspace:

- **External crate dependencies**: `0` (`std`-only, including pure-Rust `SplitMix64`, `Xoshiro256++`, bilinear Butterworth SOS bandpass, and 3-pole Paul Kellet pink IIR filters).
- **CY6a regression**: 100% preserved (`Light` + `Stochastic OFF` delegates directly to `LinearModalEngine`; all 6 CY6a comparison cases verified bit-exact / 1 LSB on PCM24).
- **CMYM v1 format compatibility**: 100% preserved (`cymbalium-modebank-v1`, binary version 1); unhammered base banks (`*_base.cmym.json/.bin`) and `hertz_stick` parameters are referenced as optional fields in `presets/*.json`.
- **Presets exported**: 9 presets (16 CMYM v1 mode banks total): `cy1_plate_32`, `cy1_plate_128`, `cy3_classic_ride`, `cy4_natural_ride`, `cy4_dark_jazz_ride`, `cy4_defined_ride`, `cy5_bright_ride`, `cy5_crash_16_thin`, `cy5_crash_18_medium` (+ unhammered `*_base` banks for all 7 shell presets).
- **Unimplemented CY6c features**: `full` (nonlinear SAV), `hihat`, `sizzle`, `brush`, `mallet`, `external` are explicitly rejected with `CymbaliumError::UnsupportedFeature`.

## 2. PRNG 64-Bit Integer Parity (`SplitMix64` & `Xoshiro256++`)

Verified live via `target/release/cymbalium prng-vectors <seed> 32` against Python across seeds `0, 101, 202, 303, 99999`:

- **`SplitMix64` 64-bit integer stream**: **100% bit-exact** (all 5 seeds × 32 draws)
- **`Xoshiro256++` 64-bit integer stream**: **100% bit-exact** (all 5 seeds × 32 draws)
- **`event_uniform_signed` (Mechanism B)**: **0.00e+00 max diff** vs `cymbal_lab.stochastic._event_uniform`

## 3. Deterministic Bidirectional Hertz Contact Parity (Python vs Rust)

All 5 deterministic Hertz comparison cases (`Standard` hammered & `Minimal-Hertz` unhammered, including 12-hit Jazz Swing and 9-hit vibrating Lingering Re-Strikes) achieved **100% bit-exact PCM24 waveform agreement (`max_err = 0.00e+00`)**:

| Case | Quality Tier | Strikes | Waveform SNR | Max Abs Err (PCM24) | Max Impulse Rel Err | All Bounces Match | Min Force [N] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B01_classic_ride_std_swing` | `Standard` | 12 | **262.59 dB** | `0.00e+00` | `1.34e-07` | Yes | `0.0` |
| `B02_bright_ride_std_swing` | `Standard` | 12 | **270.28 dB** | `0.00e+00` | `1.04e-07` | Yes | `0.0` |
| `B03_natural_ride_std_off_swing` | `Standard` | 12 | **268.37 dB** | `0.00e+00` | `4.22e-08` | Yes | `0.0` |
| `minimal_hertz_natural_swing` | `Minimal-Hertz` | 12 | **267.72 dB** | `0.00e+00` | `4.88e-08` | Yes | `0.0` |
| `standard_natural_restrikes_off` | `Standard` | 9 | **269.42 dB** | `0.00e+00` | `5.81e-08` | Yes | `0.0` |

Representative Strike #0 energy balance (`B01` CY3 Classic Ride, `v = 0.72`):
- Initial stick kinetic energy `KE_init = 0.102216 J`
- Rebound stick kinetic energy `KE_rebound = 0.003527 J`
- Work transferred into cymbal modes `W_in = 0.092604 J`
- Lankarani–Nikravesh hysteresis dissipation `0.006085 J` (`min_force_n = 0.0 N`, strictly compression-only, 2 contact bounces, `0.578 ms` contact duration, `363.4 N` peak force, `0.05623 N·s` impulse).

## 4. Stochastic Dynamics Parity & Acoustic Comparison (`B04–B10`)

> **Tolerance Note**: Mechanism B (`SplitMix64`) is bit-exact with Python, while continuous streams (Mechanisms A/C/D/E) use portable `Xoshiro256++` in Rust (per `CY6-rust-contract.md`) versus NumPy `PCG64` in Python. Therefore deterministic cases are evaluated by sample-level SNR (`> 260 dB`), whereas stochastic cases are evaluated by statistical/acoustic parity (RMS within `±0.6 dB`, spectral centroid within `±80 Hz`, matching tail behavior) AND exact within-Rust reproducibility + block-size invariance.

| Case | Preset / Pattern | Stochastic Mode | `ΔRMS` (Rs−Py) | `ΔCentroid` | Tail Autocorr `r` (Py → Rs) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `B04_natural_ride_std_stoch_med_swing` | CY4 Natural / Jazz Swing | `medium` (A–E) | `+0.36 dB` | `+32 Hz` | `0.337 → 0.507` |
| `B05_natural_ride_std_drift_only_swing` | CY4 Natural / Jazz Swing | `drift-only` (Indep. OU) | `+0.03 dB` | `-12 Hz` | `0.934 → 0.465` |
| `B06_natural_ride_std_givens_only_swing` | CY4 Natural / Jazz Swing | `givens-only` | `-0.05 dB` | `+38 Hz` | `0.478 → 0.564` |
| `B07_natural_ride_std_stoch_restrikes` | CY4 Natural / Restrikes | `medium` (A–E) | `+0.13 dB` | `+29 Hz` | `0.638 → 0.397` |
| `B08_crash16_thin_stoch_hard` | 16" Thin Crash / Hard Edge | `crash-thin` | `-0.15 dB` | `-67 Hz` | `0.437 → 0.585` |
| `B09_crash16_thin_stoch_soft` | 16" Thin Crash / Soft Edge | `crash-thin` | `-0.56 dB` | `+74 Hz` | `0.559 → 0.727` |
| `B10_crash18_med_stoch_hard` | 18" Med Crash / Hard Edge | `crash-medium` | `+0.07 dB` | `+22 Hz` | `0.621 → 0.575` |

## 5. Runtime Invariants Verification

- **Block-size invariance (`64` vs `512` vs `4096` samples on `Standard + Medium Stochastic`)**: **PASS** (bit-exact WAV SHA-256)
- **Re-render determinism (two independent runs)**: **PASS** (bit-exact WAV SHA-256)
- **Zero-input silence (`Standard + Strong Stochastic`, 0 strikes)**: **PASS** (exact `0.0` every sample)
- **Choke silencing (`--choke 0.6`, `Strong Stochastic`)**: **PASS** (`tail RMS = 0.0` at `+400 ms` post-choke)
- **15-second long stability (`Standard + Strong Stochastic`)**: **PASS** (all finite, late tail `-103.13 dB` below peak, zero self-sustained oscillation)
- **Givens conservation (unit test)**: `StandardComplexState` conserves `||z||^2` to `< 1e-13`; `EnergyCanonical` conserves physical mechanical energy `E = sum 0.5*(q_dot^2 + omega_0^2*q^2)` to `< 1e-13` even under strong low-Q damping.

## 6. Single-Thread Release Build Benchmarks (`f64` Scalar, Zero SIMD)

Measured sequentially under `nice -n 15` with single-thread BLAS/OMP and isolated standalone Peak RSS measurement (7.028 s 512-mode Jazz Swing Ride; 4.5 s 512-mode 16" Thin Crash):

| Configuration | Audio Dur | Rust Render | Rust RTF | Rust Peak RSS | Python Render | Speedup (Py/Rs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Light (OFF)` | 7.028 s | `0.1904 s` | `0.0271x` | `13.70 MB` | `0.0477 s`* | `0.2x`* |
| `Minimal-Hertz (OFF)` | 7.028 s | `0.3921 s` | `0.0558x` | `13.71 MB` | `0.0955 s`* | `0.2x`* |
| `Standard (OFF)` | 7.028 s | `0.3907 s` | `0.0556x` | `13.70 MB` | `0.0929 s`* | `0.2x`* |
| `Standard + Mech A (Noise)` | 7.028 s | `0.7603 s` | `0.1082x` | `13.52 MB` | `2.7642 s` | **3.6x** |
| `Standard + Mech B (StrikeVar)` | 7.028 s | `0.3883 s` | `0.0553x` | `13.69 MB` | `1.1161 s` | **2.9x** |
| `Standard + Mech C (Indep OU)` | 7.028 s | `0.5661 s` | `0.0805x` | `13.71 MB` | `1.4638 s` | **2.6x** |
| `Standard + Mech D (Givens)` | 7.028 s | `0.4554 s` | `0.0648x` | `13.74 MB` | `1.2713 s` | **2.8x** |
| `Standard + Mech E (Shimmer)` | 7.028 s | `0.3978 s` | `0.0566x` | `13.52 MB` | `1.1979 s` | **3.0x** |
| `Standard + Combo Medium (A–E)` | 7.028 s | `1.0062 s` | `0.1432x` | `13.71 MB` | `3.4115 s` | **3.4x** |
| `16" Crash Linear + Stoch` | 4.500 s | `0.6796 s` | `0.1510x` | `13.71 MB` | `2.1171 s` | **3.1x** |

*\*Note: For `OFF` (pure linear free decay), Python's `ModalResonatorBank` batches 4096 samples through OpenBLAS AVX2 `dgemm`, whereas Rust CY6b is intentionally pure `f64` scalar (zero SIMD until CY6d). Even in scalar `f64`, every configuration runs 6.6x–36.9x faster than real-time at `< 14 MB` RSS.*

## 7. Next Phase (CY6c)

After user listening review of `outputs/wav/cy6b/B01..B10.wav`, CY6c will port Dual-Shell Hi-Hat + improved Pedal Chick, Brush/Mallet exciters, Rivet/Chain Sizzle, External Audio Excitation, and optional Full nonlinear SAV.
