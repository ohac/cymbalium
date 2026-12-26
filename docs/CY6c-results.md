# CY6c — Hi-Hat, Extended Exciters, Sizzle, External Audio, and Full Nonlinear SAV: Verification & Benchmark Report

- **Date**: 2026-12-26
- **Version**: `cymbalium 0.3.0-cy6c`
- **Reference Implementation**: `cymbal-lab 0.5.5-cy55` (CY5.5 + Final Supplement Complete)
- **Design Constraints Maintained**:
  - `f64` scalar reference implementation (SIMD/`f32` and `wasm32` deferred to CY6d)
  - **0 external crate dependencies** (`std` only; pure-Rust Butterworth SOS, Kaiser FIR decimator, sinc resampler, and CLI-only RIFF/WAVE reader)
  - **`unsafe_code = "forbid"`** workspace-wide (0 `unsafe` blocks)
  - **Functone-agnostic `cymbalium-core`** (zero DAW ABI / Q4.28 / file I/O dependencies in core DSP)
  - Strict single-thread load limits (`OPENBLAS/OMP/MKL/NUMEXPR/BLIS_NUM_THREADS=1`, `nice -n 15`, `CARGO_BUILD_JOBS=2`)
- **CY6b Formal Completion Record**: [CY6b-listening-notes.md](CY6b-listening-notes.md) (**10 / 10 "良い"**)
- **Machine-Readable Verification & Reference Data**:
  - Full report: [cy6c_verification.json](../outputs/metadata/cy6c_verification.json)
  - Fixed `f64` numerical reference snapshot for CY6d: [cy6c_f64_reference.json](../outputs/metadata/cy6c_f64_reference.json)
  - SHA-256 manifest (62 WAVs): [cy6c_wav_hashes.json](../outputs/metadata/cy6c_wav_hashes.json)

---

## 1. Summary of Implemented CY6c Subsystems

1. **Dual-Shell Hi-Hat & Improved CY5.5 Pedal Chick (`crates/cymbalium-core/src/hihat.rs`)**:
   - Independent Top (256 modes) & Bottom (256 modes) `CMYM` v1 mode banks loaded via [cy5_hihat_14_pair.json](../presets/cy5_hihat_14_pair.json).
   - Piecewise-linear `PedalControlPoint` trajectory (`Closed`, `Half-Open`, `Open`, dynamic transitions without resetting modal vibration state), 6-point unilateral compression-only Hertz rim collisions (`min_rim_force_n >= 0`, `min_stick_force_n >= 0`), gap-dependent clamping + air-cavity damping, Open Shimmer, Hand Choke, and Brush-on-Hi-Hat.
   - Streaming zero-lookahead CY5.5 Improved Pedal Chick (`pedal_chick_character = 1.0` default; progressive tilted-rim closure + metallic scrape + air-cushion thump + relaxed clamping decay) AND full legacy CY5 compatibility (`pedal_chick_character = 0.0`).
2. **Mallet Exciter (`crates/cymbalium-core/src/exciters.rs`)**:
   - `SoftFelt`, `MediumFelt`, `HardRubber` presets; independent `Hertz` (bidirectional) and `SmoothPulse` (lightweight raised-sine) modes; 5-point finite-area contact patch spatial averaging; deterministic `SplitMix64` Roll / Swell generator; integrated directly into `CymbalEngine`.
3. **Brush Exciter (`crates/cymbalium-core/src/exciters.rs`)**:
   - `Tap`, `Slap`, `Sweep`, `Scrape`, `Swirl` gestures with C0 click-free moving multi-point spatial crossfade (`64`-sample fixed control block), stochastic bristle micro-impacts, and gated direct scrape noise (exact silence when `pressure == 0`, `speed == 0`, or choked).
   - Preserves CY5.5 S08 improved `ride_v2` (default), CY5.5 X05 legacy `ride_v1`, and `hihat` presets.
4. **Rivet / Chain Sizzle Add-on (`crates/cymbalium-core/src/sizzle.rs`)**:
   - Instrument- and exciter-independent passive add-on (`Rivet` / `Chain`, `Noise` / `Stochastic` / `Hybrid`), local plate velocity sensing, fixed-quantum streaming ring buffer for micro-collision pings, passive modal damping loading, strictly bounded re-excitation (no self-oscillation), exact zero at rest/choke, and bit-exact bypass when OFF.
5. **External Audio Excitation (`crates/cymbalium-core/src/external.rs`, CLI WAV reader in `crates/cymbalium-cli/src/wav_io.rs`)**:
   - Pure sample-buffer API in `cymbalium-core` (zero file I/O); arbitrary WAV loading strictly in `cymbalium-cli`.
   - Multi-channel spatial injection `(r, theta)`, Kaiser-sinc sample-rate conversion, causal 20 Hz Butterworth DC removal, optional bandpass, shared state with Stick/Mallet/Brush/Sizzle/Full SAV, free decay after input stops, default wet-only (`dry_mix = 0.0`), and preserved Resonator Effect signals (`chord`, `sine_sweep`, `percussive`, `noise_burst`, `impulse`).
6. **Full Nonlinear SAV (`crates/cymbalium-core/src/nonlinear_sav.rs`, `CMYN` v1 format)**:
   - Compact versioned `CMYN` v1 binary + JSON manifest format (`376,536` bytes per instrument for `N_nl=48, R=20, ov=2`, SHA-256 verified, bounds & finiteness checked), exported for `cy3_classic_ride`, `cy4_natural_ride`, `cy5_crash_16_thin`, and `cy5_crash_18_medium`.
   - Exact damped/undamped prewarping, Sherman–Morrison rank-1 solve, causal Kaiser FIR 2x decimator with matched 12-sample linear-mode delay alignment in `CymbalEngine` (`QualityTier::Full`), and explicit reporting of **Modified SAV Energy**, **Physical Mechanical Energy**, and **Auxiliary Variable Consistency**.

---

## 2. CY6a / CY6b Regression Protection & Core Invariants

| Verification Check | Result | Notes |
| :--- | :---: | :--- |
| CY6b `B01` Classic Ride Standard Jazz Swing | **BIT-EXACT** | Identical SHA-256 (`a07115c9d589...`) |
| CY6b `B04` Natural Ride Stochastic Medium | **BIT-EXACT** | Identical SHA-256 (`2db273c80976...`) |
| Sizzle OFF vs CY6b `B01` | **BIT-EXACT** | Exact zero-overhead bypass |
| Block-size invariance (`64` vs `512` vs `4096`) | **BIT-EXACT** | Verified on Hi-Hat Groove, Rivet Sizzle, Brush Ride, Full SAV Crash |
| Reset reproducibility & zero-input exact silence | **PASS** | Verified in unit + integration tests across all engines |
| 10–12 s long stability (`sizzle_12s`, `hihat_open_12s`, `full_sav_10s`) | **PASS** | `all_finite=true`, tail decays cleanly to `0.000000` (zero self-oscillation) |
| Workspace tests (`cargo test --workspace`) | **42 / 42 PASS** | 33 unit + 7 asset integration + 2 CLI validation; `clippy -D warnings` 0 warnings |
| `cymbal-lab` regression (`pytest tests/test_cy55.py`) | **9 / 9 PASS** | Research reference untouched |

---

## 3. Python vs. Rust Numerical Comparison (21 CY6c Cases)

### 3.1 Deterministic & Semi-Deterministic Waveform Parity

| Case | Description | Rust Peak (dBFS) | Rust Centroid (Hz) | Python Centroid (Hz) | Lag-Aligned Corr / SNR | Cause of Any Residual |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `X01` | Ride Soft Felt Mallet (Hertz) | -36.03 | 359 | 359 | **`corr = 1.00000`, `SNR = ∞`** | **PCM24 bit-exact** |
| `X02` | Ride Hard Rubber Mallet (Hertz) | -25.46 | 915 | 915 | **`corr = 1.00000`, `SNR = ∞`** | **PCM24 bit-exact** |
| `X03` | Ride Soft Felt Mallet (Smooth Pulse) | -36.76 | 356 | 356 | **`corr = 1.00000`, `SNR = ∞`** | **PCM24 bit-exact** |
| `X04` | 18" Crash Soft Mallet Swell (42 hits) | -30.36 | 366 | 366 | **`corr = 1.00000`, `SNR = ∞`** | **PCM24 bit-exact** |
| `E02` | Sustained Chord Resonator Effect | -49.44 | 622 | 622 | **`corr = 1.00000`, `SNR = ∞`** | **PCM24 bit-exact** |
| `N01` | 16" Thin Crash Full Nonlinear SAV | -10.41 | 2275 | 2274 | **`corr = 0.96425`, `SNR = 11.4 dB`** | 0.5-sample fractional delay between causal streaming FIR decimator and SciPy zero-phase `resample_poly` (RMS `dB = -0.02`, all 5 bands match `< 0.06%`) |
| `H01` | Hi-Hat Closed (legacy chick 0.0) | -6.91 | 7000 | 7000 | `corr = 0.88677`, `SNR = 6.5 dB` | Same 0.5-sample fractional delay at 7 kHz ($\cos(2\pi \cdot 7000 \cdot 10.4\mu\text{s}) \approx 0.896$) |
| `H02` | Hi-Hat Half-Open Rim Sizzle | -3.89 | 6187 | 6187 | `corr = 0.88483`, `SNR = 6.4 dB` | Same 0.5-sample causal FIR decimator phase offset |

### 3.2 Acoustic & Statistical Parity (Stochastic, Brush, Sizzle, Hi-Hat Chick/Groove, External)

*(Python uses NumPy PCG64 for continuous noise while Rust uses portable `Xoshiro256++`, so stochastic cases are evaluated on acoustic/statistical distributions alongside 3-seed Rust spread.)*

| Case | Description | Rust Peak (dBFS) | Rust Centroid (Hz) | `ΔRMS` (Rust−Py) | `ΔCentroid` (Rust−Py) | Notes / Diagnostics |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `H03` | Hi-Hat Open + Open Shimmer | -6.44 | 4024 | **`-0.02 dB`** | `-75 Hz` | Exact energy & spectral match |
| `H04` | Hi-Hat Improved CY5.5 Pedal Chick | -6.84 | 9059 | `-0.90 dB` | `-367 Hz` | Within 3-seed span (`2.16 dB / 1328 Hz`); `rim_impulse = 0.815` vs `0.819 N·s` (`0.5%`); `attack = 18.7 ms` vs legacy `0.06 ms` |
| `H05` | Hi-Hat Open to Closed & Choke | -5.48 | 7563 | `+0.55 dB` | `+286 Hz` | Clean choke silence confirmed |
| `H06` | Hi-Hat 8th/16th Groove | -4.34 | 7405 | **`+0.07 dB`** | **`-55 Hz`** | `peak_stick = 226.53` vs `226.53 N`; `peak_rim = 112.43` vs `112.43 N`; `2,176` vs `2,195` rim impacts |
| `X05` | Brush Ride Jazz Swing (`ride_v2`) | -34.21 | 8616 | **`-0.06 dB`** | **`-44 Hz`** | Within 3-seed span (`0.27 dB / 159 Hz`); legacy `ride_v1` preserved (`-37.24 dBFS`) |
| `X06` | Brush Ride Sweep / Swirl / Scrape | -20.25 | 8670 | `+0.21 dB` | `-71 Hz` | Click-free C0 transitions |
| `X07` | Hi-Hat Brush Groove | -24.28 | 10213 | **`-0.02 dB`** | `+218 Hz` | Closed -> Half-open -> Closed brush dynamics |
| `S01` | Rivet Sizzle Ride (Medium) | -12.83 | 5226 | **`+0.01 dB`** | **`+13 Hz`** | `822` micro-collisions, passive damp `+0.0285 /s`, 3-seed span `0.15 dB` |
| `S02` | Chain Sizzle Ride | -7.54 | 6679 | **`+0.04 dB`** | **`+18 Hz`** | `2,215` micro-collisions, passive damp `+0.1163 /s` |
| `S03` | Rivet Sizzle Ride + Brush | -34.23 | 8624 | **`-0.06 dB`** | **`-43 Hz`** | Composed Sizzle + Brush |
| `E01` | External Perc+Noise + Built-in Strike | -12.73 | 5678 | `-3.19 dB` | `+1277 Hz` | Expected: Rust `Standard` uses physical Bidirectional Hertz for the built-in strike, whereas Python `render_with_external_excitation` forces unidirectional pulse |
| `N02` | 16" Crash Standard + Stochastic | -14.16 | 2373 | `-0.32 dB` | `-143 Hz` | **16× faster** than `N01` Full SAV with comparable Wash centroid (`2373` vs `2275 Hz`) |
| `M01` | Combined Ride(Sizzle)+Crash+Hi-Hat | -9.49 | 6273 | — | — | Multi-instrument Rust ensemble mix |

---

## 4. Full Nonlinear SAV Energy & Numerical Audit

Explicitly separating **Modified SAV Discrete Energy** ($\tilde{E}^n = E_{\text{kin}} + U_2 + \frac{1}{2}\psi^2 - C_0$), **Physical Mechanical Energy** ($E_{\text{phys}}^n = E_{\text{kin}} + U_2 + V_{\text{nl}}(\mathbf{q}^n)$), and **Auxiliary Variable Consistency** ($|\frac{1}{2}\psi^2 - (V_{\text{nl}}(\mathbf{q}) + C_0)|$):

| Audit Case | `peak_v_nl_ratio` | `rel_modified_energy_balance_err` | `max_aux_consistency_err_j` | `sav_min_arg` ($C_0=25$) | `sav_guard_triggered` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Undamped Free SAV (`integration_assets`) | `> 0` | **`< 1.0e-11`** | Finite & bounded | `> 24.99` | `false` |
| `N01` Forced Damped (`gamma = 0.85`, 4.0 s) | `0.021328` | **`6.71e-11`** | `1.92e-5 J` (`0.10%` of `E_peak`) | `24.999876` (exact Python match) | `false` |
| `N01` Linear Limit (`gamma = 0.0`, 2.0 s) | **`0.000000`** | **`5.82e-13`** | `3.55e-15 J` | `25.000000` | `false` |

- `cum_work_j = 0.01555655 J` vs `cum_damping_j = 0.01555366 J` + `final_modified_energy_j = 2.89e-6 J` (`final_physical_energy_j = 3.97e-8 J`).
- Weak strike (`v = 0.12`) vs hard strike (`v = 0.95`) confirms monotonic amplitude-dependent nonlinear potential scaling with zero clipping, NaN, or instability.

---

## 5. Single-Thread Release Build Benchmarks

Measured via `target/release/cymbalium` under `nice -n 15` in isolated minimal child processes (true standalone Peak RSS excluding Python/NumPy):

| Benchmark Case | Audio Duration (s) | Wall Time (s) | RTF | Realtime Speedup | Standalone Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mallet_smooth_pulse` (512 modes) | 3.6 | 0.2126 | **0.0591x** | 16.9× | 13.88 |
| `mallet_hertz` (512 modes) | 3.6 | 0.2151 | **0.0597x** | 16.7× | 13.88 |
| `external_audio` (2 ch + strike) | 4.2 | 0.2798 | **0.0666x** | 15.0× | 14.08 |
| `sizzle_rivet_ride` (512 modes) | 4.8 | 0.3329 | **0.0693x** | 14.4× | 14.30 |
| `sizzle_chain_ride` (512 modes) | 4.8 | 0.3931 | **0.0819x** | 12.2× | 14.07 |
| `crash16_std_stoch` (512 modes) | 4.0 | 0.6127 | **0.1532x** | 6.5× | 13.89 |
| `brush_ride_jazz` (512 modes) | 4.8 | 0.8733 | **0.1819x** | 5.5× | 14.07 |
| `hihat_pedal_chick` (2×256 modes, 2× ov) | 2.4 | 1.1422 | **0.4759x** | 2.1× | 14.03 |
| `hihat_groove` (2×256 modes, 2× ov) | 5.2 | 2.6909 | **0.5175x** | 1.9× | 13.86 |
| `crash16_full_sav` (48 NL + 464 lin, 2× ov) | 4.0 | 9.8983 | **2.4746x** | 0.40× | 14.07 |

---

## 6. Known Limitations & CY6d Handoff Notes

1. **Causal Streaming FIR Decimator Phase Offset**: Our zero-lookahead streaming `StreamingDecimator` (`49`-tap Kaiser FIR at `ov = 2`) introduces a constant 12-sample group delay (with a 0.5-sample fractional phase offset relative to SciPy's offline zero-phase `resample_poly`). This preserves strict causality and bit-exact block-size invariance while matching all energy, centroid, and 5-band spectral targets.
2. **Full Nonlinear SAV Cost**: At `f64` scalar single-thread, `Full` SAV runs at `2.47x RTF` (vs `0.153x RTF` for `Standard + Stochastic`), making `Standard + Stochastic` the default workhorse and `Full` SAV an opt-in physical benchmark/offline mode. CY6d `f32`/SIMD should focus on the `eval_potential_and_grad` `R × N × N` contraction and the `2×256`-mode Hi-Hat dual-shell loop (`0.52x RTF`).
3. **Fixed `f64` Reference Snapshot for CY6d**: [cy6c_f64_reference.json](../outputs/metadata/cy6c_f64_reference.json) locks the exact `f64` Peak, RMS, Spectral Centroid, 5-Band Energy, WAV SHA-256, and SAV diagnostics for all 21 CY6c cases so CY6d `f32`/SIMD and `wasm32` optimizations can be numerically verified against the `f64` reference.
4. **Listening Review Required Before CY6d**: All 21 CY6c WAVs (fixed gain + `-1 dBFS` normalized in `outputs/wav/cy6c/`) are ready for user listening evaluation.
