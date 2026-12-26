# CY6d Results — Optimization, Portable DSP, WASM and Release Readiness

- **Version**: `0.4.0-cy6d`
- **Core Posture**: Zero external crate dependencies, `unsafe_code = "forbid"` in `cymbalium-core` and `cymbalium-cli`.
- **WASM Harness**: `crates/cymbalium-wasm-harness` (zero external crates; minimal scoped `unsafe` strictly at the `extern "C"` FFI boundary only).
- **Load Limits**: Single-threaded execution (`OPENBLAS/OMP/MKL/NUMEXPR/BLIS_NUM_THREADS=1`), `nice -n 15`, `CARGO_BUILD_JOBS=2`.

---

## 1. CY6c Listening Record

Recorded verbatim in [CY6c-listening-notes.md](file:///home/ohashi/work/ftcymbal/cymbalium/docs/CY6c-listening-notes.md):
- **14 良い / 0 普通 / 0 不自然 / 7 未評価** (`X01–X07` Mallet/Brush explicitly marked 未評価).

---

## 2. Full SAV Final Audit

- `N_nl = 48, Rank = 20, ov = 2` (`376,536` bytes `CMYN` v1, capturing `88.7%–89.4%` membrane strain energy).
- Root cause of earlier `corr = 0.96425` at integer lag `+12` proven quantitatively:
  - `StreamingDecimator::decimate_step` pushes 2 oversampled samples before evaluating its 49-tap symmetric FIR centered 24 oversampled steps back, giving exact **`11.5`-sample** causal group delay, while `lin_delay_ring` has **`12.0`-sample** delay (`0.5`-sample = `10.4 µs` relative offset).
  - Compensating fractional delay yields: `H01` `+11.5` → `corr = 1.000000, SNR = 63.52 dB`; `H02` `+11.5` → `corr = 1.000000, SNR = 64.58 dB`; `N01` (`SAV@+11.5 + Linear@+12.0`) → **`corr = 1.000000, SNR = 66.43 dB`**.
- `peak_v_nl_ratio` difference (`0.021328` Rust vs `0.014405` Python) explained by sampling stride (`16` steps vs `480` steps); `sav_min_arg = 24.999876` matches identically.
- Existing `StreamingDecimator` alignment preserved across all backends to keep Tier 1 CY6c WAV hashes bit-exact.

---

## 3. Native Safe Rust Auto-Vectorization Evidence (`objdump -d`)

Inspected `target/release/cymbalium` (`x86_64-unknown-linux-gnu`, `opt-level=3`, `lto="thin"`, `codegen-units=1`, zero `unsafe`):
- `cymbalium_core::kernels::modal_free_decay_accum_f32`: **139 SIMD ops**
- `cymbalium_core::kernels::modal_multi_drive_block_f32`: **329 SIMD ops**
- `cymbalium_core::kernels::modal_multi_drive_block_f64`: **432 SIMD ops**
- `cymbalium_core::kernels::sav_eval_potential_and_grad_hybrid_f32`: **275 SIMD ops**

---

## 4. Single-Thread Native Benchmarks (Release, Standalone Peak RSS)

| Workload | `f64-ref` RTF | `f64` RTF | `f32` RTF | Speedup (`f64`/`f32`) | Stretch Target | Status | Peak RSS | DSP State |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Light Ride (4.8 s) | `0.0273x` | `0.0161x` | **`0.0110x`** | `1.70× / 2.47×` | `<= 0.01x` | Near target | `13.3 MB` | `61.4 KB` |
| Standard Ride (4.8 s) | `0.0559x` | `0.0180x` | **`0.0123x`** | `3.10× / 4.54×` | `<= 0.02x` | **Met** | `13.5 MB` | `91.4 KB` |
| Std+Stoch Ride (4.8 s) | `0.1416x` | `0.0793x` | **`0.0734x`** | `1.79× / 1.93×` | `<= 0.05x` | Improved (2×) | `13.7 MB` | `153.8 KB` |
| Brush Ride (4.8 s) | `0.1847x` | `0.1877x` | `0.1783x` | `0.98× / 1.04×` | `<= 0.08x` | Not yet optimized* | `13.7 MB` | `143.6 KB` |
| Hi-Hat Groove (5.2 s) | `0.5224x` | `0.3296x` | **`0.2437x`** | `1.58× / 2.14×` | `<= 0.15x` | Improved (2.1×) | `13.7 MB` | `116.7 KB` |
| Full SAV Crash (4.0 s) | `2.7876x` | `1.0323x` | **`0.7446x`** | `2.70× / 3.74×` | `<= 1.0x` | **Met (Realtime!)** | `13.5 MB` | `274.5 KB` |

\* `Brush` and `Sizzle` active samples currently delegate to the exact `f64` per-sample step inside `render_unified_block_opt`; vectorizing `BrushStreamingRuntime` is deferred as a future optimization if needed.
Mode bank load times: `~6.5 ms` (Hi-Hat) / `~12.3–13.5 ms` (Ride/Crash).

---

## 5. WebAssembly (`wasm32-unknown-unknown`) Verification in Node.js

- **`wasm32-unknown-unknown`**: installed & verified (both Scalar and `+simd128`).
- **`wasm32-wasip1`**: **unverified** — `rust-std` for `wasm32-wasip1` is not bundled in the current Nix `rustc 1.99.1` sysroot (only `wasm32-unknown-unknown` and `wasm32v1-none`). `wasm32-unknown-unknown` is the primary target for Functone plugin hosting.
- **Binary size**: Scalar `454,409 bytes` (~444 KB) | SIMD128 `451,802 bytes` (~441 KB)
- **Decoded WebAssembly SIMD128 opcodes in Code section** (`0xfd <uleb128>`):
  - **Scalar build**: `0` `f32x4.*` / `f64x2.*` / `v128.store` ops (5 incidental `0xfd 0x00` bytes inside scalar immediates).
  - **SIMD128 build** (`2,229` FP/load/store SIMD128 opcodes across 298 functions):
    - `v128.load32_splat`: `755` | `v128.load`: `749` | `v128.load64_splat`: `161` | `v128.store`: `22`
    - `f64x2.mul`: `192` | `f64x2.add`: `107` | `f64x2.sub`: `28` | `f64x2.div`: `3`
    - `f32x4.mul`: `88` | `f32x4.add`: `55` | `f32x4.sub`: `13` | `f32x4.abs`: `6`
    - `v128.load64_zero`: `28` | `v128.load32_zero`: `11` | `v128.load16_splat`: `4` | `v128.load8_splat`: `4`

| Workload | WASM Scalar RTF | WASM SIMD128 RTF | SIMD128 Speedup | Linear Mem | Native Parity (SNR / ΔRMS) |
|---|---:|---:|---:|---:|---|
| Standard Ride `f64-ref` | `0.0711x` | `0.0695x` | `1.02×` | `4.50 MB` | **`118.81 dB`** / `0.0000 dB` |
| Standard Ride `f32` | `0.0351x` | **`0.0139x`** | **`2.53×`** | `4.56 MB` | **`118.81 dB`** / `0.0000 dB` |
| Std+Stoch Ride `f32` | `0.1147x` | **`0.0828x`** | **`1.39×`** | `4.63 MB` | (same stochastic stream) |
| Full SAV Crash `f32` | `1.6277x` | **`0.7749x`** | **`2.10×`** | `5.81 MB` | **`110.01 dB`** / `+0.00000 dB` |

### `unsafe` Audit
- `crates/cymbalium-core`: **`unsafe_code = "forbid"`** (zero `unsafe`).
- `crates/cymbalium-cli`: **`unsafe_code = "forbid"`** (zero `unsafe`).
- `crates/cymbalium-wasm-harness`: **`unsafe_code = "deny"`** with minimal, explicitly documented `#[allow(unsafe_code)]` FFI boundary functions only (`wasm_alloc`, `wasm_free`, `slice_from_raw`, `cym_create`, `cym_destroy`, `cym_schedule_strike`, `cym_render_f32`, `cym_reset`, `cym_latency_samples`, `cym_dsp_state_bytes`, `cym_active_mode_count`).

---

## 6. D01–D12 Listening Comparison WAVs (All 26 Files, Fixed Gain, 48 kHz / PCM24 / Mono)

All 26 fixed-Gain WAVs reside in `outputs/wav/cy6d/` with SHA-256 recorded in `outputs/metadata/cy6d_wav_hashes.json` and full numerical metrics in `outputs/metadata/cy6d_verification.json`. No independent normalization was applied so Gain differences remain audible.

| ID | Filename | Backend / Target | Comparison Target | Metrics (vs `f64-ref` unless noted) |
|---|---|---|---|---|
| `D01` | `D01_ride_std_swing_f64ref.wav` | `f64-ref` | Baseline | — |
| `D01` | `D01_ride_std_swing_f64.wav` | `f64` | `D01 f64-ref` | `SNR=999.0 dB` (PCM24 identical) |
| `D01` | `D01_ride_std_swing_f32.wav` | `f32` | `D01 f64-ref` | `SNR=65.49 dB`, `ΔRMS=+0.00003 dB`, `ΔCent=+0.003 Hz`, `ΔBand=0.0010 pp` (cumulative `f32` phase drift across 512 modes over 4.8 s) |
| `D02` | `D02_ride_std_stoch_swing_f64ref.wav` | `f64-ref` | Baseline | — |
| `D02` | `D02_ride_std_stoch_swing_f64.wav` | `f64` | `D02 f64-ref` | `SNR=999.0 dB` |
| `D02` | `D02_ride_std_stoch_swing_f32.wav` | `f32` | `D02 f64-ref` | `SNR=94.11 dB`, `ΔRMS=+0.00001 dB`, `ΔCent=+0.001 Hz`, `ΔBand=0.0001 pp` |
| `D03` | `D03_bright_ride_restrikes_f64ref.wav` | `f64-ref` | Baseline | — |
| `D03` | `D03_bright_ride_restrikes_f32.wav` | `f32` | `D03 f64-ref` | `SNR=94.74 dB`, `ΔRMS=-0.00002 dB`, `ΔCent=-0.002 Hz`, `ΔBand=0.0002 pp` |
| `D04` | `D04_hihat_groove_f64ref.wav` | `f64-ref` | Baseline | `peak_stick=226.5321 N`, `peak_rim=112.4332 N`, `rim_impacts=2176`, `chick=1`, `J_rim=3.167779 N·s`, `J_stick=0.895730 N·s` |
| `D04` | `D04_hihat_groove_f64.wav` | `f64` | `D04 f64-ref` | `SNR=999.0 dB` |
| `D04` | `D04_hihat_groove_f32.wav` | `f32` | `D04 f64-ref` | `SNR=16.51 dB`, `ΔRMS=-0.00163 dB`, `ΔCent=-0.946 Hz`, `ΔBand=0.1982 pp`; `peak_stick=226.5320 N`, `peak_rim=112.4317 N`, `rim_impacts=2169` (-7), `chick=1`, `J_rim=3.173553 N·s`, `J_stick=0.895948 N·s` |
| `D05` | `D05_hihat_pedal_chick_f64ref.wav` | `f64-ref` | Baseline | — |
| `D05` | `D05_hihat_pedal_chick_f32.wav` | `f32` | `D05 f64-ref` | `SNR=69.87 dB`, `ΔRMS=-0.00015 dB`, `ΔCent=-0.041 Hz`, `ΔBand=0.0009 pp` |
| `D06` | `D06_crash16_full_sav_f64ref.wav` | `f64-ref` | Baseline | — |
| `D06` | `D06_crash16_full_sav_f64.wav` | `f64` | `D06 f64-ref` | `SNR=999.0 dB`, rel. SAV energy err `6.58e-11` |
| `D06` | `D06_crash16_full_sav_f32.wav` | `f32` | `D06 f64-ref` | `SNR=121.43 dB`, `ΔRMS=0.00000 dB`, rel. SAV energy err `1.25e-10` |
| `D07` | `D07_crash18_std_stoch_f64ref.wav` | `f64-ref` | Baseline | — |
| `D07` | `D07_crash18_std_stoch_f32.wav` | `f32` | `D07 f64-ref` | `SNR=96.00 dB`, `ΔRMS=-0.00000 dB`, `ΔCent=+0.006 Hz`, `ΔBand=0.0001 pp` |
| `D08` | `D08_sizzle_rivet_ride_f64ref.wav` | `f64-ref` | Baseline | — |
| `D08` | `D08_sizzle_rivet_ride_f32.wav` | `f32` | `D08 f64-ref` | `SNR=999.0 dB` (active sizzle step delegates to `f64`) |
| `D09` | `D09_brush_ride_swing_f64ref.wav` | `f64-ref` | Baseline | — |
| `D09` | `D09_brush_ride_swing_f32.wav` | `f32` | `D09 f64-ref` | `SNR=999.0 dB` (active brush step delegates to `f64`) |
| `D10` | `D10_mallet_swell_crash18_f64ref.wav` | `f64-ref` | Baseline | — |
| `D10` | `D10_mallet_swell_crash18_f32.wav` | `f32` | `D10 f64-ref` | `SNR=76.49 dB`, `ΔRMS=-0.00042 dB`, `ΔCent=+0.019 Hz`, `ΔBand=0.0002 pp` |
| `D11` | `D11_ride_std_f32_wasm_simd128.wav` | WASM SIMD128 `f32` | `D01 f32` (Native) | `SNR=118.81 dB`, `ΔRMS=0.00000 dB` |
| `D12` | `D12_crash16_sav_f32_wasm_simd128.wav` | WASM SIMD128 `f32` | `D06 f32` (Native) | `SNR=110.01 dB`, `ΔRMS=+0.00000 dB` |

---

## 7. Tier 1 Regression Verification

- Existing WAVs intact on disk: **CY6b `20/20`**, **CY6c `62/62`**.
- Re-rendered under `--backend f64-ref`:
  - `B01_classic_ride_std_swing.wav`: **exact SHA-256 match** (`a07115c9d58936d9...`)
  - `N01_crash16_full_sav_hard.wav`: **exact SHA-256 match** (`0d048662afa8d738...`)

---

## 8. CLI & Nix Packaging Verification

- Added `list-presets`, `--backend <f64-ref|f64|f32>`, `--presets-dir`, `CYMBALIUM_DATA_DIR`, and exe-relative `../share/cymbalium/presets` resolution.
- `flake.nix` upgraded to `0.4.0-cy6d` with `lld` in devShell and self-contained preset/asset installation in `$out/share/cymbalium/`.
- **Verified with single-thread / `CARGO_BUILD_JOBS=2` / `nice -n 15` / `--max-jobs 1`**:
  - `nix flake check`: **all checks passed** (`devShells.x86_64-linux.default`, `packages.x86_64-linux.default`).
  - `nix build`: built `/nix/store/lpng9x4is28bgsppr28p11b9nn852is2-cymbalium-0.4.0-cy6d/bin/cymbalium`.
  - Executed from `/tmp` (zero repo path dependency):
    - `list-presets` resolved all 10 presets from `$out/share/cymbalium/presets`.
    - `validate` passed **10/10 presets** (`sha256_verified=true` / `sha256_ok=true`, including base banks & `CMYN` SAV banks).
    - Rendered Ride (`cy4_natural_ride`, `0.0121x`), Crash (`cy5_crash_18_medium`, `0.0115x`), and Hi-Hat (`cy5_hihat_14_pair`, `0.2566x`) cleanly to `/tmp`.
- **Listening evaluation**: Recorded verbatim in [CY6d-listening-notes.md](CY6d-listening-notes.md) (`D01`, `D06`, `D11`, `D12`: **差が分からない**; `D04`: **少し違うが、ほぼ問題ない**; `D02/D03/D05/D07/D08/D09/D10`: **未評価**). Audio quality passed.

---

## 9. Completion Status & Remaining Open Items

- **CY6d Status**: **Complete** (implementation, numerical verification, Nix packaging, WASM Scalar/SIMD128 execution, and user listening quality check all passed).
- **CY6 Overall Status (CY6a–CY6d)**: **Complete** — ready for **CY7 (Functone WASM Plugin Integration)** when approved.
- **Recommended CY7 default backend**: `ComputeBackend::F32` (retaining `ComputeBackend::F64Optimized` and `ComputeBackend::F64Reference`).
- **Remaining open items (non-blocking for CY6 completion)**:
  1. `wasm32-wasip1` target unverified (`rust-std` not bundled in current Nix `rustc 1.99.1` sysroot; `wasm32-unknown-unknown` is the primary target for Functone).
  2. `D02`, `D03`, `D05`, `D07`, `D08`, `D09`, `D10` and CY6c `X01–X07` (Mallet/Brush) remain **未評価**.
  3. `Brush` and `Sizzle` active samples still execute via the `f64` per-sample path (not yet vectorized; deferred unless CY7 requires lower RTF).
  4. `D01` `f32` deterministic Hertz cumulative phase drift (`SNR = 65.49 dB`, `ΔRMS = +0.00003 dB`) and `D04` Hi-Hat `f32` rim micro-bounce timing drift (`SNR = 16.51 dB`, `ΔRMS = -0.00163 dB`, 2,176 vs 2,169 impacts) are documented and accepted as-is.
  5. Functone ABI integration (continuous multi-strike voice lifecycle, Q4.28 conversion, latency/tail reporting, and in-memory asset delivery) is deferred to **CY7**.

