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
- **`wasm32-wasip1`**: NOT bundled in the current Nix `rustc 1.99.1` sysroot (only `wasm32-unknown-unknown` and `wasm32v1-none`).
- **Binary size**: Scalar `454,409 bytes` (~444 KB) | SIMD128 `451,802 bytes` (~441 KB)
- **Code section SIMD128 `0xfd` prefix bytes**: Scalar `57` → SIMD128 **`3,568`** (verified emitted SIMD128!)

| Workload | WASM Scalar RTF | WASM SIMD128 RTF | SIMD128 Speedup | Linear Mem | Native Parity (SNR / ΔRMS) |
|---|---:|---:|---:|---:|---|
| Standard Ride `f64-ref` | `0.0711x` | `0.0695x` | `1.02×` | `4.50 MB` | **`118.81 dB`** / `0.0000 dB` |
| Standard Ride `f32` | `0.0351x` | **`0.0139x`** | **`2.53×`** | `4.56 MB` | **`118.81 dB`** / `0.0000 dB` |
| Std+Stoch Ride `f32` | `0.1147x` | **`0.0828x`** | **`1.39×`** | `4.63 MB` | (same stochastic stream) |
| Full SAV Crash `f32` | `1.6277x` | **`0.7749x`** | **`2.10×`** | `5.81 MB` | **`110.01 dB`** / `+0.00000 dB` |

---

## 6. D01–D12 Listening Comparison WAVs (Fixed Gain, 48 kHz / PCM24 / Mono)

All 26 fixed-Gain WAVs reside in `outputs/wav/cy6d/` with SHA-256 recorded in `outputs/metadata/cy6d_wav_hashes.json` and full numerical metrics in `outputs/metadata/cy6d_verification.json`. No independent normalization was applied so Gain differences remain audible.

| ID | Workload | `f64-ref` vs `f64` | `f64-ref` vs `f32` (SNR / ΔRMS / ΔCentroid) | Notes |
|---|---|---|---|---|
| `D01` | Standard Ride Jazz Swing | `999 dB` | `65.49 dB` / `+0.0000 dB` / `+0.00 Hz` | Tiny cumulative phase drift over 4.8 s in `DeterministicHertz` |
| `D02` | Std+Stoch Ride Jazz Swing | `999 dB` | `94.11 dB` / `+0.0000 dB` / `+0.00 Hz` | Poles refreshed per 48-sample control quantum |
| `D03` | Bright Ride Lingering Restrikes | — | `94.74 dB` / `-0.0000 dB` / `-0.00 Hz` | |
| `D04` | Hi-Hat Groove (Chick + Shimmer) | `999 dB` | `16.51 dB` / `-0.0016 dB` / `-0.95 Hz` | Multi-point rim-slap timing diverges; perceptually identical energy/spectrum |
| `D05` | Hi-Hat Pedal Chick | — | `69.87 dB` / `-0.0001 dB` / `-0.04 Hz` | |
| `D06` | 16" Thin Crash Full SAV Hard | `999 dB` | **`121.43 dB`** / `+0.0000 dB` / `+0.00 Hz` | Rel. SAV energy err: `6.58e-11` (`f64`), `1.25e-10` (`f32`) |
| `D07` | 18" Medium Crash Std+Stoch | — | `96.00 dB` / `-0.0000 dB` / `+0.01 Hz` | |
| `D08` | Rivet Sizzle Ride | — | `999 dB` | Delegates active sizzle step to `f64` |
| `D09` | Brush Ride Jazz Swing | — | `999 dB` | Delegates active brush step to `f64` |
| `D10` | 18" Crash Mallet Swell | — | `76.49 dB` / `-0.0004 dB` / `+0.02 Hz` | |
| `D11` | Standard Ride `f32` WASM SIMD128 | — | **`118.81 dB`** vs Native `f32` | Executed in Node.js WebAssembly |
| `D12` | 16" Crash Full SAV `f32` WASM SIMD128 | — | **`110.01 dB`** vs Native `f32` | Executed in Node.js WebAssembly |

---

## 7. Tier 1 Regression Verification

- Existing WAVs intact on disk: **CY6b `20/20`**, **CY6c `62/62`**.
- Re-rendered under `--backend f64-ref`:
  - `B01_classic_ride_std_swing.wav`: **exact SHA-256 match** (`a07115c9d58936d9...`)
  - `N01_crash16_full_sav_hard.wav`: **exact SHA-256 match** (`0d048662afa8d738...`)

---

## 8. CLI & Nix Packaging

- Added `list-presets`, `--backend <f64-ref|f64|f32>`, `--presets-dir`, `CYMBALIUM_DATA_DIR`, and exe-relative `../share/cymbalium/presets` resolution.
- `flake.nix` upgraded to `0.4.0-cy6d` with `lld` in devShell and self-contained preset/asset installation in `$out/share/cymbalium/`.
