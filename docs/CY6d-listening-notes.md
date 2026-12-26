# CY6d Listening Notes

- **Date**: 2026-12-26
- **Listening set**: Fixed-gain 48 kHz / PCM24 / Mono WAVs in `outputs/wav/cy6d/` (no independent normalization)
- **Result summary**: 5 evaluated (`D01`, `D04`, `D06`, `D11`, `D12`) — **4 indistinguishable / 1 slight difference (practically fine)**; remaining 7 cases (`D02`, `D03`, `D05`, `D07`, `D08`, `D09`, `D10`) are **未評価 (not evaluated)**.

## Verbatim User Evaluation

- `D01` (`f64-ref` vs `f64` vs `f32`, Standard Ride Jazz Swing): **差が分からない**
- `D04` (`f64-ref` vs `f64` vs `f32`, Dual-Shell Hi-Hat Groove): **少し違うが、ほぼ問題ない**
- `D06` (`f64-ref` vs `f64` vs `f32`, 16" Thin Crash Full SAV Hard): **差が分からない**
- `D11` (Native `f32` vs WASM SIMD128 `f32`, Standard Ride Jazz Swing): **差が分からない**
- `D12` (Native `f32` vs WASM SIMD128 `f32`, 16" Thin Crash Full SAV Hard): **差が分からない**

### 未評価 (Not Evaluated)
- `D02`, `D03`, `D05`, `D07`, `D08`, `D09`, `D10`

## Numerical Note on `D04`

No further tuning or optimization is requested. The slight audible difference in `D04` corresponds quantitatively to 7 rim micro-bounce timing shifts out of 2,176 discontinuous unilateral collisions between `f64-ref` and `f32` (`total_rim_impacts`: `2,176` vs `2,169`, `peak_stick`: `226.5321` vs `226.5320 N`, `peak_rim`: `112.4332` vs `112.4317 N`, `total_rim_impulse`: `3.167779` vs `3.173553 N·s`, `ΔRMS`: `-0.00163 dB`, `ΔCentroid`: `-0.946 Hz`, `max_band_err`: `0.1982 pp`, raw waveform `SNR`: `16.51 dB`).

## Backend Recommendation for CY7

- **Default runtime candidate**: `ComputeBackend::F32` (audio quality passed; real-time capable in both Native and `wasm32-unknown-unknown` SIMD128).
- **Retained backends**: `ComputeBackend::F64Optimized` (PCM24 identical to reference with ~1.6–3.1× speedup) and `ComputeBackend::F64Reference` (Tier 1 bit-exact regression baseline).
