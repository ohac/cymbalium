# Cymbalium Numerical Contract (CY6d `f64-ref` / `f64` / `f32` / WASM)

This document defines the exact mathematical and numerical contract for `cymbalium-core` **`0.4.0-cy6d`**, extending CY6a's `f64` scalar reference contract with Tier 2 tolerances for Safe Rust `F64Optimized`, hybrid-precision `F32`, and `wasm32-unknown-unknown` (Scalar & SIMD128).

## 1. Modal State Variable & Mass Normalization

- **Modal coordinates**: Eigenmodes are mass-normalized ($\mathbf{\Phi}^T \mathbf{M} \mathbf{\Phi} = \mathbf{I}$, unit modal mass $m_k \equiv 1$ in generalized coordinates; total physical shell mass `shell_mass_kg` is stored explicitly in the manifest for bidirectional Hertz contact scaling $1/\sqrt{M_{\text{shell}}}$).
- **Continuous ODE per mode $k$**:
  $$\ddot{q}_k(t) + 2\sigma_k \dot{q}_k(t) + \omega_{0,k}^2 q_k(t) = u_k(t), \qquad \omega_{0,k} = 2\pi f_k, \quad 0 < \sigma_k < \omega_{0,k}$$
- **Decay rate and $T_{60}$**:
  $$T_{60,k} = \frac{\ln(1000)}{\sigma_k} \approx \frac{6.907755278982137}{\sigma_k}$$
- **Complex state transformation**:
  $$z_k(t) = \dot{q}_k(t) + (\sigma_k - i \omega_{d,k}) q_k(t), \qquad \omega_{d,k} = \sqrt{\omega_{0,k}^2 - \sigma_k^2}$$
  so $\dot{z}_k(t) = p_k z_k(t) + u_k(t)$ with $p_k = -\sigma_k - i \omega_{d,k}$, and inverse recovery:
  $$q_k = -\frac{\operatorname{Im}(z_k)}{\omega_{d,k}}, \qquad \dot{q}_k = \operatorname{Re}(z_k) + \frac{\sigma_k}{\omega_{d,k}}\operatorname{Im}(z_k)$$

## 2. Exact ZOH Discretization & Sample-Alignment Convention

At sample period $\Delta t = 1 / f_s$:
$$a_k = e^{p_k \Delta t} = e^{-\sigma_k \Delta t}\bigl(\cos(\omega_{d,k}\Delta t) - i\sin(\omega_{d,k}\Delta t)\bigr), \qquad b_k = \frac{a_k - 1}{p_k}$$

At each sample index $n = 0, 1, 2, \dots$:
1. $z_k[n+1] = a_k z_k[n] + b_k u_k[n]$
2. $y[n] = g_{\text{out}} \sum_{k \in \text{active}} \operatorname{Re}\bigl(\gamma_k z_k[n+1]\bigr)$, where
   $$\gamma_k = R_k \left(1 - i \frac{\sigma_k}{\omega_{d,k}}\right) e^{i \theta_{0,k}}$$

## 3. Sample Rate Change Contract

- Supported range: `8,000 Hz <= sample_rate <= 384,000 Hz`.
- Poles $(a_k, b_k)$ are recomputed analytically from physical $(f_k, \sigma_k)$ at the target `sample_rate`.
- **Nyquist safety guard**: Modes with $f_k \ge 0.495 \, f_s$ are deterministically muted (`muted_above_nyquist()`).

## 4. Block-Size Invariance

- All three compute backends (`F64Reference`, `F64Optimized`, `F32`) are **bit-for-bit independent** of host `render_block` buffer partitioning:
  - Internal tiles in `LinearModalEngine` and `DeterministicHertz` are anchored to the absolute `sample_clock % 64`.
  - Stochastic control updates use fixed internal quantum `control_block_samples = 48`.
  - `F32` subnormal flushing (`|z| < 1e-24`) is anchored to absolute clock boundaries (`% 64`, control quantum boundary, or `% 1024` in Hi-Hat), never host block ends.

## 5. Precision Partitioning (`ComputeBackend::F32`)

To preserve physical stability while enabling SIMD auto-vectorization:
- **Kept in `f64`**: ZOH pole computation (`exp`/`sin`/`cos`), frequency/decay prewarping, bidirectional Hertz + Lankarani–Nikravesh contact integration, OU/Givens control updates, PRNG draws, Hi-Hat Pedal Chick envelopes, and SAV scalar energy/Sherman–Morrison solver.
- **Accelerated in `f32`**: Modal free-decay / multi-drive state updates (`modal_free_decay_accum_f32`, `modal_multi_drive_block_f32`, `modal_step_readout_f32`), dot products (`dot_chunked_f32`), and low-rank SAV tensor contractions (`sav_eval_potential_and_grad_hybrid_f32`).
- **Subnormal threshold**: `F32_SUBNORMAL_FLUSH = 1.0e-24` (below `-480 dBFS`).

## 6. Reproducibility Tiers & Verified Thresholds

| Tier | Comparison | Verified Result (`0.4.0-cy6d`) |
|---|---|---|
| **Tier 1** | `F64Reference` vs CY6b / CY6c WAV SHA-256 | **Bit-exact match** (`B01`, `N01`, disk `20/20` CY6b + `62/62` CY6c) |
| **Tier 2A** | `F64Optimized` vs `F64Reference` | **SNR = 999 dB** (PCM24 identical) on `D01`, `D02`, `D04`, `D06` |
| **Tier 2B** | `F32` vs `F64Reference` | `D06` SAV: **121.43 dB** (rel. SAV energy err `1.25e-10`); `D02/D03/D07` Stoch: **94–96 dB**; `D10` Mallet: **76.49 dB**; `D01` Det. Hertz: **65.49 dB** (`ΔRMS 0.0000 dB`, `ΔCentroid 0.00 Hz`, phase drift only); `D05` Chick: **69.87 dB**; `D04` Hi-Hat Groove: **16.51 dB** (`ΔRMS -0.0016 dB`, `ΔCentroid -0.95 Hz`, chaotic rim-slap timing divergence) |
| **Tier 2C** | Native vs WASM Scalar / SIMD128 (`wasm32-unknown-unknown`) | Standard Ride `f64-ref`: **118.81 dB**; Standard Ride `f32`: **118.81 dB**; Full SAV Crash `f32`: **110.01 dB** (`ΔRMS +0.00000 dB`) |

Note: Cross-target `f32` / `f64` outputs may differ in trailing ULPs due to platform `libm` and FMA contraction; Tier 2 verifies quantitative SNR, RMS, spectral centroid, band energy, and SAV energy balance rather than cross-platform bit equality.
