# Cymbalium Numerical Contract (CY6a `f64` Scalar Reference)

This document establishes the exact mathematical and numerical contract for `cymbalium-core` in **CY6a**, building on `cymbal-lab/docs/CY6-rust-contract.md` and clarifying details discovered during CY6a implementation.

## 1. Modal State Variable & Mass Normalization

- **Modal coordinates**: Eigenmodes are mass-normalized ($\mathbf{\Phi}^T \mathbf{M} \mathbf{\Phi} = \mathbf{I}$, unit modal mass $m_k \equiv 1$ in generalized coordinates; total physical shell mass `shell_mass_kg` is stored explicitly in the manifest for CY6b bidirectional Hertz contact scaling $1/\sqrt{M_{\text{shell}}}$).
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

**Clarification vs `cymbal-lab/docs/CY6-rust-contract.md`**:
- Note that `y[n]` is read **after** advancing `z[n] -> z[n+1]` with `u[n]`. This matches Python `ModalResonatorBank.process_events` (lines 240–245 and `_process_free_decay_aligned`), eliminating any 1-sample phase offset between Python and Rust.
- **Unidirectional strike force**:
  $u_k[n] = \sum_{\text{active strikes } s} \phi_k(r_s, \theta_s) \, e_k \, F_s[n]$, where $F_s[n]$ is the skewed $\sin^{1.5}(\pi u^{\text{skew}})$ pulse normalized so $\sum_n F_s[n]\Delta t = v^{1.35}$, and pulse sample length uses IEEE-754 round-half-to-even (`round_ties_even()`), matching Python's `round()` identically!

## 3. Sample Rate Change Contract

- Supported range: `8,000 Hz <= sample_rate <= 384,000 Hz`.
- Poles $(a_k, b_k)$ are recomputed analytically from physical $(f_k, \sigma_k)$ at the target `sample_rate` (preserving physical frequencies and $T_{60}$ independently of sample rate!).
- **Nyquist safety guard**: Any mode with $f_k \ge 0.495 \, f_s$ is deterministically muted (excluded from `active_indices` and counted in `muted_above_nyquist()`) so aliasing/foldback never occurs when rendering a 48 kHz mode bank at e.g. 44.1 kHz or 22.05 kHz.

## 4. Block-Size Invariance

- `LinearModalEngine::render_block(&mut [f64])` advances strictly sample-by-sample using an internal `sample_clock: u64`.
- Rendering `N` samples in one call is **bit-for-bit identical** to rendering `N` samples across any partition of arbitrary chunk sizes (`1, 37, 64, 73, 128, 513, 4096`).

## 5. Reproducibility Tiers & Floating-Point Tolerances

1. **Same-target reproducibility (Tier 1 — Mandatory)**:
   - Identical binary, mode bank, events, and sample rate produce **bit-for-bit identical** `f64` arrays and 24-bit PCM WAV SHA-256 across repeated runs and arbitrary block sizes.
2. **Python (`f64`) vs Rust (`f64` scalar, CY6a reference)**:
   - Expected 24-bit PCM WAV SNR: **$> 125\text{ dB}$** (limited essentially by 24-bit quantization floor ~`-144 dB` / 1 LSB $\approx 1.19 \times 10^{-7}$), max sample error $< 5 \times 10^{-7}$, Peak difference $< 0.001\text{ dB}$, dominant frequency difference $= 0.0\text{ Hz}$, $T_{60}$ difference $< 0.001\text{ s}$.
3. **Cross-target Native vs WASM (Tier 2 — CY6d preparation)**:
   - Identical code across architectures may differ in ULP rounding due to FMA contraction or platform `libm` (`sin`/`cos`/`exp`). Cross-target verification uses quantitative SNR thresholds (`> 100 dB` for `f64`, `> 75 dB` for future `f32` SIMD) rather than assuming cross-platform bit equality.
