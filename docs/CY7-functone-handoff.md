# CY7 Functone Plugin Handoff Guide

This document summarizes the **Cymbalium `0.4.0-cy6d`** portable DSP Core interface and the key integration considerations for **CY7 (Functone WASM Plugin)**.

> **Scope notice**: Functone was NOT modified during CY6. Nothing in `cymbalium-core` depends on Functone types, ABI, or Q4.28 fixed-point math.

---

## 1. Crate & Safety Posture

| Crate | Purpose | External Crates | `unsafe` Policy |
|---|---|---|---|
| `cymbalium-core` | Pure DSP synthesis engine (single-shell, Hi-Hat, SAV, stochastic, sizzle, exciters) | **0** | `unsafe_code = "forbid"` |
| `cymbalium-cli` | Standalone CLI (`list-presets`, `info`, `validate`, `render-hit`, `render-events`) | **0** | `unsafe_code = "forbid"` |
| `cymbalium-wasm-harness` | Reference `wasm32-unknown-unknown` C-ABI `cdylib` (in-memory load + `f32` block render) | **0** | Minimal FFI boundary only (`unsafe_code = "deny"`) |

---

## 2. Recommended Backend & Quality Defaults

| Instrument Family | Recommended Quality | Recommended Backend | Typical RTF (Native) | Typical RTF (WASM SIMD128) | Causal Latency |
|---|---|---|---|---|---|
| Ride (`Light`) | `QualityTier::Light` | `ComputeBackend::F32` | `~0.011x` | `< 0.01x` | `0` samples |
| Ride (`Standard`) | `QualityTier::Standard` | `ComputeBackend::F32` | `~0.013x` | `~0.014x` | `0` samples |
| Ride (`Standard + Stochastic`) | `QualityTier::Standard` | `ComputeBackend::F32` | `~0.073x` | `~0.083x` | `0` samples |
| Crash 16"/18" (`Standard + Stoch`) | `QualityTier::Standard` | `ComputeBackend::F32` | `~0.07x` | `~0.08x` | `0` samples |
| Crash 16" (`Full Nonlinear SAV`) | `QualityTier::Full` | `ComputeBackend::F32` | `~0.74x` | `~0.78x` | `12` samples |
| Hi-Hat 14" Dual-Shell | `HiHatEngine` | `ComputeBackend::F32` | `~0.25x` | (check in CY7) | `12` samples |

`ComputeBackend::F64Reference` remains available for offline golden regression verification (Tier 1 bit-exact with CY6a–CY6c).

---

## 3. Public In-Memory DSP Core API (Zero Filesystem I/O)

### Asset Loading
- `ModeBank::from_manifest_json_and_bytes(manifest_json: &str, bytes: &[u8]) -> Result<ModeBank>`
- `NonlinearCouplingBank::from_manifest_json_and_bytes(manifest_json: &str, bytes: &[u8]) -> Result<NonlinearCouplingBank>`
- `CymbalPreset::from_memory(preset_json, (active_m, active_bin), base, nonlinear) -> Result<CymbalPreset>`
- `HiHatPreset::from_memory(preset_json, top_m, top_bin, bot_m, bot_bin) -> Result<HiHatPreset>`

All binary payloads are validated strictly (magic, version, length, SHA-256, finiteness, trailing bytes).

### Instance Lifecycle & Real-Time Block Processing
- **Create**: `CymbalEngine::new(&preset, config)` / `HiHatEngine::new(&hh_preset, hh_config)`
- **Schedule events (sample-offset relative to current clock)**:
  - `engine.schedule_strike_at_offset(sample_offset, &strike_event)`
  - `engine.trigger_choke_at_offset(sample_offset)` (note: on `Light` + unidirectional, set `config.enable_runtime_choke = true`)
  - For Hi-Hat pedal curves, supply `PedalControlPoint`s via `set_pedal_trajectory(...)`.
- **Render**:
  - `engine.render_block_f32(&mut out_f32)` (mono `f32`, **zero heap allocation**, fixed internal control quantum `48` samples for strict block-size invariance).
  - `engine.render_block(&mut out_f64)` (native `f64` API).
- **Reset**: `engine.reset()` restores exact rest state and deterministic PRNG streams.
- **Queries**:
  - `engine.latency_samples() -> usize` (`0` or `12`)
  - `engine.estimated_tail_s() -> f64` (max modal `T60` + latency)
  - `engine.dsp_state_bytes() -> usize` (runtime state excluding shared mode banks)
  - `preset.mode_banks_memory_bytes() -> usize` (mode/coupling asset RAM)
  - `engine.sample_clock() -> u64`
  - `engine.active_mode_count() -> usize`
  - `engine.muted_above_nyquist() -> usize`

### Sample Rate Contract
- Supported: `8,000 Hz <= sample_rate <= 384,000 Hz`.
- Poles are recomputed analytically from physical `(f_k, sigma_k)` at the requested sample rate.
- Modes with `f_k >= 0.495 * sample_rate` are muted automatically to prevent aliasing.

### Seed Management
Deterministic domain-separated PRNGs (`SplitMix64` / `Xoshiro256++`):
- `instrument_seed`: OU modal drift (`Mechanism C`)
- `performance_seed`: per-event strike micro-variation (`Mechanism B`)
- `noise_seed`: excitation noise, Givens diffusion, shimmer (`Mechanisms A, D, E`)
- Separate seeds for `sizzle`, `brush`, and `chick_seed` (Hi-Hat pedal chick / open shimmer).

---

## 4. WASM Binary & Linear Memory Budget

Measured with `crates/cymbalium-wasm-harness` on `wasm32-unknown-unknown` (`--release`, `opt-level=3`, `lto="thin"`):
- `.wasm` binary (Scalar): `454,409 bytes` (~444 KB)
- `.wasm` binary (`+simd128`): `451,802 bytes` (~441 KB, **`3,568`** `0xfd` SIMD128 prefix bytes in Code section)
- Runtime linear memory (in Node.js WebAssembly):
  - Ride `Standard` (`f32`, 512 modes): `4.56 MB` (includes uploaded CMYM payload during init)
  - Crash 16" `Full SAV` (`f32`, 512 linear + 48 coupled / Rank 20): `5.81 MB`
- Note: `wasm32-wasip1` stdlib is not bundled in the current Nix `rustc 1.99.1` sysroot; `wasm32-unknown-unknown` is the recommended target for Functone plugin hosting.

---

## 5. Functone ABI Design Considerations for CY7

Because Cymbalium is a **continuously ringing physical instrument** rather than a stateless per-note synth, the CY7 adapter (`cymbalium-functone`, kept outside `cymbalium-core`) should account for:

1. **Continuous multi-strike voice model**: A cymbal instance MUST keep ringing when a new hit arrives (bidirectional Hertz contact interacts with the moving plate!). Avoid spawning isolated voices per note or cutting off prior resonance on `note_on`.
2. **Zone / articulation mapping**: Map MIDI note or Functone articulation params to `(zone / radius_norm, angle_rad, velocity, stick_hardness)`, choke trigger, and Hi-Hat pedal opening (`gap_mm`).
3. **Host latency & tail reporting**: Expose `latency_samples()` (`12` for Full SAV / Hi-Hat, `0` otherwise) and `estimated_tail_s()` so offline renders do not truncate natural cymbal decay.
4. **In-memory asset embedding / host delivery**: Pass CMYM / CMYN bytes via the host or embed selected presets in the adapter crate (respecting provenance labels documented in `docs/licensing-and-provenance.md`).
5. **Q4.28 / fixed-point conversion**: Perform any Functone-specific sample format conversion strictly inside `cymbalium-functone`, keeping `cymbalium-core` pure IEEE-754 floating point.
6. **External audio resonator mode (optional)**: `schedule_external_channel` already works with pure sample slices; in CY7 this can be exposed as a sidechain/effect adapter if desired.
