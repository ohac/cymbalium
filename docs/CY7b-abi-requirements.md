# CY7b Requirements — General Physical-Modeling Plugin ABI Extensions

CY7a proved that Cymbalium runs cleanly inside Functone ABI v1 (`108–121.5 dB` SNR vs Native `f32`, `0.00000 dB` `ΔRMS`), while exposing concrete ABI v1 limitations that apply equally to **any** physical-modeling percussion, piano, harp, or acoustic resonator plugin — not just Cymbalium.

> **Scope**: This document records requirements for future discussion. No ABI changes were made to Functone during CY7a.

---

## 1. Configurable / Tiered Fuel Budget for Project `render`

- **Observed in CY7a**: `functone plugin test` accepts `--fuel N`, but `functone render` / `project render` hardcodes `DEFAULT_FUEL_PER_CALL = 10,000,000` (`crates/functone-cli/src/plugin.rs:294`).
- **Impact**: `plate-32` (`10M`) and `plate-128` SIMD128 (`10M`) pass, whereas 512-mode Ride/Crash require `60M` Fuel (SIMD128) and Dual-Shell 2× oversampled Hi-Hat exceeds `400M`.
- **General requirement**: Expose a per-invocation or Manifest-declared/Host-capped Fuel profile (e.g. `standard` / `high_complexity`) for `render`, `stems`, and `validate`.

## 2. Compiled Module Reuse & Persistent Instrument-Level Instances

- **Observed in CY7a**: Functone creates, compiles (Cranelift `~1.0 s`), instantiates, and destroys a fresh Wasmtime `Module`/`Instance` per Note.
- **Impact**:
  1. Per-Note compilation/instantiation dominates wall time (`1.1 s` for 1.0 s audio vs `0.027 s` Native!).
  2. Embedded Mode Banks (`1.2–3.0 MB`) are re-parsed on every Note.
  3. Ringing state cannot survive across overlapping strikes.
- **General requirement**: Support an **instrument-scoped instance** lifecycle (compile once per bundle, instantiate once per track/voice-group) with sample-accurate **event lists** (`note_on` / `strike` / `choke` / `control_change` at `sample_offset` within each `process` block).

## 3. Continuous Control Curves & Global Articulations

- **Observed in CY7a**: ABI v1 parameters are static per Voice Graph node.
- **Impact**: Continuous Hi-Hat pedal opening (`gap_mm`), pedal-chick transitions, hand chokes, mallet swells, and bow/brush pressure/speed cannot be driven dynamically.
- **General requirement**: Support sample-offset control/parameter events or block-rate automation streams inside `process`.

## 4. Audio Input Routing (Effect / Sidechain Resonator Mode)

- **Observed in CY7a**: Manifest v1 allows declaring Effect ports (`1 in / 1 out`), but the CLI Host executes Source plugins only (`effect_execution: false`).
- **General requirement**: Enable Effect/Resonator plugin execution so modal/physical instruments can be excited by arbitrary audio signals (e.g. snare, vocal, synth sidechain).

## 5. Latency & Tail Reporting

- **Observed in CY7a**: ABI v1 has no explicit latency or natural-tail query; Projects must manually specify `envelope_release_frames`.
- **General requirement**: Optional `functone_latency_frames()` and `functone_tail_frames()` exports so the Host compensates causal FIR group delays (`12` samples for oversampled SAV / Hi-Hat) and avoids truncating natural decays.

## 6. Read-Only Shared Asset Delivery

- **Observed in CY7a**: Every Note embeds and parses `CMYM` / `CMYN` assets inside `plugin.wasm`.
- **General requirement**: Optional immutable Host-supplied asset blobs (SHA-256 pinned in Manifest/Project) shared read-only across instances to reduce `.wasm` binary size and avoid duplicate parsing.

## 7. Multi-Channel (Stereo) Output

- **Observed in CY7a**: Host currently enforces `channel_count == 1`.
- **General requirement**: Allow optional stereo (`channel_count == 2`) planar output for spatially radiated instruments and drum overheads.
