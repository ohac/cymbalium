# CY7a Results — Functone ABI v1 Cymbalium Plugin

- **Baseline commits**: `cymbalium` `a248780` | `cymbal-lab` `3da3d9b` | `functone` `4a0ae49` (read-only; zero changes to Functone)
- **Adapter crate**: `crates/cymbalium-functone` (zero external crate dependencies; `abi.rs` and `assets.rs` strictly `#![forbid(unsafe_code)]`; minimal FFI-only `unsafe` confined to the 7 ABI v1 `extern "C"` exports and bounded guest heap allocator in `src/lib.rs`).
- **Core / CLI posture**: `cymbalium-core` and `cymbalium-cli` remain zero external deps and `unsafe_code = "forbid"`.

---

## 1. Confirmed Functone ABI v1 & Host Constraints (`4a0ae49`)

- Core WebAssembly (`wasm32-unknown-unknown`), **zero imports**, zero WASI/FS/network/clock/entropy.
- Packed little-endian records: `CreateRequestV1` (68 B), `ProcessRequestV1` (100 B), `DestroyRequestV1` (16 B), `ParameterEntryV1` (24 B, max 64 entries, string ≤ 4096 B).
- **Audio**: Mono (`channel_count == 1`), planar signed **Q4.28 `i32`**, `round_ties_even`, saturated to `i32::MIN..=i32::MAX`, non-finite rejected.
- **Host limits**: module ≤ 32 MiB, manifest ≤ 64 KiB, linear memory ≤ 64 MiB, 1 table (≤ 10,000 elements), 1 active instance per Host, `HOST_PROCESS_BLOCK_FRAMES = 2048` (ABI max `4096`), **`DEFAULT_FUEL_PER_CALL = 10,000,000`**.
- **CLI Fuel discovery**: `functone plugin test` supports `--fuel N`, whereas `functone render` / `project render` currently hardcodes `DEFAULT_FUEL_PER_CALL = 10,000,000` with no `--fuel` override flag (`crates/functone-cli/src/plugin.rs:294`).
- **Cache/reproducibility**: All plugins are treated as Impure by Functone Host and excluded from Persistent Sequence Renderer Cache.

---

## 2. Embedded Bundle Strategy: Unified vs Per-Instrument Split

Assets are embedded at compile time via `include_bytes!` / `include_str!` (zero FS I/O, zero FEM at runtime). Because Functone Host verifies the outer `plugin.wasm` SHA-256 before compiling, `cymbalium-functone` uses `from_memory_embedded` (retains all header/magic/version/length/dimension/finiteness/bounds checks while skipping the redundant inner software SHA-256 pass over 2.25 MB per Note!).

| Plugin ID | Variant | Preset Feature | WASM Bytes | Min Fuel (`plugin test`, 1s @ 48 kHz) | Default `10M` Fuel (Project `render`) |
|---|---|---|---:|---:|---|
| `org.cymbalium.cymbal` | Scalar / SIMD128 | `preset-all` (all 8) | `14.89 MB` | — | (Unified comparison bundle) |
| `org.cymbalium.plate-32` | Scalar / SIMD128 | `cy1_plate_32` | `604 KB` / **`603 KB`** | **`10M`** / **`10M`** | **PASS** |
| `org.cymbalium.plate-128` | Scalar / SIMD128 | `cy1_plate_128` | `806 KB` / **`805 KB`** | `20M` / **`10M`** | **PASS (SIMD128!)** |
| `org.cymbalium.ride-classic` | Scalar / SIMD128 | `cy3_classic_ride` | `3.16 MB` / `3.16 MB` | `—` / **`60M`** | Exceeds fixed `10M` |
| `org.cymbalium.ride-natural` | Scalar / SIMD128 | `cy4_natural_ride` | `3.16 MB` / `3.16 MB` | `100M` / **`60M`** | Exceeds fixed `10M` |
| `org.cymbalium.ride-bright` | Scalar / SIMD128 | `cy5_bright_ride` | `2.78 MB` / `2.78 MB` | `—` / `~60M` | Exceeds fixed `10M` |
| `org.cymbalium.crash-16-thin` | Scalar / SIMD128 | `cy5_crash_16_thin` | `3.16 MB` / `3.16 MB` | `—` / **`60M`** | Exceeds fixed `10M` |
| `org.cymbalium.crash-18-medium` | Scalar / SIMD128 | `cy5_crash_18_medium` | `3.16 MB` / `3.16 MB` | `—` / **`60M`** | Exceeds fixed `10M` |
| `org.cymbalium.hihat-14` | Scalar / SIMD128 | `cy5_hihat_14_pair` | `1.75 MB` / `1.75 MB` | `>400M` / `>400M` | Exceeds `400M` (2×256 dual-shell, 2× ov) |

**Key takeaway**: Per-instrument split bundles are **4.7× smaller** (`~3.0 MB` vs `14.2 MB`), and **SIMD128 cuts Wasmtime Fuel consumption roughly in half** (`plate-128`: `20M → 10M` PASS; `ride-natural`: `100M → 60M`).

---

## 3. Native `f32` vs Real Functone Wasmtime Host (SIMD128, Q4.28)

Verified at 48 kHz, 48,000 frames (1.0 s), `velocity = 0.8`, `seed = 42`, `backend = f32`, `quality = standard`:

| Instrument | SNR vs Native `f32` | `ΔRMS` | `ΔCentroid` | Native Wall | Functone Host Wall | Fuel Cap |
|---|---:|---:|---:|---:|---:|---:|
| `org.cymbalium.plate-128` | **`107.94 dB`** | `+0.00000 dB` | `+0.010 Hz` | `0.006 s` | `1.082 s` | `10,000,000` (default) |
| `org.cymbalium.ride-natural` | **`121.53 dB`** | `+0.00000 dB` | `+0.000 Hz` | `0.027 s` | `1.175 s` | `60,000,000` |
| `org.cymbalium.ride-classic` | **`116.22 dB`** | `+0.00000 dB` | `-0.000 Hz` | `0.027 s` | `1.103 s` | `60,000,000` |
| `org.cymbalium.crash-16-thin` | **`121.11 dB`** | `+0.00000 dB` | `+0.000 Hz` | `0.026 s` | `1.120 s` | `60,000,000` |
| `org.cymbalium.crash-18-medium` | **`121.46 dB`** | `+0.00000 dB` | `+0.000 Hz` | `0.027 s` | `1.107 s` | `60,000,000` |

Note: Functone Host wall time (`~1.1 s`) is dominated by Wasmtime Cranelift compiling the WASM module per invocation.

---

## 4. Isolated Functone CLI Integration Verification

Verified using a temporary `FUNCTONE_PLUGIN_DIR` (user Plugin Store untouched):
- `plugin inspect` (`wasm_compatible: true`, `imports: false`, `wasi: false`) — **PASS**
- `plugin install` / `list` / `info` / `verify` / `path` (all 8 per-instrument bundles) — **PASS**
- `project validate` (`plate-128`, `ride-natural`) — **PASS**
- `render` (`P08`, `plate-128` SIMD128 @ default `10M` Fuel) — **PASS** (`288,044` bytes)
- Re-render determinism (`SHA-256` identical) — **PASS**
- Node Output (`--graph main --node cymbal --port audio`) — **PASS** (`288,044` bytes)
- Stem Render (`stems render`, `cymbal.wav` + `manifest.json`) — **PASS**
- Exact Range (`--range 0s:1s`) — **PASS** (`144,044` bytes)
- Invalid parameter rejection (`strike_position = 9.9`) — **PASS (`rc=2`)**
- Module SHA-256 mismatch rejection (`0000...`) — **PASS (`rc=2`)**

---

## 5. Parameter Contract & Note-Level Limitations

- **Exposed parameters**: `preset`, `backend`, `quality`, `strike_position`, `strike_angle`, `stick_hardness`, `exciter`, `stochastic_amount`, `modal_drift`, `shimmer`, `sizzle_type`, `sizzle_amount`, `seed`, `gain`, and `hihat_state` (Hi-Hat/unified bundles only).
- **Pitch**: `context.frequency_hz` is **intentionally ignored** (physical cymbal eigenfrequencies are NOT retuned to MIDI pitch).
- **Velocity**: `context.velocity` maps directly to strike velocity `[0, 1]`.
- **Gate / Release / Tail**: Single-hit cymbals ring freely after onset; Project `envelope_release_frames` bounds the rendered tail.
- **Note-level ABI v1 limitations (deferred to CY7b)**:
  - No shared ringing state across Notes (each Note spawns a fresh instance).
  - Hertz contact cannot interact with prior Note vibrations.
  - No cross-Note hand choke or continuous Hi-Hat pedal trajectory (`closed` / `half_open` / `open` static single hits only).
  - No external audio excitation input.
  - No cross-Note nonlinear mode coupling.

---

## 6. Trial Projects (`examples/functone/`) & Rendered WAVs (`outputs/wav/cy7a/`)

- `P01_classic_ride_single.json` — CY3 Classic Ride single hit (`FT_ride_classic_std.wav`)
- `P02_natural_ride_dynamics.json` — CY4 Natural Ride soft/med/hard (`FT_ride_natural_std.wav`)
- `P03_bright_ride_jazz_swing.json` — CY5 Bright Ride Jazz Swing
- `P04_natural_ride_stochastic_swing.json` — CY4 Natural Ride + Stochastic Jazz Swing
- `P05_crash_16_18.json` — CY5 16" Thin Crash (`FT_crash_16_thin_std.wav`, `FT_crash_18_med_std.wav`)
- `P06_hihat_static_closed.json` — 14" Hi-Hat static `closed` state (documents `>400M` Fuel limit)
- `P07_sizzle_ride.json` — CY4 Rivet Sizzle Ride
- `P08_plate128_functone_default_fuel.json` — 128-mode Plate rendered end-to-end inside unmodified Functone default `10M` Fuel (`P08_plate128_functone_project.wav`, `FT_plate_128_std.wav`)

---

## 7. Completion Status & User Listening Record

- **Status**: **Complete** (within existing Functone Plugin ABI v1 scope).
- **Listening evaluation** (recorded verbatim in [CY7a-listening-notes.md](CY7a-listening-notes.md)): **良い 6 / 普通 0 / 不自然 0** (`P08`, `FT_ride_natural_std`, `FT_ride_classic_std`, `FT_crash_16_thin_std`, `FT_crash_18_med_std`, `FT_plate_128_std` all rated **良い**). Audio quality passed; no further timbre tuning needed.
- **Remaining open items (maintained; Fuel / Resource Policy handled separately in Functone)**:
  1. Project Render default Fuel limit (`10,000,000`) restricting 512-mode Ride/Crash in unmodified Project `render`.
  2. Dual-Shell Hi-Hat Fuel consumption (`>400M`).
  3. Shared ringing state across Notes.
  4. Continuous Hi-Hat pedal control and cross-Note hand choke.
  5. External Audio Excitation.
  6. Mode Bank sharing and per-Note initialization / compilation cost.
