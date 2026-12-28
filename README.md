# Cymbalium

**Cymbalium — Physical and Stochastic Cymbal Synthesizer**

Cymbalium is a standalone Rust DSP engine and CLI for physical- and stochastic-modeling cymbal synthesis, engineered from the research foundation of the sibling `cymbal-lab` Python repository (`ohac/cymbal-lab`).

- **Zero external crate dependencies** in `cymbalium-core` and `cymbalium-cli` (`std` only)
- **Zero `unsafe` code** (`unsafe_code = "forbid"` workspace-wide)
- **Functone-agnostic core**: `cymbalium-core` has no dependency on DAW-specific types, ABI, Q4.28 audio encoding, or file I/O (the Functone adapters live in separate crates)
- **Offline precomputation / lightweight runtime split**: FEM eigenmodes, acoustic radiation, damping, virtual hammering, and optional von Kármán membrane strain tensors are precomputed offline in `cymbal-lab` and exported to the versioned `CMYM` v1 and `CMYN` v1 binary+JSON formats.

## Roadmap

- **CY6a (Complete)**: Rust Workspace, NixOS `flake.nix`, `CMYM` v1 mode format & exporter, `f64` scalar linear ZOH modal resonator, unidirectional strike excitation, minimal CLI, exact Python numerical comparison, licensing & provenance audit ([docs/CY6a-results.md](docs/CY6a-results.md))
- **CY6b (Complete — 10/10 user listening)**: Bidirectional Hertz + Lankarani–Nikravesh stick contact, `SplitMix64` / `Xoshiro256++` PRNG contract, Stochastic DSP A–E + Independent OU Modal Drift + Givens energy-canonical option, separated Preset × Quality (`light` / `minimal-hertz` / `standard`), 9 Ride/Crash/Plate presets (16 mode banks), hardened input validation ([docs/CY6b-results.md](docs/CY6b-results.md), [docs/CY6b-listening-notes.md](docs/CY6b-listening-notes.md))
- **CY6c (Complete — 14 良い / 0 普通 / 0 不自然 / 7 未評価)**: Dual-Shell 14" Hi-Hat + improved CY5.5 Pedal Chick (with CY5 legacy compatibility) + Open Shimmer + Choke, Mallet (`Hertz` & `SmoothPulse`, Roll/Swell), Brush (`Tap`/`Slap`/`Sweep`/`Scrape`/`Swirl`, `ride_v2`/`ride_v1`/`hihat`), Rivet & Chain Sizzle (`Noise`/`Stochastic`/`Hybrid`), pure sample-buffer External Audio Excitation (+ CLI WAV input & Resonator Effect), optional Full Nonlinear SAV (`CMYN` v1) ([docs/CY6c-results.md](docs/CY6c-results.md), [docs/CY6c-listening-notes.md](docs/CY6c-listening-notes.md))
- **CY6d (Complete — audio quality passed)**: Safe Rust auto-vectorized `f64` & hybrid `f32` backends (`--backend f64-ref | f64 | f32`), in-memory portable DSP Core (`from_memory`, `render_block_f32`, `schedule_strike_at_offset`, `trigger_choke_at_offset`, latency/tail/memory queries), verified `wasm32-unknown-unknown` Scalar & SIMD128 Node.js execution (`~441 KB`, Full SAV real-time `0.775x` RTF in WASM!), `list-presets` & verified self-contained Nix packaging. Listening (`D01/D04/D06/D11/D12`): 4 indistinguishable / 1 slight difference (practically fine); `D02/D03/D05/D07/D08/D09/D10` 未評価. ([docs/CY6d-results.md](docs/CY6d-results.md), [docs/CY6d-listening-notes.md](docs/CY6d-listening-notes.md), [docs/CY7-functone-handoff.md](docs/CY7-functone-handoff.md))
- **CY7a (Complete — 6/6 良い)**: Standalone `cymbalium-functone` Functone ABI v1 adapter crate (zero external deps, minimal FFI-only `unsafe`, compile-time embedded assets, Q4.28 rounding), verified on the real unmodified Functone Wasmtime Host (`108–121.5 dB` SNR vs Native `f32`, `plate-32` & `plate-128` SIMD128 pass default `10M` Fuel end-to-end; 512-mode Ride/Crash pass `plugin test --fuel 60000000`). Listening: **6 良い / 0 普通 / 0 不自然**. See [docs/CY7a-results.md](docs/CY7a-results.md), [docs/CY7a-listening-notes.md](docs/CY7a-listening-notes.md), and [docs/CY7b-abi-requirements.md](docs/CY7b-abi-requirements.md).
- **CY7b through CY7c.2b** — [ABI requirements](docs/CY7b-abi-requirements.md) and Functone's resource policy, persistent Instrument Host and Project v2 event graph.
- **CY7c.3 (Complete)** — [Stateful ABI v2 adapter](docs/CY7c.3-results.md) for Plate 128 and Natural Ride 512. Multiple strikes share one vibrating mode bank. ABI v1 remains available.
- **CY7c.4a / 4b (Complete)** — Functone Project v2 Pedal delivery and [Cymbalium Dual-Shell Hi-Hat](docs/CY7c.4b-results.md). Step, interrupted ramps, pedal chick, repeated strikes, hand choke and reset. Listening pending.
- **CY7c.5 (Complete)** — ABI v2 mono Audio Input, Project v2 Instrument →
  Resonator graph, and Plate 128 external physical excitation are integrated.
  Full / Repeat / Exact Range / Node / Stem and 512 / 4096 frame comparisons,
  direct Host PCM24 comparison, CY7c.3 / 4b and ABI v1 regressions passed.
  Stereo, fan-in, external WAV input, and Project Event routing to `plugin_audio`
  remain deferred. See the [CY7c.5 final integration record](docs/CY7c.5-final-results.md).

## Continuous Hi-Hat (CY7c.4b)

Use a plugin-enabled Functone CLI with Project v2 Pedal support (commit
`0fee062`). The dedicated Hi-Hat Bundle declares Pedal. Plate and Ride
continue to use the CY7c.3 Bundle.

```bash
export FUNCTONE="$HOME/work/functone/target/release/functone"
python3 tools/smoke_hihat_v2.py
```

The smoke builds offline and writes the [bound example projects](examples/functone-v2/hihat),
Bundle, reports and 48 kHz mono listening files under `outputs/cy7c4b/`.
Start with `hihat.wav` for the full articulation sequence or `chick.wav` for
pedal alone. See [measurements and reproduction](docs/CY7c.4b-results.md).

## External Modal Excitation (CY7c.5c)

The Plate 128 Resonator Bundle accepts one Mono Q4.28 input. Each input sample
is projected through the existing spatial response and mode excitation gains;
the source is not added to the output. The production Host test uses a
deterministic synthetic input fixture and does not depend on audio files.

```bash
python3 tools/build_functone_v2.py --external-input
bash tools/test_cy7c5c_host.sh
python3 tools/measure_cy7c5c.py outputs/cy7c5c/plate-external-input.wav
```

The Host smoke uses the local Functone checkout named by `FUNCTONE` (default
`/home/ohashi/work/functone`) and writes generated WASM, WAV and raw PCM under
ignored `outputs/cy7c5c/`. Project JSON rendering is not part of this step.
See the [CY7c.5c completion record](docs/CY7c.5c-results.md) for physical
units, Q4.28 hashes, block invariance, Resource/Fuel readings and handoff.

For the final Project v2 integration, build the plugin-enabled Functone CLI
from the CY7c.5b source, build both Cymbalium Bundles, then run:

```bash
FUNCTONE=/path/to/plugin-enabled/functone python3 tools/test_cy7c5_project.py
```

This checks the tracked `resonator-only`, `dry-plus-resonator`, and `fanout`
Projects and writes measurements and render artifacts under the ignored
`outputs/cy7c5-project/` directory.

## Stateful Functone Instrument (CY7c.3)

With Rust, the wasm32-unknown-unknown standard library, LLD, Python 3, Node.js and
a Functone CLI built with `plugin-wasmtime` on PATH, run

```bash
python3 tools/smoke_functone_v2.py
```

This builds the Bundle offline, fills the two [Project templates](examples/functone-v2)
with the module hash, and verifies both renders under `outputs/cy7c3/`.
Set `FUNCTONE` to select another CLI executable. See the [completion record](docs/CY7c.3-results.md)
for individual render commands and measured Fuel budgets.

## Functone Plugin (CY7a) — Build, Bundle, Install & Use (NixOS)

```bash
# 1. Build Scalar & SIMD128 WASM plugin bundles (per-instrument split bundles recommended)
python3 tools/build_functone_bundles.py --only org.cymbalium.plate-128,org.cymbalium.ride-natural --both --include-sav

# 2. Install into an isolated (or default) Functone Plugin Store
export FUNCTONE_PLUGIN_DIR=/tmp/functone-plugins   # omit to use default XDG store
functone plugin install outputs/functone-bundles/simd128/org.cymbalium.plate-128
functone plugin list
functone plugin verify org.cymbalium.plate-128 --json

# 3. Smoke test inside Functone Wasmtime Host
functone plugin test outputs/functone-bundles/simd128/org.cymbalium.plate-128 \
  --sample-rate 48000 --frames 48000 --frequency 440 --velocity 0.8 --seed 42 -o plate128.wav
# 512-mode Ride/Crash require --fuel 60000000 (SIMD128):
functone plugin test outputs/functone-bundles/simd128/org.cymbalium.ride-natural \
  --sample-rate 48000 --frames 48000 --frequency 440 --velocity 0.8 --seed 42 --fuel 60000000 -o ride.wav

# 4. Render a Functone Project (P08 runs within unmodified default 10M Fuel)
functone validate examples/functone/P08_plate128_functone_default_fuel.json
functone render examples/functone/P08_plate128_functone_default_fuel.json -o p08.wav
```

## Repository Layout

```text
cymbalium/
  Cargo.toml                # Rust workspace (cymbalium-core, cymbalium-cli)
  flake.nix                 # NixOS devShell & package build (load-limited defaults)
  LICENSE                   # MIT License (see docs/licensing-and-provenance.md for asset review)
  crates/
    cymbalium-core/         # Core DSP engine (zero deps, zero unsafe, zero file I/O in DSP)
    cymbalium-cli/          # CLI: info, validate, render-hit, render-events, prng-vectors (+ WAV reader)
  assets/
    modes/                  # Versioned CMYM v1 mode banks (Ride, Crash, Plate, Hi-Hat Top/Bottom)
    nonlinear/              # Versioned CMYN v1 SAV coupling banks (48 coupled modes, rank-20 SVD)
  presets/                  # 10 user-facing presets (Ride, Crash, 14" Hi-Hat Pair, CY1 32/128 Plate)
  examples/                 # Sample JSON sequences (Ride, Crash, Hi-Hat, Mallet, Brush, External)
  tools/                    # Python export & Python-vs-Rust verification/benchmark scripts
  benchmarks/               # Benchmark notes & future CY6d micro-benchmarks
  docs/
    mode-format.md          # CMYM v1 binary + manifest specification
    numerical-contract.md   # f64 reference equations, sample-rate & determinism contract
    licensing-and-provenance.md  # License audit & pre-publication checklist
    CY6a-results.md         # CY6a numerical verification & performance report
    CY6b-results.md         # CY6b Hertz contact, stochastic DSP, & benchmark report
    CY6b-listening-notes.md # CY6b user listening record (10/10 良い)
    CY6c-results.md         # CY6c Hi-Hat, Exciters, Sizzle, External, SAV report & benchmarks
```

## Quick Start (Linux / NixOS)

```bash
# Enter Nix development shell (sets safe CARGO_BUILD_JOBS=2 & single-thread env)
nix develop

# Build, lint, and test
CARGO_BUILD_JOBS=2 nice -n 15 cargo fmt --all -- --check
CARGO_BUILD_JOBS=2 nice -n 15 cargo clippy --workspace --all-targets -- -D warnings
CARGO_BUILD_JOBS=2 nice -n 15 cargo test --workspace
CARGO_BUILD_JOBS=2 nice -n 15 cargo build --release

# Inspect & validate presets (Single-Shell or Dual-Shell Hi-Hat)
./target/release/cymbalium info presets/cy4_natural_ride.json --quality standard --stochastic medium
./target/release/cymbalium info presets/cy5_hihat_14_pair.json
./target/release/cymbalium validate presets/cy5_hihat_14_pair.json

# 1. Dual-Shell Hi-Hat 8th/16th Groove with Improved CY5.5 Pedal Chick
./target/release/cymbalium render-events \
  --preset presets/cy5_hihat_14_pair.json \
  --events examples/hihat_groove.json \
  --out outputs/wav/hihat_groove.wav --normalize -1.0

# 2. Rivet Sizzle Ride Jazz Swing
./target/release/cymbalium render-events \
  --preset presets/cy4_natural_ride.json --quality standard \
  --sizzle rivet_medium --events examples/jazz_swing_ride.json --adapt-zones \
  --out outputs/wav/sizzle_ride.wav --normalize -1.0

# 3. Brush Ride Jazz Swing (CY5.5 S08 ride_v2) & 18" Crash Mallet Swell
./target/release/cymbalium render-events \
  --preset presets/cy4_natural_ride.json --quality standard \
  --events examples/brush_jazz_swing.json --out outputs/wav/brush_swing.wav --normalize -1.0
./target/release/cymbalium render-events \
  --preset presets/cy5_crash_18_medium.json --quality standard \
  --events examples/mallet_swell.json --out outputs/wav/mallet_swell.wav --normalize -1.0

# 4. External Audio Excitation & 16" Crash Full Nonlinear SAV
./target/release/cymbalium render-events \
  --preset presets/cy4_natural_ride.json --quality standard \
  --events examples/external_resonator.json --out outputs/wav/external_res.wav --normalize -1.0
./target/release/cymbalium render-events \
  --preset presets/cy5_crash_16_thin.json --quality full \
  --events examples/crash_hard_edge.json --adapt-zones \
  --out outputs/wav/crash16_full_sav.wav --normalize -1.0
```
