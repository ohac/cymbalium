# Cymbalium

**Cymbalium — Physical and Stochastic Cymbal Synthesizer**

Cymbalium is a standalone Rust DSP engine and CLI for physical- and stochastic-modeling cymbal synthesis, engineered from the research foundation of the sibling `cymbal-lab` Python repository (`ohac/cymbal-lab`).

- **Zero external crate dependencies** in `cymbalium-core` and `cymbalium-cli` (`std` only)
- **Zero `unsafe` code** (`unsafe_code = "forbid"` workspace-wide)
- **Functone-agnostic core**: `cymbalium-core` has no dependency on DAW-specific types, ABI, or Q4.28 audio encoding (future `cymbalium-functone` will live as an independent adapter crate in CY7)
- **Offline precomputation / lightweight runtime split**: FEM eigenmodes, acoustic radiation, damping, and virtual hammering are precomputed offline in `cymbal-lab` and exported to the versioned `CMYM` v1 binary+JSON format.

## Roadmap

- **CY6a (Complete)**: Rust Workspace, NixOS `flake.nix`, `CMYM` v1 mode format & exporter, `f64` scalar linear ZOH modal resonator, unidirectional strike excitation, minimal CLI, exact Python numerical comparison, licensing & provenance audit
- **CY6b (Complete)**: Bidirectional Hertz + Lankarani–Nikravesh stick contact, `SplitMix64` / `Xoshiro256++` PRNG contract, Stochastic DSP A–E + Independent OU Modal Drift + Givens energy-canonical option, separated Preset × Quality (`light` / `minimal-hertz` / `standard`), 9 Ride/Crash/Plate presets (16 mode banks), hardened input validation, Python vs Rust verification & benchmarks ([docs/CY6b-results.md](docs/CY6b-results.md))
- **CY6c (Next)**: Dual-Shell Hi-Hat + improved Pedal Chick, Brush / Mallet exciters, Rivet / Chain Sizzle, External Audio Excitation, optional Full nonlinear SAV
- **CY6d**: `f32` / SIMD optimization, Native & `wasm32` targets, benchmarks, final numerical contract verification
- **CY7**: Functone WASM Plugin adapter crate

## Repository Layout

```text
cymbalium/
  Cargo.toml                # Rust workspace (cymbalium-core, cymbalium-cli)
  flake.nix                 # NixOS devShell & package build (load-limited defaults)
  LICENSE                   # MIT License (see docs/licensing-and-provenance.md for asset review)
  crates/
    cymbalium-core/         # Core DSP engine (zero deps, zero unsafe)
    cymbalium-cli/          # CLI: info, validate, render-hit, render-events
  assets/modes/             # Versioned CMYM v1 mode banks (active + *_base for Minimal-Hertz)
  presets/                  # 9 user-facing presets (Ride, Crash, CY1 32/128 Plate)
  examples/                 # Sample JSON strike event sequences & stochastic configs
  tools/                    # Python export & Python-vs-Rust verification/benchmark scripts
  benchmarks/               # Benchmark notes & future CY6d micro-benchmarks
  docs/
    mode-format.md          # CMYM v1 binary + manifest specification
    numerical-contract.md   # f64 reference equations, sample-rate & determinism contract
    licensing-and-provenance.md  # License audit & pre-publication checklist
    CY6a-results.md         # CY6a numerical verification & performance report
    CY6b-results.md         # CY6b Hertz contact, stochastic DSP, & benchmark report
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

# Inspect & validate a preset (including quality & stochastic configuration)
./target/release/cymbalium info presets/cy4_natural_ride.json --quality standard --stochastic medium
./target/release/cymbalium validate presets/cy4_natural_ride.json

# Render a Ride Jazz Swing pattern with Bidirectional Hertz + Medium Stochastic
./target/release/cymbalium render-events \
  --mode presets/cy4_natural_ride.json \
  --events examples/jazz_swing_ride.json \
  --quality standard --stochastic medium --adapt-zones \
  --out outputs/wav/ride_swing.wav --normalize -1.0

# Render a 16" Thin Crash hard edge hit with Crash Stochastic wash/shimmer
./target/release/cymbalium render-events \
  --mode presets/cy5_crash_16_thin.json \
  --events examples/crash_hard_edge.json \
  --quality standard --stochastic crash-thin --adapt-zones \
  --out outputs/wav/crash16_hard.wav --normalize -1.0
```
