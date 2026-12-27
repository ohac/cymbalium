# CY7c.4b — Continuous dual-shell Hi-Hat

Cymbalium baseline `afe93b3986742c83215726919b81c4c065ebdf71` with
unmodified Functone `0fee06251e6a2f089543543ed7a63cba9c45e35d`.
Measured on x86_64 Linux with Rust 1.99.1 for the SIMD128 Guest, Rust 1.85.1
and Wasmtime 31.0.0 for the Host.

## Reproduce

Use the CY7c.3 build tools (Rust, wasm32-unknown-unknown, LLD, Python 3).
The default build still produces the Plate/Ride Guest. The `hihat` feature
builds a separate `org.cymbalium.hihat-stateful` 0.1.0 instrument. Only
this Bundle advertises Pedal. All output stays in ignored directories.

```sh
export FUNCTONE="$HOME/work/functone/target/release/functone"
cargo test --workspace --frozen
cargo test --frozen -p cymbalium-functone-v2 --features hihat
python3 tools/smoke_hihat_v2.py
python3 tools/measure_hihat_v2.py  # requires NumPy
```

The smoke creates a temporary isolated Store and uses explicit Bundle paths.
To build and render just one [Project template](../examples/functone-v2/hihat)
with its module hash filled in, run

```sh
python3 tools/build_functone_v2.py --hihat
cd outputs/cy7c4b
export FUNCTONE_PLUGIN_DIR="$PWD/store"
"$FUNCTONE" project render hihat.json --plugin-bundle org.cymbalium.hihat-stateful=bundle \
  --plugin-fuel-per-call 1000000000 -o hihat.wav --json
```

## State and ordering

The `cy5_hihat_14_pair` preset keeps 256 modes per shell, two internal
steps per audio frame, six unilateral rim contacts and CY5.5 Chick. The
f32 backend, stick radius 0.78, hardness 0.65 and wrapping Chick seed
offset +707 follow v1. Create starts closed at rest. The dedicated Guest
accepts only the embedded preset. Note On registers an ID. Releases leave
the shells vibrating. Strike enters the existing stick queue.

Position maps piecewise linearly through (0, −0.18 mm), (0.5, 0.60 mm) and
(1, 14 mm). At frame F a step takes effect immediately. For N > 0 the
normalized position at F+k is A + (B−A) × k/N. A new event evaluates the
old ramp using integer elapsed frames, then replaces the remaining trajectory.
Each event installs at most three gap points, including the fractional
crossing of 0.5 when necessary. The engine evaluates gap and closing speed
at the oversampled clock. There is no per-sample trajectory rebuild, bank
reload or new excitation layer. The original model generates Chick on a
sufficiently fast closure. Hand Choke independently latches damping.

Events at one frame run in sequence before any physical time advances.
The final gap drives the first internal step. Strike queues contact and
Choke schedules damping, so swapping just those independent operations
can give the same sample. Tests reverse two steps around Strike and Choke,
and move Reset across this group to check the audible ordering. Reset clears
the trajectory, choke, contacts, modes, filters and seeded streams. A Reset
event retains the Host clock. The export returns both clocks to zero.

## Resource results

The initial 4096-frame test exceeded 1B Fuel during contact. The only Core
change bounds the f32 position and velocity slices once before each shell's
loop so LLVM can vectorize the same arithmetic. The pre-change 2048-frame
and optimized 4096-frame renders matched byte for byte on the original
three test timelines. No modes, substeps or contact calculations were removed.

- Module 1,553,523 bytes, Manifest 923 bytes, zero imports. Module SHA-256
  `6024eee53bdf8d31de04f37d3f5335a923b10d407469d8abe2b4c7c78e1b9c96`.
- Reservation 64 MiB per Instance, 128 MiB for the two-node mix, 256 MiB
  aggregate ceiling. Peak Guest linear memory 4,980,736 bytes (76 pages).
  This measures linear memory size, excluding native compiler and Host RSS.
- Cold module compilation 320 ms in the release meter. Full CLI wall time
  1.096 s including startup and WAV output for 3.5 s of audio. Timings are
  single observations. The Project used 42 Process calls and 18 events.
- Production Full Fuel was 14,194,276 Create, 20,783,658,710 Process,
  41,750 Destroy and 20,797,978,711 total including other Guest calls.
  Individual Process calls ranged from 6,019,851 to 873,775,602 (mean
  494.85M). The default 10M fails at Create and preserves an existing WAV.
  The smoke uses 1B per call and the unchanged 1T Instrument and 10T
  Project defaults. Higher event density may require smaller blocks.

### Partition evidence

The 10,241-frame fixture includes boundary hits, opening during a strike,
interrupted closing, a second closure, Chick, releases, simultaneous events,
Choke and Reset at 8192. Native and WASM tests check equality within each
backend. All five WASM partitions produced the same raw Q4.28 LE SHA-256
`27d13cc838978b3fe9fedc276b1a87b081cacdf49de9ed52108067e8ce0c774d`
and the same PCM24 WAV SHA-256
`2403d1618d9951aac65b7b91841663441b71b681a16b2c64cc1ebdce7ee1a4c7`.

| Frames | Calls | Max Process Fuel | Cumulative Process Fuel |
|---:|---:|---:|---:|
| 1 | 10241 | 785,156 | 1,799,278,975 |
| 64 | 161 | 16,505,956 | 1,787,139,747 |
| 512 | 21 | 118,056,735 | 1,786,927,521 |
| 2048 | 6 | 454,782,619 | 1,786,901,730 |
| 4096 | 3 | 879,677,640 | 1,786,897,518 |

The CLI smoke verifies repeat, Node and Stem WAV equality, Exact Range
[97123,153333) inside closure through hand choke, and [3501,10000) across
Reset on the partition fixture. A second empty Producer and Instrument added
silence in the same mix. Its separate Node output was silent. The original
stress timeline had 48 saturated PCM24 frames during rapid closures. The
published fixture uses longer closure ramps. All three final WAVs have zero
saturated frames. Raw equivalence is checked before PCM24 conversion.

### Optional raw meter

[The meter](../tools/hihat_meter.rs) directly runs the same fixed fixtures
in bounded Wasmtime, checks ordered raw sample equality and prints each Full
Process cost. Its three Fuel stages match the CLI reports. Linear memory
cannot shrink, so final linear size gives the peak. For a clean rebuild use
Functone's Rust toolchain and locally cached locked dependencies. From the
Cymbalium root in Bash, with `FT` set to the Functone source tree, run

```bash
meter_dir=$(mktemp -d)
cargo build --frozen --manifest-path "$FT/Cargo.toml" --target-dir "$meter_dir" \
  -p functone-plugin-host --features wasmtime --release
deps="$meter_dir/release/deps"
rustc --edition 2021 -O tools/hihat_meter.rs -o "$meter_dir/meter" -L "dependency=$deps" \
  --extern wasmtime="$(echo "$deps"/libwasmtime-*.rlib)" \
  --extern serde_json="$(echo "$deps"/libserde_json-*.rlib)" \
  --extern functone_plugin_api="$(echo "$deps"/libfunctone_plugin_api-*.rlib)"
(cd outputs/cy7c4b && "$meter_dir/meter" && sha256sum *.q28)
python3 tools/measure_hihat_v2.py
```

## Listening files and measurements

Subjective listening **未実施**. No prior listening score is carried forward.
48 kHz mono PCM24, seed 42. Centroids use summed magnitude spectra of
2048-sample Hann windows at a 512-frame hop. The analysis also checks the
raw samples against the Host's ties-to-even PCM24 encoding when present.

| File | Peak dBFS | RMS dBFS | Centroid Hz |
|---|---:|---:|---:|
| hihat.wav | −5.45 | −25.10 | 6109.8 |
| chick.wav | −6.24 | −27.60 | 9263.7 |
| partition.wav | −3.06 | −16.97 | 7279.7 |

Full WAV SHA-256 `2c2cf3c05ddae4c7cdeba5af16cc4ce792e8ae6ce696fbc48331ded5158fe29f`.
Chick WAV SHA-256 `dcaf3ef53523d11311a132ee42b4bcbc176b9c1c9be4a9e68366b6d6dd095e03`.

In the full performance, equal 0.75 strikes start at 0, 0.5 and 1 s.
These 50 ms RMS windows include any remaining resonance.

| Opening | At strike | +100 ms | +300 ms |
|---|---:|---:|---:|
| Closed | −24.76 | −62.07 | −143.76 |
| Half-open | −18.79 | −20.66 | −30.96 |
| Open | −19.51 | −21.95 | −28.57 |

Hand Choke at 3 s lowered 50 ms RMS from −22.29 dBFS immediately before
to −28.67 at onset, −64.97 at +100 ms and −100.93 at +200 ms.
The isolated Chick uses no Strike. Closure begins at 4800 over 2400 frames.
First nonzero frame 5905, peak 6887. Ten-ms RMS at frames 5760, 6720 and
9120 was −39.99, −16.28 and −28.82 dBFS.

| Closed intensity | Approx. MIDI velocity | Peak dBFS | 250 ms RMS dBFS | Centroid Hz |
|---:|---:|---:|---:|---:|
| 0.25 | 32 | −23.26 | −46.82 | 5216 |
| 0.50 | 64 | −15.72 | −37.03 | 5793 |
| 0.75 | 95 | −11.31 | −31.68 | 6027 |
| 1.00 | 127 | −7.59 | −27.80 | 6292 |

## Regression record

- 65 default workspace tests and five Hi-Hat feature tests passed. The
  adapter passed strict Clippy in both configurations. Native static hits
  match v1 Q4.28 at all three openings. The saved v1 SIMD128 Hi-Hat, rebuilt
  v1 and v2 Closed 0.75 WAVs matched for 12,000 frames (SHA-256
  `00d729320e999cf4c936efbc2ffb53d45a24543d2596be6cae9ebd5db5149202`).
- Existing v1 Bundles inspected successfully. Five CY7a single hits matched
  saved WAVs byte for byte. The historical P08 96,000-frame generation
  conditions remain unresolved as recorded in [CY7c.3](CY7c.3-results.md).
- CY7c.3 partition tests and production smoke passed. Plate and Ride WAV
  hashes retained their `81425a65` and `8ec4d2cd` prefixes with no Pedal
  capability. Rebuilding a module can change its digest. Existing Bundles
  and regression files were preserved.
- Functone CY7c.4a Pedal probe passed from an isolated archive and the AI5f
  canonical WAV and Stem regression passed, including manifest-to-WAV checks.
  Functone sources, ABI v1 adapter, presets and mode assets are unchanged.
  CY7c.5 external audio input remains deferred.
