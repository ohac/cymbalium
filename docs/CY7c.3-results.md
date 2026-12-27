# CY7c.3 — Persistent Cymbalium instruments

Completed 2026-12-27 against Cymbalium main `ad505ae` and Functone main
`f1b7ce8f5259845efbf1686ce32763989dfd99e6`. No changes to the Host,
Cymbalium Core, ABI v1 adapter, presets or mode files.

## Reproduce

Use Rust with the wasm32-unknown-unknown target, LLD, Python 3, Node.js and
the plugin-wasmtime release CLI from the above Functone revision. The build
uses Cargo frozen mode. The MIT portable API, SDK and golden vectors are
pinned in [vendor/functone](../vendor/functone/README.md). No registry
download or external asset directory is needed.

```sh
export FUNCTONE="$HOME/work/functone/target/release/functone"
cargo test --workspace --frozen
cargo test --frozen -p cymbalium-functone-v2 -- --nocapture
python3 tools/smoke_functone_v2.py
python3 tools/measure_functone_v2.py  # optional, requires NumPy
```

For a single project, run from the repository root.

```sh
python3 tools/build_functone_v2.py
cd outputs/cy7c3
export FUNCTONE_PLUGIN_DIR="$PWD/store"
"$FUNCTONE" project validate ride.json --plugin-bundle org.cymbalium.stateful=bundle --json
"$FUNCTONE" project render ride.json --plugin-bundle org.cymbalium.stateful=bundle \
  --plugin-fuel-per-call 100000000 -o ride.wav --json
```

Use `plate.json` and `plate.wav` for Plate 128. The builder replaces
`@MODULE_SHA256@` in both Project v2 templates with the actual build digest.
Each Project explicitly connects a producer to one instrument and selects
its mono output. Bundle resolution stays outside the Project. The generated
Bundle, Projects and WAVs live under ignored `outputs/cy7c3/`.

## Instrument contract

- `org.cymbalium.stateful` version `0.1.0`, ABI and Manifest 2. Static
  `preset` selects `cy1_plate_128` (default) or `cy4_natural_ride`.
  `stochastic_amount` is an f64 in [0,1], default zero. The Guest checks
  the preset allowlist during Create. Standard bidirectional Hertz contact
  uses the CY7a f32 configuration, radius 0.62, angle 0 and hardness 0.65.
- Create validates the wire record, sample rate (8,000–384,000 Hz), mono
  layout and static values. All u64 seeds are valid. With stochastic synthesis
  enabled the three stream seeds use wrapping offsets 101, 202 and 303.
  Create loads the embedded bank once, with no scheduled hit.
- Each Store owns one live handle. Process requires a contiguous clock and
  strictly increasing (offset, sequence) pairs. Rendering stops before each
  event sample. The instrument registers Note On IDs, releases IDs on Note
  Off or All Notes Off and keeps ringing. Strike accepts ID zero or an active
  ID and intensity [0,1]. Articulation payloads must be zero. Class-zero
  Choke damps the bank until reset. Pitch does not retune the modes.
- Every Strike reaches the existing engine in sequence. It models one active
  stick contact. A later strike replaces that contact while preserving the
  vibrating modes. At the same sample the last nonzero hit takes contact
  before the sample advances. Reversing the order changes the PCM. Concurrent
  independent stick contacts would require a different physical model.
- Reset restores a pristine engine copy, including the choke latch, event
  counter and seeded streams. The export restarts at zero. An in-block Reset
  retains the Host timeline. Destroy drops both engines and invalidates the
  handle. A poisoned Store can be discarded without another Guest call.
- The Guest exports no query, pedal, stereo or audio input capability. It
  uses safe slices over at most 16 live uploads of at most 512 KiB each.
  Record and audio buffers must use distinct complete allocations as in
  the production Host. Parameter subspans use checked allocation-relative
  reads. The only unsafe-code lint exception covers the FFI module's export
  attributes. There are no raw memory dereferences or unsafe blocks.

## Validation and resource measurements

Rust 1.99.1, SIMD128 release, x86_64 Linux. The 2,975,074-byte Core WASM
had zero imports (Node module inspection) and a 64 MiB linked memory limit.
The production Host checked Manifest v2 (1,063 bytes), module hash, version
and typed exports during validation and execution. Module SHA-256 was
`87991a37269434e6e0444481a358e2269c9ed4aa1819a176ce959548ca8c3ce5`.

All 65 workspace tests passed, including upstream golden vectors, event,
buffer and alias checks, Guest lifecycle and invalid requests. Both presets
produced identical native planar Q4.28 PCM at 1, 64, 512, 2048 and 4096
frames per block with stochastic amount 0.3. Tests cover boundary strikes,
same-frame ordering, Reset at 4096 and 6143, seeded replay and silent Note On.

Both 48 kHz, 96,000-frame examples passed production Project validation
without DSP and full rendering. Repeat, node, stem and 512-frame renders
matched the 4096-frame WAV byte for byte (188 versus 24 Process calls).
Exact Range [60001,85000) matched the full PCM24 slice, including Plate
history through choke and reset. Adding a second silent Instrument to the
same mix preserved the WAV. Its individual output was silent.

| Preset | Create Fuel | Process total | Destroy | Total |
|---|---:|---:|---:|---:|
| Plate 128 | 1,888,094 | 298,469,757 | 25,971 | 300,433,330 |
| Natural Ride 512 | 12,243,306 | 1,223,944,913 | 29,635 | 1,236,267,402 |

Ride exhausted 10M at Create and 60M at Process frame zero. 80M succeeded.
The smoke uses 100M per call for both examples. Enabling stochastic amount
0.3 on Ride exhausted 100M and succeeded at 300M. These figures depend on
the build and event density. The Host retains its 1B per-call ceiling,
1T per-Instrument and 10T per-Project cumulative defaults. Reducing either
cumulative budget to 150M stopped Ride at frame 8192. Failed Fuel and both
Project/Manifest digest mismatch probes preserved a protected output.
The 32 MiB module, 64 KiB Manifest, 64 MiB per Store, 256 MiB aggregate,
4096 frames and 1024 events per block limits remain in force.

| WAV | SHA-256 |
|---|---|
| Plate | `81425a65c5e322d4f8132635851899c9404d3334418fe490f63d95f35d501ad1` |
| Ride | `8ec4d2cd1b29bc4faaced623713329abd3e82a90ee059c750885041a975f2469` |

## Shared-state comparison

The native test `independent_voices_vs_persistent_contact` sums two actual
ABI v1 PluginState Q4.28 voices at frames 0 and 4096 (intensities 0.8 and
0.5, seed 42, 48 kHz, stochastic amount zero). The persistent version also
receives Note Off at 64 and All Notes Off at 512. Its first 4096 frames
match the first voice exactly. After the second hit it differs from both
the second voice alone and the independent sum. The residual below is
shared minus independent sum, in full-scale units over [4096,12000).
No extra nonlinearity or output processing was added.

| Bank | Residual RMS | Residual peak |
|---|---:|---:|
| Plate | 0.000331617 | 0.001210261 |
| Ride | 0.012616177 | 0.043496750 |

## Mono measurements and listening

Full WAV peak and RMS are in dBFS. Centroid uses magnitude-weighted FFT
bins summed over 2048-sample Hann windows with 512-sample hops. The last
five columns give RMS for 100 ms windows starting at the indicated frame.

| Bank | Peak | RMS | Centroid Hz | 0 | 32768 | 51200 | 57344 | 91200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plate | -32.44 | -48.53 | 2794.0 | -44.10 | -52.64 | silent | -46.54 | -55.28 |
| Ride | -15.39 | -31.72 | 4091.6 | -29.42 | -29.22 | -31.97 | -33.39 | -41.10 |

Plate reaches PCM24 silence after Choke and sounds again after Reset and
Strike at 57344. Ride decays through All Notes Off. Subjective listening
for CY7c.3 is pending. CY7a listening scores apply only to the original set.

## ABI v1 regression

The existing SIMD128 Bundles passed with the unmodified Host. At 48 kHz,
48,000 frames, 440 Hz, velocity 0.8 and seed 42, all five single-hit WAVs
matched the saved CY7a files by SHA-256 (Plate 128, Classic and Natural Ride,
Crash 16 Thin and Crash 18 Medium).

The tracked P08 Project rendered at default Fuel to 66,001 frames, matching
both pre-existing Functone regression WAVs and the frame count in Functone's
PLUGIN_RESOURCE_POLICY_COMPLETION.md. Its SHA-256 was
`1f672d7edbf342a0358cb7bc133c6eb9871983a218752a769acb350e3a1bb195`.
The historical CY7a listening copy has 96,000 frames and a different digest
(`52914769…`). Its exact generation conditions could not be reproduced.
The saved Bundle was left untouched. Rebuilding v1 Plate from both the
pre-change main archive and this workspace yielded identical WASM
(`8b4fdf2c…`), which differs from the saved Bundle (`34847bb3…`).
A temporary P08 copy bound to the rebuilt hash rendered the same 66,001-frame
WAV byte for byte. No regression baseline was rewritten.

Continuous pedal (CY7c.4) and audio input (CY7c.5) remain deferred.
