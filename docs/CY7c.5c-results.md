# CY7c.5c — Cymbalium external audio excitation

## Result and scope

The Plate 128 model now has a separate ABI v2 `resonator` Guest with one Mono
Q4.28 input and one Mono Q4.28 output. It runs through the unmodified Functone
CY7c.5a Production Wasmtime Host API. The existing v1 and CY7c.3 / CY7c.4b
Guest build paths remain separate. Natural Ride and Hi-Hat are not advertised
by this Bundle.

Per the task clarification, no Project JSON graph validation or render was
performed. The integration was exercised directly through
`PluginRuntime::instantiate_audio_v2` and `process_with_input`. Project-level
validation, Full/Repeat/Node/Stem/Exact Range and failure-protected output stay
open for the Project graph milestone.

## CY7c.5c.0 preflight

At the Cymbalium start point, `main` and `origin/main` were both
`cbca5bf69a65ad377b49f6f5e8aaa7835b154eaf` (CY7c.4b); the working tree was
clean. Functone was read at `b9505709ab261f9c9e21ae745f192da274f99299` and was
left read-only.

The existing Core `CymbalEngine::schedule_external_channel` already provides
the required physical path. It computes a spatial response from `(radius,
angle)`, combines that with each mode's excitation gain, and adds the resulting
generalized force to the existing modal integration state. Its Unified and
Full SAV paths do not add the signal to the final output. Stick Strike remains
the existing contact model. Runtime Choke remains a separate damping action.
The adapter uses Plate 128 at Standard quality and the existing `f32` backend.

The Core API schedules whole sample buffers. The adapter schedules each
contiguous Process subrange and renders it immediately. The Core now retires
fully elapsed external-channel buffers when a later channel is scheduled;
future and overlapping offline channels remain present. This keeps streaming
Process use bounded without changing the forcing arithmetic.

## External excitation mapping

For each input frame, the Guest decodes
`x = i32 / 2^28` as a linear sample value and passes it to the existing Core
external channel at the same sample rate. The mapping is:

```text
generalized_force_input = x × 120.0 Core force-scale units
F_mode = generalized_force_input × spatial_mode_response × mode_excitation_gain
```

The `120.0` coefficient is the existing Core `ExternalChannelConfig` default.
The Core names this field `external_force_scale`, but does not publish a
separately calibrated SI force unit for generic audio samples. Results are
therefore reported in the Core's force-scale convention, not claimed as a
calibrated Newton measurement. Q4.28 itself bounds numeric input to
`[-8, 8)`, giving a finite maximum before modal projection; the adapter does
not add a clamp or normalization stage. DC removal and bandpass are disabled so
filter state cannot restart at Process boundaries. A zero sample contributes
zero external force. Excitation ends with the supplied input, while modal
state continues to ring. Existing Strike events can occur in the same shared
state.

Guest output is checked for finite Q4.28 representability before conversion.
An out-of-range result returns Plugin Error instead of silently clipping. The
tested synthetic timeline stays far inside the representable range.

## Guest and Manifest

The build is selected with `python3 tools/build_functone_v2.py --external-input`.
The module is a no-import `wasm32-unknown-unknown` Guest; the source and strict
Manifest template are tracked under the adapter and
[`examples/functone-v2/external-input/manifest-v2.json.in`](../examples/functone-v2/external-input/manifest-v2.json.in).
The generated Bundle is under ignored `outputs/cy7c5c/bundle/`.

- Plugin ID: `org.cymbalium.plate-external-resonator`, version `0.1.0`
- Kind: `resonator`; one Mono planar Q4.28 input and one Mono planar Q4.28
  output; maximum block 4096 frames
- Declared Events: Note On, Note Off, Strike, Choke, All Notes Off, Reset
- Manifest Guest reservation: 64 MiB; max events per block: 1024
- Generated WASM: 752,442 bytes; Manifest: 920 bytes
- Module SHA-256: `3aa6a3811fce0c5fabb267d26590305e145485b921f3e04ca2a11e29a963c450`

Create is at rest and does not Strike. Reset Export restores the initial
engine and Host clock. Reset Event restores the engine at its event frame while
the Host absolute frame clock continues. Note Off does not discard modal
state. Input and output use separate ABI buffer descriptors and Guest spans;
the ABI Guest test also verifies that the input allocation is unchanged and
that output is not a dry copy.

## Stateful and block tests

The deterministic synthetic input has leading silence, impulses, a short
noise burst, periodic excitation, repeated excitation, low-level continuous
excitation, and a final stopped-input tail. It also includes Strike, Choke and
Reset Events. No recordings or external files are inputs to the test.

Native tests cover silence, single impulse, persistent tail, reset
reproducibility, non-dry output and exact partition equality for 1, 64, 256,
512, 1024, 2048 and 4096 frames. The Production Host test renders the complete
48,000-frame fixture at all seven block sizes and compares raw Q4.28 samples.
Every partition and the repeat render match byte for byte. The Host output also
matches the independent Native reference byte for byte:

- Raw Q4.28 SHA-256: `756f0d3f220404fc984f8ee3f0e0e9b8b7ed4e099943b22edd5276dcc687f96e`
- 48 kHz mono PCM24 WAV SHA-256:
  `5600e17c8d53278880f8094685ddd8f04dbdb9422b9eaa5b527ca634e04f4f2b`
- [Representative WAV](../outputs/cy7c5c/plate-external-input.wav) (generated,
  ignored output)

The zero-input/no-event render is exactly silent. External-only input produces
a nonzero modal response (peak `0.001217935`, RMS `0.000185825`). For the
combined event fixture, output Peak is `0.0189764` (`−34.44 dBFS`), RMS is
`0.0030170` (`−50.41 dBFS`), and post-input tail peak is `0.00001663`. The
event-only reference with the same Strike / Choke / Reset timeline had Peak
`0.0191154` and RMS `0.0030078`. Output sample energy proxies were `0.436900`
with external input and `0.434243` for the event-only reference; these are
output energy proxies, not internal modal energy. Mean spectral centroid over
non-silent 2048-frame Hann windows was `5060.32 Hz`. SoX FFT local peaks were
714.84, 1406.25 and 1746.09 Hz among the strongest. After input ended at frame
41,000, the tail remained above −40 dB relative to its post-stop peak for
about 145.8 ms. The included measurement script reproduces the WAV measures.

These measurements are separate from subjective audio quality; listening has
not been performed.

## Resources and failure isolation

The Production Host fixture used its existing 64 MiB per-instance reservation,
256 MiB aggregate policy, 4096-frame ABI ceiling and 1B maximum per-call Fuel.
The Bundle module and Manifest are below 32 MiB and 64 KiB respectively.
Actual peak linear-memory use is not exposed by the existing Host diagnostics;
the Host reservation is reported instead of presenting it as measured RSS or
peak linear memory.

On one 48,000-frame / 4096-block Host render, measurements were:

| Measurement | Result |
| --- | ---: |
| Create Fuel | 1,880,030 |
| Cumulative Process Fuel | 1,071,403,532 |
| Largest Process call | 115,370,449 |
| Destroy Fuel | 31,274 |
| Guest memory reservation | 67,108,864 bytes |
| Module compilation | 463,689,570 ns |
| Process render wall time | 48,151,239 ns |

A deliberately limited 10M per-call policy exhausted Fuel during Process and
poisoned that Instance. A separate Instance still rendered. One compiled
Module was reused (`1` compile, `15` cache hits in the complete Host smoke).
The 1B explicit per-call setting remains in force for the successful render.

## Verification record

Completed:

- `cargo test --workspace --frozen` (workspace suites passed before the final
  lint-only iterator cleanup); final focused `cargo test -p
  cymbalium-functone-v2 --frozen --features external-input` (3 passed)
- Strict Clippy with `-D warnings` for Core + adapter in both
  `external-input` and existing `hihat` feature configurations
- `cargo fmt --all -- --check`
- Native workspace Release build
- Release `wasm32-unknown-unknown` Guest build
- Native adapter tests and ABI Guest buffer/lifecycle tests
- Production Wasmtime Host Bundle validation and module structure validation
- Native Reference vs WASM Guest exact Q4.28 comparison
- Full-length repeat and block partitions 1 / 64 / 256 / 512 / 1024 / 2048 /
  4096 exact PCM equality
- Reset Export and Reset Event, Host clock continuity, Strike / Choke,
  independent Instance state, Module reuse and Fuel-exhaustion poisoning
- Synthetic waveform Peak/RMS/centroid/FFT peak/tail measurements
- WASM Guest build and no-import structure validation through the Host
- Fuel limit, poison isolation, independent Instance, and compiled Module reuse

The Project JSON graph checks were not run. Consequently Project Validate,
Full/Repeat/Node/Stem/Exact Range and protected-output behavior remain open,
as do tests requiring the missing graph-to-Resonator route. This change did not
modify Functone sources.

WASI check was attempted but could not run because `wasm32-wasip1` is not
installed in the available toolchain. The CY7c.3/CY7c.4b Project smoke scripts
were also attempted against the available Functone CLI; it reports that
Project v2 Plugin validation requires a build with `plugin-wasmtime`. Those
Project paths remain pending with the graph milestone. The direct ABI v2 Host
test above does not depend on the Project renderer.

The test WAV is a diagnostic rendering, not an approved listening reference.
The prior full Workspace test pass includes the existing v1, Plate/Ride and
Hi-Hat adapter suites. AI5f canonical WAV/Stem regression was not run in this
turn.

## Project graph handoff

Once Project JSON graph execution is available, add a synthetic Instrument →
`org.cymbalium.plate-external-resonator` → Output fixture. Verify Bundle
identity, Validate without Guest DSP, Full/Repeat/Node/Stem/Exact Range PCM,
the same block-size timeline and failure-protected output. Keep this Guest's
mono Q4.28 ports and shared physical state; no Audio Mix node should be used
to emulate modal forcing.
