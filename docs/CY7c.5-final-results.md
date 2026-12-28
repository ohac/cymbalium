# CY7c.5 — Final Integration and Closure

## Scope and source state

CY7c.5a's ABI v2 Audio Host, CY7c.5b's Project v2 mono audio graph, and
CY7c.5c's Cymbalium Plate 128 external-force Resonator were integrated and
verified together. The Cymbalium source started at
`190b8bfe8c74f92ace11db0098734e7f0f460b9e`. Functone source was read at
`537f16f08fbad6871c9d9000ccbe7eb42e777d72`. No Functone tracked source was
changed; its pre-existing untracked files remain untouched.

No new ABI or Project feature was added. The test uses the existing Project v2
`plugin_audio` and `audio_connections` contract. One stateful Instrument feeds
one Resonator. Output roots are selected only through `outputs[].nodes`.
Additional checked examples select the dry Instrument plus Resonator, or fan
one Instrument out to two independent Resonator Instances. All nodes are mono
Q4.28, with no external file input, Stereo, fan-in, or ABI v1 node.

## Production CLI and Bundle identity

The CLI was built from the exact CY7c.5b Functone source using its existing
Nix `functone` output. The Nix derivation declares the `plugin-wasmtime`
feature.

| Item | Value |
|---|---|
| Functone source | `537f16f08fbad6871c9d9000ccbe7eb42e777d72` |
| CLI | `functone 0.1.0`, `/nix/store/sjcpl1cjpzihn50nw5irby0idl6cfsjx-functone-0.1.0/bin/functone` |
| CLI SHA-256 | `48b9e99210d16dff4efed7e70b3ec04aa3421f86c4852c3b3c014a7eed5b33f8` |
| Build feature | `plugin-wasmtime` |
| Build Rust | `rustc 1.85.1` (Functone Nix derivation) |
| Wasmtime | `31.0.0` (Functone locked crate dependency) |
| Platform | `x86_64-linux` |

The CY7c.3 Plate Instrument source Bundle is `org.cymbalium.stateful` version
`0.1.0`, Module SHA-256
`2d497bc6e8da091d732ef837c06891615680dedf40003bc962de45d345a564a3`.

The external excitation Bundle is `org.cymbalium.plate-external-resonator`
version `0.1.0`, ABI v2, Manifest kind `resonator`. It declares one planar
Mono Q4.28 i32 input and one output, 4096 maximum frames, 64 MiB per-instance
Guest reservation, and the implemented Note/Strike/Choke/Reset event set.
The 750,244-byte Core WASM Module SHA-256 is
`1022fbaaa38966eb7e16f652dcbe11d3a5af32f6ec339f8d8ead198f9df02237`.
The Manifest is 920 bytes. Host Bundle validation, Module compilation,
no-import validation, typed ABI v2 export validation, and Project execution
all passed. The Module and Manifest remain within the existing 32 MiB / 64
KiB limits.

## Project render results

The tracked examples are in
[`examples/functone-v2/external-input`](../examples/functone-v2/external-input).
The smoke script fills their Module identity placeholders from the built
Bundles and writes generated artifacts under ignored `outputs/cy7c5-project/`.

Primary Project: 48 kHz, 48,000 frames, `plate` Instrument seed 42 and preset
`cy1_plate_128`; Note On and Strike at frame 0, Note Off at 8192, another
Strike at 16384, Choke at 24576, and Reset at 32768. The Reset makes the
source input silent from frame 32768 onward while the physical Resonator's
tail remains active.

- Project Validate succeeded and reported `guest_dsp_executed: false`.
- Full, repeat, Resonator Node Output, Resonator Stem, and exact range
  `[12000, 36000)` matched. The exact range PCM24 bytes equal the corresponding
  Full Render slice.
- The 4096-frame render and a Bundle with a 512-frame Manifest cap produced
  byte-identical PCM24 output.
- Dry Instrument plus Resonator end-root mix rendered successfully.
- Fan-out rendered two distinct Resonator Instances. It used 3 Instances,
  36 Process calls: the shared Instrument ran 12 calls, once per block, and
  each Resonator ran 12 calls. Each Node Output equals its corresponding
  Stem, confirming state isolation.
- Direct Production Host execution used the same Instrument Module, static
  preset, seed, Event timeline, and 4096-frame blocks. Its raw Q4.28 source
  encoded to PCM24 exactly matched the Project source Node; its raw Q4.28
  Resonator output encoded to PCM24 exactly matched the Project Full Render.
  Functone's Project CLI exposes WAV output rather than raw Project Q4.28, so
  this cross-path comparison is PCM24 exact, not a claim of raw Project
  Q4.28 access.

| Output | SHA-256 |
|---|---|
| Resonator-only WAV | `1a6cca345176d344e93960e2dbd88165a5a8f89526e6c6d2649888695bb914a7` |
| Dry plus Resonator WAV | `e86977c696d2e908e6529d6a9bf1c8c4dfe49f80f17d7176100caa540271e4a6` |
| Two-branch Fan-out WAV | `bf791a972d985310df3b64db87e089c524cb5c423c5be25fd84f5d5f5f5bf367` |
| Direct Host Q4.28 source | `10770d84a5c70caa597cbf9df4d25ed6d286dd0ef55e980dc09cdccbb2e51dff` |
| Direct Host Q4.28 Resonator | `bd0845b77e358ab84a97b26b57f92277186a6d9de66d32196fdf194974a9046c` |

The representative 48 kHz mono PCM24 WAV is
[`outputs/cy7c5-project/resonator-only.wav`](../outputs/cy7c5-project/resonator-only.wav).
It is generated and ignored by Git. Measurements: peak `0.008961916`, RMS
`0.002159160`, mean non-silent spectral centroid `3711.50 Hz`, and zero
PCM24 saturated frames. After input stops at frame 32768, the tail peak is
`0.005585194`; the signal remains above −40 dB relative to that tail peak for
`317.33 ms`. These are numeric measurements; subjective listening has not
been performed.

## Resource and failure results

For the 4096-frame Full Render, the Host report measured:

| Resource | Result |
|---|---:|
| Instances / reserved Guest Memory | 2 / 134,217,728 bytes |
| Create Fuel, total | 3,768,106 |
| Process Fuel, total | 1,298,683,203 |
| Destroy Fuel, total | 55,557 |
| Process calls | 24 |
| Render elapsed | 1,029.507 ms |
| Per-call Fuel policy | 1,000,000,000 maximum |

Per-node totals were Plate Create / Process / Destroy `1,888,076 / 104,683,358 /
25,557` and Resonator `1,880,030 / 1,193,999,845 / 30,000`. The Project
summary does not expose the maximum observed individual call Fuel, so only its
configured ceiling is recorded. The Fan-out run reserved 201,326,592 bytes
(192 MiB), below the existing 256 MiB aggregate limit.

Fuel exhaustion, a reduced Resource Profile, a Project Module Hash mismatch,
and a Manifest / Module Hash mismatch were each rejected. In every failure
case, a pre-existing sentinel output remained byte-identical. No Host limit
was raised.

## CY7c.5c direct Host regression

The CY7c.5c synthetic Production Host test was rerun with the rebuilt Bundle.
Raw Q4.28 matched its Native Core reference exactly across 1 / 64 / 256 / 512
/ 1024 / 2048 / 4096 frame partitions. SHA-256 remained
`756f0d3f220404fc984f8ee3f0e0e9b8b7ed4e099943b22edd5276dcc687f96e`; WAV
SHA-256 remained
`5600e17c8d53278880f8094685ddd8f04dbdb9422b9eaa5b527ca634e04f4f2b`.
Create Fuel `1,880,030`, cumulative Process Fuel `1,071,402,620`, maximum
single Process call `115,370,373`, Destroy Fuel `31,274`, Guest reservation
`64 MiB`, and render wall time `49.239 ms`. The 10M Fuel exhaustion/poison
isolation probe and Module reuse also passed.

## Regression matrix

- Workspace tests passed, including Core, ABI v1, ABI v2 Guest, API/SDK and
  asset integration suites.
- Strict workspace Clippy passed for `external-input` and `hihat` feature
  builds. Cargo format and the standalone Host reference rustfmt check passed.
- Native workspace Release and the `wasm32-unknown-unknown` Guest Release
  build passed.
- CY7c.3 Plate and Ride Project smoke passed with the saved hashes
  `81425a65c5e322d4f8132635851899c9404d3334418fe490f63d95f35d501ad1` and
  `8ec4d2cd1b29bc4faaced623713329abd3e82a90ee059c750885041a975f2469`.
- CY7c.4b Hi-Hat, partition and chick Projects passed with saved hashes
  `2c2cf3c05ddae4c7cdeba5af16cc4ce792e8ae6ce696fbc48331ded5158fe29f`,
  `2403d1618d9951aac65b7b91841663441b71b681a16b2c64cc1ebdce7ee1a4c7`, and
  `dcaf3ef53523d11311a132ee42b4bcbc176b9c1c9be4a9e68366b6d6dd095e03`.
- ABI v1 single-hit regressions matched the five saved CY7a WAVs: Plate 128
  `823ae723dcb4a137a98168f7285aad3a4d45e605df715556f256df41303d42e1`,
  Classic Ride `b267c70ee4c4460705eae730569e52a6a70c55680ff03954ccba760fb44d1260`,
  Natural Ride `3e390301cfd77597891f9cf55e7f53715211b646b8431fc9af40e88c8504f2ec`,
  Crash 16 Thin `0ca07af8c051e1368ed37cff271a50d90b7b6e9f5c7bc5c17a34602aa7c34390`,
  and Crash 18 Medium `fead565aa9133f1c0fbbdbc10e4bfe7f3f76716743f94cba05cfeb22902fa6db`.
  Plate 32 also rendered successfully; no saved CY7a WAV baseline exists for
  that extra case.
- The ABI v1 P08 project matched the CY7c.3 known 66,001-frame WAV hash
  `1f672d7edbf342a0358cb7bc133c6eb9871983a218752a769acb350e3a1bb195`.
  The older 96,000-frame CY7a listening copy remains a documented generation
  condition mismatch, not a newly changed baseline.
- Functone's CY7c.5b completion record reports 9 AI5f canonical WAV/Stem
  artifacts matched at its source commit; this final pass referenced that
  result and did not rerun AI5f.

The WASI check was attempted but `wasm32-wasip1` is not installed in the
available Cymbalium toolchain. No target was installed during this task.

## Known limits and handoff

This closes CY7c.5 on the supported mono graph. The external-force Bundle is
Plate 128 Standard only. It keeps the existing Core force-scale mapping and
does not claim a calibrated SI force. The Plugin Guest requires the explicit
1B per-call Fuel policy for this physical model. Project v2 still rejects
Stereo, audio fan-in, external file input, and Event Producer routing to
`plugin_audio` Nodes. Project output has PCM24 comparison here because raw
Q4.28 Project output is not exposed by the CLI.

Functone roadmap handoff: mark the CY7c.5b Project v2 audio graph milestone
integrated with a real CY7c.5c mono Resonator Bundle. Record the Project tests,
Hashes and failure guards above; keep Stereo, fan-in, external WAV and
audio-node Event routing deferred.
