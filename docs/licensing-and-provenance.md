# Licensing, Provenance, and Publication Record

## 1. Source Code License (`cymbalium` Rust Workspace)

- All newly written Rust source code (`crates/cymbalium-core`, `crates/cymbalium-cli`), build files (`Cargo.toml`, `flake.nix`), documentation, and tools in `cymbalium` are authored fresh for this project under the **MIT License** ([LICENSE](../LICENSE)).
- **External crate dependencies**: **None (0 external crates)** through CY6a, CY6b, and CY6c (`std` only, including pure-Rust FIPS 180-4 SHA-256, RFC 8259 JSON, `SplitMix64`, `Xoshiro256++`, bilinear Butterworth SOS / Kellet pink IIR, Kaiser-windowed FIR decimator & sinc resampler, and CLI-only RIFF/WAVE reader). There are **zero** third-party Rust crate license obligations or transitive `unsafe` blocks (`unsafe_code = "forbid"`).
- **External audio recordings**: **Zero** external audio recordings, waveform fragments, impulse responses, or recording-specific spectral arrays are copied into `cymbalium` or used for synthesis playback.
- **No redistribution permission for reference recordings**: Publication of `cymbalium` under the MIT License applies exclusively to Cymbalium's original code and independent physical model assets, and **does NOT authorize redistribution of any third-party reference recordings** analyzed during research.

---

## 2. Provenance Classification Labels

Every exported bank in `assets/modes/*.cmym.json`, `assets/nonlinear/*.cmyn.json`, and `presets/*.json` carries an explicit `license_status` tag distinguishing pure analytical/FEM assets from reference-calibrated physical model assets:

- **`MIT_CLEAN`**: Derived solely from continuum mechanics PDEs / Sanders–Koiter Shell FEM and textbook B20 bronze properties with zero reference recordings consulted.
- **`MIT_CALIBRATED_REVIEWED`** *(formerly `REVIEW_BEFORE_PUBLIC_MIT`; reviewed and approved for MIT publication on 2026-12-26)*: Independently solved physical model (Sanders–Koiter Shell FEM, 3D Fresnel radiation, virtual hammering, von Kármán membrane strain SVD) parameterized by ~13 scalar physical coefficients tuned against objective acoustic summary metrics (1/3-octave $T_{60}$, relative band energy, centroid, zone RMS ratios) measured in `cymbal-lab`. Contains **zero** waveforms, waveform fragments, IRs, or recording-specific spectral arrays.

### 2.1 Mode Banks (`assets/modes/*.cmym.{bin,json}`)

| Mode Bank / Preset (Active + `_base`) | Origin | Calibration Basis | Status |
| :--- | :--- | :--- | :--- |
| `cy1_plate_32` | CY1 Model B Kirchhoff–Love plate | None (analytical Bessel PDE + textbook B20 bronze) | **`MIT_CLEAN`** |
| `cy1_plate_128` | CY1 Model B Kirchhoff–Love plate | None (analytical Bessel PDE + textbook B20 bronze) | **`MIT_CLEAN`** |
| `cy3_classic_ride` (+ `_base`) | CY3 Sanders–Koiter Shell FEM + Rayleigh + Virtual Hammering | None (pure continuum shell FEM + analytical Rayleigh) | **`MIT_CLEAN`** |
| `cy4_natural_ride` (+ `_base`) | CY4 Shell FEM + 3D Fresnel + CY4 damping | ~13 scalar physical coefficients fitted against objective acoustic metrics of reference kits | **`MIT_CALIBRATED_REVIEWED`** |
| `cy4_dark_jazz_ride` (+ `_base`) | CY4/CY5 darker variation on CY4 damping/Fresnel basis | Inherits CY4 scalar damping/Fresnel basis | **`MIT_CALIBRATED_REVIEWED`** |
| `cy4_defined_ride` (+ `_base`) | CY4/CY5 tighter stick definition on CY4 damping/Fresnel basis | Inherits CY4 scalar damping/Fresnel basis | **`MIT_CALIBRATED_REVIEWED`** |
| `cy5_bright_ride` (+ `_base`) | CY5 geometry variation on CY4 damping/Fresnel basis | Inherits CY4 scalar damping/Fresnel basis | **`MIT_CALIBRATED_REVIEWED`** |
| `cy5_crash_16_thin` (+ `_base`) | CY5 16" Thin Crash geometry on CY4 damping/Fresnel basis | Inherits CY4 scalar damping/Fresnel basis | **`MIT_CALIBRATED_REVIEWED`** |
| `cy5_crash_18_medium` (+ `_base`) | CY5 18" Medium Crash geometry on CY4 damping/Fresnel basis | Inherits CY4 scalar damping/Fresnel basis | **`MIT_CALIBRATED_REVIEWED`** |
| `cy5_hihat_14_top` & `cy5_hihat_14_bottom` (`cy5_hihat_14_pair.json`) | CY5/CY5.5 14" Dual-Shell Hi-Hat FEM on CY4 damping/Fresnel basis | Inherits CY4 scalar damping/Fresnel basis (no Hi-Hat recordings analyzed) | **`MIT_CALIBRATED_REVIEWED`** |

### 2.2 Nonlinear SAV Coupling Banks (`assets/nonlinear/*.cmyn.{bin,json}`)

| Nonlinear Bank | Origin | Calibration Basis | Status |
| :--- | :--- | :--- | :--- |
| `cy3_classic_ride.cmyn` | Rank-20 SVD of geometric von Kármán / Sanders–Koiter membrane strain tensor (48 modes) | None (pure continuum geometry) | **`MIT_CLEAN`** |
| `cy4_natural_ride.cmyn` | Same geometric shell strain tensor on CY4 shell basis (`relaxation_factor = 0.85`) | Inherits CY4 scalar damping/Fresnel basis | **`MIT_CALIBRATED_REVIEWED`** |
| `cy5_crash_16_thin.cmyn` | Same geometric shell strain tensor on 16" Thin Crash geometry | Inherits CY4 scalar damping/Fresnel basis | **`MIT_CALIBRATED_REVIEWED`** |
| `cy5_crash_18_medium.cmyn` | Same geometric shell strain tensor on 18" Medium Crash geometry | Inherits CY4 scalar damping/Fresnel basis | **`MIT_CALIBRATED_REVIEWED`** |

---

## 3. Audit Record & Separation Between `cymbalium` and `cymbal-lab`

### 3.1 Objective Acoustic Measurements Consulted During Research (`cymbal-lab` CY4)

During CY4, `cymbal-lab` analyzed 20 acoustic ride cymbal single-hit recordings directly from a local user archive without copying any audio files into either repository. The **only** quantities used to fit `cymbalium`'s physical model scalars were aggregate objective acoustic measurements:

1. **1/3-octave band decay times ($T_{20}/T_{30}$ / estimated $T_{60}$)** across ~20 bands (Stage A-1 Nelder–Mead fit of a 5-scalar damping law).
2. **1/3-octave relative band energy distribution** and **Spectral Centroid** (Stage A-2 3-scalar Fresnel mic geometry grid search; Stage B 5-scalar Hertz wood-stick mass/stiffness grid search).
3. **Same-session zone level ratios** (`Bell − Bow RMS`, `Edge − Bow RMS`).

### 3.2 Contents Stored in `cymbalium` (MIT Published Assets)

All `MIT_CALIBRATED_REVIEWED` files in `cymbalium` are generated solely by our independent continuum mechanics solver (axisymmetric Sanders–Koiter shell FEM with textbook B20 bronze constants $\rho = 8700\text{ kg/m}^3$, $E = 85.1\text{ GPa}$, $\nu = 0.36$) evaluated with ~13 scalar physical coefficients:

- **Damping law scalars**: `base_decay_rate = 0.6303`, `mid_decay_slope = 0.1908`, `hf_decay_slope = 1.1489`, `hf_decay_exponent = 3.20`, `low_freq_stand_boost = 0.9264`, plus structural constants (`mount_energy_coeff = 6.5`, `bell_collar_damping = 0.55`).
- **3D Fresnel radiation geometry scalars**: `mic_distance_m = 0.90 m`, `mic_elevation_deg = 58.0°`, `rim_bypass_path_scale = 1.4`.
- **Wood-stick Hertz contact & SAV scalars**: `stick_mass_kg = 0.023`, `contact_stiffness_base = 6.0e7`, `restitution_coeff = 0.60`, `max_impact_velocity_m_s = 5.8`, `velocity_exponent = 1.18`, `relaxation_factor = 0.85`.
- **Zero retained source expression**: `0 bytes` of audio waveforms, waveform fragments, impulse responses, or recording-specific FFT/ESPRIT spectral arrays.

### 3.3 Distinction from `cymbal-lab` Research Metadata

`cymbal-lab` (`ohac/cymbal-lab`) is maintained separately from `cymbalium` as a research repository. `cymbal-lab/outputs/metadata/cy4_reference_analysis.json` stores research-stage acoustic analysis metadata (aggregate statistics, 1/3-octave band summaries, ESPRIT pole summaries, and source archive member names — still zero audio waveforms). Those per-recording research analysis tables are **not** included in `cymbalium` and are tracked under separate provenance in `cymbal-lab/docs/provenance.md`.

### 3.4 Original Reference Source Provenance (Analysis-Only, Never Redistributed)

| Source | URL / Author | Verified Source License | Usage & Restriction |
| :--- | :--- | :--- | :--- |
| **DRSKit 2.0.1** (`DRSKit2_0_1.zip`) | `http://www.drumgizmo.org` — Lars Muldjord, Bent Bisballe Nyeng (DrumGizmo Team) & Jes Eiler (DRSDrums) | **CC BY-NC 3.0 Unported** (`README.TXT`) | Analysis-only in `cymbal-lab` CY4. Audio files are NOT copied or redistributed. |
| **AVL-BlackPearl-5-1.0** & **AVL-RedZep-5-1.0** | `https://www.bandshed.net/avldrumkits/` — Glen MacArthur (AVLinux / AVL Drumkits) | **GPL** (`drumkit.xml`) | Analysis-only in `cymbal-lab` CY4. Audio files are NOT copied or redistributed. |

### 3.5 Standing Publication Policy (Approved 2026-12-26)

- Future milestones reusing this same reviewed scalar calibration provenance (`MIT_CALIBRATED_REVIEWED`) may proceed with standard verification, commit, and SSH push under MIT without re-approval.
- If any **new external recordings** or **externally derived data of a different nature** (e.g., recorded samples, IRs, spectral templates, or differently licensed sources) are introduced in the future, explicit pre-publication review is required before committing or pushing.
