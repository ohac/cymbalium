# Licensing, Provenance, and Pre-Publication Audit

## 1. Source Code License (`cymbalium` Rust Workspace)

- All newly written Rust source code (`crates/cymbalium-core`, `crates/cymbalium-cli`), build files (`Cargo.toml`, `flake.nix`), documentation, and tools in `cymbalium` are authored fresh for this project under the **MIT License** ([LICENSE](../LICENSE)).
- **External crate dependencies**: **None (0 external crates)** through CY6a, CY6b, and CY6c (`std` only, including pure-Rust FIPS 180-4 SHA-256, RFC 8259 JSON, `SplitMix64`, `Xoshiro256++`, bilinear Butterworth SOS / Kellet pink IIR, Kaiser-windowed FIR decimator & sinc resampler, and CLI-only RIFF/WAVE reader). Therefore there are **zero** third-party Rust crate license obligations or transitive `unsafe` blocks (`unsafe_code = "forbid"`).
- **External audio recordings**: **Zero** external audio recordings, waveform fragments, impulse responses, or recording-specific spectral arrays are copied into `cymbalium` or used for synthesis playback.

## 2. Mode Data (`CMYM` v1) & Nonlinear Coupling (`CMYN` v1) Provenance Inventory

Every exported bank in `assets/modes/*.cmym.json` and `assets/nonlinear/*.cmyn.json` carries an explicit `provenance.license_status` tag so MIT-clean assets and reference-informed calibrated assets are never conflated:

### 2.1 Mode Banks (`assets/modes/*.cmym.{bin,json}`)

| Mode Bank / Preset (Active + `_base`) | Origin | External Recordings Referenced in Derivation? | Status | Already in Past Commits? |
| :--- | :--- | :--- | :--- | :--- |
| `cy1_plate_32` | CY1 Model B Kirchhoff–Love plate | **None** (analytical Bessel PDE + textbook B20 bronze) | **`MIT_CLEAN`** | Yes (`1b7b0ad`) |
| `cy1_plate_128` | CY1 Model B Kirchhoff–Love plate | **None** (analytical Bessel PDE + textbook B20 bronze) | **`MIT_CLEAN`** | Yes (`1b7b0ad`) |
| `cy3_classic_ride` (+ `_base`) | CY3 Sanders–Koiter Shell FEM + Rayleigh + Virtual Hammering | **None** (pure continuum shell FEM + analytical Rayleigh) | **`MIT_CLEAN`** | Yes (`1b7b0ad` / `2b4550f`) |
| `cy4_natural_ride` (+ `_base`) | CY4 Shell FEM + 3D Fresnel + CY4 damping | **Indirect scalar fit** against `DRSKit 2.0.1` (**CC BY-NC 3.0 Unported**) & `AVL-BlackPearl / RedZep` (**GPL**) acoustic metrics | **`REVIEW_BEFORE_PUBLIC_MIT`** | Yes (`1b7b0ad` / `2b4550f`) |
| `cy4_dark_jazz_ride` (+ `_base`) | CY4/CY5 darker variation on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | Yes (`2b4550f`) |
| `cy4_defined_ride` (+ `_base`) | CY4/CY5 tighter stick definition on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | Yes (`2b4550f`) |
| `cy5_bright_ride` (+ `_base`) | CY5 geometry variation on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | Yes (`1b7b0ad` / `2b4550f`) |
| `cy5_crash_16_thin` (+ `_base`) | CY5 16" Thin Crash geometry on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | Yes (`1b7b0ad` / `2b4550f`) |
| `cy5_crash_18_medium` (+ `_base`) | CY5 18" Medium Crash geometry on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | Yes (`2b4550f`) |
| `cy5_hihat_14_top` & `cy5_hihat_14_bottom` (`cy5_hihat_14_pair.json`) | CY5/CY5.5 14" Dual-Shell Hi-Hat FEM on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** (no Hi-Hat recordings analyzed) | **`REVIEW_BEFORE_PUBLIC_MIT`** | New in CY6c |

### 2.2 Nonlinear SAV Coupling Banks (`assets/nonlinear/*.cmyn.{bin,json}`, New in CY6c)

| Nonlinear Bank | Origin | External Recordings Referenced? | Status |
| :--- | :--- | :--- | :--- |
| `cy3_classic_ride.cmyn` | Rank-20 SVD of geometric von Kármán / Sanders–Koiter membrane strain tensor (48 modes) | **None** (pure continuum geometry) | **`MIT_CLEAN`** |
| `cy4_natural_ride.cmyn` | Same geometric shell strain tensor on CY4 shell basis (`relaxation_factor = 0.85`) | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** |
| `cy5_crash_16_thin.cmyn` | Same geometric shell strain tensor on 16" Thin Crash geometry | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** |
| `cy5_crash_18_medium.cmyn` | Same geometric shell strain tensor on 18" Medium Crash geometry | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** |

---

## 3. Detailed Pre-Publication Audit of `REVIEW_BEFORE_PUBLIC_MIT` Calibrated Data

This section documents the exact factual nature of the data marked `REVIEW_BEFORE_PUBLIC_MIT` so the project owner can make an informed publication decision without conflating objective physical parameters with copyrightable audio expression.

### 3.1 Objective Acoustic Measurements Obtained from Reference Recordings (in `cymbal-lab` CY4)

During CY4, `cymbal-lab` analyzed 20 acoustic ride cymbal single-hit recordings directly from a local archive without copying any audio files into either repository. The **only** quantities extracted and used in calibration were aggregate objective acoustic measurements:

1. **1/3-octave band decay times ($T_{20}/T_{30}$ / estimated $T_{60}$)** across ~20 bands (used in Stage A-1 Nelder–Mead fit of a 5-parameter analytical damping power law).
2. **1/3-octave relative band energy distribution** and **Spectral Centroid** (used in Stage A-2 18-point coarse grid search over 3 microphone geometry scalars, and Stage B 9-point Hertz stick mass/stiffness grid search).
3. **Same-session zone level ratios** (`Bell − Bow RMS`, `Edge − Bow RMS`) from unnormalized multi-channel DRSKit OHR captures and AVL kits.

*(Note: `cymbal-lab/outputs/metadata/cy4_reference_analysis.json` in the research repo records those aggregate analysis metrics, ESPRIT pole summaries, and source archive member names — still zero waveforms or audio buffers. None of those per-recording analysis tables were copied into `cymbalium`.)*

### 3.2 Actual Contents Stored in `cymbalium`

All `REVIEW_BEFORE_PUBLIC_MIT` files in `cymbalium` are generated purely by our original continuum PDE solver (axisymmetric Sanders–Koiter shell FEM with textbook B20 bronze constants $\rho = 8700\text{ kg/m}^3$, $E = 85.1\text{ GPa}$, $\nu = 0.36$) evaluated with a small set of **scalar physical model coefficients**:

- **Damping law scalars (Stage A-1, 5 fitted scalars + textbook structural terms)**: `base_decay_rate = 0.6303`, `mid_decay_slope = 0.1908`, `hf_decay_slope = 1.1489`, `hf_decay_exponent = 3.20`, `low_freq_stand_boost = 0.9264`, plus structural constants (`mount_energy_coeff = 6.5`, `bell_collar_damping = 0.55`).
- **3D Fresnel radiation geometry scalars (Stage A-2, 3 scalars)**: `mic_distance_m = 0.90 m`, `mic_elevation_deg = 58.0°`, `rim_bypass_path_scale = 1.4`.
- **Wood-stick Hertz contact scalars (Stage B, 5 scalars in `presets/*.json`)**: `stick_mass_kg = 0.023`, `contact_stiffness_base = 6.0e7`, `restitution_coeff = 0.60`, `max_impact_velocity_m_s = 5.8`, `velocity_exponent = 1.18`, plus `relaxation_factor = 0.85` for SAV.
- **Compiled `.cmym.bin` / `.cmyn.bin` arrays**: FEM eigenfrequencies, scalar decay rates from the formula above, FEM radial eigenmodes, analytical 3D Fresnel radiation weights, deterministic virtual-hammering 6-block mixing matrices, and geometric von Kármán membrane strain SVD factors.

### 3.3 Verification of Zero Retained Source Expression

- **Waveforms / audio samples**: **None (0 bytes)**.
- **Waveform fragments / grains / impulse responses**: **None (0 bytes)**.
- **Recording-specific spectral templates / FFT arrays / ESPRIT pole lists**: **None (0 bytes)** in `cymbalium`.
- **Reconstructibility**: It is mathematically impossible to reconstruct any reference recording, timbre fingerprint, or original audio expression from the ~13 scalar physical coefficients or the continuum shell FEM eigenmodes stored in `cymbalium`.

### 3.4 Original Reference Source Licenses & Additional Terms

| Source | URL / Author | Verified License | Scope of Source License |
| :--- | :--- | :--- | :--- |
| **DRSKit 2.0.1** (`DRSKit2_0_1.zip`) | `http://www.drumgizmo.org` — Lars Muldjord, Bent Bisballe Nyeng (DrumGizmo Team) & Jes Eiler (DRSDrums) | **CC BY-NC 3.0 Unported** (`README.TXT`) | Applies to the copyrighted audio recordings and derivative adaptations of those recordings; restricts commercial redistribution of the recordings/adaptations. |
| **AVL-BlackPearl-5-1.0** & **AVL-RedZep-5-1.0** | `https://www.bandshed.net/avldrumkits/` — Glen MacArthur (AVLinux / AVL Drumkits) | **GPL** (`drumkit.xml`) | Applies to the copyrighted drum kit recordings/files and derivative works thereof. |

**Technical vs. Legal Distinction**:
Objective physical/acoustic measurements (such as 1/3-octave $T_{60}$ decay times or Bell-vs-Bow RMS balance) and ~13 scalar physical coefficients fed into an independent continuum mechanics synthesizer do not carry copyrightable expression from the reference recordings. The `REVIEW_BEFORE_PUBLIC_MIT` tag is a **conservative provenance disclosure** — not a legal assertion that CC BY-NC or GPL automatically extends to scalar physical parameters.

### 3.5 Past Commits & Publication Options for User Confirmation

- **Past commits already on `origin/main`**:
  - `cymbalium`: `1b7b0ad` (CY6a) and `2b4550f` (CY6b) already include `cy4_natural_ride`, `cy4_dark_jazz_ride`, `cy4_defined_ride`, `cy5_bright_ride`, `cy5_crash_16_thin`, and `cy5_crash_18_medium` (`CMYM` banks & presets).
  - `cymbal-lab`: `601489d` (CY1–CY5.5) already includes `outputs/metadata/cy4_reference_analysis.json` (aggregate metrics, zero waveforms) and `docs/CY4-results.md`.
- **New CY6c additions (held locally pending user confirmation before `git push`)**:
  - `cy5_hihat_14_top/bottom.cmym.*` + `presets/cy5_hihat_14_pair.json`
  - `assets/nonlinear/cy4_natural_ride.cmyn.*`, `cy5_crash_16_thin.cmyn.*`, `cy5_crash_18_medium.cmyn.*` (`cy3_classic_ride.cmyn.*` is `MIT_CLEAN`)
- **Decision options for the project owner**:
  - **Option 1 (Accept as MIT with provenance note)**: Conclude that the ~13 scalar physical model parameters contain zero copyrightable expression from the reference recordings, keep them in the MIT repository with transparent provenance notes, and proceed with `git push`.
  - **Option 2 (Clean-room re-derivation in a future milestone)**: Re-tune those ~13 scalar damping/Fresnel constants from literature/ear or CC0/self-recorded audio and re-export.
  - **Option 3 (Split / exclude)**: Publish only `MIT_CLEAN` assets (`cy1_plate_32/128`, `cy3_classic_ride` + `cy3_classic_ride.cmyn`) in the public repo.
