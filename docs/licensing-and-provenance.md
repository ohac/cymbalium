# Licensing, Provenance, and Pre-Publication Checklist

## 1. Source Code License (`cymbalium` Rust Workspace)

- All newly written Rust source code (`crates/cymbalium-core`, `crates/cymbalium-cli`), build files (`Cargo.toml`, `flake.nix`), documentation, and tools in `cymbalium` are authored fresh for this project under the **MIT License** ([LICENSE](../LICENSE)).
- **External crate dependencies**: **None (0 external crates)** in CY6a and CY6b (`std` only, including pure-Rust FIPS 180-4 SHA-256, RFC 8259 JSON, `SplitMix64`, `Xoshiro256++`, and exact bilinear Butterworth SOS / Kellet IIR filters). Therefore there are **zero** third-party Rust crate license obligations or transitive `unsafe` blocks (`unsafe_code = "forbid"`).
- **External audio recordings**: **Zero** external audio recordings are copied into `cymbalium` or used for synthesis playback.

## 2. Mode Data & Calibrated Parameter Provenance Audit

Every exported mode bank in `assets/modes/*.cmym.json` (both active hammered banks and `*_base` unhammered `Minimal-Hertz` banks) carries an explicit `provenance.license_status` tag so MIT-clean assets and reference-informed calibrated assets are never conflated:

| Mode Bank / Preset (Active + `_base`) | Origin | External Recordings Used in Derivation? | Status | Pre-Publication Action |
| :--- | :--- | :--- | :--- | :--- |
| `cy1_plate_32` | CY1 Model B Kirchhoff–Love plate | **None** (analytical Bessel PDE + textbook B20 bronze) | **`MIT_CLEAN`** | Ready for MIT publication |
| `cy1_plate_128` | CY1 Model B Kirchhoff–Love plate | **None** (analytical Bessel PDE + textbook B20 bronze) | **`MIT_CLEAN`** | Ready for MIT publication |
| `cy3_classic_ride` (+ `_base`) | CY3 Sanders–Koiter Shell FEM + Rayleigh + Virtual Hammering | **None** (pure continuum shell FEM + analytical Rayleigh) | **`MIT_CLEAN`** | Ready for MIT publication |
| `cy4_natural_ride` (+ `_base`) | CY4 Shell FEM + 3D Fresnel + CY4 damping | **Indirect scalar fit** against `DRSKit 2.0.1` (**CC BY-NC 3.0 Unported**) & `AVL-BlackPearl / RedZep` (**GPL**) analysis | **`REVIEW_BEFORE_PUBLIC_MIT`** | See checklist below |
| `cy4_dark_jazz_ride` (+ `_base`) | CY4/CY5 darker variation on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | See checklist below |
| `cy4_defined_ride` (+ `_base`) | CY4/CY5 tighter stick definition on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | See checklist below |
| `cy5_bright_ride` (+ `_base`) | CY5 geometry variation on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | See checklist below |
| `cy5_crash_16_thin` (+ `_base`) | CY5 16" Thin Crash geometry on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | See checklist below |
| `cy5_crash_18_medium` (+ `_base`) | CY5 18" Medium Crash geometry on CY4 damping/Fresnel basis | **Inherits CY4 scalar damping/Fresnel basis** | **`REVIEW_BEFORE_PUBLIC_MIT`** | See checklist below |

### Details of Reference Recordings Analyzed in `cymbal-lab` CY4 (Analysis-Only, Never Copied)
- **DRSKit 2.0.1** (`http://www.drumgizmo.org`, DrumGizmo Team & DRSDrums): **CC BY-NC 3.0 Unported** (non-commercial restriction!).
- **AVL-BlackPearl-5-1.0 / AVL-RedZep-5-1.0** (`https://www.bandshed.net/avldrumkits/`, Glen MacArthur): **GPL** (copyleft!).

## 3. Mandatory Pre-Publication Checklist (Before Any Public GitHub Push)

Before publishing `ohac/cymbalium` or `ohac/cymbal-lab` publicly under MIT:

1. **Resolve `REVIEW_BEFORE_PUBLIC_MIT` calibrated presets (`cy4_natural_ride`, `cy4_dark_jazz_ride`, `cy4_defined_ride`, `cy5_bright_ride`, `cy5_crash_16_thin`, `cy5_crash_18_medium` and their `_base` banks)**:
   - Although these files contain **no audio samples, no impulse responses, and no extracted spectra** (only ~10 scalar damping/mic parameters fed into our original FEM shell solver), their scalar damping/mic constants were originally fitted using analysis of CC BY-NC 3.0 and GPL drum kits.
   - **Recommended clean-room resolution before public MIT release**:
     - Option A (Cleanest): Re-derive/re-tune the ~10 scalar damping & Fresnel mic parameters either purely from published acoustic literature / ear tuning (like `cy3_classic_ride`) OR from **CC0 / self-recorded** cymbal recordings, then re-export `.cmym.bin/.json` and mark `MIT_CLEAN`.
     - Option B: Keep only `MIT_CLEAN` assets in the MIT repository and exclude or separately license any CC BY-NC/GPL-informed calibration presets.
2. **Verify no personal/local paths remain** in generated manifests or scripts (all `assets/modes/*.cmym.json` and `presets/*.json` use relative paths only).
3. **Confirm repository license & contributor copyright notice** (`ohac` / Cymbalium Contributors) in `LICENSE` and `Cargo.toml`.
4. **Confirm explicit user authorization** before creating GitHub repositories or running `git push`.
