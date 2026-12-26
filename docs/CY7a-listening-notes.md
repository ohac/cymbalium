# CY7a Listening Notes

- **Date**: 2026-12-26
- **Listening set**: Real unmodified Functone Wasmtime Host (`4a0ae49`) Q4.28 planar output WAVs in `outputs/wav/cy7a/`
- **Result summary**: **良い 6 / 普通 0 / 不自然 0** (audio quality passed; no further timbre tuning needed).

## Verbatim User Evaluation

- `P08_plate128_functone_project.wav` (Plate 128 Functone Project, default `10M` Fuel): **良い**
- `FT_ride_natural_std.wav` (Natural Ride, 512 modes, `60M` Fuel): **良い**
- `FT_ride_classic_std.wav` (Classic Ride, 512 modes, `60M` Fuel): **良い**
- `FT_crash_16_thin_std.wav` (Crash 16 Thin, 512 modes, `60M` Fuel): **良い**
- `FT_crash_18_med_std.wav` (Crash 18 Medium, 512 modes, `60M` Fuel): **良い**
- `FT_plate_128_std.wav` (Plate 128, 128 modes, `10M` Fuel): **良い**

## Completion Status

CY7a is formally **Complete** within the existing Functone Plugin ABI v1 scope.

## Remaining Open Items (Maintained for Functone / CY7b)

1. Project Render default Fuel limit (`10,000,000`) preventing 512-mode Ride/Crash use in unmodified Project `render` (configurable Fuel / Resource Policy to be implemented separately on the Functone side).
2. Dual-Shell Hi-Hat Fuel consumption (`>400M` Fuel at 2× oversampling).
3. Shared ringing state across Notes (currently one fresh instance per Note).
4. Continuous Hi-Hat pedal control and cross-Note hand choke.
5. External Audio Excitation (Effect / sidechain resonator routing).
6. Mode Bank sharing and per-Note initialization / compilation cost.
