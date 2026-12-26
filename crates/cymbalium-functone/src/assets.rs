//! Compile-time embedded CMYM v1 / CMYN v1 / Preset JSON assets (zero filesystem I/O).
//!
//! Feature flags allow building either a single unified bundle (`preset-all`) or slim
//! per-instrument bundles (`--no-default-features --features preset-cy4-natural-ride`, etc.).

#![forbid(unsafe_code)]

use cymbalium_core::{CymbalPreset, HiHatPreset};

#[derive(Debug)]
pub enum LoadedPreset {
    Single(Box<CymbalPreset>),
    HiHat(Box<HiHatPreset>),
}

/// Canonical preset IDs compiled into this binary.
pub fn available_presets() -> &'static [&'static str] {
    &[
        #[cfg(feature = "preset-cy1-plate-32")]
        "cy1_plate_32",
        #[cfg(feature = "preset-cy1-plate-128")]
        "cy1_plate_128",
        #[cfg(feature = "preset-cy3-classic-ride")]
        "cy3_classic_ride",
        #[cfg(feature = "preset-cy4-natural-ride")]
        "cy4_natural_ride",
        #[cfg(feature = "preset-cy5-bright-ride")]
        "cy5_bright_ride",
        #[cfg(feature = "preset-cy5-crash-16-thin")]
        "cy5_crash_16_thin",
        #[cfg(feature = "preset-cy5-crash-18-medium")]
        "cy5_crash_18_medium",
        #[cfg(feature = "preset-cy5-hihat-14-pair")]
        "cy5_hihat_14_pair",
    ]
}

/// Default preset ID used when the caller omits the `preset` parameter.
pub fn default_preset_id() -> &'static str {
    #[cfg(feature = "preset-cy4-natural-ride")]
    {
        return "cy4_natural_ride";
    }
    #[allow(unreachable_code)]
    {
        available_presets()
            .first()
            .copied()
            .expect("at least one preset feature must be enabled")
    }
}

/// Load a compiled-in preset purely from memory, validating CMYM/CMYN integrity & SHA-256.
pub fn load_embedded_preset(id: &str) -> Result<LoadedPreset, String> {
    match id {
        #[cfg(feature = "preset-cy1-plate-32")]
        "cy1_plate_32" => CymbalPreset::from_memory_embedded(
            Some(include_str!("../../../presets/cy1_plate_32.json")),
            (
                include_str!("../../../assets/modes/cy1_plate_32.cmym.json"),
                include_bytes!("../../../assets/modes/cy1_plate_32.cmym.bin"),
            ),
            None,
            None,
        )
        .map(|p| LoadedPreset::Single(Box::new(p)))
        .map_err(|e| e.to_string()),

        #[cfg(feature = "preset-cy1-plate-128")]
        "cy1_plate_128" => CymbalPreset::from_memory_embedded(
            Some(include_str!("../../../presets/cy1_plate_128.json")),
            (
                include_str!("../../../assets/modes/cy1_plate_128.cmym.json"),
                include_bytes!("../../../assets/modes/cy1_plate_128.cmym.bin"),
            ),
            None,
            None,
        )
        .map(|p| LoadedPreset::Single(Box::new(p)))
        .map_err(|e| e.to_string()),

        #[cfg(feature = "preset-cy3-classic-ride")]
        "cy3_classic_ride" => {
            let nl = {
                #[cfg(feature = "include-sav")]
                {
                    Some((
                        include_str!("../../../assets/nonlinear/cy3_classic_ride.cmyn.json"),
                        include_bytes!("../../../assets/nonlinear/cy3_classic_ride.cmyn.bin")
                            .as_slice(),
                    ))
                }
                #[cfg(not(feature = "include-sav"))]
                {
                    None
                }
            };
            CymbalPreset::from_memory_embedded(
                Some(include_str!("../../../presets/cy3_classic_ride.json")),
                (
                    include_str!("../../../assets/modes/cy3_classic_ride.cmym.json"),
                    include_bytes!("../../../assets/modes/cy3_classic_ride.cmym.bin"),
                ),
                Some((
                    include_str!("../../../assets/modes/cy3_classic_ride_base.cmym.json"),
                    include_bytes!("../../../assets/modes/cy3_classic_ride_base.cmym.bin"),
                )),
                nl,
            )
            .map(|p| LoadedPreset::Single(Box::new(p)))
            .map_err(|e| e.to_string())
        }

        #[cfg(feature = "preset-cy4-natural-ride")]
        "cy4_natural_ride" => {
            let nl = {
                #[cfg(feature = "include-sav")]
                {
                    Some((
                        include_str!("../../../assets/nonlinear/cy4_natural_ride.cmyn.json"),
                        include_bytes!("../../../assets/nonlinear/cy4_natural_ride.cmyn.bin")
                            .as_slice(),
                    ))
                }
                #[cfg(not(feature = "include-sav"))]
                {
                    None
                }
            };
            CymbalPreset::from_memory_embedded(
                Some(include_str!("../../../presets/cy4_natural_ride.json")),
                (
                    include_str!("../../../assets/modes/cy4_natural_ride.cmym.json"),
                    include_bytes!("../../../assets/modes/cy4_natural_ride.cmym.bin"),
                ),
                Some((
                    include_str!("../../../assets/modes/cy4_natural_ride_base.cmym.json"),
                    include_bytes!("../../../assets/modes/cy4_natural_ride_base.cmym.bin"),
                )),
                nl,
            )
            .map(|p| LoadedPreset::Single(Box::new(p)))
            .map_err(|e| e.to_string())
        }

        #[cfg(feature = "preset-cy5-bright-ride")]
        "cy5_bright_ride" => CymbalPreset::from_memory_embedded(
            Some(include_str!("../../../presets/cy5_bright_ride.json")),
            (
                include_str!("../../../assets/modes/cy5_bright_ride.cmym.json"),
                include_bytes!("../../../assets/modes/cy5_bright_ride.cmym.bin"),
            ),
            Some((
                include_str!("../../../assets/modes/cy5_bright_ride_base.cmym.json"),
                include_bytes!("../../../assets/modes/cy5_bright_ride_base.cmym.bin"),
            )),
            None,
        )
        .map(|p| LoadedPreset::Single(Box::new(p)))
        .map_err(|e| e.to_string()),

        #[cfg(feature = "preset-cy5-crash-16-thin")]
        "cy5_crash_16_thin" => {
            let nl = {
                #[cfg(feature = "include-sav")]
                {
                    Some((
                        include_str!("../../../assets/nonlinear/cy5_crash_16_thin.cmyn.json"),
                        include_bytes!("../../../assets/nonlinear/cy5_crash_16_thin.cmyn.bin")
                            .as_slice(),
                    ))
                }
                #[cfg(not(feature = "include-sav"))]
                {
                    None
                }
            };
            CymbalPreset::from_memory_embedded(
                Some(include_str!("../../../presets/cy5_crash_16_thin.json")),
                (
                    include_str!("../../../assets/modes/cy5_crash_16_thin.cmym.json"),
                    include_bytes!("../../../assets/modes/cy5_crash_16_thin.cmym.bin"),
                ),
                Some((
                    include_str!("../../../assets/modes/cy5_crash_16_thin_base.cmym.json"),
                    include_bytes!("../../../assets/modes/cy5_crash_16_thin_base.cmym.bin"),
                )),
                nl,
            )
            .map(|p| LoadedPreset::Single(Box::new(p)))
            .map_err(|e| e.to_string())
        }

        #[cfg(feature = "preset-cy5-crash-18-medium")]
        "cy5_crash_18_medium" => {
            let nl = {
                #[cfg(feature = "include-sav")]
                {
                    Some((
                        include_str!("../../../assets/nonlinear/cy5_crash_18_medium.cmyn.json"),
                        include_bytes!("../../../assets/nonlinear/cy5_crash_18_medium.cmyn.bin")
                            .as_slice(),
                    ))
                }
                #[cfg(not(feature = "include-sav"))]
                {
                    None
                }
            };
            CymbalPreset::from_memory_embedded(
                Some(include_str!("../../../presets/cy5_crash_18_medium.json")),
                (
                    include_str!("../../../assets/modes/cy5_crash_18_medium.cmym.json"),
                    include_bytes!("../../../assets/modes/cy5_crash_18_medium.cmym.bin"),
                ),
                Some((
                    include_str!("../../../assets/modes/cy5_crash_18_medium_base.cmym.json"),
                    include_bytes!("../../../assets/modes/cy5_crash_18_medium_base.cmym.bin"),
                )),
                nl,
            )
            .map(|p| LoadedPreset::Single(Box::new(p)))
            .map_err(|e| e.to_string())
        }

        #[cfg(feature = "preset-cy5-hihat-14-pair")]
        "cy5_hihat_14_pair" => HiHatPreset::from_memory_embedded(
            include_str!("../../../presets/cy5_hihat_14_pair.json"),
            include_str!("../../../assets/modes/cy5_hihat_14_top.cmym.json"),
            include_bytes!("../../../assets/modes/cy5_hihat_14_top.cmym.bin"),
            include_str!("../../../assets/modes/cy5_hihat_14_bottom.cmym.json"),
            include_bytes!("../../../assets/modes/cy5_hihat_14_bottom.cmym.bin"),
        )
        .map(|p| LoadedPreset::HiHat(Box::new(p)))
        .map_err(|e| e.to_string()),

        other => Err(format!("preset '{other}' is not compiled into this bundle")),
    }
}
