//! Error types for `cymbalium-core`.

use std::fmt;
use std::io;

/// Errors returned by mode loading, validation, DSP rendering, or WAV export.
#[derive(Debug)]
pub enum CymbaliumError {
    /// Underlying filesystem or stream I/O error.
    Io(io::Error),
    /// Malformed JSON manifest, preset, or event file.
    Json(String),
    /// Mode bank binary or manifest format / bounds / integrity validation error.
    InvalidModeData(String),
    /// Invalid synthesis parameter (e.g. non-finite value, out-of-range sample rate or strike).
    InvalidParameter(String),
    /// Requested feature is outside the currently implemented phase and explicitly rejected.
    UnsupportedFeature(String),
}

impl fmt::Display for CymbaliumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Json(msg) => write!(f, "JSON error: {msg}"),
            Self::InvalidModeData(msg) => write!(f, "Invalid mode data: {msg}"),
            Self::InvalidParameter(msg) => write!(f, "Invalid parameter: {msg}"),
            Self::UnsupportedFeature(msg) => write!(f, "Unsupported feature: {msg}"),
        }
    }
}

impl std::error::Error for CymbaliumError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for CymbaliumError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// Convenience result alias for `cymbalium-core`.
pub type Result<T> = std::result::Result<T, CymbaliumError>;
