//! Library error type.

/// Possible errors (no allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Zero width/height, or stride smaller than the width.
    InvalidDimensions,
    /// The buffer is too small for the announced dimensions.
    BufferTooSmall,
    /// Source and destination images do not have the same size.
    DimensionMismatch,
    /// The region of interest exceeds the image bounds.
    OutOfBounds,
    /// A parameter is invalid (zero radius, negative gamma, shift too large…).
    InvalidParameter,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::InvalidDimensions => "invalid dimensions",
            Error::BufferTooSmall => "buffer too small",
            Error::DimensionMismatch => "dimension mismatch",
            Error::OutOfBounds => "region out of bounds",
            Error::InvalidParameter => "invalid parameter",
        })
    }
}

impl core::error::Error for Error {}