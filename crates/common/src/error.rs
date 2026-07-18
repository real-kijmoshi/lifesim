//! Shared error type for fallible simulation operations (I/O, save/load, config).

use thiserror::Error;

/// Errors surfaced by simulation infrastructure.
///
/// Per-tick simulation logic is intentionally infallible (it never allocates or
/// does I/O), so this type is used at the edges: loading config, saving and
/// restoring worlds, and setup.
#[derive(Debug, Error)]
pub enum SimError {
    /// An underlying I/O failure (reading or writing a save file, etc.).
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// A save could not be (de)serialized.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// A save file's version or schema is not understood by this build.
    #[error("incompatible save: {0}")]
    IncompatibleSave(String),

    /// Any other setup/configuration failure.
    #[error("{0}")]
    Other(String),
}

/// Convenience alias for results carrying a [`SimError`].
pub type SimResult<T> = Result<T, SimError>;
