//! Shared primitives for LifeSim: simulation time, stable identity, errors, and
//! logging setup.
//!
//! Everything here is intentionally tiny and dependency-light so that every
//! other crate can depend on it without pulling in the ECS or the renderer.

mod error;
mod ids;
mod time;

pub use error::{SimError, SimResult};
pub use ids::{StableId, StableIdAllocator};
pub use time::{SimTick, SimTime, TICKS_PER_SECOND};

/// Initialize a default `tracing` subscriber for logs.
///
/// Safe to call more than once (subsequent calls are no-ops), which keeps tests
/// and multiple binaries from panicking on a double-init.
pub fn init_logging() {
    let _ = tracing_subscriber::fmt()
        .with_target(false)
        .try_init();
}
