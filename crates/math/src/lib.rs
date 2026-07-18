//! Deterministic math foundation for LifeSim.
//!
//! This crate is the root of the determinism strategy (see the architecture
//! plan): every random decision in the simulation flows through a
//! [`RngStream`] seeded via [`derive_seed`], and any order-sensitive floating
//! point reduction goes through [`KahanSum`] so results do not depend on
//! iteration/thread order.
//!
//! It has no dependency on the ECS or on any other internal crate, so it can be
//! unit-tested in isolation and reused everywhere.

pub use glam;

mod interp;
mod reduce;
mod rng;
mod spatial;

pub use interp::{lerp, smoothstep};
pub use reduce::{kahan_sum, KahanSum};
pub use rng::{derive_seed, RngStream};
pub use spatial::SpatialHash;
