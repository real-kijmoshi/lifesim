//! Infectious disease state.
//!
//! An [`Infection`] is a single `[0, 1]` severity carried per animal. The
//! *dynamics* — density-driven transmission between nearby animals, recovery,
//! and the energy drain of being ill — live in the `behavior` crate, since they
//! need spatial queries. Susceptibility and recovery are modulated by the
//! `disease_resistance` phenotype, so an epidemic directly selects for
//! resistance without any per-species logic.

use bevy_ecs::prelude::Component;
use serde::{Deserialize, Serialize};

/// An animal's current infection severity, `[0, 1]` (0 = healthy).
#[derive(Clone, Copy, Debug, Default, PartialEq, Component, Serialize, Deserialize)]
pub struct Infection {
    /// Infection severity in `[0, 1]`.
    pub severity: f32,
}

impl Infection {
    /// A healthy (uninfected) animal.
    pub const HEALTHY: Infection = Infection { severity: 0.0 };

    /// Whether the animal is currently infected.
    #[inline]
    pub fn is_infected(self) -> bool {
        self.severity > 0.0
    }
}
