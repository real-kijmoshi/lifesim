//! Need reserves and the metabolism that drains them.

use bevy_ecs::prelude::Component;
use serde::{Deserialize, Serialize};

/// A bounded reserve (energy, hydration, ...) with a current and maximum value.
///
/// Kept as a small standalone type so the various need components share
/// behavior (clamping, fractions) without duplicating logic.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reserve {
    current: f32,
    max: f32,
}

impl Reserve {
    /// A full reserve with the given capacity.
    #[inline]
    pub fn full(max: f32) -> Self {
        Self {
            current: max.max(0.0),
            max: max.max(0.0),
        }
    }

    /// A reserve at a given fraction `[0, 1]` of capacity.
    #[inline]
    pub fn fraction(max: f32, fraction: f32) -> Self {
        let max = max.max(0.0);
        Self {
            current: (max * fraction.clamp(0.0, 1.0)).clamp(0.0, max),
            max,
        }
    }

    /// Current value.
    #[inline]
    pub fn current(self) -> f32 {
        self.current
    }

    /// Maximum value.
    #[inline]
    pub fn max(self) -> f32 {
        self.max
    }

    /// Current value as a fraction of capacity, `[0, 1]` (0 if capacity is 0).
    #[inline]
    pub fn ratio(self) -> f32 {
        if self.max <= 0.0 {
            0.0
        } else {
            self.current / self.max
        }
    }

    /// True once the reserve is exhausted.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.current <= 0.0
    }

    /// Drain by `amount` (clamped at 0). Consumption is one-directional here so
    /// no need can be topped up as a side effect of decay.
    #[inline]
    pub fn drain(&mut self, amount: f32) {
        self.current = (self.current - amount.max(0.0)).max(0.0);
    }

    /// Restore by `amount`, saturating at capacity. Used by eating/drinking in
    /// later phases; not called by the decay path.
    #[inline]
    pub fn restore(&mut self, amount: f32) {
        self.current = (self.current + amount.max(0.0)).min(self.max);
    }
}

/// Metabolizable energy reserve. Reaching zero is fatal.
#[derive(Clone, Copy, Debug, Component, Serialize, Deserialize)]
pub struct Energy(pub Reserve);

impl Energy {
    /// A full energy reserve of capacity `max`.
    pub fn full(max: f32) -> Self {
        Self(Reserve::full(max))
    }
    /// An energy reserve at `fraction` of capacity `max`.
    pub fn with_fraction(max: f32, fraction: f32) -> Self {
        Self(Reserve::fraction(max, fraction))
    }
}

/// Body-water reserve. Reaching zero is fatal.
#[derive(Clone, Copy, Debug, Component, Serialize, Deserialize)]
pub struct Hydration(pub Reserve);

impl Hydration {
    /// A full hydration reserve of capacity `max`.
    pub fn full(max: f32) -> Self {
        Self(Reserve::full(max))
    }
    /// A hydration reserve at `fraction` of capacity `max`.
    pub fn with_fraction(max: f32, fraction: f32) -> Self {
        Self(Reserve::fraction(max, fraction))
    }
}

/// The per-second drain an animal's metabolism imposes on its reserves.
///
/// These rates are derived from a species template (and, later, from
/// genome/anatomy) — never hardcoded per species in system code.
#[derive(Clone, Copy, Debug, Component, Serialize, Deserialize)]
pub struct Metabolism {
    /// Energy consumed per simulated second at rest.
    pub energy_per_second: f32,
    /// Water consumed per simulated second at rest.
    pub water_per_second: f32,
}

/// Marks a dead entity's remains. Retains biomass that the (Phase 5) decay and
/// nutrient-cycle systems will return to the soil; kept as an entity rather
/// than despawned so scavengers can find it.
#[derive(Clone, Copy, Debug, Component, Serialize, Deserialize)]
pub struct Corpse {
    /// Remaining biomass available to scavengers/decay.
    pub biomass: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_clamps_at_zero_and_reports_empty() {
        let mut r = Reserve::full(10.0);
        r.drain(3.0);
        assert_eq!(r.current(), 7.0);
        r.drain(100.0);
        assert!(r.is_empty());
        assert_eq!(r.ratio(), 0.0);
    }

    #[test]
    fn restore_saturates_at_capacity() {
        let mut r = Reserve::fraction(10.0, 0.5);
        assert_eq!(r.current(), 5.0);
        r.restore(100.0);
        assert_eq!(r.current(), 10.0);
    }
}
