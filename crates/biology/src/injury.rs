//! Injuries and healing.
//!
//! Combat (predation) wounds an animal; wounds heal over simulated time at an
//! energy cost, and while present they slow the animal down — so a wounded
//! prey animal is easier to catch again, a feedback that makes predation
//! matter beyond the immediate energy transfer. Severity is a single `[0, 1]`
//! scalar; healing and the mobility penalty are universal physiology, not
//! per-species.

use bevy_ecs::prelude::{Component, Query, With};
use serde::{Deserialize, Serialize};

use crate::needs::Energy;
use crate::systems::Alive;

/// Severity healed per simulated second.
pub const INJURY_HEAL_PER_SECOND: f32 = 0.02;

/// Energy spent per second per unit of injury severity while healing.
pub const INJURY_HEAL_ENERGY_COST: f32 = 5.0;

/// Mobility lost at full severity (speed is multiplied by `1 - this * severity`).
pub const INJURY_MOBILITY_PENALTY: f32 = 0.7;

/// An animal's accumulated wounds, `[0, 1]` (0 = unhurt, 1 = critical).
#[derive(Clone, Copy, Debug, Default, PartialEq, Component, Serialize, Deserialize)]
pub struct Injury {
    /// Wound severity in `[0, 1]`.
    pub severity: f32,
}

impl Injury {
    /// An unhurt animal.
    pub const HEALTHY: Injury = Injury { severity: 0.0 };

    /// Add `amount` of wounding, saturating at 1.
    #[inline]
    pub fn wound(&mut self, amount: f32) {
        self.severity = (self.severity + amount.max(0.0)).clamp(0.0, 1.0);
    }

    /// Movement-speed multiplier from the current wounds (1 when unhurt, down to
    /// `1 - INJURY_MOBILITY_PENALTY` when critical).
    #[inline]
    pub fn mobility(self) -> f32 {
        (1.0 - INJURY_MOBILITY_PENALTY * self.severity).clamp(0.0, 1.0)
    }
}

/// System: heal wounds over time at an energy cost (1 Hz).
///
/// Each wounded animal recovers a little severity per step and pays energy
/// proportional to how hurt it is. Per-entity and order-independent.
pub fn healing_system(mut query: Query<(&mut Injury, &mut Energy), With<Alive>>) {
    const DT_SECONDS: f32 = 1.0;
    for (mut injury, mut energy) in &mut query {
        if injury.severity > 0.0 {
            energy
                .0
                .drain(injury.severity * INJURY_HEAL_ENERGY_COST * DT_SECONDS);
            injury.severity = (injury.severity - INJURY_HEAL_PER_SECOND * DT_SECONDS).max(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::needs::Reserve;
    use bevy_ecs::prelude::*;
    use bevy_ecs::schedule::Schedule;

    #[test]
    fn wound_saturates_and_mobility_falls() {
        let mut injury = Injury::HEALTHY;
        assert_eq!(injury.mobility(), 1.0);
        injury.wound(0.5);
        assert!((injury.mobility() - (1.0 - INJURY_MOBILITY_PENALTY * 0.5)).abs() < 1e-6);
        injury.wound(5.0); // saturates
        assert_eq!(injury.severity, 1.0);
        assert!((injury.mobility() - (1.0 - INJURY_MOBILITY_PENALTY)).abs() < 1e-6);
    }

    #[test]
    fn healing_reduces_severity_and_costs_energy() {
        let mut world = World::new();
        let e = world
            .spawn((
                Injury { severity: 0.5 },
                Energy(Reserve::full(100.0)),
                Alive,
            ))
            .id();
        let before = world.get::<Energy>(e).unwrap().0.current();

        let mut sched = Schedule::default();
        sched.add_systems(healing_system);
        sched.run(&mut world);

        let injury = *world.get::<Injury>(e).unwrap();
        assert!(injury.severity < 0.5, "severity should decrease");
        assert!(world.get::<Energy>(e).unwrap().0.current() < before, "healing costs energy");
    }
}
