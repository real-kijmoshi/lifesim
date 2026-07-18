//! The simulation clock and multi-rate scheduling primitives.

use bevy_ecs::prelude::{Res, ResMut, Resource, SystemSet};
use lifesim_common::SimTick;
use serde::{Deserialize, Serialize};

/// The authoritative simulation clock, advanced once per base tick.
#[derive(Clone, Copy, Debug, Default, Resource, Serialize, Deserialize)]
pub struct SimClock {
    /// The current tick.
    pub tick: SimTick,
}

/// Top-level ordered system sets within a base tick.
///
/// Everything is expressed as ordering between these sets so crates can slot
/// their systems into the right phase without knowing about each other.
#[derive(SystemSet, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SimSet {
    /// Advances [`SimClock`]. Runs first so later sets see the new tick.
    Clock,
    /// Environment updates: vegetation, weather, resource fields.
    Environment,
    /// Animal life-cycle: need decay, aging, death, census.
    Life,
    /// Reproduction: mating and birth. Runs after [`SimSet::Life`] so it acts on
    /// this tick's survivors.
    Reproduction,
    /// Cognition: perceive, decide, and forage. Sets each animal's velocity.
    Behavior,
    /// Steering + integration: separation then movement. Runs last so it applies
    /// the velocity chosen this tick.
    Movement,
}

/// System: advance the clock by one tick.
pub fn advance_clock(mut clock: ResMut<SimClock>) {
    clock.tick.advance();
}

/// Build a run-condition that is true on every `divisor`-th tick.
///
/// This is how sub-base-rate systems are scheduled: 1 Hz vegetation uses a
/// divisor of `TICKS_PER_SECOND`, 0.1 Hz weather uses `10 * TICKS_PER_SECOND`,
/// and so on. A `divisor` of 0 means "never".
pub fn on_every_ticks(divisor: u64) -> impl Fn(Res<SimClock>) -> bool + Clone {
    move |clock: Res<SimClock>| clock.tick.is_multiple_of(divisor)
}
