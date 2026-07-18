//! Population census: a cheap periodic headcount for reporting and tests.

use bevy_ecs::prelude::{Query, ResMut, Resource, With};
use lifesim_biology::{Alive, Corpse};
use serde::{Deserialize, Serialize};

/// Current population counts, refreshed by [`census_system`].
#[derive(Clone, Copy, Debug, Default, Resource, Serialize, Deserialize)]
pub struct Population {
    /// Number of living animals.
    pub alive: u32,
    /// Number of corpses present.
    pub corpses: u32,
    /// Cumulative number of animals ever born (not reset by the census). A
    /// nonzero value is proof the reproduction pipeline ran.
    pub births: u32,
    /// Deepest generation reached by any animal born so far (founders are 0).
    /// Bookkeeping only — evolution itself is the continuous byproduct of who
    /// reproduces, not anything this counter drives.
    pub max_generation: u32,
}

/// System: recount living animals and corpses into [`Population`].
///
/// Scheduled at 1 Hz — this is reporting metadata, not simulation state, so it
/// does not need to run every tick.
pub fn census_system(
    alive: Query<(), With<Alive>>,
    corpses: Query<(), With<Corpse>>,
    mut population: ResMut<Population>,
) {
    population.alive = alive.iter().count() as u32;
    population.corpses = corpses.iter().count() as u32;
}
