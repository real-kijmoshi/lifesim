//! Full, resumable save/restore of a simulation.
//!
//! The `save` crate serializes the ECS-owned world (entities + environment
//! resources) but deliberately knows nothing of the orchestrator's own
//! resources. This module closes that gap: a [`SimSnapshot`] wraps the
//! [`WorldSnapshot`] together with the clock, master seed, and population
//! counters — everything needed to resume a run bit-for-bit.

use bevy_ecs::prelude::World;
use lifesim_save::WorldSnapshot;
use lifesim_species::{Phylogeny, SpeciationConfig};
use serde::{Deserialize, Serialize};

use crate::clock::SimClock;
use crate::population::Population;
use crate::reproduction::MasterSeed;

/// A complete, resumable simulation snapshot: the world plus the simulation's
/// own resources.
///
/// The per-entity `Clade` tags travel inside `world` (the `save` crate captures
/// them); the run-wide speciation state — the [`Phylogeny`] tree and its
/// [`SpeciationConfig`] — lives here, and is `None` on a run with speciation
/// disabled so older saves and the feature-off path are unaffected.
#[derive(Serialize, Deserialize)]
pub struct SimSnapshot {
    world: WorldSnapshot,
    clock: SimClock,
    master_seed: MasterSeed,
    population: Population,
    #[serde(default)]
    phylogeny: Option<Phylogeny>,
    #[serde(default)]
    speciation: Option<SpeciationConfig>,
}

impl SimSnapshot {
    /// Number of entities captured.
    pub fn entity_count(&self) -> usize {
        self.world.entity_count()
    }
}

/// Capture the entire simulation from `world`.
pub fn snapshot_sim(world: &mut World) -> SimSnapshot {
    SimSnapshot {
        world: lifesim_save::snapshot(world),
        clock: *world.resource::<SimClock>(),
        master_seed: *world.resource::<MasterSeed>(),
        population: *world.resource::<Population>(),
        phylogeny: world.get_resource::<Phylogeny>().cloned(),
        speciation: world.get_resource::<SpeciationConfig>().copied(),
    }
}

/// Restore a full simulation snapshot into `world`, replacing its current state.
pub fn restore_sim(world: &mut World, snap: &SimSnapshot) {
    lifesim_save::restore(world, &snap.world);
    world.insert_resource(snap.clock);
    world.insert_resource(snap.master_seed);
    world.insert_resource(snap.population);
    if let Some(phylogeny) = &snap.phylogeny {
        world.insert_resource(phylogeny.clone());
    }
    if let Some(speciation) = snap.speciation {
        world.insert_resource(speciation);
    }
}

/// Serialize a full simulation snapshot to bincode bytes.
pub fn save_sim_bytes(snap: &SimSnapshot) -> Result<Vec<u8>, bincode::Error> {
    bincode::serialize(snap)
}

/// Deserialize a full simulation snapshot from bincode bytes.
pub fn load_sim_bytes(bytes: &[u8]) -> Result<SimSnapshot, bincode::Error> {
    bincode::deserialize(bytes)
}
