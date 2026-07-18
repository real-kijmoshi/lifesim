//! Deterministic serialize/deserialize of full world state.
//!
//! [`snapshot`] captures every animal and corpse (all their components) plus the
//! evolving world resources into a plain [`WorldSnapshot`] that serde/bincode can
//! round-trip; [`restore`] rebuilds that state into a world. Entities are keyed
//! by durable [`StableId`], never by Bevy `Entity` handles — so a restored world
//! resumes the *same* simulation even though every entity gets a fresh handle.
//!
//! Simulation-owned resources (the clock, the master seed, population counters)
//! are deliberately *not* here — this crate depends on the data-owning crates,
//! not on the orchestrator. The `simulation` crate wraps a `WorldSnapshot`
//! together with those resources for a complete, resumable save.
//!
//! # Determinism
//!
//! [`snapshot`] emits entities in ascending `StableId` order, and [`restore`]
//! respawns them in that same order, so a save → restore leaves the world in a
//! canonical, reproducible layout. Because all simulation logic is keyed on
//! `StableId` (never on `Entity` index), resuming from a restored world produces
//! bit-identical results to never having interrupted — the property the
//! `simulation` round-trip test checks directly.

use bevy_ecs::prelude::{Entity, World};
use lifesim_behavior::{BrainDrive, Drives, Goal, Memory, Perception, Personality};
use lifesim_biology::{
    Age, Alive, BodyTemperature, Corpse, Energy, EntityRng, Fertility, Generation, Growth,
    Hydration, Infection, Injury, LifeStage, Metabolism, Parentage, Phenotype, Pregnancy,
};
use lifesim_brain::Brain;
use lifesim_common::{StableId, StableIdAllocator};
use lifesim_genetics::Genome;
use lifesim_species::{Clade, SpeciesId};
use lifesim_weather::{Climate, WeatherModel, WeatherState};
use lifesim_world::{ChunkGrid, Position, Velocity};
use serde::{Deserialize, Serialize};

/// One animal or corpse, with every component needed to reconstruct it exactly.
///
/// The core physiological + cognitive components are always present (a corpse
/// keeps them all, minus `Alive`); the four state fields at the end record what
/// varies — whether it is alive, whether it is a corpse, and any pregnancy or
/// parentage.
#[derive(Clone, Serialize, Deserialize)]
pub struct EntityRecord {
    stable_id: StableId,
    species: SpeciesId,
    genome: Genome,
    phenotype: Phenotype,
    position: Position,
    velocity: Velocity,
    energy: Energy,
    hydration: Hydration,
    metabolism: Metabolism,
    age: Age,
    life_stage: LifeStage,
    growth: Growth,
    fertility: Fertility,
    rng: EntityRng,
    generation: Generation,
    personality: Personality,
    perception: Perception,
    memory: Memory,
    drives: Drives,
    goal: Goal,
    brain: Brain,
    brain_drive: BrainDrive,
    body_temperature: BodyTemperature,
    injury: Injury,
    infection: Infection,
    alive: bool,
    corpse: Option<Corpse>,
    pregnancy: Option<Pregnancy>,
    parentage: Option<Parentage>,
    /// Emergent species tag — present only on runs with speciation enabled.
    clade: Option<Clade>,
}

/// A serializable snapshot of the ECS-owned world state: every entity plus the
/// evolving environment resources.
#[derive(Clone, Serialize, Deserialize)]
pub struct WorldSnapshot {
    /// Every animal and corpse, in ascending `StableId` order.
    entities: Vec<EntityRecord>,
    chunk_grid: ChunkGrid,
    weather_model: WeatherModel,
    weather_state: WeatherState,
    climate: Climate,
    allocator: StableIdAllocator,
}

impl WorldSnapshot {
    /// Number of entities captured.
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }
}

/// Capture the world into a [`WorldSnapshot`].
///
/// Reads every entity carrying the full animal component set (living animals and
/// corpses both qualify) and the evolving world resources. Output entities are
/// sorted by `StableId`.
pub fn snapshot(world: &mut World) -> WorldSnapshot {
    let mut entities = Vec::new();
    let mut q = world.query::<(
        Entity,
        (
            &StableId,
            &SpeciesId,
            &Genome,
            &Phenotype,
            &Position,
            &Velocity,
            &Energy,
            &Hydration,
            &Metabolism,
            &Age,
            &LifeStage,
            &Growth,
            &Fertility,
            &EntityRng,
            &Generation,
        ),
        (
            &Personality,
            &Perception,
            &Memory,
            &Drives,
            &Goal,
            &Brain,
            &BrainDrive,
            &BodyTemperature,
            &Injury,
            &Infection,
        ),
        (
            Option<&Alive>,
            Option<&Corpse>,
            Option<&Pregnancy>,
            Option<&Parentage>,
            Option<&Clade>,
        ),
    )>();

    for (_entity, core, mind, state) in q.iter(world) {
        let (
            stable_id,
            species,
            genome,
            phenotype,
            position,
            velocity,
            energy,
            hydration,
            metabolism,
            age,
            life_stage,
            growth,
            fertility,
            rng,
            generation,
        ) = core;
        let (
            personality,
            perception,
            memory,
            drives,
            goal,
            brain,
            brain_drive,
            body_temperature,
            injury,
            infection,
        ) = mind;
        let (alive, corpse, pregnancy, parentage, clade) = state;

        entities.push(EntityRecord {
            stable_id: *stable_id,
            species: *species,
            genome: *genome,
            phenotype: *phenotype,
            position: *position,
            velocity: *velocity,
            energy: *energy,
            hydration: *hydration,
            metabolism: *metabolism,
            age: *age,
            life_stage: *life_stage,
            growth: *growth,
            fertility: *fertility,
            rng: rng.clone(),
            generation: *generation,
            personality: *personality,
            perception: *perception,
            memory: *memory,
            drives: *drives,
            goal: *goal,
            brain: *brain,
            brain_drive: *brain_drive,
            body_temperature: *body_temperature,
            injury: *injury,
            infection: *infection,
            alive: alive.is_some(),
            corpse: corpse.copied(),
            pregnancy: pregnancy.copied(),
            parentage: parentage.copied(),
            clade: clade.copied(),
        });
    }

    entities.sort_by_key(|e| e.stable_id.0);

    WorldSnapshot {
        entities,
        chunk_grid: world.resource::<ChunkGrid>().clone(),
        weather_model: *world.resource::<WeatherModel>(),
        weather_state: *world.resource::<WeatherState>(),
        climate: *world.resource::<Climate>(),
        allocator: world.resource::<StableIdAllocator>().clone(),
    }
}

/// Restore a [`WorldSnapshot`] into `world`, replacing any existing animals,
/// corpses, and environment resources.
///
/// Every current entity carrying a `StableId` is despawned first, then the saved
/// entities are respawned in `StableId` order. Bevy assigns them fresh `Entity`
/// handles, but their `StableId`s — which is what the simulation keys on — are
/// preserved, so the world resumes exactly where it was saved.
pub fn restore(world: &mut World, snap: &WorldSnapshot) {
    // Clear existing animals/corpses.
    let existing: Vec<Entity> = {
        let mut q = world.query::<(Entity, &StableId)>();
        q.iter(world).map(|(e, _)| e).collect()
    };
    for e in existing {
        world.despawn(e);
    }

    // Restore resources.
    world.insert_resource(snap.chunk_grid.clone());
    world.insert_resource(snap.weather_model);
    world.insert_resource(snap.weather_state);
    world.insert_resource(snap.climate);
    world.insert_resource(snap.allocator.clone());

    // Respawn entities in the snapshot's canonical (StableId) order.
    for r in &snap.entities {
        let entity = world
            .spawn((
                (
                    r.stable_id,
                    r.species,
                    r.genome,
                    r.phenotype,
                    r.position,
                    r.velocity,
                    r.energy,
                    r.hydration,
                    r.metabolism,
                    r.age,
                    r.life_stage,
                    r.growth,
                    r.fertility,
                    r.rng.clone(),
                    r.generation,
                ),
                (
                    r.personality,
                    r.perception,
                    r.memory,
                    r.drives,
                    r.goal,
                    r.brain,
                    r.brain_drive,
                    r.body_temperature,
                    r.injury,
                    r.infection,
                ),
            ))
            .id();
        if r.alive {
            world.entity_mut(entity).insert(Alive);
        }
        if let Some(corpse) = r.corpse {
            world.entity_mut(entity).insert(corpse);
        }
        if let Some(pregnancy) = r.pregnancy {
            world.entity_mut(entity).insert(pregnancy);
        }
        if let Some(parentage) = r.parentage {
            world.entity_mut(entity).insert(parentage);
        }
        if let Some(clade) = r.clade {
            world.entity_mut(entity).insert(clade);
        }
    }
}

/// Serialize a snapshot to bincode bytes.
pub fn to_bytes(snap: &WorldSnapshot) -> Result<Vec<u8>, bincode::Error> {
    bincode::serialize(snap)
}

/// Deserialize a snapshot from bincode bytes.
pub fn from_bytes(bytes: &[u8]) -> Result<WorldSnapshot, bincode::Error> {
    bincode::deserialize(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    use lifesim_world::WorldConfig;

    /// Build a tiny world with one hand-placed animal so snapshot/restore can be
    /// exercised without the full simulation crate.
    fn seed_world() -> World {
        let mut world = World::new();
        world.insert_resource(ChunkGrid::generate(&WorldConfig {
            chunks_x: 4,
            chunks_y: 4,
            chunk_size: 64.0,
            seed: 1,
        }));
        world.insert_resource(WeatherModel::default());
        world.insert_resource(WeatherState::default());
        world.insert_resource(Climate::default());
        world.insert_resource(StableIdAllocator::default());

        let genome = Genome::uniform(0.5);
        let phenotype = Phenotype::from_genome(&genome);
        world.spawn((
            (
                StableId(0),
                SpeciesId(0),
                genome,
                phenotype,
                Position(Vec2::new(10.0, 20.0)),
                Velocity(Vec2::ZERO),
                Energy::with_fraction(phenotype.max_energy, 0.7),
                Hydration::with_fraction(phenotype.max_hydration, 0.8),
                Metabolism {
                    energy_per_second: phenotype.energy_per_second,
                    water_per_second: phenotype.water_per_second,
                },
                Age::NEWBORN,
                LifeStage::for_age(Age::NEWBORN, &phenotype),
                Growth::for_age(Age::NEWBORN, &phenotype),
                Fertility::READY,
                EntityRng::new(1, 0, 0),
                Generation(0),
            ),
            (
                Personality::from_genome(&genome),
                Perception::default(),
                Memory::default(),
                Drives::default(),
                Goal::default(),
                Brain::from_genome(&genome, &mut EntityRng::new(1, 0, 1).0),
                BrainDrive::default(),
                BodyTemperature::comfortable(),
                Injury::HEALTHY,
                Infection::HEALTHY,
            ),
        ));
        world
    }

    #[test]
    fn snapshot_then_bincode_roundtrip_preserves_entity_count_and_bytes() {
        let mut world = seed_world();
        let snap = snapshot(&mut world);
        assert_eq!(snap.entity_count(), 1);

        let bytes = to_bytes(&snap).unwrap();
        let restored = from_bytes(&bytes).unwrap();
        assert_eq!(restored.entity_count(), 1);
        // Re-serializing the deserialized snapshot yields identical bytes.
        assert_eq!(to_bytes(&restored).unwrap(), bytes);
    }

    #[test]
    fn restore_reconstructs_entities_and_resources() {
        let mut world = seed_world();
        let snap = snapshot(&mut world);

        // A fresh world with only the resources present.
        let mut fresh = World::new();
        fresh.insert_resource(ChunkGrid::generate(&WorldConfig {
            chunks_x: 4,
            chunks_y: 4,
            chunk_size: 64.0,
            seed: 999, // deliberately different — restore must overwrite it
        }));
        fresh.insert_resource(WeatherModel::default());
        fresh.insert_resource(WeatherState::default());
        fresh.insert_resource(Climate::default());
        fresh.insert_resource(StableIdAllocator::default());

        restore(&mut fresh, &snap);

        // The animal came back with its StableId and position intact.
        let mut q = fresh.query::<(&StableId, &Position, &Generation)>();
        let rows: Vec<_> = q.iter(&fresh).collect();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0 .0, 0);
        assert_eq!(rows[0].1 .0, Vec2::new(10.0, 20.0));

        // Snapshotting the restored world reproduces the original bytes.
        assert_eq!(to_bytes(&snapshot(&mut fresh)).unwrap(), to_bytes(&snap).unwrap());
    }
}
