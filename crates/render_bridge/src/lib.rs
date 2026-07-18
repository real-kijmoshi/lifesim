//! Read-only ECS-to-render snapshot adapter.
//!
//! A viewer must never touch simulation state directly — it only *reads* a
//! per-frame projection and sends intent back through a command channel. This
//! crate is the read half: it flattens the living animals and corpses into a
//! plain [`WorldView`] of [`EntitySnapshot`]s carrying just what a renderer
//! needs (position + genome-derived visual traits), decoupled from the ECS.
//!
//! The snapshot is ordered by [`StableId`] so a given world always projects to
//! the same sequence — stable for diffing, testing, and deterministic draw
//! order.

use bevy_ecs::prelude::{Entity, With, World};
use glam::Vec2;
use lifesim_biology::{Alive, Corpse, Energy, Generation, Phenotype};
use lifesim_common::StableId;
use lifesim_species::{Clade, SpeciesId};
use lifesim_world::Position;

mod view;
pub use view::{
    clade_color, entity_color, find_entity, pick_nearest, species_color, vegetation_color, Rgba,
};

/// A single entity as a renderer sees it: where it is and how to draw it, all
/// derived read-only from simulation components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntitySnapshot {
    /// Durable id, so the viewer can track an individual across frames.
    pub stable_id: u64,
    /// Species cohort (a viewer might tint by species).
    pub species: u32,
    /// World-space position.
    pub position: Vec2,
    /// Body size — a natural draw radius.
    pub body_size: f32,
    /// Diet axis `[0, 1]` (0 herbivore … 1 carnivore) — a natural hue.
    pub carnivory: f32,
    /// Camouflage `[0, 1]` — how much it blends in.
    pub camouflage: f32,
    /// Energy as a fraction of capacity `[0, 1]` — a natural brightness/health
    /// cue. Zero for corpses.
    pub energy_fraction: f32,
    /// Generations from the founders.
    pub generation: u32,
    /// Emergent species id, if speciation is enabled — lets a viewer tint each
    /// individual by the species it actually belongs to rather than its founding
    /// archetype. `None` on runs with speciation off.
    pub clade: Option<u32>,
    /// Whether the entity is a living animal (`true`) or a corpse (`false`).
    pub alive: bool,
}

/// A whole-frame read-only projection of the world for rendering.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorldView {
    /// The tick this view was taken at (caller-supplied).
    pub tick: u64,
    /// Every animal and corpse, ordered by [`StableId`].
    pub entities: Vec<EntitySnapshot>,
}

/// Project the world into a [`WorldView`] for frame `tick`.
///
/// Captures both living animals and corpses (which retain their body for
/// scavenging/decay) — they are distinguished by [`EntitySnapshot::alive`].
/// Read-only: it borrows the world immutably in spirit (it only queries) and
/// never mutates anything. Output is sorted by `StableId`.
pub fn snapshot_world(world: &mut World, tick: u64) -> WorldView {
    let mut entities = Vec::new();

    // Animals and corpses share the same identity/spatial/phenotype components;
    // an `Alive` marker (present only on the living) tells them apart.
    let mut q = world.query::<(
        Entity,
        &StableId,
        &SpeciesId,
        &Position,
        &Phenotype,
        Option<&Energy>,
        Option<&Generation>,
        Option<&Clade>,
    )>();
    // Which of those entities are alive? Gather the set first so the projection
    // stays a single pass with no per-entity component lookups.
    let alive: std::collections::HashSet<Entity> = {
        let mut a = world.query_filtered::<Entity, With<Alive>>();
        a.iter(world).collect()
    };
    let corpse: std::collections::HashSet<Entity> = {
        let mut c = world.query_filtered::<Entity, With<Corpse>>();
        c.iter(world).collect()
    };

    for (entity, id, species, pos, phen, energy, generation, clade) in q.iter(world) {
        // Only project simulation animals/corpses (both carry all of the above).
        let is_alive = alive.contains(&entity);
        if !is_alive && !corpse.contains(&entity) {
            continue;
        }
        let energy_fraction = if is_alive {
            energy.map(|e| e.0.ratio()).unwrap_or(0.0)
        } else {
            0.0
        };
        entities.push(EntitySnapshot {
            stable_id: id.0,
            species: species.0,
            position: pos.0,
            body_size: phen.body_size,
            carnivory: phen.carnivory,
            camouflage: phen.camouflage,
            energy_fraction,
            generation: generation.map(|g| g.0).unwrap_or(0),
            clade: clade.map(|c| c.0),
            alive: is_alive,
        });
    }

    entities.sort_by_key(|e| e.stable_id);
    WorldView { tick, entities }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lifesim_genetics::{GeneId, Genome};

    #[test]
    fn projects_animals_and_corpses_in_stable_id_order() {
        let mut world = World::new();

        // A living carnivore (id 2) and a herbivore (id 0), plus a corpse (id 1).
        let mut carn = Genome::uniform(0.5);
        carn.set(GeneId::Carnivory, 0.9);
        let carn_phen = Phenotype::from_genome(&carn);
        world.spawn((
            StableId(2),
            SpeciesId(1),
            Position(Vec2::new(5.0, 6.0)),
            carn_phen,
            Energy::with_fraction(carn_phen.max_energy, 0.5),
            Generation(3),
            Alive,
        ));

        let herb_phen = Phenotype::from_genome(&Genome::uniform(0.5));
        world.spawn((
            StableId(0),
            SpeciesId(0),
            Position(Vec2::new(1.0, 2.0)),
            herb_phen,
            Energy::with_fraction(herb_phen.max_energy, 1.0),
            Generation(0),
            Alive,
        ));

        world.spawn((
            StableId(1),
            SpeciesId(0),
            Position(Vec2::new(3.0, 4.0)),
            herb_phen,
            Energy::with_fraction(herb_phen.max_energy, 0.0),
            Generation(1),
            Corpse { biomass: 10.0 },
        ));

        let view = snapshot_world(&mut world, 123);
        assert_eq!(view.tick, 123);
        assert_eq!(view.entities.len(), 3);
        // Ordered by StableId: 0, 1, 2.
        assert_eq!(view.entities.iter().map(|e| e.stable_id).collect::<Vec<_>>(), vec![0, 1, 2]);

        let corpse = &view.entities[1];
        assert!(!corpse.alive, "id 1 is a corpse");
        assert_eq!(corpse.energy_fraction, 0.0);

        let carnivore = &view.entities[2];
        assert!(carnivore.alive);
        assert_eq!(carnivore.species, 1);
        assert!((carnivore.carnivory - 0.9).abs() < 1e-6);
        assert!((carnivore.energy_fraction - 0.5).abs() < 1e-6);
        assert_eq!(carnivore.generation, 3);
    }
}
