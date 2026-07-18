//! Deterministic initial-population spawning and the shared animal bundle.
//!
//! Every animal — founder or newborn — is assembled by [`animal_bundle`], so
//! the two paths can never drift out of sync on which components an animal must
//! have. Founders differ from newborns only in *how their inputs are chosen*:
//! founders get random genomes and start as fresh adults; newborns inherit a
//! recombined genome and start as juveniles (see `reproduction`).

use std::collections::BTreeMap;

use bevy_ecs::prelude::World;
use glam::Vec2;
use lifesim_behavior::{BrainDrive, Drives, Goal, Memory, Perception, Personality};
use lifesim_biology::{
    Age, Alive, BodyTemperature, EntityRng, Energy, Fertility, Generation, Growth, Hydration,
    Infection, Injury, LifeStage, Metabolism, Phenotype,
};
use lifesim_brain::Brain;
use lifesim_common::{StableId, StableIdAllocator};
use lifesim_genetics::Genome;
use lifesim_species::{Clade, Phylogeny, SpeciationConfig, SpeciesId, SpeciesRegistry};
use lifesim_world::{Position, Velocity};

/// Salt distinguishing the spawn RNG draws from other per-entity RNG uses, so
/// the spawn stream never overlaps a later behavior stream for the same entity.
pub(crate) const SPAWN_SALT: u64 = 0x5EED_0001;

/// Physiological + identity components (a 15-tuple, Bevy's max) ...
type CoreComponents = (
    StableId,
    SpeciesId,
    Genome,
    Phenotype,
    Position,
    Velocity,
    Energy,
    Hydration,
    Metabolism,
    Age,
    LifeStage,
    Growth,
    Fertility,
    EntityRng,
    Alive,
);

/// ... and the behavioral components (mind + brain), nested so the whole animal
/// exceeds the 15-field tuple limit. Nested tuples are still a single `Bundle`.
type BehaviorComponents = (
    Personality,
    Perception,
    Memory,
    Drives,
    Goal,
    Brain,
    BrainDrive,
    BodyTemperature,
    Injury,
    Infection,
);

/// The full component set of a living animal, in one place, so the founder and
/// birth paths share one authoritative definition of what an animal is.
type AnimalBundle = (CoreComponents, BehaviorComponents);

/// Assemble the shared animal bundle. Derived stats come entirely from the
/// `phenotype` and `genome` — nothing here is species-specific. The `brain` is
/// supplied by the caller (built from the genome for founders, inherited from a
/// parent for newborns).
#[allow(clippy::too_many_arguments)]
pub(crate) fn animal_bundle(
    id: StableId,
    species: SpeciesId,
    genome: Genome,
    phenotype: Phenotype,
    pos: Vec2,
    energy_fraction: f32,
    water_fraction: f32,
    age: Age,
    rng: EntityRng,
    brain: Brain,
) -> AnimalBundle {
    (
        (
            id,
            species,
            genome,
            phenotype,
            Position(pos),
            Velocity(Vec2::ZERO),
            Energy::with_fraction(phenotype.max_energy, energy_fraction),
            Hydration::with_fraction(phenotype.max_hydration, water_fraction),
            Metabolism {
                energy_per_second: phenotype.energy_per_second,
                water_per_second: phenotype.water_per_second,
            },
            age,
            LifeStage::for_age(age, &phenotype),
            Growth::for_age(age, &phenotype),
            Fertility::READY,
            rng,
            Alive,
        ),
        (
            Personality::from_genome(&genome),
            Perception::default(),
            Memory::default(),
            Drives::default(),
            Goal::default(),
            brain,
            BrainDrive::default(),
            BodyTemperature::comfortable(),
            Injury::HEALTHY,
            Infection::HEALTHY,
        ),
    )
}

/// One in this many founders starts infected, seeding an initial outbreak.
const FOUNDER_INFECTION_INTERVAL: u32 = 200;

/// Spawn `count` founders into the world at deterministic positions.
///
/// Each founder gets a monotonically allocated [`StableId`], its own
/// [`EntityRng`] derived from `(master_seed, stable_id, SPAWN_SALT)`, a **random
/// genome** (max-variance founder distribution — the raw material selection acts
/// on), a phenotype expressed from that genome, a random position within
/// `extent`, and reserves started at a random fraction so deaths spread out over
/// time. Founders begin life as fresh adults (age = their own maturity) so the
/// population can reproduce from the outset.
///
/// When `speciation` is `Some`, founders also seed the returned [`Phylogeny`]:
/// one root [`Clade`] per archetype (its representative is the archetype's
/// centre), and every founder carries its clade. With `None` the world is
/// exactly as it was before emergent speciation existed — no clades at all. The
/// allocator is always returned so the caller can store it for later births.
pub fn spawn_animals(
    world: &mut World,
    registry: &SpeciesRegistry,
    count: u32,
    master_seed: u64,
    extent: Vec2,
    speciation: Option<SpeciationConfig>,
) -> (StableIdAllocator, Option<Phylogeny>) {
    let mut allocator = StableIdAllocator::new();
    // When speciation is on, build the founding phylogeny alongside the animals.
    // `roots` maps each archetype to the root clade founded for it (BTreeMap so
    // the founding order is deterministic, though founders are visited in id
    // order anyway).
    let mut phylogeny = speciation.map(|_| Phylogeny::new());
    let mut roots: BTreeMap<u32, Clade> = BTreeMap::new();

    // Founders are drawn from the registry's archetypes. If two are present
    // (herbivore, carnivore), most founders are herbivores with a carnivore
    // minority, giving a non-degenerate starting food web; a single-template
    // registry just uses that one.
    const HERBIVORE_SHARE: f32 = 0.85;
    let carnivore_present = registry.len() > 1;

    for i in 0..count {
        let id = allocator.allocate();
        let mut rng = EntityRng::new(master_seed, id.get(), SPAWN_SALT);

        // Assign a species by founder index (deterministic), then sample this
        // individual's genome from that archetype's distribution.
        let species = if carnivore_present && (i as f32) >= count as f32 * HERBIVORE_SHARE {
            SpeciesId(1)
        } else {
            SpeciesId(0)
        };
        let template = registry.get(species).expect("species template");

        // Draw order is fixed (genome, position, reserves, then brain) so the
        // founder is reproducible for a given seed.
        let genome = template.sample_founder(&mut rng.0);
        let phenotype = Phenotype::from_genome(&genome);
        let pos = Vec2::new(rng.0.range_f32(0.0, extent.x), rng.0.range_f32(0.0, extent.y));
        let energy_fraction = rng.0.range_f32(0.5, 1.0);
        let water_fraction = rng.0.range_f32(0.5, 1.0);
        let brain = Brain::from_genome(&genome, &mut rng.0);

        // Start as a just-matured adult so founders are immediately fertile.
        let age = Age(phenotype.maturity);

        let entity = world
            .spawn(animal_bundle(
                id,
                species,
                genome,
                phenotype,
                pos,
                energy_fraction,
                water_fraction,
                age,
                rng,
                brain,
            ))
            .id();

        // Founders are the root of every lineage: generation 0, no parents.
        world.entity_mut(entity).insert(Generation(0));

        // Speciation on: place the founder in its archetype's root clade,
        // founding that clade the first time the archetype is seen.
        if let Some(phylo) = phylogeny.as_mut() {
            let clade = *roots
                .entry(species.0)
                .or_insert_with(|| phylo.found_root(species, template.founder_center, 0));
            world.entity_mut(entity).insert(clade);
        }

        // Seed a small fraction of founders as infected so disease has somewhere
        // to start (deterministic: by founder index).
        if i % FOUNDER_INFECTION_INTERVAL == 0 {
            world
                .entity_mut(entity)
                .insert(Infection { severity: 0.3 });
        }
    }

    (allocator, phylogeny)
}
