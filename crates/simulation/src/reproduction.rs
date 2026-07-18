//! Proximity mating and birth — the reproduction pipeline.
//!
//! Reproduction is where genetics enters the live simulation: two nearby,
//! fertile adults conceive an offspring genome (recombined + mutated from the
//! parents), the gestating parent carries it for a genome-derived gestation
//! period, and the birth system then spawns the newborn. Evolution is *not* a
//! separate mechanic bolted on top — it is the emergent consequence of who
//! manages to reproduce.
//!
//! # Determinism
//!
//! Both systems are exclusive (`&mut World`) and follow the project's
//! collect-then-apply rule:
//!
//! 1. Gather the relevant entities into an owned buffer.
//! 2. Sort that buffer by [`StableId`] — never rely on ECS/iteration order.
//! 3. Apply mutations (conception, births, id allocation) in that fixed order.
//!
//! All randomness flows through per-entity [`EntityRng`] streams (the mother's
//! stream for conception; the newborn's derived stream for its placement), so
//! the same seed always produces the same offspring. Pairing itself is a
//! greedy nearest-neighbour match in ascending-[`StableId`] order, so the
//! gestating parent of a pair is always its lower-id member.

use bevy_ecs::prelude::{Entity, Local, Resource, With, World};
use glam::Vec2;
use lifesim_math::SpatialHash;
use lifesim_biology::{
    Age, Alive, EntityRng, Energy, Fertility, Generation, LifeStage, Parentage, Phenotype,
    Pregnancy,
};
use lifesim_brain::Brain;
use lifesim_common::{StableId, StableIdAllocator};
use lifesim_genetics::{breed, mutate, GeneId, Genome};
use lifesim_species::{Clade, Phylogeny, SpeciationConfig, SpeciesId};
use lifesim_world::Position;
use serde::{Deserialize, Serialize};

use crate::clock::SimClock;
use crate::population::Population;
use crate::spawn::{animal_bundle, SPAWN_SALT};

/// Rate at which the mating and birth systems run, in Hz.
pub const REPRODUCTION_HZ: u64 = 1;

/// How close (world units) two adults must be to mate. Around half a chunk, so
/// a thinned-out population can still find partners and recover from a crash
/// instead of being stranded too sparse to breed (mate limitation) while food
/// sits abundant around it. Also the radius newborns are scattered within.
const MATING_RADIUS: f32 = 30.0;

/// An adult must have at least this fraction of its energy reserve to mate —
/// reproduction is a luxury paid for out of surplus, not a death wish.
///
/// Set high on purpose: breeding only on a genuine surplus is the ecosystem's
/// main negative feedback. As a crowd grazes food down, energy reserves fall
/// below this line and reproduction shuts off *before* the population strips its
/// own food base — damping the boom-and-bust into a grazed steady state.
const MIN_REPRO_ENERGY_FRACTION: f32 = 0.7;

/// Energy each partner spends at conception, as a fraction of its own capacity.
const MATING_ENERGY_COST_FRACTION: f32 = 0.05;

/// Energy the gestating parent spends at birth, as a fraction of its capacity.
const BIRTH_ENERGY_COST_FRACTION: f32 = 0.25;

/// Fraction of capacity a newborn starts its reserves at.
const OFFSPRING_START_ENERGY_FRACTION: f32 = 0.6;
const OFFSPRING_START_WATER_FRACTION: f32 = 0.6;

/// Refractory period (ticks) after a birth or successful mating before an
/// animal can mate again. 20 s at 60 ticks/s.
const REPRO_COOLDOWN_TICKS: u64 = 1_200;

/// Short refractory period after a *failed* mating roll, so a low-fertility
/// animal does not re-roll every single reproduction tick. 5 s.
const REPRO_RETRY_COOLDOWN_TICKS: u64 = 300;

/// Extra offspring a maximally-fertile animal adds to the base litter of one.
/// A single birth with one offspring cannot replace two parents over a lifetime
/// once predation, disease and senescence are accounted for, so a species needs
/// litters to persist; how big a litter gets is set by the fertility phenotype.
const MAX_LITTER_BONUS: u32 = 2;

/// Number of offspring one birth delivers, from the mother's fertility
/// phenotype: one, plus up to [`MAX_LITTER_BONUS`] more. Highly fertile lineages
/// are r-strategists (large litters, cheap offspring); low-fertility ones tend
/// toward K-selection — an emergent, evolvable trade-off, never a species label.
fn litter_size(fertility: f32) -> u32 {
    1 + (fertility.clamp(0.0, 1.0) * MAX_LITTER_BONUS as f32).round() as u32
}

/// The run's master seed, exposed as a resource so the birth system can derive
/// each newborn's [`EntityRng`] the same way founders are seeded.
#[derive(Clone, Copy, Debug, Resource, Serialize, Deserialize)]
pub struct MasterSeed(pub u64);

/// A fertile animal considered for mating this tick.
struct Candidate {
    entity: Entity,
    stable_id: StableId,
    pos: Vec2,
    genome: Genome,
    fertility: f32,
}

/// Reusable scratch for [`mating_system`], held in a `Local` so its buffers
/// persist (and stop allocating) across reproduction ticks.
#[derive(Default)]
pub struct MatingScratch {
    candidates: Vec<Candidate>,
    hash: SpatialHash,
    paired: Vec<bool>,
    matings: Vec<(usize, usize)>,
}

/// System: pair nearby fertile adults and conceive offspring.
///
/// Fertile = reproductive life stage, not already pregnant, refractory period
/// elapsed, and energy at or above [`MIN_REPRO_ENERGY_FRACTION`]. Pairs are
/// matched greedily to their nearest eligible neighbour within
/// [`MATING_RADIUS`]; the lower-[`StableId`] member gestates. Conception then
/// succeeds with probability equal to the mother's fertility phenotype.
pub fn mating_system(world: &mut World, mut scratch: Local<MatingScratch>) {
    let current_tick = world.resource::<SimClock>().tick;

    // Assortative mating: when speciation is on, two adults can only breed if
    // their genomes are within the isolation threshold (RMS genetic distance).
    // `None` (feature off) means panmixia — anyone can pair with anyone, exactly
    // as before. Read once; the pairing loop below is otherwise unchanged.
    let isolation_threshold = world
        .get_resource::<SpeciationConfig>()
        .map(|c| c.isolation_threshold);

    // Reused scratch (see MatingScratch): no per-tick heap churn once warmed.
    let MatingScratch { candidates, hash, paired, matings } = &mut *scratch;

    // 1. Gather fertile candidates.
    candidates.clear();
    {
        let mut q = world.query_filtered::<(
            Entity,
            &StableId,
            &Position,
            &LifeStage,
            &Fertility,
            &Energy,
            &Phenotype,
            &Genome,
            Option<&Pregnancy>,
        ), With<Alive>>();
        for (entity, id, pos, stage, fert, energy, phen, genome, preg) in q.iter(world) {
            if stage.is_reproductive()
                && fert.is_ready()
                && preg.is_none()
                && energy.0.ratio() >= MIN_REPRO_ENERGY_FRACTION
            {
                candidates.push(Candidate {
                    entity,
                    stable_id: *id,
                    pos: pos.0,
                    genome: *genome,
                    fertility: phen.fertility,
                });
            }
        }
    }
    if candidates.len() < 2 {
        return;
    }

    // 2. Fixed StableId order for everything that follows. StableIds are
    //    unique, so an unstable sort yields the same order, faster.
    candidates.sort_unstable_by_key(|c| c.stable_id.0);

    // 3. Spatial hash so neighbour search is local, not O(n^2). Candidates are
    //    supplied in ascending-StableId order for deterministic pairing.
    hash.rebuild(MATING_RADIUS, candidates.iter().enumerate().map(|(i, c)| (i, c.pos)));

    // 4. Greedy nearest-neighbour pairing in StableId order.
    paired.clear();
    paired.resize(candidates.len(), false);
    matings.clear();
    for i in 0..candidates.len() {
        if paired[i] {
            continue;
        }
        let origin = candidates[i].pos;
        let origin_genome = candidates[i].genome;
        let mut best: Option<usize> = None;
        let mut best_key = (f32::INFINITY, u64::MAX);
        hash.for_each_neighbor(origin, |j| {
            if j == i || paired[j] {
                return;
            }
            // Reproductive isolation: a genetically incompatible neighbour is
            // not an eligible mate, so the pair is skipped entirely (no effect
            // when speciation is off — `isolation_threshold` is then `None`).
            if let Some(th) = isolation_threshold {
                if origin_genome.distance(&candidates[j].genome) > th {
                    return;
                }
            }
            let d2 = candidates[j].pos.distance_squared(origin);
            if d2 <= MATING_RADIUS * MATING_RADIUS {
                // Nearest wins; ties break on StableId for determinism.
                let key = (d2, candidates[j].stable_id.0);
                if key.0 < best_key.0 || (key.0 == best_key.0 && key.1 < best_key.1) {
                    best_key = key;
                    best = Some(j);
                }
            }
        });
        if let Some(j) = best {
            paired[i] = true;
            paired[j] = true;
            // Lower StableId gestates (that is `i`, since candidates are sorted
            // and any eligible partner is found ahead of `i`).
            let (mother, father) = if candidates[i].stable_id <= candidates[j].stable_id {
                (i, j)
            } else {
                (j, i)
            };
            matings.push((mother, father));
        }
    }

    // 5. Apply conceptions in mother-StableId order (unique keys → unstable OK).
    matings.sort_unstable_by_key(|&(m, _)| candidates[m].stable_id.0);
    for (mi, fi) in matings.iter().copied() {
        let mother_entity = candidates[mi].entity;
        let father_entity = candidates[fi].entity;
        let mother_genome = candidates[mi].genome;
        let father_genome = candidates[fi].genome;
        let father_stable_id = candidates[fi].stable_id;
        let fertility = candidates[mi].fertility;

        // Conception roll and recombination both draw from the mother's stream,
        // in fixed order — deterministic given the mother-ordered apply loop.
        let conceived = {
            let mut rng = world.get_mut::<EntityRng>(mother_entity).expect("mother rng");
            if rng.0.chance(fertility) {
                Some(breed(&mother_genome, &father_genome, &mut rng.0))
            } else {
                None
            }
        };

        match conceived {
            Some(offspring) => {
                let mother_phen = *world.get::<Phenotype>(mother_entity).expect("phenotype");
                let due = current_tick.plus(mother_phen.gestation.0);

                drain_energy(
                    world,
                    mother_entity,
                    MATING_ENERGY_COST_FRACTION * mother_phen.max_energy,
                );
                if let Some(father_max) = world.get::<Phenotype>(father_entity).map(|p| p.max_energy)
                {
                    drain_energy(world, father_entity, MATING_ENERGY_COST_FRACTION * father_max);
                }
                // Mother is occupied through gestation + recovery; father just
                // recovers.
                set_cooldown(world, mother_entity, mother_phen.gestation.0 + REPRO_COOLDOWN_TICKS);
                set_cooldown(world, father_entity, REPRO_COOLDOWN_TICKS);

                world.entity_mut(mother_entity).insert(Pregnancy {
                    offspring,
                    father: father_stable_id,
                    due,
                });
            }
            None => {
                // Failed roll: brief cooldown so we do not re-roll every tick.
                set_cooldown(world, mother_entity, REPRO_RETRY_COOLDOWN_TICKS);
            }
        }
    }
}

/// A pregnancy ready to deliver this tick.
struct BirthOrder {
    mother_entity: Entity,
    mother_stable_id: StableId,
    mother_generation: Generation,
    father_stable_id: StableId,
    mother_pos: Vec2,
    mother_max_energy: f32,
    mother_brain: Brain,
    species: SpeciesId,
    /// The mother's emergent species, if speciation is on (`None` otherwise).
    mother_clade: Option<Clade>,
    /// The mother's fertility phenotype — sets how many offspring the litter has.
    mother_fertility: f32,
    offspring: Genome,
}

/// System: deliver due pregnancies as newborn entities.
///
/// Collects every living mother whose pregnancy is due, in [`StableId`] order,
/// then allocates each newborn's id and spawns it near its mother. The mother
/// pays a birth energy cost and enters a refractory period. Newborns start as
/// juveniles (see [`animal_bundle`]) and must age to maturity before they can
/// reproduce in turn.
pub fn birth_system(world: &mut World) {
    let current_tick = world.resource::<SimClock>().tick;
    let master_seed = world.resource::<MasterSeed>().0;

    // Threshold for the clade split decision at birth; `None` = speciation off.
    let isolation_threshold = world
        .get_resource::<SpeciationConfig>()
        .map(|c| c.isolation_threshold);

    // 1. Gather due pregnancies (mother must still be alive to give birth).
    let mut births: Vec<BirthOrder> = Vec::new();
    {
        let mut q = world.query_filtered::<(
            Entity,
            &StableId,
            &Generation,
            &Position,
            &SpeciesId,
            &Phenotype,
            &Brain,
            &Pregnancy,
            Option<&Clade>,
        ), With<Alive>>();
        for (entity, id, generation, pos, species, phen, brain, preg, clade) in q.iter(world) {
            if preg.due.0 <= current_tick.0 {
                births.push(BirthOrder {
                    mother_entity: entity,
                    mother_stable_id: *id,
                    mother_generation: *generation,
                    father_stable_id: preg.father,
                    mother_pos: pos.0,
                    mother_max_energy: phen.max_energy,
                    mother_brain: *brain,
                    species: *species,
                    mother_clade: clade.copied(),
                    mother_fertility: phen.fertility,
                    offspring: preg.offspring,
                });
            }
        }
    }
    if births.is_empty() {
        return;
    }

    // 2. Deliver in mother-StableId order so id allocation is deterministic.
    //    Mother StableIds are unique, so an unstable sort keeps that order.
    births.sort_unstable_by_key(|b| b.mother_stable_id.0);

    let mut born = 0u32;
    let mut max_generation = 0u32;
    for b in &births {
        // The litter's size comes from the mother's fertility phenotype.
        let litter = litter_size(b.mother_fertility);
        for k in 0..litter {
            let child_id = world.resource_mut::<StableIdAllocator>().allocate();
            let mut rng = EntityRng::new(master_seed, child_id.get(), SPAWN_SALT);

            // The litter shares one conceived (recombined) genome; every sibling
            // past the first is nudged by its own mutation, so a litter is
            // genetically varied rather than identical clones. Fixed per-child
            // draw order: (sibling mutation), brain inheritance, then placement.
            let mut child_genome = b.offspring;
            if k > 0 {
                mutate(&mut child_genome, &mut rng.0);
            }
            let phenotype = Phenotype::from_genome(&child_genome);
            // The newborn inherits its mother's brain, mutated at its own genome's
            // mutation rate — so learned-topology (weights + structure) evolves.
            let brain = b
                .mother_brain
                .inherit(child_genome.value(GeneId::MutationRate), &mut rng.0);
            // Scatter the newborn within the mating radius of its mother.
            let angle = rng.0.next_f32() * std::f32::consts::TAU;
            let dist = rng.0.range_f32(0.0, MATING_RADIUS);
            let pos = b.mother_pos + Vec2::new(angle.cos(), angle.sin()) * dist;

            let child_generation = b.mother_generation.child();
            let child = world
                .spawn(animal_bundle(
                    child_id,
                    b.species,
                    child_genome,
                    phenotype,
                    pos,
                    OFFSPRING_START_ENERGY_FRACTION,
                    OFFSPRING_START_WATER_FRACTION,
                    Age::NEWBORN,
                    rng,
                    brain,
                ))
                .id();
            // Lineage: record the newborn's generation and its parents by StableId.
            world.entity_mut(child).insert((
                child_generation,
                Parentage {
                    mother: b.mother_stable_id,
                    father: b.father_stable_id,
                    birth_tick: current_tick,
                },
            ));
            max_generation = max_generation.max(child_generation.0);

            // Emergent species: the newborn joins its mother's clade, or founds a
            // child clade if it has diverged past the isolation threshold. Births
            // (and, within each, littermates) are delivered in a fixed order, so
            // any new clade ids are allocated deterministically.
            if let (Some(th), Some(mother_clade)) = (isolation_threshold, b.mother_clade) {
                let clade = world.resource_mut::<Phylogeny>().assign(
                    mother_clade,
                    &child_genome,
                    th,
                    current_tick.0,
                );
                world.entity_mut(child).insert(clade);
            }
            born += 1;
        }

        // The mother pays once per pregnancy, scaled by the litter she bore, then
        // recovers — a bigger litter costs more, a natural brake on runaway
        // fecundity.
        drain_energy(
            world,
            b.mother_entity,
            BIRTH_ENERGY_COST_FRACTION * b.mother_max_energy * (0.5 + 0.5 * litter as f32),
        );
        set_cooldown(world, b.mother_entity, REPRO_COOLDOWN_TICKS);
        world.entity_mut(b.mother_entity).remove::<Pregnancy>();
    }

    let mut population = world.resource_mut::<Population>();
    population.births += born;
    population.max_generation = population.max_generation.max(max_generation);
}

/// Drain an entity's energy reserve by `amount` (no-op if it lacks one).
fn drain_energy(world: &mut World, entity: Entity, amount: f32) {
    if let Some(mut energy) = world.get_mut::<Energy>(entity) {
        energy.0.drain(amount);
    }
}

/// Start an entity's fertility refractory period (no-op if it lacks one).
fn set_cooldown(world: &mut World, entity: Entity, ticks: u64) {
    if let Some(mut fertility) = world.get_mut::<Fertility>(entity) {
        fertility.set_cooldown(ticks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::schedule::Schedule;
    use lifesim_biology::Age;

    /// Spawn one fertile adult with the minimal components `mating_system`
    /// reads. Returns its `Entity`.
    fn spawn_adult(world: &mut World, id: u64, pos: Vec2, mut genome: Genome) -> Entity {
        genome.set(GeneId::Fertility, 1.0); // maximise the conception chance
        let phenotype = Phenotype::from_genome(&genome);
        let age = Age(phenotype.maturity);
        world
            .spawn((
                StableId(id),
                Position(pos),
                genome,
                phenotype,
                Energy::with_fraction(phenotype.max_energy, 0.9),
                Fertility::READY,
                LifeStage::for_age(age, &phenotype),
                EntityRng::new(1, id, 0),
                Alive,
            ))
            .id()
    }

    /// Run one mating tick on two adjacent adults and report whether the
    /// lower-id mother was *paired* (an attempt was made — she is no longer
    /// fertility-ready) and whether she conceived.
    fn mate_once(second: Genome, threshold: Option<f32>) -> (bool, bool) {
        let mut world = World::new();
        world.insert_resource(SimClock::default());
        if let Some(t) = threshold {
            world.insert_resource(SpeciationConfig { isolation_threshold: t });
        }
        let mother = spawn_adult(&mut world, 0, Vec2::new(0.0, 0.0), Genome::uniform(0.2));
        let _father = spawn_adult(&mut world, 1, Vec2::new(2.0, 0.0), second);

        let mut sched = Schedule::default();
        sched.add_systems(mating_system);
        sched.run(&mut world);

        let attempted = !world.get::<Fertility>(mother).unwrap().is_ready();
        let conceived = world.get::<Pregnancy>(mother).is_some();
        (attempted, conceived)
    }

    #[test]
    fn assortative_mating_blocks_genetically_distant_pairs() {
        let threshold = Some(0.22);

        // Distant (uniform 0.2 vs 0.9, distance 0.7 >> 0.22): never even paired,
        // so the mother stays fertility-ready and no one conceives.
        let (attempted, conceived) = mate_once(Genome::uniform(0.9), threshold);
        assert!(!attempted, "a genetically incompatible neighbour must not be courted");
        assert!(!conceived);

        // Compatible (identical genomes, distance 0): the pair is courted — the
        // mother is no longer ready (she either conceived or is on a retry
        // cooldown).
        let (attempted, _) = mate_once(Genome::uniform(0.2), threshold);
        assert!(attempted, "a compatible neighbour should be courted");

        // Speciation off: the same distant pair is courted — panmixia, exactly
        // as before the feature existed.
        let (attempted, _) = mate_once(Genome::uniform(0.9), None);
        assert!(attempted, "with speciation off, genetic distance is irrelevant to mating");
    }
}
