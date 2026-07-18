//! Phenotype: the concrete, expressed traits an animal derives from its genome.
//!
//! This is the *single* place a normalized [`Genome`] becomes real numbers —
//! metabolic rates, capacities, ranges, life-history timings. The mapping is a
//! pure function of the genome and a fixed table of trait ranges; it never
//! branches on species. Two individuals with the same genes get the same
//! phenotype, and a "species" is simply a cluster of genomes that happen to
//! express similar phenotypes. This is what keeps the promise that nothing is
//! hardcoded per species: change a gene and the body changes, everywhere,
//! through this one function.
//!
//! The neutral genome ([`Gene`] midpoint `0.5` across the board) is calibrated
//! to reproduce the Phase 2 "generic animal" (≈100 energy/water capacity,
//! ≈1.0/1.2 per-second drain), so existing survival dynamics carry over while
//! variation now spreads individuals around that center.
//!
//! [`Gene`]: lifesim_genetics::Gene

use bevy_ecs::prelude::Component;
use lifesim_common::SimTick;
use lifesim_genetics::{GeneId, Genome};
use lifesim_math::lerp;
use serde::{Deserialize, Serialize};

// --- Trait ranges. Each maps a gene's [0, 1] to a real-world interval. Chosen
// so the midpoint genome matches the Phase 2 generic animal; documented here so
// the whole phenotype table is auditable in one place. ---

/// Relative body size at gene 0.0 / 1.0. Midpoint (0.5) is 1.0 — the reference
/// body that the capacity/rate bases below are quoted against.
const BODY_SIZE: (f32, f32) = (0.5, 1.5);
/// Metabolic efficiency multiplier. Higher = burns faster (shorter fast, but
/// pays off later as capacity for action).
const METABOLIC_RATE: (f32, f32) = (0.7, 1.3);
/// Energy capacity of a reference-size body, before the body-size scale.
const BASE_MAX_ENERGY: f32 = 100.0;
/// Water capacity of a reference-size body, before the body-size scale.
const BASE_MAX_HYDRATION: f32 = 100.0;
/// Energy burned per second by a reference-size body at metabolic rate 1.0.
const BASE_ENERGY_PER_SECOND: f32 = 1.0;
/// Water lost per second by a reference-size body at metabolic rate 1.0.
const BASE_WATER_PER_SECOND: f32 = 1.2;

/// Top movement speed (world units/second). Consumed from Phase 4.
const MAX_SPEED: (f32, f32) = (1.0, 5.0);
/// Physical strength (abstract units). Consumed from Phase 5 predation.
const STRENGTH: (f32, f32) = (0.1, 2.0);
/// Sensory ranges (world units). Consumed from Phase 4 perception.
const SIGHT_RANGE: (f32, f32) = (8.0, 40.0);
const HEARING_RANGE: (f32, f32) = (6.0, 30.0);
const SMELL_RANGE: (f32, f32) = (4.0, 24.0);

/// Maximum lifespan in ticks (60 ticks/sec): ~60 s to ~600 s.
const LIFESPAN_TICKS: (f32, f32) = (3_600.0, 36_000.0);
/// Age of adulthood in ticks. Note the *reversed* range: a higher growth-rate
/// gene means faster maturation, i.e. a *lower* maturity age.
const MATURITY_TICKS: (f32, f32) = (3_000.0, 600.0);
/// Gestation length in ticks, likewise faster with a higher growth-rate gene.
const GESTATION_TICKS: (f32, f32) = (1_800.0, 300.0);
/// Working-memory capacity (slots). Consumed from Phase 4.
const MEMORY_CAPACITY: (f32, f32) = (4.0, 32.0);

#[inline]
fn map(range: (f32, f32), t: f32) -> f32 {
    lerp(range.0, range.1, t)
}

/// The expressed traits of one individual, computed once from its [`Genome`].
///
/// Held as a `Copy` [`Component`] so systems read derived stats without
/// recomputing the mapping every tick. It is *derived state*: the authoritative
/// data is the genome, and a phenotype can always be rebuilt with
/// [`Phenotype::from_genome`].
#[derive(Clone, Copy, Debug, PartialEq, Component, Serialize, Deserialize)]
pub struct Phenotype {
    /// Relative body size (reference body = 1.0).
    pub body_size: f32,
    /// Energy reserve capacity.
    pub max_energy: f32,
    /// Hydration reserve capacity.
    pub max_hydration: f32,
    /// Resting energy drain per simulated second.
    pub energy_per_second: f32,
    /// Resting water drain per simulated second.
    pub water_per_second: f32,
    /// Top locomotion speed (world units/second).
    pub max_speed: f32,
    /// Physical strength.
    pub strength: f32,
    /// Visual detection range.
    pub sight_range: f32,
    /// Auditory detection range.
    pub hearing_range: f32,
    /// Olfactory detection range.
    pub smell_range: f32,
    /// How well the animal blends in, `[0, 1]`.
    pub camouflage: f32,
    /// Diet on the herbivore↔carnivore axis, `[0, 1]`: 0 grazes vegetation, 1
    /// hunts other animals. Drives predation behavior (Phase 5).
    pub carnivory: f32,
    /// Resistance to disease, `[0, 1]`: lowers infection chance and speeds
    /// recovery (Phase 5).
    pub disease_resistance: f32,
    /// Maximum age before senescence-driven death.
    pub lifespan: SimTick,
    /// Age at which a juvenile becomes a reproductive adult.
    pub maturity: SimTick,
    /// How long a pregnancy lasts.
    pub gestation: SimTick,
    /// Reproductive drive `[0, 1]`: scales mating readiness and fecundity.
    pub fertility: f32,
    /// Working-memory capacity in slots.
    pub memory_capacity: u32,
}

impl Phenotype {
    /// Express a genome into concrete traits. Pure and species-agnostic.
    pub fn from_genome(genome: &Genome) -> Self {
        let body_size = map(BODY_SIZE, genome.value(GeneId::BodySize));
        let metabolic_rate = map(METABOLIC_RATE, genome.value(GeneId::MetabolicRate));

        let lifespan_ticks = map(LIFESPAN_TICKS, genome.value(GeneId::Lifespan));
        // Guarantee maturity strictly precedes death even for pathological gene
        // combinations (short lifespan + slow growth): cap maturity at half of
        // lifespan.
        let maturity_ticks =
            map(MATURITY_TICKS, genome.value(GeneId::GrowthRate)).min(lifespan_ticks * 0.5);
        let gestation_ticks = map(GESTATION_TICKS, genome.value(GeneId::GrowthRate));

        Self {
            body_size,
            max_energy: BASE_MAX_ENERGY * body_size,
            max_hydration: BASE_MAX_HYDRATION * body_size,
            energy_per_second: BASE_ENERGY_PER_SECOND * body_size * metabolic_rate,
            water_per_second: BASE_WATER_PER_SECOND * body_size * metabolic_rate,
            max_speed: map(MAX_SPEED, genome.value(GeneId::MaxSpeed)),
            strength: map(STRENGTH, genome.value(GeneId::Strength)),
            sight_range: map(SIGHT_RANGE, genome.value(GeneId::SightRange)),
            hearing_range: map(HEARING_RANGE, genome.value(GeneId::HearingRange)),
            smell_range: map(SMELL_RANGE, genome.value(GeneId::SmellRange)),
            camouflage: genome.value(GeneId::Camouflage),
            carnivory: genome.value(GeneId::Carnivory),
            disease_resistance: genome.value(GeneId::DiseaseResistance),
            lifespan: SimTick(lifespan_ticks as u64),
            maturity: SimTick(maturity_ticks as u64),
            gestation: SimTick(gestation_ticks as u64),
            fertility: genome.value(GeneId::Fertility),
            memory_capacity: map(MEMORY_CAPACITY, genome.value(GeneId::MemoryCapacity)) as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midpoint_genome_matches_the_generic_animal() {
        // The neutral genome must reproduce the Phase 2 baseline so existing
        // survival behavior is preserved.
        let p = Phenotype::from_genome(&Genome::uniform(0.5));
        assert!((p.body_size - 1.0).abs() < 1e-5);
        assert!((p.max_energy - 100.0).abs() < 1e-3);
        assert!((p.max_hydration - 100.0).abs() < 1e-3);
        assert!((p.energy_per_second - 1.0).abs() < 1e-3);
        assert!((p.water_per_second - 1.2).abs() < 1e-3);
    }

    #[test]
    fn traits_scale_monotonically_with_their_genes() {
        let small = Phenotype::from_genome(&Genome::uniform(0.1));
        let large = Phenotype::from_genome(&Genome::uniform(0.9));
        // Body-size-linked capacities grow with the body-size gene.
        assert!(large.max_energy > small.max_energy);
        assert!(large.max_speed > small.max_speed);
        assert!(large.sight_range > small.sight_range);
        // Higher growth-rate gene => earlier maturity and shorter gestation.
        assert!(large.maturity.0 < small.maturity.0);
        assert!(large.gestation.0 < small.gestation.0);
        // Higher lifespan gene => longer life.
        assert!(large.lifespan.0 > small.lifespan.0);
    }

    #[test]
    fn maturity_always_precedes_death() {
        // Even the worst-case combination (shortest lifespan, slowest growth)
        // must mature before it dies of old age.
        let mut g = Genome::uniform(0.5);
        g.set(GeneId::Lifespan, 0.0); // shortest life
        g.set(GeneId::GrowthRate, 0.0); // slowest maturation
        let p = Phenotype::from_genome(&g);
        assert!(
            p.maturity.0 < p.lifespan.0,
            "maturity {} must be < lifespan {}",
            p.maturity.0,
            p.lifespan.0
        );
    }

    #[test]
    fn phenotype_is_deterministic() {
        let g = Genome::uniform(0.37);
        assert_eq!(Phenotype::from_genome(&g), Phenotype::from_genome(&g));
    }
}
