//! Life history: age, growth, maturity, fertility, and pregnancy.
//!
//! These components track where an animal is in its life. All the *timings*
//! (when it matures, how long it gestates, when it dies of old age) come from
//! its [`Phenotype`], which comes from its genome — so life history, like every
//! other trait, is emergent rather than hardcoded.
//!
//! Age is accumulated in ticks by [`aging_system`] rather than read from a
//! global clock, so this crate stays independent of the simulation
//! orchestrator: one aging step adds a fixed number of base ticks.

use bevy_ecs::prelude::{Component, Query, With};
use lifesim_common::{SimTick, StableId, TICKS_PER_SECOND};
use lifesim_genetics::Genome;
use serde::{Deserialize, Serialize};

use crate::phenotype::Phenotype;
use crate::systems::Alive;

/// Rate at which the aging system runs, in Hz.
pub const AGING_HZ: u64 = 1;

/// Ticks of age added per [`aging_system`] step (one simulated second's worth).
pub const AGE_STEP_TICKS: u64 = TICKS_PER_SECOND / AGING_HZ;

/// Growth fraction an animal is born at: newborns are 20% of adult size and
/// grow linearly to full size by maturity.
pub const BIRTH_GROWTH_FRACTION: f32 = 0.2;

/// Fraction of lifespan after which an adult is considered senescent (aged).
pub const SENESCENCE_FRACTION: f32 = 0.85;

/// Accumulated age, in ticks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Component, Serialize, Deserialize)]
pub struct Age(pub SimTick);

impl Age {
    /// A freshly-born animal (age zero).
    pub const NEWBORN: Age = Age(SimTick::ZERO);

    /// Age in ticks.
    #[inline]
    pub fn ticks(self) -> u64 {
        self.0 .0
    }
}

/// Coarse life stage, derived from age relative to the phenotype's maturity and
/// lifespan. Recomputed every aging step by [`aging_system`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Component, Serialize, Deserialize)]
pub enum LifeStage {
    /// Not yet mature; cannot reproduce.
    #[default]
    Juvenile,
    /// Mature and reproductively capable.
    Adult,
    /// Aged: past [`SENESCENCE_FRACTION`] of lifespan, nearing death.
    Senescent,
}

impl LifeStage {
    /// The stage an animal of `age` should be in given its `phenotype`.
    #[inline]
    pub fn for_age(age: Age, phenotype: &Phenotype) -> LifeStage {
        let a = age.ticks();
        if a < phenotype.maturity.0 {
            LifeStage::Juvenile
        } else if a >= (phenotype.lifespan.0 as f32 * SENESCENCE_FRACTION) as u64 {
            LifeStage::Senescent
        } else {
            LifeStage::Adult
        }
    }

    /// Whether an animal in this stage can breed.
    #[inline]
    pub fn is_reproductive(self) -> bool {
        matches!(self, LifeStage::Adult | LifeStage::Senescent)
    }
}

/// Somatic growth: current body size as a fraction `[BIRTH_GROWTH_FRACTION, 1]`
/// of adult size. Reaches 1.0 at maturity and holds there.
#[derive(Clone, Copy, Debug, PartialEq, Component, Serialize, Deserialize)]
pub struct Growth {
    /// Current fraction of adult size.
    pub fraction: f32,
}

impl Growth {
    /// The growth fraction for `age` given the phenotype's maturity.
    #[inline]
    pub fn for_age(age: Age, phenotype: &Phenotype) -> Growth {
        let maturity = phenotype.maturity.0.max(1) as f32;
        let t = age.ticks() as f32 / maturity;
        let fraction =
            (BIRTH_GROWTH_FRACTION + (1.0 - BIRTH_GROWTH_FRACTION) * t).clamp(BIRTH_GROWTH_FRACTION, 1.0);
        Growth { fraction }
    }
}

impl Default for Growth {
    fn default() -> Self {
        Growth {
            fraction: BIRTH_GROWTH_FRACTION,
        }
    }
}

/// Reproductive readiness gate: a post-mating refractory timer.
///
/// An animal is ready to mate only when [`cooldown`](Fertility::cooldown) has
/// elapsed (and it is a reproductive adult with enough energy — checked by the
/// mating system). Giving birth or mating resets the cooldown, spacing out
/// reproduction so it costs time as well as energy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Component, Serialize, Deserialize)]
pub struct Fertility {
    /// Remaining refractory time before the animal can mate again.
    pub cooldown: SimTick,
}

impl Fertility {
    /// A ready-to-mate animal (no cooldown).
    pub const READY: Fertility = Fertility {
        cooldown: SimTick::ZERO,
    };

    /// Whether the refractory period has elapsed.
    #[inline]
    pub fn is_ready(self) -> bool {
        self.cooldown.0 == 0
    }

    /// Start a refractory period of `ticks`.
    #[inline]
    pub fn set_cooldown(&mut self, ticks: u64) {
        self.cooldown = SimTick(ticks);
    }
}

/// An in-progress pregnancy. The gestating parent carries the fully-formed
/// offspring genome (recombined + mutated at conception) until [`due`], when the
/// birth system spawns the newborn.
///
/// [`due`]: Pregnancy::due
#[derive(Clone, Copy, Debug, PartialEq, Component, Serialize, Deserialize)]
pub struct Pregnancy {
    /// The offspring's genome, decided at conception.
    pub offspring: Genome,
    /// The other parent (the gestating parent is the entity that owns this).
    pub father: StableId,
    /// Tick at which the offspring is born.
    pub due: SimTick,
}

/// System: advance age and everything derived from it.
///
/// Runs at [`AGING_HZ`]; each step ages every living animal by
/// [`AGE_STEP_TICKS`], recomputes its life stage and growth fraction from its
/// phenotype, and ticks down its fertility cooldown. Senescence-driven death is
/// handled in [`crate::death_system`] (all death lives in one place); this
/// system only advances state. Each entity depends solely on its own
/// components, so the pass is order-independent.
pub fn aging_system(
    mut query: Query<(&mut Age, &mut LifeStage, &mut Growth, &mut Fertility, &Phenotype), With<Alive>>,
) {
    for (mut age, mut stage, mut growth, mut fertility, phenotype) in &mut query {
        age.0 = age.0.plus(AGE_STEP_TICKS);
        *stage = LifeStage::for_age(*age, phenotype);
        *growth = Growth::for_age(*age, phenotype);
        fertility.cooldown = SimTick(fertility.cooldown.0.saturating_sub(AGE_STEP_TICKS));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::prelude::*;
    use bevy_ecs::schedule::Schedule;
    use lifesim_genetics::{GeneId, Genome};

    fn phenotype_with(maturity: u64, lifespan: u64) -> Phenotype {
        let mut p = Phenotype::from_genome(&Genome::uniform(0.5));
        p.maturity = SimTick(maturity);
        p.lifespan = SimTick(lifespan);
        p
    }

    #[test]
    fn life_stage_transitions_with_age() {
        let p = phenotype_with(1_000, 10_000);
        assert_eq!(LifeStage::for_age(Age(SimTick(0)), &p), LifeStage::Juvenile);
        assert_eq!(LifeStage::for_age(Age(SimTick(1_000)), &p), LifeStage::Adult);
        assert_eq!(LifeStage::for_age(Age(SimTick(5_000)), &p), LifeStage::Adult);
        // 85% of 10_000 = 8_500 -> senescent.
        assert_eq!(LifeStage::for_age(Age(SimTick(9_000)), &p), LifeStage::Senescent);
    }

    #[test]
    fn growth_runs_from_birth_fraction_to_full_at_maturity() {
        let p = phenotype_with(1_000, 10_000);
        assert!((Growth::for_age(Age(SimTick(0)), &p).fraction - BIRTH_GROWTH_FRACTION).abs() < 1e-6);
        assert_eq!(Growth::for_age(Age(SimTick(1_000)), &p).fraction, 1.0);
        // Past maturity it holds at full size.
        assert_eq!(Growth::for_age(Age(SimTick(5_000)), &p).fraction, 1.0);
        // Halfway to maturity, halfway (linearly) through the growth range.
        let mid = Growth::for_age(Age(SimTick(500)), &p).fraction;
        assert!((mid - (BIRTH_GROWTH_FRACTION + (1.0 - BIRTH_GROWTH_FRACTION) * 0.5)).abs() < 1e-6);
    }

    #[test]
    fn aging_system_advances_state_and_drains_cooldown() {
        let mut world = World::new();
        let mut genome = Genome::uniform(0.5);
        // Fast maturity so a few aging steps cross into adulthood.
        genome.set(GeneId::GrowthRate, 1.0);
        let p = Phenotype::from_genome(&genome);
        let e = world
            .spawn((
                Age::NEWBORN,
                LifeStage::Juvenile,
                Growth::default(),
                Fertility {
                    cooldown: SimTick(120),
                },
                p,
                Alive,
            ))
            .id();

        let mut sched = Schedule::default();
        sched.add_systems(aging_system);
        // Run enough 1 Hz steps to pass maturity (600 ticks / 60 = 10 steps).
        for _ in 0..12 {
            sched.run(&mut world);
        }

        let age = *world.get::<Age>(e).unwrap();
        assert_eq!(age.ticks(), 12 * AGE_STEP_TICKS);
        assert_eq!(*world.get::<LifeStage>(e).unwrap(), LifeStage::Adult);
        // Cooldown of 120 ticks drains after 2 steps (2 * 60) to zero.
        assert!(world.get::<Fertility>(e).unwrap().is_ready());
    }
}
