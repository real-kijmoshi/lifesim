//! Biology: needs, metabolism, life-cycle, and per-entity stochastic state.
//!
//! Phase 2 implements the core survival loop: every living animal consumes
//! [`Energy`] and [`Hydration`] via its [`Metabolism`], and dies (transitioning
//! to a [`Corpse`]) when either is exhausted. Nothing recovers for free — that
//! is enforced structurally by only ever *decreasing* needs here; restoration
//! requires eating/drinking (Phase 4).
//!
//! Phase 3 adds the life cycle: a [`Phenotype`] derived from an individual's
//! genome (the one place genes become concrete traits), and age/growth/
//! fertility/pregnancy state advanced by [`aging_system`]. Death now has two
//! causes — starvation and senescence — both handled by [`death_system`].
//!
//! Disease, injuries, and body temperature join in later phases.

mod disease;
mod injury;
mod lifecycle;
mod lineage;
mod needs;
mod phenotype;
mod rng;
mod systems;
mod thermal;

pub use disease::Infection;
pub use injury::{healing_system, Injury, INJURY_MOBILITY_PENALTY};
pub use lifecycle::{
    aging_system, Age, Fertility, Growth, LifeStage, Pregnancy, AGE_STEP_TICKS, AGING_HZ,
    BIRTH_GROWTH_FRACTION, SENESCENCE_FRACTION,
};
pub use lineage::{Generation, Parentage};
pub use needs::{Corpse, Energy, Hydration, Metabolism, Reserve};
pub use phenotype::Phenotype;
pub use thermal::BodyTemperature;
pub use rng::EntityRng;
pub use systems::{
    death_system, needs_decay_system, Alive, CORPSE_BIOMASS_PER_SIZE, NEEDS_DECAY_HZ,
};
