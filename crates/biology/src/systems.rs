//! Life-cycle systems: draining needs and dying.

use bevy_ecs::prelude::{Commands, Component, Entity, Query, With};

use crate::lifecycle::Age;
use crate::needs::{Corpse, Energy, Hydration, Metabolism};
use crate::phenotype::Phenotype;

/// Rate at which needs are drained, in Hz. The scheduler (in `simulation`)
/// converts this to a tick divisor.
pub const NEEDS_DECAY_HZ: u64 = 1;

/// Marker for a living animal. Removed on death; its absence is what stops
/// need-decay and (later) behavior from running on corpses.
#[derive(Clone, Copy, Debug, Component)]
pub struct Alive;

/// System: drain each living animal's reserves according to its metabolism.
///
/// Runs at [`NEEDS_DECAY_HZ`], so one invocation represents one simulated
/// second. Each entity's update depends only on its own components, so this is
/// order-independent and safe to parallelize later.
pub fn needs_decay_system(mut query: Query<(&mut Energy, &mut Hydration, &Metabolism), With<Alive>>) {
    const DT_SECONDS: f32 = 1.0;
    for (mut energy, mut hydration, metabolism) in &mut query {
        energy.0.drain(metabolism.energy_per_second * DT_SECONDS);
        hydration.0.drain(metabolism.water_per_second * DT_SECONDS);
    }
}

/// Corpse biomass per unit of body size. A reference-size animal (body_size
/// 1.0) leaves [`CORPSE_BIOMASS_PER_SIZE`] units; larger bodies leave more, so
/// the Phase 5 nutrient cycle inherits the size differences genetics produced.
pub const CORPSE_BIOMASS_PER_SIZE: f32 = 10.0;

/// System: kill animals that have run out of a reserve or of lifespan.
///
/// Death has two causes, both funneled here so there is exactly one place that
/// performs the [`Alive`] → [`Corpse`] transition: exhausting [`Energy`] or
/// [`Hydration`], or reaching the [`Phenotype`]-derived lifespan (senescence).
/// A dead animal loses its [`Alive`] marker and gains a [`Corpse`] (biomass
/// scaled by body size) so its remains persist for scavengers and decay
/// (Phase 5) rather than vanishing. The per-entity transitions are independent,
/// so command-application order does not affect the resulting world state
/// (determinism holds).
pub fn death_system(
    mut commands: Commands,
    query: Query<(Entity, &Energy, &Hydration, &Age, &Phenotype), With<Alive>>,
) {
    for (entity, energy, hydration, age, phenotype) in &query {
        let starved = energy.0.is_empty() || hydration.0.is_empty();
        let old_age = age.ticks() >= phenotype.lifespan.0;
        if starved || old_age {
            commands
                .entity(entity)
                .remove::<Alive>()
                .insert(Corpse {
                    biomass: CORPSE_BIOMASS_PER_SIZE * phenotype.body_size,
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lifecycle::Age;
    use crate::needs::Reserve;
    use crate::phenotype::Phenotype;
    use bevy_ecs::prelude::*;
    use bevy_ecs::schedule::Schedule;
    use lifesim_common::SimTick;
    use lifesim_genetics::Genome;

    fn energy(max: f32, frac: f32) -> Energy {
        Energy(Reserve::fraction(max, frac))
    }
    fn hydration(max: f32, frac: f32) -> Hydration {
        Hydration(Reserve::fraction(max, frac))
    }
    /// A phenotype with a long, fixed lifespan so age never triggers death in
    /// tests that mean to isolate starvation.
    fn long_lived() -> Phenotype {
        let mut p = Phenotype::from_genome(&Genome::uniform(0.5));
        p.lifespan = SimTick(1_000_000);
        p
    }

    #[test]
    fn decay_reduces_reserves() {
        let mut world = World::new();
        let e = world
            .spawn((
                energy(100.0, 1.0),
                hydration(100.0, 1.0),
                Metabolism {
                    energy_per_second: 2.0,
                    water_per_second: 3.0,
                },
                Alive,
            ))
            .id();

        let mut sched = Schedule::default();
        sched.add_systems(needs_decay_system);
        sched.run(&mut world);

        assert_eq!(world.get::<Energy>(e).unwrap().0.current(), 98.0);
        assert_eq!(world.get::<Hydration>(e).unwrap().0.current(), 97.0);
    }

    #[test]
    fn death_transitions_to_corpse() {
        let mut world = World::new();
        let starving = world
            .spawn((
                energy(100.0, 0.0),
                hydration(100.0, 1.0),
                Metabolism {
                    energy_per_second: 1.0,
                    water_per_second: 1.0,
                },
                Age::NEWBORN,
                long_lived(),
                Alive,
            ))
            .id();
        let healthy = world
            .spawn((
                energy(100.0, 1.0),
                hydration(100.0, 1.0),
                Metabolism {
                    energy_per_second: 1.0,
                    water_per_second: 1.0,
                },
                Age::NEWBORN,
                long_lived(),
                Alive,
            ))
            .id();

        let mut sched = Schedule::default();
        sched.add_systems(death_system);
        sched.run(&mut world);

        assert!(world.get::<Alive>(starving).is_none());
        assert!(world.get::<Corpse>(starving).is_some());
        assert!(world.get::<Alive>(healthy).is_some());
        assert!(world.get::<Corpse>(healthy).is_none());
    }

    #[test]
    fn death_from_old_age() {
        // Well-fed, but past its lifespan: senescence still kills it, and the
        // corpse biomass scales with body size.
        let mut world = World::new();
        let mut p = Phenotype::from_genome(&Genome::uniform(0.9)); // large body
        p.lifespan = SimTick(5_000);
        let biomass = CORPSE_BIOMASS_PER_SIZE * p.body_size;
        let old = world
            .spawn((
                energy(100.0, 1.0),
                hydration(100.0, 1.0),
                Metabolism {
                    energy_per_second: 1.0,
                    water_per_second: 1.0,
                },
                Age(SimTick(5_000)),
                p,
                Alive,
            ))
            .id();

        let mut sched = Schedule::default();
        sched.add_systems(death_system);
        sched.run(&mut world);

        assert!(world.get::<Alive>(old).is_none(), "should die of old age");
        let corpse = world.get::<Corpse>(old).expect("corpse");
        assert!((corpse.biomass - biomass).abs() < 1e-4);
    }
}
