//! Ecosystem dynamics: vegetation growth and the matter cycle.
//!
//! Phase 1 grew vegetation logistically toward a fixed capacity. Phase 5 closes
//! the matter loop: dead animals ([`Corpse`]) decay, returning their biomass to
//! their chunk's [`nutrient_pool`], and vegetation growth draws that pool back
//! into standing biomass. Matter therefore flows plant → herbivore → corpse →
//! soil → plant without being created or destroyed, which the
//! `nutrient_cycle_conserves_mass` test checks directly.
//!
//! [`nutrient_pool`]: lifesim_world::ChunkResources::nutrient_pool
//! [`Corpse`]: lifesim_biology::Corpse

use bevy_ecs::prelude::{Entity, Local, Query, Res, ResMut, With, World};
use lifesim_biology::{Alive, BodyTemperature, Corpse, Energy, Hydration, Metabolism, Phenotype};
use lifesim_common::StableId;
use lifesim_weather::WeatherState;
use lifesim_world::{ChunkGrid, Position};
use rayon::prelude::*;

/// Intrinsic vegetation growth rate per second (logistic `r`). Chosen so a
/// grazed-down chunk recovers on roughly the timescale a herd moves on and
/// returns, so grazing settles into a steady state instead of stripping the map
/// faster than it can regrow.
pub const VEGETATION_GROWTH_RATE: f32 = 0.12;

/// Maximum mass of soil nutrients a chunk converts back into standing biomass
/// per second (uptake). Lets a grazed-down chunk recover faster where corpses
/// have enriched the soil.
pub const NUTRIENT_UPTAKE_PER_SECOND: f32 = 5.0;

/// Fraction of a corpse's remaining biomass returned to the soil per second.
pub const CORPSE_DECAY_PER_SECOND: f32 = 0.05;

/// Below this remaining biomass a corpse is fully decayed and despawned.
pub const CORPSE_MIN_BIOMASS: f32 = 0.01;

/// Advance a single biomass value one logistic step.
///
/// `dt` is the elapsed time in seconds, `rate` the intrinsic growth rate, and
/// `favorability` a `[0, 1]` environmental multiplier (climate/season). The
/// result is clamped to `[0, capacity]`. Pure, for isolated unit-testing.
#[inline]
pub fn logistic_step(biomass: f32, capacity: f32, rate: f32, favorability: f32, dt: f32) -> f32 {
    if capacity <= 0.0 {
        return 0.0;
    }
    let effective_rate = rate * favorability;
    let delta = effective_rate * biomass * (1.0 - biomass / capacity) * dt;
    (biomass + delta).clamp(0.0, capacity)
}

/// System: grow vegetation in every active chunk by one 1 Hz step.
///
/// Each chunk first grows logistically toward its capacity, then takes up soil
/// nutrients (converting [`nutrient_pool`] mass into standing biomass, bounded
/// by the remaining headroom to capacity). Iteration is parallelized across
/// chunks with `rayon`; each chunk's update depends only on its own state, so
/// the result is identical regardless of thread scheduling.
///
/// [`nutrient_pool`]: lifesim_world::ChunkResources::nutrient_pool
pub fn vegetation_growth_system(mut grid: ResMut<ChunkGrid>, weather: Res<WeatherState>) {
    let favorability = weather.growth_favorability.clamp(0.0, 1.0);
    const DT_SECONDS: f32 = 1.0;

    grid.chunks_mut().par_iter_mut().for_each(|chunk| {
        if !chunk.state.active {
            return;
        }
        let r = &mut chunk.resources;
        let grown = logistic_step(
            r.vegetation_biomass,
            r.vegetation_capacity,
            VEGETATION_GROWTH_RATE,
            favorability,
            DT_SECONDS,
        );
        // Nutrient uptake: convert soil nutrients into biomass, up to the
        // headroom below capacity and the per-second uptake cap.
        // All three terms are non-negative (the pool never goes below zero), so
        // the uptake is non-negative without an extra clamp.
        let headroom = (r.vegetation_capacity - grown).max(0.0);
        let uptake = r
            .nutrient_pool
            .min(headroom)
            .min(NUTRIENT_UPTAKE_PER_SECOND * DT_SECONDS);
        r.vegetation_biomass = grown + uptake;
        r.nutrient_pool -= uptake;
    });
}

/// System: stamp the current weather onto every active chunk's environment
/// fields.
///
/// Each chunk's live `temperature` becomes its terrain `base_temperature` plus
/// the global weather `temperature_offset`, and its `humidity` becomes the
/// current weather humidity — so a cold night or a hot summer afternoon shifts
/// every chunk together while preserving the terrain's elevation gradient. The
/// pass is purely per-chunk and order-independent, parallelized with `rayon`.
pub fn weather_apply_system(weather: Res<WeatherState>, mut grid: ResMut<ChunkGrid>) {
    let offset = weather.temperature_offset;
    let humidity = weather.humidity;
    let rainfall = weather.rainfall;
    grid.chunks_mut().par_iter_mut().for_each(|chunk| {
        if !chunk.state.active {
            return;
        }
        let r = &mut chunk.resources;
        r.temperature = r.base_temperature + offset;
        r.humidity = humidity;
        // Rainfall tops standing water up above the terrain baseline; a chunk
        // with no permanent water only holds water while it rains.
        r.water = (r.base_water + WATER_RAINFALL_GAIN * rainfall).clamp(0.0, 1.0);
    });
}

/// How much a full rainfall (intensity 1.0) tops a chunk's standing water up
/// above its terrain baseline.
pub const WATER_RAINFALL_GAIN: f32 = 0.3;

/// Minimum chunk water level at which an animal can drink.
pub const DRINK_MIN_WATER: f32 = 0.05;

/// Multiple of its own metabolic water rate an animal drinks per second when
/// water is fully available — comfortably outpacing thirst, so an animal with
/// reliable water access never dehydrates.
pub const DRINK_RATE_FACTOR: f32 = 5.0;

/// System: living animals drink from the water in their chunk (1 Hz).
///
/// Each animal standing in a chunk whose water exceeds [`DRINK_MIN_WATER`]
/// restores hydration in proportion to its own metabolic water rate (so larger,
/// thirstier animals drink more) and the local water availability. Surface
/// water is treated as renewable (rivers/lakes/rain), so drinking does not
/// deplete the chunk — an animal sustains itself only where water is actually
/// present, which is what ties population range to the water map. Each animal
/// reads shared, immutable chunk data and writes only its own hydration, so the
/// pass is order-independent and deterministic.
pub fn drinking_system(
    grid: Res<ChunkGrid>,
    mut query: Query<(&Position, &Metabolism, &mut Hydration), With<Alive>>,
) {
    const DT_SECONDS: f32 = 1.0;
    for (pos, metabolism, mut hydration) in &mut query {
        let water = grid
            .get(grid.chunk_at(*pos))
            .map(|c| c.resources.water)
            .unwrap_or(0.0);
        if water > DRINK_MIN_WATER {
            hydration
                .0
                .restore(metabolism.water_per_second * DRINK_RATE_FACTOR * water * DT_SECONDS);
        }
    }
}

/// System: decay corpses back into their chunk's soil (1 Hz).
///
/// Exclusive and deterministic: corpses are collected and processed in
/// ascending [`StableId`] order, so the (float) additions to a shared chunk's
/// nutrient pool happen in a fixed order. Each corpse loses a fraction of its
/// biomass, which is added to the nutrient pool of the chunk it lies in; a
/// corpse that has essentially decayed away is despawned. No matter is lost —
/// biomass removed from the corpse equals mass added to the soil.
pub fn corpse_decay_system(
    world: &mut World,
    mut corpses: Local<Vec<(u64, Entity, Position, f32)>>,
) {
    const DT_SECONDS: f32 = 1.0;

    // 1. Gather corpses in a fixed order (reusing the scratch buffer).
    corpses.clear();
    {
        let mut q = world.query_filtered::<(&StableId, Entity, &Position, &Corpse), ()>();
        for (id, entity, pos, corpse) in q.iter(world) {
            corpses.push((id.0, entity, *pos, corpse.biomass));
        }
    }
    if corpses.is_empty() {
        return;
    }
    // StableIds are unique, so an unstable sort gives the same order, faster.
    corpses.sort_unstable_by_key(|c| c.0);

    // 2. Decay each corpse, returning its lost mass to the soil.
    for (_, entity, pos, biomass) in corpses.iter().copied() {
        let released = (biomass * CORPSE_DECAY_PER_SECOND * DT_SECONDS).min(biomass);
        let remaining = biomass - released;

        let coord = world.resource::<ChunkGrid>().chunk_at(pos);
        if let Some(chunk) = world.resource_mut::<ChunkGrid>().get_mut(coord) {
            chunk.resources.nutrient_pool += released;
        }

        if remaining <= CORPSE_MIN_BIOMASS {
            // Fully decayed: return the last scrap of mass and despawn.
            if remaining > 0.0 {
                if let Some(chunk) = world.resource_mut::<ChunkGrid>().get_mut(coord) {
                    chunk.resources.nutrient_pool += remaining;
                }
            }
            world.despawn(entity);
        } else if let Some(mut corpse) = world.get_mut::<Corpse>(entity) {
            corpse.biomass = remaining;
        }
    }
}

/// Base rate (per second, at reference body size) at which body temperature
/// relaxes toward the local ambient. Larger bodies relax more slowly (thermal
/// inertia), so size buys some protection from the cold.
pub const THERMAL_RELAX_BASE: f32 = 0.1;

/// Energy spent per second per degree of thermal stress (holding homeostasis).
pub const THERMAL_STRESS_COST: f32 = 0.5;

/// System: relax body temperature toward local climate and pay for thermal
/// stress (1 Hz).
///
/// Each animal's body temperature drifts toward the temperature of the chunk it
/// stands in (more slowly for larger bodies), and if it ends up outside its
/// comfort band it burns energy to compensate. Each animal reads shared,
/// immutable chunk data and writes only its own components, so the pass is
/// order-independent and deterministic.
pub fn thermoregulation_system(
    grid: Res<ChunkGrid>,
    mut query: Query<(&Position, &Phenotype, &mut BodyTemperature, &mut Energy), With<Alive>>,
) {
    const DT_SECONDS: f32 = 1.0;
    for (pos, phenotype, mut body, mut energy) in &mut query {
        let ambient = grid
            .get(grid.chunk_at(*pos))
            .map(|c| c.resources.temperature)
            .unwrap_or(BodyTemperature::COMFORT_SETPOINT);

        // Larger bodies have more thermal inertia (slower relaxation).
        let relax = (THERMAL_RELAX_BASE / phenotype.body_size.max(0.1)).min(1.0);
        body.celsius += (ambient - body.celsius) * relax * DT_SECONDS;

        let stress = body.thermal_stress();
        if stress > 0.0 {
            energy.0.drain(THERMAL_STRESS_COST * stress * DT_SECONDS);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::prelude::IntoScheduleConfigs;
    use bevy_ecs::schedule::Schedule;
    use glam::Vec2;
    use lifesim_world::WorldConfig;

    fn grid() -> ChunkGrid {
        ChunkGrid::generate(&WorldConfig {
            chunks_x: 8,
            chunks_y: 8,
            chunk_size: 64.0,
            seed: 1,
        })
    }

    #[test]
    fn grows_toward_capacity() {
        let mut b = 10.0;
        for _ in 0..1000 {
            b = logistic_step(b, 100.0, VEGETATION_GROWTH_RATE, 1.0, 1.0);
        }
        assert!(b > 99.0 && b <= 100.0, "biomass={b}");
    }

    #[test]
    fn never_exceeds_capacity() {
        let b = logistic_step(99.9, 100.0, 10.0, 1.0, 1.0);
        assert!(b <= 100.0);
    }

    #[test]
    fn nutrient_uptake_converts_soil_into_biomass() {
        // No logistic growth (favorability 0) isolates uptake.
        let mut world = World::new();
        let mut g = grid();
        let coord = lifesim_world::ChunkCoord::new(0, 0);
        {
            let c = g.get_mut(coord).unwrap();
            c.resources.vegetation_capacity = 1000.0;
            c.resources.vegetation_biomass = 100.0;
            c.resources.nutrient_pool = 50.0;
        }
        world.insert_resource(g);
        world.insert_resource(WeatherState {
            growth_favorability: 0.0,
            ..WeatherState::default()
        });

        let mut sched = Schedule::default();
        sched.add_systems(vegetation_growth_system);
        sched.run(&mut world);

        let c = world.resource::<ChunkGrid>().get(coord).unwrap().resources;
        // Uptake capped at 5/s => +5 biomass, -5 nutrients.
        assert!((c.vegetation_biomass - 105.0).abs() < 1e-3, "biomass={}", c.vegetation_biomass);
        assert!((c.nutrient_pool - 45.0).abs() < 1e-3, "pool={}", c.nutrient_pool);
    }

    #[test]
    fn cold_chunk_cools_the_body_and_drains_energy() {
        use lifesim_genetics::Genome;

        let mut world = World::new();
        let mut g = grid();
        let coord = lifesim_world::ChunkCoord::new(0, 0);
        g.get_mut(coord).unwrap().resources.temperature = -30.0; // frigid
        world.insert_resource(g);

        let phenotype = Phenotype::from_genome(&Genome::uniform(0.5));
        let animal = world
            .spawn((
                Position(Vec2::new(32.0, 32.0)), // chunk (0,0)
                phenotype,
                BodyTemperature::comfortable(),
                Energy::full(phenotype.max_energy),
                Alive,
            ))
            .id();

        let before = world.get::<Energy>(animal).unwrap().0.current();
        let mut sched = Schedule::default();
        sched.add_systems(thermoregulation_system);
        for _ in 0..50 {
            sched.run(&mut world);
        }

        let body = world.get::<BodyTemperature>(animal).unwrap().celsius;
        assert!(body < 0.0, "body should have cooled toward ambient: {body}");
        assert!(
            world.get::<Energy>(animal).unwrap().0.current() < before,
            "cold stress should drain energy"
        );
    }

    #[test]
    fn comfortable_chunk_costs_no_energy() {
        use lifesim_genetics::Genome;

        let mut world = World::new();
        let mut g = grid();
        let coord = lifesim_world::ChunkCoord::new(0, 0);
        g.get_mut(coord).unwrap().resources.temperature = BodyTemperature::COMFORT_SETPOINT;
        world.insert_resource(g);

        let phenotype = Phenotype::from_genome(&Genome::uniform(0.5));
        let animal = world
            .spawn((
                Position(Vec2::new(32.0, 32.0)),
                phenotype,
                BodyTemperature::comfortable(),
                Energy::full(phenotype.max_energy),
                Alive,
            ))
            .id();
        let before = world.get::<Energy>(animal).unwrap().0.current();

        let mut sched = Schedule::default();
        sched.add_systems(thermoregulation_system);
        for _ in 0..50 {
            sched.run(&mut world);
        }
        assert_eq!(
            world.get::<Energy>(animal).unwrap().0.current(),
            before,
            "a comfortable animal spends no thermoregulation energy"
        );
    }

    #[test]
    fn drinking_rehydrates_animals_where_there_is_water() {
        let mut world = World::new();
        let mut g = grid();
        let coord = lifesim_world::ChunkCoord::new(0, 0);
        g.get_mut(coord).unwrap().resources.water = 1.0; // plenty of water
        world.insert_resource(g);

        let animal = world
            .spawn((
                Position(Vec2::new(32.0, 32.0)), // chunk (0,0)
                Metabolism {
                    energy_per_second: 1.0,
                    water_per_second: 1.2,
                },
                Hydration::with_fraction(100.0, 0.2),
                Alive,
            ))
            .id();
        let before = world.get::<Hydration>(animal).unwrap().0.current();

        let mut sched = Schedule::default();
        sched.add_systems(drinking_system);
        sched.run(&mut world);

        assert!(
            world.get::<Hydration>(animal).unwrap().0.current() > before,
            "an animal on water should drink and rehydrate"
        );
    }

    #[test]
    fn a_dry_chunk_offers_no_drink() {
        let mut world = World::new();
        let mut g = grid();
        let coord = lifesim_world::ChunkCoord::new(0, 0);
        g.get_mut(coord).unwrap().resources.water = 0.0; // bone dry
        world.insert_resource(g);

        let animal = world
            .spawn((
                Position(Vec2::new(32.0, 32.0)),
                Metabolism {
                    energy_per_second: 1.0,
                    water_per_second: 1.2,
                },
                Hydration::with_fraction(100.0, 0.2),
                Alive,
            ))
            .id();
        let before = world.get::<Hydration>(animal).unwrap().0.current();

        let mut sched = Schedule::default();
        sched.add_systems(drinking_system);
        sched.run(&mut world);

        assert_eq!(
            world.get::<Hydration>(animal).unwrap().0.current(),
            before,
            "no water means no drink"
        );
    }

    #[test]
    fn closed_matter_loop_conserves_mass() {
        // The full closed loop, with photosynthesis switched off (favorability
        // 0): the only matter movements are corpse -> soil (decay) and soil ->
        // vegetation (uptake). The grand total of standing vegetation + soil
        // nutrients + corpse biomass must be invariant — matter only moves
        // between pools, never created or destroyed.
        let mut world = World::new();
        let mut g = grid();
        let coord = lifesim_world::ChunkCoord::new(1, 1);
        {
            let c = g.get_mut(coord).unwrap();
            c.resources.vegetation_capacity = 1000.0;
            c.resources.vegetation_biomass = 200.0;
            c.resources.nutrient_pool = 40.0;
        }
        world.insert_resource(g);
        world.insert_resource(WeatherState {
            growth_favorability: 0.0,
            ..WeatherState::default()
        });
        let pos = Position(Vec2::new(1.5 * 64.0, 1.5 * 64.0));
        world.spawn((StableId(0), pos, Corpse { biomass: 30.0 }));

        fn total_matter(world: &mut World) -> f64 {
            let pools: f64 = world
                .resource::<ChunkGrid>()
                .chunks()
                .iter()
                .map(|c| c.resources.vegetation_biomass as f64 + c.resources.nutrient_pool as f64)
                .sum();
            let corpses: f64 = world.query::<&Corpse>().iter(world).map(|c| c.biomass as f64).sum();
            pools + corpses
        }

        let before = total_matter(&mut world);
        let mut sched = Schedule::default();
        sched.add_systems((corpse_decay_system, vegetation_growth_system).chain());
        for _ in 0..300 {
            sched.run(&mut world);
        }
        let after = total_matter(&mut world);

        assert!(
            (after - before).abs() < 1e-1,
            "matter not conserved across the closed loop: {before} -> {after}"
        );
        // And the corpse has actually decayed into the pools (the loop ran).
        let corpse_left: f32 = world.query::<&Corpse>().iter(&world).map(|c| c.biomass).sum();
        assert_eq!(corpse_left, 0.0, "the corpse should have fully decayed");
    }

    #[test]
    fn nutrient_cycle_conserves_mass() {
        // A corpse decaying into soil must not create or destroy matter: the
        // total (corpse biomass + chunk nutrient pool) is invariant.
        let mut world = World::new();
        world.insert_resource(grid());
        let pos = Position(Vec2::new(100.0, 100.0));
        world.spawn((StableId(0), pos, Corpse { biomass: 30.0 }));

        let coord = world.resource::<ChunkGrid>().chunk_at(pos);
        let total_before = 30.0
            + world.resource::<ChunkGrid>().get(coord).unwrap().resources.nutrient_pool;

        let mut sched = Schedule::default();
        sched.add_systems(corpse_decay_system);
        for _ in 0..500 {
            sched.run(&mut world);
        }

        let pool = world.resource::<ChunkGrid>().get(coord).unwrap().resources.nutrient_pool;
        // The corpse should be gone, and all its mass now in the soil.
        let corpse_left: f32 = world
            .query::<&Corpse>()
            .iter(&world)
            .map(|c| c.biomass)
            .sum();
        assert_eq!(corpse_left, 0.0, "corpse should have fully decayed");
        assert!((pool - total_before).abs() < 1e-2, "mass not conserved: {pool} vs {total_before}");
    }
}
