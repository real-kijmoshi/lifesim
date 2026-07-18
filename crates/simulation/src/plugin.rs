//! The `SimulationPlugin` and headless run helpers.

use bevy_app::prelude::{App, Plugin, Update};
use bevy_ecs::prelude::{resource_exists, IntoScheduleConfigs};
use lifesim_behavior::{
    brain_update_system, decide_system, disease_system, forage_system, predation_system,
    sense_system, PredatorSignal, BEHAVIOR_HZ,
};
use lifesim_biology::{
    aging_system, death_system, healing_system, needs_decay_system, NEEDS_DECAY_HZ,
};
use lifesim_common::{SimTick, TICKS_PER_SECOND};
use lifesim_ecosystem::{
    corpse_decay_system, drinking_system, thermoregulation_system, vegetation_growth_system,
    weather_apply_system,
};
use lifesim_physics::{movement_system, separation_system, SEPARATION_HZ};
use lifesim_species::{Phylogeny, SpeciationConfig, SpeciesRegistry};
use lifesim_weather::{sample_weather, Climate, WeatherModel};
use lifesim_world::{ChunkGrid, WorldConfig};

use crate::clock::{advance_clock, on_every_ticks, SimClock, SimSet};
use crate::population::{census_system, Population};
use crate::reproduction::{birth_system, mating_system, MasterSeed, REPRODUCTION_HZ};
use crate::spawn::spawn_animals;
use crate::speciation::{speciation_system, SPECIATION_PERIOD_TICKS};
use crate::weather::weather_update_system;

/// Top-level configuration for a simulation run.
#[derive(Clone, Copy, Debug)]
pub struct SimConfig {
    /// World generation parameters (size + seed).
    pub world: WorldConfig,
    /// Global climate baseline.
    pub climate: Climate,
    /// Number of animals to spawn at startup.
    pub animals: u32,
    /// Master seed for all per-entity RNG streams.
    pub master_seed: u64,
    /// Emergent speciation: `Some` enables reproductive isolation, clade
    /// tracking, and a live [`Phylogeny`]; `None` (the default) leaves the
    /// simulation behaving exactly as it did before the feature — no clades, no
    /// assortative mating, and no speciation resources or system.
    pub speciation: Option<SpeciationConfig>,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            world: WorldConfig::default(),
            climate: Climate::default(),
            animals: 1_000,
            master_seed: 0,
            speciation: None,
        }
    }
}

/// The core simulation plugin: registers resources, the schedule, systems, and
/// the initial population.
///
/// It pulls in no renderer, so an `App` built with only this plugin runs
/// headless. The viewer adds this plugin alongside Bevy's `DefaultPlugins`.
pub struct SimulationPlugin {
    /// Configuration used to generate the initial world and population.
    pub config: SimConfig,
}

impl Plugin for SimulationPlugin {
    fn build(&self, app: &mut App) {
        let grid = ChunkGrid::generate(&self.config.world);
        let extent = grid.extent();
        let registry = SpeciesRegistry::with_archetypes();

        // Spawn the initial population deterministically before the loop starts.
        // When speciation is enabled the founders also seed a phylogeny (one root
        // clade per archetype); otherwise `phylogeny` is `None`.
        let (allocator, phylogeny) = spawn_animals(
            app.world_mut(),
            &registry,
            self.config.animals,
            self.config.master_seed,
            extent,
            self.config.speciation,
        );

        // Install the speciation resources only when the feature is on, so a
        // default run carries no `Phylogeny` and the gated system below never
        // fires — leaving pre-speciation behaviour byte-identical.
        if let (Some(spec), Some(phylo)) = (self.config.speciation, phylogeny) {
            app.insert_resource(spec);
            app.insert_resource(phylo);
        }

        // Vegetation grows at 1 Hz; needs decay + aging + death checks share the
        // "Life" phase, also at 1 Hz. Reproduction, behavior, and steering each
        // run at their own rate; movement integrates every base tick.
        let life_divisor = TICKS_PER_SECOND / NEEDS_DECAY_HZ;
        let repro_divisor = TICKS_PER_SECOND / REPRODUCTION_HZ;
        let behavior_divisor = TICKS_PER_SECOND / BEHAVIOR_HZ;
        let separation_divisor = TICKS_PER_SECOND / SEPARATION_HZ;

        // Weather is a pure function of the tick; start it at the tick-0 sample
        // so any reader before the first update sees a consistent value.
        let weather_model = WeatherModel::default();
        let weather0 = sample_weather(&self.config.climate, &weather_model, SimTick::ZERO);

        app.insert_resource(grid)
            .insert_resource(self.config.climate)
            .insert_resource(weather_model)
            .insert_resource(weather0)
            .insert_resource(registry)
            .insert_resource(allocator)
            .insert_resource(MasterSeed(self.config.master_seed))
            .init_resource::<PredatorSignal>()
            .init_resource::<SimClock>()
            .init_resource::<Population>()
            // Clock -> Environment -> Life -> Reproduction -> Behavior ->
            // Movement, in order, each tick.
            .configure_sets(
                Update,
                (
                    SimSet::Clock,
                    SimSet::Environment,
                    SimSet::Life,
                    SimSet::Reproduction,
                    SimSet::Behavior,
                    SimSet::Movement,
                )
                    .chain(),
            )
            .add_systems(Update, advance_clock.in_set(SimSet::Clock))
            // Recompute the (global, O(1)) weather every tick so growth and
            // temperature always read this tick's value.
            .add_systems(
                Update,
                weather_update_system.in_set(SimSet::Environment),
            )
            .add_systems(
                Update,
                // Stamp weather onto chunk fields, then decay corpses into soil,
                // then grow vegetation (which reads this tick's favorability and
                // takes up the freed nutrients) — the matter loop, at 1 Hz.
                (weather_apply_system, corpse_decay_system, vegetation_growth_system)
                    .chain()
                    .in_set(SimSet::Environment)
                    .after(weather_update_system)
                    .run_if(on_every_ticks(TICKS_PER_SECOND)),
            )
            .add_systems(
                Update,
                // Order matters: drain needs, drink to offset thirst, age, pay
                // thermoregulation, check for death, then count.
                (
                    needs_decay_system,
                    drinking_system,
                    aging_system,
                    thermoregulation_system,
                    healing_system,
                    disease_system,
                    death_system,
                    census_system,
                )
                    .chain()
                    .in_set(SimSet::Life)
                    .run_if(on_every_ticks(life_divisor)),
            )
            .add_systems(
                Update,
                // Conceive, then deliver anything now due.
                (mating_system, birth_system)
                    .chain()
                    .in_set(SimSet::Reproduction)
                    .run_if(on_every_ticks(repro_divisor)),
            )
            .add_systems(
                Update,
                // Perceive, run the brain (steering), decide (sets velocity),
                // graze, then hunt.
                (
                    sense_system,
                    brain_update_system,
                    decide_system,
                    forage_system,
                    predation_system,
                )
                    .chain()
                    .in_set(SimSet::Behavior)
                    .run_if(on_every_ticks(behavior_divisor)),
            )
            .add_systems(
                Update,
                // Separation nudges velocity (10 Hz) before movement integrates
                // it; movement runs every base tick.
                separation_system
                    .in_set(SimSet::Movement)
                    .run_if(on_every_ticks(separation_divisor))
                    .before(movement_system),
            )
            .add_systems(Update, movement_system.in_set(SimSet::Movement));

        // Emergent-speciation bookkeeping: refresh clade centroids and retire
        // extinct clades. Runs in the Life phase after the census (so it sees
        // this tick's survivors), well below the base rate, and only when a
        // `Phylogeny` is present — i.e. when speciation is enabled.
        app.add_systems(
            Update,
            speciation_system
                .in_set(SimSet::Life)
                .after(census_system)
                .run_if(on_every_ticks(SPECIATION_PERIOD_TICKS))
                .run_if(resource_exists::<Phylogeny>),
        );
    }
}

/// Build a headless `App` from a config, ready to be driven with `update()`.
pub fn build_app(config: SimConfig) -> App {
    let mut app = App::new();
    app.add_plugins(SimulationPlugin { config });
    app
}

/// Build and run a headless simulation for `ticks` base ticks, returning the
/// finished `App` so callers (and tests) can inspect final state.
pub fn run_headless(config: SimConfig, ticks: u64) -> App {
    let mut app = build_app(config);
    app.finish();
    app.cleanup();
    for _ in 0..ticks {
        app.update();
    }
    app
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::population::Population;

    fn small_config() -> SimConfig {
        SimConfig {
            world: WorldConfig {
                chunks_x: 16,
                chunks_y: 16,
                chunk_size: 64.0,
                seed: 42,
            },
            climate: Climate::default(),
            animals: 500,
            master_seed: 7,
            speciation: None,
        }
    }

    #[test]
    fn vegetation_grows_over_time() {
        let start = ChunkGrid::generate(&small_config().world).total_vegetation_biomass();
        let app = run_headless(small_config(), 6_000);
        let end = app.world().resource::<ChunkGrid>().total_vegetation_biomass();
        assert!(end > start, "expected growth: start={start}, end={end}");
    }

    #[test]
    fn run_is_deterministic() {
        // Determinism now spans reproduction too: recombination, mutation, and
        // birth are all seeded from per-entity streams, so the whole population
        // trajectory — including how many were born — reproduces exactly.
        let a = run_headless(small_config(), 3_000);
        let b = run_headless(small_config(), 3_000);
        let ba = a.world().resource::<ChunkGrid>().total_vegetation_biomass();
        let bb = b.world().resource::<ChunkGrid>().total_vegetation_biomass();
        assert_eq!(ba, bb);
        let pa = *a.world().resource::<Population>();
        let pb = *b.world().resource::<Population>();
        assert_eq!(pa.alive, pb.alive);
        assert_eq!(pa.corpses, pb.corpses);
        assert_eq!(pa.births, pb.births);
    }

    #[test]
    fn clock_advances_one_tick_per_update() {
        let app = run_headless(small_config(), 100);
        assert_eq!(app.world().resource::<SimClock>().tick.0, 100);
    }

    #[test]
    fn whole_population_dies_in_a_drought() {
        // Drinking (Phase 5) means animals with access to water no longer die of
        // thirst. Take the water away — strip every chunk of standing water and
        // hold the climate bone-dry so no rain returns any — and thirst is once
        // again an inescapable clock: the whole population dies. Corpses decay
        // back into the soil rather than piling up to founders+births.
        let mut config = small_config();
        config.climate.base_humidity = 0.0; // humidity never reaches the rain threshold
        let mut app = build_app(config);
        app.finish();
        app.cleanup();
        {
            let mut grid = app.world_mut().resource_mut::<ChunkGrid>();
            for chunk in grid.chunks_mut() {
                chunk.resources.base_water = 0.0;
                chunk.resources.water = 0.0;
            }
        }
        for _ in 0..15_000 {
            app.update();
        }

        let pop = *app.world().resource::<Population>();
        assert_eq!(pop.alive, 0, "all should die of thirst by 15000 ticks in a drought");
        assert!(pop.births > 0, "reproduction should have occurred");
        assert!(
            pop.corpses < 500 + pop.births,
            "corpses should decay into the soil rather than accumulate"
        );
    }

    #[test]
    fn reproduction_grows_the_population_in_the_live_sim() {
        // By 1200 ticks (20 s) the reproduction pipeline has produced newborns.
        // Nobody has starved or aged out yet; predation may claim a few, but
        // births outnumber those losses, so the living population has grown past
        // the 500 founders. Counts are read straight from the world.
        use bevy_ecs::prelude::With;
        use lifesim_biology::Alive;

        let mut app = build_app(small_config());
        app.finish();
        app.cleanup();
        for _ in 0..1_200 {
            app.update();
        }

        let births = app.world().resource::<Population>().births as usize;
        assert!(births > 0, "expected some births by 1200 ticks");

        let world = app.world_mut();
        let alive = world.query_filtered::<(), With<Alive>>().iter(world).count();
        assert!(
            alive > 500,
            "reproduction should have grown the living population past the founders: \
             alive={alive}, births={births}"
        );
    }

    #[test]
    fn offspring_are_born_as_juveniles_carrying_genomes() {
        use lifesim_biology::{Age, LifeStage};
        use lifesim_genetics::Genome;

        let mut app = build_app(small_config());
        app.finish();
        app.cleanup();
        for _ in 0..2_000 {
            app.update();
        }

        // Founders start as adults, so any juvenile must be born in-sim. Every
        // matched entity carries a Genome and an Age (the query requires them).
        let world = app.world_mut();
        let mut query = world.query::<(&LifeStage, &Age, &Genome)>();
        let juveniles = query
            .iter(world)
            .filter(|(stage, _, _)| matches!(stage, LifeStage::Juvenile))
            .count();
        assert!(juveniles > 0, "expected juvenile offspring by tick 2000");
        assert!(app.world().resource::<Population>().births > 0);
    }

    #[test]
    fn remembered_food_is_revisited_more_than_unknown_food() {
        // Phase 4 behavioral deliverable: an animal that has a memory of a food
        // location returns to it, while an identical animal with no such memory
        // does not — "revisit probability higher for previously-found food".
        use crate::spawn::animal_bundle;
        use bevy_ecs::prelude::World;
        use bevy_ecs::schedule::Schedule;
        use glam::Vec2;
        use lifesim_behavior::{
            brain_update_system, decide_system, forage_system, sense_system, Memory, PredatorSignal,
        };
        use lifesim_biology::{Age, EntityRng, Phenotype};
        use lifesim_brain::Brain;
        use lifesim_common::StableId;
        use lifesim_genetics::{GeneId, Genome};
        use lifesim_physics::movement_system;
        use lifesim_species::SpeciesId;
        use lifesim_world::{ChunkCoord, ChunkGrid, Position, WorldConfig};

        // A world with food in exactly one chunk.
        let food_chunk = ChunkCoord::new(5, 5);
        let food_center = Vec2::new(5.5 * 64.0, 5.5 * 64.0);
        let mut grid = ChunkGrid::generate(&WorldConfig {
            chunks_x: 10,
            chunks_y: 10,
            chunk_size: 64.0,
            seed: 2,
        });
        for chunk in grid.chunks_mut() {
            chunk.resources.vegetation_biomass = 0.0;
        }
        grid.get_mut(food_chunk).unwrap().resources.vegetation_biomass = 1.0e6;

        let mut world = World::new();
        world.insert_resource(grid);
        world.insert_resource(PredatorSignal::default());

        // Fast, keen-sighted, active genome so the walk is quick.
        let mut genome = Genome::uniform(0.5);
        genome.set(GeneId::MaxSpeed, 1.0);
        genome.set(GeneId::SightRange, 1.0);
        genome.set(GeneId::Activity, 1.0);
        let phenotype = Phenotype::from_genome(&genome);
        let age = Age(phenotype.maturity);

        // Both start ~3 chunks away (out of sight of the food), and hungry.
        let start = Vec2::new(2.5 * 64.0, 5.5 * 64.0);
        assert!(start.distance(food_center) > phenotype.sight_range);

        let brain_a = Brain::from_genome(&genome, &mut EntityRng::new(2, 0, 0).0);
        let brain_b = Brain::from_genome(&genome, &mut EntityRng::new(2, 1, 0).0);
        let with_memory = world
            .spawn(animal_bundle(
                StableId(0),
                SpeciesId(0),
                genome,
                phenotype,
                start,
                0.15,
                1.0,
                age,
                EntityRng::new(1, 0, 9),
                brain_a,
            ))
            .id();
        world.get_mut::<Memory>(with_memory).unwrap().remember(food_center);
        let without_memory = world
            .spawn(animal_bundle(
                StableId(1),
                SpeciesId(0),
                genome,
                phenotype,
                start,
                0.15,
                1.0,
                age,
                EntityRng::new(1, 1, 9),
                brain_b,
            ))
            .id();

        let mut behavior = Schedule::default();
        behavior.add_systems((sense_system, brain_update_system, decide_system, forage_system).chain());
        let mut movement = Schedule::default();
        movement.add_systems(movement_system);

        // 6000 base ticks = 100 s; behavior at 10 Hz, movement every base tick.
        let mut closest_with = f32::INFINITY;
        let mut closest_without = f32::INFINITY;
        for tick in 0..6_000u64 {
            if tick % 6 == 0 {
                behavior.run(&mut world);
            }
            movement.run(&mut world);
            closest_with =
                closest_with.min(world.get::<Position>(with_memory).unwrap().0.distance(food_center));
            closest_without = closest_without
                .min(world.get::<Position>(without_memory).unwrap().0.distance(food_center));
        }

        assert!(
            closest_with < 40.0,
            "the animal that remembered the food should reach it: closest={closest_with}"
        );
        assert!(
            closest_with < closest_without,
            "memory should beat no-memory: with={closest_with} without={closest_without}"
        );
    }
}
