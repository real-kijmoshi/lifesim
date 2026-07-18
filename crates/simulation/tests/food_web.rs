//! Phase 5 deliverable: a multi-species run shows plausible, non-degenerate
//! predator–prey population dynamics.
//!
//! The world is seeded with a herbivore majority and a carnivore minority (the
//! standard archetypes) on an abundant vegetation base — a "resource-rich"
//! scenario. Over the run we assert the food web stays *non-degenerate*: both
//! trophic levels coexist throughout, predators remain a minority beneath their
//! prey (a trophic pyramid), reproduction is continuous (the population turns
//! over rather than dying off as a single cohort), and neither the animals nor
//! the vegetation collapse. The run is fully deterministic, so these hold
//! exactly for the fixed seeds below.

use bevy_ecs::prelude::With;
use lifesim_behavior::CARNIVORE_THRESHOLD;
use lifesim_biology::{Alive, Phenotype};
use lifesim_simulation::{build_app, ChunkGrid, Population, SimConfig, WorldConfig};

/// (alive, herbivores, carnivores) counted by the carnivory phenotype.
fn census(app: &mut bevy_app::prelude::App) -> (usize, usize, usize) {
    let world = app.world_mut();
    let mut q = world.query_filtered::<&Phenotype, With<Alive>>();
    let (mut herb, mut carn) = (0usize, 0usize);
    for p in q.iter(world) {
        if p.carnivory >= CARNIVORE_THRESHOLD {
            carn += 1;
        } else {
            herb += 1;
        }
    }
    (herb + carn, herb, carn)
}

#[test]
fn predator_prey_dynamics_are_non_degenerate() {
    let config = SimConfig {
        world: WorldConfig { chunks_x: 20, chunks_y: 20, chunk_size: 64.0, seed: 7 },
        animals: 600,
        master_seed: 11,
        speciation: None,
        ..SimConfig::default()
    };
    let mut app = build_app(config);
    app.finish();
    app.cleanup();

    // Resource-rich start: standing vegetation at half capacity everywhere, so
    // the founding cohort establishes instead of instantly overgrazing.
    {
        let mut grid = app.world_mut().resource_mut::<ChunkGrid>();
        for chunk in grid.chunks_mut() {
            chunk.resources.vegetation_biomass = chunk.resources.vegetation_capacity * 0.5;
        }
    }

    // Sample the food web at three points across the run.
    let mut snapshots = Vec::new();
    for _ in 0..3 {
        for _ in 0..4_000 {
            app.update();
        }
        let (alive, herb, carn) = census(&mut app);
        let veg = app.world().resource::<ChunkGrid>().total_vegetation_biomass();
        let births = app.world().resource::<Population>().births;
        snapshots.push((alive, herb, carn, veg, births));
    }

    // Coexistence: at every checkpoint both trophic levels are present in
    // non-trivial numbers, and predators stay a minority beneath their prey.
    for (i, &(alive, herb, carn, veg, _)) in snapshots.iter().enumerate() {
        let tick = (i + 1) * 4_000;
        assert!(herb > 100, "tick {tick}: herbivores collapsed ({herb})");
        assert!(carn > 20, "tick {tick}: carnivores collapsed ({carn})");
        assert!(carn < herb, "tick {tick}: predators ({carn}) should stay below prey ({herb})");
        assert!(alive > 150, "tick {tick}: total population collapsed ({alive})");
        assert!(veg > 1_000.0, "tick {tick}: vegetation collapsed ({veg})");
    }

    // Continuous reproduction: births keep accruing between checkpoints, so the
    // population is turning over (offspring replacing losses), not just a single
    // founding cohort ageing out.
    let births: Vec<u32> = snapshots.iter().map(|s| s.4).collect();
    assert!(births[1] > births[0], "reproduction stalled by mid-run: {births:?}");
    assert!(births[2] > births[1], "reproduction stalled by late-run: {births:?}");
}
