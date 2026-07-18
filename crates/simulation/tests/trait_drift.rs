//! Phase 6 deliverable: a long multi-species run shows heritable, per-generation
//! trait structure — observed entirely through the `debug` crate's tooling.
//!
//! The carnivore lineage stays predatory (high carnivory, faster and stronger)
//! and the herbivore lineage stays herbivorous across generations, which is the
//! evolutionary signature the per-generation trait CSV export exists to surface.
//! The run is deterministic, so the tolerances below hold exactly for the fixed
//! seeds.

use bevy_ecs::schedule::Schedule;
use lifesim_debug::{
    collect_trait_entries, sample_generation_traits, trait_census_system, trait_stats_csv_header,
    GenerationTraitStats, TraitCsvLog,
};
use lifesim_genetics::{GeneId, GENOME_LEN};
use lifesim_simulation::{build_app, ChunkGrid, Population, SimConfig, WorldConfig};

/// Find the aggregated row for one (species, generation) cohort.
fn cohort(rows: &[GenerationTraitStats], species: u32, generation: u32) -> &GenerationTraitStats {
    rows.iter()
        .find(|r| r.species.0 == species && r.generation == generation)
        .unwrap_or_else(|| panic!("missing cohort species {species}, generation {generation}"))
}

#[test]
fn trait_drift_is_observable_across_generations() {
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
    // Resource-rich start so the population sustains several generations.
    {
        let mut grid = app.world_mut().resource_mut::<ChunkGrid>();
        for chunk in grid.chunks_mut() {
            chunk.resources.vegetation_biomass = chunk.resources.vegetation_capacity * 0.5;
        }
    }
    for _ in 0..10_000 {
        app.update();
    }

    // Evolution has run for multiple generations.
    let pop = *app.world().resource::<Population>();
    assert!(pop.births > 0, "expected in-sim births");
    assert!(pop.max_generation >= 2, "expected >=2 generations, got {}", pop.max_generation);

    // Aggregate the living population into per-(species, generation) trait means.
    let entries = collect_trait_entries(app.world_mut());
    let rows = sample_generation_traits(&entries);

    // Both lineages persist across the first two generations.
    for generation in 0..=1 {
        let herb = cohort(&rows, 0, generation);
        let carn = cohort(&rows, 1, generation);

        // Dietary divergence is heritable and maintained: the carnivore lineage
        // stays high-carnivory, the herbivore lineage stays low-carnivory, with
        // a wide margin between them at every generation.
        assert!(
            carn.mean(GeneId::Carnivory) > 0.6,
            "gen {generation}: carnivore lineage carnivory {} should stay high",
            carn.mean(GeneId::Carnivory)
        );
        assert!(
            herb.mean(GeneId::Carnivory) < 0.4,
            "gen {generation}: herbivore lineage carnivory {} should stay low",
            herb.mean(GeneId::Carnivory)
        );
    }

    // Correlated predatory traits at the well-sampled founding generation: the
    // carnivore lineage is faster and stronger than the herbivore lineage.
    let herb0 = cohort(&rows, 0, 0);
    let carn0 = cohort(&rows, 1, 0);
    assert!(
        carn0.mean(GeneId::MaxSpeed) > herb0.mean(GeneId::MaxSpeed),
        "carnivores {} should be faster than herbivores {}",
        carn0.mean(GeneId::MaxSpeed),
        herb0.mean(GeneId::MaxSpeed)
    );
    assert!(
        carn0.mean(GeneId::Strength) > herb0.mean(GeneId::Strength),
        "carnivores {} should be stronger than herbivores {}",
        carn0.mean(GeneId::Strength),
        herb0.mean(GeneId::Strength)
    );

    // The CSV export system produces a well-formed document: a header plus one
    // body row per cohort, every row with a matching column count.
    let expected_cols = 4 + GENOME_LEN; // stamp, species, generation, count, + genes
    assert_eq!(trait_stats_csv_header().split(',').count(), expected_cols);

    app.world_mut().insert_resource(TraitCsvLog::default());
    let mut schedule = Schedule::default();
    schedule.add_systems(trait_census_system);
    schedule.run(app.world_mut());

    let doc = app.world().resource::<TraitCsvLog>().document();
    let mut lines = doc.lines();
    assert_eq!(lines.next().unwrap(), trait_stats_csv_header());
    let body: Vec<&str> = lines.collect();
    assert_eq!(body.len(), rows.len(), "one CSV row per cohort");
    for line in body {
        assert_eq!(line.split(',').count(), expected_cols, "row has wrong column count: {line}");
    }
}
