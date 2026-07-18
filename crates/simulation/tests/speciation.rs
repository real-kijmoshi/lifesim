//! Emergent speciation: reproductive isolation and a live phylogeny, with no
//! per-species code anywhere.
//!
//! Four properties, each a consequence of one gene-space distance rule:
//!
//! 1. **Calibration.** Enabling speciation tags every animal and tracks a
//!    phylogeny *without* crippling a cohesive population's reproduction — the
//!    isolation barrier bites at the tails, not within a species.
//! 2. **Determinism.** The whole thing is bit-for-bit reproducible.
//! 3. **Speciation from drift.** A lineage that keeps drifting past the
//!    threshold founds descendant species over and over — a ladder of splits.
//! 4. **Persistence.** Clades and the phylogeny survive save/restore, so a
//!    resumed run is identical to an uninterrupted one.

use bevy_app::prelude::App;
use bevy_ecs::prelude::With;
use lifesim_biology::Alive;
use lifesim_genetics::{breed, GeneId, Genome};
use lifesim_math::RngStream;
use lifesim_simulation::{
    build_app, load_sim_bytes, restore_sim, save_sim_bytes, snapshot_sim, ChunkGrid, Clade,
    Phylogeny, Population, SimConfig, SpeciationConfig, WorldConfig,
};
use lifesim_species::SpeciesId;

fn speciation_config(seed: u64) -> SimConfig {
    SimConfig {
        world: WorldConfig { chunks_x: 20, chunks_y: 20, chunk_size: 64.0, seed },
        animals: 600,
        master_seed: seed,
        speciation: Some(SpeciationConfig::default()),
        ..SimConfig::default()
    }
}

fn advance(app: &mut App, ticks: u64) {
    for _ in 0..ticks {
        app.update();
    }
}

/// Build a resource-rich world (so the founding cohort establishes rather than
/// instantly overgrazing) and run it forward.
fn run_rich(config: SimConfig, ticks: u64) -> App {
    let mut app = build_app(config);
    app.finish();
    app.cleanup();
    {
        let mut grid = app.world_mut().resource_mut::<ChunkGrid>();
        for chunk in grid.chunks_mut() {
            chunk.resources.vegetation_biomass = chunk.resources.vegetation_capacity * 0.5;
        }
    }
    advance(&mut app, ticks);
    app
}

#[test]
fn speciation_tags_animals_without_throttling_reproduction() {
    // Same world, speciation on vs off: assortative mating must not cripple a
    // cohesive population, so births stay a healthy fraction of the control.
    let mut on = run_rich(speciation_config(7), 6_000);
    let off = {
        let mut c = speciation_config(7);
        c.speciation = None;
        run_rich(c, 6_000)
    };

    let births_on = on.world().resource::<Population>().births;
    let births_off = off.world().resource::<Population>().births;
    assert!(births_off > 50, "control run should reproduce freely (got {births_off})");
    assert!(
        births_on as f64 > 0.4 * births_off as f64,
        "the isolation barrier must not gut reproduction: on={births_on}, off={births_off}"
    );

    // Every living animal is tagged with an emergent species.
    {
        let world = on.world_mut();
        let alive = world.query_filtered::<(), With<Alive>>().iter(world).count();
        let tagged = world.query_filtered::<&Clade, With<Alive>>().iter(world).count();
        assert!(alive > 0, "population died out before the assertion");
        assert_eq!(tagged, alive, "every living animal should carry a Clade");
    }
    assert!(on.world().resource::<Phylogeny>().len() >= 2, "founding lineages tracked");

    // Determinism: an identical run reproduces the same world — phylogeny,
    // clades and all — down to the byte.
    let mut again = run_rich(speciation_config(7), 6_000);
    assert_eq!(
        save_sim_bytes(&snapshot_sim(again.world_mut())).expect("serialize"),
        save_sim_bytes(&snapshot_sim(on.world_mut())).expect("serialize"),
        "speciation must be fully deterministic"
    );
}

#[test]
fn sustained_drift_buds_new_species() {
    // A single lineage under maximal mutation, its clade representative left at
    // the last split point (as it is between the periodic centroid refreshes),
    // drifts far enough to found new clades over and over — speciation from
    // drift alone, deterministic for a fixed seed.
    fn drifting_lineage(seed: u64) -> Phylogeny {
        let threshold = SpeciationConfig::default().isolation_threshold;
        let mut rng = RngStream::from_seed(seed);
        let mut phylo = Phylogeny::new();
        let mut genome = Genome::uniform(0.5);
        genome.set(GeneId::MutationRate, 1.0); // fastest self-adapting drift
        let mut clade = phylo.found_root(SpeciesId(0), genome, 0);
        for gen in 1..=800u64 {
            genome = breed(&genome, &genome, &mut rng); // asexual drift
            clade = phylo.assign(clade, &genome, threshold, gen);
        }
        phylo
    }

    let phylo = drifting_lineage(42);
    assert!(
        phylo.len() >= 3,
        "a long drifting lineage should speciate repeatedly, got {} clades",
        phylo.len()
    );
    // Every clade past the root descends from an earlier one — a ladder of
    // splits, each carrying the founding archetype down.
    assert!(phylo.clades().iter().skip(1).all(|r| r.parent.is_some()));
    assert!(phylo.clades().iter().all(|r| r.origin_species == SpeciesId(0)));
    // Deterministic: the same seed rebuilds the same tree.
    assert_eq!(drifting_lineage(42).len(), phylo.len());
}

#[test]
fn save_and_resume_preserves_clades_and_phylogeny() {
    let config = speciation_config(9);
    const T: u64 = 1_500;
    const N: u64 = 1_000;

    // Reference: run to T, snapshot through bincode, keep running to T+N.
    let mut reference = build_app(config);
    reference.finish();
    reference.cleanup();
    advance(&mut reference, T);
    let bytes = save_sim_bytes(&snapshot_sim(reference.world_mut())).expect("serialize");
    advance(&mut reference, N);
    let reference_fp = save_sim_bytes(&snapshot_sim(reference.world_mut())).expect("serialize");

    // Restored: fresh app, load the T snapshot, run the same N ticks.
    let mut restored = build_app(config);
    restored.finish();
    restored.cleanup();
    let snap = load_sim_bytes(&bytes).expect("deserialize");
    restore_sim(restored.world_mut(), &snap);
    advance(&mut restored, N);
    let restored_fp = save_sim_bytes(&snapshot_sim(restored.world_mut())).expect("serialize");

    assert_eq!(
        reference_fp, restored_fp,
        "a run resumed from a save must be bit-identical — the clade tags and \
         phylogeny have to survive save/restore for that to hold"
    );
    assert!(
        reference.world().resource::<Phylogeny>().len() >= 2,
        "the run should actually have exercised speciation"
    );
}
