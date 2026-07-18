//! Headless LifeSim runner.
//!
//! Usage:
//!   headless [--chunks N] [--animals N] [--ticks N] [--seed N] [--speciation]
//!
//! Runs the simulation with no renderer and reports vegetation biomass and
//! population at the start and end of the run. With `--speciation`, emergent
//! reproductive isolation is enabled and the final count of emergent species
//! (extant / total ever) is reported — a way to watch speciation happen with no
//! display at all.

use lifesim_common::{init_logging, SimTick};
use lifesim_simulation::{
    build_app, ChunkGrid, Phylogeny, Population, SimConfig, SpeciationConfig, WorldConfig,
};

fn main() {
    init_logging();

    let args = Args::parse(std::env::args().skip(1));

    let config = SimConfig {
        world: WorldConfig {
            chunks_x: args.chunks,
            chunks_y: args.chunks,
            chunk_size: 64.0,
            seed: args.seed,
        },
        animals: args.animals,
        master_seed: args.seed,
        speciation: args
            .speciation
            .then_some(SpeciationConfig { isolation_threshold: args.iso }),
        ..Default::default()
    };

    let start_grid = ChunkGrid::generate(&config.world);
    let chunk_count = start_grid.len();
    let start_biomass = start_grid.total_vegetation_biomass();

    tracing::info!(
        chunks = chunk_count,
        animals = args.animals,
        seed = args.seed,
        ticks = args.ticks,
        "starting headless run"
    );

    let mut app = build_app(config);
    app.finish();
    app.cleanup();
    // Give the founding cohort a head start: standing vegetation at half
    // capacity everywhere, so a dense population establishes instead of instantly
    // overgrazing to extinction (the same setup the multi-species tests use).
    {
        let mut grid = app.world_mut().resource_mut::<ChunkGrid>();
        for chunk in grid.chunks_mut() {
            chunk.resources.vegetation_biomass = chunk.resources.vegetation_capacity * 0.5;
        }
    }
    for tick in 0..args.ticks {
        app.update();
        // Optional trajectory trace: sample alive/biomass/species every N ticks.
        if args.trace > 0 && (tick + 1) % args.trace == 0 {
            let alive = {
                let world = app.world_mut();
                world
                    .query_filtered::<(), bevy_ecs::prelude::With<lifesim_biology::Alive>>()
                    .iter(world)
                    .count()
            };
            let biomass = app.world().resource::<ChunkGrid>().total_vegetation_biomass();
            let (extant, total) = app
                .world()
                .get_resource::<Phylogeny>()
                .map_or((0, 0), |p| (p.extant_count(), p.len()));
            println!(
                "  t={:>7} alive={alive:>5} biomass={biomass:>10.0} species={extant}/{total}",
                tick + 1
            );
        }
    }
    let end_biomass = app.world().resource::<ChunkGrid>().total_vegetation_biomass();
    let pop = *app.world().resource::<Population>();

    // Emergent species (only present when --speciation was passed).
    let (extant, total) = app
        .world()
        .get_resource::<Phylogeny>()
        .map_or((0, 0), |p| (p.extant_count(), p.len()));

    let sim_days = SimTick(args.ticks).days();
    tracing::info!(
        biomass = end_biomass,
        alive = pop.alive,
        corpses = pop.corpses,
        births = pop.births,
        max_generation = pop.max_generation,
        species_extant = extant,
        species_total = total,
        sim_days = sim_days,
        "run complete"
    );
    print!(
        "chunks={chunk_count} animals={} ticks={} sim_days={sim_days:.4} \
         biomass {start_biomass:.1}->{end_biomass:.1} alive={} corpses={} births={} gen={}",
        args.animals, args.ticks, pop.alive, pop.corpses, pop.births, pop.max_generation
    );
    if args.speciation {
        print!(" species={extant} (of {total} ever)");
    }
    println!();
}

struct Args {
    chunks: u32,
    animals: u32,
    ticks: u64,
    seed: u64,
    speciation: bool,
    iso: f32,
    trace: u64,
}

impl Args {
    fn parse(mut it: impl Iterator<Item = String>) -> Self {
        let mut args = Args {
            chunks: 64,
            animals: 1_000,
            ticks: 6_000,
            seed: 0,
            speciation: false,
            iso: SpeciationConfig::default().isolation_threshold,
            trace: 0,
        };
        while let Some(flag) = it.next() {
            match flag.as_str() {
                "--chunks" => args.chunks = parse_next(&mut it, "--chunks"),
                "--animals" => args.animals = parse_next(&mut it, "--animals"),
                "--ticks" => args.ticks = parse_next(&mut it, "--ticks"),
                "--seed" => args.seed = parse_next(&mut it, "--seed"),
                // `--iso T` overrides the isolation threshold (implies speciation).
                "--iso" => {
                    args.iso = parse_next(&mut it, "--iso");
                    args.speciation = true;
                }
                "--speciation" => args.speciation = true,
                "--trace" => args.trace = parse_next(&mut it, "--trace"),
                other => eprintln!("warning: ignoring unknown argument {other:?}"),
            }
        }
        args
    }
}

fn parse_next<T: std::str::FromStr>(it: &mut impl Iterator<Item = String>, flag: &str) -> T
where
    T::Err: std::fmt::Display,
{
    match it.next() {
        Some(v) => v
            .parse()
            .unwrap_or_else(|e| panic!("invalid value for {flag}: {e}")),
        None => panic!("missing value for {flag}"),
    }
}
