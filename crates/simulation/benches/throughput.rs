//! Whole-simulation throughput: how long one base tick takes at scale.
//!
//! The custom throughput harness Phase 8 calls for. It advances a warmed-up
//! headless app one tick per iteration, so the reported time is the per-tick
//! cost of the full system stack (environment, life, reproduction, behavior,
//! movement) at the configured population.

use criterion::{criterion_group, criterion_main, Criterion};
use lifesim_simulation::{build_app, SimConfig, WorldConfig};

fn bench_tick(c: &mut Criterion) {
    let config = SimConfig {
        world: WorldConfig { chunks_x: 24, chunks_y: 24, chunk_size: 64.0, seed: 7 },
        animals: 2_000,
        master_seed: 3,
        speciation: None,
        ..SimConfig::default()
    };
    let mut app = build_app(config);
    app.finish();
    app.cleanup();
    // Warm up so the measured ticks reflect steady-state, not startup.
    for _ in 0..600 {
        app.update();
    }

    let mut group = c.benchmark_group("simulation");
    group.sample_size(20);
    group.bench_function("tick_2000_animals", |b| {
        b.iter(|| app.update());
    });
    group.finish();
}

criterion_group!(benches, bench_tick);
criterion_main!(benches);
