//! Micro-benchmarks for the hot brain functions: building a brain from a genome
//! and evaluating one recurrent step (the per-animal, per-behavior-tick cost).

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use lifesim_brain::{Brain, INPUTS, OUTPUTS};
use lifesim_genetics::Genome;
use lifesim_math::RngStream;

fn bench_brain(c: &mut Criterion) {
    // A mid-complexity brain from the neutral genome.
    let genome = Genome::uniform(0.5);

    c.bench_function("brain_from_genome", |b| {
        let mut rng = RngStream::from_seed(1);
        b.iter(|| Brain::from_genome(black_box(&genome), &mut rng));
    });

    c.bench_function("brain_evaluate", |b| {
        let mut rng = RngStream::from_seed(2);
        let mut brain = Brain::from_genome(&genome, &mut rng);
        let inputs = [0.5f32; INPUTS];
        let mut outputs = [0.0f32; OUTPUTS];
        b.iter(|| {
            brain.evaluate(black_box(&inputs), black_box(&mut outputs));
        });
    });
}

criterion_group!(benches, bench_brain);
criterion_main!(benches);
