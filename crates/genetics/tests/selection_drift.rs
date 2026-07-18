//! Artificial-selection fixture: does the genetics pipeline actually adapt?
//!
//! This is the Phase 3 deliverable. It runs a multi-generation breeding loop —
//! founders → select → [`recombine`] + [`mutate`] → next generation — and shows
//! that biasing *who gets to reproduce* by a single trait makes that trait's
//! population mean climb over generations, while a trait under no selection
//! stays put. That is the whole selection → adaptation pipeline, exercised end
//! to end and pinned down deterministically (same seed → identical trajectory).
//!
//! It is deliberately ECS-free: the genome, recombination, and mutation are
//! pure, so the core evolutionary claim can be proven without a running world.

use lifesim_genetics::{breed, recombine, GeneId, Genome};
use lifesim_math::RngStream;

/// Population size held constant across generations.
const POPULATION: usize = 300;
/// Number of generations to breed.
const GENERATIONS: usize = 30;
/// Fraction of the population (highest-scoring on the selected trait) allowed to
/// breed under truncation selection.
const BREEDER_FRACTION: f32 = 0.5;

/// Mean value of a single gene across a population.
fn mean_gene(pop: &[Genome], id: GeneId) -> f32 {
    let sum: f32 = pop.iter().map(|g| g.value(id)).sum();
    sum / pop.len() as f32
}

/// A deterministic founder population drawn from a seed.
fn founders(seed: u64) -> Vec<Genome> {
    let mut rng = RngStream::from_seed(seed);
    (0..POPULATION).map(|_| Genome::random(&mut rng)).collect()
}

/// Advance one generation. If `selected` is `Some(trait)`, only the top
/// [`BREEDER_FRACTION`] by that trait may breed (truncation selection);
/// otherwise every individual is an eligible parent (neutral / random mating).
///
/// All randomness flows through `rng` in a fixed order, so the whole run is
/// reproducible.
fn next_generation(pop: &[Genome], selected: Option<GeneId>, rng: &mut RngStream) -> Vec<Genome> {
    // Choose the breeding pool.
    let breeders: Vec<Genome> = match selected {
        Some(trait_id) => {
            let mut ranked = pop.to_vec();
            // Descending by the selected trait. `total_cmp` gives a deterministic
            // total order even with equal values (ties fall back to bit order).
            ranked.sort_by(|a, b| b.value(trait_id).total_cmp(&a.value(trait_id)));
            let keep = ((pop.len() as f32) * BREEDER_FRACTION).round() as usize;
            ranked.truncate(keep.max(2));
            ranked
        }
        None => pop.to_vec(),
    };

    // Refill the population to constant size from the breeding pool.
    let n = breeders.len() as u64;
    (0..POPULATION)
        .map(|_| {
            let a = &breeders[rng.below(n) as usize];
            let b = &breeders[rng.below(n) as usize];
            breed(a, b, rng)
        })
        .collect()
}

/// Run the full experiment and return the per-generation mean of `tracked`
/// (index 0 is the founder generation, so the vector has `GENERATIONS + 1`
/// entries).
fn run_experiment(seed: u64, selected: Option<GeneId>, tracked: GeneId) -> Vec<f32> {
    let mut pop = founders(seed);
    // A separate, seed-derived stream drives the breeding so founder generation
    // and evolution never share RNG state.
    let mut rng = RngStream::from_seed(seed ^ 0xA5A5_5A5A);

    let mut trajectory = vec![mean_gene(&pop, tracked)];
    for _ in 0..GENERATIONS {
        pop = next_generation(&pop, selected, &mut rng);
        trajectory.push(mean_gene(&pop, tracked));
    }
    trajectory
}

#[test]
fn artificial_selection_drives_the_selected_trait_upward() {
    let selected = GeneId::BodySize;
    let neutral = GeneId::Camouflage;

    let body = run_experiment(1234, Some(selected), selected);
    let camo = run_experiment(1234, Some(selected), neutral);

    let start = body[0];
    let end = *body.last().unwrap();

    // Founders average ~0.5; selecting for high BodySize should push the mean
    // well up over 30 generations.
    assert!(
        (0.4..0.6).contains(&start),
        "founder mean should be ~0.5, was {start}"
    );
    assert!(
        end > 0.80,
        "selected trait should climb high; ended at {end} (trajectory {body:?})"
    );
    assert!(
        end - start > 0.25,
        "selected trait should rise substantially: {start} -> {end}"
    );

    // The trait under selection responds early, not just at the very end.
    assert!(
        body[5] > start + 0.1,
        "expected an early selection response by generation 5: {body:?}"
    );

    let _ = camo;

    // The neutral trait, riding along with no selection pressure, shows no
    // *directional* response to selection. In any single run it drifts randomly
    // (amplified by truncation selection's small effective population), so we
    // average over several seeds: the selected trait reliably ends high, while
    // the neutral trait averages back near its 0.5 founder mean. This is what
    // separates "selection works" from "the operators just push everything up".
    let seeds = [1234u64, 55, 900, 7, 4242, 88_888];
    let mut selected_sum = 0.0;
    let mut neutral_sum = 0.0;
    for &s in &seeds {
        selected_sum += *run_experiment(s, Some(selected), selected).last().unwrap();
        neutral_sum += *run_experiment(s, Some(selected), neutral).last().unwrap();
    }
    let avg_selected = selected_sum / seeds.len() as f32;
    let avg_neutral = neutral_sum / seeds.len() as f32;
    assert!(avg_selected > 0.80, "selected trait should average high: {avg_selected}");
    assert!(
        (0.40..0.60).contains(&avg_neutral),
        "neutral trait should average near 0.5 across seeds: {avg_neutral}"
    );
    assert!(
        avg_selected - avg_neutral > 0.25,
        "selection should move the selected trait far more than the neutral one: \
         {avg_selected} vs {avg_neutral}"
    );
}

#[test]
fn without_selection_the_trait_does_not_drift() {
    // Same machinery, but everyone breeds (no truncation). The tracked trait
    // must stay near its founder mean, proving the upward movement in the test
    // above is caused by selection and not by a bias in recombine/mutate.
    let traj = run_experiment(1234, None, GeneId::BodySize);
    let start = traj[0];
    let end = *traj.last().unwrap();
    assert!(
        (end - start).abs() < 0.1,
        "random mating should not move the mean: {start} -> {end} (trajectory {traj:?})"
    );
}

#[test]
fn the_experiment_is_deterministic() {
    // Identical seed -> identical trajectory, generation for generation.
    let a = run_experiment(777, Some(GeneId::BodySize), GeneId::BodySize);
    let b = run_experiment(777, Some(GeneId::BodySize), GeneId::BodySize);
    assert_eq!(a, b, "same seed must reproduce the same evolutionary run");

    // And a different seed gives a different (but still valid) run.
    let c = run_experiment(778, Some(GeneId::BodySize), GeneId::BodySize);
    assert_ne!(a, c, "different seeds should diverge");
}

#[test]
fn recombination_alone_preserves_founder_variance_bounds() {
    // A sanity guard on the operator used by the loop: recombination of two
    // in-range parents never leaves [0, 1].
    let a = Genome::uniform(0.2);
    let b = Genome::uniform(0.8);
    let mut rng = RngStream::from_seed(4242);
    for _ in 0..100 {
        let child = recombine(&a, &b, &mut rng);
        for id in GeneId::ALL {
            let v = child.value(id);
            assert!(v == 0.2 || v == 0.8, "unexpected allele {v} for {id:?}");
        }
    }
}
