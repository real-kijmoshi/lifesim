//! Recombination and mutation — how one genome becomes the next.
//!
//! Both operations are pure functions of their inputs plus an explicit
//! [`RngStream`]. They draw from that stream in a fixed locus order, so given
//! the same parents and the same stream state they always produce the same
//! child — the property the whole determinism strategy rests on.

use crate::genome::{Gene, GeneId, Genome, GENOME_LEN};
use lifesim_math::RngStream;

/// Lowest per-gene mutation probability, at mutation-rate gene `0.0`.
///
/// Never exactly zero: a lineage must always retain a trickle of variation so
/// it can never get permanently stuck.
pub const MIN_MUTATION_PROB: f32 = 0.001;

/// Highest per-gene mutation probability, at mutation-rate gene `1.0`.
pub const MAX_MUTATION_PROB: f32 = 0.20;

/// Half-width of a mutation step. A mutating gene is nudged by a triangular
/// perturbation in `[-MUTATION_STEP, +MUTATION_STEP]` (concentrated near zero),
/// then re-clamped to `[0, 1]`. Small enough that traits drift smoothly rather
/// than jumping across their whole range in one generation.
pub const MUTATION_STEP: f32 = 0.15;

/// Map an individual's mutation-rate gene to an actual per-gene probability.
#[inline]
pub fn mutation_probability(mutation_rate_gene: f32) -> f32 {
    let t = mutation_rate_gene.clamp(0.0, 1.0);
    MIN_MUTATION_PROB + t * (MAX_MUTATION_PROB - MIN_MUTATION_PROB)
}

/// Uniform (per-locus) crossover: each gene of the child is inherited,
/// independently, from `parent_a` or `parent_b` with equal probability.
///
/// Per-locus assortment (rather than blending) preserves the population's
/// genetic variance — the fuel selection needs — and keeps unlinked loci
/// independent, so selecting on one trait does not drag neutral traits along.
/// Loci are visited in fixed `GeneId` order, one RNG draw each, for
/// determinism.
pub fn recombine(parent_a: &Genome, parent_b: &Genome, rng: &mut RngStream) -> Genome {
    let mut genes = [Gene::MIDPOINT; GENOME_LEN];
    for (i, id) in GeneId::ALL.iter().enumerate() {
        let from_a = rng.next_f32() < 0.5;
        genes[i] = if from_a {
            parent_a.gene(*id)
        } else {
            parent_b.gene(*id)
        };
    }
    Genome::from_genes(genes)
}

/// Mutate a genome in place, using its *own* mutation-rate gene to set the
/// per-gene probability (self-adaptation — the mutation rate itself can mutate).
///
/// The rate is read once, up front, so mutating the [`GeneId::MutationRate`]
/// locus during this pass does not change the probability applied to the rest
/// of this same pass (which would make the result depend on locus order in a
/// surprising way). Every locus is then visited in fixed order; a locus that
/// mutates is nudged by a small triangular step and re-clamped.
pub fn mutate(genome: &mut Genome, rng: &mut RngStream) {
    let prob = mutation_probability(genome.value(GeneId::MutationRate));
    for id in GeneId::ALL {
        // One "does this locus mutate?" draw per gene keeps the draw count
        // fixed regardless of outcome, so streams stay aligned across runs.
        if rng.next_f32() < prob {
            // Triangular perturbation in [-STEP, STEP], peaked at 0.
            let delta = (rng.next_f32() + rng.next_f32() - 1.0) * MUTATION_STEP;
            let mutated = genome.value(id) + delta;
            genome.set(id, mutated);
        } else {
            // Consume the same number of draws whether or not the gene mutates,
            // so the stream position after `mutate` depends only on the gene
            // count — not on how many genes happened to change. This keeps a
            // downstream shared stream deterministic.
            let _ = rng.next_f32();
            let _ = rng.next_f32();
        }
    }
}

/// Produce a child genome from two parents: recombine, then mutate.
///
/// The convenience path the birth system uses. All randomness flows through the
/// single provided stream in a fixed order.
pub fn breed(parent_a: &Genome, parent_b: &Genome, rng: &mut RngStream) -> Genome {
    let mut child = recombine(parent_a, parent_b, rng);
    mutate(&mut child, rng);
    child
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutation_probability_spans_the_configured_band() {
        assert!((mutation_probability(0.0) - MIN_MUTATION_PROB).abs() < 1e-6);
        assert!((mutation_probability(1.0) - MAX_MUTATION_PROB).abs() < 1e-6);
        // Monotonic in the gene value.
        assert!(mutation_probability(0.25) < mutation_probability(0.75));
    }

    #[test]
    fn recombine_only_inherits_parental_alleles() {
        // With genes that are 0.0 in A and 1.0 in B, every child locus must be
        // exactly one of those — never a blend.
        let a = Genome::uniform(0.0);
        let b = Genome::uniform(1.0);
        let mut rng = RngStream::from_seed(7);
        for _ in 0..50 {
            let child = recombine(&a, &b, &mut rng);
            for id in GeneId::ALL {
                let v = child.value(id);
                assert!(v == 0.0 || v == 1.0, "blended allele {v} for {id:?}");
            }
        }
    }

    #[test]
    fn recombine_draws_from_both_parents() {
        // Over many loci and trials, both parents should contribute.
        let a = Genome::uniform(0.0);
        let b = Genome::uniform(1.0);
        let mut rng = RngStream::from_seed(99);
        let child = recombine(&a, &b, &mut rng);
        let from_b = GeneId::ALL.iter().filter(|&&id| child.value(id) == 1.0).count();
        assert!(from_b > 0 && from_b < GENOME_LEN, "expected a mix, got {from_b} from B");
    }

    #[test]
    fn recombine_is_deterministic_for_a_fixed_stream() {
        let a = Genome::random(&mut RngStream::from_seed(1));
        let b = Genome::random(&mut RngStream::from_seed(2));
        let c1 = recombine(&a, &b, &mut RngStream::from_seed(555));
        let c2 = recombine(&a, &b, &mut RngStream::from_seed(555));
        assert_eq!(c1, c2);
    }

    #[test]
    fn mutation_keeps_genes_in_range() {
        // Max mutation rate + extreme starting values must never escape [0,1].
        let mut g = Genome::uniform(1.0);
        g.set(GeneId::MutationRate, 1.0);
        let mut rng = RngStream::from_seed(2024);
        for _ in 0..200 {
            mutate(&mut g, &mut rng);
            for id in GeneId::ALL {
                let v = g.value(id);
                assert!((0.0..=1.0).contains(&v), "gene {id:?} escaped range: {v}");
            }
        }
    }

    #[test]
    fn low_mutation_rate_changes_less_than_high() {
        // Two genomes identical except for their mutation-rate gene: the
        // high-rate one should accumulate more change over the same passes.
        fn drift(rate: f32, seed: u64) -> f32 {
            let mut g = Genome::uniform(0.5);
            g.set(GeneId::MutationRate, rate);
            let base = g;
            let mut rng = RngStream::from_seed(seed);
            for _ in 0..100 {
                mutate(&mut g, &mut rng);
            }
            // Total absolute change across the non-meta loci.
            GeneId::ALL
                .iter()
                .filter(|&&id| id != GeneId::MutationRate)
                .map(|&id| (g.value(id) - base.value(id)).abs())
                .sum()
        }
        let low = drift(0.0, 42);
        let high = drift(1.0, 42);
        assert!(high > low, "high-rate drift {high} should exceed low-rate {low}");
    }

    #[test]
    fn breed_is_deterministic() {
        let a = Genome::random(&mut RngStream::from_seed(10));
        let b = Genome::random(&mut RngStream::from_seed(20));
        let c1 = breed(&a, &b, &mut RngStream::from_seed(333));
        let c2 = breed(&a, &b, &mut RngStream::from_seed(333));
        assert_eq!(c1, c2, "same parents + same stream must give the same child");
    }
}
