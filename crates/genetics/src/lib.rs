//! Genome schema, recombination, and mutation.
//!
//! This crate defines the heritable substrate of the simulation and the two
//! operators that carry it from one generation to the next:
//!
//! - [`Genome`] — a fixed-size, `Copy` array of normalized [`Gene`]s indexed by
//!   [`GeneId`]. Genes are abstract `[0, 1]` values; the mapping to concrete
//!   abilities lives in `lifesim-biology`, so no trait is ever hardcoded per
//!   species.
//! - [`recombine`] — uniform (per-locus) crossover of two parents.
//! - [`mutate`] — per-gene mutation whose rate is itself a gene, so the
//!   mutation rate evolves (self-adaptation).
//!
//! Everything is a pure function of its inputs plus an explicit
//! [`lifesim_math::RngStream`], drawing in a fixed locus order, so results are
//! reproducible on the same machine (the project's determinism scope). The
//! crate is ECS-light (only [`Genome`] derives `Component`) and can be
//! unit-tested — including the multi-generation artificial-selection fixture in
//! `tests/` — without a running world.

mod genome;
mod reproduce;

pub use genome::{Gene, GeneId, Genome, GENOME_LEN};
pub use reproduce::{
    breed, mutate, mutation_probability, recombine, MAX_MUTATION_PROB, MIN_MUTATION_PROB,
    MUTATION_STEP,
};
