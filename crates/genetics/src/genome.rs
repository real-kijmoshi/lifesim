//! The genome: a fixed-size vector of abstract, normalized genes.
//!
//! Every heritable trait an individual can have is one [`Gene`] — a single
//! value in `[0, 1]`. Genes are deliberately *abstract*: the genome knows
//! nothing about metabolism, speed, or personality. The mapping from a
//! normalized gene to a real-world phenotype value (a metabolic rate, a sight
//! radius, a lifespan in ticks) lives entirely in `lifesim-biology`, so the
//! same genome shape describes every animal and *nothing is hardcoded per
//! species*. A "species" is just a region of this shared gene space that a
//! founder population happens to start in.
//!
//! Genes are indexed by [`GeneId`], a closed enumeration. Because the layout is
//! fixed and dense, two genomes are always alignment-compatible for
//! recombination (locus *i* means the same trait in every individual), and the
//! whole genome is a small `Copy` value with no heap allocation.

use lifesim_math::RngStream;
use serde::{Deserialize, Serialize};

/// A single heritable value, normalized to `[0, 1]`.
///
/// The normalization is an invariant: [`Gene::new`] clamps, and mutation and
/// recombination only ever produce values that are already in range, so a
/// phenotype mapping can assume `[0, 1]` without re-checking.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gene(f32);

impl Gene {
    /// The midpoint gene value — the neutral default for a "typical" trait.
    pub const MIDPOINT: Gene = Gene(0.5);

    /// Construct a gene, clamping the input into `[0, 1]`.
    ///
    /// `NaN` is mapped to the midpoint so a corrupt input can never poison a
    /// phenotype calculation.
    #[inline]
    pub fn new(value: f32) -> Self {
        if value.is_nan() {
            Gene(0.5)
        } else {
            Gene(value.clamp(0.0, 1.0))
        }
    }

    /// The normalized value in `[0, 1]`.
    #[inline]
    pub fn value(self) -> f32 {
        self.0
    }
}

/// Every gene locus in the genome, in fixed order.
///
/// The discriminant of each variant is its index into [`Genome`]'s backing
/// array (`BodySize == 0`, `MaxSpeed == 1`, ...). Add new traits only at the
/// end so existing save files and the artificial-selection fixtures keep the
/// same locus meanings. Grouped by the subsystem that reads them; the phenotype
/// layer (`lifesim-biology`) is the single place these become concrete numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum GeneId {
    // --- Morphology & metabolism ---
    /// Overall body size. Scales energy/water capacity *and* absolute
    /// metabolic cost, so it is a trade-off rather than a free win.
    BodySize = 0,
    /// Top locomotion speed (used from Phase 4 movement).
    MaxSpeed,
    /// Physical strength — attack/defense and carrying (Phase 5 predation).
    Strength,
    /// Metabolic rate multiplier: how fast reserves burn per unit body size.
    MetabolicRate,
    /// Somatic growth rate: how quickly a juvenile matures and gestation runs.
    GrowthRate,
    /// Maximum lifespan before senescence-driven death.
    Lifespan,
    /// Reproductive drive: readiness to mate and per-attempt fecundity.
    Fertility,
    /// Camouflage: how well the animal blends in (Phase 5 predation).
    Camouflage,

    // --- Senses ---
    /// Visual detection range.
    SightRange,
    /// Auditory detection range.
    HearingRange,
    /// Olfactory detection range.
    SmellRange,

    // --- Cognition / brain seed ---
    /// Working-memory capacity (Phase 4 memory ring size).
    MemoryCapacity,
    /// Learning rate (Phase 4 memory reinforcement).
    LearningRate,
    /// Seed for the initial count of hidden brain nodes (Phase 4 NEAT).
    BrainHiddenSeed,
    /// Seed for initial brain connection density (Phase 4 NEAT).
    BrainConnectivitySeed,
    /// Seed for the brain's update rate (Phase 4 `NextBrainTick` staggering).
    BrainClockRate,

    // --- Personality (nine behavioral axes) ---
    /// Tendency toward hostile action.
    Aggression,
    /// Boldness vs. shyness in the face of risk.
    Boldness,
    /// Draw toward conspecifics (herding/flocking).
    Sociability,
    /// Drive to explore novel areas.
    Curiosity,
    /// General activity level / restlessness.
    Activity,
    /// Fearfulness / caution around threats.
    Caution,
    /// Persistence in pursuing a chosen goal.
    Persistence,
    /// Willingness to cooperate rather than compete.
    Cooperation,
    /// Investment in offspring after birth.
    ParentalCare,

    // --- Meta ---
    /// The individual's *own* mutation rate. Because it is itself a gene, the
    /// mutation rate evolves (self-adaptation): lineages that benefit from more
    /// or less variability drift toward it. See [`crate::mutate`].
    MutationRate,

    // --- Diet ---
    /// Position on the herbivore↔carnivore axis: 0 lives on vegetation, 1 hunts
    /// other animals. Diet is thus a gene, not a species label — a lineage can
    /// evolve toward predation. See `Phenotype` (Phase 5).
    Carnivory,

    // --- Immunity ---
    /// Resistance to disease: lowers the chance of catching an infection and
    /// speeds recovery. Under an epidemic this is directly selected for.
    DiseaseResistance,
}

impl GeneId {
    /// All gene loci in index order. The single source of truth for the genome
    /// length ([`GENOME_LEN`]) and for iterating every trait.
    pub const ALL: [GeneId; 28] = [
        GeneId::BodySize,
        GeneId::MaxSpeed,
        GeneId::Strength,
        GeneId::MetabolicRate,
        GeneId::GrowthRate,
        GeneId::Lifespan,
        GeneId::Fertility,
        GeneId::Camouflage,
        GeneId::SightRange,
        GeneId::HearingRange,
        GeneId::SmellRange,
        GeneId::MemoryCapacity,
        GeneId::LearningRate,
        GeneId::BrainHiddenSeed,
        GeneId::BrainConnectivitySeed,
        GeneId::BrainClockRate,
        GeneId::Aggression,
        GeneId::Boldness,
        GeneId::Sociability,
        GeneId::Curiosity,
        GeneId::Activity,
        GeneId::Caution,
        GeneId::Persistence,
        GeneId::Cooperation,
        GeneId::ParentalCare,
        GeneId::MutationRate,
        GeneId::Carnivory,
        GeneId::DiseaseResistance,
    ];

    /// The number of gene loci.
    pub const COUNT: usize = GeneId::ALL.len();

    /// This locus's index into the genome array.
    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// The number of genes in every genome. Fixed for the whole simulation so that
/// recombination is always locus-aligned and the genome stays `Copy`.
pub const GENOME_LEN: usize = GeneId::COUNT;

/// An individual's complete heritable makeup: one [`Gene`] per [`GeneId`].
///
/// Stored inline as a fixed array (no allocation, `Copy`), and carried on every
/// animal entity as an ECS [`Component`]. Recombination and mutation live in
/// [`crate::reproduce`]; turning genes into concrete abilities lives in
/// `lifesim-biology`.
#[derive(Clone, Copy, Debug, PartialEq, bevy_ecs::prelude::Component, Serialize, Deserialize)]
pub struct Genome {
    genes: [Gene; GENOME_LEN],
}

impl Genome {
    /// A genome with every gene at `value` (clamped). Useful for tests and for
    /// constructing a deterministic founder with known traits.
    #[inline]
    pub fn uniform(value: f32) -> Self {
        Self {
            genes: [Gene::new(value); GENOME_LEN],
        }
    }

    /// A genome with every gene drawn independently and uniformly from `[0, 1]`.
    ///
    /// This is the maximum-variance founder distribution — exactly what an
    /// artificial-selection experiment needs raw material to act on.
    #[inline]
    pub fn random(rng: &mut RngStream) -> Self {
        let mut genes = [Gene::MIDPOINT; GENOME_LEN];
        // Fixed 0..GENOME_LEN draw order keeps founder genomes reproducible for
        // a given RNG state.
        for gene in genes.iter_mut() {
            *gene = Gene::new(rng.next_f32());
        }
        Self { genes }
    }

    /// Build a genome directly from an array of genes.
    #[inline]
    pub fn from_genes(genes: [Gene; GENOME_LEN]) -> Self {
        Self { genes }
    }

    /// Build a genome from an array of raw values, one per locus in [`GeneId`]
    /// index order (each clamped into `[0, 1]`).
    ///
    /// The inverse of reading [`Genome::value`] across every locus; used to turn
    /// an aggregate such as a population centroid back into a genome.
    #[inline]
    pub fn from_values(values: &[f32; GENOME_LEN]) -> Self {
        let mut genes = [Gene::MIDPOINT; GENOME_LEN];
        for (gene, &value) in genes.iter_mut().zip(values.iter()) {
            *gene = Gene::new(value);
        }
        Self { genes }
    }

    /// Normalized genetic distance to another genome, in `[0, 1]`.
    ///
    /// The root-mean-square of the per-locus differences. Because every gene is
    /// itself in `[0, 1]`, the RMS is too: `0.0` for identical genomes and `1.0`
    /// only when every locus differs maximally. Using the RMS rather than the
    /// raw Euclidean norm makes the metric independent of [`GENOME_LEN`], so a
    /// fixed distance threshold keeps the same biological meaning even if the
    /// genome gains loci in a later phase.
    ///
    /// Loci are visited in fixed [`GeneId`] order, so the result is exactly
    /// reproducible (the determinism the whole engine relies on). This is the
    /// substrate of emergent speciation: two lineages that drift past a distance
    /// threshold can no longer interbreed (see `lifesim-species`).
    #[inline]
    pub fn distance(&self, other: &Genome) -> f32 {
        let mut sum_sq = 0.0f32;
        for id in GeneId::ALL {
            let d = self.value(id) - other.value(id);
            sum_sq += d * d;
        }
        (sum_sq / GENOME_LEN as f32).sqrt()
    }

    /// Read one locus.
    #[inline]
    pub fn gene(&self, id: GeneId) -> Gene {
        self.genes[id.index()]
    }

    /// Read one locus as its raw normalized value in `[0, 1]`.
    #[inline]
    pub fn value(&self, id: GeneId) -> f32 {
        self.genes[id.index()].value()
    }

    /// Overwrite one locus (clamped into range).
    #[inline]
    pub fn set(&mut self, id: GeneId, value: f32) {
        self.genes[id.index()] = Gene::new(value);
    }

    /// The genes as a slice, in [`GeneId`] index order.
    #[inline]
    pub fn genes(&self) -> &[Gene; GENOME_LEN] {
        &self.genes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gene_clamps_and_sanitizes() {
        assert_eq!(Gene::new(-1.0).value(), 0.0);
        assert_eq!(Gene::new(2.0).value(), 1.0);
        assert_eq!(Gene::new(0.3).value(), 0.3);
        // NaN falls back to the midpoint rather than propagating.
        assert_eq!(Gene::new(f32::NAN).value(), 0.5);
    }

    #[test]
    fn gene_ids_are_dense_and_indexable() {
        // COUNT matches the enum, and each variant's index equals its position
        // in ALL (i.e. the discriminants are 0..COUNT with no gaps).
        assert_eq!(GeneId::COUNT, GENOME_LEN);
        for (i, id) in GeneId::ALL.iter().enumerate() {
            assert_eq!(id.index(), i, "gene {id:?} is out of order");
        }
        // Spot-check the anchoring discriminants.
        assert_eq!(GeneId::BodySize.index(), 0);
        assert_eq!(GeneId::DiseaseResistance.index(), GENOME_LEN - 1);
    }

    #[test]
    fn uniform_and_set_roundtrip() {
        let mut g = Genome::uniform(0.5);
        assert_eq!(g.value(GeneId::BodySize), 0.5);
        g.set(GeneId::BodySize, 0.9);
        g.set(GeneId::MutationRate, 5.0); // clamps
        assert_eq!(g.value(GeneId::BodySize), 0.9);
        assert_eq!(g.value(GeneId::MutationRate), 1.0);
        // Other loci untouched.
        assert_eq!(g.value(GeneId::Lifespan), 0.5);
    }

    #[test]
    fn from_values_roundtrips_through_value() {
        let mut vals = [0.0f32; GENOME_LEN];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = (i as f32) / (GENOME_LEN as f32); // a spread of distinct values
        }
        vals[0] = 2.0; // must clamp high
        let g = Genome::from_values(&vals);
        assert_eq!(g.value(GeneId::BodySize), 1.0, "high value clamps to 1.0");
        for id in GeneId::ALL.iter().skip(1) {
            assert!((g.value(*id) - vals[id.index()]).abs() < 1e-6);
        }
    }

    #[test]
    fn distance_is_zero_for_identical_and_one_for_opposite() {
        let a = Genome::uniform(0.5);
        assert_eq!(a.distance(&a), 0.0, "a genome is identical to itself");
        let lo = Genome::uniform(0.0);
        let hi = Genome::uniform(1.0);
        assert!((lo.distance(&hi) - 1.0).abs() < 1e-6, "maximal difference is 1.0");
        // Symmetry.
        assert_eq!(lo.distance(&hi), hi.distance(&lo));
    }

    #[test]
    fn distance_grows_with_divergence_and_stays_normalized() {
        let base = Genome::uniform(0.5);
        // Differ at one locus by 0.4, then at two loci: distance must increase
        // but never leave [0, 1].
        let mut one = base;
        one.set(GeneId::BodySize, 0.9);
        let mut two = one;
        two.set(GeneId::MaxSpeed, 0.9);
        let d1 = base.distance(&one);
        let d2 = base.distance(&two);
        assert!(d1 > 0.0 && d2 > d1, "more diverged loci means more distance: {d1} < {d2}");
        assert!((0.0..=1.0).contains(&d2));
        // A single-locus 0.4 difference over N loci is 0.4/sqrt(N).
        assert!((d1 - 0.4 / (GENOME_LEN as f32).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn random_genes_stay_in_range_and_are_deterministic() {
        let mut a = RngStream::from_seed(123);
        let mut b = RngStream::from_seed(123);
        let ga = Genome::random(&mut a);
        let gb = Genome::random(&mut b);
        assert_eq!(ga, gb, "same seed must give the same genome");
        for id in GeneId::ALL {
            let v = ga.value(id);
            assert!((0.0..=1.0).contains(&v), "gene {id:?} out of range: {v}");
        }
    }
}
