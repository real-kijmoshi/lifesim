//! Emergent species — the phylogeny that speciation discovers at runtime.
//!
//! [`SpeciesId`](crate::SpeciesId) is a *seeded* founding archetype: a region of
//! gene space a founder population is drawn from. A [`Clade`] is different — it
//! is discovered while the simulation runs, as lineages drift apart. Nothing
//! about a clade is authored: it exists only because some ancestor's descendants
//! diverged past the reproductive-isolation threshold and stopped interbreeding.
//!
//! The [`Phylogeny`] resource is the growing tree of those clades. Each
//! [`CladeRecord`] remembers where it split from (`parent`), when it was founded
//! and (if it died out) when it went extinct, and a *representative* genome —
//! the running centroid of its living members, refreshed periodically by the
//! `simulation` crate's speciation system. New species are minted by
//! [`Phylogeny::assign`] at birth: an offspring that lands within `threshold` of
//! its mother clade's representative joins it; one that has drifted beyond that
//! founds a new clade descending from the mother's.
//!
//! The whole mechanism is a pure function of genomes and a fixed clade-id
//! allocation order, so — like everything else in the engine — it is
//! deterministic. Clade ids are dense (`0..len`) and never reused, so a
//! [`Clade`] doubles as an index into the record vector.

use bevy_ecs::prelude::{Component, Resource};
use lifesim_genetics::Genome;
use serde::{Deserialize, Serialize};

use crate::SpeciesId;

/// An emergent species: a node in the [`Phylogeny`].
///
/// Carried as a component on every animal when speciation is enabled. Unlike
/// [`SpeciesId`](crate::SpeciesId) it is assigned at *birth*, not at founding,
/// and a lineage's clade can change from its parent's when it diverges enough to
/// be a new species. The wrapped `u32` is also the clade's index in
/// [`Phylogeny::clades`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Component, Serialize, Deserialize)]
pub struct Clade(pub u32);

/// Tunables for emergent speciation, held as a resource when it is enabled.
///
/// Absent (the default) means speciation is off and the simulation behaves
/// exactly as it did before this feature: no clades, no assortative mating.
#[derive(Clone, Copy, Debug, PartialEq, Resource, Serialize, Deserialize)]
pub struct SpeciationConfig {
    /// RMS genetic distance (see [`Genome::distance`]) that defines a species
    /// boundary. Two animals farther apart than this cannot interbreed
    /// (assortative mating), and an offspring farther than this from its mother
    /// clade's representative founds a new clade.
    pub isolation_threshold: f32,
}

impl Default for SpeciationConfig {
    fn default() -> Self {
        // RMS distance is in [0, 1]. Two members of one founding archetype sit
        // ~0.2 apart, so this default (just above that spread) keeps a cohesive
        // population interbreeding while still applying real assortative
        // pressure at the tails — a subpopulation that drifts coherently away
        // from its clade centroid crosses it and buds off. Lower it (e.g. 0.16)
        // for stronger, faster isolation at the cost of some reproduction;
        // raise it toward 0.30 to effectively disable the barrier.
        Self { isolation_threshold: 0.22 }
    }
}

/// One node of the [`Phylogeny`]: an emergent species and its origin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CladeRecord {
    /// This clade's own id (equal to its index in [`Phylogeny::clades`]).
    pub id: Clade,
    /// The clade it split from, or `None` for a founding (root) clade.
    pub parent: Option<Clade>,
    /// The seeded archetype this whole branch ultimately descends from — carried
    /// down every split so a clade always knows its founding lineage.
    pub origin_species: SpeciesId,
    /// Tick at which the clade came into existence.
    pub founded_tick: u64,
    /// Tick at which the last member died, or `None` while it is still extant.
    pub extinct_tick: Option<u64>,
    /// Running centroid of the clade's living members — the yardstick new
    /// offspring are measured against. Refreshed by the speciation system.
    pub representative: Genome,
    /// Living members counted at the last bookkeeping pass (0 once extinct).
    pub members: u32,
}

impl CladeRecord {
    /// Whether the clade still has living members.
    #[inline]
    pub fn is_extant(&self) -> bool {
        self.extinct_tick.is_none()
    }
}

/// The tree of emergent species discovered so far.
///
/// Grows monotonically: clades are appended and never removed (extinction is
/// recorded, not deleted), so ids stay stable for the whole run and a saved
/// phylogeny restores exactly.
#[derive(Clone, Debug, Default, Resource, Serialize, Deserialize)]
pub struct Phylogeny {
    clades: Vec<CladeRecord>,
}

impl Phylogeny {
    /// An empty phylogeny.
    pub fn new() -> Self {
        Self::default()
    }

    /// Found a new root clade (no parent) for a seeded archetype.
    pub fn found_root(&mut self, origin: SpeciesId, representative: Genome, tick: u64) -> Clade {
        self.push(None, origin, representative, tick)
    }

    /// Split a new clade off `parent`, inheriting the parent's founding
    /// archetype. Used when an offspring has diverged past the isolation
    /// threshold.
    pub fn derive(&mut self, parent: Clade, representative: Genome, tick: u64) -> Clade {
        let origin = self.get(parent).map_or(SpeciesId(0), |r| r.origin_species);
        self.push(Some(parent), origin, representative, tick)
    }

    /// Decide an offspring's clade: it stays in its mother's clade if it is
    /// within `threshold` of that clade's representative genome, otherwise it
    /// founds a new clade descending from the mother's.
    ///
    /// This is the single point at which new species come into being. It is a
    /// pure function of the genomes and the current tree, so the same birth
    /// (same offspring genome, same mother clade) always yields the same result.
    pub fn assign(
        &mut self,
        mother_clade: Clade,
        offspring: &Genome,
        threshold: f32,
        tick: u64,
    ) -> Clade {
        match self.get(mother_clade) {
            Some(rec) if rec.representative.distance(offspring) > threshold => {
                self.derive(mother_clade, *offspring, tick)
            }
            // Within the threshold — or an unknown mother clade, defensively —
            // the offspring simply inherits the mother's clade.
            _ => mother_clade,
        }
    }

    /// Refresh a clade's representative genome and living-member count.
    pub fn set_representative(&mut self, clade: Clade, representative: Genome, members: u32) {
        if let Some(r) = self.get_mut(clade) {
            r.representative = representative;
            r.members = members;
        }
    }

    /// Record that a clade has died out (idempotent — the first extinction tick
    /// wins).
    pub fn mark_extinct(&mut self, clade: Clade, tick: u64) {
        if let Some(r) = self.get_mut(clade) {
            if r.extinct_tick.is_none() {
                r.extinct_tick = Some(tick);
                r.members = 0;
            }
        }
    }

    /// Look up a clade record.
    #[inline]
    pub fn get(&self, clade: Clade) -> Option<&CladeRecord> {
        self.clades.get(clade.0 as usize)
    }

    /// Mutable clade lookup.
    #[inline]
    pub fn get_mut(&mut self, clade: Clade) -> Option<&mut CladeRecord> {
        self.clades.get_mut(clade.0 as usize)
    }

    /// A clade's current representative genome.
    #[inline]
    pub fn representative(&self, clade: Clade) -> Option<Genome> {
        self.get(clade).map(|r| r.representative)
    }

    /// Every clade record ever created, in id order.
    #[inline]
    pub fn clades(&self) -> &[CladeRecord] {
        &self.clades
    }

    /// Total number of clades ever created (extant and extinct).
    #[inline]
    pub fn len(&self) -> usize {
        self.clades.len()
    }

    /// Whether no clade has been created yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clades.is_empty()
    }

    /// Number of clades that still have living members.
    pub fn extant_count(&self) -> usize {
        self.clades.iter().filter(|r| r.is_extant()).count()
    }

    fn push(
        &mut self,
        parent: Option<Clade>,
        origin: SpeciesId,
        representative: Genome,
        tick: u64,
    ) -> Clade {
        let id = Clade(self.clades.len() as u32);
        self.clades.push(CladeRecord {
            id,
            parent,
            origin_species: origin,
            founded_tick: tick,
            extinct_tick: None,
            representative,
            members: 0,
        });
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lifesim_genetics::GeneId;

    #[test]
    fn root_clades_get_sequential_ids_and_no_parent() {
        let mut p = Phylogeny::new();
        let a = p.found_root(SpeciesId(0), Genome::uniform(0.2), 0);
        let b = p.found_root(SpeciesId(1), Genome::uniform(0.8), 0);
        assert_eq!(a, Clade(0));
        assert_eq!(b, Clade(1));
        assert_eq!(p.len(), 2);
        assert_eq!(p.extant_count(), 2);
        assert!(p.get(a).unwrap().parent.is_none());
        assert_eq!(p.get(b).unwrap().origin_species, SpeciesId(1));
    }

    #[test]
    fn assign_keeps_similar_offspring_in_the_mother_clade() {
        let mut p = Phylogeny::new();
        let root = p.found_root(SpeciesId(0), Genome::uniform(0.5), 0);
        // An offspring one small step away stays put; no new clade is created.
        let mut offspring = Genome::uniform(0.5);
        offspring.set(GeneId::BodySize, 0.55);
        let clade = p.assign(root, &offspring, 0.14, 100);
        assert_eq!(clade, root);
        assert_eq!(p.len(), 1, "a similar offspring must not create a species");
    }

    #[test]
    fn assign_splits_a_diverged_offspring_into_a_child_clade() {
        let mut p = Phylogeny::new();
        let root = p.found_root(SpeciesId(3), Genome::uniform(0.5), 0);
        // An offspring far from the representative founds a new clade whose
        // parent is the mother clade and whose origin is carried down.
        let far = Genome::uniform(0.95);
        let child = p.assign(root, &far, 0.14, 250);
        assert_eq!(child, Clade(1));
        assert_ne!(child, root);
        assert_eq!(p.len(), 2);
        let rec = p.get(child).unwrap();
        assert_eq!(rec.parent, Some(root));
        assert_eq!(rec.origin_species, SpeciesId(3), "founding archetype descends the split");
        assert_eq!(rec.founded_tick, 250);
        assert_eq!(rec.representative, far, "the diverged offspring seeds the new clade");
    }

    #[test]
    fn extinction_is_recorded_once() {
        let mut p = Phylogeny::new();
        let c = p.found_root(SpeciesId(0), Genome::uniform(0.5), 0);
        assert_eq!(p.extant_count(), 1);
        p.mark_extinct(c, 900);
        assert_eq!(p.extant_count(), 0);
        assert_eq!(p.get(c).unwrap().extinct_tick, Some(900));
        // A later mark does not overwrite the first extinction tick.
        p.mark_extinct(c, 1500);
        assert_eq!(p.get(c).unwrap().extinct_tick, Some(900));
    }

    #[test]
    fn set_representative_tracks_the_living_centroid() {
        let mut p = Phylogeny::new();
        let c = p.found_root(SpeciesId(0), Genome::uniform(0.5), 0);
        let moved = Genome::uniform(0.6);
        p.set_representative(c, moved, 42);
        assert_eq!(p.representative(c), Some(moved));
        assert_eq!(p.get(c).unwrap().members, 42);
    }

    #[test]
    fn assignment_chain_is_deterministic() {
        // Two independent phylogenies fed the same births produce identical
        // trees: a root, a first split off it, then a further split off that.
        fn build() -> Phylogeny {
            let mut p = Phylogeny::new();
            let root = p.found_root(SpeciesId(0), Genome::uniform(0.5), 0);
            let child = p.assign(root, &Genome::uniform(0.95), 0.14, 10);
            let _ = p.assign(child, &Genome::uniform(0.05), 0.14, 20);
            p
        }
        assert_eq!(build().clades(), build().clades());
        assert_eq!(build().len(), 3, "root + two splits");
    }
}
