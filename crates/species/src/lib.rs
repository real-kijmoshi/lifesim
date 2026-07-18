//! Species as *data*, never as code.
//!
//! A species is a [`SpeciesTemplate`] entry in the [`SpeciesRegistry`] resource;
//! entities reference it by [`SpeciesId`] index. No system ever branches on
//! "which species" to decide behavior — templates only supply baseline
//! parameters (and, from Phase 3, the genome ranges an individual's genome is
//! sampled from). This is what lets "hundreds of species" coexist with a single
//! set of systems.

use bevy_ecs::prelude::{Component, Resource};
use lifesim_genetics::{GeneId, Genome};
use lifesim_math::RngStream;
use serde::{Deserialize, Serialize};

mod phylogeny;

pub use phylogeny::{Clade, CladeRecord, Phylogeny, SpeciationConfig};

/// Index of a species template within the [`SpeciesRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Component, Serialize, Deserialize)]
pub struct SpeciesId(pub u32);

/// Baseline parameters shared by all members of a species.
///
/// Phase 2 carries only survival parameters; anatomy and genome ranges are
/// added in Phase 3. Held once per species in the registry rather than copied
/// onto every entity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpeciesTemplate {
    /// Human-readable name (for debugging/inspection only).
    pub name: String,
    /// The archetype's central genome: founders of this species are sampled
    /// around it. This is the *only* thing that distinguishes species — a region
    /// of gene space, expressed through the same phenotype/behavior code as
    /// every other animal. There is no per-species logic anywhere.
    pub founder_center: Genome,
    /// Half-width of the uniform noise added to each gene when sampling a
    /// founder, so a species starts as a cloud around its center rather than
    /// identical clones.
    pub founder_spread: f32,
}

impl SpeciesTemplate {
    /// A neutral archetype centered on the midpoint genome (all traits ~0.5).
    pub fn generic() -> Self {
        Self {
            name: "generic".to_string(),
            founder_center: Genome::uniform(0.5),
            founder_spread: 0.3,
        }
    }

    /// A plant-eating archetype: low carnivory, otherwise varied.
    pub fn herbivore() -> Self {
        let mut center = Genome::uniform(0.5);
        center.set(GeneId::Carnivory, 0.1);
        Self {
            name: "herbivore".to_string(),
            founder_center: center,
            founder_spread: 0.25,
        }
    }

    /// A hunting archetype: high carnivory, strength, and speed.
    pub fn carnivore() -> Self {
        let mut center = Genome::uniform(0.5);
        center.set(GeneId::Carnivory, 0.9);
        center.set(GeneId::Strength, 0.75);
        center.set(GeneId::MaxSpeed, 0.7);
        Self {
            name: "carnivore".to_string(),
            founder_center: center,
            founder_spread: 0.2,
        }
    }

    /// Sample a founder genome for this species: each gene is its archetype
    /// center jittered by up to `founder_spread`, clamped into range. Draws in
    /// fixed `GeneId` order for determinism.
    pub fn sample_founder(&self, rng: &mut RngStream) -> Genome {
        let mut genome = self.founder_center;
        for id in GeneId::ALL {
            let jittered =
                genome.value(id) + rng.range_f32(-self.founder_spread, self.founder_spread);
            genome.set(id, jittered);
        }
        genome
    }
}

/// Registry of all species templates, indexed by [`SpeciesId`].
#[derive(Clone, Debug, Default, Resource, Serialize, Deserialize)]
pub struct SpeciesRegistry {
    templates: Vec<SpeciesTemplate>,
}

impl SpeciesRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry containing only the generic template at index 0.
    pub fn with_generic() -> Self {
        let mut registry = Self::new();
        registry.add(SpeciesTemplate::generic());
        registry
    }

    /// A registry seeded with the standard archetypes: herbivore at index 0,
    /// carnivore at index 1. A realistic starting biosphere is mostly herbivores
    /// with a carnivore minority (see the founder-distribution logic in
    /// `simulation`).
    pub fn with_archetypes() -> Self {
        let mut registry = Self::new();
        registry.add(SpeciesTemplate::herbivore());
        registry.add(SpeciesTemplate::carnivore());
        registry
    }

    /// Add a template, returning its assigned [`SpeciesId`].
    pub fn add(&mut self, template: SpeciesTemplate) -> SpeciesId {
        let id = SpeciesId(self.templates.len() as u32);
        self.templates.push(template);
        id
    }

    /// Look up a template by id.
    pub fn get(&self, id: SpeciesId) -> Option<&SpeciesTemplate> {
        self.templates.get(id.0 as usize)
    }

    /// Number of registered species.
    pub fn len(&self) -> usize {
        self.templates.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.templates.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_assigns_sequential_ids() {
        let mut r = SpeciesRegistry::new();
        let a = r.add(SpeciesTemplate::generic());
        let b = r.add(SpeciesTemplate::generic());
        assert_eq!(a, SpeciesId(0));
        assert_eq!(b, SpeciesId(1));
        assert_eq!(r.len(), 2);
        assert!(r.get(a).is_some());
        assert!(r.get(SpeciesId(99)).is_none());
    }

    #[test]
    fn generic_registry_has_one_species() {
        let r = SpeciesRegistry::with_generic();
        assert_eq!(r.len(), 1);
        assert_eq!(r.get(SpeciesId(0)).unwrap().name, "generic");
    }

    #[test]
    fn archetypes_sample_founders_in_their_diet_band() {
        let r = SpeciesRegistry::with_archetypes();
        assert_eq!(r.len(), 2);
        let herbivore = r.get(SpeciesId(0)).unwrap();
        let carnivore = r.get(SpeciesId(1)).unwrap();
        assert_eq!(herbivore.name, "herbivore");
        assert_eq!(carnivore.name, "carnivore");

        let mut rng = RngStream::from_seed(1);
        for _ in 0..50 {
            let h = herbivore.sample_founder(&mut rng);
            let c = carnivore.sample_founder(&mut rng);
            assert!(h.value(GeneId::Carnivory) < 0.5, "herbivore should be low-carnivory");
            assert!(c.value(GeneId::Carnivory) > 0.5, "carnivore should be high-carnivory");
            for id in GeneId::ALL {
                assert!((0.0..=1.0).contains(&h.value(id)));
                assert!((0.0..=1.0).contains(&c.value(id)));
            }
        }
    }

    #[test]
    fn sample_founder_is_deterministic() {
        let t = SpeciesTemplate::herbivore();
        let a = t.sample_founder(&mut RngStream::from_seed(9));
        let b = t.sample_founder(&mut RngStream::from_seed(9));
        assert_eq!(a, b);
    }
}
