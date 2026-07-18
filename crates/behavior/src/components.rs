//! Behavioral state components: personality, perception, memory, drives, goal.
//!
//! None of these branch on species. `Personality` is expressed from the genome
//! exactly like a physical trait; perception ranges come from the phenotype;
//! and the memory/drive/goal machinery is universal — a "predator" and a "prey"
//! run the identical code and differ only in their genes.

use bevy_ecs::prelude::Component;
use glam::Vec2;
use lifesim_genetics::{GeneId, Genome};
use lifesim_math::RngStream;
use serde::{Deserialize, Serialize};

/// The nine personality axes, each expressed directly from a personality gene.
///
/// These bias behavior (how boldly to flee, how strongly to explore) without
/// determining it — two animals with identical needs but different personalities
/// act differently.
#[derive(Clone, Copy, Debug, PartialEq, Component, Serialize, Deserialize)]
pub struct Personality {
    pub aggression: f32,
    pub boldness: f32,
    pub sociability: f32,
    pub curiosity: f32,
    pub activity: f32,
    pub caution: f32,
    pub persistence: f32,
    pub cooperation: f32,
    pub parental_care: f32,
}

impl Personality {
    /// Express personality from the genome's nine personality loci.
    pub fn from_genome(genome: &Genome) -> Self {
        Self {
            aggression: genome.value(GeneId::Aggression),
            boldness: genome.value(GeneId::Boldness),
            sociability: genome.value(GeneId::Sociability),
            curiosity: genome.value(GeneId::Curiosity),
            activity: genome.value(GeneId::Activity),
            caution: genome.value(GeneId::Caution),
            persistence: genome.value(GeneId::Persistence),
            cooperation: genome.value(GeneId::Cooperation),
            parental_care: genome.value(GeneId::ParentalCare),
        }
    }
}

/// The brain's motor output for this step, written by the brain-update system
/// and consumed by the decision system.
///
/// The evolvable network now shapes movement in several ways at once — where to
/// roam, how fast, whether to approach or avoid others, how eager to feed, how
/// aggressive to be. The reliable need-driven reflexes (flee a close threat,
/// rush to food when starving) still take precedence in [`crate::decide_system`],
/// so an unfit brain cannot get an animal killed outright; but between crises the
/// brain is in control, so *how* an animal behaves is fully under selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Component, Serialize, Deserialize)]
pub struct BrainDrive {
    /// Desired wander heading (unit vector, or zero for "no preference").
    pub wander: Vec2,
    /// Speed throttle in `[0, 1]`: how fast to cruise when not in a reflex — an
    /// evolvable trade-off between covering ground and conserving energy.
    pub speed: f32,
    /// Social drive in `[-1, 1]`: negative avoids conspecifics (territoriality),
    /// positive approaches them (herding, mate-seeking).
    pub social: f32,
    /// Foraging eagerness in `[0, 1]`: how readily to break off to feed.
    pub forage: f32,
    /// Aggression bias in `[0, 1]`: disposition to stand and fight vs. flee.
    pub aggression: f32,
}

/// The animal's current sensory snapshot, refreshed by the perception system.
#[derive(Clone, Copy, Debug, Default, PartialEq, Component, Serialize, Deserialize)]
pub struct Perception {
    /// World position of the best food seen within sight range, if any.
    pub food_target: Option<Vec2>,
    /// Standing biomass at that target.
    pub food_biomass: f32,
    /// Biomass in the animal's own chunk right now (what it could eat).
    pub food_here: f32,
    /// A sensed threat position within range, if any.
    pub threat: Option<Vec2>,
}

/// Motivational drives derived from physiological need, in `[0, 1]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Component, Serialize, Deserialize)]
pub struct Drives {
    /// Rises as energy falls.
    pub hunger: f32,
    /// Rises as hydration falls.
    pub thirst: f32,
    /// Rises with a nearby threat, scaled by caution.
    pub fear: f32,
}

/// What the animal is currently trying to do. Chosen by the goal system from
/// drives, perception, and memory.
#[derive(Clone, Copy, Debug, PartialEq, Component, Serialize, Deserialize)]
pub enum Goal {
    /// Roam in a heading (unit vector), re-rolled occasionally.
    Wander(Vec2),
    /// Move toward a food location (seen or recalled).
    SeekFood(Vec2),
    /// Move away from a threat (unit direction).
    Flee(Vec2),
}

impl Default for Goal {
    fn default() -> Self {
        Goal::Wander(Vec2::X)
    }
}

/// Number of food locations an animal can remember at once.
pub const MEMORY_CAPACITY: usize = 8;

/// If a newly-seen food location is within this distance of an existing memory,
/// it reinforces that memory instead of creating a new slot.
const REINFORCE_RADIUS: f32 = 16.0;

/// Maximum position error injected when *recalling* a fully-decayed memory. The
/// corruption grows as a memory fades, so stale memories point vaguely rather
/// than precisely — false-ish memories, produced at recall time, never by
/// corrupting the stored data.
const MAX_RECALL_JITTER: f32 = 24.0;

/// One remembered food location. `strength == 0` marks an empty slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct FoodMemory {
    pos: Vec2,
    strength: f32,
}

/// A small fixed-capacity memory of food locations, with fading strength and
/// recall-time position corruption. Fixed inline storage — no per-tick
/// allocation.
#[derive(Clone, Copy, Debug, PartialEq, Component, Serialize, Deserialize)]
pub struct Memory {
    slots: [FoodMemory; MEMORY_CAPACITY],
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            slots: [FoodMemory::default(); MEMORY_CAPACITY],
        }
    }
}

impl Memory {
    /// Record (or reinforce) a food location at full strength.
    ///
    /// A location near an existing memory refreshes it; otherwise it overwrites
    /// the weakest slot, so the strongest memories are retained.
    pub fn remember(&mut self, pos: Vec2) {
        // Reinforce the nearest existing memory if close enough.
        if let Some(slot) = self
            .slots
            .iter_mut()
            .filter(|s| s.strength > 0.0)
            .find(|s| s.pos.distance(pos) <= REINFORCE_RADIUS)
        {
            slot.pos = pos;
            slot.strength = 1.0;
            return;
        }
        // Otherwise replace the weakest slot (empties have strength 0).
        let weakest = self
            .slots
            .iter_mut()
            .min_by(|a, b| a.strength.total_cmp(&b.strength))
            .expect("memory has slots");
        weakest.pos = pos;
        weakest.strength = 1.0;
    }

    /// Fade every memory by `amount`; fully-faded slots become empty.
    pub fn decay(&mut self, amount: f32) {
        for slot in &mut self.slots {
            if slot.strength > 0.0 {
                slot.strength = (slot.strength - amount).max(0.0);
            }
        }
    }

    /// Recall the strongest remembered location, with position error that grows
    /// as the memory fades (corruption applied here, at recall — the stored
    /// position is never mutated). Returns `None` if nothing is remembered.
    pub fn recall(&self, rng: &mut RngStream) -> Option<Vec2> {
        let best = self
            .slots
            .iter()
            .filter(|s| s.strength > 0.0)
            .max_by(|a, b| a.strength.total_cmp(&b.strength))?;
        let jitter = (1.0 - best.strength) * MAX_RECALL_JITTER;
        let offset = Vec2::new(
            rng.range_f32(-jitter, jitter),
            rng.range_f32(-jitter, jitter),
        );
        Some(best.pos + offset)
    }

    /// Strength of the strongest memory (0 if empty). For tests/inspection.
    pub fn peak_strength(&self) -> f32 {
        self.slots
            .iter()
            .map(|s| s.strength)
            .fold(0.0, f32::max)
    }

    /// Number of non-empty memory slots. For tests/inspection.
    pub fn remembered_count(&self) -> usize {
        self.slots.iter().filter(|s| s.strength > 0.0).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn personality_reads_all_nine_axes() {
        let mut g = Genome::uniform(0.5);
        g.set(GeneId::Aggression, 0.1);
        g.set(GeneId::ParentalCare, 0.9);
        let p = Personality::from_genome(&g);
        assert_eq!(p.aggression, 0.1);
        assert_eq!(p.parental_care, 0.9);
        assert_eq!(p.curiosity, 0.5);
    }

    #[test]
    fn memory_reinforces_nearby_and_replaces_weakest() {
        let mut m = Memory::default();
        m.remember(Vec2::new(100.0, 100.0));
        assert_eq!(m.remembered_count(), 1);
        // A nearby sighting reinforces rather than adding a slot.
        m.remember(Vec2::new(105.0, 100.0));
        assert_eq!(m.remembered_count(), 1);
        // A far one adds a slot.
        m.remember(Vec2::new(500.0, 500.0));
        assert_eq!(m.remembered_count(), 2);
    }

    #[test]
    fn memory_decays_to_empty() {
        let mut m = Memory::default();
        m.remember(Vec2::new(10.0, 10.0));
        assert_eq!(m.peak_strength(), 1.0);
        m.decay(0.4);
        assert!((m.peak_strength() - 0.6).abs() < 1e-6);
        m.decay(1.0);
        assert_eq!(m.remembered_count(), 0);
    }

    #[test]
    fn recall_of_a_fresh_memory_is_exact() {
        let mut m = Memory::default();
        let pos = Vec2::new(42.0, 42.0);
        m.remember(pos);
        let mut rng = RngStream::from_seed(1);
        // Full strength => zero jitter => exact recall.
        assert_eq!(m.recall(&mut rng), Some(pos));
    }

    #[test]
    fn recall_of_a_faded_memory_is_corrupted_but_close() {
        let mut m = Memory::default();
        let pos = Vec2::new(200.0, 200.0);
        m.remember(pos);
        m.decay(0.5); // strength 0.5 => jitter up to 12 units
        let mut rng = RngStream::from_seed(7);
        let recalled = m.recall(&mut rng).unwrap();
        let err = recalled.distance(pos);
        assert!(err > 0.0, "faded memory should be corrupted");
        assert!(err <= 0.5 * MAX_RECALL_JITTER * std::f32::consts::SQRT_2 + 1e-3);
    }

    #[test]
    fn empty_memory_recalls_nothing() {
        let m = Memory::default();
        let mut rng = RngStream::from_seed(3);
        assert_eq!(m.recall(&mut rng), None);
    }
}
