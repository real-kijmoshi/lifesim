//! Per-entity deterministic RNG, stored as a component.

use bevy_ecs::prelude::Component;
use lifesim_math::RngStream;
use serde::{Deserialize, Serialize};

/// An entity's private random stream.
///
/// Wrapping [`RngStream`] as a component lets any system draw entity-local
/// randomness (decisions, mutation, noise) without a shared global RNG, so
/// results never depend on iteration or thread order. Lives in `biology`
/// because it is the lowest ECS-aware crate every consumer (behavior,
/// reproduction, disease) already depends on.
#[derive(Clone, Debug, Component, Serialize, Deserialize)]
pub struct EntityRng(pub RngStream);

impl EntityRng {
    /// Construct from a master seed and the entity's stable id.
    #[inline]
    pub fn new(master_seed: u64, stable_id: u64, salt: u64) -> Self {
        Self(RngStream::from_derived(master_seed, stable_id, salt))
    }
}
