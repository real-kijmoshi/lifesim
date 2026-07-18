//! Stable, serializable entity identity.
//!
//! Bevy's `Entity` index is reused after despawn and is not stable across a
//! save/load cycle, so it cannot anchor lineage, memory references, or
//! reproducible RNG derivation. [`StableId`] is a monotonic id assigned at
//! spawn that persists for the life of the simulation and through saves.

use bevy_ecs::prelude::{Component, Resource};
use serde::{Deserialize, Serialize};

/// A globally unique, monotonically assigned identifier for a simulated entity.
///
/// Unlike a Bevy `Entity`, a `StableId` is never reused, so it is safe to store
/// inside memories, parentage records, and cross-entity references, and to feed
/// into `lifesim_math::derive_seed` for per-entity RNG streams. It is an ECS
/// [`Component`] so every animal carries its stable identity.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Component,
    Serialize,
    Deserialize,
)]
pub struct StableId(pub u64);

impl StableId {
    /// The raw numeric value, e.g. for RNG seed derivation.
    #[inline]
    pub fn get(self) -> u64 {
        self.0
    }
}

/// Hands out fresh [`StableId`]s in strictly increasing order.
///
/// Kept as a simple counter so the assignment order is deterministic given a
/// deterministic spawn order, and so it serializes trivially with the world.
/// Stored as an ECS [`Resource`] so births can allocate ids at runtime.
#[derive(Clone, Debug, Default, Resource, Serialize, Deserialize)]
pub struct StableIdAllocator {
    next: u64,
}

impl StableIdAllocator {
    /// A fresh allocator starting at id 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate the next unused id.
    #[inline]
    pub fn allocate(&mut self) -> StableId {
        let id = StableId(self.next);
        self.next += 1;
        id
    }

    /// How many ids have been allocated so far.
    #[inline]
    pub fn allocated_count(&self) -> u64 {
        self.next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_monotonic_and_unique() {
        let mut alloc = StableIdAllocator::new();
        let a = alloc.allocate();
        let b = alloc.allocate();
        let c = alloc.allocate();
        assert_eq!(a, StableId(0));
        assert_eq!(b, StableId(1));
        assert_eq!(c, StableId(2));
        assert!(a < b && b < c);
        assert_eq!(alloc.allocated_count(), 3);
    }
}
