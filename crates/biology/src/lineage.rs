//! Lineage bookkeeping: who begat whom, and how many generations deep.
//!
//! Both records key on [`StableId`], the durable per-entity id, rather than on
//! Bevy `Entity` handles (which are reused once an entity despawns): a parent
//! may be long dead and its remains decayed away by the time a descendant is
//! examined, but its `StableId` still names it uniquely. Founders carry
//! [`Generation(0)`](Generation) and no [`Parentage`]; every animal born in the
//! simulation gets both.

use bevy_ecs::prelude::Component;
use lifesim_common::{SimTick, StableId};
use serde::{Deserialize, Serialize};

/// The parents of an animal born in the simulation, recorded by durable id.
///
/// Present only on in-sim newborns — founders have no parents and so carry no
/// `Parentage`. The `mother` is the gestating parent (the lower-`StableId`
/// member of the pair; see the reproduction pipeline).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Component, Serialize, Deserialize)]
pub struct Parentage {
    /// The gestating parent.
    pub mother: StableId,
    /// The other parent.
    pub father: StableId,
    /// The tick this animal was born.
    pub birth_tick: SimTick,
}

/// How many generations of in-sim reproduction separate an animal from the
/// founding population.
///
/// Founders are generation 0; each newborn is one generation deeper than its
/// mother. Carried by every animal so trait statistics can be grouped by
/// generation.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Component, Serialize, Deserialize,
)]
pub struct Generation(pub u32);

impl Generation {
    /// The generation of a child of a parent in this generation.
    #[inline]
    pub fn child(self) -> Generation {
        Generation(self.0 + 1)
    }
}
