//! Emergent-speciation bookkeeping.
//!
//! The *decisions* of speciation happen elsewhere — assortative mating in
//! [`crate::reproduction::mating_system`] (who is allowed to breed) and
//! [`Phylogeny::assign`] at birth (which clade an offspring belongs to). This
//! module runs the periodic housekeeping that keeps those decisions meaningful:
//!
//! - it recomputes each clade's **representative** as the centroid of its living
//!   members, so "distance to the mother clade" tracks where the population
//!   actually is rather than a stale founding genome, and
//! - it marks clades whose last member has died **extinct**, turning the
//!   phylogeny into a real record of lineages that arose and vanished.
//!
//! # Determinism
//!
//! Like every aggregation in the engine it is order-stable: members are gathered
//! and summed in ascending [`StableId`] order with compensated ([`kahan_sum`])
//! summation, so a clade's centroid is bit-for-bit reproducible regardless of
//! ECS iteration order. It draws no randomness and mutates only the
//! [`Phylogeny`] resource, so enabling it never perturbs any other subsystem's
//! RNG streams.

use std::collections::BTreeMap;

use bevy_ecs::prelude::{With, World};
use lifesim_biology::Alive;
use lifesim_common::StableId;
use lifesim_genetics::{GeneId, Genome, GENOME_LEN};
use lifesim_math::kahan_sum;
use lifesim_species::{Clade, Phylogeny};

use crate::clock::SimClock;

/// How often the speciation bookkeeping runs, in ticks (every 5 s at 60 Hz).
///
/// Recomputing centroids is O(living animals), so it runs far below the base
/// tick rate; between passes the representatives are simply slightly stale,
/// which only softens the species boundary, never breaks determinism.
pub const SPECIATION_PERIOD_TICKS: u64 = 300;

/// System: refresh clade representatives from living members and retire extinct
/// clades.
///
/// Exclusive and gated on [`Phylogeny`] existing (i.e. speciation enabled). See
/// the module docs for the determinism guarantees.
pub fn speciation_system(world: &mut World) {
    let tick = world.resource::<SimClock>().tick.0;

    // 1. Gather (clade, stable_id, genome) for every living animal, in StableId
    //    order — the canonical order all downstream summation uses.
    let mut rows: Vec<(u32, StableId, Genome)> = Vec::new();
    {
        let mut q = world.query_filtered::<(&Clade, &StableId, &Genome), With<Alive>>();
        for (clade, id, genome) in q.iter(world) {
            rows.push((clade.0, *id, *genome));
        }
    }
    // StableIds are unique, so an unstable sort gives the same order, faster.
    rows.sort_unstable_by_key(|(_, id, _)| id.0);

    // 2. Group row indices by clade. BTreeMap keeps the pass deterministic and,
    //    because `rows` is already StableId-sorted, each clade's index list is
    //    too — so the Kahan sums below run in a fixed order.
    let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, (clade, _, _)) in rows.iter().enumerate() {
        groups.entry(*clade).or_default().push(i);
    }

    let mut phylo = world.resource_mut::<Phylogeny>();

    // 3. Recompute each populated clade's centroid representative.
    for (clade, idxs) in &groups {
        let inv = 1.0f64 / idxs.len() as f64;
        let mut means = [0.0f32; GENOME_LEN];
        for gene in GeneId::ALL {
            let sum = kahan_sum(idxs.iter().map(|&i| rows[i].2.value(gene) as f64));
            means[gene.index()] = (sum * inv) as f32;
        }
        phylo.set_representative(Clade(*clade), Genome::from_values(&means), idxs.len() as u32);
    }

    // 4. Any extant clade absent from this pass has no living members — extinct.
    let extinct: Vec<Clade> = phylo
        .clades()
        .iter()
        .filter(|r| r.is_extant() && !groups.contains_key(&r.id.0))
        .map(|r| r.id)
        .collect();
    for c in extinct {
        phylo.mark_extinct(c, tick);
    }
}
