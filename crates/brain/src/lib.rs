//! Tiny evolvable neural networks (NEAT-style) with allocation-free evaluation.
//!
//! Each animal owns a small recurrent network that maps sensory inputs to
//! behavioral outputs. Topology is open-ended in the NEAT sense — structural
//! mutations *grow* hidden nodes and connections across generations — but capped
//! at a practical ceiling ([`MAX_HIDDEN`], [`MAX_CONNECTIONS`]) so a brain fits
//! in a fixed inline [`Brain`] component with no per-tick allocation.
//!
//! # Storage note
//!
//! The design plan calls for a shared SoA `BrainBank` resource to store all
//! brains contiguously. This first implementation instead stores each brain
//! *inline* in its component: it is `Copy`, so the ECS handles its lifecycle
//! (no bank allocator, no free-list, no despawn bookkeeping) and inheritance is
//! a copy-then-mutate. At the capped sizes this is a few hundred bytes per
//! animal; migrating to the contiguous `BrainBank` for cache locality is a
//! Phase 8 optimization. The [`Brain::evaluate`] contract — a pure,
//! allocation-free update over borrowed slices — is written so migration does
//! not change callers.
//!
//! # Determinism
//!
//! [`Brain::evaluate`] sums connection contributions in fixed storage order and
//! uses `tanh`, so it is deterministic. Construction and mutation draw from an
//! explicit [`RngStream`] in a fixed order.

use lifesim_genetics::{GeneId, Genome};
use lifesim_math::RngStream;
use serde::{Deserialize, Serialize};

/// Number of sensory inputs a brain reads (index 0 is a constant bias). The
/// `behavior` crate fills exactly this many, in an agreed order (see
/// `brain_update_system`): exteroception (food, threats, conspecifics) plus
/// proprioception (hunger, thirst, health, age, reproductive readiness) plus an
/// internal oscillator for rhythmic/temporal behaviour.
pub const INPUTS: usize = 14;

/// Number of outputs a brain produces. `behavior` reads exactly this many:
/// a steering heading (x, y), a speed/urgency throttle, a social approach drive,
/// a foraging eagerness, and an aggression bias.
pub const OUTPUTS: usize = 6;

/// Practical ceiling on hidden nodes (NEAT growth stops here). Raised alongside
/// the richer sensorimotor interface so more complex control can evolve.
pub const MAX_HIDDEN: usize = 12;

/// Practical ceiling on connections. Held at 32 so the inline `Brain` (and the
/// save format) stays within serde's derive support for fixed arrays, while the
/// extra hidden nodes above still enlarge the space of evolvable topologies.
pub const MAX_CONNECTIONS: usize = 32;

/// Length of the recurrent state vector: one slot per non-input node.
pub const MAX_STATE: usize = OUTPUTS + MAX_HIDDEN;

/// Weight magnitude bound for initialization and mutation.
const WEIGHT_BOUND: f32 = 2.0;

/// A directed, weighted edge. Nodes are indexed as: inputs `[0, INPUTS)`,
/// outputs `[INPUTS, INPUTS+OUTPUTS)`, hidden `[INPUTS+OUTPUTS, ...)`. `to` is
/// always a non-input node.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Connection {
    pub from: u8,
    pub to: u8,
    pub weight: f32,
}

impl Default for Connection {
    fn default() -> Self {
        Connection { from: 0, to: 0, weight: 0.0 }
    }
}

/// A small recurrent neural network, stored inline.
///
/// Only the first `conn_count` entries of `conns` and the first
/// `OUTPUTS + hidden` entries of `state` are meaningful.
#[derive(Clone, Copy, Debug, PartialEq, bevy_ecs::prelude::Component, Serialize, Deserialize)]
pub struct Brain {
    hidden: u8,
    conn_count: u8,
    conns: [Connection; MAX_CONNECTIONS],
    /// Previous-tick activations of the non-input nodes (recurrent memory).
    state: [f32; MAX_STATE],
}

impl Brain {
    /// Number of non-input nodes with recurrent state.
    #[inline]
    fn active_nodes(&self) -> usize {
        OUTPUTS + self.hidden as usize
    }

    /// Number of hidden nodes.
    #[inline]
    pub fn hidden_count(&self) -> usize {
        self.hidden as usize
    }

    /// Number of connections.
    #[inline]
    pub fn connection_count(&self) -> usize {
        self.conn_count as usize
    }

    /// Zero the recurrent state — a newborn starts with a blank working memory.
    #[inline]
    pub fn reset_state(&mut self) {
        self.state = [0.0; MAX_STATE];
    }

    /// Build an initial brain seeded from the genome's brain genes.
    ///
    /// The hidden-node count and connection density come from
    /// [`GeneId::BrainHiddenSeed`] / [`GeneId::BrainConnectivitySeed`]; weights
    /// and the specific wiring are drawn from `rng`. Every network is wired so
    /// each output has at least one incoming edge.
    pub fn from_genome(genome: &Genome, rng: &mut RngStream) -> Self {
        let hidden =
            ((genome.value(GeneId::BrainHiddenSeed) * MAX_HIDDEN as f32).round() as usize).min(MAX_HIDDEN);
        let node_count = INPUTS + OUTPUTS + hidden;

        let density = genome.value(GeneId::BrainConnectivitySeed);
        // At least one edge per output; up to the ceiling.
        let target =
            ((density * MAX_CONNECTIONS as f32).round() as usize).clamp(OUTPUTS, MAX_CONNECTIONS);

        let mut brain = Brain {
            hidden: hidden as u8,
            conn_count: 0,
            conns: [Connection::default(); MAX_CONNECTIONS],
            state: [0.0; MAX_STATE],
        };

        // Guarantee each output is driven by a random source.
        for out in 0..OUTPUTS {
            let from = rng.below(node_count as u64) as u8;
            brain.push_connection(from, (INPUTS + out) as u8, random_weight(rng));
        }
        // Fill the rest with random edges into any non-input node.
        while (brain.conn_count as usize) < target {
            let from = rng.below(node_count as u64) as u8;
            let to = (INPUTS + rng.below((OUTPUTS + hidden) as u64) as usize) as u8;
            brain.push_connection(from, to, random_weight(rng));
        }
        brain
    }

    /// Append a connection if there is room. Ignored if at capacity.
    #[inline]
    fn push_connection(&mut self, from: u8, to: u8, weight: f32) {
        if (self.conn_count as usize) < MAX_CONNECTIONS {
            self.conns[self.conn_count as usize] = Connection { from, to, weight };
            self.conn_count += 1;
        }
    }

    /// Evaluate one recurrent step: read `inputs`, update the recurrent state,
    /// and write `outputs`.
    ///
    /// Pure and allocation-free (a fixed stack scratch, no heap). Cyclic and
    /// backward edges read the *previous* step's activations (`self.state`), so
    /// evaluation is a single synchronous pass in fixed connection order —
    /// deterministic regardless of topology.
    ///
    /// `inputs` must have length [`INPUTS`]; `outputs` at least [`OUTPUTS`].
    pub fn evaluate(&mut self, inputs: &[f32], outputs: &mut [f32]) {
        debug_assert_eq!(inputs.len(), INPUTS);
        debug_assert!(outputs.len() >= OUTPUTS);

        let n = self.active_nodes();
        let mut sums = [0.0f32; MAX_STATE];
        for c in &self.conns[..self.conn_count as usize] {
            let from = c.from as usize;
            let src = if from < INPUTS {
                inputs[from]
            } else {
                self.state[from - INPUTS]
            };
            sums[c.to as usize - INPUTS] += c.weight * src;
        }
        for (state, &sum) in self.state.iter_mut().zip(sums.iter()).take(n) {
            *state = sum.tanh();
        }
        for (k, out) in outputs.iter_mut().enumerate().take(OUTPUTS) {
            *out = self.state[k];
        }
    }

    /// Mutate in place: perturb weights and, less often, grow the topology.
    ///
    /// `rate` in `[0, 1]` (typically the individual's mutation-rate gene) scales
    /// how much changes: it drives the per-weight perturbation probability and
    /// the odds of a structural add. Structural growth is capped at
    /// [`MAX_HIDDEN`] / [`MAX_CONNECTIONS`]. All draws are in fixed order.
    pub fn mutate(&mut self, rate: f32, rng: &mut RngStream) {
        let rate = rate.clamp(0.0, 1.0);
        let weight_prob = 0.02 + 0.28 * rate; // 2%..30% of weights nudged
        for i in 0..self.conn_count as usize {
            if rng.chance(weight_prob) {
                let delta = (rng.next_f32() + rng.next_f32() - 1.0) * WEIGHT_BOUND * 0.5;
                self.conns[i].weight =
                    (self.conns[i].weight + delta).clamp(-WEIGHT_BOUND, WEIGHT_BOUND);
            }
        }

        // Structural: add a connection.
        let add_conn_prob = 0.05 + 0.20 * rate;
        if rng.chance(add_conn_prob) {
            self.try_add_connection(rng);
        }
        // Structural: add a hidden node by splitting an existing connection.
        let add_node_prob = 0.02 + 0.10 * rate;
        if rng.chance(add_node_prob) {
            self.try_add_node(rng);
        }
    }

    /// Add one random connection into a non-input node, if there is room.
    fn try_add_connection(&mut self, rng: &mut RngStream) {
        if self.conn_count as usize >= MAX_CONNECTIONS {
            return;
        }
        let node_count = INPUTS + self.active_nodes();
        let from = rng.below(node_count as u64) as u8;
        let to = (INPUTS + rng.below(self.active_nodes() as u64) as usize) as u8;
        self.push_connection(from, to, random_weight(rng));
    }

    /// Add a hidden node that splits a random existing connection `a -> b` into
    /// `a -> h` (weight 1) and `h -> b` (the original weight), if there is room.
    fn try_add_node(&mut self, rng: &mut RngStream) {
        if self.hidden as usize >= MAX_HIDDEN
            || self.conn_count == 0
            || self.conn_count as usize + 2 > MAX_CONNECTIONS
        {
            return;
        }
        let idx = rng.below(self.conn_count as u64) as usize;
        let old = self.conns[idx];
        let h = (INPUTS + OUTPUTS + self.hidden as usize) as u8;
        self.hidden += 1;
        self.push_connection(old.from, h, 1.0);
        self.push_connection(h, old.to, old.weight);
    }

    /// Produce a child brain: a copy of `self` with a fresh (zeroed) recurrent
    /// state, then mutated. Brains are inherited from the gestating parent.
    pub fn inherit(&self, rate: f32, rng: &mut RngStream) -> Brain {
        let mut child = *self;
        child.reset_state();
        child.mutate(rate, rng);
        child
    }
}

/// A uniformly random weight in `[-WEIGHT_BOUND, WEIGHT_BOUND)`.
#[inline]
fn random_weight(rng: &mut RngStream) -> f32 {
    rng.range_f32(-WEIGHT_BOUND, WEIGHT_BOUND)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded_brain(seed: u64) -> (Brain, RngStream) {
        let mut rng = RngStream::from_seed(seed);
        let brain = Brain::from_genome(&Genome::uniform(0.5), &mut rng);
        (brain, rng)
    }

    #[test]
    fn built_brain_is_within_caps_and_wired() {
        let (brain, _) = seeded_brain(1);
        assert!(brain.hidden_count() <= MAX_HIDDEN);
        assert!(brain.connection_count() <= MAX_CONNECTIONS);
        assert!(brain.connection_count() >= OUTPUTS, "each output should be wired");
        for c in &brain.conns[..brain.connection_count()] {
            assert!((c.from as usize) < INPUTS + brain.active_nodes());
            assert!((c.to as usize) >= INPUTS);
            assert!((c.to as usize) < INPUTS + brain.active_nodes());
        }
    }

    #[test]
    fn evaluate_is_deterministic_and_bounded() {
        let (mut a, _) = seeded_brain(2);
        let mut b = a;
        let mut inputs = [0.0f32; INPUTS];
        for (i, v) in inputs.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin(); // arbitrary but fixed sensory vector
        }
        let mut oa = [0.0; OUTPUTS];
        let mut ob = [0.0; OUTPUTS];
        for _ in 0..10 {
            a.evaluate(&inputs, &mut oa);
            b.evaluate(&inputs, &mut ob);
        }
        assert_eq!(oa, ob, "same brain + inputs must give same outputs");
        for &o in &oa {
            assert!((-1.0..=1.0).contains(&o));
        }
    }

    #[test]
    fn mutation_respects_caps_and_weight_bounds() {
        let (mut brain, mut rng) = seeded_brain(3);
        for _ in 0..500 {
            brain.mutate(1.0, &mut rng);
            assert!(brain.hidden_count() <= MAX_HIDDEN);
            assert!(brain.connection_count() <= MAX_CONNECTIONS);
            for c in &brain.conns[..brain.connection_count()] {
                assert!(c.weight.abs() <= WEIGHT_BOUND + 1e-6);
                assert!((c.to as usize) >= INPUTS);
                assert!((c.to as usize) < INPUTS + brain.active_nodes());
                assert!((c.from as usize) < INPUTS + brain.active_nodes());
            }
        }
    }

    #[test]
    fn structural_mutation_can_grow_topology() {
        let mut rng = RngStream::from_seed(99);
        let mut genome = Genome::uniform(0.5);
        genome.set(GeneId::BrainHiddenSeed, 0.0); // start with no hidden nodes
        let mut brain = Brain::from_genome(&genome, &mut rng);
        assert_eq!(brain.hidden_count(), 0);
        for _ in 0..200 {
            brain.mutate(1.0, &mut rng);
        }
        assert!(brain.hidden_count() > 0, "structural mutation should add hidden nodes");
    }

    #[test]
    fn inherit_copies_resets_state_and_mutates() {
        let (mut parent, mut rng) = seeded_brain(4);
        let inputs = [1.0; INPUTS];
        let mut out = [0.0; OUTPUTS];
        for _ in 0..5 {
            parent.evaluate(&inputs, &mut out);
        }
        let child = parent.inherit(1.0, &mut rng);
        assert_eq!(child.state, [0.0; MAX_STATE]);

        // Determinism: same parent history + same stream => same child.
        let mut rng2 = RngStream::from_seed(4);
        let mut parent2 = Brain::from_genome(&Genome::uniform(0.5), &mut rng2);
        for _ in 0..5 {
            parent2.evaluate(&inputs, &mut out);
        }
        let child2 = parent2.inherit(1.0, &mut rng2);
        assert_eq!(child, child2);
    }
}
