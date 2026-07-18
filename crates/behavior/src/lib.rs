//! Perception, memory, personality, drives, and goal-directed behavior.
//!
//! This crate is the animal's mind at the *mechanism* level: it perceives the
//! world, fades and consults a small memory of food locations, converts needs
//! into drives, arbitrates a [`Goal`], and steers toward it — then eats to stay
//! alive. Every system is universal: behavior differs between individuals only
//! through their genome-expressed [`Personality`] and [`Phenotype`], never
//! through a species branch (`grep`-verifiable — there are no `SpeciesId`
//! comparisons here).
//!
//! Timescale timings (memory decay, eating) are sized off [`BEHAVIOR_HZ`], the
//! fixed rate the schedule runs these systems at, so the crate needs no access
//! to the global clock.
//!
//! [`Phenotype`]: lifesim_biology::Phenotype

mod components;
mod systems;

pub use components::{BrainDrive, Drives, Goal, Memory, Perception, Personality, MEMORY_CAPACITY};
pub use systems::{
    brain_update_system, decide_system, disease_system, forage_system, predation_system,
    sense_system, PredatorSignal, BEHAVIOR_HZ, CARNIVORE_THRESHOLD,
};
