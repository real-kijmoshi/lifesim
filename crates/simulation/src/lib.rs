//! Headless assembly of the LifeSim world.
//!
//! This crate wires the domain crates into a single Bevy `App` that runs fully
//! headless (no renderer). The viewer (Phase 7) will add rendering plugins on
//! top of the same [`SimulationPlugin`].
//!
//! # Determinism & scheduling
//!
//! The app is driven by explicit `app.update()` calls (see [`run_headless`]);
//! one update is exactly one base simulation tick (60 Hz). Lower-rate systems
//! (1 Hz plants, etc.) are gated by run conditions on the [`SimClock`] tick
//! counter rather than by wall-clock timers, so headless runs are both
//! deterministic and free to run as fast as the CPU allows (the "up to 100×"
//! target is just looping faster).

mod clock;
mod persistence;
mod plugin;
mod population;
mod reproduction;
mod spawn;
mod speciation;
mod weather;

pub use clock::{on_every_ticks, SimClock, SimSet};
pub use persistence::{
    load_sim_bytes, restore_sim, save_sim_bytes, snapshot_sim, SimSnapshot,
};
pub use plugin::{build_app, run_headless, SimConfig, SimulationPlugin};
pub use population::{census_system, Population};
pub use reproduction::{birth_system, mating_system, MasterSeed, REPRODUCTION_HZ};
pub use spawn::spawn_animals;
pub use speciation::{speciation_system, SPECIATION_PERIOD_TICKS};
pub use weather::weather_update_system;

// Re-export the pieces callers commonly need so a binary can depend on just
// this crate.
pub use lifesim_species::{Clade, CladeRecord, Phylogeny, SpeciationConfig};
pub use lifesim_weather::{Climate, WeatherModel, WeatherState};
pub use lifesim_world::{ChunkGrid, WorldConfig};
