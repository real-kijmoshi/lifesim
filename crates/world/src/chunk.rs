//! Per-chunk data: environment resource fields and activation state.

use lifesim_common::SimTick;
use serde::{Deserialize, Serialize};

/// The environment fields a chunk owns.
///
/// Phase 1 actively simulates only `vegetation_biomass` (against
/// `vegetation_capacity`); the remaining fields are populated at generation
/// time and will gain their own update systems in later phases (water cycle,
/// nutrient cycle, weather). They are defined now so the data layout is stable.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ChunkResources {
    /// Current standing vegetation biomass (arbitrary mass units).
    pub vegetation_biomass: f32,
    /// Maximum vegetation biomass this chunk can support (carrying capacity).
    pub vegetation_capacity: f32,
    /// Free soil nutrients, in the same mass units as biomass. Decaying corpses
    /// return their mass here; vegetation growth draws it back into biomass,
    /// closing the matter loop (Phase 5).
    pub nutrient_pool: f32,
    /// Soil nutrient level available to plants, `[0, 1]`.
    pub soil_nutrients: f32,
    /// Live standing/available water, `[0, 1]` (baseline topped up by rainfall).
    pub water: f32,
    /// Terrain-derived baseline water availability — permanent surface water
    /// (rivers/lakes) set once at generation from local moisture. Rainfall tops
    /// [`water`](Self::water) up above this; drinking reads the live level.
    pub base_water: f32,
    /// Terrain-derived baseline temperature in degrees Celsius (the local
    /// annual mean, set once at generation from elevation). The live
    /// [`temperature`](Self::temperature) is this plus the current weather
    /// offset; keeping the baseline lets weather be applied and re-applied
    /// without the drift that mutating a single field in place would cause.
    pub base_temperature: f32,
    /// Live ambient temperature in degrees Celsius (baseline + weather).
    pub temperature: f32,
    /// Relative humidity, `[0, 1]`.
    pub humidity: f32,
    /// Incident light / insolation factor, `[0, 1]`.
    pub light: f32,
}

impl ChunkResources {
    /// Resources for an empty chunk with the given carrying capacity, seeded
    /// with a small amount of biomass so logistic growth has something to grow
    /// from (growth from exactly zero would stay at zero).
    pub fn seeded(capacity: f32, soil_nutrients: f32, water: f32, temperature: f32) -> Self {
        Self {
            vegetation_biomass: (capacity * 0.02).max(0.0),
            vegetation_capacity: capacity,
            nutrient_pool: 0.0,
            soil_nutrients,
            water,
            base_water: water,
            base_temperature: temperature,
            temperature,
            humidity: 0.5,
            light: 1.0,
        }
    }
}

/// Why a chunk is currently active, and bookkeeping for cheap catch-up.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ChunkState {
    /// Whether this chunk runs full per-tick simulation this tick.
    pub active: bool,
    /// The last tick at which this chunk received a full update. Used by the
    /// (later-phase) inactive-chunk catch-up to advance state analytically.
    pub last_full_update: SimTick,
}

impl Default for ChunkState {
    fn default() -> Self {
        Self {
            active: true,
            last_full_update: SimTick::ZERO,
        }
    }
}

/// A single chunk: its environment resources and activation state.
///
/// The chunk's grid coordinate is implied by its index in [`super::ChunkGrid`],
/// so it is not stored redundantly here.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Chunk {
    /// Environment fields.
    pub resources: ChunkResources,
    /// Activation / scheduling state.
    pub state: ChunkState,
}
