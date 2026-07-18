//! Wiring the clock into the weather model.
//!
//! The weather *model* (the sinusoidal cycles) lives in the `weather` crate as
//! a pure function. This system is the thin ECS glue that reads the authoritative
//! [`SimClock`] tick — which only the orchestrator crate knows about — and
//! stamps the resulting [`WeatherState`] into the world each tick, so every
//! downstream reader (vegetation growth, chunk temperature, thermoregulation)
//! sees a single consistent weather value.

use bevy_ecs::prelude::{Res, ResMut};
use lifesim_weather::{sample_weather, Climate, WeatherModel, WeatherState};

use crate::clock::SimClock;

/// System: recompute [`WeatherState`] from the clock, climate baseline, and
/// weather model.
///
/// Cheap (a handful of sinusoids) and O(1), so it runs every base tick; the
/// heavier per-chunk application (`weather_apply_system`) runs at a lower rate.
pub fn weather_update_system(
    clock: Res<SimClock>,
    climate: Res<Climate>,
    model: Res<WeatherModel>,
    mut state: ResMut<WeatherState>,
) {
    *state = sample_weather(&climate, &model, clock.tick);
}
