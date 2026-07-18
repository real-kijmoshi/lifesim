//! Climate and weather.
//!
//! Two layers sit here. [`Climate`] is the run's constant *baseline* — the
//! long-term averages a world is configured with. [`WeatherState`] is the
//! *instantaneous* weather at a given tick, produced deterministically from the
//! baseline and the clock by [`sample_weather`] using a [`WeatherModel`] of
//! cycle lengths and amplitudes.
//!
//! The model is a sum of smooth sinusoids — a seasonal (annual) cycle, a
//! diurnal (daily) cycle, and a slower incommensurate "synoptic" wobble so the
//! weather does not look mechanically periodic over short windows. Being a pure
//! function of the tick, it needs no RNG and reproduces exactly; it can even be
//! recomputed from scratch after a save/restore rather than persisted.
//!
//! Periods here are in *ticks* and are deliberately compressed relative to a
//! real calendar (the whole simulation runs on a compressed timescale where
//! animals mature in seconds), chosen so a run of a few thousand ticks already
//! spans several simulated days and a couple of seasons.

use bevy_ecs::prelude::Resource;
use lifesim_common::SimTick;
use serde::{Deserialize, Serialize};

use std::f32::consts::TAU;

/// Global climate baseline.
///
/// The long-term averages a world is configured with; [`WeatherState`] varies
/// around these. Constant for the lifetime of a run.
#[derive(Clone, Copy, Debug, Resource, Serialize, Deserialize)]
pub struct Climate {
    /// Baseline air temperature in degrees Celsius.
    pub base_temperature: f32,
    /// Baseline relative humidity, `[0, 1]`.
    pub base_humidity: f32,
    /// Global growth-favorability multiplier, `[0, 1]`, e.g. seasonal.
    pub growth_favorability: f32,
}

impl Default for Climate {
    fn default() -> Self {
        Self {
            base_temperature: 20.0,
            base_humidity: 0.5,
            growth_favorability: 1.0,
        }
    }
}

/// Cycle lengths (in ticks) and amplitudes that shape the weather.
///
/// A [`Resource`] so a run can be configured with a different climate rhythm;
/// the defaults give a ~120 s "year" of twelve ~10 s "days".
#[derive(Clone, Copy, Debug, Resource, Serialize, Deserialize)]
pub struct WeatherModel {
    /// Length of a full seasonal (annual) cycle, in ticks.
    pub seasonal_period_ticks: u64,
    /// Length of a full diurnal (daily) cycle, in ticks.
    pub diurnal_period_ticks: u64,
    /// Length of the slow synoptic wobble, in ticks. Chosen incommensurate with
    /// the other two so their sum does not repeat on a short period.
    pub synoptic_period_ticks: u64,
    /// Peak-to-mean seasonal temperature swing, in degrees Celsius.
    pub seasonal_temp_amplitude: f32,
    /// Peak-to-mean diurnal temperature swing, in degrees Celsius.
    pub diurnal_temp_amplitude: f32,
    /// Peak-to-mean synoptic temperature swing, in degrees Celsius.
    pub synoptic_temp_amplitude: f32,
}

impl Default for WeatherModel {
    fn default() -> Self {
        Self {
            seasonal_period_ticks: 7_200, // ~120 s
            diurnal_period_ticks: 600,    // ~10 s
            synoptic_period_ticks: 1_500, // incommensurate mid-frequency
            seasonal_temp_amplitude: 10.0,
            diurnal_temp_amplitude: 5.0,
            synoptic_temp_amplitude: 3.0,
        }
    }
}

/// The instantaneous weather at a given tick.
///
/// Derived from [`Climate`] + [`WeatherModel`] + the clock by
/// [`sample_weather`]; systems read it to drive per-chunk fields and body
/// temperature. `season` and `time_of_day` are the raw cycle phases (`[0, 1)`),
/// exposed for tooling/visualization.
#[derive(Clone, Copy, Debug, Default, Resource, Serialize, Deserialize)]
pub struct WeatherState {
    /// Tick this state was sampled at.
    pub tick: SimTick,
    /// Degrees Celsius to add to each chunk's baseline temperature.
    pub temperature_offset: f32,
    /// Current vegetation growth favorability, `[0, 1]` (seasonally modulated).
    pub growth_favorability: f32,
    /// Current relative humidity, `[0, 1]`.
    pub humidity: f32,
    /// Current rainfall intensity, `[0, 1]` (0 = dry).
    pub rainfall: f32,
    /// Seasonal cycle phase, `[0, 1)` (0 = mid-winter, 0.25 = spring peak).
    pub season: f32,
    /// Diurnal cycle phase, `[0, 1)` (0 = midnight, 0.5 = noon).
    pub time_of_day: f32,
}

/// Fractional part of `x`, in `[0, 1)` for non-negative `x`.
#[inline]
fn frac(x: f32) -> f32 {
    x - x.floor()
}

/// Phase, in `[0, 1)`, of `tick` within a cycle of `period` ticks.
#[inline]
fn phase(tick: u64, period: u64) -> f32 {
    if period == 0 {
        return 0.0;
    }
    (tick % period) as f32 / period as f32
}

/// Compute the weather at `tick` from the baseline climate and cycle model.
///
/// Pure and deterministic — a fixed function of the tick, so identical seeds
/// (indeed identical ticks) always yield identical weather.
///
/// Temperature is a sum of three sinusoids: seasonal (coldest at `season` 0,
/// warmest at 0.5), diurnal (coldest at midnight, warmest at noon), and a slow
/// synoptic wobble. Growth favorability tracks seasonal warmth, so vegetation
/// grows fast in summer and crawls in winter. Humidity and rainfall vary with
/// the synoptic wobble around the climate humidity baseline.
pub fn sample_weather(climate: &Climate, model: &WeatherModel, tick: SimTick) -> WeatherState {
    let season = phase(tick.0, model.seasonal_period_ticks);
    let time_of_day = phase(tick.0, model.diurnal_period_ticks);
    let synoptic = phase(tick.0, model.synoptic_period_ticks);

    // Seasonal: -amp at mid-winter (phase 0), +amp at mid-summer (phase 0.5).
    let seasonal_temp = -model.seasonal_temp_amplitude * (TAU * season).cos();
    // Diurnal: -amp at midnight (phase 0), +amp at noon (phase 0.5).
    let diurnal_temp = -model.diurnal_temp_amplitude * (TAU * time_of_day).cos();
    // Synoptic: a slow wobble on top.
    let synoptic_temp = model.synoptic_temp_amplitude * (TAU * synoptic).sin();
    let temperature_offset = seasonal_temp + diurnal_temp + synoptic_temp;

    // Seasonal warmth in [0, 1]: 0 at winter, 1 at summer.
    let warmth = 0.5 - 0.5 * (TAU * season).cos();
    // Grow slowly (but never fully stop) in winter, at full baseline in summer.
    let growth_favorability = (climate.growth_favorability * (0.3 + 0.7 * warmth)).clamp(0.0, 1.0);

    // Humidity wobbles around the climate baseline with the synoptic cycle;
    // rainfall is the wet tail of that wobble.
    let wobble = (TAU * synoptic).sin();
    let humidity = (climate.base_humidity + 0.25 * wobble).clamp(0.0, 1.0);
    let rainfall = (humidity - 0.6).max(0.0) / 0.4; // 0 below 60% RH, up to 1 at 100%

    WeatherState {
        tick,
        temperature_offset,
        growth_favorability,
        humidity,
        rainfall: rainfall.clamp(0.0, 1.0),
        season,
        time_of_day: frac(time_of_day),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> WeatherModel {
        WeatherModel::default()
    }

    #[test]
    fn is_deterministic_in_the_tick() {
        let c = Climate::default();
        let m = model();
        for t in [0u64, 1, 123, 7_199, 100_000] {
            let a = sample_weather(&c, &m, SimTick(t));
            let b = sample_weather(&c, &m, SimTick(t));
            assert_eq!(a.temperature_offset, b.temperature_offset);
            assert_eq!(a.growth_favorability, b.growth_favorability);
            assert_eq!(a.humidity, b.humidity);
        }
    }

    #[test]
    fn seasons_repeat_with_the_period() {
        let c = Climate::default();
        let m = model();
        let a = sample_weather(&c, &m, SimTick(0));
        let b = sample_weather(&c, &m, SimTick(m.seasonal_period_ticks));
        // Same seasonal phase (both mid-winter) => same seasonal contribution.
        // Diurnal/synoptic also realign because the periods divide evenly here.
        assert!((a.season - b.season).abs() < 1e-6);
        assert!((a.growth_favorability - b.growth_favorability).abs() < 1e-4);
    }

    #[test]
    fn summer_grows_faster_than_winter() {
        let c = Climate::default();
        let m = model();
        let winter = sample_weather(&c, &m, SimTick(0)); // season 0.0
        let summer = sample_weather(&c, &m, SimTick(m.seasonal_period_ticks / 2)); // season 0.5
        assert!(
            summer.growth_favorability > winter.growth_favorability,
            "summer {} should out-grow winter {}",
            summer.growth_favorability,
            winter.growth_favorability
        );
        // And summer is warmer than winter.
        assert!(summer.temperature_offset > winter.temperature_offset);
    }

    #[test]
    fn noon_is_warmer_than_midnight() {
        let c = Climate::default();
        let m = model();
        let midnight = sample_weather(&c, &m, SimTick(0)); // time_of_day 0.0
        let noon = sample_weather(&c, &m, SimTick(m.diurnal_period_ticks / 2)); // 0.5
        assert!(noon.temperature_offset > midnight.temperature_offset);
    }

    #[test]
    fn favorability_and_humidity_stay_bounded() {
        let c = Climate::default();
        let m = model();
        for t in 0..(m.seasonal_period_ticks) {
            let w = sample_weather(&c, &m, SimTick(t));
            assert!((0.0..=1.0).contains(&w.growth_favorability));
            assert!((0.0..=1.0).contains(&w.humidity));
            assert!((0.0..=1.0).contains(&w.rainfall));
        }
    }
}
