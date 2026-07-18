//! Body temperature and thermal stress.
//!
//! An animal's body temperature drifts toward the temperature of the chunk it
//! occupies (the [`thermoregulation_system`] in `ecosystem` applies this, since
//! that crate can see the chunk grid). When body temperature strays outside a
//! comfort band the animal pays an energy cost to hold homeostasis — so cold
//! (high-elevation) regions are survivable but expensive, an environmental
//! pressure that larger or better-insulated genomes (later) can answer.
//!
//! [`thermoregulation_system`]: https://docs.rs/lifesim-ecosystem

use bevy_ecs::prelude::Component;
use serde::{Deserialize, Serialize};

/// An animal's core body temperature, in degrees Celsius.
#[derive(Clone, Copy, Debug, PartialEq, Component, Serialize, Deserialize)]
pub struct BodyTemperature {
    /// Core temperature (°C).
    pub celsius: f32,
}

impl BodyTemperature {
    /// The temperature an animal is comfortable at (universal physiology, not a
    /// per-species setting).
    pub const COMFORT_SETPOINT: f32 = 15.0;

    /// How far body temperature may stray from the setpoint before the animal
    /// suffers thermal stress.
    pub const COMFORT_TOLERANCE: f32 = 12.0;

    /// A comfortable, at-setpoint starting temperature.
    pub const fn comfortable() -> Self {
        Self {
            celsius: Self::COMFORT_SETPOINT,
        }
    }

    /// Degrees outside the comfort band (0 while comfortable). Scales the energy
    /// cost of thermoregulation.
    #[inline]
    pub fn thermal_stress(self) -> f32 {
        ((self.celsius - Self::COMFORT_SETPOINT).abs() - Self::COMFORT_TOLERANCE).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comfort_band_has_no_stress() {
        assert_eq!(BodyTemperature::comfortable().thermal_stress(), 0.0);
        // Within tolerance of the setpoint => still no stress.
        let warm = BodyTemperature {
            celsius: BodyTemperature::COMFORT_SETPOINT + BodyTemperature::COMFORT_TOLERANCE - 1.0,
        };
        assert_eq!(warm.thermal_stress(), 0.0);
    }

    #[test]
    fn out_of_band_is_stressful_both_ways() {
        let cold = BodyTemperature { celsius: -20.0 };
        let hot = BodyTemperature { celsius: 50.0 };
        assert!(cold.thermal_stress() > 0.0);
        assert!(hot.thermal_stress() > 0.0);
    }
}
