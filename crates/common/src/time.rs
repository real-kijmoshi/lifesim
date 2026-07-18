//! Simulation time is measured in discrete ticks, never in floating-point
//! wall-clock seconds — this keeps "what time is it" exactly reproducible over
//! months of simulated time with no accumulated float drift.

use serde::{Deserialize, Serialize};

/// The base simulation rate. The highest-frequency systems (physics) run once
/// per tick; every slower rate is a whole-number division of this.
pub const TICKS_PER_SECOND: u64 = 60;

/// A monotonic simulation tick counter.
///
/// This is the fundamental clock of the simulation. All derived time (seconds,
/// days) is computed from it on demand rather than tracked separately.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct SimTick(pub u64);

impl SimTick {
    /// The zero tick.
    pub const ZERO: SimTick = SimTick(0);

    /// Advance by one tick in place.
    #[inline]
    pub fn advance(&mut self) {
        self.0 += 1;
    }

    /// The tick `n` steps in the future.
    #[inline]
    pub fn plus(self, n: u64) -> SimTick {
        SimTick(self.0 + n)
    }

    /// True on ticks that are a multiple of `divisor` — the primitive used to
    /// gate lower-rate systems (30 Hz, 1 Hz, 0.1 Hz, ...) off the base clock.
    ///
    /// A `divisor` of 0 is treated as "never".
    #[inline]
    pub fn is_multiple_of(self, divisor: u64) -> bool {
        divisor != 0 && self.0 % divisor == 0
    }

    /// Elapsed simulated seconds since tick zero.
    #[inline]
    pub fn seconds(self) -> f64 {
        self.0 as f64 / TICKS_PER_SECOND as f64
    }

    /// Elapsed simulated days since tick zero.
    #[inline]
    pub fn days(self) -> f64 {
        self.seconds() / 86_400.0
    }
}

/// Conversions between ticks and human-facing durations. Pure helpers; the
/// authoritative clock is always a [`SimTick`].
pub struct SimTime;

impl SimTime {
    /// Number of ticks in `seconds` of simulated time (rounded down).
    #[inline]
    pub fn ticks_from_seconds(seconds: f64) -> u64 {
        (seconds * TICKS_PER_SECOND as f64) as u64
    }

    /// Number of ticks in `days` of simulated time (rounded down).
    #[inline]
    pub fn ticks_from_days(days: f64) -> u64 {
        Self::ticks_from_seconds(days * 86_400.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advance_and_multiples() {
        let mut t = SimTick::ZERO;
        assert!(t.is_multiple_of(1));
        assert!(t.is_multiple_of(60));
        for _ in 0..60 {
            t.advance();
        }
        assert_eq!(t, SimTick(60));
        assert!(t.is_multiple_of(60)); // 1 Hz boundary
        assert!(t.is_multiple_of(2)); // 30 Hz boundary
        assert!(!SimTick(61).is_multiple_of(60));
        assert!(!t.is_multiple_of(0)); // "never"
    }

    #[test]
    fn time_conversions_roundtrip() {
        assert_eq!(SimTick(60).seconds(), 1.0);
        assert_eq!(SimTime::ticks_from_seconds(1.0), 60);
        assert_eq!(SimTime::ticks_from_days(1.0), 60 * 86_400);
        assert_eq!(SimTick(60 * 86_400).days(), 1.0);
    }
}
