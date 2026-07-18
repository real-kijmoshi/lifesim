//! Order-stable floating-point reduction.
//!
//! Floating-point addition is not associative, so summing per-entity values in
//! whatever order `rayon`'s work-stealing produces would make results depend on
//! thread scheduling — breaking determinism. Any global aggregation (total
//! biomass, mean trait values, energy-conservation checks) should either sum in
//! a fixed order or use [`KahanSum`] to bound the accumulated error.

/// Compensated (Kahan) summation accumulator.
///
/// Tracks a running compensation term that recovers low-order bits normally
/// lost to rounding, keeping long-running sums accurate over the millions of
/// additions a months-long simulation performs.
#[derive(Clone, Copy, Debug, Default)]
pub struct KahanSum {
    sum: f64,
    compensation: f64,
}

impl KahanSum {
    /// A fresh accumulator at zero.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a value to the running sum.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let y = value - self.compensation;
        let t = self.sum + y;
        // `(t - self.sum)` recovers the high part actually added; subtracting
        // `y` leaves the lost low-order part as the new compensation.
        self.compensation = (t - self.sum) - y;
        self.sum = t;
    }

    /// The current compensated total.
    #[inline]
    pub fn value(&self) -> f64 {
        self.sum
    }
}

/// Sum an iterator with compensated summation.
///
/// Iteration order still matters for exact bit-reproducibility, so callers must
/// pass values in a deterministic order (e.g. sorted by stable id); this only
/// removes the accuracy loss, not the ordering requirement.
pub fn kahan_sum<I>(values: I) -> f64
where
    I: IntoIterator<Item = f64>,
{
    let mut acc = KahanSum::new();
    for v in values {
        acc.add(v);
    }
    acc.value()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_precision_naive_loses() {
        // Classic pathological case: one large value plus many tiny ones.
        let mut values = vec![1.0e16];
        values.extend(std::iter::repeat(1.0).take(1_000_000));

        let naive: f64 = values.iter().copied().sum();
        let kahan = kahan_sum(values.iter().copied());

        let expected = 1.0e16 + 1_000_000.0;
        assert_eq!(kahan, expected);
        // The naive sum drops the small contributions entirely.
        assert!(naive < expected);
    }

    #[test]
    fn empty_is_zero() {
        assert_eq!(kahan_sum(std::iter::empty()), 0.0);
    }
}
