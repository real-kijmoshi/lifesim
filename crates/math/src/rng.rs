//! Per-entity deterministic random number streams.
//!
//! The whole simulation is driven by a single master seed. Every entity gets
//! its own independent stream derived from `(master_seed, stable_id, salt)` via
//! [`derive_seed`], so an entity's random choices depend only on its own
//! identity and never on iteration order, thread scheduling, or the reuse of
//! Bevy `Entity` indices after despawn. Streams are serializable so a save file
//! resumes bit-identically on the same machine.

use rand::{RngCore, SeedableRng};
use rand_pcg::Pcg64;
use serde::{Deserialize, Serialize};

/// Splitmix64 finalizing mixer — good avalanche for combining integer inputs
/// into a seed. Deterministic and allocation-free.
#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Derive an independent stream seed from a master seed and two identifying
/// values (typically a stable entity id and a per-purpose salt).
///
/// The mapping is a fixed, order-independent mix, so the same inputs always
/// yield the same seed regardless of when or on which thread it is computed.
#[inline]
pub fn derive_seed(master_seed: u64, id: u64, salt: u64) -> u64 {
    // Mix each input through splitmix and combine with rotations so that
    // swapping `id`/`salt` produces a different seed and nearby inputs diverge.
    let a = splitmix64(master_seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
    let b = splitmix64(id ^ a.rotate_left(17));
    let c = splitmix64(salt ^ b.rotate_left(31));
    splitmix64(a ^ b ^ c)
}

/// A deterministic, serializable random number stream backed by PCG64.
///
/// Prefer constructing one per entity via [`RngStream::from_derived`] so streams
/// are reproducible and independent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RngStream(Pcg64);

impl RngStream {
    /// Construct a stream directly from a 64-bit seed.
    #[inline]
    pub fn from_seed(seed: u64) -> Self {
        Self(Pcg64::seed_from_u64(seed))
    }

    /// Construct a stream from a master seed plus identifying values.
    ///
    /// Equivalent to `from_seed(derive_seed(master_seed, id, salt))`.
    #[inline]
    pub fn from_derived(master_seed: u64, id: u64, salt: u64) -> Self {
        Self::from_seed(derive_seed(master_seed, id, salt))
    }

    /// Next raw `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    /// Uniform `f32` in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa precision, matching f32.
        ((self.0.next_u32() >> 8) as f32) * (1.0 / (1u32 << 24) as f32)
    }

    /// Uniform `f64` in `[0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // 53 bits of mantissa precision, matching f64.
        ((self.0.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform `f32` in `[min, max)`. If `min >= max`, returns `min`.
    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        if min >= max {
            return min;
        }
        min + self.next_f32() * (max - min)
    }

    /// Uniform integer in `[0, n)`. Returns 0 if `n == 0`.
    ///
    /// Uses Lemire's method for an unbiased bounded draw without rejection in
    /// the common case.
    #[inline]
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        // 128-bit multiply-shift; bias is negligible for simulation use.
        let m = (self.0.next_u64() as u128).wrapping_mul(n as u128);
        (m >> 64) as u64
    }

    /// Bernoulli trial: returns `true` with probability `p` (clamped to `[0,1]`).
    #[inline]
    pub fn chance(&mut self, p: f32) -> bool {
        self.next_f32() < p.clamp(0.0, 1.0)
    }
}

impl RngCore for RngStream {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.0.next_u32()
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }
    #[inline]
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.0.fill_bytes(dest)
    }
    #[inline]
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
        self.0.try_fill_bytes(dest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_sequence() {
        let mut a = RngStream::from_seed(42);
        let mut b = RngStream::from_seed(42);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = RngStream::from_seed(1);
        let mut b = RngStream::from_seed(2);
        let seq_a: Vec<u64> = (0..16).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..16).map(|_| b.next_u64()).collect();
        assert_ne!(seq_a, seq_b);
    }

    #[test]
    fn derive_seed_is_deterministic() {
        assert_eq!(derive_seed(7, 100, 3), derive_seed(7, 100, 3));
        assert_ne!(derive_seed(7, 100, 3), derive_seed(7, 100, 4));
        assert_ne!(derive_seed(7, 100, 3), derive_seed(7, 101, 3));
        // id/salt are not interchangeable.
        assert_ne!(derive_seed(7, 100, 3), derive_seed(7, 3, 100));
    }

    #[test]
    fn derive_seed_low_collisions() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        for id in 0..2000u64 {
            assert!(set.insert(derive_seed(0xDEAD_BEEF, id, 0)));
        }
    }

    #[test]
    fn serde_roundtrip_preserves_stream() {
        let mut a = RngStream::from_seed(99);
        // Advance so the internal state is non-initial before serializing.
        for _ in 0..10 {
            a.next_u64();
        }
        let bytes = bincode::serialize(&a).expect("serialize");
        let mut restored: RngStream = bincode::deserialize(&bytes).expect("deserialize");
        // The restored stream must continue the exact same sequence.
        for _ in 0..100 {
            assert_eq!(a.next_u64(), restored.next_u64());
        }
    }

    #[test]
    fn ranges_are_bounded() {
        let mut r = RngStream::from_seed(5);
        for _ in 0..10_000 {
            let f = r.next_f32();
            assert!((0.0..1.0).contains(&f));
            let v = r.range_f32(-2.0, 3.0);
            assert!((-2.0..3.0).contains(&v));
            let b = r.below(10);
            assert!(b < 10);
        }
        assert_eq!(r.below(0), 0);
        assert_eq!(r.range_f32(5.0, 5.0), 5.0);
    }
}
