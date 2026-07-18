//! Deterministic value noise.
//!
//! A hash-based lattice noise with smooth (quintic) interpolation. Depends only
//! on integer inputs and a seed, so it is bit-reproducible across runs.

/// Hash a lattice coordinate + seed into a uniform `f32` in `[0, 1)`.
#[inline]
fn hash_to_unit(seed: u64, xi: i32, yi: i32) -> f32 {
    // Mix coordinates and seed with a splitmix64 finalizer.
    let mut h = seed;
    h ^= (xi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (yi as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    // Top 24 bits → f32 mantissa precision.
    ((h >> 40) as f32) * (1.0 / (1u32 << 24) as f32)
}

/// Quintic smootherstep, C2-continuous — reduces grid artifacts vs. linear.
#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 2D value noise sampled at `(x, y)` for a given `seed`, returned in `[0, 1]`.
pub fn value_noise_2d(seed: u64, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    let sx = fade(x - x0 as f32);
    let sy = fade(y - y0 as f32);

    let n00 = hash_to_unit(seed, x0, y0);
    let n10 = hash_to_unit(seed, x1, y0);
    let n01 = hash_to_unit(seed, x0, y1);
    let n11 = hash_to_unit(seed, x1, y1);

    let ix0 = n00 + sx * (n10 - n00);
    let ix1 = n01 + sx * (n11 - n01);
    ix0 + sy * (ix1 - ix0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_bounded() {
        for i in 0..1000 {
            let x = i as f32 * 0.37;
            let y = i as f32 * 0.19;
            let a = value_noise_2d(42, x, y);
            let b = value_noise_2d(42, x, y);
            assert_eq!(a, b);
            assert!((0.0..=1.0).contains(&a));
        }
    }

    #[test]
    fn lattice_points_match_hash() {
        // At integer coordinates, noise equals the lattice hash exactly.
        assert_eq!(value_noise_2d(1, 3.0, 5.0), hash_to_unit(1, 3, 5));
    }
}
