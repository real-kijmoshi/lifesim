//! A reusable, allocation-reusing uniform-grid spatial hash.
//!
//! Several simulation systems (separation, predation, disease, mating) need the
//! same primitive: bin points into a uniform grid, then for each query point
//! visit everything in the 3×3 block of cells around it. Writing that inline
//! rebuilt a fresh `HashMap<cell, Vec<usize>>` every tick, which allocated on
//! the hot path.
//!
//! [`SpatialHash`] pools its buckets: [`SpatialHash::rebuild`] clears the index
//! and *reuses* the previously allocated bucket `Vec`s, so once the population
//! and its spatial spread stabilize it performs no heap allocation at all. It is
//! meant to be held in a `Local`/scratch resource and rebuilt in place each run.
//!
//! # Determinism
//!
//! Buckets store point indices in exactly the order they are supplied to
//! [`SpatialHash::rebuild`], and [`SpatialHash::for_each_neighbor`] walks the
//! 3×3 block in a fixed `dx`-outer/`dy`-inner order, visiting each bucket's
//! entries in storage order. So a caller that supplies points in a fixed order
//! (e.g. sorted by `StableId`) gets a reproducible neighbor iteration order —
//! byte-identical to the hand-written grid it replaces.

use glam::Vec2;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// A fast, deterministic hasher for the small integer cell keys the spatial
/// hash bins points into.
///
/// The cell index is looked up nine times per neighbour query, across several
/// systems, every tick — the hottest map in the simulation. The standard
/// library's default `HashMap` hasher is SipHash, a keyed cryptographic hash
/// built to resist collision attacks; that robustness is wasted on internal
/// `(i32, i32)` grid coordinates and costs real time on the hot path. This is
/// the FxHash rotate-and-multiply mixer (the same one rustc uses), which is far
/// cheaper for integer keys. It is a fixed, unseeded integer function, so map
/// lookups stay fully deterministic — and the map is only ever probed by key
/// (`get`/`insert`), never iterated in an order-sensitive way, so swapping the
/// hasher cannot change any observable result.
#[derive(Default)]
struct FxHasher {
    hash: u64,
}

/// FxHash's mixing constant (the odd 64-bit golden-ratio multiplier).
const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // Byte fallback for completeness; the integer keys below never hit it.
        for &b in bytes {
            self.add(b as u64);
        }
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        // The cell coordinate path: `(i32, i32)::hash` calls this twice, so a
        // cell is mixed in exactly two rotate-multiply steps and no bytes are
        // parsed.
        self.add(i as u32 as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

type FxBuildHasher = BuildHasherDefault<FxHasher>;

/// A uniform-grid spatial hash with pooled, capacity-retaining buckets.
#[derive(Debug, Default)]
pub struct SpatialHash {
    cell_size: f32,
    /// Cell coordinate → index of the bucket holding that cell's points.
    index: HashMap<(i32, i32), usize, FxBuildHasher>,
    /// Pooled buckets. Only the first `used` are live for the current rebuild;
    /// the rest retain their capacity for the next one.
    buckets: Vec<Vec<usize>>,
    /// Number of buckets in use after the most recent rebuild.
    used: usize,
}

impl SpatialHash {
    /// An empty spatial hash. The first [`rebuild`](Self::rebuild) sets the cell
    /// size and allocates as needed; subsequent rebuilds reuse the storage.
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn cell_of(cell_size: f32, p: Vec2) -> (i32, i32) {
        ((p.x / cell_size).floor() as i32, (p.y / cell_size).floor() as i32)
    }

    /// Rebuild the grid from `points` (an iterator of `(index, position)`),
    /// retaining previously allocated capacity.
    ///
    /// `cell_size` must be `> 0`; use the same value you will query with (the
    /// neighbor block only reaches one cell out, so the cell size must be at
    /// least the intended search radius). The supplied `index` is what
    /// [`for_each_neighbor`](Self::for_each_neighbor) hands back — callers pass
    /// whatever identifies the point in their own array. Points may be a subset
    /// (e.g. only prey, only infected); simply don't yield the rest.
    pub fn rebuild(&mut self, cell_size: f32, points: impl IntoIterator<Item = (usize, Vec2)>) {
        debug_assert!(cell_size > 0.0, "cell size must be positive");
        self.cell_size = cell_size;
        self.index.clear();
        self.used = 0;
        for (i, p) in points {
            let cell = Self::cell_of(cell_size, p);
            let slot = match self.index.get(&cell) {
                Some(&s) => s,
                None => {
                    let s = self.used;
                    if s == self.buckets.len() {
                        self.buckets.push(Vec::new());
                    } else {
                        // Reuse a pooled bucket, keeping its heap capacity.
                        self.buckets[s].clear();
                    }
                    self.index.insert(cell, s);
                    self.used += 1;
                    s
                }
            };
            self.buckets[slot].push(i);
        }
    }

    /// Call `f` with the stored index of every point in the 3×3 block of cells
    /// centered on the cell containing `p` (the cell itself plus its 8
    /// neighbors), in fixed `dx`-outer/`dy`-inner, storage order.
    ///
    /// The query point itself is *not* special-cased — if `p` was inserted, its
    /// own index is visited; callers that don't want self-matches skip it.
    pub fn for_each_neighbor(&self, p: Vec2, mut f: impl FnMut(usize)) {
        let (cx, cy) = Self::cell_of(self.cell_size, p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(&slot) = self.index.get(&(cx + dx, cy + dy)) {
                    for &i in &self.buckets[slot] {
                        f(i);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbors_cover_the_three_by_three_block() {
        let mut hash = SpatialHash::new();
        // A grid of points, one per unit cell over a 5×5 area, cell size 1.
        let pts: Vec<(usize, Vec2)> = (0..25)
            .map(|i| (i, Vec2::new((i % 5) as f32, (i / 5) as f32)))
            .collect();
        hash.rebuild(1.0, pts.iter().copied());

        // Around the center point (2,2) the 3×3 block holds exactly 9 points.
        let mut count = 0;
        hash.for_each_neighbor(Vec2::new(2.0, 2.0), |_| count += 1);
        assert_eq!(count, 9);

        // A corner point (0,0) only has a 2×2 in-bounds block: 4 points.
        let mut corner = 0;
        hash.for_each_neighbor(Vec2::new(0.0, 0.0), |_| corner += 1);
        assert_eq!(corner, 4);
    }

    #[test]
    fn iteration_order_is_stable_across_rebuilds() {
        let mut hash = SpatialHash::new();
        let pts: Vec<(usize, Vec2)> =
            (0..40).map(|i| (i, Vec2::new((i % 4) as f32, (i / 4) as f32))).collect();

        let collect = |h: &SpatialHash| {
            let mut seen = Vec::new();
            for &(_, p) in &pts {
                h.for_each_neighbor(p, |j| seen.push(j));
            }
            seen
        };

        hash.rebuild(1.0, pts.iter().copied());
        let first = collect(&hash);
        hash.rebuild(1.0, pts.iter().copied());
        let second = collect(&hash);
        assert_eq!(first, second, "reuse must not perturb visitation order");
    }

    #[test]
    fn a_subset_of_points_can_be_indexed() {
        let mut hash = SpatialHash::new();
        // Insert only even indices.
        let pts: Vec<(usize, Vec2)> = (0..10).map(|i| (i, Vec2::new(i as f32, 0.0))).collect();
        hash.rebuild(2.0, pts.iter().copied().filter(|(i, _)| i % 2 == 0));
        let mut seen = Vec::new();
        hash.for_each_neighbor(Vec2::new(4.0, 0.0), |j| seen.push(j));
        assert!(seen.iter().all(|j| j % 2 == 0), "only inserted points are visited");
        assert!(seen.contains(&4));
    }
}
