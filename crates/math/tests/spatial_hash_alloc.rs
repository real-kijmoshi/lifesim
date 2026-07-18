//! Phase 8 gate: the shared spatial hash must not allocate on the hot path.
//!
//! This test installs a process-global counting allocator (it is its own test
//! binary, so nothing else is affected), warms the bucket pool, then asserts
//! that a run of rebuild + neighbor-query iterations performs *zero* heap
//! allocations. That is the property that makes it safe to rebuild the grid
//! every tick.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use lifesim_math::glam::Vec2;
use lifesim_math::SpatialHash;

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // A realloc is a (potential) heap movement — count it as an allocation.
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn rebuild_and_query_are_allocation_free_at_steady_state() {
    let mut hash = SpatialHash::new();

    // A fixed cloud of points spread over a 640×640 area at cell size 4 — a few
    // thousand cells, comparable to a dense simulation frame.
    let points: Vec<(usize, Vec2)> = (0..2_000)
        .map(|i| {
            let x = ((i * 7_919) % 640) as f32;
            let y = ((i * 104_729) % 640) as f32;
            (i, Vec2::new(x, y))
        })
        .collect();

    // Warm up: let the bucket pool and every inner bucket's capacity stabilize.
    for _ in 0..64 {
        hash.rebuild(4.0, points.iter().copied());
        for &(_, p) in &points {
            hash.for_each_neighbor(p, |j| {
                black_box(j);
            });
        }
    }

    // Measured window: identical work, now expected to touch the heap zero times.
    let before = ALLOCS.load(Ordering::Relaxed);
    let mut total = 0usize;
    for _ in 0..100 {
        hash.rebuild(4.0, points.iter().copied());
        for &(_, p) in &points {
            hash.for_each_neighbor(p, |j| total = total.wrapping_add(j));
        }
    }
    black_box(total);
    let allocations = ALLOCS.load(Ordering::Relaxed) - before;

    assert_eq!(
        allocations, 0,
        "steady-state rebuild + query allocated {allocations} times over 100 iterations",
    );
}
