//! Movement integration and simple steering for the chunk world.
//!
//! This is intentionally *not* a rigid-body engine — at 10k+ agents we only
//! need each animal's [`Velocity`] integrated into its [`Position`] every base
//! tick, kept inside the world bounds, plus a light radius-based separation so
//! animals do not pile up on a single point. Steering *intent* (which way to
//! go, how fast) is decided upstream by `behavior`; this crate only applies it.
//!
//! Both systems are deterministic: [`movement_system`] updates each entity from
//! its own components alone, and [`separation_system`] sums neighbour pushes in
//! a fixed [`StableId`] order so the result never depends on iteration or thread
//! scheduling.

use bevy_ecs::prelude::{Entity, Local, Query, Res, With, World};
use glam::Vec2;
use lifesim_biology::Alive;
use lifesim_common::{StableId, TICKS_PER_SECOND};
use lifesim_math::SpatialHash;
use lifesim_world::{ChunkGrid, Position, Velocity};

/// Rate of the separation pass, in Hz. Movement integrates every base tick;
/// separation is cheaper to run less often and still reads well.
pub const SEPARATION_HZ: u64 = 10;

/// How close (world units) two animals must be before they push apart.
pub const SEPARATION_RADIUS: f32 = 2.0;

/// Strength of the separation push (world units/second at zero distance).
const SEPARATION_STRENGTH: f32 = 4.0;

/// System: integrate velocity into position every base tick, clamped to bounds.
///
/// One tick advances `1 / TICKS_PER_SECOND` seconds. The world is bounded, so
/// positions are clamped into `[0, extent]` — animals cannot leave the map.
/// Each entity depends only on its own `Position`/`Velocity`, so this is
/// order-independent and trivially parallelizable later.
pub fn movement_system(
    grid: Res<ChunkGrid>,
    mut query: Query<(&mut Position, &Velocity), With<Alive>>,
) {
    let dt = 1.0 / TICKS_PER_SECOND as f32;
    let extent = grid.extent();
    for (mut position, velocity) in &mut query {
        let moved = position.0 + velocity.0 * dt;
        position.0 = moved.clamp(Vec2::ZERO, extent);
    }
}

/// System: nudge overlapping animals apart (deterministic radius-based push).
///
/// Runs at [`SEPARATION_HZ`] as an exclusive system so it can read every
/// position and then write velocities without a borrow conflict. Neighbours
/// within [`SEPARATION_RADIUS`] are found via a spatial hash and their pushes
/// summed in ascending [`StableId`] order, so the adjustment is reproducible.
/// The push is added to the existing (behavior-set) velocity rather than
/// replacing it, so it steers without overriding intent.
pub fn separation_system(world: &mut World, mut scratch: Local<SeparationScratch>) {
    // Reused scratch buffers: cleared and refilled in place so the hot path
    // performs no per-tick heap allocation once capacity has settled.
    let SeparationScratch { agents, hash, pushes } = &mut *scratch;

    // 1. Gather (StableId, entity, position) for every living animal.
    agents.clear();
    {
        let mut q = world.query_filtered::<(&StableId, Entity, &Position), With<Alive>>();
        for (id, entity, pos) in q.iter(world) {
            agents.push((*id, entity, pos.0));
        }
    }
    if agents.len() < 2 {
        return;
    }
    // Fixed order for deterministic summation. StableIds are unique, so an
    // unstable sort yields the same order as a stable one, faster.
    agents.sort_unstable_by_key(|a| a.0 .0);

    // 2. Spatial hash keyed by cell of size SEPARATION_RADIUS. Points are
    //    supplied in ascending-StableId order, so neighbour iteration — and thus
    //    the push summation below — is deterministic.
    hash.rebuild(SEPARATION_RADIUS, agents.iter().enumerate().map(|(i, a)| (i, a.2)));

    // 3. Accumulate a push per agent from neighbours within the radius.
    let r2 = SEPARATION_RADIUS * SEPARATION_RADIUS;
    pushes.clear();
    pushes.resize(agents.len(), Vec2::ZERO);
    for i in 0..agents.len() {
        let pi = agents[i].2;
        let mut push = Vec2::ZERO;
        hash.for_each_neighbor(pi, |j| {
            if j == i {
                return;
            }
            let delta = pi - agents[j].2;
            let d2 = delta.length_squared();
            if d2 < r2 && d2 > 1e-6 {
                let dist = d2.sqrt();
                // Push strength falls off linearly to zero at the radius.
                let falloff = 1.0 - dist / SEPARATION_RADIUS;
                push += (delta / dist) * (SEPARATION_STRENGTH * falloff);
            }
        });
        pushes[i] = push;
    }

    // 4. Apply the pushes to velocities.
    for (i, (_, entity, _)) in agents.iter().enumerate() {
        if pushes[i] != Vec2::ZERO {
            if let Some(mut vel) = world.get_mut::<Velocity>(*entity) {
                vel.0 += pushes[i];
            }
        }
    }
}

/// Reusable scratch for [`separation_system`], held in a `Local` so its buffers
/// persist (and stop allocating) across ticks.
#[derive(Default)]
pub struct SeparationScratch {
    agents: Vec<(StableId, Entity, Vec2)>,
    hash: SpatialHash,
    pushes: Vec<Vec2>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::schedule::Schedule;
    use lifesim_world::WorldConfig;

    fn grid() -> ChunkGrid {
        ChunkGrid::generate(&WorldConfig {
            chunks_x: 4,
            chunks_y: 4,
            chunk_size: 64.0,
            seed: 1,
        })
    }

    #[test]
    fn movement_integrates_and_clamps() {
        let mut world = World::new();
        world.insert_resource(grid());
        let e = world
            .spawn((Position(Vec2::new(10.0, 10.0)), Velocity(Vec2::new(60.0, 0.0)), Alive))
            .id();
        // A wall-seeking animal that would leave the map is clamped.
        let far = world
            .spawn((
                Position(Vec2::new(255.0, 10.0)),
                Velocity(Vec2::new(600.0, 0.0)),
                Alive,
            ))
            .id();

        let mut sched = Schedule::default();
        sched.add_systems(movement_system);
        sched.run(&mut world);

        // 60 u/s for 1/60 s = +1.0 unit.
        assert!((world.get::<Position>(e).unwrap().0.x - 11.0).abs() < 1e-4);
        // Clamped to the 4*64 = 256 extent.
        assert!(world.get::<Position>(far).unwrap().0.x <= 256.0);
    }

    #[test]
    fn separation_pushes_overlapping_animals_apart() {
        let mut world = World::new();
        world.insert_resource(grid());
        let a = world
            .spawn((StableId(0), Position(Vec2::new(50.0, 50.0)), Velocity(Vec2::ZERO), Alive))
            .id();
        let b = world
            .spawn((StableId(1), Position(Vec2::new(50.5, 50.0)), Velocity(Vec2::ZERO), Alive))
            .id();

        let mut sched = Schedule::default();
        sched.add_systems(separation_system);
        sched.run(&mut world);

        // They should be pushed along the x axis, in opposite directions.
        let va = world.get::<Velocity>(a).unwrap().0;
        let vb = world.get::<Velocity>(b).unwrap().0;
        assert!(va.x < 0.0, "a pushed -x, got {va:?}");
        assert!(vb.x > 0.0, "b pushed +x, got {vb:?}");
    }

    #[test]
    fn separation_is_deterministic() {
        let build = || {
            let mut world = World::new();
            world.insert_resource(grid());
            for i in 0..20u64 {
                world.spawn((
                    StableId(i),
                    Position(Vec2::new(50.0 + (i % 5) as f32 * 0.3, 50.0 + (i / 5) as f32 * 0.3)),
                    Velocity(Vec2::ZERO),
                    Alive,
                ));
            }
            let mut sched = Schedule::default();
            sched.add_systems(separation_system);
            sched.run(&mut world);
            let mut vs: Vec<(u64, [f32; 2])> = world
                .query::<(&StableId, &Velocity)>()
                .iter(&world)
                .map(|(id, v)| (id.0, [v.0.x, v.0.y]))
                .collect();
            vs.sort_by_key(|x| x.0);
            vs
        };
        assert_eq!(build(), build());
    }
}
