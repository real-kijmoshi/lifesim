//! Core spatial components.
//!
//! The world is simulated on a 2D plane (the chunk grid), so position and
//! velocity are [`glam::Vec2`]. These live in `world` because it is the
//! foundational spatial crate every movement/behavior/render consumer already
//! depends on.

use bevy_ecs::prelude::Component;
use glam::Vec2;
use serde::{Deserialize, Serialize};

use crate::grid::{ChunkCoord, ChunkGrid};

/// World-space position on the simulation plane, in world units.
#[derive(Clone, Copy, Debug, PartialEq, Component, Serialize, Deserialize)]
pub struct Position(pub Vec2);

/// World-space velocity, in world units per second.
#[derive(Clone, Copy, Debug, PartialEq, Component, Serialize, Deserialize)]
pub struct Velocity(pub Vec2);

impl ChunkGrid {
    /// The full world extent in world units, `(width, height)`.
    pub fn extent(&self) -> Vec2 {
        Vec2::new(
            self.width() as f32 * self.chunk_size(),
            self.height() as f32 * self.chunk_size(),
        )
    }

    /// The chunk containing a world-space position, clamped to the grid bounds.
    pub fn chunk_at(&self, pos: Position) -> ChunkCoord {
        let size = self.chunk_size().max(f32::EPSILON);
        let cx = ((pos.0.x / size).floor() as i64).clamp(0, self.width() as i64 - 1) as u32;
        let cy = ((pos.0.y / size).floor() as i64).clamp(0, self.height() as i64 - 1) as u32;
        ChunkCoord::new(cx, cy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::WorldConfig;

    #[test]
    fn maps_position_to_chunk() {
        let grid = ChunkGrid::generate(&WorldConfig {
            chunks_x: 8,
            chunks_y: 8,
            chunk_size: 10.0,
            seed: 1,
        });
        assert_eq!(grid.chunk_at(Position(Vec2::new(0.0, 0.0))), ChunkCoord::new(0, 0));
        assert_eq!(grid.chunk_at(Position(Vec2::new(25.0, 55.0))), ChunkCoord::new(2, 5));
        // Out-of-bounds clamps into the grid.
        assert_eq!(grid.chunk_at(Position(Vec2::new(1000.0, 1000.0))), ChunkCoord::new(7, 7));
        assert_eq!(grid.chunk_at(Position(Vec2::new(-5.0, -5.0))), ChunkCoord::new(0, 0));
    }
}
