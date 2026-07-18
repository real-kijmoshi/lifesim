//! The bounded chunk grid resource and its generation from terrain.

use bevy_ecs::prelude::Resource;
use lifesim_math::kahan_sum;
use lifesim_terrain::HeightMap;
use serde::{Deserialize, Serialize};

use crate::chunk::{Chunk, ChunkResources, ChunkState};

/// Integer coordinate of a chunk within the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkCoord {
    /// Column index.
    pub x: u32,
    /// Row index.
    pub y: u32,
}

impl ChunkCoord {
    /// Construct a coordinate.
    pub fn new(x: u32, y: u32) -> Self {
        Self { x, y }
    }
}

/// Configuration for generating a bounded world.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WorldConfig {
    /// Grid width in chunks.
    pub chunks_x: u32,
    /// Grid height in chunks.
    pub chunks_y: u32,
    /// Side length of a chunk in world units. (Reserved for spatial systems in
    /// later phases; the vegetation model is per-chunk aggregate for now.)
    pub chunk_size: f32,
    /// Master seed for terrain generation.
    pub seed: u64,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            chunks_x: 64,
            chunks_y: 64,
            chunk_size: 64.0,
            seed: 0,
        }
    }
}

/// A dense, bounded grid of [`Chunk`]s stored row-major.
///
/// Held as a Bevy `Resource`. Systems iterate `chunks` directly; because each
/// chunk's per-tick update is a pure function of its own state, iteration can be
/// parallelized without locks and remains deterministic regardless of order.
#[derive(Clone, Debug, Resource, Serialize, Deserialize)]
pub struct ChunkGrid {
    width: u32,
    height: u32,
    chunk_size: f32,
    chunks: Vec<Chunk>,
}

impl ChunkGrid {
    /// Generate a grid from a [`WorldConfig`], seeding each chunk's carrying
    /// capacity and base climate from the terrain heightmap/biome at that cell.
    pub fn generate(config: &WorldConfig) -> Self {
        let width = config.chunks_x.max(1);
        let height = config.chunks_y.max(1);
        let heightmap = HeightMap::generate(config.seed, width, height);

        let mut chunks = Vec::with_capacity((width as usize) * (height as usize));
        for y in 0..height {
            for x in 0..width {
                let biome = heightmap.biome(x, y);
                let elevation = heightmap.elevation(x, y);
                let moisture = heightmap.moisture(x, y);

                // Carrying capacity scales with biome and local moisture.
                let capacity = biome.vegetation_capacity() * (0.5 + 0.5 * moisture) * 1000.0;
                // Cooler at altitude; simple lapse from a temperate base.
                let temperature = 22.0 - elevation * 30.0;

                let resources =
                    ChunkResources::seeded(capacity, moisture, moisture, temperature);
                chunks.push(Chunk {
                    resources,
                    state: ChunkState::default(),
                });
            }
        }

        Self {
            width,
            height,
            chunk_size: config.chunk_size,
            chunks,
        }
    }

    /// Grid width in chunks.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Grid height in chunks.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Side length of a chunk in world units.
    pub fn chunk_size(&self) -> f32 {
        self.chunk_size
    }

    /// Total number of chunks.
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// Whether the grid has no chunks (always false for a generated grid).
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    #[inline]
    fn index(&self, coord: ChunkCoord) -> Option<usize> {
        if coord.x >= self.width || coord.y >= self.height {
            return None;
        }
        Some((coord.y as usize) * (self.width as usize) + (coord.x as usize))
    }

    /// Shared access to the chunk at `coord`, if in bounds.
    pub fn get(&self, coord: ChunkCoord) -> Option<&Chunk> {
        self.index(coord).map(|i| &self.chunks[i])
    }

    /// Mutable access to the chunk at `coord`, if in bounds.
    pub fn get_mut(&mut self, coord: ChunkCoord) -> Option<&mut Chunk> {
        self.index(coord).and_then(move |i| self.chunks.get_mut(i))
    }

    /// Immutable slice of all chunks (row-major).
    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }

    /// Mutable slice of all chunks (row-major) — the hot path for per-chunk
    /// update systems.
    pub fn chunks_mut(&mut self) -> &mut [Chunk] {
        &mut self.chunks
    }

    /// Total standing vegetation biomass across the world.
    ///
    /// Uses compensated summation in fixed (row-major) order so the total is
    /// deterministic and accurate even over millions of chunks.
    pub fn total_vegetation_biomass(&self) -> f64 {
        kahan_sum(
            self.chunks
                .iter()
                .map(|c| c.resources.vegetation_biomass as f64),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> WorldConfig {
        WorldConfig {
            chunks_x: 16,
            chunks_y: 16,
            chunk_size: 64.0,
            seed: 99,
        }
    }

    #[test]
    fn generation_is_deterministic() {
        let a = ChunkGrid::generate(&cfg());
        let b = ChunkGrid::generate(&cfg());
        assert_eq!(a.len(), b.len());
        assert_eq!(a.total_vegetation_biomass(), b.total_vegetation_biomass());
    }

    #[test]
    fn indexing_bounds() {
        let g = ChunkGrid::generate(&cfg());
        assert!(g.get(ChunkCoord::new(0, 0)).is_some());
        assert!(g.get(ChunkCoord::new(15, 15)).is_some());
        assert!(g.get(ChunkCoord::new(16, 0)).is_none());
        assert!(g.get(ChunkCoord::new(0, 16)).is_none());
    }

    #[test]
    fn serde_roundtrip() {
        let g = ChunkGrid::generate(&cfg());
        let bytes = bincode::serialize(&g).unwrap();
        let g2: ChunkGrid = bincode::deserialize(&bytes).unwrap();
        assert_eq!(g.total_vegetation_biomass(), g2.total_vegetation_biomass());
        assert_eq!(g.len(), g2.len());
    }
}
