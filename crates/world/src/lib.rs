//! The chunked world: a bounded grid of chunks, each owning its local
//! environment fields (vegetation, soil, water, climate) and an activation
//! state.
//!
//! The grid is a dense, row-major `Vec<Chunk>` stored in the [`ChunkGrid`]
//! resource — cache-friendly and trivially parallelizable per chunk (each
//! chunk's per-tick update depends only on its own state). Only *active* chunks
//! run expensive per-tick simulation; the rest are caught up cheaply on
//! reactivation (introduced in later phases).

mod chunk;
mod components;
mod grid;

pub use chunk::{Chunk, ChunkResources, ChunkState};
pub use components::{Position, Velocity};
pub use grid::{ChunkCoord, ChunkGrid, WorldConfig};
