//! Heightmap and biome generation.
//!
//! Pure, deterministic data generation with no ECS dependency: given a seed and
//! dimensions it produces a [`HeightMap`] and classifies each cell into a
//! [`Biome`]. Downstream, `world` samples this to seed each chunk's carrying
//! capacity and base climate.

mod noise;

pub use noise::value_noise_2d;

use serde::{Deserialize, Serialize};

/// A coarse biome classification driving vegetation carrying capacity and
/// baseline climate. Intentionally small for Phase 1; the simulation never
/// branches on biome by name for *behavior* — biomes only parameterize the
/// environment fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Biome {
    /// Open water / lakes.
    Water,
    /// Sandy, arid, low vegetation.
    Desert,
    /// Grassy plains, high vegetation carrying capacity.
    Grassland,
    /// Dense forest, high biomass.
    Forest,
    /// Cold, sparse vegetation.
    Tundra,
    /// Bare rock at high elevation.
    Mountain,
}

impl Biome {
    /// Relative vegetation carrying capacity multiplier for this biome, in
    /// roughly `[0, 1]`. Used by `world` to scale a chunk's carrying capacity.
    pub fn vegetation_capacity(self) -> f32 {
        match self {
            Biome::Water => 0.05,
            Biome::Desert => 0.10,
            Biome::Grassland => 1.00,
            Biome::Forest => 0.85,
            Biome::Tundra => 0.25,
            Biome::Mountain => 0.05,
        }
    }
}

/// Classify a biome from normalized elevation and moisture, both in `[0, 1]`.
pub fn classify(elevation: f32, moisture: f32) -> Biome {
    if elevation < 0.30 {
        Biome::Water
    } else if elevation > 0.82 {
        Biome::Mountain
    } else if elevation > 0.68 {
        Biome::Tundra
    } else if moisture < 0.30 {
        Biome::Desert
    } else if moisture > 0.62 {
        Biome::Forest
    } else {
        Biome::Grassland
    }
}

/// A generated heightmap over a rectangular grid of cells.
///
/// Stored as flat row-major arrays (SoA-friendly, cache-friendly) rather than a
/// grid of structs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeightMap {
    width: u32,
    height: u32,
    /// Normalized elevation per cell, `[0, 1]`, row-major.
    elevation: Vec<f32>,
    /// Normalized moisture per cell, `[0, 1]`, row-major.
    moisture: Vec<f32>,
}

impl HeightMap {
    /// Generate a heightmap of `width * height` cells from `seed`.
    ///
    /// Elevation and moisture come from independent fractal value-noise fields
    /// sampled at a scale relative to the map size, so the same seed and size
    /// always produce identical terrain.
    pub fn generate(seed: u64, width: u32, height: u32) -> Self {
        let count = (width as usize) * (height as usize);
        let mut elevation = Vec::with_capacity(count);
        let mut moisture = Vec::with_capacity(count);

        // Sample frequency: a handful of noise features across the map.
        let scale = 8.0 / width.max(height).max(1) as f32;

        for y in 0..height {
            for x in 0..width {
                let fx = x as f32 * scale;
                let fy = y as f32 * scale;
                elevation.push(fbm(seed ^ 0xE1E7, fx, fy));
                moisture.push(fbm(seed ^ 0x0157, fx, fy));
            }
        }

        Self {
            width,
            height,
            elevation,
            moisture,
        }
    }

    /// Map width in cells.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Map height in cells.
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    fn index(&self, x: u32, y: u32) -> usize {
        (y as usize) * (self.width as usize) + (x as usize)
    }

    /// Normalized elevation at `(x, y)`; returns 0 if out of bounds.
    pub fn elevation(&self, x: u32, y: u32) -> f32 {
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        self.elevation[self.index(x, y)]
    }

    /// Normalized moisture at `(x, y)`; returns 0 if out of bounds.
    pub fn moisture(&self, x: u32, y: u32) -> f32 {
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        self.moisture[self.index(x, y)]
    }

    /// Biome at `(x, y)`.
    pub fn biome(&self, x: u32, y: u32) -> Biome {
        classify(self.elevation(x, y), self.moisture(x, y))
    }
}

/// Fractal Brownian motion: sum a few octaves of value noise into `[0, 1]`.
fn fbm(seed: u64, x: f32, y: f32) -> f32 {
    let mut amplitude = 0.5;
    let mut frequency = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for octave in 0..4u64 {
        sum += amplitude
            * value_noise_2d(seed.wrapping_add(octave * 0x9E37), x * frequency, y * frequency);
        norm += amplitude;
        amplitude *= 0.5;
        frequency *= 2.0;
    }
    (sum / norm).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_is_deterministic() {
        let a = HeightMap::generate(1234, 32, 32);
        let b = HeightMap::generate(1234, 32, 32);
        for y in 0..32 {
            for x in 0..32 {
                assert_eq!(a.elevation(x, y), b.elevation(x, y));
                assert_eq!(a.moisture(x, y), b.moisture(x, y));
            }
        }
    }

    #[test]
    fn values_are_normalized() {
        let m = HeightMap::generate(7, 24, 24);
        for y in 0..24 {
            for x in 0..24 {
                assert!((0.0..=1.0).contains(&m.elevation(x, y)));
                assert!((0.0..=1.0).contains(&m.moisture(x, y)));
            }
        }
    }

    #[test]
    fn out_of_bounds_is_safe() {
        let m = HeightMap::generate(7, 8, 8);
        assert_eq!(m.elevation(100, 100), 0.0);
        assert_eq!(m.biome(100, 100), Biome::Water);
    }

    #[test]
    fn capacity_ordering_is_sane() {
        assert!(Biome::Grassland.vegetation_capacity() > Biome::Desert.vegetation_capacity());
        assert!(Biome::Forest.vegetation_capacity() > Biome::Tundra.vegetation_capacity());
    }
}
