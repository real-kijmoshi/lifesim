//! Renderer-agnostic *view model* for the viewer.
//!
//! These are the parts of the Phase 7 viewer that have nothing to do with any
//! particular graphics API and everything to do with *what to draw and what the
//! user clicked*: mapping an [`EntitySnapshot`] to a color, mapping vegetation
//! density to a heat color, and hit-testing a world-space click against the
//! [`WorldView`]. Keeping them here — in the renderer-free read crate — means
//! they can be unit-tested headlessly; the Bevy binary is then a thin shell that
//! calls into them.

use crate::{EntitySnapshot, WorldView};
use glam::Vec2;

/// Linear-space RGBA in `[0, 1]`, ready to hand to any color type.
pub type Rgba = [f32; 4];

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// The color to draw an entity: diet sets the hue (herbivore green → carnivore
/// red), current energy sets the brightness, and corpses are a desaturated
/// brown so they read as "dead matter" regardless of what they were.
pub fn entity_color(e: &EntitySnapshot) -> Rgba {
    if !e.alive {
        return [0.34, 0.28, 0.22, 1.0];
    }
    const HERBIVORE: [f32; 3] = [0.22, 0.80, 0.28];
    const CARNIVORE: [f32; 3] = [0.86, 0.20, 0.16];
    let hue = lerp3(HERBIVORE, CARNIVORE, e.carnivory);
    // Never fully black: a starving animal is dim, not invisible.
    let brightness = 0.35 + 0.65 * e.energy_fraction.clamp(0.0, 1.0);
    [hue[0] * brightness, hue[1] * brightness, hue[2] * brightness, 1.0]
}

/// Convert HSV (all in `[0, 1]`) to linear RGB in `[0, 1]`.
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = (h.fract() + 1.0).fract() * 6.0;
    let c = v * s;
    let x = c * (1.0 - ((h6 % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h6 as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}

/// A stable, visually distinct base color for an emergent species id.
///
/// Hues are stepped by the golden-ratio conjugate so consecutive clade ids land
/// far apart on the color wheel (no two nearby species look alike). Saturation
/// and value each walk their own low-discrepancy sequence, so species differ in
/// richness and lightness too, not just hue — neighbouring clades that happen to
/// share a hue region still separate cleanly. It is a pure function of the id,
/// so a given species always draws the same color across frames and runs.
pub fn clade_color(clade: u32) -> Rgba {
    const GOLDEN: f32 = 0.618_034;
    // Two more irrational steps, coprime with the hue walk, spread S and V.
    const SAT_STEP: f32 = 0.381_966;
    const VAL_STEP: f32 = 0.245_122;
    let hue = (clade as f32 * GOLDEN).fract();
    let sat = 0.62 + 0.30 * (clade as f32 * SAT_STEP).fract();
    let val = 0.82 + 0.16 * (clade as f32 * VAL_STEP).fract();
    let [r, g, b] = hsv_to_rgb(hue, sat, val);
    [r, g, b, 1.0]
}

/// The color to draw an entity tinted by its *emergent species* when speciation
/// is enabled: corpses stay the dead-matter brown of [`entity_color`]; a living
/// animal with a clade takes that species' hue at an energy-driven brightness;
/// one with no clade falls back to the diet-based [`entity_color`]. This lets the
/// viewer switch between "color by diet" and "color by species" with one call.
pub fn species_color(e: &EntitySnapshot) -> Rgba {
    if !e.alive {
        return [0.34, 0.28, 0.22, 1.0];
    }
    match e.clade {
        Some(clade) => {
            let base = clade_color(clade);
            let brightness = 0.35 + 0.65 * e.energy_fraction.clamp(0.0, 1.0);
            [base[0] * brightness, base[1] * brightness, base[2] * brightness, 1.0]
        }
        None => entity_color(e),
    }
}

/// The color of a chunk tile given its vegetation biomass relative to the
/// carrying capacity of that chunk: bare earth (brown) → lush (green).
pub fn vegetation_color(biomass: f32, capacity: f32) -> Rgba {
    let t = if capacity > 0.0 { (biomass / capacity).clamp(0.0, 1.0) } else { 0.0 };
    const BARE: [f32; 3] = [0.42, 0.35, 0.26];
    const LUSH: [f32; 3] = [0.14, 0.52, 0.16];
    let c = lerp3(BARE, LUSH, t);
    [c[0], c[1], c[2], 1.0]
}

/// Hit-test a world-space point against the view, returning the [`StableId`] of
/// the entity the user clicked, if any.
///
/// An entity is a candidate when the point lands within its draw radius
/// (`body_size + extra_radius`, the slack letting the user click *near* a tiny
/// animal). The nearest candidate center wins; exact ties break toward the
/// lower `stable_id`, so a click is perfectly reproducible.
pub fn pick_nearest(view: &WorldView, world_pos: Vec2, extra_radius: f32) -> Option<u64> {
    let mut best_d2 = f32::INFINITY;
    let mut best_id: Option<u64> = None;
    for e in &view.entities {
        let r = e.body_size + extra_radius;
        let d2 = e.position.distance_squared(world_pos);
        if d2 > r * r {
            continue;
        }
        let better = match best_id {
            None => true,
            Some(bid) => d2 < best_d2 || (d2 == best_d2 && e.stable_id < bid),
        };
        if better {
            best_d2 = d2;
            best_id = Some(e.stable_id);
        }
    }
    best_id
}

/// Find an entity in the view by its [`StableId`] (e.g. to follow the current
/// selection across frames). The view is sorted, so this is a binary search.
pub fn find_entity(view: &WorldView, stable_id: u64) -> Option<&EntitySnapshot> {
    view.entities
        .binary_search_by_key(&stable_id, |e| e.stable_id)
        .ok()
        .map(|i| &view.entities[i])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(stable_id: u64, position: Vec2, body_size: f32, carnivory: f32, alive: bool) -> EntitySnapshot {
        EntitySnapshot {
            stable_id,
            species: 0,
            position,
            body_size,
            carnivory,
            camouflage: 0.0,
            energy_fraction: 1.0,
            generation: 0,
            clade: None,
            alive,
        }
    }

    #[test]
    fn diet_drives_hue_and_energy_drives_brightness() {
        let herb = snap(0, Vec2::ZERO, 1.0, 0.0, true);
        let carn = snap(1, Vec2::ZERO, 1.0, 1.0, true);
        let hc = entity_color(&herb);
        let cc = entity_color(&carn);
        assert!(hc[1] > hc[0], "herbivore is greener than it is red");
        assert!(cc[0] > cc[1], "carnivore is redder than it is green");

        let mut starving = herb;
        starving.energy_fraction = 0.0;
        let sc = entity_color(&starving);
        // Dimmer than the full-energy herbivore, but not black.
        assert!(sc[1] < hc[1]);
        assert!(sc[1] > 0.0);

        // Corpses ignore diet/energy entirely.
        let corpse = snap(2, Vec2::ZERO, 1.0, 1.0, false);
        assert_eq!(entity_color(&corpse), [0.34, 0.28, 0.22, 1.0]);
    }

    #[test]
    fn clade_colors_are_distinct_in_range_and_stable() {
        // Deterministic and normalized.
        for id in 0..12u32 {
            let c = clade_color(id);
            assert_eq!(c, clade_color(id), "same id -> same color");
            for ch in c {
                assert!((0.0..=1.0).contains(&ch), "channel out of range: {ch}");
            }
            assert_eq!(c[3], 1.0);
        }
        // Adjacent species look clearly different (golden-ratio hue spacing).
        let a = clade_color(0);
        let b = clade_color(1);
        let diff: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff > 0.2, "consecutive clades should be visually distinct");
    }

    #[test]
    fn species_color_uses_clade_when_present_else_diet() {
        // No clade -> identical to the diet-based color.
        let plain = snap(0, Vec2::ZERO, 1.0, 0.0, true);
        assert_eq!(species_color(&plain), entity_color(&plain));

        // With a clade -> the species hue, not the diet hue.
        let mut tagged = plain;
        tagged.clade = Some(5);
        assert_ne!(species_color(&tagged), entity_color(&tagged));

        // Energy dims the species color but never to black.
        let mut starving = tagged;
        starving.energy_fraction = 0.0;
        let bright = species_color(&tagged);
        let dim = species_color(&starving);
        assert!(dim.iter().take(3).sum::<f32>() < bright.iter().take(3).sum::<f32>());
        assert!(dim.iter().take(3).sum::<f32>() > 0.0);

        // A corpse is dead-matter brown regardless of clade.
        let mut corpse = tagged;
        corpse.alive = false;
        assert_eq!(species_color(&corpse), [0.34, 0.28, 0.22, 1.0]);
    }

    #[test]
    fn vegetation_ramps_brown_to_green_and_clamps() {
        let bare = vegetation_color(0.0, 100.0);
        let lush = vegetation_color(100.0, 100.0);
        assert!(bare[0] > bare[1], "bare earth is browner (more red than green)");
        assert!(lush[1] > lush[0], "lush growth is greener");
        // Over capacity clamps to lush; zero capacity is treated as bare.
        assert_eq!(vegetation_color(500.0, 100.0), lush);
        assert_eq!(vegetation_color(5.0, 0.0), bare);
    }

    #[test]
    fn picks_nearest_within_radius_and_ignores_far_clicks() {
        let view = WorldView {
            tick: 0,
            entities: vec![
                snap(0, Vec2::new(0.0, 0.0), 1.0, 0.0, true),
                snap(1, Vec2::new(10.0, 0.0), 1.0, 0.0, true),
            ],
        };
        // Right on top of entity 1.
        assert_eq!(pick_nearest(&view, Vec2::new(10.2, 0.0), 0.5), Some(1));
        // Between them, out of both radii => nothing.
        assert_eq!(pick_nearest(&view, Vec2::new(5.0, 0.0), 0.5), None);
        // Near entity 0.
        assert_eq!(pick_nearest(&view, Vec2::new(-0.3, 0.4), 0.5), Some(0));
    }

    #[test]
    fn overlapping_picks_break_ties_toward_lower_id() {
        // Two coincident entities: the lower id wins deterministically.
        let view = WorldView {
            tick: 0,
            entities: vec![
                snap(3, Vec2::ZERO, 2.0, 0.0, true),
                snap(7, Vec2::ZERO, 2.0, 0.0, true),
            ],
        };
        assert_eq!(pick_nearest(&view, Vec2::new(0.1, 0.0), 0.0), Some(3));
    }

    #[test]
    fn find_entity_locates_by_id() {
        let view = WorldView {
            tick: 0,
            entities: vec![
                snap(2, Vec2::new(1.0, 1.0), 1.0, 0.0, true),
                snap(5, Vec2::new(2.0, 2.0), 1.0, 0.0, true),
                snap(9, Vec2::new(3.0, 3.0), 1.0, 0.0, true),
            ],
        };
        assert_eq!(find_entity(&view, 5).map(|e| e.position), Some(Vec2::new(2.0, 2.0)));
        assert!(find_entity(&view, 4).is_none());
    }
}
