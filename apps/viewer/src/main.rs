//! LifeSim viewer — an optional real-time window onto a running simulation.
//!
//! The simulation itself is renderer-free (enforced by the `no_renderer_deps`
//! gate); this binary is the *only* place the full Bevy engine appears. It
//! embeds the headless [`SimulationPlugin`] completely unchanged — every sim
//! system still lives in Bevy's `Update` label, at its own fixed tick
//! semantics, exactly as it does headless — and layers a thin presentation on
//! top:
//!
//! * a pan/zoom 2D camera (right-drag or WASD/arrows to pan, wheel to zoom),
//! * a vegetation heatmap of the chunk grid (brown → green),
//! * one sprite per animal/corpse drawn as a softly-lit organic body (a shaded
//!   sphere; predators wear a bright rim ring; corpses are a flat, faded stain),
//!   tinted by the shared view-model — by emergent species ([`species_color`])
//!   by default, or by diet ([`entity_color`]) with the `C` key,
//! * click-to-select picking with a gizmo highlight,
//! * a stats/inspector text overlay (live tick, population, species count), and
//! * playback speed control (`+`/`-` to double/halve, `1` to reset to 1x,
//!   `Space` to pause) — see [`SimSpeed`].
//!
//! **Speed control is presentation-only.** [`run_extra_ticks`] runs the sim's
//! `Update` schedule an extra `multiplier - 1` times per rendered frame before
//! Bevy's own pass runs it once more, so a tick is computed identically (same
//! order, same divisors, same dt) whether the viewer is at 1x or 64x — only the
//! *number of ticks advanced per real second* changes. Presentation (sprites,
//! camera, UI) lives in `PostUpdate`, which Bevy runs exactly once per real
//! frame regardless of how many sim ticks just ran, so the redraw is always a
//! single, consistent snapshot of wherever the clock landed. Pausing gates the
//! sim's own system sets with an extra `run_if` layered on from here — the
//! simulation crate is not touched at all, so headless runs and every
//! determinism test are unaffected.
//!
//! Emergent speciation is enabled here, so the world drifts into distinct,
//! reproductively-isolated species you can watch diverge and color-shift over a
//! long run. All the *decisions* (what color, what got clicked) live in
//! `lifesim_render_bridge` and are unit-tested there; what remains here is Bevy
//! wiring that inherently needs a display to verify visually.

use std::collections::HashSet;

use bevy::asset::RenderAssetUsages;
use bevy::image::Image;
use bevy::input::mouse::{MouseMotion, MouseWheel};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

// The simulation's positions use the workspace glam (0.27); Bevy uses its own
// (0.32). They are distinct types, so we never pass glam values across the
// boundary — snapshot fields are read as plain `f32` and this alias is used
// only to build the argument for the render_bridge hit-test.
use glam::Vec2 as SimVec2;
use lifesim_render_bridge::{
    entity_color, find_entity, pick_nearest, snapshot_world, species_color, vegetation_color,
    WorldView,
};
use lifesim_simulation::{
    ChunkGrid, SimClock, SimConfig, SimSet, SimulationPlugin, SpeciationConfig, WorldConfig,
};

/// Draw layers (z): tiles beneath corpses beneath living animals.
const Z_TILE: f32 = 0.0;
const Z_CORPSE: f32 = 1.0;
const Z_ANIMAL: f32 = 2.0;

/// Diet fraction at or above which an animal is drawn as a predator (a rimmed,
/// "hunter" body). Matches the threshold the stats overlay counts predators at.
const PREDATOR_CARNIVORY: f32 = 0.6;

/// On-screen diameter (world units) for an animal of the given body size. Soft
/// circular bodies fade out near their edge, so this runs a touch larger than
/// the old flat squares to keep the same visual presence. Shared by the sprite
/// sync and the selection ring so a highlight always hugs the body it circles.
fn draw_size(body_size: f32) -> f32 {
    (body_size * 5.0).max(9.0)
}

fn main() {
    let config = SimConfig {
        world: WorldConfig { chunks_x: 24, chunks_y: 24, chunk_size: 64.0, seed: 7 },
        animals: 800,
        master_seed: 11,
        // Emergent speciation on: watch reproductively-isolated species arise.
        speciation: Some(SpeciationConfig::default()),
        ..SimConfig::default()
    };

    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "LifeSim viewer".into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(SimulationPlugin { config })
        // A deep, near-black backdrop so the lit organisms and vegetation read as
        // luminous against it wherever the world grid does not cover the frame.
        .insert_resource(ClearColor(Color::srgb(0.03, 0.04, 0.06)))
        .init_resource::<Selected>()
        .init_resource::<SpritePool>()
        .init_resource::<ColorMode>()
        .init_resource::<SimSpeed>()
        .insert_resource(CurrentView(WorldView::default()))
        .add_systems(
            Startup,
            (build_creature_art, setup_camera, seed_vegetation, setup_tiles, setup_ui).chain(),
        )
        // Layered on top of `SimulationPlugin`'s own `.chain()` of these sets:
        // an extra run condition, so pausing skips the whole sim (clock
        // included) without the simulation crate knowing "pause" exists.
        .configure_sets(
            Update,
            (
                SimSet::Clock,
                SimSet::Environment,
                SimSet::Life,
                SimSet::Reproduction,
                SimSet::Behavior,
                SimSet::Movement,
            )
                .run_if(sim_running),
        )
        // Extra tick-only passes of `Update` before Bevy's own runs it once
        // more (see module docs) — the mechanism behind "faster for the
        // viewer, identical per-tick for the simulation".
        .add_systems(PreUpdate, run_extra_ticks)
        // Presentation runs in `PostUpdate`, which Bevy always executes
        // exactly once per rendered frame, so it always draws a single
        // consistent snapshot no matter how many sim ticks just ran.
        .add_systems(PostUpdate, refresh_view)
        .add_systems(
            PostUpdate,
            (
                camera_pan_zoom,
                toggle_color_mode,
                handle_speed_input,
                sync_sprites,
                update_tiles,
                handle_picking,
                draw_selection,
                update_ui,
            )
                .after(refresh_view),
        )
        .run();
}

// ---------------------------------------------------------------------------
// Resources & markers
// ---------------------------------------------------------------------------

/// The current-frame read-only projection of the world (see `render_bridge`).
#[derive(Resource)]
struct CurrentView(WorldView);

/// The `StableId` of the entity the user last clicked, if any.
#[derive(Resource, Default)]
struct Selected(Option<u64>);

/// Pooled sprites reused across frames (one per projected entity).
#[derive(Resource, Default)]
struct SpritePool(Vec<Entity>);

/// Procedurally-generated body textures shared by every animal sprite. Each is a
/// small grayscale-with-alpha disc that the per-entity tint (species or diet
/// color) multiplies, so one texture serves every color. Built once at startup
/// by [`build_creature_art`].
#[derive(Resource)]
struct CreatureArt {
    /// A softly-lit sphere: the default grazer/animal body.
    body: Handle<Image>,
    /// The lit sphere plus a bright rim ring — a predator, legible as a hunter
    /// at a glance regardless of the current color mode.
    predator: Handle<Image>,
    /// A flat, faded stain with no highlight: reads as inert dead matter.
    corpse: Handle<Image>,
}

impl CreatureArt {
    /// The body texture to draw a given snapshot with: corpses as a stain, high
    /// carnivores as rimmed predators, everything else as a plain lit body.
    fn texture_for(&self, snap: &lifesim_render_bridge::EntitySnapshot) -> Handle<Image> {
        if !snap.alive {
            self.corpse.clone()
        } else if snap.carnivory >= PREDATOR_CARNIVORY {
            self.predator.clone()
        } else {
            self.body.clone()
        }
    }
}

/// Playback speed, viewer-only: how many sim ticks [`run_extra_ticks`] advances
/// per rendered frame, and whether the sim is paused. Does not change tick
/// size, order, or divisors — only how many of them happen per real second.
#[derive(Resource, Clone, Copy)]
struct SimSpeed {
    /// Ticks advanced per rendered frame. 1 = real-time (matches headless).
    multiplier: u32,
    paused: bool,
}

impl Default for SimSpeed {
    fn default() -> Self {
        Self { multiplier: 1, paused: false }
    }
}

/// The fastest playback speed selectable with `+`.
const MAX_SPEED_MULTIPLIER: u32 = 64;

/// How to color animals: by emergent species (default) or by diet. Toggled with
/// the `C` key.
#[derive(Resource)]
struct ColorMode {
    by_species: bool,
}

impl Default for ColorMode {
    fn default() -> Self {
        Self { by_species: true }
    }
}

impl ColorMode {
    /// The view-model color for an entity under the current mode.
    fn color(&self, snap: &lifesim_render_bridge::EntitySnapshot) -> [f32; 4] {
        if self.by_species {
            species_color(snap)
        } else {
            entity_color(snap)
        }
    }
}

/// Chunk-grid heatmap tiles, in row-major chunk order.
#[derive(Resource)]
struct Tiles(Vec<Entity>);

/// Marks a pooled entity sprite (vs. a heatmap tile).
#[derive(Component)]
struct EntitySprite;

/// Marks a heatmap tile sprite.
#[derive(Component)]
struct TileSprite;

/// Marks the top-left stats readout.
#[derive(Component)]
struct StatsText;

/// Marks the bottom-left selection/inspector readout.
#[derive(Component)]
struct InfoText;

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------

/// Edge length of the generated body textures. Small — they are drawn a few
/// pixels wide and scaled by the sprite — but big enough for a smooth rim.
const ART_TEX: usize = 64;

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Rasterize one `ART_TEX`-square RGBA texture by sampling `shade` over a disc
/// centered in `[-1, 1]²`. `shade` returns `(luminance, alpha)`: luminance is
/// written to all three color channels (so the sprite's tint sets the actual
/// color) and alpha is the coverage, anti-aliased at the rim.
fn make_body_texture(
    images: &mut Assets<Image>,
    shade: impl Fn(f32, f32, f32) -> (f32, f32),
) -> Handle<Image> {
    let n = ART_TEX;
    let mut data = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let nx = (x as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            // Flip Y so the light lands "up" in world space, not image space.
            let ny = -((y as f32 + 0.5) / n as f32 * 2.0 - 1.0);
            let r = (nx * nx + ny * ny).sqrt();
            let (lum, alpha) = shade(r, nx, ny);
            let l = (lum.clamp(0.0, 1.0) * 255.0) as u8;
            let i = (y * n + x) * 4;
            data[i] = l;
            data[i + 1] = l;
            data[i + 2] = l;
            data[i + 3] = (alpha.clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    images.add(Image::new(
        Extent3d { width: n as u32, height: n as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    ))
}

/// Diffuse shade of a unit sphere at planar radius `r` with surface normal
/// `(nx, ny, nz)`, lit from the upper-left front. Returns luminance in roughly
/// `[0.4, 1.15]` (a bright specular-ish highlight, a dim but visible terminator).
fn sphere_luminance(r: f32, nx: f32, ny: f32) -> f32 {
    let nz = (1.0 - (r * r).min(1.0)).max(0.0).sqrt();
    // Light direction (normalized): from upper-left, tilted toward the viewer.
    const L: [f32; 3] = [-0.395, 0.494, 0.775];
    let diffuse = (nx * L[0] + ny * L[1] + nz * L[2]).max(0.0);
    let lum = 0.40 + 0.75 * diffuse;
    // A faint inner rim shadow gives the body a defined edge against vegetation.
    lum * (1.0 - 0.12 * smoothstep(0.55, 1.0, r))
}

/// Build the three shared body textures once, at startup.
fn build_creature_art(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    // Living body: a lit sphere with a soft, anti-aliased edge.
    let body = make_body_texture(&mut images, |r, nx, ny| {
        (sphere_luminance(r, nx, ny), smoothstep(1.0, 0.9, r))
    });
    // Predator: the same sphere plus a bright rim ring encircling it.
    let predator = make_body_texture(&mut images, |r, nx, ny| {
        let rim = smoothstep(0.72, 0.86, r) * (1.0 - smoothstep(0.9, 1.0, r));
        (sphere_luminance(r, nx, ny) + 0.6 * rim, smoothstep(1.0, 0.9, r))
    });
    // Corpse: a flat, dim stain — no lighting, so it reads as dead matter.
    let corpse = make_body_texture(&mut images, |r, _nx, _ny| {
        (0.55 * (1.0 - 0.35 * r), 0.85 * smoothstep(1.0, 0.82, r))
    });
    commands.insert_resource(CreatureArt { body, predator, corpse });
}

fn setup_camera(mut commands: Commands, grid: Res<ChunkGrid>) {
    let w = grid.width() as f32 * grid.chunk_size();
    let h = grid.height() as f32 * grid.chunk_size();
    let center = Vec2::new(w * 0.5, h * 0.5);
    // Scale is world units per logical pixel; fit the larger side into ~900 px.
    let scale = (w.max(h) / 900.0).max(0.05);
    commands.spawn((
        Camera2d,
        Transform::from_translation(center.extend(0.0)).with_scale(Vec3::splat(scale)),
    ));
}

/// Give the founding cohort a head start so the window opens onto a living
/// ecosystem rather than an overgrazing collapse: standing vegetation at half
/// capacity everywhere (the same start the multi-species tests use). Runs once,
/// before the tiles are colored.
fn seed_vegetation(mut grid: ResMut<ChunkGrid>) {
    for chunk in grid.chunks_mut() {
        chunk.resources.vegetation_biomass = chunk.resources.vegetation_capacity * 0.5;
    }
}

fn setup_tiles(mut commands: Commands, grid: Res<ChunkGrid>) {
    let cs = grid.chunk_size();
    let width = grid.width();
    let mut tiles = Vec::with_capacity(grid.chunks().len());
    for (i, chunk) in grid.chunks().iter().enumerate() {
        let cx = (i as u32 % width) as f32;
        let cy = (i as u32 / width) as f32;
        let center = Vec2::new((cx + 0.5) * cs, (cy + 0.5) * cs);
        let c = vegetation_color(chunk.resources.vegetation_biomass, chunk.resources.vegetation_capacity);
        let e = commands
            .spawn((
                Sprite::from_color(Color::srgba(c[0], c[1], c[2], c[3]), Vec2::splat(cs)),
                Transform::from_translation(center.extend(Z_TILE)),
                TileSprite,
            ))
            .id();
        tiles.push(e);
    }
    commands.insert_resource(Tiles(tiles));
}

fn setup_ui(mut commands: Commands) {
    commands.spawn((
        Text::new(""),
        TextFont::from_font_size(16.0),
        TextColor(Color::srgb(0.96, 0.96, 0.96)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(8.0),
            left: Val::Px(8.0),
            ..default()
        },
        StatsText,
    ));
    commands.spawn((
        Text::new("click an animal to inspect"),
        TextFont::from_font_size(14.0),
        TextColor(Color::srgb(0.92, 0.92, 0.72)),
        Node {
            position_type: PositionType::Absolute,
            bottom: Val::Px(8.0),
            left: Val::Px(8.0),
            ..default()
        },
        InfoText,
    ));
}

// ---------------------------------------------------------------------------
// Per-frame
// ---------------------------------------------------------------------------

/// Run condition gating the sim's own system sets: false while paused.
fn sim_running(speed: Res<SimSpeed>) -> bool {
    !speed.paused
}

/// Exclusive: advances the sim `multiplier - 1` extra times this frame, before
/// Bevy's own `Update` pass runs it once more — `multiplier` ticks total per
/// rendered frame. Each pass is a full, ordinary run of the unmodified sim
/// `Update` schedule (same systems, same divisors), so every tick is computed
/// exactly as it would be at 1x; only how many land in one real frame changes.
/// No-op while paused (the built-in pass is then a no-op too, gated by
/// [`sim_running`]).
fn run_extra_ticks(world: &mut World) {
    let speed = *world.resource::<SimSpeed>();
    if speed.paused {
        return;
    }
    for _ in 1..speed.multiplier {
        world.run_schedule(Update);
    }
}

/// `+`/`=` doubles speed (capped at [`MAX_SPEED_MULTIPLIER`]), `-` halves it
/// (floored at 1x), `1` resets to 1x, `Space` toggles pause.
fn handle_speed_input(keys: Res<ButtonInput<KeyCode>>, mut speed: ResMut<SimSpeed>) {
    if keys.just_pressed(KeyCode::Space) {
        speed.paused = !speed.paused;
    }
    if keys.just_pressed(KeyCode::Equal) || keys.just_pressed(KeyCode::NumpadAdd) {
        speed.multiplier = (speed.multiplier * 2).min(MAX_SPEED_MULTIPLIER);
    }
    if keys.just_pressed(KeyCode::Minus) || keys.just_pressed(KeyCode::NumpadSubtract) {
        speed.multiplier = (speed.multiplier / 2).max(1);
    }
    if keys.just_pressed(KeyCode::Digit1) {
        speed.multiplier = 1;
    }
}

/// Exclusive: project the freshly-advanced world into [`CurrentView`].
fn refresh_view(world: &mut World) {
    let tick = world.resource::<SimClock>().tick.0;
    let view = snapshot_world(world, tick);
    world.insert_resource(CurrentView(view));
}

fn camera_pan_zoom(
    mut cam: Query<&mut Transform, With<Camera2d>>,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut motion: MessageReader<MouseMotion>,
    mut wheel: MessageReader<MouseWheel>,
    time: Res<Time>,
) {
    let Ok(mut t) = cam.single_mut() else {
        return;
    };

    // Wheel zoom: scroll up zooms in (smaller scale).
    let mut factor = 1.0f32;
    for ev in wheel.read() {
        factor *= 1.0 - (ev.y * 0.1).clamp(-0.5, 0.5);
    }
    if factor != 1.0 {
        let s = (t.scale.x * factor).clamp(0.02, 40.0);
        t.scale = Vec3::splat(s);
    }

    // Right-drag pan (screen y is down, world y is up).
    if buttons.pressed(MouseButton::Right) {
        let mut delta = Vec2::ZERO;
        for ev in motion.read() {
            delta += ev.delta;
        }
        t.translation.x -= delta.x * t.scale.x;
        t.translation.y += delta.y * t.scale.y;
    } else {
        motion.clear();
    }

    // Keyboard pan.
    let mut dir = Vec2::ZERO;
    if keys.pressed(KeyCode::KeyW) || keys.pressed(KeyCode::ArrowUp) {
        dir.y += 1.0;
    }
    if keys.pressed(KeyCode::KeyS) || keys.pressed(KeyCode::ArrowDown) {
        dir.y -= 1.0;
    }
    if keys.pressed(KeyCode::KeyA) || keys.pressed(KeyCode::ArrowLeft) {
        dir.x -= 1.0;
    }
    if keys.pressed(KeyCode::KeyD) || keys.pressed(KeyCode::ArrowRight) {
        dir.x += 1.0;
    }
    if dir != Vec2::ZERO {
        let speed = 500.0 * t.scale.x * time.delta_secs();
        t.translation.x += dir.x * speed;
        t.translation.y += dir.y * speed;
    }
}

/// `C` toggles between coloring animals by emergent species and by diet.
fn toggle_color_mode(keys: Res<ButtonInput<KeyCode>>, mut mode: ResMut<ColorMode>) {
    if keys.just_pressed(KeyCode::KeyC) {
        mode.by_species = !mode.by_species;
    }
}

fn sync_sprites(
    mut commands: Commands,
    view: Res<CurrentView>,
    mode: Res<ColorMode>,
    art: Res<CreatureArt>,
    mut pool: ResMut<SpritePool>,
    mut q: Query<(&mut Transform, &mut Sprite), With<EntitySprite>>,
) {
    let entities = &view.0.entities;

    // Grow the pool, spawning newcomers already carrying their correct look so
    // they do not flash at the origin for a frame.
    while pool.0.len() < entities.len() {
        let snap = &entities[pool.0.len()];
        let c = mode.color(snap);
        let z = if snap.alive { Z_ANIMAL } else { Z_CORPSE };
        let e = commands
            .spawn((
                Sprite {
                    image: art.texture_for(snap),
                    color: Color::srgba(c[0], c[1], c[2], c[3]),
                    custom_size: Some(Vec2::splat(draw_size(snap.body_size))),
                    ..default()
                },
                Transform::from_translation(Vec3::new(snap.position.x, snap.position.y, z)),
                EntitySprite,
            ))
            .id();
        pool.0.push(e);
    }
    // Shrink to fit.
    while pool.0.len() > entities.len() {
        if let Some(e) = pool.0.pop() {
            commands.entity(e).despawn();
        }
    }

    // Refresh every existing sprite from this frame's snapshot — texture too, so
    // an animal that dies or crosses the predator threshold restyles in place.
    for (snap, &e) in entities.iter().zip(pool.0.iter()) {
        if let Ok((mut t, mut sprite)) = q.get_mut(e) {
            let z = if snap.alive { Z_ANIMAL } else { Z_CORPSE };
            t.translation = Vec3::new(snap.position.x, snap.position.y, z);
            let c = mode.color(snap);
            sprite.image = art.texture_for(snap);
            sprite.color = Color::srgba(c[0], c[1], c[2], c[3]);
            sprite.custom_size = Some(Vec2::splat(draw_size(snap.body_size)));
        }
    }
}

fn update_tiles(
    grid: Res<ChunkGrid>,
    tiles: Res<Tiles>,
    mut q: Query<&mut Sprite, With<TileSprite>>,
) {
    for (chunk, &e) in grid.chunks().iter().zip(tiles.0.iter()) {
        if let Ok(mut sprite) = q.get_mut(e) {
            let c =
                vegetation_color(chunk.resources.vegetation_biomass, chunk.resources.vegetation_capacity);
            sprite.color = Color::srgba(c[0], c[1], c[2], c[3]);
        }
    }
}

fn handle_picking(
    buttons: Res<ButtonInput<MouseButton>>,
    windows: Query<&Window>,
    cam: Query<(&Camera, &GlobalTransform), With<Camera2d>>,
    view: Res<CurrentView>,
    mut selected: ResMut<Selected>,
) {
    if !buttons.just_pressed(MouseButton::Left) {
        return;
    }
    let Ok(window) = windows.single() else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        return;
    };
    let Ok((camera, cam_tf)) = cam.single() else {
        return;
    };
    let Ok(world) = camera.viewport_to_world_2d(cam_tf, cursor) else {
        return;
    };
    // Convert the Bevy-glam point to the sim-glam point render_bridge expects.
    selected.0 = pick_nearest(&view.0, SimVec2::new(world.x, world.y), 3.0);
}

fn draw_selection(
    selected: Res<Selected>,
    view: Res<CurrentView>,
    time: Res<Time>,
    mut gizmos: Gizmos,
) {
    let Some(id) = selected.0 else {
        return;
    };
    if let Some(e) = find_entity(&view.0, id) {
        let pos = Vec2::new(e.position.x, e.position.y);
        let body_radius = draw_size(e.body_size) * 0.5;
        // A tight white ring hugging the body, plus a softly pulsing amber ring
        // outside it — a livelier "selected" cue than a single static circle.
        let pulse = 0.5 + 0.5 * (time.elapsed_secs() * 4.0).sin();
        gizmos.circle_2d(pos, body_radius + 2.0, Color::srgba(1.0, 1.0, 1.0, 0.55));
        gizmos.circle_2d(
            pos,
            body_radius + 5.0 + 2.5 * pulse,
            Color::srgba(1.0, 0.9, 0.2, 0.9),
        );
    }
}

#[allow(clippy::type_complexity)]
fn update_ui(
    view: Res<CurrentView>,
    selected: Res<Selected>,
    mode: Res<ColorMode>,
    speed: Res<SimSpeed>,
    mut stats: Query<&mut Text, (With<StatsText>, Without<InfoText>)>,
    mut info: Query<&mut Text, (With<InfoText>, Without<StatsText>)>,
) {
    let v = &view.0;
    let alive = v.entities.iter().filter(|e| e.alive).count();
    let corpses = v.entities.len() - alive;
    let predators = v.entities.iter().filter(|e| e.alive && e.carnivory >= 0.6).count();
    // Distinct emergent species currently alive.
    let species: HashSet<u32> = v.entities.iter().filter(|e| e.alive).filter_map(|e| e.clade).collect();

    if let Ok(mut t) = stats.single_mut() {
        let color_by = if mode.by_species { "species" } else { "diet" };
        let speed_label = if speed.paused {
            "paused (Space to resume)".to_string()
        } else {
            format!("{}x  (+/- speed, Space to pause)", speed.multiplier)
        };
        t.0 = format!(
            "tick {}   |   alive {alive}  (predators {predators})   |   corpses {corpses}   |   \
             species {}   |   color: {color_by}  (C to switch)   |   speed: {speed_label}",
            v.tick,
            species.len(),
        );
    }
    if let Ok(mut t) = info.single_mut() {
        t.0 = match selected.0.and_then(|id| find_entity(v, id)) {
            Some(e) => {
                let clade = e.clade.map_or_else(|| "-".to_string(), |c| c.to_string());
                format!(
                    "#{}  species {}  archetype {}  gen {}  size {:.2}  diet {:.2}  energy {:.0}%",
                    e.stable_id,
                    clade,
                    e.species,
                    e.generation,
                    e.body_size,
                    e.carnivory,
                    e.energy_fraction * 100.0
                )
            }
            None => "click an animal to inspect".to_string(),
        };
    }
}
