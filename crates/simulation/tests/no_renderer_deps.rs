//! Phase 7 gate: the headless simulation must not pull in any renderer,
//! windowing, or GUI dependency. The viewer adds those on top; the core stays
//! lean enough to run fast and headless.

use std::process::Command;

#[test]
fn headless_simulation_has_no_renderer_dependencies() {
    let output = Command::new(env!("CARGO"))
        .args(["tree", "-p", "lifesim-simulation", "-e", "normal", "--prefix", "none"])
        .output()
        .expect("run cargo tree");
    assert!(
        output.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let tree = String::from_utf8_lossy(&output.stdout);

    // Crate names whose presence would mean a renderer/windowing/GUI stack
    // leaked into the headless build. With `--prefix none`, each dependency line
    // begins with the crate name, so we match the leading token exactly (no
    // substring false positives like "ash" inside "hashbrown").
    const RENDERER_CRATES: &[&str] = &[
        "wgpu",
        "winit",
        "naga",
        "egui",
        "bevy_egui",
        "bevy_render",
        "bevy_winit",
        "bevy_sprite",
        "bevy_pbr",
        "bevy_ui",
        "bevy_core_pipeline",
        "bevy_window",
        "bevy_gizmos",
        "bevy_text",
    ];

    let mut leaked: Vec<&str> = Vec::new();
    for line in tree.lines() {
        let name = line.split_whitespace().next().unwrap_or("");
        if RENDERER_CRATES.contains(&name) && !leaked.contains(&name) {
            leaked.push(name);
        }
    }
    assert!(leaked.is_empty(), "renderer deps leaked into the headless sim: {leaked:?}");
}
