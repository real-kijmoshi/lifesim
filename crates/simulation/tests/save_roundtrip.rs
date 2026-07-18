//! Phase 7 determinism gate: saving at tick T and resuming must reproduce an
//! uninterrupted run exactly.
//!
//! Save the world at T (through bincode, to exercise real serialization),
//! restore it into a fresh app, and run both the reference and restored worlds
//! forward N ticks. Their full snapshots must be byte-identical — proof that
//! save/restore preserves every scrap of state the simulation depends on, and
//! that resuming is invariant to the fresh `Entity` handles a restore assigns.

use lifesim_simulation::{
    build_app, load_sim_bytes, save_sim_bytes, snapshot_sim, SimConfig, WorldConfig,
};

fn advance(app: &mut bevy_app::prelude::App, ticks: u64) {
    for _ in 0..ticks {
        app.update();
    }
}

#[test]
fn save_and_resume_is_bit_identical_to_an_uninterrupted_run() {
    let config = SimConfig {
        world: WorldConfig { chunks_x: 12, chunks_y: 12, chunk_size: 64.0, seed: 5 },
        animals: 300,
        master_seed: 9,
        speciation: None,
        ..SimConfig::default()
    };
    const T: u64 = 1_500;
    const N: u64 = 1_000;

    // Reference run: advance to T, save, then keep running to T+N.
    let mut reference = build_app(config);
    reference.finish();
    reference.cleanup();
    advance(&mut reference, T);

    let bytes = save_sim_bytes(&snapshot_sim(reference.world_mut())).expect("serialize");
    assert!(!bytes.is_empty(), "snapshot should not be empty");

    advance(&mut reference, N);
    let reference_fp = save_sim_bytes(&snapshot_sim(reference.world_mut())).expect("serialize");

    // Restored run: a fresh app, load the T snapshot, run the same N ticks.
    let mut restored = build_app(config);
    restored.finish();
    restored.cleanup();
    let snap = load_sim_bytes(&bytes).expect("deserialize");
    lifesim_simulation::restore_sim(restored.world_mut(), &snap);
    advance(&mut restored, N);
    let restored_fp = save_sim_bytes(&snapshot_sim(restored.world_mut())).expect("serialize");

    assert_eq!(
        reference_fp.len(),
        restored_fp.len(),
        "resumed snapshot differs in size from the uninterrupted run"
    );
    assert!(
        reference_fp == restored_fp,
        "resumed run diverged from the uninterrupted run — save/restore lost state \
         or the sim is not Entity-order-invariant"
    );
}
