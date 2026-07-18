//! Phase 6: births record parentage and generation, keyed by durable StableId.

use bevy_ecs::prelude::With;
use lifesim_biology::{Alive, Generation, Parentage};
use lifesim_common::StableId;
use lifesim_simulation::{build_app, Population, SimConfig, WorldConfig};
use std::collections::HashMap;

#[test]
fn births_record_parentage_and_generation() {
    let config = SimConfig {
        world: WorldConfig { chunks_x: 16, chunks_y: 16, chunk_size: 64.0, seed: 42 },
        animals: 500,
        master_seed: 7,
        speciation: None,
        ..SimConfig::default()
    };
    let mut app = build_app(config);
    app.finish();
    app.cleanup();
    for _ in 0..3_000 {
        app.update();
    }

    let pop = *app.world().resource::<Population>();
    assert!(pop.births > 0, "expected in-sim births");
    assert!(pop.max_generation >= 1, "expected at least generation 1, got {}", pop.max_generation);

    // Map every living animal's StableId to its generation, so we can cross-check
    // a child against a still-living parent.
    let world = app.world_mut();
    let mut gen_by_id: HashMap<u64, u32> = HashMap::new();
    {
        let mut q = world.query_filtered::<(&StableId, &Generation), With<Alive>>();
        for (id, g) in q.iter(world) {
            gen_by_id.insert(id.0, g.0);
        }
    }

    let mut children = 0;
    let mut checked_against_living_mother = 0;
    let mut q = world.query_filtered::<(&StableId, &Generation, &Parentage), With<Alive>>();
    for (id, g, p) in q.iter(world) {
        children += 1;
        assert!(g.0 >= 1, "a child carrying parentage must be at least generation 1");
        assert!(p.birth_tick.0 > 0, "birth_tick should be recorded");
        assert_ne!(p.mother, p.father, "the two parents should be distinct");
        assert_ne!(p.mother.0, id.0, "an animal is not its own parent");
        if let Some(&mother_gen) = gen_by_id.get(&p.mother.0) {
            assert_eq!(g.0, mother_gen + 1, "child generation should be its mother's + 1");
            checked_against_living_mother += 1;
        }
    }
    assert!(children > 0, "expected living animals carrying recorded parentage");
    assert!(
        checked_against_living_mother > 0,
        "expected some living mother-child pairs to cross-check the generation counter"
    );
}
