//! The perceive → decide → act behavioral loop.
//!
//! Three systems, run at [`BEHAVIOR_HZ`], turn physiology and environment into
//! movement, with **no species-specific branches** anywhere:
//!
//! 1. [`sense_system`] — look around for food and threats; fade and update
//!    memory.
//! 2. [`decide_system`] — convert needs into drives, pick a [`Goal`], and steer
//!    toward it (setting `Velocity`, which `physics` integrates).
//! 3. [`forage_system`] — eat vegetation in the current chunk to restore energy
//!    (deterministic: shared biomass is consumed in `StableId` order).

use bevy_ecs::prelude::{Entity, Local, Query, Res, Resource, With, World};
use glam::Vec2;
use lifesim_biology::{Alive, Energy, EntityRng, Hydration, Infection, Injury, Phenotype};
use lifesim_brain::{Brain, INPUTS, OUTPUTS};
use lifesim_common::StableId;
use lifesim_math::{lerp, SpatialHash};
use lifesim_world::{ChunkCoord, ChunkGrid, Position, Velocity};

use crate::components::{BrainDrive, Drives, Goal, Memory, Perception, Personality};

/// Rate of the behavioral loop, in Hz. One invocation represents `1 /
/// BEHAVIOR_HZ` seconds — used to size memory decay and eating per step.
pub const BEHAVIOR_HZ: u64 = 10;

/// Seconds represented by one behavioral step.
const STEP_SECONDS: f32 = 1.0 / BEHAVIOR_HZ as f32;

/// A chunk with more standing biomass than this counts as "has food".
const FOOD_BIOMASS_THRESHOLD: f32 = 1.0;

/// Memory strength lost per behavioral step (a memory lasts ~60 s), long
/// enough that a remembered food source stays useful across a walk to it.
const MEMORY_DECAY_PER_STEP: f32 = STEP_SECONDS / 60.0;

/// Hunger (1 − energy fraction) above which an animal actively seeks food.
const HUNGER_SEEK_THRESHOLD: f32 = 0.25;

/// Hunger above which an animal eats food it is standing on.
const EAT_HUNGER_THRESHOLD: f32 = 0.05;

/// Fear above which fleeing overrides all other goals.
const FEAR_ACT_THRESHOLD: f32 = 0.3;

/// Biomass an animal consumes per behavioral step, per unit body size.
///
/// Deliberately modest: an animal grazes a chunk down gradually over several
/// seconds rather than stripping it bare in a single feeding bout. Since resting
/// metabolism only costs ~1 energy/s, even this gentle rate keeps a foraging
/// animal fed, while letting a chunk's logistic regrowth keep pace with the herd
/// — the difference between a grazed steady state and a boom-and-bust collapse.
const EAT_RATE_PER_SIZE: f32 = 3.0;

/// Energy restored per unit of biomass eaten.
const ENERGY_PER_BIOMASS: f32 = 1.0;

/// Fraction of top speed used while wandering (cruise, not sprint).
const WANDER_SPEED_FRACTION: f32 = 0.5;

/// Chance per step of picking a new wander heading.
const WANDER_REROLL_CHANCE: f32 = 0.1;

/// A synthetic threat the whole population can sense — the "predator signal"
/// used to exercise fleeing before real predators exist (Phase 5).
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct PredatorSignal {
    /// Position of the current threat, if any.
    pub threat: Option<Vec2>,
}

/// System: refresh each animal's perception and memory.
///
/// Scans the chunks overlapping the animal's sight range for the nearest one
/// bearing food, notes food in its own chunk, sizes up any threat, fades its
/// memory, and remembers food it can see. Each animal reads shared, immutable
/// world state and writes only its own components, so this is order-independent.
pub fn sense_system(
    grid: Res<ChunkGrid>,
    signal: Res<PredatorSignal>,
    mut query: Query<(&Position, &Phenotype, &mut Perception, &mut Memory), With<Alive>>,
) {
    let chunk_size = grid.chunk_size();
    for (pos, phenotype, mut perception, mut memory) in &mut query {
        memory.decay(MEMORY_DECAY_PER_STEP);

        let sight = phenotype.sight_range;
        let here = grid.chunk_at(*pos);
        let food_here = grid
            .get(here)
            .map(|c| c.resources.vegetation_biomass)
            .unwrap_or(0.0);

        // Scan the chunk neighbourhood covering the sight radius for the nearest
        // food-bearing chunk (scan order is fixed, so ties resolve the same way
        // every run).
        let radius = (sight / chunk_size).ceil() as i32;
        let mut best: Option<Vec2> = None;
        let mut best_biomass = 0.0;
        let mut best_dist = f32::INFINITY;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let cx = here.x as i32 + dx;
                let cy = here.y as i32 + dy;
                if cx < 0 || cy < 0 {
                    continue;
                }
                let Some(chunk) = grid.get(ChunkCoord::new(cx as u32, cy as u32)) else {
                    continue;
                };
                let biomass = chunk.resources.vegetation_biomass;
                if biomass <= FOOD_BIOMASS_THRESHOLD {
                    continue;
                }
                let center = Vec2::new(
                    (cx as f32 + 0.5) * chunk_size,
                    (cy as f32 + 0.5) * chunk_size,
                );
                let dist = center.distance(pos.0);
                if dist <= sight && dist < best_dist {
                    best = Some(center);
                    best_biomass = biomass;
                    best_dist = dist;
                }
            }
        }

        perception.food_here = food_here;
        perception.food_target = best;
        perception.food_biomass = best_biomass;

        // Remember food: the exact spot if standing on it, else the seen chunk.
        if food_here > FOOD_BIOMASS_THRESHOLD {
            memory.remember(pos.0);
        } else if let Some(target) = best {
            memory.remember(target);
        }

        // Sense a threat within sight range.
        perception.threat = signal
            .threat
            .filter(|t| t.distance(pos.0) <= sight.max(1.0));
    }
}

/// System: run each animal's brain to choose an exploration heading.
///
/// Feeds the network a fixed-order sensory vector (bias, hunger, thirst, fear,
/// whether food is visible and in which direction, whether a threat is present)
/// and stores its steering output in [`BrainDrive`]. The brain is evolvable and
/// heritable, so *how* an animal explores is under selection; the survival
/// reflexes in [`decide_system`] still override it. Each animal touches only its
/// own components, so order does not matter; `Brain::evaluate` is deterministic.
#[allow(clippy::type_complexity)]
pub fn brain_update_system(
    mut query: Query<
        (&Position, &Perception, &Energy, &Hydration, &Phenotype, &mut Brain, &mut BrainDrive),
        With<Alive>,
    >,
) {
    for (pos, perception, energy, hydration, phenotype, mut brain, mut brain_drive) in &mut query {
        let mut inputs = [0.0f32; INPUTS];
        inputs[0] = 1.0; // bias
        inputs[1] = 1.0 - energy.0.ratio(); // hunger
        inputs[2] = 1.0 - hydration.0.ratio(); // thirst
        if let Some(threat) = perception.threat {
            inputs[3] =
                (1.0 - threat.distance(pos.0) / phenotype.sight_range.max(1.0)).clamp(0.0, 1.0);
            inputs[7] = 1.0;
        }
        if let Some(food) = perception.food_target {
            let dir = (food - pos.0).normalize_or_zero();
            inputs[4] = 1.0;
            inputs[5] = dir.x;
            inputs[6] = dir.y;
        }

        let mut outputs = [0.0f32; OUTPUTS];
        brain.evaluate(&inputs, &mut outputs);
        let heading = Vec2::new(outputs[0], outputs[1]);
        brain_drive.wander = if heading.length_squared() > 1e-6 {
            heading.normalize()
        } else {
            Vec2::ZERO
        };
    }
}

/// System: turn needs into drives, choose a goal, and steer.
///
/// Fleeing beats foraging beats wandering. When hungry with no food in sight,
/// the animal *recalls* a food location from memory — the basis of revisiting
/// known food. Velocity is set toward the chosen goal at a personality-scaled
/// speed. Each animal uses only its own components and its private RNG stream,
/// so decisions are independent of iteration order.
#[allow(clippy::type_complexity)]
pub fn decide_system(
    mut query: Query<
        (
            &Position,
            &Perception,
            &Memory,
            &Energy,
            &Hydration,
            &Phenotype,
            &Personality,
            &BrainDrive,
            Option<&Injury>,
            &mut EntityRng,
            &mut Drives,
            &mut Goal,
            &mut Velocity,
        ),
        With<Alive>,
    >,
) {
    for (pos, perception, memory, energy, hydration, phenotype, personality, brain_drive, injury, mut rng, mut drives, mut goal, mut velocity) in
        &mut query
    {
        let hunger = 1.0 - energy.0.ratio();
        let thirst = 1.0 - hydration.0.ratio();
        let (fear, threat_pos) = match perception.threat {
            Some(threat) => {
                let closeness =
                    (1.0 - threat.distance(pos.0) / phenotype.sight_range.max(1.0)).clamp(0.0, 1.0);
                // A cautious animal is more easily frightened; a bold one less.
                let sensitivity = lerp(0.6, 1.4, personality.caution) * (1.0 - 0.5 * personality.boldness);
                ((closeness * sensitivity).clamp(0.0, 1.0), Some(threat))
            }
            None => (0.0, None),
        };
        *drives = Drives { hunger, thirst, fear };

        // Arbitrate the goal.
        let chosen = if fear > FEAR_ACT_THRESHOLD {
            let away = (pos.0 - threat_pos.unwrap_or(pos.0)).normalize_or_zero();
            Goal::Flee(if away == Vec2::ZERO { Vec2::X } else { away })
        } else if hunger > HUNGER_SEEK_THRESHOLD {
            if let Some(target) = perception.food_target {
                Goal::SeekFood(target)
            } else if let Some(target) = memory.recall(&mut rng.0) {
                Goal::SeekFood(target)
            } else {
                choose_wander(brain_drive.wander, &mut rng.0, *goal)
            }
        } else {
            choose_wander(brain_drive.wander, &mut rng.0, *goal)
        };
        *goal = chosen;

        // Steer toward the goal. Activity scales cruising speed; wounds slow it.
        let mobility = injury.map(|i| i.mobility()).unwrap_or(1.0);
        let speed = phenotype.max_speed * lerp(0.6, 1.0, personality.activity) * mobility;
        velocity.0 = match chosen {
            Goal::Wander(heading) => heading * speed * WANDER_SPEED_FRACTION,
            Goal::SeekFood(target) => (target - pos.0).normalize_or_zero() * speed,
            Goal::Flee(direction) => direction * speed,
        };
    }
}

/// Choose a wander goal, preferring the brain's chosen heading when it has an
/// opinion, and falling back to a randomly persistent heading otherwise.
fn choose_wander(brain_wander: Vec2, rng: &mut lifesim_math::RngStream, current: Goal) -> Goal {
    if brain_wander.length_squared() > 1e-6 {
        Goal::Wander(brain_wander)
    } else {
        random_wander(rng, current)
    }
}

/// Fallback wander: keep the current heading most of the time, occasionally
/// re-roll a fresh random one.
fn random_wander(rng: &mut lifesim_math::RngStream, current: Goal) -> Goal {
    if let Goal::Wander(heading) = current {
        if !rng.chance(WANDER_REROLL_CHANCE) {
            return Goal::Wander(heading);
        }
    }
    let angle = rng.next_f32() * std::f32::consts::TAU;
    Goal::Wander(Vec2::new(angle.cos(), angle.sin()))
}

/// System: eat vegetation in the current chunk to restore energy.
///
/// Exclusive and deterministic: hungry animals standing on food are collected,
/// sorted by [`StableId`], and fed in that order, so a contested chunk is
/// depleted the same way every run regardless of ECS iteration order.
pub fn forage_system(world: &mut World) {
    // 1. Gather eaters (hungry, with food underfoot).
    let mut eaters: Vec<(u64, Entity, Vec2, f32)> = Vec::new();
    {
        let mut q = world
            .query_filtered::<(&StableId, Entity, &Position, &Phenotype, &Energy, &Perception), With<Alive>>();
        for (id, entity, pos, phenotype, energy, perception) in q.iter(world) {
            let hunger = 1.0 - energy.0.ratio();
            if hunger > EAT_HUNGER_THRESHOLD && perception.food_here > FOOD_BIOMASS_THRESHOLD {
                let desired = EAT_RATE_PER_SIZE * phenotype.body_size;
                eaters.push((id.0, entity, pos.0, desired));
            }
        }
    }
    if eaters.is_empty() {
        return;
    }
    // StableIds are unique, so an unstable sort gives the same order, faster.
    eaters.sort_unstable_by_key(|e| e.0);

    // 2. Deplete biomass and restore energy in StableId order.
    for (_, entity, pos, desired) in eaters {
        let coord = world.resource::<ChunkGrid>().chunk_at(Position(pos));
        let eaten = {
            let mut grid = world.resource_mut::<ChunkGrid>();
            match grid.get_mut(coord) {
                Some(chunk) => {
                    let available = chunk.resources.vegetation_biomass;
                    let eaten = desired.min(available);
                    chunk.resources.vegetation_biomass = available - eaten;
                    eaten
                }
                None => 0.0,
            }
        };
        if eaten > 0.0 {
            if let Some(mut energy) = world.get_mut::<Energy>(entity) {
                energy.0.restore(eaten * ENERGY_PER_BIOMASS);
            }
        }
    }
}

/// Carnivory phenotype at or above which an animal hunts (and below which it is
/// prey). A gene threshold, not a species label.
pub const CARNIVORE_THRESHOLD: f32 = 0.6;

/// Reach (world units) of a predation attack.
const PREDATION_RANGE: f32 = 4.0;

/// Hunger (1 − energy fraction) above which a carnivore bothers to hunt.
const PREDATION_HUNGER_THRESHOLD: f32 = 0.4;

/// Base attack damage, scaled by the attacker's strength and carnivory.
const ATTACK_BASE: f32 = 8.0;

/// Fraction of damage dealt that the predator gains back as energy.
const PREDATION_EFFICIENCY: f32 = 0.7;

/// Injury severity inflicted per point of attack damage.
const INJURY_PER_DAMAGE: f32 = 0.05;

/// System: carnivores attack nearby prey, transferring energy (1/BEHAVIOR_HZ s).
///
/// Fully gene-driven and species-agnostic: an animal hunts if its `carnivory`
/// phenotype is at least [`CARNIVORE_THRESHOLD`] and it is hungry; its prey are
/// nearby animals *below* that threshold. Damage scales with the attacker's
/// strength and carnivory; the predator recovers a fraction as energy, and prey
/// that run out of energy die via the normal death path, becoming corpses that
/// feed the nutrient cycle.
///
/// Exclusive and deterministic: attacks are resolved in ascending attacker
/// [`StableId`] order (nearest prey, ties broken by prey `StableId`), so a
/// contested prey is depleted the same way every run.
pub fn predation_system(world: &mut World, mut scratch: Local<PredationScratch>) {
    // Reused scratch (see PredationScratch): no per-tick heap churn once warmed.
    let PredationScratch { agents, prey, attacks } = &mut *scratch;

    // 1. Gather all living animals.
    agents.clear();
    {
        let mut q = world
            .query_filtered::<(&StableId, Entity, &Position, &Phenotype, &Energy), With<Alive>>();
        for (id, entity, pos, phenotype, energy) in q.iter(world) {
            agents.push(PredationAgent {
                id: id.0,
                entity,
                pos: pos.0,
                carnivory: phenotype.carnivory,
                strength: phenotype.strength,
                hungry: (1.0 - energy.0.ratio()) > PREDATION_HUNGER_THRESHOLD,
            });
        }
    }
    if agents.len() < 2 {
        return;
    }
    // StableIds are unique, so an unstable sort gives the same order, faster.
    agents.sort_unstable_by_key(|a| a.id);

    // 2. Spatial hash of prey (below the carnivore threshold). Prey are supplied
    //    in ascending-StableId order, so neighbour iteration is deterministic.
    prey.rebuild(
        PREDATION_RANGE,
        agents
            .iter()
            .enumerate()
            .filter(|(_, a)| a.carnivory < CARNIVORE_THRESHOLD)
            .map(|(i, a)| (i, a.pos)),
    );

    // 3. Each hungry carnivore picks its nearest prey within range.
    let r2 = PREDATION_RANGE * PREDATION_RANGE;
    attacks.clear();
    for attacker in agents.iter() {
        if attacker.carnivory < CARNIVORE_THRESHOLD || !attacker.hungry {
            continue;
        }
        let mut best: Option<usize> = None;
        let mut best_key = (f32::INFINITY, u64::MAX);
        prey.for_each_neighbor(attacker.pos, |j| {
            let d2 = agents[j].pos.distance_squared(attacker.pos);
            if d2 <= r2 {
                let key = (d2, agents[j].id);
                if key.0 < best_key.0 || (key.0 == best_key.0 && key.1 < best_key.1) {
                    best_key = key;
                    best = Some(j);
                }
            }
        });
        if let Some(j) = best {
            let damage = ATTACK_BASE * attacker.strength.max(0.1) * attacker.carnivory;
            attacks.push((attacker.entity, agents[j].entity, damage));
        }
    }

    // 4. Apply in attacker-StableId order.
    for (attacker_entity, prey_entity, damage) in attacks.iter().copied() {
        if let Some(mut prey_energy) = world.get_mut::<Energy>(prey_entity) {
            prey_energy.0.drain(damage);
        }
        if let Some(mut prey_injury) = world.get_mut::<Injury>(prey_entity) {
            prey_injury.wound(damage * INJURY_PER_DAMAGE);
        }
        if let Some(mut attacker_energy) = world.get_mut::<Energy>(attacker_entity) {
            attacker_energy.0.restore(damage * PREDATION_EFFICIENCY);
        }
    }
}

/// A living animal as seen by [`predation_system`].
struct PredationAgent {
    id: u64,
    entity: Entity,
    pos: Vec2,
    carnivory: f32,
    strength: f32,
    hungry: bool,
}

/// Reusable scratch for [`predation_system`], held in a `Local`.
#[derive(Default)]
pub struct PredationScratch {
    agents: Vec<PredationAgent>,
    prey: SpatialHash,
    attacks: Vec<(Entity, Entity, f32)>,
}

/// Distance (world units) within which an infected animal can infect another.
const DISEASE_RANGE: f32 = 6.0;

/// Per-infected-neighbour transmission chance per second at zero resistance.
const BASE_TRANSMISSION: f32 = 0.05;

/// Severity a newly-infected animal starts at.
const INFECTION_ONSET: f32 = 0.3;

/// Energy spent per second per unit of infection severity (being ill is costly).
const ILLNESS_ENERGY_COST: f32 = 3.0;

/// Base severity recovered per second (scaled up by resistance).
const RECOVERY_BASE: f32 = 0.02;

/// System: spread, run, and recover from disease (1/BEHAVIOR_HZ s... scheduled
/// at 1 Hz in the sim).
///
/// Density-driven and gene-modulated, with no per-species logic. Infected
/// animals pay an energy cost and recover faster the higher their
/// `disease_resistance`; healthy animals catch it from nearby infected ones
/// with a probability lowered by their own resistance — so an outbreak selects
/// for resistance. Exclusive and deterministic: animals are processed in
/// ascending [`StableId`] order, and each infection roll draws from that
/// animal's own RNG stream, using a snapshot of who was infected at the start of
/// the step.
pub fn disease_system(world: &mut World, mut scratch: Local<DiseaseScratch>) {
    // Reused scratch (see DiseaseScratch): no per-tick heap churn once warmed.
    let DiseaseScratch { agents, infected } = &mut *scratch;

    // 1. Snapshot all living animals.
    agents.clear();
    {
        let mut q = world.query_filtered::<(
            &StableId,
            Entity,
            &Position,
            &Phenotype,
            &Infection,
        ), With<Alive>>();
        for (id, entity, pos, phenotype, infection) in q.iter(world) {
            agents.push(DiseaseAgent {
                id: id.0,
                entity,
                pos: pos.0,
                severity: infection.severity,
                resistance: phenotype.disease_resistance,
            });
        }
    }
    if agents.is_empty() {
        return;
    }
    // StableIds are unique, so an unstable sort gives the same order, faster.
    agents.sort_unstable_by_key(|a| a.id);

    // 2. Spatial hash of the currently-infected (this step's snapshot). The
    //    infected are supplied in ascending-StableId order for determinism.
    infected.rebuild(
        DISEASE_RANGE,
        agents
            .iter()
            .enumerate()
            .filter(|(_, a)| a.severity > 0.0)
            .map(|(i, a)| (i, a.pos)),
    );

    // 3. Process each animal in StableId order.
    let r2 = DISEASE_RANGE * DISEASE_RANGE;
    for a in agents.iter() {
        if a.severity > 0.0 {
            // Recover (faster with resistance) and pay the illness cost.
            let recovery = RECOVERY_BASE * (0.5 + a.resistance);
            let new_severity = (a.severity - recovery).max(0.0);
            if let Some(mut infection) = world.get_mut::<Infection>(a.entity) {
                infection.severity = new_severity;
            }
            if let Some(mut energy) = world.get_mut::<Energy>(a.entity) {
                energy.0.drain(ILLNESS_ENERGY_COST * a.severity);
            }
        } else {
            // Count infected neighbours from the snapshot.
            let mut nearby = 0u32;
            infected.for_each_neighbor(a.pos, |j| {
                if agents[j].pos.distance_squared(a.pos) <= r2 {
                    nearby += 1;
                }
            });
            if nearby > 0 {
                let per = (BASE_TRANSMISSION * (1.0 - a.resistance)).clamp(0.0, 1.0);
                let prob = 1.0 - (1.0 - per).powi(nearby as i32);
                let caught = world
                    .get_mut::<EntityRng>(a.entity)
                    .map(|mut rng| rng.0.chance(prob))
                    .unwrap_or(false);
                if caught {
                    if let Some(mut infection) = world.get_mut::<Infection>(a.entity) {
                        infection.severity = INFECTION_ONSET;
                    }
                }
            }
        }
    }
}

/// A living animal as seen by [`disease_system`].
struct DiseaseAgent {
    id: u64,
    entity: Entity,
    pos: Vec2,
    severity: f32,
    resistance: f32,
}

/// Reusable scratch for [`disease_system`], held in a `Local`.
#[derive(Default)]
pub struct DiseaseScratch {
    agents: Vec<DiseaseAgent>,
    infected: SpatialHash,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{BrainDrive, Goal, Memory, Perception, Personality};
    use bevy_ecs::prelude::*;
    use bevy_ecs::schedule::Schedule;
    use lifesim_biology::EntityRng;
    use lifesim_genetics::Genome;
    use lifesim_world::WorldConfig;

    fn grid_with_food(food_chunk: ChunkCoord, biomass: f32) -> ChunkGrid {
        let mut grid = ChunkGrid::generate(&WorldConfig {
            chunks_x: 8,
            chunks_y: 8,
            chunk_size: 64.0,
            seed: 5,
        });
        // Clear all biomass, then place food in one chunk.
        for chunk in grid.chunks_mut() {
            chunk.resources.vegetation_biomass = 0.0;
        }
        grid.get_mut(food_chunk).unwrap().resources.vegetation_biomass = biomass;
        grid
    }

    fn phenotype() -> Phenotype {
        let mut g = Genome::uniform(0.5);
        g.set(lifesim_genetics::GeneId::SightRange, 1.0); // long sight for tests
        Phenotype::from_genome(&g)
    }

    #[test]
    fn hungry_animal_steers_toward_visible_food() {
        let food_chunk = ChunkCoord::new(3, 3);
        let mut world = World::new();
        world.insert_resource(grid_with_food(food_chunk, 500.0));
        world.insert_resource(PredatorSignal::default());

        // Animal within sight of the food chunk's centre (30 units away),
        // nearly starving. (Sight range is short — long-range foraging is
        // memory-driven, exercised by the revisit test in the simulation crate.)
        let start = Vec2::new(194.0, 224.0);
        let animal = world
            .spawn((
                StableId(0),
                Position(start),
                Velocity(Vec2::ZERO),
                Energy::with_fraction(100.0, 0.1),
                Hydration::full(100.0),
                phenotype(),
                Personality::from_genome(&Genome::uniform(0.5)),
                Perception::default(),
                Memory::default(),
                Drives::default(),
                Goal::default(),
                BrainDrive::default(),
                EntityRng::new(1, 0, 9),
                Alive,
            ))
            .id();

        let mut sched = Schedule::default();
        sched.add_systems((sense_system, decide_system).chain());
        sched.run(&mut world);

        let goal = *world.get::<Goal>(animal).unwrap();
        let vel = world.get::<Velocity>(animal).unwrap().0;
        let food_center = Vec2::new(3.5 * 64.0, 3.5 * 64.0);
        assert!(matches!(goal, Goal::SeekFood(_)), "should seek food, got {goal:?}");
        // Velocity should point roughly toward the food.
        let to_food = (food_center - start).normalize();
        assert!(vel.normalize().dot(to_food) > 0.9, "not heading to food: {vel:?}");
    }

    #[test]
    fn animal_eats_and_restores_energy() {
        let food_chunk = ChunkCoord::new(2, 2);
        let mut world = World::new();
        world.insert_resource(grid_with_food(food_chunk, 500.0));
        world.insert_resource(PredatorSignal::default());

        // Standing on the food chunk, hungry.
        let center = Vec2::new(2.5 * 64.0, 2.5 * 64.0);
        let animal = world
            .spawn((
                StableId(0),
                Position(center),
                Velocity(Vec2::ZERO),
                Energy::with_fraction(100.0, 0.2),
                Hydration::full(100.0),
                phenotype(),
                Personality::from_genome(&Genome::uniform(0.5)),
                Perception::default(),
                Memory::default(),
                Drives::default(),
                Goal::default(),
                BrainDrive::default(),
                EntityRng::new(1, 0, 9),
                Alive,
            ))
            .id();

        let before = world.get::<Energy>(animal).unwrap().0.current();
        let biomass_before = world
            .resource::<ChunkGrid>()
            .get(food_chunk)
            .unwrap()
            .resources
            .vegetation_biomass;

        let mut sched = Schedule::default();
        sched.add_systems((sense_system, forage_system).chain());
        sched.run(&mut world);

        let after = world.get::<Energy>(animal).unwrap().0.current();
        let biomass_after = world
            .resource::<ChunkGrid>()
            .get(food_chunk)
            .unwrap()
            .resources
            .vegetation_biomass;
        assert!(after > before, "energy should rise: {before} -> {after}");
        assert!(biomass_after < biomass_before, "biomass should fall");
    }

    #[test]
    fn flees_a_nearby_threat() {
        let mut world = World::new();
        world.insert_resource(grid_with_food(ChunkCoord::new(0, 0), 0.0));
        let threat = Vec2::new(100.0, 100.0);
        world.insert_resource(PredatorSignal { threat: Some(threat) });

        let pos = Vec2::new(110.0, 100.0);
        let animal = world
            .spawn((
                StableId(0),
                Position(pos),
                Velocity(Vec2::ZERO),
                Energy::full(100.0),
                Hydration::full(100.0),
                phenotype(),
                Personality::from_genome(&Genome::uniform(0.5)),
                Perception::default(),
                Memory::default(),
                Drives::default(),
                Goal::default(),
                BrainDrive::default(),
                EntityRng::new(1, 0, 9),
                Alive,
            ))
            .id();

        let mut sched = Schedule::default();
        sched.add_systems((sense_system, decide_system).chain());
        sched.run(&mut world);

        let goal = *world.get::<Goal>(animal).unwrap();
        let vel = world.get::<Velocity>(animal).unwrap().0;
        assert!(matches!(goal, Goal::Flee(_)), "should flee, got {goal:?}");
        // Moving away from the threat means increasing x here.
        assert!(vel.x > 0.0, "should move away from threat: {vel:?}");
    }

    #[test]
    fn carnivore_attacks_nearby_prey_and_gains_energy() {
        use lifesim_genetics::GeneId;

        let mut world = World::new();
        // Predator: fully carnivorous, strong, hungry.
        let mut pg = Genome::uniform(0.5);
        pg.set(GeneId::Carnivory, 1.0);
        pg.set(GeneId::Strength, 1.0);
        let pred_phen = Phenotype::from_genome(&pg);
        let predator = world
            .spawn((
                StableId(0),
                Position(Vec2::new(50.0, 50.0)),
                Energy::with_fraction(pred_phen.max_energy, 0.3),
                pred_phen,
                Alive,
            ))
            .id();
        // Prey: herbivore, right next to the predator, well-fed.
        let mut hg = Genome::uniform(0.5);
        hg.set(GeneId::Carnivory, 0.0);
        let prey_phen = Phenotype::from_genome(&hg);
        let prey = world
            .spawn((
                StableId(1),
                Position(Vec2::new(51.0, 50.0)),
                Energy::with_fraction(prey_phen.max_energy, 1.0),
                prey_phen,
                Alive,
            ))
            .id();

        let prey_before = world.get::<Energy>(prey).unwrap().0.current();
        let pred_before = world.get::<Energy>(predator).unwrap().0.current();

        let mut sched = Schedule::default();
        sched.add_systems(predation_system);
        sched.run(&mut world);

        assert!(
            world.get::<Energy>(prey).unwrap().0.current() < prey_before,
            "prey should lose energy to the attack"
        );
        assert!(
            world.get::<Energy>(predator).unwrap().0.current() > pred_before,
            "predator should gain energy from the kill"
        );
    }

    #[test]
    fn predation_does_not_create_energy() {
        // Predation is an energy *transfer*, never a source: the predator gains
        // strictly less than the prey loses (the rest is lost to inefficiency).
        // With a well-fed prey (so its loss is the full damage, not clamped at
        // an empty reserve) this is a clean conservation check.
        use lifesim_genetics::GeneId;

        let mut world = World::new();
        let mut pg = Genome::uniform(0.5);
        pg.set(GeneId::Carnivory, 1.0);
        pg.set(GeneId::Strength, 1.0);
        let pred_phen = Phenotype::from_genome(&pg);
        let predator = world
            .spawn((
                StableId(0),
                Position(Vec2::new(50.0, 50.0)),
                Energy::with_fraction(pred_phen.max_energy, 0.3),
                pred_phen,
                Alive,
            ))
            .id();
        let mut hg = Genome::uniform(0.5);
        hg.set(GeneId::Carnivory, 0.0);
        let prey_phen = Phenotype::from_genome(&hg);
        let prey = world
            .spawn((
                StableId(1),
                Position(Vec2::new(51.0, 50.0)),
                Energy::with_fraction(prey_phen.max_energy, 1.0),
                prey_phen,
                Alive,
            ))
            .id();

        let prey_before = world.get::<Energy>(prey).unwrap().0.current();
        let pred_before = world.get::<Energy>(predator).unwrap().0.current();

        let mut sched = Schedule::default();
        sched.add_systems(predation_system);
        sched.run(&mut world);

        let prey_loss = prey_before - world.get::<Energy>(prey).unwrap().0.current();
        let pred_gain = world.get::<Energy>(predator).unwrap().0.current() - pred_before;
        assert!(pred_gain > 0.0, "predation should transfer some energy");
        assert!(
            pred_gain < prey_loss,
            "predation must not create energy: gained {pred_gain} > lost {prey_loss}"
        );
    }

    #[test]
    fn disease_spreads_to_susceptible_neighbours() {
        use lifesim_genetics::{GeneId, Genome};

        let mut world = World::new();
        let mut g = Genome::uniform(0.5);
        g.set(GeneId::DiseaseResistance, 0.0); // fully susceptible
        let phenotype = Phenotype::from_genome(&g);

        // Patient zero plus a tight cluster of healthy, susceptible neighbours.
        let patient0 = world
            .spawn((
                StableId(0),
                Position(Vec2::new(50.0, 50.0)),
                phenotype,
                Infection { severity: 0.3 },
                Energy::full(phenotype.max_energy),
                EntityRng::new(1, 0, 3),
                Alive,
            ))
            .id();
        let mut healthy = Vec::new();
        for i in 1..8u64 {
            let e = world
                .spawn((
                    StableId(i),
                    Position(Vec2::new(50.0 + i as f32 * 0.5, 50.0)),
                    phenotype,
                    Infection::HEALTHY,
                    Energy::full(phenotype.max_energy),
                    EntityRng::new(1, i, 3),
                    Alive,
                ))
                .id();
            healthy.push(e);
        }
        let patient0_energy_before = world.get::<Energy>(patient0).unwrap().0.current();

        let mut sched = Schedule::default();
        sched.add_systems(disease_system);
        for _ in 0..20 {
            sched.run(&mut world);
        }

        let infected = healthy
            .iter()
            .filter(|&&e| world.get::<Infection>(e).unwrap().is_infected())
            .count();
        assert!(infected > 0, "disease should spread to susceptible neighbours");
        assert!(
            world.get::<Energy>(patient0).unwrap().0.current() < patient0_energy_before,
            "being ill should cost energy"
        );
    }
}
