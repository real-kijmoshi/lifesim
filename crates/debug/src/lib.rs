//! Inspection and statistics tooling.
//!
//! Two Phase 6 facilities, both read-only observers of the world:
//!
//! 1. **Per-generation trait averages** — aggregate the living population into
//!    per-`(species, generation)` mean-gene rows suitable for CSV export, so a
//!    long run's evolutionary trajectory can be logged and plotted.
//! 2. **Lineage tracing** — walk the [`Parentage`] records (keyed by durable
//!    [`StableId`]) up an animal's family tree.
//!
//! Aggregation is deterministic: entries are summed in ascending `StableId`
//! order with compensated (Kahan) summation, so the reported means are
//! reproducible regardless of ECS iteration order.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

use bevy_ecs::prelude::{Query, ResMut, Resource, With, World};
use lifesim_biology::{Alive, Generation, Parentage};
use lifesim_common::StableId;
use lifesim_genetics::{GeneId, Genome, GENOME_LEN};
use lifesim_math::kahan_sum;
use lifesim_species::{Phylogeny, SpeciesId};

/// One living animal's identity + genome: the raw input to trait aggregation.
#[derive(Clone, Copy, Debug)]
pub struct TraitEntry {
    /// Durable id (aggregation summation order).
    pub stable_id: StableId,
    /// Which species cohort it belongs to.
    pub species: SpeciesId,
    /// How many generations from the founders.
    pub generation: Generation,
    /// Its genome (the traits being averaged).
    pub genome: Genome,
}

/// Mean gene values over one `(species, generation)` cohort of the living
/// population.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationTraitStats {
    /// The cohort's species.
    pub species: SpeciesId,
    /// The cohort's generation depth.
    pub generation: u32,
    /// Number of living animals in the cohort.
    pub count: usize,
    /// Mean of each gene across the cohort, indexed by [`GeneId::index`].
    pub gene_means: [f64; GENOME_LEN],
}

impl GenerationTraitStats {
    /// The cohort mean of a single gene.
    #[inline]
    pub fn mean(&self, gene: GeneId) -> f64 {
        self.gene_means[gene.index()]
    }
}

/// Aggregate trait entries into per-`(species, generation)` mean-trait rows.
///
/// Deterministic: within each cohort, entries are summed in ascending
/// `StableId` order with Kahan summation. Output rows are ordered by
/// `(species, generation)`.
pub fn sample_generation_traits(entries: &[TraitEntry]) -> Vec<GenerationTraitStats> {
    // Group entry indices by (species, generation); BTreeMap keeps output order
    // deterministic.
    let mut groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (i, e) in entries.iter().enumerate() {
        groups.entry((e.species.0, e.generation.0)).or_default().push(i);
    }

    let mut rows = Vec::with_capacity(groups.len());
    for ((species, generation), mut idxs) in groups {
        idxs.sort_by_key(|&i| entries[i].stable_id.0);
        let count = idxs.len();
        let inv = 1.0 / count as f64;
        let mut gene_means = [0.0f64; GENOME_LEN];
        for gene in GeneId::ALL {
            let sum = kahan_sum(idxs.iter().map(|&i| entries[i].genome.value(gene) as f64));
            gene_means[gene.index()] = sum * inv;
        }
        rows.push(GenerationTraitStats { species: SpeciesId(species), generation, count, gene_means });
    }
    rows
}

/// Collect trait entries for every living animal, sorted by `StableId`.
pub fn collect_trait_entries(world: &mut World) -> Vec<TraitEntry> {
    let mut entries = Vec::new();
    let mut q = world.query_filtered::<(&StableId, &SpeciesId, &Generation, &Genome), With<Alive>>();
    for (id, species, generation, genome) in q.iter(world) {
        entries.push(TraitEntry {
            stable_id: *id,
            species: *species,
            generation: *generation,
            genome: *genome,
        });
    }
    entries.sort_by_key(|e| e.stable_id.0);
    entries
}

/// The CSV header line matching [`trait_stats_csv`] rows: a caller-supplied
/// stamp, the cohort keys, its size, then one column per gene (named after its
/// [`GeneId`]).
pub fn trait_stats_csv_header() -> String {
    let mut s = String::from("stamp,species,generation,count");
    for gene in GeneId::ALL {
        let _ = write!(s, ",{gene:?}");
    }
    s
}

/// Format aggregated rows as CSV body lines (no header), one line per cohort,
/// each stamped with `stamp` (a tick, a sample index — the caller's choice).
pub fn trait_stats_csv(stamp: u64, rows: &[GenerationTraitStats]) -> String {
    let mut out = String::new();
    for r in rows {
        let _ = write!(out, "{stamp},{},{},{}", r.species.0, r.generation, r.count);
        for gene in GeneId::ALL {
            let _ = write!(out, ",{:.4}", r.gene_means[gene.index()]);
        }
        out.push('\n');
    }
    out
}

/// A growing CSV log of trait censuses — one batch of cohort rows per recorded
/// sample. Insert as a resource and schedule [`trait_census_system`] at whatever
/// cadence CSV rows are wanted.
#[derive(Resource, Default)]
pub struct TraitCsvLog {
    /// Number of censuses recorded so far; also the row stamp.
    pub samples: u64,
    /// Accumulated CSV body lines (no header).
    pub body: String,
}

impl TraitCsvLog {
    /// The complete CSV document: header line followed by every recorded row.
    pub fn document(&self) -> String {
        let mut s = trait_stats_csv_header();
        s.push('\n');
        s.push_str(&self.body);
        s
    }
}

/// System: append a per-`(species, generation)` trait census to [`TraitCsvLog`],
/// stamped with an incrementing sample index.
///
/// Self-contained — it needs no clock, so it can be scheduled by any app at any
/// cadence (e.g. once every N seconds) without the debug crate reaching up into
/// the simulation's scheduling.
pub fn trait_census_system(
    query: Query<(&StableId, &SpeciesId, &Generation, &Genome), With<Alive>>,
    mut log: ResMut<TraitCsvLog>,
) {
    let mut entries: Vec<TraitEntry> = query
        .iter()
        .map(|(id, species, generation, genome)| TraitEntry {
            stable_id: *id,
            species: *species,
            generation: *generation,
            genome: *genome,
        })
        .collect();
    entries.sort_by_key(|e| e.stable_id.0);
    let rows = sample_generation_traits(&entries);
    let stamp = log.samples;
    log.body.push_str(&trait_stats_csv(stamp, &rows));
    log.samples += 1;
}

/// Build the `StableId -> Parentage` map of every animal that carries parentage
/// (i.e. was born in-sim; founders have none).
pub fn parentage_map(world: &mut World) -> HashMap<StableId, Parentage> {
    let mut map = HashMap::new();
    let mut q = world.query::<(&StableId, &Parentage)>();
    for (id, p) in q.iter(world) {
        map.insert(*id, *p);
    }
    map
}

/// Trace an animal's ancestry through the `parentage` map, breadth-first up the
/// family tree, returning ancestors in visit order.
///
/// Each recorded ancestor is visited once (a defensive cycle guard, though a
/// well-formed tree has none). Branches terminate at founders, which carry no
/// parentage and so are absent from the map.
pub fn ancestors(start: StableId, parentage: &HashMap<StableId, Parentage>) -> Vec<StableId> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut queue = VecDeque::new();
    if let Some(p) = parentage.get(&start) {
        queue.push_back(p.mother);
        queue.push_back(p.father);
    }
    while let Some(id) = queue.pop_front() {
        if !seen.insert(id.0) {
            continue;
        }
        out.push(id);
        if let Some(p) = parentage.get(&id) {
            queue.push_back(p.mother);
            queue.push_back(p.father);
        }
    }
    out
}

// --- Phylogeny export -------------------------------------------------------

/// Format an emergent-species [`Phylogeny`] as a Newick tree string.
///
/// Each clade becomes a node labelled `C{id}`; a clade's children are the
/// clades that split off it. Newick expects a single root, so a forest (more
/// than one founding clade) is wrapped under one implicit root node. The result
/// pastes straight into any tree viewer (FigTree, ETE, `ape::read.tree`) to see
/// the shape of who descended from whom.
pub fn phylogeny_newick(phylogeny: &Phylogeny) -> String {
    // Child lists keyed by parent id; BTreeMap/Vec keep the output deterministic
    // (clades are already in ascending-id order).
    let mut children: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut roots: Vec<u32> = Vec::new();
    for record in phylogeny.clades() {
        match record.parent {
            Some(parent) => children.entry(parent.0).or_default().push(record.id.0),
            None => roots.push(record.id.0),
        }
    }

    fn write_subtree(id: u32, children: &BTreeMap<u32, Vec<u32>>, out: &mut String) {
        if let Some(kids) = children.get(&id) {
            if !kids.is_empty() {
                out.push('(');
                for (i, &kid) in kids.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_subtree(kid, children, out);
                }
                out.push(')');
            }
        }
        let _ = write!(out, "C{id}");
    }

    let mut out = String::new();
    match roots.as_slice() {
        [] => {} // empty phylogeny -> just the terminator below
        [single] => write_subtree(*single, &children, &mut out),
        many => {
            out.push('(');
            for (i, &root) in many.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_subtree(root, &children, &mut out);
            }
            out.push(')');
        }
    }
    out.push(';');
    out
}

/// The CSV header matching [`clade_census_csv`] rows.
pub fn clade_census_csv_header() -> &'static str {
    "clade,parent,origin_species,founded_tick,extinct_tick,members"
}

/// Format every clade in a [`Phylogeny`] as CSV rows (no header), one per line,
/// in ascending-id order. `parent` and `extinct_tick` are empty for roots and
/// still-extant clades respectively.
pub fn clade_census_csv(phylogeny: &Phylogeny) -> String {
    let mut out = String::new();
    for record in phylogeny.clades() {
        let _ = write!(out, "{},", record.id.0);
        if let Some(p) = record.parent {
            let _ = write!(out, "{}", p.0);
        }
        let _ = write!(out, ",{},{},", record.origin_species.0, record.founded_tick);
        if let Some(t) = record.extinct_tick {
            let _ = write!(out, "{t}");
        }
        let _ = writeln!(out, ",{}", record.members);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use lifesim_common::SimTick;

    fn entry(id: u64, species: u32, generation: u32, gene: GeneId, value: f32) -> TraitEntry {
        let mut genome = Genome::uniform(0.5);
        genome.set(gene, value);
        TraitEntry {
            stable_id: StableId(id),
            species: SpeciesId(species),
            generation: Generation(generation),
            genome,
        }
    }

    #[test]
    fn groups_by_species_and_generation_and_averages() {
        // Two species-0 gen-1 animals with carnivory 0.2 and 0.4 -> mean 0.3;
        // one species-1 gen-2 animal with carnivory 1.0.
        let entries = vec![
            entry(0, 0, 1, GeneId::Carnivory, 0.2),
            entry(1, 0, 1, GeneId::Carnivory, 0.4),
            entry(2, 1, 2, GeneId::Carnivory, 1.0),
        ];
        let rows = sample_generation_traits(&entries);
        assert_eq!(rows.len(), 2);
        // Ordered by (species, generation): (0,1) then (1,2).
        assert_eq!((rows[0].species.0, rows[0].generation, rows[0].count), (0, 1, 2));
        assert!((rows[0].mean(GeneId::Carnivory) - 0.3).abs() < 1e-6);
        assert_eq!((rows[1].species.0, rows[1].generation, rows[1].count), (1, 2, 1));
        assert!((rows[1].mean(GeneId::Carnivory) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn csv_header_and_rows_have_matching_column_counts() {
        let header = trait_stats_csv_header();
        let cols = header.split(',').count();
        // stamp, species, generation, count + one per gene.
        assert_eq!(cols, 4 + GENOME_LEN);

        let entries = vec![entry(0, 0, 0, GeneId::MaxSpeed, 0.7)];
        let rows = sample_generation_traits(&entries);
        let csv = trait_stats_csv(42, &rows);
        let line = csv.lines().next().unwrap();
        assert_eq!(line.split(',').count(), cols);
        assert!(line.starts_with("42,0,0,1,"));
    }

    #[test]
    fn newick_renders_the_clade_tree() {
        use lifesim_species::{Phylogeny, SpeciesId};
        let mut p = Phylogeny::new();
        let c0 = p.found_root(SpeciesId(0), Genome::uniform(0.5), 0);
        let c1 = p.derive(c0, Genome::uniform(0.6), 10);
        let _c2 = p.derive(c0, Genome::uniform(0.7), 20); // C2: child of C0
        let _c3 = p.derive(c1, Genome::uniform(0.8), 30); // C3: child of C1
        // C0 -> {C1 -> {C3}, C2}
        assert_eq!(phylogeny_newick(&p), "((C3)C1,C2)C0;");

        // A forest (two roots) is wrapped under one implicit root.
        let mut forest = Phylogeny::new();
        forest.found_root(SpeciesId(0), Genome::uniform(0.2), 0);
        forest.found_root(SpeciesId(1), Genome::uniform(0.8), 0);
        assert_eq!(phylogeny_newick(&forest), "(C0,C1);");

        // Empty phylogeny is just the terminator.
        assert_eq!(phylogeny_newick(&Phylogeny::new()), ";");
    }

    #[test]
    fn clade_census_csv_has_a_row_per_clade() {
        use lifesim_species::{Phylogeny, SpeciesId};
        let mut p = Phylogeny::new();
        let c0 = p.found_root(SpeciesId(0), Genome::uniform(0.5), 0);
        let c1 = p.derive(c0, Genome::uniform(0.9), 40);
        p.mark_extinct(c1, 99);

        let cols = clade_census_csv_header().split(',').count();
        let csv = clade_census_csv(&p);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 2);
        // Root: no parent, origin 0, founded 0, still extant (empty), 0 members.
        assert_eq!(lines[0], "0,,0,0,,0");
        // Child of 0, founded 40, extinct at 99.
        assert_eq!(lines[1], "1,0,0,40,99,0");
        for line in lines {
            assert_eq!(line.split(',').count(), cols, "row/header column mismatch");
        }
    }

    #[test]
    fn ancestors_walks_up_the_tree() {
        // grandparents 0,1 -> parent 10 (mother 0, father 1); parent 11 is a
        // founder (no record). child 100 has parents 10 and 11.
        let mut map = HashMap::new();
        map.insert(
            StableId(10),
            Parentage { mother: StableId(0), father: StableId(1), birth_tick: SimTick(5) },
        );
        map.insert(
            StableId(100),
            Parentage { mother: StableId(10), father: StableId(11), birth_tick: SimTick(50) },
        );

        let anc = ancestors(StableId(100), &map);
        // 10 and 11 first (parents), then 10's parents 0 and 1. 11 is a founder,
        // so it terminates.
        assert_eq!(anc, vec![StableId(10), StableId(11), StableId(0), StableId(1)]);

        // A founder has no ancestors recorded.
        assert!(ancestors(StableId(11), &map).is_empty());
    }
}
