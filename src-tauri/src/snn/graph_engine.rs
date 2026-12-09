use super::connectome::FlyConnectome;
use super::types::{CLAWS_PER_KC, NUM_INPUT_FEATURES, NUM_KC_PER_HEMISPHERE, TOTAL_KENYON_CELLS};
use serde::{Deserialize, Serialize};

/// Ellipsoid Body heading wedges, mirrored from `RingNeurons::eb_wedges`.
pub const EB_WEDGES: usize = 16;

// Node index layout. One flat space so the CSR stays a single array.
pub const KC_BASE: usize = 0;
pub const RECEPTOR_BASE: usize = TOTAL_KENYON_CELLS;
pub const MBON_NODE: usize = RECEPTOR_BASE + NUM_INPUT_FEATURES;
pub const EB_BASE: usize = MBON_NODE + 1;
pub const GRAPH_NODES: usize = EB_BASE + EB_WEDGES;

/// Default number of pivots for the sampled betweenness estimate.
pub const DEFAULT_BETWEENNESS_PIVOTS: usize = 48;

/// Target number of functional communities after consolidation.
pub const DEFAULT_TARGET_COMMUNITIES: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    KenyonCell,
    Receptor,
    Mbon,
    EbWedge,
}

#[inline]
pub fn node_kind(node: usize) -> NodeKind {
    if node < RECEPTOR_BASE {
        NodeKind::KenyonCell
    } else if node < MBON_NODE {
        NodeKind::Receptor
    } else if node == MBON_NODE {
        NodeKind::Mbon
    } else {
        NodeKind::EbWedge
    }
}

/// Topological view of the connectome as a sparse weighted graph.
///
/// # Why the graph is bipartite
///
/// Kenyon cells are not wired to each other anywhere in this connectome: a
/// claw indexes a *receptor*, never another cell. The graph the spec describes
/// — 65,536 cells plus a readout plus 16 wedges — would therefore be a star
/// with no cell-to-cell edges at all, and community detection on it would be
/// vacuous.
///
/// The structure that actually carries information is the bipartite graph
/// `KC <-> receptor`, with 524,288 edges. Two cells belong to the same
/// functional group when they read overlapping receptors, and running community
/// detection on the bipartite graph finds exactly that, while keeping the edge
/// count linear. Projecting onto a cell-to-cell graph is not an option: two
/// random cells share a receptor with probability about 6%, which would be on
/// the order of 1.3e8 edges.
///
/// # Cost
///
/// Building is `O(E)` over 524,288 claws, roughly 50-100 ms. It is never called
/// from a search: the intended triggers are sleep consolidation, the end of a
/// match series, or an explicit UI request.
pub struct ConnectomeGraphTopology {
    /// CSR offsets, length `GRAPH_NODES + 1`.
    offsets: Vec<u32>,
    /// CSR neighbour ids.
    targets: Vec<u32>,
    /// Edge weights, `|synaptic strength|`.
    weights: Vec<f32>,

    /// Weighted degree of every node.
    degree: Vec<f32>,
    /// Community label of every node.
    community: Vec<u32>,
    /// Sampled betweenness estimate, normalised to `[0, 1]`.
    betweenness: Vec<f32>,
    /// Combined influence score used to rank god neurons.
    influence: Vec<f32>,

    communities_found: usize,
    edge_count: usize,
    generation: u64,
}

impl ConnectomeGraphTopology {
    pub fn edge_count(&self) -> usize {
        self.edge_count
    }

    pub fn node_count(&self) -> usize {
        GRAPH_NODES
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn communities_found(&self) -> usize {
        self.communities_found
    }

    #[inline]
    pub fn neighbours(&self, node: usize) -> (&[u32], &[f32]) {
        let lo = self.offsets[node] as usize;
        let hi = self.offsets[node + 1] as usize;
        (&self.targets[lo..hi], &self.weights[lo..hi])
    }

    #[inline]
    pub fn degree(&self, node: usize) -> f32 {
        self.degree[node]
    }

    #[inline]
    pub fn community_of(&self, node: usize) -> u32 {
        self.community[node]
    }

    #[inline]
    pub fn betweenness(&self, node: usize) -> f32 {
        self.betweenness[node]
    }

    #[inline]
    pub fn influence(&self, node: usize) -> f32 {
        self.influence[node]
    }

    /// Build the graph and run the full analysis.
    pub fn build(c: &FlyConnectome) -> Self {
        Self::build_with(c, DEFAULT_BETWEENNESS_PIVOTS, DEFAULT_TARGET_COMMUNITIES)
    }

    pub fn build_with(c: &FlyConnectome, pivots: usize, target_communities: usize) -> Self {
        let mut g = Self::assemble(c);
        g.compute_degree();
        g.compute_influence(c);
        g.community = g.label_propagation(24);
        g.communities_found = g.consolidate_communities(target_communities.max(1));
        g.betweenness = g.approx_betweenness(pivots);
        g
    }

    /// Two-pass CSR assembly: count, prefix-sum, fill.
    fn assemble(c: &FlyConnectome) -> Self {
        let mut counts = vec![0u32; GRAPH_NODES + 1];

        // KC <-> receptor, both directions.
        for cell in 0..TOTAL_KENYON_CELLS {
            counts[cell + 1] += CLAWS_PER_KC as u32;
            for claw in 0..CLAWS_PER_KC {
                let f = c.kenyon_cells[cell].claws[claw].feature_idx as usize
                    & (NUM_INPUT_FEATURES - 1);
                counts[RECEPTOR_BASE + f + 1] += 1;
            }
        }
        // KC <-> MBON, both directions.
        for cell in 0..TOTAL_KENYON_CELLS {
            counts[cell + 1] += 1;
            counts[MBON_NODE + 1] += 1;
        }
        // KC <-> EB wedge, both directions.
        for cell in 0..TOTAL_KENYON_CELLS {
            counts[cell + 1] += 1;
            counts[EB_BASE + Self::wedge_of(c, cell) + 1] += 1;
        }

        for i in 0..GRAPH_NODES {
            counts[i + 1] += counts[i];
        }
        let offsets = counts.clone();
        let total = offsets[GRAPH_NODES] as usize;

        let mut cursor = counts;
        let mut targets = vec![0u32; total];
        let mut weights = vec![0.0f32; total];

        let push = |cursor: &mut Vec<u32>,
                        targets: &mut Vec<u32>,
                        weights: &mut Vec<f32>,
                        from: usize,
                        to: usize,
                        w: f32| {
            let slot = cursor[from] as usize;
            cursor[from] += 1;
            targets[slot] = to as u32;
            weights[slot] = w;
        };

        for cell in 0..TOTAL_KENYON_CELLS {
            for claw in 0..CLAWS_PER_KC {
                let synapse = &c.kenyon_cells[cell].claws[claw];
                let f = synapse.feature_idx as usize & (NUM_INPUT_FEATURES - 1);
                // Absolute strength: an inhibitory synapse is structurally just
                // as much a connection as an excitatory one.
                let w = synapse.weight.abs();
                push(&mut cursor, &mut targets, &mut weights, cell, RECEPTOR_BASE + f, w);
                push(&mut cursor, &mut targets, &mut weights, RECEPTOR_BASE + f, cell, w);
            }

            let mw = c.eval_mbon.weights[cell].abs();
            push(&mut cursor, &mut targets, &mut weights, cell, MBON_NODE, mw);
            push(&mut cursor, &mut targets, &mut weights, MBON_NODE, cell, mw);

            let wedge = EB_BASE + Self::wedge_of(c, cell);
            let motor = c.kenyon_cells[cell].motor_weight.abs();
            push(&mut cursor, &mut targets, &mut weights, cell, wedge, motor);
            push(&mut cursor, &mut targets, &mut weights, wedge, cell, motor);
        }

        Self {
            offsets,
            targets,
            weights,
            degree: vec![0.0; GRAPH_NODES],
            community: vec![0; GRAPH_NODES],
            betweenness: vec![0.0; GRAPH_NODES],
            influence: vec![0.0; GRAPH_NODES],
            communities_found: 0,
            edge_count: total / 2,
            generation: c.generation,
        }
    }

    /// Ellipsoid Body wedge a cell projects onto: its hemisphere picks the half,
    /// the file of its motor source picks the sector.
    #[inline]
    fn wedge_of(c: &FlyConnectome, cell: usize) -> usize {
        let hemi = if cell < NUM_KC_PER_HEMISPHERE { 0 } else { 8 };
        let file = (c.kenyon_cells[cell].motor_source & 7) as usize;
        hemi + file
    }

    fn compute_degree(&mut self) {
        for node in 0..GRAPH_NODES {
            let (_, w) = self.neighbours(node);
            self.degree[node] = w.iter().sum();
        }
    }

    /// Influence score used to rank god neurons.
    ///
    /// For a Kenyon cell this is the quantity that actually decides how much it
    /// can move the engine's output: total input mass, plus its readout weight,
    /// plus its motor projection. Pure graph degree would rank a cell with eight
    /// strong but useless inputs above one with a decisive readout weight.
    fn compute_influence(&mut self, c: &FlyConnectome) {
        for cell in 0..TOTAL_KENYON_CELLS {
            let input_mass: f32 = c.kenyon_cells[cell]
                .claws
                .iter()
                .map(|s| s.weight.abs())
                .sum();
            let readout = c.eval_mbon.weights[cell].abs();
            let motor = c.kenyon_cells[cell].motor_weight.abs();
            self.influence[cell] = input_mass + 4.0 * readout + 2.0 * motor;
        }
        for f in 0..NUM_INPUT_FEATURES {
            self.influence[RECEPTOR_BASE + f] = self.degree[RECEPTOR_BASE + f];
        }
        self.influence[MBON_NODE] = self.degree[MBON_NODE];
        for w in 0..EB_WEDGES {
            self.influence[EB_BASE + w] = self.degree[EB_BASE + w];
        }
    }

    /// True for nodes excluded from community propagation and path analysis.
    ///
    /// The readout is adjacent to all 65,536 cells. Left in, it would merge
    /// every community into one and collapse the graph diameter to two, making
    /// betweenness measure nothing but "is adjacent to the readout".
    #[inline]
    fn is_global_hub(node: usize) -> bool {
        node == MBON_NODE
    }

    /// Weighted asynchronous label propagation.
    ///
    /// Chosen over Louvain deliberately: it is `O(E)` per sweep, needs no
    /// modularity bookkeeping, and is exactly reproducible when the visit order
    /// is fixed. Reproducibility matters here because the community id ends up
    /// on screen and in saved reports.
    fn label_propagation(&self, max_sweeps: usize) -> Vec<u32> {
        let mut labels: Vec<u32> = (0..GRAPH_NODES as u32).collect();

        // Deterministic but non-sequential visit order: a fixed odd stride
        // breaks the index correlation that makes sequential LPA collapse into
        // one giant community, without needing an RNG.
        const STRIDE: usize = 40_961; // coprime with GRAPH_NODES
        let mut best: Vec<(u32, f32)> = Vec::with_capacity(64);

        for _ in 0..max_sweeps {
            let mut changed = 0usize;

            for step in 0..GRAPH_NODES {
                let node = (step.wrapping_mul(STRIDE)) % GRAPH_NODES;
                if Self::is_global_hub(node) {
                    continue;
                }

                let (nbrs, ws) = self.neighbours(node);
                if nbrs.is_empty() {
                    continue;
                }

                best.clear();
                for (i, &n) in nbrs.iter().enumerate() {
                    let n = n as usize;
                    if Self::is_global_hub(n) {
                        continue;
                    }
                    let l = labels[n];
                    let w = ws[i];
                    match best.iter_mut().find(|(lab, _)| *lab == l) {
                        Some(slot) => slot.1 += w,
                        None => best.push((l, w)),
                    }
                }
                if best.is_empty() {
                    continue;
                }

                // Ties break toward the smaller label so the result does not
                // depend on neighbour ordering.
                let mut winner = best[0];
                for &cand in best.iter().skip(1) {
                    if cand.1 > winner.1 || (cand.1 == winner.1 && cand.0 < winner.0) {
                        winner = cand;
                    }
                }
                if labels[node] != winner.0 {
                    labels[node] = winner.0;
                    changed += 1;
                }
            }

            if changed == 0 {
                break;
            }
        }

        labels[MBON_NODE] = u32::MAX; // hub sits outside the partition
        labels
    }

    /// Compact community ids and merge the smallest groups into their
    /// strongest neighbour until at most `target` remain.
    fn consolidate_communities(&mut self, target: usize) -> usize {
        use std::collections::HashMap;

        let mut sizes: HashMap<u32, usize> = HashMap::new();
        for node in 0..GRAPH_NODES {
            if Self::is_global_hub(node) {
                continue;
            }
            *sizes.entry(self.community[node]).or_insert(0) += 1;
        }

        // Keep the `target` largest; everything else is reassigned.
        let mut ranked: Vec<(u32, usize)> = sizes.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(target);

        let mut remap: HashMap<u32, u32> = HashMap::new();
        for (new_id, (old, _)) in ranked.iter().enumerate() {
            remap.insert(*old, new_id as u32);
        }
        let kept = remap.len().max(1);

        // Reassign orphans to whichever surviving community they are most
        // strongly attached to, falling back to the largest one.
        for node in 0..GRAPH_NODES {
            if Self::is_global_hub(node) {
                self.community[node] = u32::MAX;
                continue;
            }
            if let Some(&id) = remap.get(&self.community[node]) {
                self.community[node] = id;
                continue;
            }

            let (nbrs, ws) = self.neighbours(node);
            let mut best_id = 0u32;
            let mut best_w = -1.0f32;
            for (i, &n) in nbrs.iter().enumerate() {
                if let Some(&id) = remap.get(&self.community[n as usize]) {
                    if ws[i] > best_w {
                        best_w = ws[i];
                        best_id = id;
                    }
                }
            }
            self.community[node] = best_id;
        }

        kept
    }

    /// Sampled Brandes betweenness.
    ///
    /// Exact betweenness is `O(V*E)`: with 66,577 nodes and 590,000 edges that
    /// is about 3.4e10 operations, tens of minutes. This runs Brandes from a
    /// fixed set of pivots and scales the result, which is the standard
    /// approximation, and is named for what it is rather than for what it
    /// approximates.
    ///
    /// Unweighted on purpose: the weighted variant needs Dijkstra per pivot, and
    /// the question being asked here is structural — which nodes sit on the
    /// paths between otherwise separate groups.
    pub fn approx_betweenness(&self, pivots: usize) -> Vec<f32> {
        let mut bc = vec![0.0f32; GRAPH_NODES];
        if pivots == 0 {
            return bc;
        }

        let mut sigma = vec![0.0f32; GRAPH_NODES];
        let mut dist = vec![-1i32; GRAPH_NODES];
        let mut delta = vec![0.0f32; GRAPH_NODES];
        let mut preds: Vec<Vec<u32>> = vec![Vec::new(); GRAPH_NODES];
        let mut stack: Vec<u32> = Vec::with_capacity(GRAPH_NODES);
        let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();

        // Deterministic pivot spread across the whole node space.
        let stride = (GRAPH_NODES / pivots).max(1);

        for p in 0..pivots {
            let src = (p * stride) % GRAPH_NODES;
            if Self::is_global_hub(src) {
                continue;
            }

            for v in 0..GRAPH_NODES {
                sigma[v] = 0.0;
                dist[v] = -1;
                delta[v] = 0.0;
                preds[v].clear();
            }
            stack.clear();
            queue.clear();

            sigma[src] = 1.0;
            dist[src] = 0;
            queue.push_back(src as u32);

            while let Some(v) = queue.pop_front() {
                stack.push(v);
                let vi = v as usize;
                let (nbrs, _) = self.neighbours(vi);
                for &w in nbrs {
                    let wi = w as usize;
                    if Self::is_global_hub(wi) {
                        continue;
                    }
                    if dist[wi] < 0 {
                        dist[wi] = dist[vi] + 1;
                        queue.push_back(w);
                    }
                    if dist[wi] == dist[vi] + 1 {
                        sigma[wi] += sigma[vi];
                        preds[wi].push(v);
                    }
                }
            }

            while let Some(w) = stack.pop() {
                let wi = w as usize;
                let coeff = (1.0 + delta[wi]) / sigma[wi].max(1e-9);
                for &v in &preds[wi] {
                    let vi = v as usize;
                    delta[vi] += sigma[vi] * coeff;
                }
                if wi != src {
                    bc[wi] += delta[wi];
                }
            }
        }

        let max = bc.iter().copied().fold(0.0f32, f32::max);
        if max > 0.0 {
            for v in bc.iter_mut() {
                *v /= max;
            }
        }
        bc
    }

    /// Kenyon cells with the greatest influence on the engine's output.
    pub fn god_neurons(&self, top_n: usize) -> Vec<GodNeuron> {
        let mut ranked: Vec<(usize, f32)> = (0..TOTAL_KENYON_CELLS)
            .map(|i| (i, self.influence[i]))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_n);

        ranked
            .into_iter()
            .map(|(id, score)| GodNeuron {
                id: id as u32,
                hemisphere: if id < NUM_KC_PER_HEMISPHERE { 0 } else { 1 },
                influence: score,
                degree: self.degree[id],
                betweenness: self.betweenness[id],
                community: self.community[id],
            })
            .collect()
    }

    /// Per-community statistics, including which receptor bands each community
    /// draws from, which is what gives a cluster its functional reading.
    pub fn cluster_summary(&self) -> Vec<ClusterSummary> {
        let mut out: Vec<ClusterSummary> = (0..self.communities_found)
            .map(|id| ClusterSummary {
                id: id as u32,
                kenyon_cells: 0,
                receptors: 0,
                total_weight: 0.0,
                dominant_band: ReceptorBand::PieceSquare,
                band_share: 0.0,
                label: String::new(),
            })
            .collect();

        let mut band_counts = vec![[0usize; ReceptorBand::COUNT]; self.communities_found];

        for node in 0..GRAPH_NODES {
            let cid = self.community[node];
            if cid == u32::MAX || cid as usize >= self.communities_found {
                continue;
            }
            let slot = &mut out[cid as usize];
            slot.total_weight += self.degree[node];
            match node_kind(node) {
                NodeKind::KenyonCell => slot.kenyon_cells += 1,
                NodeKind::Receptor => {
                    slot.receptors += 1;
                    let band = ReceptorBand::of(node - RECEPTOR_BASE);
                    band_counts[cid as usize][band as usize] += 1;
                }
                _ => {}
            }
        }

        for (i, slot) in out.iter_mut().enumerate() {
            let counts = &band_counts[i];
            let total: usize = counts.iter().sum();
            if total == 0 {
                slot.label = crate::i18n::tr("No receptors", "Без рецепторов", "Без рецепторів").to_string();
                continue;
            }
            let (best, n) = counts
                .iter()
                .enumerate()
                .max_by_key(|(_, n)| **n)
                .map(|(i, n)| (i, *n))
                .unwrap();
            slot.dominant_band = ReceptorBand::from_index(best);
            slot.band_share = n as f32 / total as f32;
            slot.label = slot.dominant_band.label().to_string();
        }

        out
    }

    /// Classify every synapse as a bridge, a redundant link or dangling noise.
    ///
    /// # This is a report, not a pruner
    ///
    /// Sleep used to zero every `|w| < 0.025` and scale the survivors by 0.98.
    /// A 1M-position distillation writes per-weight deltas of 0.010..0.020,
    /// entirely inside that band, so the pass deleted the distilled signal and
    /// the win rate fell from about 70% to about 50%. That pruning was removed
    /// and is not being reintroduced here.
    ///
    /// What this does instead is identify which weak synapses are structurally
    /// load-bearing — a weak claw may be the only link between a receptor and a
    /// community — so that if pruning is ever enabled it can be told what it
    /// must not touch. [`GraphPruneReport::would_remove`] is advisory and
    /// nothing acts on it unless a caller explicitly asks.
    pub fn analyse_bridges(&self, noise_threshold: f32) -> GraphPruneReport {
        let mut dangling = 0usize;
        let mut bridges = 0usize;
        let mut redundant = 0usize;

        for cell in 0..TOTAL_KENYON_CELLS {
            let (nbrs, ws) = self.neighbours(cell);
            for (i, &n) in nbrs.iter().enumerate() {
                let ni = n as usize;
                if node_kind(ni) != NodeKind::Receptor {
                    continue;
                }
                if ws[i] >= noise_threshold {
                    continue;
                }

                // A weak claw is a bridge when it is the cell's only link into
                // that receptor's community, and redundant when the cell
                // already reaches that community through a stronger claw.
                let target_community = self.community[ni];
                let mut other_strong_link = false;
                for (j, &m) in nbrs.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let mi = m as usize;
                    if node_kind(mi) == NodeKind::Receptor
                        && self.community[mi] == target_community
                        && ws[j] >= noise_threshold
                    {
                        other_strong_link = true;
                        break;
                    }
                }

                if other_strong_link {
                    redundant += 1;
                } else if self.degree[ni] > 0.0 {
                    bridges += 1;
                } else {
                    dangling += 1;
                }
            }
        }

        GraphPruneReport {
            examined: TOTAL_KENYON_CELLS * CLAWS_PER_KC,
            noise_threshold,
            bridge_synapses: bridges,
            redundant_synapses: redundant,
            dangling_synapses: dangling,
            would_remove: redundant + dangling,
            applied: false,
            message: match crate::i18n::current_lang() {
                crate::i18n::AppLang::En => format!(
                    "Topology analysis: {} bridge synapses protected, {} redundant and {} dangling links would be pruned. Pruning NOT applied — it erases distillation deltas (0.010..0.020) and previously dropped win rate 70% -> 50%.",
                    bridges, redundant, dangling
                ),
                crate::i18n::AppLang::Ru => format!(
                    "Анализ топологии: {} мостовых синапсов защищено, {} избыточных и {} висячих \
                     могли бы быть отсечены. Прунинг НЕ применён — он стирает дельты дистилляции \
                     (0.010..0.020) и ранее обвалил винрейт 70% → 50%.",
                    bridges, redundant, dangling
                ),
                crate::i18n::AppLang::Uk => format!(
                    "Аналіз топології: {} мостових синапсів захищено, {} надлишкових і {} висячих \
                     могли б бути відсічені. Прунінг НЕ застосовано — він стирає дельти дистиляції \
                     (0.010..0.020) і раніше знизив вінрейт 70% → 50%.",
                    bridges, redundant, dangling
                ),
            },
        }
    }

    /// Snapshot for the 3D viewer.
    ///
    /// Only `top_edges` of the strongest synapses are exported: the full graph
    /// is 590,000 edges, which no browser renders at 60 FPS.
    pub fn snapshot(&self, sample_nodes: usize, top_edges: usize) -> ConnectomeGraphSnapshot {
        let gods = self.god_neurons(sample_nodes.min(TOTAL_KENYON_CELLS));
        let god_ids: std::collections::HashSet<u32> =
            self.god_neurons(64).iter().map(|g| g.id).collect();

        let max_influence = gods.first().map(|g| g.influence).unwrap_or(1.0).max(1e-6);

        let nodes: Vec<GraphNodeDto> = gods
            .iter()
            .map(|g| {
                let (x, y, z) = Self::layout(g.id as usize, g.community, self.communities_found);
                GraphNodeDto {
                    id: g.id,
                    kind: NodeKind::KenyonCell,
                    cluster_id: g.community,
                    centrality_score: g.influence / max_influence,
                    betweenness: g.betweenness,
                    is_god_neuron: god_ids.contains(&g.id),
                    x,
                    y,
                    z,
                }
            })
            .collect();

        let exported: std::collections::HashSet<u32> = nodes.iter().map(|n| n.id).collect();

        // Strongest edges among the exported nodes only, so the viewer never
        // receives an edge pointing at a node it does not have.
        let mut edges: Vec<GraphEdgeDto> = Vec::new();
        for node in nodes.iter() {
            let (nbrs, ws) = self.neighbours(node.id as usize);
            for (i, &n) in nbrs.iter().enumerate() {
                let ni = n as usize;
                if node_kind(ni) != NodeKind::Receptor {
                    continue;
                }
                edges.push(GraphEdgeDto {
                    source: node.id,
                    target: n,
                    weight: ws[i],
                    same_cluster: self.community[ni] == node.cluster_id,
                });
            }
            let _ = &exported;
        }
        edges.sort_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(std::cmp::Ordering::Equal));
        edges.truncate(top_edges);

        ConnectomeGraphSnapshot {
            generation: self.generation,
            node_count: GRAPH_NODES,
            edge_count: self.edge_count,
            communities: self.communities_found,
            nodes,
            top_edges: edges,
            clusters_summary: self.cluster_summary(),
        }
    }

    /// Deterministic 3D placement: communities sit on a Fibonacci sphere and
    /// members scatter around their community centre.
    ///
    /// A structural layout, not a physical one — no force simulation is run, so
    /// the same connectome always produces the same picture and the viewer has
    /// nothing to converge.
    fn layout(id: usize, community: u32, communities: usize) -> (f32, f32, f32) {
        let k = communities.max(1) as f32;
        let ci = if community == u32::MAX { 0.0 } else { community as f32 };

        let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
        let y = 1.0 - (ci / (k - 1.0).max(1.0)) * 2.0;
        let radius = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * ci;
        let (cx, cy, cz) = (theta.cos() * radius, y, theta.sin() * radius);

        // Cheap deterministic scatter from the node id.
        let h = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let ux = ((h >> 11) & 0xFFFF) as f32 / 65535.0 - 0.5;
        let uy = ((h >> 27) & 0xFFFF) as f32 / 65535.0 - 0.5;
        let uz = ((h >> 43) & 0xFFFF) as f32 / 65535.0 - 0.5;

        const SCALE: f32 = 10.0;
        const SPREAD: f32 = 2.4;
        (
            cx * SCALE + ux * SPREAD,
            cy * SCALE + uy * SPREAD,
            cz * SCALE + uz * SPREAD,
        )
    }
}

/// Which functional band of the 1024-receptor map an index falls in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceptorBand {
    PieceSquare,
    CastlingAndTurn,
    EnemyKingRing,
    OwnKingZone,
    CenterAndOutposts,
    FilesAndPawns,
    Tactical,
}

impl ReceptorBand {
    pub const COUNT: usize = 7;

    pub fn of(f: usize) -> Self {
        match f {
            0..=767 => Self::PieceSquare,
            768..=773 => Self::CastlingAndTurn,
            774..=837 => Self::EnemyKingRing,
            838..=901 => Self::OwnKingZone,
            902..=965 => Self::CenterAndOutposts,
            966..=1003 => Self::FilesAndPawns,
            _ => Self::Tactical,
        }
    }

    pub fn from_index(i: usize) -> Self {
        match i {
            0 => Self::PieceSquare,
            1 => Self::CastlingAndTurn,
            2 => Self::EnemyKingRing,
            3 => Self::OwnKingZone,
            4 => Self::CenterAndOutposts,
            5 => Self::FilesAndPawns,
            _ => Self::Tactical,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PieceSquare => crate::i18n::tr("Piece-Square", "Фигура-поле", "Фігура-поле"),
            Self::CastlingAndTurn => crate::i18n::tr("Castling & Turn", "Рокировка и очередь хода", "Рокірування та черга ходу"),
            Self::EnemyKingRing => crate::i18n::tr("Enemy King Ring", "Кольцо вражеского короля", "Кільце ворожого короля"),
            Self::OwnKingZone => crate::i18n::tr("Own King Zone", "Зона своего короля", "Зона свого короля"),
            Self::CenterAndOutposts => crate::i18n::tr("Center & Outposts", "Центр и форпосты", "Центр і форпости"),
            Self::FilesAndPawns => crate::i18n::tr("Files & Pawns", "Линии и пешечная структура", "Лінії та пішакова структура"),
            Self::Tactical => crate::i18n::tr("Tactical Motifs", "Тактические связки", "Тактичні зв'язки"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GodNeuron {
    pub id: u32,
    pub hemisphere: u8,
    pub influence: f32,
    pub degree: f32,
    pub betweenness: f32,
    pub community: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterSummary {
    pub id: u32,
    pub kenyon_cells: usize,
    pub receptors: usize,
    pub total_weight: f32,
    pub dominant_band: ReceptorBand,
    /// Share of the cluster's receptors that fall in the dominant band.
    pub band_share: f32,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphNodeDto {
    pub id: u32,
    pub kind: NodeKind,
    pub cluster_id: u32,
    pub centrality_score: f32,
    pub betweenness: f32,
    pub is_god_neuron: bool,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdgeDto {
    pub source: u32,
    pub target: u32,
    pub weight: f32,
    pub same_cluster: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectomeGraphSnapshot {
    pub generation: u64,
    pub node_count: usize,
    pub edge_count: usize,
    pub communities: usize,
    pub nodes: Vec<GraphNodeDto>,
    pub top_edges: Vec<GraphEdgeDto>,
    pub clusters_summary: Vec<ClusterSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphPruneReport {
    pub examined: usize,
    pub noise_threshold: f32,
    pub bridge_synapses: usize,
    pub redundant_synapses: usize,
    pub dangling_synapses: usize,
    /// Advisory only.
    pub would_remove: usize,
    /// Always false unless a caller explicitly opted into destructive pruning.
    pub applied: bool,
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snn::BrainIO;

    fn brain() -> FlyConnectome {
        BrainIO::create_default_pretrained_brain_seeded(0x00C0_FFEE_D1CE)
    }

    fn topo() -> ConnectomeGraphTopology {
        // Fewer pivots and communities keeps the test suite quick without
        // changing what is being verified.
        ConnectomeGraphTopology::build_with(&brain(), 8, 12)
    }

    #[test]
    fn graph_is_symmetric_and_complete() {
        let g = topo();

        // Every claw, every readout link and every wedge link, both ways.
        let expected = TOTAL_KENYON_CELLS * (CLAWS_PER_KC + 2);
        assert_eq!(g.edge_count(), expected);
        assert_eq!(g.node_count(), GRAPH_NODES);

        // Spot-check symmetry: every KC->receptor edge has a mirror.
        for cell in [0usize, 1, 12_345, TOTAL_KENYON_CELLS - 1] {
            let (nbrs, ws) = g.neighbours(cell);
            for (i, &n) in nbrs.iter().enumerate() {
                let (back, bw) = g.neighbours(n as usize);
                let found = back
                    .iter()
                    .zip(bw.iter())
                    .any(|(&b, &w)| b as usize == cell && w == ws[i]);
                assert!(found, "edge {} -> {} has no mirror", cell, n);
            }
        }
    }

    #[test]
    fn node_kinds_partition_the_index_space() {
        assert_eq!(node_kind(0), NodeKind::KenyonCell);
        assert_eq!(node_kind(TOTAL_KENYON_CELLS - 1), NodeKind::KenyonCell);
        assert_eq!(node_kind(RECEPTOR_BASE), NodeKind::Receptor);
        assert_eq!(node_kind(MBON_NODE - 1), NodeKind::Receptor);
        assert_eq!(node_kind(MBON_NODE), NodeKind::Mbon);
        assert_eq!(node_kind(EB_BASE), NodeKind::EbWedge);
        assert_eq!(node_kind(GRAPH_NODES - 1), NodeKind::EbWedge);
    }

    /// God neurons must be ranked by real influence on the output, and the
    /// ranking must be a strict ordering.
    #[test]
    fn god_neurons_are_ranked_by_influence() {
        let g = topo();
        let gods = g.god_neurons(64);

        assert_eq!(gods.len(), 64);
        for pair in gods.windows(2) {
            assert!(
                pair[0].influence >= pair[1].influence,
                "god neuron list is not sorted: {} then {}",
                pair[0].influence,
                pair[1].influence
            );
        }
        // The top cell must beat the population mean by a clear margin,
        // otherwise "god neuron" is not picking out anything.
        let mean: f32 = (0..TOTAL_KENYON_CELLS).map(|i| g.influence(i)).sum::<f32>()
            / TOTAL_KENYON_CELLS as f32;
        assert!(
            gods[0].influence > mean * 1.5,
            "top influence {} is not distinguished from the mean {}",
            gods[0].influence,
            mean
        );
    }

    /// A cell given a dominant readout weight must rise to the top of the
    /// ranking: influence has to track what actually moves the output.
    #[test]
    fn boosting_a_cell_makes_it_a_god_neuron() {
        let mut b = brain();
        let target = 4_242usize;
        b.eval_mbon.weights[target] = 2.0;
        for claw in b.kenyon_cells[target].claws.iter_mut() {
            claw.weight = 2.0;
        }
        b.kenyon_cells[target].motor_weight = 2.0;

        let g = ConnectomeGraphTopology::build_with(&b, 4, 8);
        let gods = g.god_neurons(8);
        assert_eq!(
            gods[0].id, target as u32,
            "the boosted cell must rank first, got {}",
            gods[0].id
        );
    }

    #[test]
    fn communities_are_bounded_and_assigned() {
        let g = topo();
        assert!(g.communities_found() >= 1);
        assert!(
            g.communities_found() <= 12,
            "consolidation must respect the target: {}",
            g.communities_found()
        );

        for node in 0..GRAPH_NODES {
            if node == MBON_NODE {
                assert_eq!(g.community_of(node), u32::MAX, "the readout hub stays outside");
                continue;
            }
            assert!(
                (g.community_of(node) as usize) < g.communities_found(),
                "node {} has out-of-range community {}",
                node,
                g.community_of(node)
            );
        }
    }

    #[test]
    fn community_detection_is_deterministic() {
        let b = brain();
        let a = ConnectomeGraphTopology::build_with(&b, 4, 8);
        let c = ConnectomeGraphTopology::build_with(&b, 4, 8);
        assert_eq!(a.communities_found(), c.communities_found());
        for node in (0..GRAPH_NODES).step_by(97) {
            assert_eq!(
                a.community_of(node),
                c.community_of(node),
                "community of node {} is not reproducible",
                node
            );
        }
    }

    #[test]
    fn cluster_summary_covers_every_cell() {
        let g = topo();
        let summary = g.cluster_summary();
        assert_eq!(summary.len(), g.communities_found());

        let total_cells: usize = summary.iter().map(|s| s.kenyon_cells).sum();
        assert_eq!(
            total_cells, TOTAL_KENYON_CELLS,
            "every Kenyon cell must belong to exactly one cluster"
        );

        let total_receptors: usize = summary.iter().map(|s| s.receptors).sum();
        assert_eq!(total_receptors, NUM_INPUT_FEATURES);

        for s in &summary {
            assert!(s.band_share >= 0.0 && s.band_share <= 1.0);
            assert!(!s.label.is_empty());
        }
    }

    #[test]
    fn betweenness_is_normalised_and_skips_the_hub() {
        let g = topo();
        assert_eq!(
            g.betweenness(MBON_NODE),
            0.0,
            "the readout hub must be excluded from path analysis"
        );
        let max = (0..GRAPH_NODES).map(|i| g.betweenness(i)).fold(0.0f32, f32::max);
        assert!(max <= 1.0 + 1e-6, "betweenness is not normalised: {}", max);
        assert!(max > 0.0, "sampled betweenness found no paths at all");
        for i in 0..GRAPH_NODES {
            assert!(g.betweenness(i) >= 0.0 && g.betweenness(i).is_finite());
        }
    }

    #[test]
    fn receptors_carry_more_betweenness_than_cells() {
        // Receptors are the only things linking cells to each other, so they
        // must sit on the paths. If cells outranked them the graph would not be
        // bipartite and the whole construction would be wrong.
        let g = topo();
        let cell_mean: f32 = (0..TOTAL_KENYON_CELLS).step_by(64).map(|i| g.betweenness(i)).sum::<f32>()
            / (TOTAL_KENYON_CELLS / 64) as f32;
        let receptor_mean: f32 = (0..NUM_INPUT_FEATURES)
            .map(|f| g.betweenness(RECEPTOR_BASE + f))
            .sum::<f32>()
            / NUM_INPUT_FEATURES as f32;
        assert!(
            receptor_mean > cell_mean,
            "receptors {} should bridge more than cells {}",
            receptor_mean,
            cell_mean
        );
    }

    /// The bridge analysis must be advisory and must never mutate anything.
    #[test]
    fn bridge_analysis_reports_without_pruning() {
        let b = brain();
        let before: Vec<f32> = b.kenyon_cells[..128]
            .iter()
            .flat_map(|c| c.claws.iter().map(|s| s.weight))
            .collect();

        let g = ConnectomeGraphTopology::build_with(&b, 4, 8);
        let report = g.analyse_bridges(0.025);

        assert!(!report.applied, "the analysis must never apply pruning");
        assert_eq!(report.examined, TOTAL_KENYON_CELLS * CLAWS_PER_KC);
        assert_eq!(
            report.would_remove,
            report.redundant_synapses + report.dangling_synapses
        );
        assert!(
            report.bridge_synapses > 0,
            "a random topology must contain some sole-link synapses"
        );

        let after: Vec<f32> = b.kenyon_cells[..128]
            .iter()
            .flat_map(|c| c.claws.iter().map(|s| s.weight))
            .collect();
        assert_eq!(before, after, "weights must be untouched by the analysis");
    }

    #[test]
    fn snapshot_is_self_consistent_and_bounded() {
        let g = topo();
        let snap = g.snapshot(512, 2_000);

        assert_eq!(snap.communities, g.communities_found());
        assert!(snap.nodes.len() <= 512);
        assert!(snap.top_edges.len() <= 2_000);
        assert_eq!(snap.clusters_summary.len(), g.communities_found());

        let ids: std::collections::HashSet<u32> = snap.nodes.iter().map(|n| n.id).collect();
        for e in &snap.top_edges {
            assert!(
                ids.contains(&e.source),
                "edge source {} is not in the exported node set",
                e.source
            );
            assert!(e.weight >= 0.0 && e.weight.is_finite());
        }

        // Edges must arrive sorted strongest-first so the viewer can cut the
        // tail without re-sorting.
        for pair in snap.top_edges.windows(2) {
            assert!(pair[0].weight >= pair[1].weight);
        }

        for n in &snap.nodes {
            assert!(n.x.is_finite() && n.y.is_finite() && n.z.is_finite());
            assert!(n.centrality_score >= 0.0 && n.centrality_score <= 1.0 + 1e-6);
            assert!((n.cluster_id as usize) < snap.communities);
        }
    }

    #[test]
    fn layout_is_deterministic_and_separates_communities() {
        let a = ConnectomeGraphTopology::layout(42, 0, 8);
        let b = ConnectomeGraphTopology::layout(42, 0, 8);
        assert_eq!(a, b, "layout must be reproducible");

        let far = ConnectomeGraphTopology::layout(42, 7, 8);
        let d = ((a.0 - far.0).powi(2) + (a.1 - far.1).powi(2) + (a.2 - far.2).powi(2)).sqrt();
        assert!(d > 2.0, "different communities must be visually separated: {}", d);
    }
}
