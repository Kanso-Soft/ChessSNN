use crate::chess::{generate_legal_moves, gives_check, see, Board, Move};
use crate::engine::search::SearchEngine;
use crate::engine::syzygy::SyzygyEngine;
use crate::engine::selfplay::sampling::{dirichlet_into, sample_by_visits, visit_entropy};
use crate::engine::selfplay::SelfPlayConfig;
use crate::snn::{ConnectomeSoA, EvalScratch, FlyConnectome, MotorHeat, RootCtx};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub const DEFAULT_C_PUCT: f32 = 1.414;
pub const FPU_REDUCTION: f32 = 0.25;

/// Centipawn margin below the static evaluation at which a root move starts to
/// be treated as a probable blunder.
pub const BLUNDER_MARGIN: i32 = 180;
/// Softness of the blunder penalty, in centipawns. A move `T` cp past the margin
/// keeps `1/e` of its prior.
pub const BLUNDER_SOFT_T: f32 = 200.0;
/// A move whose prior is multiplied by less than this is considered
/// "suppressed" and becomes eligible for the falsification budget.
pub const SUPPRESSED_THRESHOLD: f32 = 0.5;
/// Fraction of simulations reserved for re-testing suppressed moves.
pub const FALSIFICATION_BUDGET: f32 = 0.05;

/// Telemetry returned by a search.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MctsStats {
    pub simulations_completed: u32,
    pub nodes_expanded: usize,
    pub time_elapsed_ms: u64,
    pub nps: u64,
    pub root_q: f32,
    pub best_move_uci: String,
    pub depth_reached: u32,
    pub syzygy_hits: u32,
    /// Root moves that the soft blunder filter pushed down but did not remove.
    pub suppressed_moves: u32,
    /// Simulations actually spent re-testing suppressed moves.
    pub falsification_sims: u32,
}

/// Result of one self-play search.
#[derive(Clone, Debug)]
pub struct SelfPlayMove {
    pub mv: Move,
    /// Backed-up root value in `[-1, 1]`, from the side-to-move's perspective.
    pub root_value: f32,
    /// Entropy of the root visit distribution, in nats.
    pub policy_entropy: f32,
    pub simulations: u32,
    pub depth_reached: u32,
    pub root_moves: u32,
    pub root_spikes: Vec<u32>,
    pub root_claw_mask: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct MctsEdge {
    pub mv: Move,
    pub prior: f32,
    pub visit_count: u32,
    pub total_value: f32,
    pub target_node_idx: Option<usize>,
    /// True if the soft blunder filter penalised this move.
    pub suppressed: bool,
}

impl MctsEdge {
    #[inline]
    pub fn q_value(&self, parent_q: f32) -> f32 {
        if self.visit_count == 0 {
            parent_q - FPU_REDUCTION
        } else {
            self.total_value / (self.visit_count as f32)
        }
    }
}

#[derive(Clone, Debug)]
pub struct MctsNode {
    pub edges: Vec<MctsEdge>,
    pub is_expanded: bool,
    pub is_terminal: bool,
    pub terminal_value: f32,
    pub visits: u32,
}

impl MctsNode {
    pub fn new() -> Self {
        Self {
            edges: Vec::with_capacity(32),
            is_expanded: false,
            is_terminal: false,
            terminal_value: 0.0,
            visits: 0,
        }
    }
}

impl Default for MctsNode {
    fn default() -> Self {
        Self::new()
    }
}

pub struct MctsEngine {
    pub nodes: Vec<MctsNode>,
    pub c_puct: f32,
    pub syzygy: SyzygyEngine,
    pub syzygy_hits: u32,
    /// Root edge indices eligible for the falsification budget.
    falsify_pool: Vec<usize>,
    falsify_cursor: usize,
}

/// A root move is exempt from the blunder penalty when a depth-0 material
/// estimate is structurally incapable of judging it.
///
/// This is the fix for the systematic half of FM-3: quiescence cannot see a mate
/// in four, so a winning queen sacrifice scores around `-900` and used to be
/// deleted from the root — precisely in the positions where it was the only good
/// move. Worse, a deleted move gets no visits, is never played, and therefore can
/// never be reinforced, so the engine could not learn sacrifices *because* it
/// never played them.
pub fn is_exempt(board: &Board, mv: Move) -> bool {
    mv.is_castling
        || (mv.promotion.is_some() && see(board, mv) >= -150)
        || see(board, mv) >= 0
        || gives_check(board, mv)
}

/// Multiplicative penalty applied to a root move's prior.
///
/// `p_m <- p_m * exp(min(0, e_m - stand_pat + BLUNDER_MARGIN) / T)`
///
/// Unlike a hard filter this preserves MCTS completeness: every legal move keeps
/// a strictly positive selection probability, so with enough simulations PUCT can
/// still converge on a move the static filter disliked. A move at `-900` against
/// a `0` stand-pat keeps `exp(-3.6) ~= 0.027` of its prior — it costs almost no
/// visits, but it is still reachable.
#[inline]
pub fn blunder_penalty(net_eval: i32, stand_pat: i32) -> f32 {
    let over = (net_eval - stand_pat + BLUNDER_MARGIN).min(0) as f32;
    (over / BLUNDER_SOFT_T).exp()
}

/// Logit budget spent across a whole move list: the worst-ranked move keeps
/// `exp(-T)` of the best one's weight.
const PRIOR_SPREAD_TEMPERATURE: f32 = 3.0;

/// Turn raw motor-head move scores into a prior distribution.
///
/// `FlyConnectome::score_move_prior` is an ordering, not a calibrated scale: its
/// MVV-LVA term adds 10000 to any capture, while the learned policy vote
/// contributes at most 500 and the positional terms a few hundred more. Feeding
/// those numbers through a fixed temperature (`score / 120`) put a capture 83
/// logits above every quiet move, i.e. `exp(-83)` of the mass -- so in any
/// position with a capture available the prior was one move at 1.0 and everything
/// else at exactly 0. Measured over 24 middlegame positions: 15 had more than 99%
/// of the prior on a single edge.
///
/// That degeneracy costs three separate things. The exploration term is
/// `c * prior * sqrt(N) / (1 + n)`, so a zero prior means a move can never be
/// reached by exploring and only appears through the fallback-utility escape --
/// where all such moves tie and the winner is decided by edge index order, not by
/// any evaluation. Dirichlet root noise cannot help: mixed onto a one-hot it
/// leaves each alternative below a percent. And the distilled policy head, which
/// is the part the fly actually learns, is outvoted by a hand-coded constant in
/// every tactical position.
///
/// Normalising by the spread present in this position makes the distribution
/// depend on the *shape* of the ranking rather than its units: the best move
/// keeps logit 0 and the worst `exp(-3)` of its weight, whatever the score scale.
/// A capture is still the front-runner -- roughly 40% of the mass with 30 quiet
/// rivals, instead of 100%.
pub fn prior_distribution(scores: &[i32]) -> Vec<f32> {
    let mut out = vec![0.0f32; scores.len()];
    let (Some(&hi), Some(&lo)) = (scores.iter().max(), scores.iter().min()) else {
        return out;
    };
    let spread = (hi - lo).max(1) as f32;

    let mut sum = 0.0f32;
    for (slot, &score) in out.iter_mut().zip(scores) {
        let logit = -PRIOR_SPREAD_TEMPERATURE * (hi - score) as f32 / spread;
        *slot = logit.exp();
        sum += *slot;
    }

    // The best move always contributes `exp(0) = 1`, so `sum` is in `[1, n]`.
    let inv = 1.0 / sum;
    for slot in out.iter_mut() {
        *slot *= inv;
    }
    out
}

impl MctsEngine {
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(65536),
            c_puct: DEFAULT_C_PUCT,
            syzygy: SyzygyEngine::new(),
            syzygy_hits: 0,
            falsify_pool: Vec::new(),
            falsify_cursor: 0,
        }
    }

    pub fn search_best_move(
        &mut self,
        root_board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        max_simulations: u32,
        time_limit_ms: u64,
    ) -> Option<(Move, i32, MctsStats)> {
        self.search_best_move_with_soa(
            root_board,
            connectome,
            ctx,
            sc,
            max_simulations,
            time_limit_ms,
            None,
        )
    }

    pub fn search_best_move_with_soa(
        &mut self,
        root_board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        max_simulations: u32,
        time_limit_ms: u64,
        soa: Option<&ConnectomeSoA>,
    ) -> Option<(Move, i32, MctsStats)> {
        let start_time = Instant::now();
        self.nodes.clear();
        self.syzygy_hits = 0;
        self.falsify_pool.clear();
        self.falsify_cursor = 0;

        // 1. Initialize root node
        self.nodes.push(MctsNode::new());
        self.expand_and_evaluate(0, root_board, connectome, ctx, sc, soa);

        if self.nodes[0].edges.is_empty() {
            return None;
        }

        if self.nodes[0].edges.len() == 1 {
            let only_move = self.nodes[0].edges[0].mv;
            return Some((
                only_move,
                0,
                Self::trivial_stats(only_move, start_time),
            ));
        }

        let (sim_count, max_depth_seen, falsification_sims) =
            self.run_simulations(root_board, connectome, ctx, sc, max_simulations, time_limit_ms, start_time, soa);

        self.finish(start_time, sim_count, max_depth_seen, 0, falsification_sims)
    }

    /// Hybrid Search: Root Tactical Safety Guard (soft) + MCTS PUCT.
    pub fn search_best_move_hybrid(
        &mut self,
        root_board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        max_simulations: u32,
        time_limit_ms: u64,
        search_engine: &mut SearchEngine,
    ) -> Option<(Move, i32, MctsStats)> {
        self.search_best_move_hybrid_with_soa(
            root_board,
            connectome,
            ctx,
            sc,
            max_simulations,
            time_limit_ms,
            search_engine,
            None,
        )
    }

    pub fn search_best_move_hybrid_with_soa(
        &mut self,
        root_board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        max_simulations: u32,
        time_limit_ms: u64,
        search_engine: &mut SearchEngine,
        soa: Option<&ConnectomeSoA>,
    ) -> Option<(Move, i32, MctsStats)> {
        let start_time = Instant::now();
        self.nodes.clear();
        self.syzygy_hits = 0;
        self.falsify_pool.clear();
        self.falsify_cursor = 0;

        let legal_moves = generate_legal_moves(root_board);
        if legal_moves.is_empty() {
            return None;
        }
        if legal_moves.len() == 1 {
            let only_move = legal_moves[0];
            return Some((only_move, 0, Self::trivial_stats(only_move, start_time)));
        }

        // --- Phase 1: root evaluation and policy heat, captured ONCE ---
        let root_out = match soa {
            Some(s) => s.evaluate(root_board, ctx, sc, connectome),
            None => connectome.evaluate(root_board, ctx, sc),
        };
        let root_heat: MotorHeat = sc.heat;
        let stand_pat = root_out.side_adjusted;

        // --- Phase 2: soft tactical safety assessment ---
        let mut move_evals: Vec<(Move, i32)> = Vec::with_capacity(legal_moves.len());
        for &m in &legal_moves {
            if !root_board.make_move(m) {
                continue;
            }
            let opp_score = search_engine.quiescence_with_soa(root_board, connectome, ctx, sc, -100_000, 100_000, soa);
            root_board.unmake_move(m);
            move_evals.push((m, -opp_score));
        }

        if move_evals.is_empty() {
            return None;
        }

        // --- Phase 3: build root edges with soft-penalised priors ---
        let prior_scores: Vec<i32> = move_evals
            .iter()
            .map(|&(mv, _)| connectome.score_move_prior(&root_heat, &mv, root_board))
            .collect();
        let base_priors = prior_distribution(&prior_scores);

        let mut weights: Vec<f32> = Vec::with_capacity(move_evals.len());
        let mut suppressed_flags: Vec<bool> = Vec::with_capacity(move_evals.len());
        let mut sum_w = 0.0f32;
        let mut suppressed_count = 0u32;

        for (i, &(mv, net_eval)) in move_evals.iter().enumerate() {
            let base = base_priors[i];
            let penalty = if is_exempt(root_board, mv) {
                1.0
            } else {
                blunder_penalty(net_eval, stand_pat)
            };
            let w = (base * penalty).max(f32::MIN_POSITIVE);
            let is_suppressed = penalty < SUPPRESSED_THRESHOLD;
            if is_suppressed {
                suppressed_count += 1;
            }
            suppressed_flags.push(is_suppressed);
            weights.push(w);
            sum_w += w;
        }

        let inv_sum = if sum_w > 0.0 { 1.0 / sum_w } else { 1.0 };

        self.nodes.push(MctsNode::new());
        let mut edges = Vec::with_capacity(move_evals.len());
        for (i, &(mv, _)) in move_evals.iter().enumerate() {
            if suppressed_flags[i] {
                self.falsify_pool.push(i);
            }
            edges.push(MctsEdge {
                mv,
                prior: weights[i] * inv_sum,
                visit_count: 0,
                total_value: 0.0,
                target_node_idx: None,
                suppressed: suppressed_flags[i],
            });
        }
        self.nodes[0].edges = edges;
        self.nodes[0].is_expanded = true;

        // --- Phase 4: simulations ---
        let (sim_count, max_depth_seen, falsification_sims) =
            self.run_simulations(root_board, connectome, ctx, sc, max_simulations, time_limit_ms, start_time, soa);

        if sim_count == 0 {
            if let Some(&(best_mv, best_eval)) = move_evals.iter().max_by_key(|&&(_, eval)| eval) {
                let stats = MctsStats {
                    simulations_completed: 0,
                    nodes_expanded: self.nodes.len(),
                    time_elapsed_ms: start_time.elapsed().as_millis().max(1) as u64,
                    nps: 0,
                    root_q: 0.0,
                    best_move_uci: best_mv.to_uci(),
                    depth_reached: 1,
                    syzygy_hits: self.syzygy_hits,
                    suppressed_moves: suppressed_count,
                    falsification_sims: 0,
                };
                return Some((best_mv, best_eval, stats));
            }
        }

        self.finish(start_time, sim_count, max_depth_seen, suppressed_count, falsification_sims)
    }

    /// Shared MCTS simulation loop. Returns `(sims, max_depth, falsify_sims)`.
    #[allow(clippy::too_many_arguments)]
    fn run_simulations(
        &mut self,
        root_board: &Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        max_simulations: u32,
        time_limit_ms: u64,
        start_time: Instant,
        soa: Option<&ConnectomeSoA>,
    ) -> (u32, u32, u32) {
        let mut max_depth_seen = 1u32;
        let mut sim_count = 0u32;
        let mut falsification_sims = 0u32;

        // One in every `falsify_period` simulations is spent on a suppressed
        // move, so the filter's verdict stays empirically falsifiable instead of
        // being a self-fulfilling prophecy.
        let falsify_period = if self.falsify_pool.is_empty() {
            0u32
        } else {
            (1.0 / FALSIFICATION_BUDGET) as u32
        };

        while sim_count < max_simulations {
            if sim_count > 0
                && (sim_count & 31) == 0
                && start_time.elapsed().as_millis() as u64 >= time_limit_ms
            {
                break;
            }

            let forced_root_edge = if falsify_period > 0 && sim_count % falsify_period == 0 {
                let idx = self.falsify_pool[self.falsify_cursor % self.falsify_pool.len()];
                self.falsify_cursor = self.falsify_cursor.wrapping_add(1);
                falsification_sims += 1;
                Some(idx)
            } else {
                None
            };

            let mut current_board = root_board.clone();
            let mut curr_node_idx = 0usize;
            let mut path: Vec<(usize, usize)> = Vec::with_capacity(32);
            let mut depth = 0u32;

            // 1. SELECT
            while self.nodes[curr_node_idx].is_expanded && !self.nodes[curr_node_idx].is_terminal {
                let best_edge_idx = match (curr_node_idx, forced_root_edge) {
                    (0, Some(forced)) if forced < self.nodes[0].edges.len() => forced,
                    _ => self.select_puct_edge(curr_node_idx),
                };
                let mv = self.nodes[curr_node_idx].edges[best_edge_idx].mv;

                if !current_board.make_move(mv) {
                    // Illegal edge: do not credit it, and do not fall through to
                    // re-expanding an already expanded node (which would reset
                    // its edge statistics).
                    break;
                }
                path.push((curr_node_idx, best_edge_idx));
                depth += 1;

                if let Some(target_idx) =
                    self.nodes[curr_node_idx].edges[best_edge_idx].target_node_idx
                {
                    curr_node_idx = target_idx;
                } else {
                    let new_idx = self.nodes.len();
                    self.nodes.push(MctsNode::new());
                    self.nodes[curr_node_idx].edges[best_edge_idx].target_node_idx = Some(new_idx);
                    curr_node_idx = new_idx;
                    break;
                }
            }

            max_depth_seen = max_depth_seen.max(depth);

            // 2. EXPAND & EVALUATE
            let leaf_value = if self.nodes[curr_node_idx].is_terminal {
                self.nodes[curr_node_idx].terminal_value
            } else if self.nodes[curr_node_idx].is_expanded {
                // Reached via the illegal-move break above. Use the node's own
                // running estimate rather than re-expanding it.
                let n = &self.nodes[curr_node_idx];
                if n.visits > 0 {
                    n.edges.iter().map(|e| e.total_value).sum::<f32>() / n.visits as f32
                } else {
                    0.0
                }
            } else {
                self.expand_and_evaluate(curr_node_idx, &mut current_board, connectome, ctx, sc, soa)
            };

            // 3. BACKPROPAGATE
            let mut value = leaf_value;
            for &(n_idx, e_idx) in path.iter().rev() {
                value = -value; // Flip value for opponent perspective
                let edge = &mut self.nodes[n_idx].edges[e_idx];
                edge.visit_count += 1;
                edge.total_value += value;
                self.nodes[n_idx].visits += 1;
            }

            sim_count += 1;
        }

        (sim_count, max_depth_seen, falsification_sims)
    }

    fn trivial_stats(mv: Move, start_time: Instant) -> MctsStats {
        MctsStats {
            simulations_completed: 1,
            nodes_expanded: 1,
            time_elapsed_ms: start_time.elapsed().as_millis() as u64,
            nps: 1,
            root_q: 0.0,
            best_move_uci: mv.to_uci(),
            depth_reached: 1,
            syzygy_hits: 0,
            suppressed_moves: 0,
            falsification_sims: 0,
        }
    }

    fn finish(
        &self,
        start_time: Instant,
        sim_count: u32,
        max_depth_seen: u32,
        suppressed_moves: u32,
        falsification_sims: u32,
    ) -> Option<(Move, i32, MctsStats)> {
        let root_edges = &self.nodes[0].edges;
        if root_edges.is_empty() {
            return None;
        }

        let mut best_edge = &root_edges[0];
        for edge in root_edges.iter().skip(1) {
            let edge_is_viable = !edge.suppressed || edge.q_value(0.0) > 0.0;
            let best_is_viable = !best_edge.suppressed || best_edge.q_value(0.0) > 0.0;

            let is_better = if edge_is_viable != best_is_viable {
                edge_is_viable
            } else if edge.visit_count != best_edge.visit_count {
                edge.visit_count > best_edge.visit_count
            } else {
                edge.prior > best_edge.prior
            };

            if is_better {
                best_edge = edge;
            }
        }

        let elapsed_ms = start_time.elapsed().as_millis().max(1) as u64;
        let nps = ((sim_count as u64) * 1000) / elapsed_ms;
        let root_q = best_edge.q_value(0.0);
        let cp_eval = (root_q * 350.0) as i32;

        let stats = MctsStats {
            simulations_completed: sim_count,
            nodes_expanded: self.nodes.len(),
            time_elapsed_ms: elapsed_ms,
            nps,
            root_q,
            best_move_uci: best_edge.mv.to_uci(),
            depth_reached: max_depth_seen,
            syzygy_hits: self.syzygy_hits,
            suppressed_moves,
            falsification_sims,
        };

        Some((best_edge.mv, cp_eval, stats))
    }

    /// One self-play move: PUCT search with Dirichlet root noise, followed by a
    /// temperature-weighted sample over visit counts.
    ///
    /// Deliberately built on `search_best_move` rather than the hybrid path:
    /// the hybrid root filter reserves 5% of simulations to re-test moves it
    /// suppressed, which serves the same purpose as Dirichlet noise. Running
    /// both would double-dip on exploration and blur the credit signal, so
    /// self-play uses Dirichlet and competitive play keeps the falsification
    /// reserve.
    pub fn search_selfplay<R: Rng + ?Sized>(
        &mut self,
        root_board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        cfg: &SelfPlayConfig,
        ply: u32,
        rng: &mut R,
        noise_buf: &mut Vec<f32>,
    ) -> Option<SelfPlayMove> {
        self.search_selfplay_with_soa(
            root_board,
            connectome,
            ctx,
            sc,
            cfg,
            ply,
            rng,
            noise_buf,
            None,
        )
    }

    pub fn search_selfplay_with_soa<R: Rng + ?Sized>(
        &mut self,
        root_board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        cfg: &SelfPlayConfig,
        ply: u32,
        rng: &mut R,
        noise_buf: &mut Vec<f32>,
        soa: Option<&ConnectomeSoA>,
    ) -> Option<SelfPlayMove> {
        let start_time = Instant::now();
        self.nodes.clear();
        self.syzygy_hits = 0;
        self.falsify_pool.clear();
        self.falsify_cursor = 0;

        self.nodes.push(MctsNode::new());
        self.expand_and_evaluate(0, root_board, connectome, ctx, sc, soa);

        let n_edges = self.nodes[0].edges.len();
        if n_edges == 0 {
            return None;
        }

        // Capture root spikes and claw mask for the credit ledger BEFORE simulations run
        if !sc.claw_mask_is_valid() {
            if let Some(s) = soa {
                s.evaluate_for_training(root_board, ctx, sc, connectome);
            }
        }
        let root_spikes = sc.spikes.clone();
        let root_claw_mask = sc.claw_mask.to_vec();

        // Dirichlet noise on the root priors. Applied after the softmax, before
        // any simulation, exactly as in AlphaZero.
        if cfg.dirichlet_epsilon > 0.0 && n_edges > 1 {
            dirichlet_into(cfg.dirichlet_alpha, n_edges, rng, noise_buf);
            let eps = cfg.dirichlet_epsilon;
            for (edge, &nz) in self.nodes[0].edges.iter_mut().zip(noise_buf.iter()) {
                edge.prior = (1.0 - eps) * edge.prior + eps * nz;
            }
        }

        let time_limit = if cfg.time_per_move_ms == 0 {
            u64::MAX
        } else {
            cfg.time_per_move_ms
        };

        let (sims, depth, _) = self.run_simulations(
            root_board,
            connectome,
            ctx,
            sc,
            cfg.sims_per_move,
            time_limit,
            start_time,
            soa,
        );

        let visits: Vec<u32> = self.nodes[0].edges.iter().map(|e| e.visit_count).collect();
        let entropy = visit_entropy(&visits);

        // Root value from the side-to-move's perspective: the mean of the
        // backed-up edge values, which are already flipped into this node's
        // frame during back-propagation.
        let root_visits = self.nodes[0].visits;
        let root_value = if root_visits > 0 {
            self.nodes[0].edges.iter().map(|e| e.total_value).sum::<f32>() / root_visits as f32
        } else {
            0.0
        };

        let temperature = if ply < cfg.temperature_plies {
            cfg.temperature
        } else {
            0.0
        };
        let chosen = sample_by_visits(&visits, temperature, rng);
        let mv = self.nodes[0].edges[chosen].mv;

        Some(SelfPlayMove {
            mv,
            root_value,
            policy_entropy: entropy,
            simulations: sims,
            depth_reached: depth,
            root_moves: n_edges as u32,
            root_spikes,
            root_claw_mask,
        })
    }

    #[inline]
    fn select_puct_edge(&self, node_idx: usize) -> usize {
        let node = &self.nodes[node_idx];
        let total_visits = node.visits as f32;
        let sqrt_total = total_visits.sqrt();
        let parent_q = if node.visits > 0 {
            node.edges.iter().map(|e| e.total_value).sum::<f32>() / total_visits
        } else {
            0.0
        };

        let mut best_score = f32::NEG_INFINITY;
        let mut best_idx = 0;

        for (i, edge) in node.edges.iter().enumerate() {
            let q = edge.q_value(parent_q);
            let u = self.c_puct * edge.prior * (sqrt_total / (1.0 + edge.visit_count as f32));
            let puct_score = q + u;

            if puct_score > best_score {
                best_score = puct_score;
                best_idx = i;
            }
        }

        best_idx
    }

    fn expand_and_evaluate(
        &mut self,
        node_idx: usize,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        soa: Option<&ConnectomeSoA>,
    ) -> f32 {
        // 1. Syzygy Endgame Tablebase probe
        if let Some(outcome) = self.syzygy.probe_wdl(board) {
            self.syzygy_hits += 1;
            let val = outcome.to_mcts_value();
            self.nodes[node_idx].is_terminal = true;
            self.nodes[node_idx].terminal_value = val;
            return val;
        }

        // 2. Repetition or 50-move rule.
        //
        // Note this value is path-dependent and is cached on a node that is only
        // ever reached by one path, because the tree is a tree. It must NOT be
        // promoted into a Zobrist-keyed shared store without first folding the
        // halfmove clock into the key (graph-history interaction).
        if board.is_repetition() || board.halfmove_clock >= 100 {
            self.nodes[node_idx].is_terminal = true;
            self.nodes[node_idx].terminal_value = 0.0;
            return 0.0;
        }

        // 3. Legal moves
        let legal_moves = generate_legal_moves(board);
        if legal_moves.is_empty() {
            self.nodes[node_idx].is_terminal = true;
            if board.in_check(board.side_to_move) {
                self.nodes[node_idx].terminal_value = -1.0; // Mate
                return -1.0;
            } else {
                self.nodes[node_idx].terminal_value = 0.0; // Stalemate
                return 0.0;
            }
        }

        // 4. SNN value head + policy heat for THIS position
        let out = match soa {
            Some(s) => s.evaluate(board, ctx, sc, connectome),
            None => connectome.evaluate(board, ctx, sc),
        };
        // Borrowed, not copied: `MotorHeat` became a 64x64 matrix (16 KB), and
        // this runs once per expanded node. `sc` is only read below.
        let val = (out.side_adjusted as f32 / 300.0).tanh();

        // 5. Priors over the motor head, normalised by the spread in this node.
        let prior_scores: Vec<i32> = legal_moves
            .iter()
            .map(|&mv| connectome.score_move_prior(&sc.heat, &mv, board))
            .collect();
        let priors = prior_distribution(&prior_scores);

        let mut edges = Vec::with_capacity(legal_moves.len());
        for (&mv, &prior) in legal_moves.iter().zip(priors.iter()) {
            edges.push(MctsEdge {
                mv,
                prior,
                visit_count: 0,
                total_value: 0.0,
                target_node_idx: None,
                suppressed: false,
            });
        }

        self.nodes[node_idx].edges = edges;
        self.nodes[node_idx].is_expanded = true;

        val
    }
}

impl Default for MctsEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::prior_distribution;

    /// The shape `score_move_prior` actually produces in a middlegame: one
    /// capture carrying the +10000 MVV-LVA term, everything else clustered in a
    /// few hundred points of policy heat and positional guidance. Before the
    /// priors were normalised by their own spread this came out as one move at
    /// 1.0 and every quiet move at exactly 0.0, which is what made the search
    /// unable to explore away from a bad capture.
    #[test]
    fn a_capture_is_a_front_runner_not_a_monopoly() {
        let mut scores = vec![10_800];
        scores.extend(0..30i32);
        let priors = prior_distribution(&scores);

        let sum: f32 = priors.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum = {sum}");
        assert!(
            priors[0] < 0.6,
            "the capture took {:.1}% of the mass",
            priors[0] * 100.0
        );
        assert!(priors[0] > priors[1], "the ordering must survive");
        for (i, &p) in priors.iter().enumerate().skip(1) {
            assert!(p > 1e-3, "quiet move {i} got prior {p}: unreachable by exploration");
        }
    }

    /// Dependence on the ranking shape only. The heuristic's units are a design
    /// accident, so rescaling every score by the same factor must not change the
    /// distribution -- a fixed temperature could not say that.
    #[test]
    fn priors_are_scale_invariant() {
        let scores = [12_400i32, 260, 240, 180, 90, -1_500];
        let scaled: Vec<i32> = scores.iter().map(|s| s * 1_000).collect();
        let a = prior_distribution(&scores);
        let b = prior_distribution(&scaled);
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((x - y).abs() < 1e-6, "index {i}: {x} vs {y}");
        }
    }

    #[test]
    fn flat_and_degenerate_inputs_stay_finite() {
        let uniform = prior_distribution(&[7, 7, 7, 7]);
        assert!(uniform.iter().all(|p| (*p - 0.25).abs() < 1e-6), "{uniform:?}");

        let single = prior_distribution(&[42]);
        assert_eq!(single, vec![1.0]);

        assert!(prior_distribution(&[]).is_empty());
    }
}
