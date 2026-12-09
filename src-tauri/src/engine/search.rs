use crate::chess::{generate_legal_captures, generate_legal_moves, see::see, Board, Color, Move};
use crate::engine::syzygy::SyzygyEngine;
pub use crate::engine::tt::{FlatTranspositionTable, TTEntry, TTFlag};
use crate::snn::{
    ConnectomeSoA, EvalScratch, FlyConnectome, MotorHeat, RootCtx, SpikeAccumulator, CX_CP_CLAMP,
    TOTAL_KENYON_CELLS,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

pub const INFINITY: i32 = 1_000_000;
pub const MATE_VALUE: i32 = 100_000;

/// Check the clock every `TIME_CHECK_MASK + 1` nodes.
///
/// This used to be 2047, the usual figure for a classical engine running around
/// a million nodes a second. Here a node costs a spiking-network forward pass:
/// 0.31 ms measured, so ~3,200 nodes a second. Checking every 2048 nodes meant
/// the *first* look at the clock happened after roughly 630 ms, which is how a
/// 60 ms budget at the 50x tier turned into a measured 638 ms.
///
/// Every 16 nodes puts the granularity at about 5 ms. `Instant::elapsed` costs
/// tens of nanoseconds against a node costing hundreds of microseconds, so the
/// overhead is not measurable.
const TIME_CHECK_MASK: u64 = 15;

/// Maximum plies of capture/check extension below the search horizon.
///
/// Quiescence has no depth parameter of its own, so a perpetual-check or
/// long-capture sequence used to recurse until the clock stopped it -- and at
/// the shallow tiers the clock was not even looking. Eight plies keeps the
/// tactical horizon deep enough to see a capture chain through while bounding
const QSEARCH_MAX_PLY: u8 = 8;

pub struct GpuBatchScratch {
    pub white_words: Vec<u32>,
    pub black_words: Vec<u32>,
    pub gpu_potentials: Vec<f32>,
    pub valid_moves: Vec<(usize, Move)>,
    pub move_scores: Vec<(Move, i32)>,
    /// Cached list of (cell_idx, weight) for non-zero MBON weights.
    /// Rebuilt only when `mbon_weights_version` differs from the connectome's version.
    pub non_zero_mbon: Vec<(usize, f32)>,
    /// Version of the connectome weights when `non_zero_mbon` was last built.
    pub mbon_weights_version: u64,
}

impl GpuBatchScratch {
    pub fn new(max_batch: usize) -> Self {
        Self {
            white_words: vec![0u32; max_batch * 32],
            black_words: vec![0u32; max_batch * 32],
            gpu_potentials: vec![0.0f32; max_batch * TOTAL_KENYON_CELLS],
            valid_moves: Vec::with_capacity(max_batch),
            move_scores: Vec::with_capacity(max_batch),
            non_zero_mbon: Vec::new(),
            mbon_weights_version: u64::MAX, // force rebuild on first call
        }
    }
}

std::thread_local! {
    static GPU_BATCH_SCRATCH: std::cell::RefCell<GpuBatchScratch> = std::cell::RefCell::new(GpuBatchScratch::new(128));
}

pub struct SearchEngine {
    pub transposition_table: Arc<RwLock<FlatTranspositionTable>>,
    pub killer_moves: [[Option<Move>; 2]; 32],
    pub history_table: [[i32; 64]; 64],
    pub nodes_visited: u64,
    pub max_depth: u8,
    pub start_time: Instant,
    pub time_limit_ms: u64,
    pub stop_search: bool,
    /// Whether the clock may abort the search right now.
    pub time_check_enabled: bool,
    /// Policy heat map of the root position, used as the move-ordering prior at
    /// interior nodes that do not run a forward pass of their own.
    pub root_heat: MotorHeat,
    pub syzygy: SyzygyEngine,
    pub use_gpu: bool,
    pub external_stop: Option<Arc<AtomicBool>>,
    pub accumulator: Option<SpikeAccumulator>,
}

impl SearchEngine {
    pub fn new() -> Self {
        Self {
            transposition_table: Arc::new(RwLock::new(FlatTranspositionTable::new())),
            killer_moves: [[None; 2]; 32],
            history_table: [[0; 64]; 64],
            nodes_visited: 0,
            max_depth: 4,
            start_time: Instant::now(),
            time_limit_ms: 1000,
            stop_search: false,
            time_check_enabled: true,
            root_heat: MotorHeat::new(),
            syzygy: SyzygyEngine::new(),
            use_gpu: false,
            external_stop: None,
            accumulator: None,
        }
    }

    #[inline(always)]
    pub fn evaluate_snn(
        &self,
        board: &Board,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        connectome: &FlyConnectome,
        soa: Option<&ConnectomeSoA>,
    ) -> crate::snn::EvalOut {
        if self.use_gpu {
            match soa {
                Some(s) => s.evaluate_with(crate::snn::EvalKernel::WebGpu, board, ctx, sc, connectome, false),
                None => connectome.evaluate(board, ctx, sc),
            }
        } else if let Some(ref acc) = self.accumulator {
            acc.current_eval_for_board(board, ctx)
        } else {
            match soa {
                Some(s) => s.evaluate(board, ctx, sc, connectome),
                None => connectome.evaluate(board, ctx, sc),
            }
        }
    }

    /// Mega-Batch GPU evaluation for candidate moves on RTX 5070 / WGPU.
    /// Packs up to 64 child positions into a single WGSL compute shader dispatch,
    /// saturating thousands of GPU cores and ordering moves with high precision.
    pub fn batch_score_moves_gpu(
        &self,
        moves: &mut [Move],
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        _soa: Option<&ConnectomeSoA>,
    ) {
        if moves.len() <= 1 {
            return;
        }

        let gpu_engine_arc = match crate::snn::wgpu_engine::get_gpu_engine() {
            Some(arc) => arc,
            None => return,
        };

        GPU_BATCH_SCRATCH.with(|scratch_cell| {
            let mut scratch_guard = scratch_cell.borrow_mut();
            let GpuBatchScratch {
                ref mut white_words,
                ref mut black_words,
                ref mut gpu_potentials,
                ref mut valid_moves,
                ref mut move_scores,
                ref mut non_zero_mbon,
                ref mut mbon_weights_version,
            } = *scratch_guard;

            // Rebuild the non-zero MBON cache only when the connectome weights changed.
            // This eliminates the 65k-element scan that previously ran on every search node.
            if *mbon_weights_version != connectome.weights_version {
                non_zero_mbon.clear();
                non_zero_mbon.extend(
                    connectome
                        .eval_mbon
                        .weights
                        .iter()
                        .enumerate()
                        .filter(|(_, &w)| w.abs() > 0.001)
                        .map(|(i, &w)| (i, w)),
                );
                *mbon_weights_version = connectome.weights_version;
            }

            let batch_size = moves.len().min(128);
            valid_moves.clear();
            move_scores.clear();

            for (i, &m) in moves.iter().take(batch_size).enumerate() {
                if board.make_move(m) {
                    let offset = i * 32;
                    let mut ww = [0u32; 32];
                    let mut bw = [0u32; 32];
                    ConnectomeSoA::extract_feature_words(board, ctx, &mut ww, &mut bw);
                    white_words[offset..offset + 32].copy_from_slice(&ww);
                    black_words[offset..offset + 32].copy_from_slice(&bw);
                    board.unmake_move(m);
                    valid_moves.push((i, m));
                }
            }

            if valid_moves.is_empty() {
                return;
            }

            let compute_res = {
                if let Ok(mut engine) = gpu_engine_arc.lock() {
                    engine.sync_weights(connectome);
                    engine.compute_potentials_batch(
                        &white_words[..batch_size * 32],
                        &black_words[..batch_size * 32],
                        batch_size,
                        &mut gpu_potentials[..batch_size * TOTAL_KENYON_CELLS],
                    )
                } else {
                    Err("GPU lock poisoned".to_string())
                }
            };

            if compute_res.is_err() {
                return;
            }


            let current_side = board.side_to_move;

            for &(idx, m) in valid_moves.iter() {
                let offset = idx * TOTAL_KENYON_CELLS;
                let pots = &gpu_potentials[offset..offset + TOTAL_KENYON_CELLS];

                let mut board_after = board.clone();
                board_after.make_move(m);
                let mat_cp = crate::snn::connectome::material_balance(&board_after);
                let cx_cp = connectome
                    .central_complex
                    .evaluate(&board_after, Color::White)
                    .clamp(-CX_CP_CLAMP, CX_CP_CLAMP);

                let mut raw_mbon = connectome.eval_mbon.bias;
                for &(cell_idx, weight) in non_zero_mbon.iter() {
                    if pots[cell_idx] > 0.0 {
                        raw_mbon += weight;
                    }
                }

                let cp = crate::snn::connectome::combine_eval(mat_cp, raw_mbon, cx_cp, ctx);
                let score = match current_side {
                    Color::White => cp,
                    Color::Black => -cp,
                };
                move_scores.push((m, score));
            }

            for &m in moves.iter().skip(batch_size) {
                move_scores.push((m, -INFINITY));
            }

            move_scores.sort_unstable_by(|a, b| b.1.cmp(&a.1));

            for (i, &(m, _)) in move_scores.iter().enumerate() {
                moves[i] = m;
            }
        });
    }

    pub fn search_best_move(
        &mut self,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        max_depth: u8,
        time_limit_ms: u64,
    ) -> Option<(Move, i32)> {
        self.search_best_move_with_soa(board, connectome, ctx, sc, max_depth, time_limit_ms, None)
    }

    pub fn search_best_move_with_soa(
        &mut self,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        max_depth: u8,
        time_limit_ms: u64,
        soa: Option<&ConnectomeSoA>,
    ) -> Option<(Move, i32)> {
        self.nodes_visited = 0;
        self.max_depth = max_depth;
        self.time_limit_ms = time_limit_ms;
        self.start_time = Instant::now();
        self.stop_search = false;
        self.killer_moves = [[None; 2]; 32];

        // Soft-decay history table between separate moves to maintain fresh positional context
        for row in self.history_table.iter_mut() {
            for val in row.iter_mut() {
                *val >>= 1;
            }
        }

        let mut legal_moves = generate_legal_moves(board);
        if legal_moves.is_empty() {
            return None;
        }
        if legal_moves.len() == 1 {
            return Some((legal_moves[0], 0));
        }

        // Establish the root policy prior exactly once, for the root position.
        self.evaluate_snn(board, ctx, sc, connectome, soa);
        self.root_heat = sc.heat;
        let root_heat = self.root_heat;

        // Synchronize Spiking-NNUE accumulator with root board if not using GPU
        if !self.use_gpu {
            if let Some(ref mut acc) = self.accumulator {
                acc.sync_with_board(board, connectome, ctx);
            } else {
                let mut acc = SpikeAccumulator::new(connectome);
                acc.sync_with_board(board, connectome, ctx);
                self.accumulator = Some(acc);
            }
        }

        // If GPU acceleration is enabled, run GPU Mega-Batch to pre-score all root candidate moves
        if self.use_gpu {
            self.batch_score_moves_gpu(&mut legal_moves, board, connectome, ctx, soa);
        }

        let mut best_move = legal_moves[0];
        let mut best_score = -INFINITY;

        // Iterative deepening with Aspiration Windows and PVS
        for current_depth in 1..=max_depth {
            let mut alpha = -INFINITY;
            let mut beta = INFINITY;

            // Use aspiration window around prior best score for depth >= 4
            if current_depth >= 4 && best_score > -MATE_VALUE + 100 && best_score < MATE_VALUE - 100 {
                let delta = 50;
                alpha = (best_score - delta).max(-INFINITY);
                beta = (best_score + delta).min(INFINITY);
            }

            let is_final_iteration = current_depth >= max_depth;
            self.time_check_enabled = current_depth > 1;

            // Sort moves: prior TT best move first, then GPU / SNN priors
            self.order_moves(&mut legal_moves, board, connectome, &root_heat, 0);

            let mut current_best_move = legal_moves[0];
            let mut current_best_score = -INFINITY;

            for (move_idx, &m) in legal_moves.iter().enumerate() {
                let board_before = board.clone();
                if !board.make_move(m) {
                    continue;
                }
                if let Some(ref mut acc) = self.accumulator {
                    acc.push_move(0, m, &board_before, connectome, ctx);
                }

                let mut score;
                if current_depth <= 3 {
                    // Small depths (1..=3): fast, exact Alpha-Beta without PVS zero-window re-search overhead
                    score = -self.negamax_internal(
                        board,
                        connectome,
                        ctx,
                        sc,
                        current_depth - 1,
                        1,
                        -beta,
                        -alpha,
                        true,
                        soa,
                    );
                } else if move_idx == 0 {
                    score = -self.negamax_internal(
                        board,
                        connectome,
                        ctx,
                        sc,
                        current_depth - 1,
                        1,
                        -beta,
                        -alpha,
                        true,
                        soa,
                    );
                } else {
                    // PVS zero-window at root
                    score = -self.negamax_internal(
                        board,
                        connectome,
                        ctx,
                        sc,
                        current_depth - 1,
                        1,
                        -alpha - 1,
                        -alpha,
                        true,
                        soa,
                    );
                    if score > alpha && score < beta {
                        score = -self.negamax_internal(
                            board,
                            connectome,
                            ctx,
                            sc,
                            current_depth - 1,
                            1,
                            -beta,
                            -alpha,
                            true,
                            soa,
                        );
                    }
                }

                board.unmake_move(m);
                if let Some(ref mut acc) = self.accumulator {
                    acc.pop_move(0);
                }

                if self.stop_search && current_depth > 1 {
                    break;
                }

                if score > current_best_score {
                    current_best_score = score;
                    current_best_move = m;
                }
                if score > alpha {
                    alpha = score;
                }
            }

            if !self.stop_search || current_depth <= 1 {
                best_move = current_best_move;
                best_score = current_best_score;
            } else {
                break;
            }

            // If mate found or time spent > 60% of budget, stop deepening.
            // The last iteration is exempt: at the Turbo tier the whole budget
            // is spent by depth 2 and the loop bailed here before depth 3 ever
            // started, so the configured depth was silently never reached.
            if best_score > MATE_VALUE - 100
                || (!is_final_iteration
                    && current_depth >= 2
                    && self.start_time.elapsed().as_millis() as u64 > (time_limit_ms * 3 / 5))
            {
                break;
            }
        }

        Some((best_move, best_score))
    }

    /// Parallel multi-threaded Lazy SMP Alpha-Beta search.
    ///
    /// Spawns `num_threads - 1` helper threads via zero-overhead `std::thread::scope`.
    /// All workers share the same `FlatTranspositionTable`, populating cutoffs and PVs
    /// across CPU cores. When master finishes, it signals all workers to stop immediately.
    pub fn search_best_move_lazy_smp(
        &mut self,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        max_depth: u8,
        time_limit_ms: u64,
        soa: Option<&ConnectomeSoA>,
        num_threads: usize,
    ) -> Option<(Move, i32)> {
        if num_threads <= 1 {
            return self.search_best_move_with_soa(board, connectome, ctx, sc, max_depth, time_limit_ms, soa);
        }

        let num_workers = num_threads.clamp(1, 8);
        let stop_signal = Arc::new(AtomicBool::new(false));
        let shared_tt = self.transposition_table.clone();
        let use_gpu = self.use_gpu;

        if !use_gpu && self.accumulator.is_none() {
            let mut acc = SpikeAccumulator::new(connectome);
            acc.sync_with_board(board, connectome, ctx);
            self.accumulator = Some(acc);
        }
        let initial_acc = self.accumulator.clone();

        std::thread::scope(|s| {
            // Spawn helper worker threads
            for thread_idx in 1..num_workers {
                let stop_sig = stop_signal.clone();
                let tt = shared_tt.clone();
                let mut worker_board = board.clone();
                let worker_acc = initial_acc.clone();

                s.spawn(move || {
                    let mut worker_engine = SearchEngine::new();
                    worker_engine.transposition_table = tt;
                    worker_engine.use_gpu = use_gpu;
                    worker_engine.external_stop = Some(stop_sig.clone());
                    worker_engine.accumulator = worker_acc;
                    let mut worker_scratch = EvalScratch::new();

                    // Worker depth perturbation: odd workers search 1 deeper
                    let worker_depth = if thread_idx % 2 == 1 {
                        max_depth.saturating_add(1).min(16)
                    } else {
                        max_depth
                    };

                    let _ = worker_engine.search_best_move_with_soa(
                        &mut worker_board,
                        connectome,
                        ctx,
                        &mut worker_scratch,
                        worker_depth,
                        time_limit_ms,
                        soa,
                    );
                });
            }

            // Master thread (Thread 0) runs primary search
            let res = self.search_best_move_with_soa(board, connectome, ctx, sc, max_depth, time_limit_ms, soa);

            // Signal all workers to stop immediately
            stop_signal.store(true, Ordering::Relaxed);

            res
        })
    }

    /// Score **every** root move, for callers that need an opinion on all of
    /// them rather than just the best one.
    ///
    /// Principal variation search at the root, so the caller gets a score for
    /// every move without giving up the depth that makes those scores worth
    /// having.
    ///
    /// The best-ordered move is searched with a full window to establish alpha.
    /// The rest get a null-window probe, and only a move that beats alpha is
    /// re-searched for its exact value. A move that fails low keeps its bound,
    /// which is all either consumer needs: the softmax only has to know it is
    /// bad, and the censor veto asks whether a move sits more than
    /// `veto_margin_cp` below the best, for which an upper bound is exactly the
    /// right quantity.
    ///
    /// The first version searched **every** root move with a full window. That
    /// spreads the clock evenly over all ~40 moves instead of concentrating it
    /// on the principal variation, so a member could not get past roughly depth
    /// 2 whatever depth it was configured for. Measured against a depth-7 judge
    /// at the 1x tier: 25.4 cp lost per move against the single engine's 3.8,
    /// and identical to the centipawn at depth 3 and depth 8 -- the signature of
    /// a search that never deepened.
    ///
    #[allow(dead_code)]
    pub fn negamax(
        &mut self,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        depth: u8,
        ply: u8,
        alpha: i32,
        beta: i32,
    ) -> i32 {
        self.negamax_internal(board, connectome, ctx, sc, depth, ply, alpha, beta, true, None)
    }

    pub fn negamax_with_soa(
        &mut self,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        depth: u8,
        ply: u8,
        alpha: i32,
        beta: i32,
        soa: Option<&ConnectomeSoA>,
    ) -> i32 {
        self.negamax_internal(board, connectome, ctx, sc, depth, ply, alpha, beta, true, soa)
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax_internal(
        &mut self,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        depth: u8,
        ply: u8,
        mut alpha: i32,
        beta: i32,
        allow_null: bool,
        soa: Option<&ConnectomeSoA>,
    ) -> i32 {
        self.nodes_visited += 1;

        // Not gated on depth. The gate used to read `max_depth > 3`, so at the
        // Turbo tier -- which runs at depth 3 -- the condition was false at every
        // node and the search had no time limit at all: a 30 ms budget took a
        // measured 2,181 ms. Shallow searches need the clock more than deep ones,
        // not less.
        if self.time_check_enabled && (self.nodes_visited & TIME_CHECK_MASK) == 0 {
            if let Some(ref ext) = self.external_stop {
                if ext.load(Ordering::Relaxed) {
                    self.stop_search = true;
                    return alpha;
                }
            }
            if self.start_time.elapsed().as_millis() as u64 >= self.time_limit_ms {
                self.stop_search = true;
                return alpha;
            }
        }

        // Draw check
        if board.is_repetition() || board.halfmove_clock >= 100 {
            return 0; // Draw
        }

        // Mate distance pruning
        let mate_alpha = (-MATE_VALUE + (ply as i32)).max(alpha);
        let mate_beta = (MATE_VALUE - (ply as i32) - 1).min(beta);
        if mate_alpha >= mate_beta {
            return mate_alpha;
        }

        // Syzygy probe in endgame
        if board.occupancies[2].count_ones() <= 5 {
            if let Some(outcome) = self.syzygy.probe_wdl(board) {
                return outcome.to_centipawns();
            }
        }

        let in_check = board.in_check(board.side_to_move);
        // Check Extension: extend search by +1 ply when in check to avoid horizon effect
        let effective_depth = if in_check && ply < 48 {
            depth + 1
        } else {
            depth
        };

        if effective_depth == 0 {
            return self.qsearch(board, connectome, ctx, sc, alpha, beta, ply as usize, 0, soa);
        }

        // Transposition Table Probe with Bounds
        let original_alpha = alpha;
        let mut tt_move = None;
        if let Ok(tt) = self.transposition_table.read() {
            if let Some(entry) = tt.get(&board.zobrist_key) {
                tt_move = entry.best_move;
                if entry.depth >= effective_depth {
                    match entry.flag {
                        TTFlag::Exact => return entry.score,
                        TTFlag::LowerBound => {
                            if entry.score >= beta {
                                return entry.score;
                            }
                        }
                        TTFlag::UpperBound => {
                            if entry.score <= alpha {
                                return entry.score;
                            }
                        }
                    }
                }
            }
        }

        // Reverse Futility Pruning (Static Null Move Pruning)
        // At pre-frontier nodes (depth 1..=3), if the material advantage is so decisive
        // that even with worst SNN penalty and an RFP safety margin it exceeds beta,
        // prune the node immediately.
        let mat_white = crate::snn::connectome::material_balance(board);
        let side_mat = match board.side_to_move {
            crate::chess::Color::White => mat_white,
            crate::chess::Color::Black => -mat_white,
        };
        let max_swing = (ctx.snn_cp_clamp as i32) + 45;

        // Reverse Futility Pruning (Static Null Move Pruning)
        // At pre-frontier nodes (depth 1..=3), if the material advantage is so decisive
        // that even with worst SNN penalty and an RFP safety margin it exceeds beta,
        // prune the node immediately.
        if !in_check && ply > 0 && effective_depth <= 3 {
            let rfp_margin = (effective_depth as i32) * 120;
            if side_mat - max_swing - rfp_margin >= beta {
                return beta;
            }
        }

        // Null Move Pruning (NMP) - enabled from depth >= 5 to protect tactical acuity at depths 3-4
        if !in_check
            && allow_null
            && ply > 0
            && effective_depth >= 5
            && board.has_non_pawn_material(board.side_to_move)
        {
            // Fast-path: only evaluate SNN if position is within swing range of beta
            let static_eval = if side_mat + max_swing < beta {
                -INFINITY // cannot trigger NMP, skip SNN forward pass
            } else if side_mat - max_swing >= beta {
                beta // guaranteed >= beta without SNN forward pass
            } else {
                self.evaluate_snn(board, ctx, sc, connectome, soa).side_adjusted
            };

            if static_eval >= beta {
                let r = if effective_depth >= 6 { 3 } else { 2 };
                board.make_null_move();
                let null_score = -self.negamax_internal(
                    board,
                    connectome,
                    ctx,
                    sc,
                    effective_depth.saturating_sub(1 + r),
                    ply + 1,
                    -beta,
                    -beta + 1,
                    false,
                    soa,
                );
                board.unmake_null_move();

                if self.stop_search {
                    return alpha;
                }

                if null_score >= beta {
                    return if null_score >= MATE_VALUE - 100 {
                        beta
                    } else {
                        null_score
                    };
                }
            }
        }

        let mut legal_moves = generate_legal_moves(board);
        if legal_moves.is_empty() {
            return if in_check {
                -MATE_VALUE + (ply as i32) // Checkmate (prefer shorter mates)
            } else {
                0 // Stalemate
            };
        }

        // Depth >= 2 Mega-Batching: saturates RTX 5070 across 30x more internal nodes
        if self.use_gpu && effective_depth >= 2 && legal_moves.len() >= 3 {
            self.batch_score_moves_gpu(&mut legal_moves, board, connectome, ctx, soa);
        }
        self.order_moves(&mut legal_moves, board, connectome, &self.root_heat, ply as usize);

        let d_idx = (ply as usize).min(31);

        let mut best_score = -INFINITY;
        let mut best_move = None;
        let mut moves_searched = 0usize;

        for &m in &legal_moves {
            // Read the destination BEFORE make_move: once the move is made the
            // square holds the piece that just moved onto it, so this test would
            // report a capture for every single move. That bug used to silently
            // disable the killer and history updates at the beta cutoff below.
            let quiet = board.piece_at(m.to).is_none() && !m.is_en_passant && m.promotion.is_none();
            let board_before = board.clone();
            if !board.make_move(m) {
                continue;
            }
            if let Some(ref mut acc) = self.accumulator {
                acc.push_move(ply as usize, m, &board_before, connectome, ctx);
            }

            let gives_check = board.in_check(board.side_to_move);
            let is_killer = Some(m) == self.killer_moves[d_idx][0] || Some(m) == self.killer_moves[d_idx][1];

            moves_searched += 1;
            let next_depth = effective_depth - 1;

            let mut score;

            if moves_searched == 1 {
                // Principal Variation move: search full window
                score = -self.negamax_internal(
                    board,
                    connectome,
                    ctx,
                    sc,
                    next_depth,
                    ply + 1,
                    -beta,
                    -alpha,
                    true,
                    soa,
                );
            } else {
                // Non-PV move: Adaptive Late Move Reductions (LMR)
                let apply_lmr = moves_searched >= 4
                    && effective_depth >= 3
                    && quiet
                    && !in_check
                    && !gives_check
                    && !is_killer;

                if apply_lmr {
                    let r = if effective_depth >= 5 && moves_searched >= 8 { 2 } else { 1 };
                    let reduced_depth = next_depth.saturating_sub(r);

                    score = -self.negamax_internal(
                        board,
                        connectome,
                        ctx,
                        sc,
                        reduced_depth,
                        ply + 1,
                        -alpha - 1,
                        -alpha,
                        true,
                        soa,
                    );

                    // If reduced search failed high, re-search at full depth with zero-window
                    if score > alpha {
                        score = -self.negamax_internal(
                            board,
                            connectome,
                            ctx,
                            sc,
                            next_depth,
                            ply + 1,
                            -alpha - 1,
                            -alpha,
                            true,
                            soa,
                        );
                    }
                } else {
                    score = -self.negamax_internal(
                        board,
                        connectome,
                        ctx,
                        sc,
                        next_depth,
                        ply + 1,
                        -alpha - 1,
                        -alpha,
                        true,
                        soa,
                    );
                }

                // If zero window search failed high (and wasn't a beta cutoff), re-search with full window
                if score > alpha && score < beta {
                    score = -self.negamax_internal(
                        board,
                        connectome,
                        ctx,
                        sc,
                        next_depth,
                        ply + 1,
                        -beta,
                        -alpha,
                        true,
                        soa,
                    );
                }
            }

            board.unmake_move(m);
            if let Some(ref mut acc) = self.accumulator {
                acc.pop_move(ply as usize);
            }

            if self.stop_search {
                return alpha;
            }

            if score > best_score {
                best_score = score;
                best_move = Some(m);
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                // Beta cutoff: update Killer moves and History heuristic for quiet moves
                if quiet {
                    if self.killer_moves[d_idx][0] != Some(m) {
                        self.killer_moves[d_idx][1] = self.killer_moves[d_idx][0];
                        self.killer_moves[d_idx][0] = Some(m);
                    }
                    let from_sq = m.from.0 as usize & 63;
                    let to_sq = m.to.0 as usize & 63;
                    self.history_table[from_sq][to_sq] = self.history_table[from_sq][to_sq]
                        .saturating_add((effective_depth as i32) * (effective_depth as i32) * 16);
                }
                break; // Beta cutoff
            }
        }

        let flag = if best_score >= beta {
            TTFlag::LowerBound
        } else if best_score > original_alpha {
            TTFlag::Exact
        } else {
            TTFlag::UpperBound
        };

        if let Ok(mut tt) = self.transposition_table.write() {
            tt.insert(
                board.zobrist_key,
                TTEntry {
                    key: board.zobrist_key,
                    depth: effective_depth,
                    score: best_score,
                    flag,
                    best_move: best_move.or(tt_move),
                },
            );
        }

        best_score
    }

    pub fn quiescence(
        &mut self,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        alpha: i32,
        beta: i32,
    ) -> i32 {
        self.quiescence_with_soa(board, connectome, ctx, sc, alpha, beta, None)
    }

    pub fn quiescence_with_soa(
        &mut self,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        alpha: i32,
        beta: i32,
        soa: Option<&ConnectomeSoA>,
    ) -> i32 {
        if let Some(ref mut acc) = self.accumulator {
            acc.sync_with_board(board, connectome, ctx);
        }
        self.qsearch(board, connectome, ctx, sc, alpha, beta, 0, 0, soa)
    }

    fn qsearch(
        &mut self,
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        qply: u8,
        soa: Option<&ConnectomeSoA>,
    ) -> i32 {
        self.nodes_visited += 1;

        // Not gated on depth. The gate used to read `max_depth > 3`, so at the
        // Turbo tier -- which runs at depth 3 -- the condition was false at every
        // node and the search had no time limit at all: a 30 ms budget took a
        // measured 2,181 ms. Shallow searches need the clock more than deep ones,
        // not less.
        if self.time_check_enabled && (self.nodes_visited & TIME_CHECK_MASK) == 0 {
            if self.start_time.elapsed().as_millis() as u64 >= self.time_limit_ms {
                self.stop_search = true;
                return alpha;
            }
        }

        // Draw check
        if board.is_repetition() || board.halfmove_clock >= 100 {
            return 0;
        }

        // Syzygy probe in endgame
        if board.occupancies[2].count_ones() <= 5 {
            if let Some(outcome) = self.syzygy.probe_wdl(board) {
                return outcome.to_centipawns();
            }
        }

        let in_check = board.in_check(board.side_to_move);
        let stand_pat = if in_check {
            -INFINITY
        } else {
            // Lazy Evaluation Cutoff:
            // combine_eval = material_cp + snn_cp + cx_cp
            // |snn_cp| <= snn_cp_clamp, |cx_cp| <= 45
            // Maximum possible non-material swing is (snn_cp_clamp + 45).
            let mat_white = crate::snn::connectome::material_balance(board);
            let side_mat = match board.side_to_move {
                crate::chess::Color::White => mat_white,
                crate::chess::Color::Black => -mat_white,
            };
            let max_swing = (ctx.snn_cp_clamp as i32) + 45;

            // If even with the worst-case SNN swing side_mat is >= beta, fail-high immediately!
            if side_mat - max_swing >= beta {
                return beta;
            }

            self.evaluate_snn(board, ctx, sc, connectome, soa).side_adjusted
        };

        if !in_check {
            if stand_pat >= beta {
                return beta;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        // Bounded horizon for the capture/check cascade. Without a ply cap a
        // check chain branches over every legal evasion at every step, and at
        // ~0.31 ms per SNN forward pass that one subtree can outlast the whole
        // move budget. Past the cap a quiet node stands pat; a node in check
        // has no stand-pat value, so it fails soft with alpha.
        if qply >= QSEARCH_MAX_PLY {
            return if in_check { alpha } else { stand_pat };
        }

        let mut legal_moves = if in_check {
            generate_legal_moves(board)
        } else {
            generate_legal_captures(board)
        };
        if legal_moves.is_empty() {
            return if in_check {
                -MATE_VALUE
            } else {
                alpha
            };
        }

        self.order_moves(&mut legal_moves, board, connectome, &self.root_heat, 0);

        for &m in &legal_moves {
            if !in_check {
                // Delta pruning: even with max captured value + safety margin, cannot improve alpha
                let captured_val = if m.is_en_passant {
                    100
                } else {
                    board.piece_at(m.to).map(|p| p.piece_type.value()).unwrap_or(0)
                };
                if stand_pat + captured_val + 200 < alpha && m.promotion.is_none() {
                    continue;
                }

                // Static Exchange Evaluation (SEE) pruning: skip clearly losing captures
                if see(board, m) < 0 {
                    continue;
                }
            }

            let q_frame_idx = ply + (qply as usize) + 1;
            let board_before = board.clone();
            if !board.make_move(m) {
                continue;
            }
            if let Some(ref mut acc) = self.accumulator {
                acc.push_move(q_frame_idx, m, &board_before, connectome, ctx);
            }
            let score = -self.qsearch(board, connectome, ctx, sc, -beta, -alpha, ply, qply + 1, soa);
            board.unmake_move(m);
            if let Some(ref mut acc) = self.accumulator {
                acc.pop_move(q_frame_idx);
            }

            if self.stop_search {
                return alpha;
            }

            if score >= beta {
                return beta;
            }
            if score > alpha {
                alpha = score;
            }
        }

        alpha
    }

    fn order_moves(
        &self,
        moves: &mut [Move],
        board: &Board,
        connectome: &FlyConnectome,
        heat: &MotorHeat,
        ply: usize,
    ) {
        if moves.len() <= 1 {
            return;
        }

        let tt_move = self
            .transposition_table
            .read()
            .ok()
            .and_then(|tt| tt.probe(board.zobrist_key))
            .and_then(|e| e.best_move);
        let d_idx = ply.min(31);
        let k1 = self.killer_moves[d_idx][0];
        let k2 = self.killer_moves[d_idx][1];
        let has_quiet = moves.iter().any(|m| {
            board.piece_at(m.to).is_none() && !m.is_en_passant && m.promotion.is_none()
        });
        let ring = if has_quiet {
            Some(connectome.central_complex.compute_ring_state(board))
        } else {
            None
        };

        // Stack-allocated scores array: 0 heap allocations!
        let n = moves.len().min(128);
        let mut scores = [0i32; 128];

        for i in 0..n {
            let m = moves[i];
            if Some(m) == tt_move {
                scores[i] = 1_000_000;
                continue;
            }
            let is_capture = board.piece_at(m.to).is_some() || m.is_en_passant || m.promotion.is_some();
            if is_capture {
                let see_val = see(board, m);
                if see_val >= 0 {
                    scores[i] = 500_000 + see_val;
                } else {
                    scores[i] = -100_000 + see_val;
                }
                continue;
            }
            if Some(m) == k1 {
                scores[i] = 300_000;
                continue;
            }
            if Some(m) == k2 {
                scores[i] = 200_000;
                continue;
            }
            let from_sq = m.from.0 as usize & 63;
            let to_sq = m.to.0 as usize & 63;
            let hist = self.history_table[from_sq][to_sq];
            let snn_prior = if let Some(ref r) = ring {
                connectome.score_move_prior_with_ring(heat, &m, board, r)
            } else {
                0
            };
            scores[i] = 10_000 + hist + snn_prior;
        }

        // In-place insertion sort (descending order by score): 0 heap allocations, cache-friendly
        for i in 1..n {
            let mut j = i;
            while j > 0 && scores[j] > scores[j - 1] {
                scores.swap(j, j - 1);
                moves.swap(j, j - 1);
                j -= 1;
            }
        }
    }
}

impl Default for SearchEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snn::{BrainIO, RootCtx};

    #[test]
    fn test_search_with_lmr_and_captures() {
        let brain = BrainIO::create_default_pretrained_brain();
        let mut engine = SearchEngine::new();
        let mut ctx = RootCtx::new();
        ctx.reset();

        let mut board = Board::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3").unwrap();
        ctx.advance_from_history(&board);

        let best_move = engine.search_best_move_with_soa(
            &mut board,
            &brain,
            &ctx,
            &mut Default::default(),
            4,
            100,
            None,
        );

        assert!(best_move.is_some(), "Search with LMR returned None");
        let (mv, score) = best_move.unwrap();
        let legal = generate_legal_moves(&mut board);
        assert!(legal.contains(&mv), "Returned move {:?} is illegal", mv.to_uci());
        assert!(engine.nodes_visited > 0, "No nodes were visited");
        let _ = score;
    }
}


