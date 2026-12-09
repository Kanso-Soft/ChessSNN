use super::arbiter::{TrainingArbiter, TrainingOwner};
use super::classical_bot::ClassicalBot;
use super::mcts::MctsEngine;
use super::real_stockfish::RealStockfishUci;
use super::search::SearchEngine;
use super::tt::{FlatTranspositionTable, TTEntry, TTFlag};
use crate::chess::{generate_legal_moves, Board, Color, Move, OpeningBook};
use crate::snn::opening_memory::pack_move;
use crate::snn::{
    CentralComplex, ConnectomeSoA, EligibilityTraces, EvalScratch, FlyConnectome, OpeningEvent,
    RootCtx, StdpPlasticityEngine, CX_CP_CLAMP, OPENING_PLY_LIMIT, TOTAL_KENYON_CELLS,
};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SpeedBudgets {
    pub turbo_ms: u64,
    pub turbo_depth: u8,
    pub turbo_sims: u32,
    pub speed_50x_ms: u64,
    pub speed_50x_depth: u8,
    pub speed_50x_sims: u32,
    pub speed_10x_ms: u64,
    pub speed_10x_depth: u8,
    pub speed_10x_sims: u32,
    pub speed_1x_ms: u64,
    pub speed_1x_depth: u8,
    pub speed_1x_sims: u32,
}

impl Default for SpeedBudgets {
    fn default() -> Self {
        // `examples/bench_sims_rate.rs` measures the two MCTS routes end to end
        // on the shipped brain. The rate is a property of the position, not of the
        // machine: a crowded position runs the dense AVX2 kernel and costs
        // 0.230 ms a simulation (4.34 sims/ms), a sparse endgame on the sparse
        // kernel buys 12.5, and a tree that collapses to terminal nodes 42. The
        // ceilings below are sized on the crowded rate on purpose -- a ceiling
        // exists to stop a cheap tree running away, and should not truncate an
        // expensive one, so it must be derived from the expensive one.
        //
        // They used to be ~2.7x lower (1600 / 4000 / 9500 / 24000), derived from
        // 1.52 sims/ms measured when a leaf cost ~0.40 ms. Precomputing the dense
        // lane masks took a forward pass to ~0.215 ms and left that derivation
        // stale in the direction that matters: at the new rate turbo's 1000 ms
        // buys 4300 simulations, so the shipped 1600 cut the tree off 400 ms short
        // of its own budget, and the tier was quietly running a quarter of the
        // search it names.
        //
        // Both routes now cost the same per simulation (4.34 hybrid against 4.39
        // self-play), so "use the hybrid rate" is no longer a slower-route choice;
        // it survives because hybrid is still the slower one where the short tiers
        // live. Its root quiescence pre-pass is a ~14 ms fixed cost per search
        // rather than a per-simulation tax: at 200 simulations hybrid reads
        // 0.299 ms/sim against its own 0.230 clock-bound asymptote, while
        // self-play's 200-sim row (0.226) already sits on its asymptote.
        //
        // The milliseconds remain the authority; these are ceilings, and the
        // cheaper a position is the earlier one of them binds.
        //
        // They used to be an order of magnitude lower -- 200 / 400 / 800 / 1500 --
        // and that was justified by measurement: spending the clock made both
        // MCTS routes strictly weaker (hybrid 43.6 cp at its cap against 65.1
        // with the whole clock, self-play 56.8 against 97.1). That measurement
        // turned out to describe a bug. The prior at every node was one-hot
        // because `score_move_prior` adds 10000 to captures and the prior softmax
        // divided by 120, so extra simulations were spent escaping a bad
        // front-runner through edges ordered by index; `mcts::prior_distribution`
        // fixed it, and the same two rows now read 15.4 (hybrid, 3060 sims) and
        // 25.8 (self-play, 3648 sims) against alpha-beta's 17.1. The fixed
        // simulation ladder in `examples/strength_probe.rs` (`... anatomy`) is
        // monotone improving from 200 to 3200, which is the evidence for raising
        // these; beyond ~3700 sims it is extrapolation.
        //
        // Depth is a ceiling too, not a promise: the clock aborts any iteration and
        // the answer falls back to the last depth that finished, so the ceilings
        // stay generous to let cheap endgame positions deepen for free. The node
        // cost moved with the rest (`examples/bench_depth.rs`), which is why the
        // `ms` column and not the `depth` column is what a tier is made of.
        Self {
            turbo_ms: 1000,
            turbo_depth: 4,
            turbo_sims: 4_300,
            speed_50x_ms: 2500,
            speed_50x_depth: 5,
            speed_50x_sims: 10_800,
            speed_10x_ms: 6000,
            speed_10x_depth: 6,
            speed_10x_sims: 26_000,
            speed_1x_ms: 15000,
            speed_1x_depth: 8,
            speed_1x_sims: 65_000,
        }
    }
}

impl SpeedBudgets {
    /// Per-tier budget as `(depth, sims, ms)`.
    ///
    /// `speed` is clamped to 1..=4 rather than indexed directly: `speed_level`
    /// is a raw `AtomicU8` that other code paths can write, and an out-of-range
    /// tier must degrade to Turbo, not panic inside the game loop.
    pub fn tier(&self, speed: u8) -> (u8, u32, u64) {
        match speed {
            1 => (self.speed_1x_depth, self.speed_1x_sims, self.speed_1x_ms),
            2 => (self.speed_10x_depth, self.speed_10x_sims, self.speed_10x_ms),
            3 => (self.speed_50x_depth, self.speed_50x_sims, self.speed_50x_ms),
            _ => (self.turbo_depth, self.turbo_sims, self.turbo_ms),
        }
    }

    /// Clamp every field into a range the engine can actually honour.
    ///
    /// Applied to anything arriving from IPC or from `arena_stats.json`, which
    /// is hand-editable and therefore untrusted. A zero `ms` would make the
    /// search return before its first iteration; a large `depth` risks stack
    /// exhaustion through check extensions in `negamax`.
    pub fn sanitised(&self) -> Self {
        let d = |v: u8| v.clamp(1, 12);
        let s = |v: u32| v.clamp(1, 1_000_000);
        let m = |v: u64| v.clamp(1, 60_000);
        Self {
            turbo_ms: m(self.turbo_ms),
            turbo_depth: d(self.turbo_depth),
            turbo_sims: s(self.turbo_sims),
            speed_50x_ms: m(self.speed_50x_ms),
            speed_50x_depth: d(self.speed_50x_depth),
            speed_50x_sims: s(self.speed_50x_sims),
            speed_10x_ms: m(self.speed_10x_ms),
            speed_10x_depth: d(self.speed_10x_depth),
            speed_10x_sims: s(self.speed_10x_sims),
            speed_1x_ms: m(self.speed_1x_ms),
            speed_1x_depth: d(self.speed_1x_depth),
            speed_1x_sims: s(self.speed_1x_sims),
        }
    }
}

fn default_snn_cp_clamp() -> u32 {
    crate::snn::types::DEFAULT_SNN_CP_CLAMP
}

fn default_opening_book_enabled() -> bool {
    true
}

fn default_equal_conditions() -> bool {
    true
}

fn default_gpu_accel() -> bool {
    false
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistentArenaStats {
    pub total_games: u64,
    pub white_wins: u64,
    pub black_wins: u64,
    pub draws: u64,
    pub fly_wins: u64,
    pub stockfish_wins: u64,
    pub stockfish_elo: u32,
    pub generation: u64,
    #[serde(default = "default_auto_sleep_interval")]
    pub auto_sleep_interval: u32,
    #[serde(default)]
    pub is_nte_infused: bool,
    #[serde(default = "default_fly_search_mode")]
    pub fly_search_mode: String,
    #[serde(default = "default_snn_cp_clamp")]
    pub snn_cp_clamp: u32,
    #[serde(default = "default_opening_book_enabled")]
    pub opening_book_enabled: bool,
    #[serde(default = "default_equal_conditions")]
    pub equal_conditions: bool,
    #[serde(default = "default_gpu_accel")]
    pub gpu_accel_enabled: bool,
    #[serde(default)]
    pub speed_budgets: SpeedBudgets,
}

/// Auto-sleep defaults to 50 games for regular play.
///
/// Distillation operates on its own loop and performs automatic sleep
/// consolidation upon completion or stop.
fn default_auto_sleep_interval() -> u32 {
    50
}


#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistilledBlunder {
    pub move_number: usize,
    pub fen: String,
    pub played_uci: String,
    pub stockfish_uci: String,
    pub played_eval_cp: i32,
    pub stockfish_eval_cp: i32,
    pub eval_loss_cp: i32,
    pub explanation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostMortemDistillReport {
    pub total_moves_analyzed: usize,
    pub blunders_identified: usize,
    /// Kenyon cells actually reached by the counterfactual motor corrections.
    ///
    /// A cell owns one `(from, to)` pair out of 4096, so a correction reaches
    /// `K / 4096 ~= 0.9` cells on average and misses entirely about 42% of the
    /// time. Surfaced so that a post-mortem which corrected nothing is visible
    /// rather than silent.
    #[serde(default)]
    pub motor_cells_reinforced: u64,
    /// Blunders where the punish or the reward half reached no cell at all.
    #[serde(default)]
    pub motor_corrections_missed: usize,
    pub avg_eval_loss_cp: i32,
    pub blunders: Vec<DistilledBlunder>,
    pub new_generation: u64,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaTelemetry {
    pub is_running: bool,
    pub speed_level: u8, // 1: 1 move/s, 2: 10 moves/s, 3: 50 moves/s, 4: Turbo Max
    pub arena_mode: String, // "self_play" | "classic" | "stockfish"
    pub fly_role: String,   // "white" | "black" | "random"
    pub stockfish_elo: u32, // 1000..3600
    pub total_games: u64,
    pub white_wins: u64,
    pub black_wins: u64,
    pub draws: u64,
    pub fly_wins: u64,
    pub stockfish_wins: u64,
    pub current_fen: String,
    pub last_move_uci: Option<String>,
    pub dopamine: f32,
    #[serde(default)]
    pub octopamine: f32,
    pub active_spikes: u32,
    pub generation: u64,
    pub moves_per_sec: f32,
    pub recent_dopamine_history: Vec<f32>,
    pub active_kc_indices: Vec<u32>,
    pub real_stockfish_available: bool,
    pub auto_distill_enabled: bool,
    pub target_runs_total: u32,
    pub target_runs_remaining: u32,
    pub latest_distill_report: Option<PostMortemDistillReport>,
    #[serde(default)]
    pub auto_sleep_interval: u32,
    #[serde(default)]
    pub latest_sleep_report: Option<crate::snn::SleepReport>,
    #[serde(default = "default_fly_search_mode")]
    pub fly_search_mode: String,
    #[serde(default)]
    pub is_nte_infused: bool,
    /// Algorithm actually used for the most recent fly move. Equal to
    /// `fly_search_mode` unless that is `"auto"`, in which case it reports what
    /// the dispatcher picked.
    #[serde(default = "default_fly_search_mode")]
    pub resolved_search_mode: String,
    #[serde(default = "default_snn_cp_clamp")]
    pub snn_cp_clamp: u32,
    #[serde(default = "default_opening_book_enabled")]
    pub opening_book_enabled: bool,
    #[serde(default = "default_equal_conditions")]
    pub equal_conditions: bool,
    #[serde(default = "default_gpu_accel")]
    pub gpu_accel_enabled: bool,
    #[serde(default)]
    pub speed_budgets: SpeedBudgets,
}

fn default_fly_search_mode() -> String {
    "alphabeta".to_string()
}

/// Piece count at or below which Syzygy WDL tablebases give exact results.
pub const ENDGAME_PIECE_THRESHOLD: u32 = 5;

/// Dynamic situation-aware engine dispatcher for the `"auto"` search mode.
///
/// Chooses the search algorithm afresh on **every ply** from the board and the
/// speed tier:
///
/// 1. Blitz / fast tiers (50x and Turbo, speed >= 3) -> `alphabeta`, always.
/// 2. Endgame (<= 5 pieces) -> `mcts`: Syzygy 5-piece WDL probing makes the tree
///    search exact, which no amount of alpha-beta depth can match.
/// 3. Anything else -> `alphabeta`: ~0.33 ms a node, clock-governed at every
///    depth, and stable across four probe runs where the tree's numbers moved
///    3.4x in one fix. (A forward pass is not a node: the leaf got 2x cheaper and
///    the node rate only 1.2x, because move generation, make/unmake and
///    transposition probes are in the node too. `examples/bench_depth.rs` is the
///    number.)
///
/// A rule used to sit ahead of the endgame test and route tactical emergencies
/// -- own king in check, octopamine above 0.6, own queen attacked -- to `hybrid`,
/// on the design intent that the root safety assessment filters blunders before
/// the tree spends simulations on them. That class is now measured, and the route
/// loses at every clock: against a real Stockfish on 24 positions with the side to
/// move in check, alpha-beta gives up 43.2 centipawns a move against the tree's
/// 57.0 at 500 ms, 23.8 / 28.5 / 25.3 against 37.1 / 36.6 / 34.0 at three repeats
/// of 2000 ms, 16.5 against 46.8 at 6000 ms (worst single give-up 114 vs 273).
/// Alpha-beta improves 2.6x across that clock range while the tree is flat, so the
/// gap is not a budget problem.
///
/// The reason is in the same table's `supp` column: on check positions the safety
/// filter suppressed a mean of 0.1 root moves per position, against 0.7 on quiet
/// middlegames, so on the emergency class it decided nothing. Suppression needs a
/// candidate ~139 cp under the root's own search score, and a check offers a small
/// forced move list whose post-move values sit close together instead. Inert
/// exactly where it was built to act. (The probe's `bias_cp` for this row is
/// `root_q * 350`, a rescaled win score: read its sign, not its size.)
///
/// Its two unmeasured subclasses (acute neurohormonal level without a check,
/// queen attacked) were dropped with it and inherit rule 3. `hybrid` stays
/// selectable by name; the three rows above are what it costs there.
pub fn dispatch_auto_mode(board: &Board, speed: u8) -> &'static str {
    // At blitz time budgets the tree spends its clock on breadth the negamax gets
    // for free, and times out on the root pre-pass.
    if speed >= 3 {
        return "alphabeta";
    }

    let piece_count = board.occupancies[2].count_ones();
    if piece_count <= ENDGAME_PIECE_THRESHOLD {
        return "mcts";
    }

    "alphabeta"
}

/// The one whitelist of search modes, shared by the live setter and the loader of
/// persisted stats. They used to be two copies, and the loader's had drifted to
/// four entries without `"swarm"` -- so selecting the swarm and restarting the
/// app reverted to alpha-beta with no diagnostic, the same silent-coercion shape
/// that `test_auto_mode_is_accepted_and_persisted` was written for.
fn validated_search_mode(mode: &str) -> &'static str {
    match mode {
        "hybrid" => "hybrid",
        "mcts" => "mcts",
        "auto" => "auto",
        _ => "alphabeta",
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaMoveRecord {
    pub fen_before: String,
    pub move_uci: String,
    pub is_fly_move: bool,
    pub fly_eval_before: i32,
}

fn interruptible_sleep(duration_ms: u64, is_running: &AtomicBool) {
    let chunks = (duration_ms / 15).max(1);
    for _ in 0..chunks {
        if !is_running.load(Ordering::SeqCst) {
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
}

pub struct ArenaRunner {
    pub is_running: Arc<AtomicBool>,
    pub speed_level: Arc<AtomicU8>,
    pub arena_mode: Arc<Mutex<String>>,
    pub fly_role: Arc<Mutex<String>>,
    pub stockfish_elo: Arc<AtomicU32>,
    pub total_games: Arc<AtomicU64>,
    pub white_wins: Arc<AtomicU64>,
    pub black_wins: Arc<AtomicU64>,
    pub draws: Arc<AtomicU64>,
    pub fly_wins: Arc<AtomicU64>,
    pub stockfish_wins: Arc<AtomicU64>,
    pub connectome: Arc<Mutex<FlyConnectome>>,
    pub latest_fen: Arc<Mutex<String>>,
    pub latest_move: Arc<Mutex<Option<String>>>,
    pub latest_spikes: Arc<Mutex<Vec<u32>>>,
    pub dopamine_history: Arc<Mutex<Vec<f32>>>,
    pub last_game_records: Arc<Mutex<Vec<ArenaMoveRecord>>>,
    pub latest_dopamine: Arc<AtomicU32>,
    pub latest_octopamine: Arc<AtomicU32>,
    pub current_generation: Arc<AtomicU64>,
    pub auto_distill_enabled: Arc<AtomicBool>,
    pub target_runs_total: Arc<AtomicU32>,
    pub target_runs_remaining: Arc<AtomicU32>,
    pub latest_distill_report: Arc<Mutex<Option<PostMortemDistillReport>>>,
    pub distill_queue: Arc<Mutex<VecDeque<Vec<ArenaMoveRecord>>>>,
    pub distill_worker_active: Arc<AtomicBool>,
    pub auto_sleep_interval: Arc<AtomicU32>,
    pub latest_sleep_report: Arc<Mutex<Option<crate::snn::SleepReport>>>,
    pub fly_search_mode: Arc<Mutex<String>>,
    pub is_nte_infused: Arc<AtomicBool>,
    /// What the `"auto"` dispatcher resolved to on the most recent fly move.
    pub latest_resolved_mode: Arc<Mutex<String>>,
    /// Mirrors `DistillationTrainer::is_running`. While a massive distillation
    /// run is in flight, auto-sleep is hard-blocked: a sleep pass in the middle
    /// of distillation would regularise weights the trainer is still writing.
    pub distillation_active: Arc<AtomicBool>,
    /// Single-writer arbiter shared with every other training subsystem.
    pub arbiter: Arc<TrainingArbiter>,
    /// Cached AoSoA SIMD mirror for search evaluation acceleration.
    pub soa_cache: Arc<RwLock<Option<Arc<ConnectomeSoA>>>>,
    pub snn_cp_clamp: Arc<AtomicU32>,
    pub opening_book_enabled: Arc<AtomicBool>,
    pub equal_conditions: Arc<AtomicBool>,
    pub gpu_accel_enabled: Arc<AtomicBool>,
    pub speed_budgets: Arc<RwLock<SpeedBudgets>>,
    worker: Arc<Mutex<Option<std::thread::JoinHandle<()>>>>,
}

pub fn distill_game_records(
    records: &[ArenaMoveRecord],
    connectome_arc: &Arc<Mutex<FlyConnectome>>,
) -> PostMortemDistillReport {
    let is_real_sf = RealStockfishUci::is_available();
    let mut blunders = Vec::new();
    let mut motor_hits = 0u64;
    let mut motor_misses = 0usize;
    let mut total_loss = 0i32;
    let mut moves_analyzed = 0usize;
    let mut scratch = EvalScratch::new();
    let mut traces = EligibilityTraces::new();

    let fly_moves: Vec<(usize, &ArenaMoveRecord)> = records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.is_fly_move)
        .collect();

    for (idx, record) in fly_moves {
        moves_analyzed += 1;
        let fen = &record.fen_before;
        let mut test_board = match Board::from_fen(fen) {
            Ok(b) => b,
            Err(_) => continue,
        };

        // Query Stockfish 16.1 or Classical Bot for best move in this position
        let (sf_best_uci, sf_eval) = if is_real_sf {
            match RealStockfishUci::search_best_move(fen, 6, 60, None) {
                Ok(Some((uci, eval))) => (uci, eval),
                _ => continue,
            }
        } else {
            let mut bot = ClassicalBot::new();
            match bot.search_best_move(&mut test_board, 4, 30) {
                Some((m, score)) => (m.to_uci(), score),
                None => continue,
            }
        };

        // If played move differed from Stockfish best move, evaluate position after played move
        if record.move_uci != sf_best_uci {
            let legal = generate_legal_moves(&mut test_board);
            if let Some(played_mv) = legal.iter().find(|m| m.to_uci() == record.move_uci).copied() {
                let mut after_board = test_board.clone();
                if after_board.make_move(played_mv) {
                    let played_eval = if is_real_sf {
                        RealStockfishUci::search_best_move(&after_board.to_fen(), 4, 30, None)
                            .ok()
                            .flatten()
                            .map(|(_, ev)| -ev)
                            .unwrap_or(record.fly_eval_before)
                    } else {
                        let mut bot = ClassicalBot::new();
                        bot.search_best_move(&mut after_board, 3, 20)
                            .map(|(_, sc)| -sc)
                            .unwrap_or(record.fly_eval_before)
                    };

                    let eval_loss = sf_eval - played_eval;
                    if eval_loss >= 120 {
                        // Blunder identified!
                        // Counterfactual STDP plasticity:
                        // 1. LTD (-0.6) on blunder move
                        // 2. LTP (+1.0) on Stockfish best move
                        // 3. Dopamine reward +0.45
                        if let Some(best_mv) = legal.iter().find(|m| m.to_uci() == sf_best_uci).copied() {
                            if let Ok(mut brain) = connectome_arc.lock() {
                                // Each blunder is a standalone position replayed
                                // from its FEN, so the context is position-derived.
                                let ctx = RootCtx::for_position(&test_board);
                                brain.evaluate(&test_board, &ctx, &mut scratch);
                                let spikes: Vec<u32> = scratch.spikes.clone();
                                // Each blunder is an isolated position; credit
                                // goes to the side that was to move there.
                                let side = test_board.side_to_move;
                                traces.reset_side(side);
                                StdpPlasticityEngine::update_traces(&mut traces, side, &spikes, &scratch.claw_mask);
                                // Both halves have to land for the correction to
                                // mean anything: punishing the blunder while the
                                // reward misses teaches "do not move there" with no
                                // alternative attached.
                                let punished = StdpPlasticityEngine::reinforce_move(&mut brain, &spikes, played_mv.from.0, played_mv.to.0, -0.6);
                                let rewarded = StdpPlasticityEngine::reinforce_or_recruit_move(&mut brain, &spikes, best_mv.from.0, best_mv.to.0, 1.0);
                                motor_hits += (punished + rewarded) as u64;
                                if punished == 0 && rewarded == 0 {
                                    motor_misses += 1;
                                }
                                StdpPlasticityEngine::apply_dopamine_reward(&mut brain, &mut traces, side, 0.45, &spikes);
                                StdpPlasticityEngine::apply_bcm_homeostasis(&mut brain, &spikes);
                            }
                        }

                        let move_num = (idx / 2) + 1;
                        let explanation = match crate::i18n::current_lang() {
                            crate::i18n::AppLang::En => format!(
                                "Move {}: played {}, Stockfish GM move — {}. Eval loss: {} cp.",
                                move_num, record.move_uci, sf_best_uci, eval_loss
                            ),
                            crate::i18n::AppLang::Ru => format!(
                                "Ход {}: сыграно {}, гроссмейстерский ход Stockfish — {}. Потеря оценки: {} cp.",
                                move_num, record.move_uci, sf_best_uci, eval_loss
                            ),
                            crate::i18n::AppLang::Uk => format!(
                                "Хід {}: зіграно {}, гросмейстерський хід Stockfish — {}. Втрата оцінки: {} cp.",
                                move_num, record.move_uci, sf_best_uci, eval_loss
                            ),
                        };

                        blunders.push(DistilledBlunder {
                            move_number: move_num,
                            fen: fen.clone(),
                            played_uci: record.move_uci.clone(),
                            stockfish_uci: sf_best_uci,
                            played_eval_cp: played_eval,
                            stockfish_eval_cp: sf_eval,
                            eval_loss_cp: eval_loss,
                            explanation,
                        });
                        total_loss += eval_loss;
                    }
                }
            }
        }
    }

    let (new_gen, count) = {
        if let Ok(mut brain) = connectome_arc.lock() {
            if !blunders.is_empty() {
                brain.generation += 1;
                // Soft homeostatic sleep to stabilize weights after blunder updates
                brain.sleep_consolidation(None);
                let mbon_sum: f32 = brain.eval_mbon.weights.iter().sum();
                let mbon_mean = mbon_sum / brain.eval_mbon.weights.len().max(1) as f32;
                if mbon_mean.abs() > 1e-5 {
                    for w in brain.eval_mbon.weights.iter_mut() {
                        *w = (*w - mbon_mean).clamp(crate::snn::plasticity::WEIGHT_MIN, crate::snn::plasticity::WEIGHT_MAX);
                    }
                }
                let default_board = Board::default();
                let default_ctx = RootCtx::for_position(&default_board);
                let out = brain.evaluate(&default_board, &default_ctx, &mut scratch);
                brain.eval_mbon.bias -= out.raw_mbon;
            }
            let gen = brain.generation;
            let seq = crate::persistence::next_save_seq();
            let brain_snapshot = brain.clone();
            std::thread::spawn(move || {
                let _ = crate::persistence::save_persistent_brain_seq(&brain_snapshot, seq);
            });
            (gen, blunders.len())
        } else {
            (1, blunders.len())
        }
    };

    let avg_loss = if !blunders.is_empty() {
        total_loss / blunders.len() as i32
    } else {
        0
    };

    let message = if count > 0 {
        match crate::i18n::current_lang() {
            crate::i18n::AppLang::En => format!(
                "Stockfish 16.1 analyzed {} Fly moves and distilled {} blunders. Avg gain: +{} cp. Updated brain saved to %APPDATA% (Generation {}).",
                moves_analyzed, count, avg_loss, new_gen
            ),
            crate::i18n::AppLang::Ru => format!(
                "Stockfish 16.1 проанализировал {} ходов Мухи и дистиллировал {} зевков. Средний выигрыш: +{} cp. Обученный мозг сохранён в %APPDATA% (Поколение {}).",
                moves_analyzed, count, avg_loss, new_gen
            ),
            crate::i18n::AppLang::Uk => format!(
                "Stockfish 16.1 проаналізував {} ходів Мухи та дистилював {} грубих помилок. Середній виграш: +{} cp. Оновлений мозок збережено в %APPDATA% (Покоління {}).",
                moves_analyzed, count, avg_loss, new_gen
            ),
        }
    } else {
        match crate::i18n::current_lang() {
            crate::i18n::AppLang::En => format!(
                "Stockfish 16.1 analyzed {} Fly moves: no major blunders (>120 cp) found. Played with grandmaster accuracy!",
                moves_analyzed
            ),
            crate::i18n::AppLang::Ru => format!(
                "Stockfish 16.1 проанализировал {} ходов Мухи: грубых зевков (>120 cp) не обнаружено. Партия сыграна с гроссмейстерской точностью!",
                moves_analyzed
            ),
            crate::i18n::AppLang::Uk => format!(
                "Stockfish 16.1 проаналізував {} ходів Мухи: грубих помилок (>120 cp) не виявлено. Партія зіграна з гросмейстерською точністю!",
                moves_analyzed
            ),
        }
    };

    PostMortemDistillReport {
        total_moves_analyzed: moves_analyzed,
        blunders_identified: count,
        motor_cells_reinforced: motor_hits,
        motor_corrections_missed: motor_misses,
        avg_eval_loss_cp: avg_loss,
        blunders,
        new_generation: new_gen,
        message,
    }
}

impl ArenaRunner {
    /// `distillation_active` must be the very same `Arc` the
    /// [`crate::engine::DistillationTrainer`] flips, so that auto-sleep can be
    /// blocked for the whole duration of a massive distillation run.
    pub fn new(
        connectome: Arc<Mutex<FlyConnectome>>,
        distillation_active: Arc<AtomicBool>,
        arbiter: Arc<TrainingArbiter>,
    ) -> Self {
        let (init_dop, init_gen) = if let Ok(brain) = connectome.lock() {
            (brain.dopamine, brain.generation)
        } else {
            (0.0, 1)
        };

        Self {
            is_running: Arc::new(AtomicBool::new(false)),
            speed_level: Arc::new(AtomicU8::new(2)), // Default: 10 moves/sec
            arena_mode: Arc::new(Mutex::new("self_play".to_string())),
            fly_role: Arc::new(Mutex::new("white".to_string())),
            stockfish_elo: Arc::new(AtomicU32::new(1000)),
            total_games: Arc::new(AtomicU64::new(0)),
            white_wins: Arc::new(AtomicU64::new(0)),
            black_wins: Arc::new(AtomicU64::new(0)),
            draws: Arc::new(AtomicU64::new(0)),
            fly_wins: Arc::new(AtomicU64::new(0)),
            stockfish_wins: Arc::new(AtomicU64::new(0)),
            connectome,
            latest_fen: Arc::new(Mutex::new(Board::default().to_fen())),
            latest_move: Arc::new(Mutex::new(None)),
            latest_spikes: Arc::new(Mutex::new(Vec::new())),
            dopamine_history: Arc::new(Mutex::new(vec![0.0; 50])),
            last_game_records: Arc::new(Mutex::new(Vec::new())),
            latest_dopamine: Arc::new(AtomicU32::new(init_dop.to_bits())),
            latest_octopamine: Arc::new(AtomicU32::new(0)),
            current_generation: Arc::new(AtomicU64::new(init_gen)),
            auto_distill_enabled: Arc::new(AtomicBool::new(true)),
            target_runs_total: Arc::new(AtomicU32::new(0)),
            target_runs_remaining: Arc::new(AtomicU32::new(0)),
            latest_distill_report: Arc::new(Mutex::new(None)),
            distill_queue: Arc::new(Mutex::new(VecDeque::new())),
            distill_worker_active: Arc::new(AtomicBool::new(false)),
            auto_sleep_interval: Arc::new(AtomicU32::new(50)),
            latest_sleep_report: Arc::new(Mutex::new(None)),
            fly_search_mode: Arc::new(Mutex::new("alphabeta".to_string())),
            is_nte_infused: Arc::new(AtomicBool::new(false)),
            latest_resolved_mode: Arc::new(Mutex::new("alphabeta".to_string())),
            distillation_active,
            arbiter,
            soa_cache: Arc::new(RwLock::new(None)),
            snn_cp_clamp: Arc::new(AtomicU32::new(crate::snn::types::DEFAULT_SNN_CP_CLAMP)),
            opening_book_enabled: Arc::new(AtomicBool::new(true)),
            equal_conditions: Arc::new(AtomicBool::new(true)),
            gpu_accel_enabled: Arc::new(AtomicBool::new(crate::snn::wgpu_engine::get_gpu_engine().is_some())),
            speed_budgets: Arc::new(RwLock::new(SpeedBudgets::default())),
            worker: Arc::new(Mutex::new(None)),
        }
    }

    /// Obtains a fresh `Arc<ConnectomeSoA>` mirror, rebuilding it only when the
    /// connectome's generation or game count has changed.
    pub fn acquire_soa(&self, brain: &FlyConnectome) -> Arc<ConnectomeSoA> {
        Self::acquire_cached_soa(&self.soa_cache, brain)
    }

    /// Internal static helper allowing background runner threads to acquire/refresh SoA.
    pub fn acquire_cached_soa(
        cache: &Arc<RwLock<Option<Arc<ConnectomeSoA>>>>,
        brain: &FlyConnectome,
    ) -> Arc<ConnectomeSoA> {
        if let Ok(guard) = cache.read() {
            if let Some(ref soa) = *guard {
                if !soa.is_stale_for(brain) {
                    return Arc::clone(soa);
                }
            }
        }
        let mut guard = cache.write().unwrap();
        if let Some(ref soa) = *guard {
            if !soa.is_stale_for(brain) {
                return Arc::clone(soa);
            }
        }
        let fresh = Arc::new(ConnectomeSoA::from_connectome(brain));
        *guard = Some(Arc::clone(&fresh));
        fresh
    }

    /// Accepted values: `"alphabeta"`, `"hybrid"`, `"mcts"`, `"swarm"`, `"auto"`.
    /// Anything else falls back to `"alphabeta"`.
    pub fn set_fly_search_mode(&self, mode: &str) {
        *self.fly_search_mode.lock().unwrap() = validated_search_mode(mode).to_string();
    }

    pub fn get_fly_search_mode(&self) -> String {
        self.fly_search_mode.lock().unwrap().clone()
    }

    pub fn get_last_game_records(&self) -> Vec<ArenaMoveRecord> {
        self.last_game_records.lock().unwrap().clone()
    }

    pub fn push_distillation_telemetry(
        &self,
        dopamine: f32,
        octopamine: f32,
        generation: u64,
        spikes: Vec<u32>,
        fen: Option<String>,
    ) {
        self.latest_dopamine.store(dopamine.to_bits(), Ordering::Relaxed);
        self.latest_octopamine.store(octopamine.to_bits(), Ordering::Relaxed);
        self.current_generation.store(generation, Ordering::Relaxed);
        if let Ok(mut spk) = self.latest_spikes.lock() {
            *spk = spikes;
        }
        if let Some(f) = fen {
            if let Ok(mut curr_fen) = self.latest_fen.lock() {
                *curr_fen = f;
            }
        }
        if let Ok(mut hist) = self.dopamine_history.lock() {
            if hist.len() >= 60 {
                hist.remove(0);
            }
            hist.push(dopamine);
        }
    }

    pub fn set_auto_distill(&self, enabled: bool) {
        self.auto_distill_enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn set_auto_sleep_interval(&self, interval: u32) {
        self.auto_sleep_interval.store(interval, Ordering::SeqCst);
    }

    pub fn set_target_runs(&self, runs: u32) {
        self.target_runs_total.store(runs, Ordering::SeqCst);
        self.target_runs_remaining.store(runs, Ordering::SeqCst);
    }

    pub fn set_snn_cp_clamp(&self, clamp_cp: u32) -> u32 {
        let val = clamp_cp.clamp(
            crate::snn::types::SNN_CP_CLAMP_MIN,
            crate::snn::types::SNN_CP_CLAMP_MAX,
        );
        self.snn_cp_clamp.store(val, Ordering::Relaxed);
        crate::snn::types::set_global_snn_cp_clamp(val);
        val
    }

    pub fn get_snn_cp_clamp(&self) -> u32 {
        self.snn_cp_clamp.load(Ordering::Relaxed)
    }

    pub fn reset_snn_cp_clamp(&self) -> u32 {
        self.set_snn_cp_clamp(crate::snn::types::DEFAULT_SNN_CP_CLAMP)
    }

    pub fn set_opening_book_enabled(&self, enabled: bool) -> bool {
        self.opening_book_enabled.store(enabled, Ordering::Relaxed);
        enabled
    }

    pub fn get_opening_book_enabled(&self) -> bool {
        self.opening_book_enabled.load(Ordering::Relaxed)
    }

    pub fn set_equal_conditions(&self, enabled: bool) -> bool {
        self.equal_conditions.store(enabled, Ordering::Relaxed);
        enabled
    }

    pub fn get_equal_conditions(&self) -> bool {
        self.equal_conditions.load(Ordering::Relaxed)
    }

    pub fn set_gpu_accel(&self, enabled: bool) -> bool {
        self.gpu_accel_enabled.store(enabled, Ordering::Relaxed);
        enabled
    }

    pub fn get_gpu_accel(&self) -> bool {
        self.gpu_accel_enabled.load(Ordering::Relaxed)
    }

    /// Store `budgets` after clamping, and return what was actually stored so
    /// the UI can adopt the effective value instead of its optimistic one.
    pub fn set_speed_budgets(&self, budgets: SpeedBudgets) -> SpeedBudgets {
        let clean = budgets.sanitised();
        let mut guard = self.speed_budgets.write().unwrap();
        *guard = clean.clone();
        clean
    }

    pub fn get_speed_budgets(&self) -> SpeedBudgets {
        self.speed_budgets.read().unwrap().clone()
    }

    pub fn reset_speed_budgets(&self) -> SpeedBudgets {
        let def = SpeedBudgets::default();
        let mut guard = self.speed_budgets.write().unwrap();
        *guard = def.clone();
        def
    }

    /// Enqueue a completed game for asynchronous Stockfish post-mortem review (FIFO).
    ///
    /// Guarantees that at most ONE dedicated background worker thread and at most
    /// ONE `stockfish.exe` process is active in the system at any given moment.
    /// Games queue up and are processed sequentially, applying STDP updates without
    /// dropping games or blocking the live arena board.
    pub fn enqueue_game_for_distillation(
        queue: &Arc<Mutex<VecDeque<Vec<ArenaMoveRecord>>>>,
        worker_active: &Arc<AtomicBool>,
        game_records: Vec<ArenaMoveRecord>,
        connectome: &Arc<Mutex<FlyConnectome>>,
        latest_report: &Arc<Mutex<Option<PostMortemDistillReport>>>,
    ) {
        if game_records.is_empty() {
            return;
        }
        {
            let mut q = queue.lock().unwrap();
            // Cap queue at 100 games to avoid unbounded memory accumulation
            if q.len() >= 100 {
                q.pop_front();
            }
            q.push_back(game_records);
        }

        // If worker is not currently running, spawn a dedicated single-flight consumer
        if !worker_active.swap(true, Ordering::SeqCst) {
            let q_arc = Arc::clone(queue);
            let worker_flag = Arc::clone(worker_active);
            let brain_arc = Arc::clone(connectome);
            let rep_arc = Arc::clone(latest_report);

            let _ = std::thread::Builder::new()
                .name("arena-distill-queue-worker".into())
                .spawn(move || {
                    loop {
                        let maybe_records = {
                            let mut q = q_arc.lock().unwrap();
                            q.pop_front()
                        };

                        match maybe_records {
                            Some(records) => {
                                let report = distill_game_records(&records, &brain_arc);
                                if let Ok(mut rep_lock) = rep_arc.lock() {
                                    *rep_lock = Some(report);
                                }
                            }
                            None => {
                                // Queue is completely drained; release worker flag and exit cleanly
                                worker_flag.store(false, Ordering::SeqCst);
                                // Double check if anything was queued just as we stored false
                                let recheck_empty = q_arc.lock().unwrap().is_empty();
                                if recheck_empty || worker_flag.swap(true, Ordering::SeqCst) {
                                    break;
                                }
                            }
                        }
                    }
                });
        }
    }

    /// Start the arena training session.
    ///
    /// Fails if another subsystem currently owns the connectome. The claim is
    /// held by the worker thread for the whole session and released when the
    /// loop exits, so nothing else can interleave weight updates with the arena.
    pub fn start(
        &self,
        mode: Option<String>,
        fly_role: Option<String>,
        target_runs: Option<u32>,
    ) -> Result<(), TrainingOwner> {
        if let Some(m) = mode {
            *self.arena_mode.lock().unwrap() = m;
        }
        if let Some(r) = fly_role {
            *self.fly_role.lock().unwrap() = r;
        }
        if let Some(runs) = target_runs {
            self.target_runs_total.store(runs, Ordering::SeqCst);
            self.target_runs_remaining.store(runs, Ordering::SeqCst);
        }

        if self.is_running.load(Ordering::SeqCst) {
            return Ok(()); // Already running
        }

        // Claim exclusive write access BEFORE flipping is_running, so a refused
        // start leaves no trace of having tried.
        let claim = self.arbiter.try_acquire(TrainingOwner::Arena)?;
        self.is_running.store(true, Ordering::SeqCst);

        let is_running = self.is_running.clone();
        let speed_level = self.speed_level.clone();
        let arena_mode = self.arena_mode.clone();
        let fly_role = self.fly_role.clone();
        let total_games = self.total_games.clone();
        let white_wins = self.white_wins.clone();
        let black_wins = self.black_wins.clone();
        let draws = self.draws.clone();
        let fly_wins = self.fly_wins.clone();
        let stockfish_wins = self.stockfish_wins.clone();
        let stockfish_elo = self.stockfish_elo.clone();
        let connectome_arc = self.connectome.clone();
        let latest_fen = self.latest_fen.clone();
        let latest_move = self.latest_move.clone();
        let latest_spikes = self.latest_spikes.clone();
        let dopamine_hist = self.dopamine_history.clone();
        let last_game_records = self.last_game_records.clone();
        let latest_dopamine = self.latest_dopamine.clone();
        let latest_octopamine = self.latest_octopamine.clone();
        let current_generation = self.current_generation.clone();
        let auto_distill_enabled = self.auto_distill_enabled.clone();
        let target_runs_total = self.target_runs_total.clone();
        let target_runs_remaining = self.target_runs_remaining.clone();
        let latest_distill_report = self.latest_distill_report.clone();
        let distill_queue = self.distill_queue.clone();
        let distill_worker_active = self.distill_worker_active.clone();
        let auto_sleep_interval = self.auto_sleep_interval.clone();
        let latest_sleep_report = self.latest_sleep_report.clone();

        let fly_search_mode = self.fly_search_mode.clone();
        let is_nte_infused = self.is_nte_infused.clone();
        let latest_resolved_mode = self.latest_resolved_mode.clone();
        let distillation_active = self.distillation_active.clone();
        let soa_cache = self.soa_cache.clone();
        let snn_cp_clamp = self.snn_cp_clamp.clone();
        let opening_book_enabled = self.opening_book_enabled.clone();
        let equal_conditions = self.equal_conditions.clone();
        let gpu_accel_enabled = self.gpu_accel_enabled.clone();
        let speed_budgets_arc = self.speed_budgets.clone();

        let handle = std::thread::spawn(move || {
            // Exclusive write claim, released automatically when this thread returns.
            let _claim = claim;
            // Set thread priority on Windows
            #[cfg(windows)]
            unsafe {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }

            let mut fly_search_engine = SearchEngine::new();
            let mut mcts_engine = MctsEngine::new();
            let mut classical_engine = ClassicalBot::new();
            let mut rng = rand::thread_rng();
            // One scratch buffer and one context for the whole arena thread.
            // `EvalScratch` holds ~1.3 MB that used to be re-allocated on every
            // single `evaluate()` call.
            let mut scratch = EvalScratch::new();
            let mut ctx = RootCtx::new();
            // Per-colour eligibility for this arena thread. In self-play both
            // sides are driven by the same connectome, so a shared track would
            // credit winner and loser identically and cancel the signal.
            let mut traces = EligibilityTraces::new();

            while is_running.load(Ordering::SeqCst) {
                let current_mode = arena_mode.lock().unwrap().clone();
                let current_role = fly_role.lock().unwrap().clone();
                // Read once per game, not per ply. Flipping the book mid-opening
                // would produce a half-book line that is neither reproducible nor
                // cleanly creditable by `reinforce_line`.
                let book_on = opening_book_enabled.load(Ordering::Relaxed);

                let is_opponent_mode = current_mode == "stockfish" || current_mode == "classic";
                let fly_color = if is_opponent_mode {
                    match current_role.as_str() {
                        "white" => Color::White,
                        "black" => Color::Black,
                        _ => {
                            if rng.gen_bool(0.5) {
                                Color::White
                            } else {
                                Color::Black
                            }
                        }
                    }
                } else {
                    Color::White
                };

                let mut board = Board::default();
                {
                    let mut brain = connectome_arc.lock().unwrap();
                    StdpPlasticityEngine::reset_traces(&mut brain, &mut traces);
                }
                let mut game_over = false;
                let mut outcome = 0i8;
                let mut game_moves = 0u32;
                let mut current_game_history: Vec<ArenaMoveRecord> = Vec::with_capacity(120);
                // Opening decisions for the Central Complex ring memory.
                let mut opening_line: Vec<OpeningEvent> = Vec::with_capacity(32);

                // Evaluation context for this game. Advanced exactly once per
                // real ply; read-only inside every search (FM-1 invariant).
                ctx.reset();
                ctx.advance_from_history(&board);

                let mut eval_white_prev = {
                    let brain = connectome_arc.lock().unwrap();
                    brain.evaluate(&board, &ctx, &mut scratch).cp
                };

                while is_running.load(Ordering::SeqCst) && !game_over && game_moves < 160 {
                    let side = board.side_to_move;
                    let speed = speed_level.load(Ordering::Relaxed);
                    // One snapshot per ply: every budget used to pick this move
                    // comes from the same consistent set of values.
                    let (tier_depth, tier_sims, tier_ms) = speed_budgets_arc
                        .read()
                        .map(|b| b.tier(speed))
                        .unwrap_or_else(|p| p.into_inner().tier(speed));
                    let fen_before = board.to_fen();
                    let fly_eval_before = match side {
                        Color::White => eval_white_prev,
                        Color::Black => -eval_white_prev,
                    };

                    // 1. Generate legal moves
                    let legal = generate_legal_moves(&mut board);
                    if legal.is_empty() {
                        game_over = true;
                        if board.in_check(board.side_to_move) {
                            outcome = match side {
                                Color::White => -1, // White checkmated -> Black wins
                                Color::Black => 1,  // Black checkmated -> White wins
                            };
                        } else {
                            outcome = 0; // Stalemate
                        }
                        break;
                    }

                    // 2. Determine who moves: Fly or Opponent (Real Stockfish / Classical Bot)
                    let is_fly_turn = !is_opponent_mode || side == fly_color;

                    let selected_move = if is_fly_turn {
                        // Snapshot, then release. The search only ever reads the
                        // connectome, but holding the mutex across it pinned
                        // every other consumer behind one move: the post-mortem
                        // distillation worker, `auto_save_state`, and the swarm
                        // panel all lock the same mutex, and at the 1x tier a
                        // move takes 350 ms. The clone costs 0.7 ms measured, so
                        // the trade is ~500:1 in the arena's favour.
                        //
                        // Semantics are unchanged: the snapshot is taken at the
                        // start of the ply, so everything plasticity wrote up to
                        // the previous ply is visible, exactly as before.
                        let (brain, soa) = {
                            let guard = connectome_arc.lock().unwrap();
                            let soa = Self::acquire_cached_soa(&soa_cache, &guard);
                            (guard.clone(), soa)
                        };

                        // 1. Probe Grandmaster Opening Book (0.00 ms instant GM move)
                        let book_move = if book_on && game_moves < 16 {
                            OpeningBook::probe(&mut board)
                        } else {
                            None
                        };

                        if let Some(bm) = book_move {
                            *latest_resolved_mode.lock().unwrap() = "book".to_string();
                            Some(bm)
                        } else {
                            let requested = fly_search_mode.lock().unwrap().clone();

                            // "auto": pick the algorithm from the live situation.
                            let active_search: &str = if requested == "auto" {
                                dispatch_auto_mode(&board, speed)
                            } else {
                                match requested.as_str() {
                                    "hybrid" => "hybrid",
                                    "mcts" => "mcts",
                                    _ => "alphabeta",
                                }
                            };
                            *latest_resolved_mode.lock().unwrap() = active_search.to_string();

                            match active_search {
                                "hybrid" => {
                                    // Hybrid Search: soft root safety filter + MCTS PUCT with AVX2 SoA
                                    let (mut max_sims, mut time_budget): (u32, u64) =
                                        (tier_sims, tier_ms);

                                    if ctx.octopamine > 0.4 {
                                        let octo_boost = 1.0 + ctx.octopamine;
                                        max_sims = (max_sims as f32 * octo_boost) as u32;
                                        time_budget = (time_budget as f32 * octo_boost) as u64;
                                        if speed >= 3 {
                                            time_budget = time_budget.max(tier_ms);
                                            max_sims = max_sims.max(tier_sims);
                                        }
                                    }

                                    let hybrid_res = mcts_engine.search_best_move_hybrid_with_soa(
                                        &mut board,
                                        &brain,
                                        &ctx,
                                        &mut scratch,
                                        max_sims,
                                        time_budget,
                                        &mut fly_search_engine,
                                        Some(&*soa),
                                    );
                                    hybrid_res.map(|r| r.0).or_else(|| {
                                        fly_search_engine
                                            .search_best_move_with_soa(&mut board, &brain, &ctx, &mut scratch, 3, time_budget, Some(&*soa))
                                            .map(|r| r.0)
                                    }).or_else(|| legal.first().copied())
                                },
                                "mcts" => {
                                    // Pure MCTS PUCT Search with Syzygy 5-Piece Endgame Tablebases & AVX2 SoA
                                    let (mut max_sims, mut time_budget): (u32, u64) =
                                        (tier_sims, tier_ms);

                                    if ctx.octopamine > 0.4 {
                                        let octo_boost = 1.0 + ctx.octopamine;
                                        max_sims = (max_sims as f32 * octo_boost) as u32;
                                        time_budget = (time_budget as f32 * octo_boost) as u64;
                                    }

                                    let mcts_res = mcts_engine.search_best_move_with_soa(
                                        &mut board,
                                        &brain,
                                        &ctx,
                                        &mut scratch,
                                        max_sims,
                                        time_budget,
                                        Some(&*soa),
                                    );
                                    mcts_res.map(|r| r.0).or_else(|| {
                                        fly_search_engine
                                            .search_best_move_with_soa(&mut board, &brain, &ctx, &mut scratch, 3, time_budget, Some(&*soa))
                                            .map(|r| r.0)
                                    }).or_else(|| legal.first().copied())
                                },
                                _ => {
                                    // "alphabeta": Fast, deterministic Alpha-Beta with Quiescence
                                    // Speed 4 (Turbo): Depth 3, 30ms — razor-sharp tactical advantage (Depth 3 tactical acuity)
                                    // Speed 3 (50x): Depth 4, 60ms
                                    // Speed 2 (10x): Depth 6, 150ms
                                    // Speed 1 (1x):  Depth 8, 350ms
                                    let (depth, time_budget) = (tier_depth, tier_ms);
                                    let num_smp_threads = std::thread::available_parallelism()
                                        .map(|n| n.get())
                                        .unwrap_or(4)
                                        .clamp(2, 8);
                                    fly_search_engine.use_gpu = gpu_accel_enabled.load(Ordering::Relaxed);
                                    fly_search_engine
                                        .search_best_move_lazy_smp(&mut board, &brain, &ctx, &mut scratch, depth, time_budget, Some(&*soa), num_smp_threads)
                                        .map(|r| r.0)
                                        .or_else(|| legal.first().copied())
                                }
                            }
                        }
                    } else {
                        let is_gpu = gpu_accel_enabled.load(Ordering::Relaxed);
                        let stop_ponder = Arc::new(AtomicBool::new(false));
                        let ponder_handle = if is_gpu {
                            let p_board = board.clone();
                            let p_connectome = connectome_arc.clone();
                            let p_ctx = ctx.clone();
                            let p_tt = fly_search_engine.transposition_table.clone();
                            let p_stop = stop_ponder.clone();
                            Some(std::thread::spawn(move || {
                                ponder_with_gpu(&p_board, &p_connectome, &p_ctx, &p_tt, &p_stop);
                            }))
                        } else {
                            None
                        };

                        let target_elo = stockfish_elo.load(Ordering::Relaxed);
                        let is_real_sf = current_mode == "stockfish" && RealStockfishUci::is_available();
                        let is_equal = equal_conditions.load(Ordering::Relaxed);

                        let selected = if is_real_sf {
                            // Real Stockfish 16.1 UCI execution
                            let (sf_depth, sf_time) = if is_equal {
                                (tier_depth, tier_ms)
                            } else {
                                match speed {
                                    1 => (6, 150),
                                    2 => (4, 40),
                                    3 => (2, 10),
                                    4 => (1, 2),
                                    _ => (1, 2),
                                }
                            };
                            let sf_res = RealStockfishUci::search_best_move(
                                &board.to_fen(),
                                sf_depth,
                                sf_time,
                                Some(target_elo),
                            );
                            let parsed = sf_res.ok().flatten().and_then(|(uci, _)| {
                                legal.iter().find(|m| m.to_uci() == uci).copied()
                            });
                            parsed.or_else(|| legal.first().copied())
                        } else {
                            // Classical Handcrafted Minimax Bot
                            let (sf_depth, sf_time) = if is_equal {
                                (tier_depth, tier_ms)
                            } else {
                                match target_elo {
                                    elo if elo <= 1000 => (1, 2),
                                    elo if elo <= 1400 => (2, 10),
                                    elo if elo <= 1800 => (3, 40),
                                    elo if elo <= 2400 => (5, 120),
                                    _ => (7, 300),
                                }
                            };
                            let res = classical_engine.search_best_move(&mut board, sf_depth, sf_time);
                            res.map(|r| r.0).or_else(|| legal.first().copied())
                        };

                        if let Some(handle) = ponder_handle {
                            stop_ponder.store(true, Ordering::Relaxed);
                            let _ = handle.join();
                        }

                        selected
                    };

                    match selected_move {
                        Some(m) => {
                            let uci = m.to_uci();
                            if game_moves < OPENING_PLY_LIMIT {
                                opening_line.push(OpeningEvent {
                                    key: board.zobrist_key,
                                    packed_move: pack_move(m),
                                    skeleton: CentralComplex::classify_pawn_skeleton(&board),
                                    side,
                                });
                            }
                            current_game_history.push(ArenaMoveRecord {
                                fen_before,
                                move_uci: uci.clone(),
                                is_fly_move: is_fly_turn,
                                fly_eval_before,
                            });
                            *last_game_records.lock().unwrap() = current_game_history.clone();
                            // Capture root spikes and claw mask of state S_t BEFORE making the move
                            let (fly_root_spikes, fly_root_claw_mask) = if is_fly_turn {
                                let brain = connectome_arc.lock().unwrap();
                                let _ = brain.evaluate(&board, &ctx, &mut scratch);
                                (scratch.spikes.clone(), scratch.claw_mask.to_vec())
                            } else {
                                (Vec::new(), Vec::new())
                            };

                            board.make_move(m);
                            game_moves += 1;

                            // 3. Advance the frozen context by exactly one real
                            //    ply, then run the forward pass & TD-Dopamine.
                            ctx.advance_from_history(&board);

                            let (curr_eval_white, spikes) = {
                                let mut brain = connectome_arc.lock().unwrap();
                                let out = brain.evaluate(&board, &ctx, &mut scratch);
                                let spikes: Vec<u32> = scratch.spikes.clone();
                                let curr_eval_white = out.cp;
                                brain.octopamine = ctx.octopamine;

                                // Progress from the perspective of the side that just moved 'm':
                                let move_delta = match side {
                                    Color::White => curr_eval_white - eval_white_prev,
                                    Color::Black => eval_white_prev - curr_eval_white,
                                };

                                // TD-Reward for Fly:
                                if is_fly_turn {
                                    let step_dopamine = ((move_delta as f32) / 200.0).clamp(-0.6, 0.6);
                                    // `side` is the colour that just played `m`,
                                    // so the credit lands on its own track on the spikes of S_t where the decision was made!
                                    StdpPlasticityEngine::update_traces(&mut traces, side, &fly_root_spikes, &fly_root_claw_mask);
                                    StdpPlasticityEngine::apply_bcm_homeostasis(&mut brain, &fly_root_spikes);
                                    if step_dopamine.abs() > 0.02 {
                                        StdpPlasticityEngine::apply_dopamine_reward(&mut brain, &mut traces, side, step_dopamine * 0.25, &fly_root_spikes);
                                        let _ = StdpPlasticityEngine::reinforce_move(&mut brain, &fly_root_spikes, m.from.0, m.to.0, step_dopamine * 0.35);
                                    }
                                } else {
                                    // Opponent (Stockfish) moved:
                                    // If opponent gained, Fly experienced tactical damage
                                    let fly_loss = -move_delta;
                                    if fly_loss < -50 {
                                        let stress = ((fly_loss as f32) / 300.0).clamp(-0.4, 0.0);
                                        brain.dopamine = (brain.dopamine * 0.7) + (stress * 0.3);
                                    }
                                }

                                latest_dopamine.store(brain.dopamine.to_bits(), Ordering::Relaxed);
                                latest_octopamine.store(ctx.octopamine.to_bits(), Ordering::Relaxed);
                                current_generation.store(brain.generation, Ordering::Relaxed);

                                {
                                    let mut hist = dopamine_hist.lock().unwrap();
                                    if hist.len() >= 60 {
                                        hist.remove(0);
                                    }
                                    hist.push(brain.dopamine);
                                }

                                (curr_eval_white, spikes)
                            };

                            eval_white_prev = curr_eval_white;

                            // Update latest UI state
                            *latest_fen.lock().unwrap() = board.to_fen();
                            *latest_move.lock().unwrap() = Some(uci);
                            *latest_spikes.lock().unwrap() = spikes;

                            // Sleep according to speed level (interruptible so Pause is instantaneous)
                            match speed {
                                1 => interruptible_sleep(700, &is_running),
                                2 => interruptible_sleep(70, &is_running),
                                3 => interruptible_sleep(12, &is_running),
                                _ => {} // Turbo
                            }

                            // Check dynamic game termination / material adjudication
                            if board.halfmove_clock >= 50 || board.is_repetition() {
                                game_over = true;
                                outcome = 0; // FIDE rule: repetition / 50-move rule is a draw
                            } else if game_moves >= 60 {
                                let mat = crate::snn::material_balance(&board);
                                if mat.abs() >= 600 {
                                    game_over = true;
                                    outcome = if mat > 0 { 1 } else { -1 };
                                }
                            }
                        }
                        None => {
                            game_over = true;
                        }
                    }
                }

                // If match was interrupted by Pause, do not record incomplete match or award bogus rewards
                if !is_running.load(Ordering::SeqCst) {
                    break;
                }

                // If game reached max moves without checkmate, adjudicate by objective material balance
                if !game_over || outcome == 0 {
                    let mat = crate::snn::material_balance(&board);
                    if mat >= 200 {
                        outcome = 1;
                    } else if mat <= -200 {
                        outcome = -1;
                    }
                }

                // 4. Game finished: record score & apply final STDP reinforcement
                total_games.fetch_add(1, Ordering::SeqCst);
                match outcome {
                    1 => {
                        white_wins.fetch_add(1, Ordering::Relaxed);
                    }
                    -1 => {
                        black_wins.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        draws.fetch_add(1, Ordering::Relaxed);
                    }
                }

                // Update fly vs opponent scoreboard
                let final_reward = if is_opponent_mode {
                    let fly_won = (outcome == 1 && fly_color == Color::White)
                        || (outcome == -1 && fly_color == Color::Black);
                    let sf_won = (outcome == 1 && fly_color == Color::Black)
                        || (outcome == -1 && fly_color == Color::White);

                    if fly_won {
                        fly_wins.fetch_add(1, Ordering::Relaxed);
                        1.0
                    } else if sf_won {
                        stockfish_wins.fetch_add(1, Ordering::Relaxed);
                        // Negative reinforcement for loss, scaled by game duration
                        // Resisting for 40+ moves against strong engine: mild penalty -0.15
                        // Moderate resistance (25+ moves): -0.35
                        // Quick loss (<25 moves): -0.65
                        if game_moves >= 40 {
                            -0.15
                        } else if game_moves >= 25 {
                            -0.35
                        } else {
                            -0.65
                        }
                    } else {
                        // Draw against opponent is a major triumph!
                        0.60
                    }
                } else {
                    // Self-play outcome
                    match outcome {
                        1 => 0.9,
                        -1 => -0.9,
                        _ => 0.05,
                    }
                };

                {
                    let mut brain = connectome_arc.lock().unwrap();
                    brain.games_played += 1;
                    brain.generation = (brain.games_played / 3) + 1;
                    // Terminal credit is applied to the spike set of the final
                    // position the fly actually evaluated.
                    // Ring memory: credit the opening line with the result.
                    // `outcome` is already from White's perspective, and a draw
                    // teaches nothing about whether the line was good.
                    let z = match outcome {
                        1 => 1.0f32,
                        -1 => -1.0f32,
                        _ => 0.0f32,
                    };
                    brain.central_complex.opening_memory.reinforce_line(
                        &opening_line,
                        z,
                        crate::engine::selfplay::ledger::OPENING_CREDIT_DISCOUNT,
                    );

                    let terminal_spikes: Vec<u32> = scratch.spikes.clone();
                    let last_side = board.side_to_move;

                    if is_opponent_mode {
                        // The fly played a single colour; only that track was tagged.
                        StdpPlasticityEngine::apply_dopamine_reward(
                            &mut brain, &mut traces, fly_color, final_reward, &terminal_spikes,
                        );
                    } else {
                        // Self-play: the terminal outcome must be strictly
                        // zero-sum. Every game produces exactly one winner and
                        // one loser, so routing it through the 1.6x PPL1
                        // asymmetry would bias each game by (1.0 - 1.6)/2 = -0.3
                        // regardless of how either side played, dragging the
                        // whole population toward the negative clamp.
                        // `final_reward` is already White-perspective; a draw is
                        // symmetric for both sides.
                        let (w_reward, b_reward) = if outcome == 0 {
                            (final_reward, final_reward)
                        } else {
                            (final_reward, -final_reward)
                        };
                        // The readout and motor heads are credited once, on the
                        // side that was to move in the final position.
                        let empty: [u32; 0] = [];
                        let (w_spikes, b_spikes): (&[u32], &[u32]) = if last_side == Color::White {
                            (&terminal_spikes, &empty)
                        } else {
                            (&empty, &terminal_spikes)
                        };
                        StdpPlasticityEngine::apply_symmetric_reward(
                            &mut brain, &mut traces, Color::White, w_reward, w_spikes,
                        );
                        StdpPlasticityEngine::apply_symmetric_reward(
                            &mut brain, &mut traces, Color::Black, b_reward, b_spikes,
                        );
                    }

                    // Auto-Sleep Consolidation check (every N games).
                    //
                    // Two guards: the interval must be explicitly enabled (it
                    // defaults to 0 = off), and no distillation may be running.
                    let sleep_interval = auto_sleep_interval.load(Ordering::Relaxed);
                    let distilling = distillation_active.load(Ordering::Relaxed);
                    if sleep_interval > 0
                        && !distilling
                        && (brain.games_played % sleep_interval as u64 == 0)
                    {
                        let rep = brain.sleep_consolidation(Some(&mut traces));
                        if let Ok(mut lock) = latest_sleep_report.lock() {
                            *lock = Some(rep);
                        }
                    }

                    latest_dopamine.store(brain.dopamine.to_bits(), Ordering::Relaxed);
                    current_generation.store(brain.generation, Ordering::Relaxed);

                    let mut hist = dopamine_hist.lock().unwrap();
                    if hist.len() >= 60 {
                        hist.remove(0);
                    }
                    hist.push(brain.dopamine);

                    // Auto-save brain & stats to persistent storage (%APPDATA%/ChessSNN)
                    let current_stats = PersistentArenaStats {
                        total_games: total_games.load(Ordering::Relaxed),
                        white_wins: white_wins.load(Ordering::Relaxed),
                        black_wins: black_wins.load(Ordering::Relaxed),
                        draws: draws.load(Ordering::Relaxed),
                        fly_wins: fly_wins.load(Ordering::Relaxed),
                        stockfish_wins: stockfish_wins.load(Ordering::Relaxed),
                        stockfish_elo: stockfish_elo.load(Ordering::Relaxed),
                        generation: brain.generation,
                        auto_sleep_interval: sleep_interval,
                        is_nte_infused: is_nte_infused.load(Ordering::Relaxed),
                        fly_search_mode: fly_search_mode.lock().unwrap().clone(),
                        snn_cp_clamp: snn_cp_clamp.load(Ordering::Relaxed),
                        opening_book_enabled: opening_book_enabled.load(Ordering::Relaxed),
                        equal_conditions: equal_conditions.load(Ordering::Relaxed),
                        gpu_accel_enabled: gpu_accel_enabled.load(Ordering::Relaxed),
                        speed_budgets: speed_budgets_arc.read().unwrap().clone(),
                    };
                    let _ = crate::persistence::save_persistent_brain(&brain);
                    let _ = crate::persistence::save_persistent_stats(&current_stats);
                }

                // 5. Auto-Distillation & Post-Mortem Blunder Correction (Asynchronous single-flight FIFO review queue)
                if auto_distill_enabled.load(Ordering::Relaxed) && !current_game_history.is_empty() {
                    Self::enqueue_game_for_distillation(
                        &distill_queue,
                        &distill_worker_active,
                        current_game_history.clone(),
                        &connectome_arc,
                        &latest_distill_report,
                    );
                }

                // 6. Check Series Run target (Countdown)
                let total_target = target_runs_total.load(Ordering::Relaxed);
                if total_target > 0 {
                    let rem = target_runs_remaining.load(Ordering::Relaxed);
                    if rem <= 1 {
                        target_runs_remaining.store(0, Ordering::SeqCst);
                        is_running.store(false, Ordering::SeqCst);
                        break;
                    } else {
                        target_runs_remaining.fetch_sub(1, Ordering::SeqCst);
                    }
                }

                if speed_level.load(Ordering::Relaxed) <= 2 {
                    interruptible_sleep(200, &is_running);
                }
            }
        });

        if let Ok(mut w) = self.worker.lock() {
            *w = Some(handle);
        }

        Ok(())
    }

    pub fn pause(&self) {
        self.is_running.store(false, Ordering::SeqCst);
        self.auto_save_state();
    }

    /// Stop the arena worker cleanly and flush stats/brain synchronously before exit.
    pub fn shutdown_and_join(&self) {
        self.is_running.store(false, Ordering::SeqCst);
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                while !handle.is_finished() && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
            }
        }
        let stats = self.stats_snapshot();
        let _ = crate::persistence::save_persistent_stats(&stats);
        let stamped = self.connectome.lock().ok().map(|b| {
            let seq = crate::persistence::next_save_seq();
            (b.clone(), seq)
        });
        if let Some((brain, seq)) = stamped {
            let _ = crate::persistence::save_persistent_brain_seq(&brain, seq);
        }
    }

    pub fn set_speed(&self, speed: u8) {
        self.speed_level.store(speed.clamp(1, 4), Ordering::Relaxed);
    }

    pub fn get_telemetry(&self) -> ArenaTelemetry {
        let (fen, last_mv, spikes, dop_history, mode, role, distill_rep, sleep_rep, search_mode) = {
            let fen = self.latest_fen.lock().unwrap().clone();
            let mv = self.latest_move.lock().unwrap().clone();
            let spk = self.latest_spikes.lock().unwrap().clone();
            let hist = self.dopamine_history.lock().unwrap().clone();
            let mode = self.arena_mode.lock().unwrap().clone();
            let role = self.fly_role.lock().unwrap().clone();
            let distill = self.latest_distill_report.lock().unwrap().clone();
            let sleep = self.latest_sleep_report.lock().unwrap().clone();
            let sm = self.fly_search_mode.lock().unwrap().clone();
            (fen, mv, spk, hist, mode, role, distill, sleep, sm)
        };

        let dop = f32::from_bits(self.latest_dopamine.load(Ordering::Relaxed));
        let octo = f32::from_bits(self.latest_octopamine.load(Ordering::Relaxed));
        let gen = self.current_generation.load(Ordering::Relaxed);

        ArenaTelemetry {
            is_running: self.is_running.load(Ordering::Relaxed),
            speed_level: self.speed_level.load(Ordering::Relaxed),
            arena_mode: mode,
            fly_role: role,
            stockfish_elo: self.stockfish_elo.load(Ordering::Relaxed),
            total_games: self.total_games.load(Ordering::Relaxed),
            white_wins: self.white_wins.load(Ordering::Relaxed),
            black_wins: self.black_wins.load(Ordering::Relaxed),
            draws: self.draws.load(Ordering::Relaxed),
            fly_wins: self.fly_wins.load(Ordering::Relaxed),
            stockfish_wins: self.stockfish_wins.load(Ordering::Relaxed),
            current_fen: fen,
            last_move_uci: last_mv,
            dopamine: dop,
            octopamine: octo,
            active_spikes: spikes.len() as u32,
            generation: gen,
            moves_per_sec: match self.speed_level.load(Ordering::Relaxed) {
                1 => 1.2,
                2 => 12.0,
                3 => 65.0,
                _ => 350.0,
            },
            recent_dopamine_history: dop_history,
            active_kc_indices: spikes,
            real_stockfish_available: RealStockfishUci::is_available(),
            auto_distill_enabled: self.auto_distill_enabled.load(Ordering::Relaxed),
            target_runs_total: self.target_runs_total.load(Ordering::Relaxed),
            target_runs_remaining: self.target_runs_remaining.load(Ordering::Relaxed),
            latest_distill_report: distill_rep,
            auto_sleep_interval: self.auto_sleep_interval.load(Ordering::Relaxed),
            latest_sleep_report: sleep_rep,
            fly_search_mode: search_mode,
            is_nte_infused: self.is_nte_infused.load(Ordering::Relaxed),
            resolved_search_mode: self
                .latest_resolved_mode
                .lock()
                .map(|m| m.clone())
                .unwrap_or_else(|_| "alphabeta".to_string()),
            snn_cp_clamp: self.get_snn_cp_clamp(),
            opening_book_enabled: self.get_opening_book_enabled(),
            equal_conditions: self.get_equal_conditions(),
            gpu_accel_enabled: self.get_gpu_accel(),
            speed_budgets: self.get_speed_budgets(),
        }
    }

    /// Restore saved match and evolution statistics counter
    pub fn restore_saved_stats(&self, stats: &PersistentArenaStats) {
        self.total_games.store(stats.total_games, Ordering::SeqCst);
        self.white_wins.store(stats.white_wins, Ordering::SeqCst);
        self.black_wins.store(stats.black_wins, Ordering::SeqCst);
        self.draws.store(stats.draws, Ordering::SeqCst);
        self.fly_wins.store(stats.fly_wins, Ordering::SeqCst);
        self.stockfish_wins.store(stats.stockfish_wins, Ordering::SeqCst);
        if stats.stockfish_elo >= 1000 && stats.stockfish_elo <= 3600 {
            self.stockfish_elo.store(stats.stockfish_elo, Ordering::SeqCst);
        }
        self.current_generation.store(stats.generation, Ordering::SeqCst);
        if stats.auto_sleep_interval <= 500 {
            self.auto_sleep_interval.store(stats.auto_sleep_interval, Ordering::SeqCst);
        }
        self.is_nte_infused.store(stats.is_nte_infused, Ordering::SeqCst);
        *self.fly_search_mode.lock().unwrap() =
            validated_search_mode(&stats.fly_search_mode).to_string();

        // Experiment tunables. `set_snn_cp_clamp` clamps and mirrors into the
        // process-global used by `RootCtx`, so a hand-edited JSON cannot push
        // an out-of-range clamp into the evaluator.
        self.set_snn_cp_clamp(stats.snn_cp_clamp);
        self.set_opening_book_enabled(stats.opening_book_enabled);
        self.set_equal_conditions(stats.equal_conditions);
        self.set_gpu_accel(stats.gpu_accel_enabled);
        self.set_speed_budgets(stats.speed_budgets.sanitised());
    }

    fn stats_snapshot(&self) -> PersistentArenaStats {
        PersistentArenaStats {
            total_games: self.total_games.load(Ordering::Relaxed),
            white_wins: self.white_wins.load(Ordering::Relaxed),
            black_wins: self.black_wins.load(Ordering::Relaxed),
            draws: self.draws.load(Ordering::Relaxed),
            fly_wins: self.fly_wins.load(Ordering::Relaxed),
            stockfish_wins: self.stockfish_wins.load(Ordering::Relaxed),
            stockfish_elo: self.stockfish_elo.load(Ordering::Relaxed),
            generation: self.current_generation.load(Ordering::Relaxed),
            auto_sleep_interval: self.auto_sleep_interval.load(Ordering::Relaxed),
            is_nte_infused: self.is_nte_infused.load(Ordering::Relaxed),
            fly_search_mode: self
                .fly_search_mode
                .lock()
                .map(|m| m.clone())
                .unwrap_or_else(|_| "alphabeta".to_string()),
            snn_cp_clamp: self.get_snn_cp_clamp(),
            opening_book_enabled: self.get_opening_book_enabled(),
            equal_conditions: self.get_equal_conditions(),
            gpu_accel_enabled: self.get_gpu_accel(),
            speed_budgets: self.get_speed_budgets(),
        }
    }

    /// Auto-save connectome and match statistics to persistent storage asynchronously
    pub fn auto_save_state(&self) {
        let connectome = self.connectome.clone();
        let stats = self.stats_snapshot();

        std::thread::spawn(move || {
            let _ = crate::persistence::save_persistent_stats(&stats);
            // Clone and stamp under the lock, then release it before writing
            // 4 MB: holding the connectome mutex across the IO stalls the
            // engine for the whole duration of the write.
            let stamped = connectome.lock().ok().map(|b| {
                let seq = crate::persistence::next_save_seq();
                (b.clone(), seq)
            });
            if let Some((brain, seq)) = stamped {
                let _ = crate::persistence::save_persistent_brain_seq(&brain, seq);
            }
        });
    }

    /// Reset match and evolution statistics counter
    pub fn reset_stats(&self) {
        self.total_games.store(0, Ordering::SeqCst);
        self.white_wins.store(0, Ordering::SeqCst);
        self.black_wins.store(0, Ordering::SeqCst);
        self.draws.store(0, Ordering::SeqCst);
        self.fly_wins.store(0, Ordering::SeqCst);
        self.stockfish_wins.store(0, Ordering::SeqCst);
        *self.dopamine_history.lock().unwrap() = vec![0.0; 50];
        *self.latest_distill_report.lock().unwrap() = None;
        self.auto_save_state();
    }

    /// Reset arena configuration settings to safe factory defaults.
    ///
    /// This intentionally does **NOT** touch brain weights, win/loss counters,
    /// or the current generation. Only environment parameters are reset:
    /// - `auto_sleep_interval` → 50 (Recommended Default)
    /// - `fly_search_mode`     → "alphabeta"
    /// - `stockfish_elo`       → 1000
    /// - `target_runs`         → 0 (continuous)
    ///
    /// Changes are immediately flushed to `%APPDATA%\ChessSNN\arena_stats.json`.
    pub fn reset_settings(&self) {
        self.auto_sleep_interval.store(50, Ordering::SeqCst);
        *self.fly_search_mode.lock().unwrap() = "alphabeta".to_string();
        *self.latest_resolved_mode.lock().unwrap() = "alphabeta".to_string();
        self.stockfish_elo.store(1000, Ordering::SeqCst);
        self.target_runs_total.store(0, Ordering::SeqCst);
        self.target_runs_remaining.store(0, Ordering::SeqCst);
        self.set_equal_conditions(true);
        self.set_gpu_accel(false);
        self.auto_save_state();
    }

    /// Reset arena board position back to standard initial FEN
    pub fn reset_board(&self) {
        *self.latest_fen.lock().unwrap() = Board::default().to_fen();
        *self.latest_move.lock().unwrap() = None;
        *self.latest_spikes.lock().unwrap() = Vec::new();
    }

    /// Set target Stockfish Elo rating (1000..3600)
    pub fn set_stockfish_elo(&self, elo: u32) {
        self.stockfish_elo.store(elo, Ordering::SeqCst);
    }
}

/// Asynchronous GPU Pondering during opponent's think time.
/// Pre-computes and caches Fly's candidate responses to opponent's likely moves on RTX 5070 (WGPU),
/// saturating GPU utilization and providing warm move-ordering hints in TT without triggering fake cutoffs.
fn ponder_with_gpu(
    board: &Board,
    connectome_arc: &Arc<Mutex<FlyConnectome>>,
    ctx: &RootCtx,
    tt: &Arc<RwLock<FlatTranspositionTable>>,
    stop: &Arc<AtomicBool>,
) {
    let connectome = match connectome_arc.lock() {
        Ok(c) => c.clone(),
        Err(_) => return,
    };

    let mut opp_board = board.clone();
    let legal_opp_moves = generate_legal_moves(&mut opp_board);
    if legal_opp_moves.is_empty() {
        return;
    }

    let gpu_engine_arc = match crate::snn::wgpu_engine::get_gpu_engine() {
        Some(arc) => arc,
        None => return,
    };

    let non_zero_mbon: Vec<(usize, f32)> = connectome
        .eval_mbon
        .weights
        .iter()
        .enumerate()
        .filter(|(_, &w)| w.abs() > 0.001)
        .map(|(i, &w)| (i, w))
        .collect();

    let max_batch = 128;
    let mut white_words = vec![0u32; max_batch * 32];
    let mut black_words = vec![0u32; max_batch * 32];
    let mut gpu_potentials = vec![0.0f32; max_batch * TOTAL_KENYON_CELLS];
    let mut valid_replies: Vec<(usize, Move)> = Vec::with_capacity(max_batch);

    // Loop continuously until stop is signaled (saturates GPU during opponent's think time)
    while !stop.load(Ordering::Relaxed) {
        let max_opp_moves = legal_opp_moves.len().min(16);
        for &opp_m in legal_opp_moves.iter().take(max_opp_moves) {
            if stop.load(Ordering::Relaxed) {
                return;
            }

            let mut child_board = board.clone();
            if !child_board.make_move(opp_m) {
                continue;
            }

            let fly_responses = generate_legal_moves(&mut child_board);
            if fly_responses.is_empty() {
                continue;
            }

            let batch_size = fly_responses.len().min(max_batch);
            valid_replies.clear();

            for (i, &resp_m) in fly_responses.iter().take(batch_size).enumerate() {
                if child_board.make_move(resp_m) {
                    let offset = i * 32;
                    let mut ww = [0u32; 32];
                    let mut bw = [0u32; 32];
                    ConnectomeSoA::extract_feature_words(&child_board, ctx, &mut ww, &mut bw);
                    white_words[offset..offset + 32].copy_from_slice(&ww);
                    black_words[offset..offset + 32].copy_from_slice(&bw);
                    child_board.unmake_move(resp_m);
                    valid_replies.push((i, resp_m));
                }
            }

            if valid_replies.is_empty() {
                continue;
            }

            let compute_ok = {
                if let Ok(mut engine) = gpu_engine_arc.lock() {
                    engine.sync_weights(&connectome);
                    engine.compute_potentials_batch(
                        &white_words[..batch_size * 32],
                        &black_words[..batch_size * 32],
                        batch_size,
                        &mut gpu_potentials[..batch_size * TOTAL_KENYON_CELLS],
                    ).is_ok()
                } else {
                    false
                }
            };

            if !compute_ok {
                continue;
            }

            let fly_side = child_board.side_to_move;
            let mut best_score = -100_000;
            let mut best_reply = None;

            for &(idx, resp_m) in &valid_replies {
                let offset = idx * TOTAL_KENYON_CELLS;
                let pots = &gpu_potentials[offset..offset + TOTAL_KENYON_CELLS];

                let mut after_reply = child_board.clone();
                after_reply.make_move(resp_m);
                let mat_cp = crate::snn::connectome::material_balance(&after_reply);
                let cx_cp = connectome
                    .central_complex
                    .evaluate(&after_reply, Color::White)
                    .clamp(-CX_CP_CLAMP, CX_CP_CLAMP);

                let mut raw_mbon = connectome.eval_mbon.bias;
                for &(cell_idx, weight) in &non_zero_mbon {
                    if pots[cell_idx] > 0.0 {
                        raw_mbon += weight;
                    }
                }

                let cp = crate::snn::connectome::combine_eval(mat_cp, raw_mbon, cx_cp, ctx);
                let score = match fly_side {
                    Color::White => cp,
                    Color::Black => -cp,
                };

                if score > best_score {
                    best_score = score;
                    best_reply = Some(resp_m);
                }
            }

            // CRITICAL INVARIANT: Depth is set to 0 and flag is UpperBound
            // so it NEVER triggers premature cutoffs in the main search!
            // It ONLY serves as a move-ordering hint (tt_move) for order_moves!
            if let Some(resp_m) = best_reply {
                if let Ok(mut tt_guard) = tt.write() {
                    tt_guard.insert(
                        child_board.zobrist_key,
                        TTEntry {
                            key: child_board.zobrist_key,
                            depth: 0,
                            flag: TTFlag::UpperBound,
                            score: best_score,
                            best_move: Some(resp_m),
                        },
                    );
                }
            }
        }
    }
}

