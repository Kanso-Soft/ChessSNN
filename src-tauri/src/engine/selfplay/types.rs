use crate::chess::Color;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameResult {
    WhiteWin,
    BlackWin,
    Draw,
}

impl GameResult {
    /// Outcome from White's point of view.
    #[inline]
    pub fn z(self) -> f32 {
        match self {
            Self::WhiteWin => 1.0,
            Self::BlackWin => -1.0,
            Self::Draw => 0.0,
        }
    }

    /// Outcome from `side`'s point of view.
    #[inline]
    pub fn z_for(self, side: Color) -> f32 {
        if side == Color::White {
            self.z()
        } else {
            -self.z()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Termination {
    Mate,
    Stalemate,
    Repetition,
    FiftyMove,
    PlyLimit,
    /// One side was materially winning for long enough that playing it out is
    /// a waste of simulations.
    AdjudicatedMaterial,
    /// Neither side made progress for long enough.
    AdjudicatedQuiet,
    /// The worker was stopped mid-game; the game is discarded.
    Aborted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfPlayConfig {
    pub num_workers: usize,
    /// Simulations per move, which is also the move quality of the training
    /// data the brain is distilled from.
    ///
    /// Cost, single-threaded on the shipped brain: `examples/bench_sims_rate.rs`
    /// measures this route at 4.39 sims/ms in crowded positions, and its 200-sim
    /// row sits on that asymptote (0.226 ms a simulation, so ~45 ms a move). Inside
    /// the runner the same rung measured 278 ms of worker time per ply -- but that
    /// was at the previous leaf cost, when the same search was ~105 ms on its own,
    /// so ~173 ms of the 278 is everything a ply costs that is not the search
    /// (worker contention, move making and legality, ledger work, per-batch fixed
    /// cost). Scaling only the search term puts the runner near 220 ms a ply now,
    /// i.e. the leaf got 2.3x cheaper and the ply got 1.2x cheaper. That is an
    /// estimate until `examples/selfplay_throughput.rs` is re-run.
    ///
    /// It used to be argued that this cap should stay low because
    /// spending the clock measured *worse* (56.8 centipawns of loss at 200 sims,
    /// 97.1 at 4315). That is
    /// obsolete: the cause was a one-hot root prior (`mcts::prior_distribution`),
    /// and with it fixed the same deterministic ladder improves monotonically --
    /// 44.2 cp at 200, 45.0 at 400 (the one non-monotone rung, inside the probe's
    /// ~6 cp band), 40.0 at 800, 31.5 at 1600, 22.9 at 3200. The comparison
    /// with the arena is not inside that run (the ladder is a standalone section
    /// and never searches alpha-beta); the same probe reads alpha-beta at
    /// 16.5-20.2 cp across five runs, so the tree still sits behind it at every
    /// rung.
    ///
    /// So this is now a genuine throughput-versus-data-quality knob rather than a
    /// calibration. `examples/selfplay_throughput.rs` prices the cost side at the
    /// shipped worker count (10) and batch size (8 games):
    ///
    /// ```text
    ///   sims    ms/ply    plies/game   blunders/ply   games/h   label cp
    ///    200       187          69.0          0.061      2797      44.2
    ///    800       585          88.0          0.041       699      40.0
    /// ```
    ///
    /// Two things the shipped value of 200 should be read against. The runner
    /// achieves 1.07-1.37 sims/ms per worker, ~3x slower per simulation than one
    /// search on an idle core (4.34), so a budget that looked like ~45 ms a move
    /// is 187-585 ms of worker time; and quality per sample and samples per hour
    /// are not independent, since the better-move rung also plays 28% longer
    /// games, which is why games/hour collapses faster than the search-rate ratio
    /// predicts.
    ///
    /// Both rows are post-lane-mask (2026-09-22 re-run). The search term halved
    /// in line with the 2x leaf speedup -- ~0.66 ms per simulation, from 1.33 --
    /// while the fixed per-batch term sits inside the rung-200 noise band (160-215
    /// ms across batches, so the fit cannot pin it tighter than ~18-92 ms/ply).
    /// Four times the simulations now costs ~3.1x the ply (585/187), not the 3.9x
    /// the raw ratio implied before the leaf got cheaper: read the ladder as "the
    /// expensive part of a ply is the part that scales with sims".
    ///
    /// Which rung trains the *stronger* brain is still unmeasured -- that needs a
    /// long run at each rung followed by the probe. 200 stays as the default
    /// because it is the only rung whose cost has been checked against a real
    /// training-hour budget, not because the trade has been resolved.
    pub sims_per_move: u32,
    /// `0` means "no wall-clock limit, spend the full simulation budget".
    pub time_per_move_ms: u64,
    pub max_plies: u32,
    /// Games each worker plays before its credit is merged into the learner.
    pub batch_games: u32,

    // ---- exploration ----
    pub temperature: f32,
    /// Plies during which moves are sampled; afterwards the visit argmax is
    /// played.
    pub temperature_plies: u32,
    pub dirichlet_alpha: f32,
    pub dirichlet_epsilon: f32,

    // ---- credit ----
    /// Temporal discount of the TD target.
    pub gamma: f32,
    pub use_value_baseline: bool,
    /// Small negative return for a draw, so shuffling is not free.
    pub draw_penalty: f32,
    /// Centipawn drop in a side's own value that counts as a blunder.
    pub blunder_cp_threshold: i32,
    /// Aversive multiplier, applied **only** to intra-game blunders. It must
    /// never touch the terminal outcome: every self-play game has exactly one
    /// winner and one loser, so running the result through a 1.6x asymmetry
    /// biases each game by `(1.0 - 1.6)/2 = -0.3` no matter how either side
    /// played, dragging the whole population toward the negative clamp.
    pub blunder_ppl1_scale: f32,
    /// Global scale on the accumulated credit when the learner applies it.
    pub credit_scale: f32,

    // ---- adjudication ----
    pub adjudicate_material_cp: i32,
    pub adjudicate_material_plies: u32,
    pub adjudicate_quiet_cp: i32,
    pub adjudicate_quiet_plies: u32,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        Self {
            num_workers: num_cpus::get().saturating_sub(2).max(1),
            sims_per_move: 200,
            time_per_move_ms: 0,
            max_plies: 300,
            batch_games: 8,

            temperature: 1.0,
            temperature_plies: 30,
            dirichlet_alpha: 0.3,
            dirichlet_epsilon: 0.25,

            gamma: 0.98,
            use_value_baseline: true,
            draw_penalty: -0.05,
            blunder_cp_threshold: 250,
            blunder_ppl1_scale: 1.6,
            credit_scale: 1.0,

            adjudicate_material_cp: 600,
            adjudicate_material_plies: 20,
            adjudicate_quiet_cp: 30,
            adjudicate_quiet_plies: 40,
        }
    }
}

impl SelfPlayConfig {
    /// Clamp every field into a range the engine can actually honour, so a
    /// malformed value coming from the UI cannot wedge a worker.
    pub fn sanitised(mut self) -> Self {
        self.num_workers = self.num_workers.clamp(1, 64);
        self.sims_per_move = self.sims_per_move.clamp(8, 20_000);
        self.time_per_move_ms = self.time_per_move_ms.min(60_000);
        self.max_plies = self.max_plies.clamp(10, 1_000);
        self.batch_games = self.batch_games.clamp(1, 512);

        self.temperature = self.temperature.clamp(0.05, 4.0);
        self.temperature_plies = self.temperature_plies.min(self.max_plies);
        self.dirichlet_alpha = self.dirichlet_alpha.clamp(0.01, 5.0);
        self.dirichlet_epsilon = self.dirichlet_epsilon.clamp(0.0, 1.0);

        self.gamma = self.gamma.clamp(0.5, 1.0);
        self.draw_penalty = self.draw_penalty.clamp(-1.0, 1.0);
        self.blunder_cp_threshold = self.blunder_cp_threshold.clamp(20, 2000);
        self.blunder_ppl1_scale = self.blunder_ppl1_scale.clamp(1.0, 5.0);
        self.credit_scale = self.credit_scale.clamp(0.01, 10.0);

        self.adjudicate_material_cp = self.adjudicate_material_cp.clamp(100, 5000);
        self.adjudicate_material_plies = self.adjudicate_material_plies.clamp(1, 200);
        self.adjudicate_quiet_cp = self.adjudicate_quiet_cp.clamp(1, 500);
        self.adjudicate_quiet_plies = self.adjudicate_quiet_plies.clamp(5, 500);
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameSummary {
    pub result: GameResult,
    pub termination: Termination,
    pub plies: u32,
    /// Mean entropy of the root visit distribution, in nats.
    ///
    /// The single most useful health metric for self-play: if it collapses
    /// toward zero the policy has stopped exploring, and everything learned
    /// afterwards is a narrowing spiral around whatever it already preferred.
    pub mean_policy_entropy: f32,
    pub blunder_events: u32,
    pub opening_uci: String,
    pub final_fen: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SelfPlayTelemetry {
    pub is_running: bool,
    pub is_paused: bool,
    pub games_completed: u64,
    pub games_per_min: f32,
    pub plies_total: u64,
    pub white_wins: u64,
    pub black_wins: u64,
    pub draws: u64,
    pub mean_game_length: f32,
    pub mean_policy_entropy: f32,
    pub blunder_events: u64,
    /// Batches applied by the learner since the session started.
    pub batches_applied: u64,
    /// L2 norm of the most recent weight update, a direct read on whether the
    /// run is still moving or has stalled.
    pub last_update_norm: f32,
    pub generation: u64,
    pub num_workers: usize,
    pub recent_games: Vec<GameSummary>,
    pub last_error: Option<String>,
}

/// One-shot commands. Run/pause live in atomics instead, so they take effect at
/// the next ply boundary rather than waiting for a channel to drain.
#[derive(Debug, Clone)]
pub enum SelfPlayCommand {
    Checkpoint,
    ReloadConfig(Box<SelfPlayConfig>),
}
