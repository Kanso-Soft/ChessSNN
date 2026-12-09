use super::ledger::CreditLedger;
use super::types::{GameResult, GameSummary, SelfPlayConfig, Termination};
use crate::chess::{generate_legal_moves, Board, Color};
use crate::engine::mcts::MctsEngine;
use crate::snn::opening_memory::pack_move;
use crate::snn::{
    CentralComplex, ConnectomeSoA, EvalScratch, FlyConnectome, OpeningEvent, RootCtx,
    OPENING_PLY_LIMIT,
};
use rand::Rng;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Everything one actor thread owns. Allocated once and reused across games.
pub struct Actor {
    pub mcts: MctsEngine,
    pub scratch: EvalScratch,
    pub ledger: CreditLedger,
    noise: Vec<f32>,
    /// `V` of each side's previous own position, for the TD error.
    prev_value: [Option<f32>; 2],
    /// Spike set of each side's previous own position.
    prev_spikes: [Vec<u32>; 2],
}

impl Default for Actor {
    fn default() -> Self {
        Self::new()
    }
}

impl Actor {
    pub fn new() -> Self {
        Self {
            mcts: MctsEngine::new(),
            scratch: EvalScratch::new(),
            ledger: CreditLedger::new(),
            noise: Vec::new(),
            prev_value: [None, None],
            prev_spikes: [Vec::new(), Vec::new()],
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        self.scratch.allocated_bytes() + self.ledger.allocated_bytes()
    }

    /// Play one complete self-play game, folding credit into the ledger.
    pub fn play_game<R: Rng + ?Sized>(
        &mut self,
        snapshot: &FlyConnectome,
        cfg: &SelfPlayConfig,
        rng: &mut R,
        is_running: &AtomicBool,
        is_paused: &AtomicBool,
    ) -> Option<GameSummary> {
        self.play_game_with_soa(snapshot, None, cfg, rng, is_running, is_paused)
    }

    /// Play one complete self-play game with optional SIMD AoSoA acceleration.
    ///
    /// Returns `None` if the worker was asked to stop mid-game; a partial game
    /// is discarded rather than credited, because its outcome is unknown.
    pub fn play_game_with_soa<R: Rng + ?Sized>(
        &mut self,
        snapshot: &FlyConnectome,
        soa: Option<&ConnectomeSoA>,
        cfg: &SelfPlayConfig,
        rng: &mut R,
        is_running: &AtomicBool,
        is_paused: &AtomicBool,
    ) -> Option<GameSummary> {
        let mut board = Board::default();
        let mut ctx = RootCtx::new();
        ctx.advance_from_history(&board);

        self.ledger.start_game();
        self.prev_value = [None, None];
        self.prev_spikes[0].clear();
        self.prev_spikes[1].clear();

        let mut entropy_sum = 0.0f32;
        let mut entropy_n = 0u32;
        let mut blunders = 0u32;
        let mut opening = String::new();

        let mut quiet_run = 0u32;
        let mut material_run = 0u32;
        let mut material_sign = 0i32;

        let mut ply = 0u32;
        let mut result: Option<(GameResult, Termination)> = None;

        while ply < cfg.max_plies {
            if !is_running.load(Ordering::Relaxed) {
                return None;
            }
            while is_paused.load(Ordering::Relaxed) {
                if !is_running.load(Ordering::Relaxed) {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }

            // Terminal checks before searching, so a mated position is never
            // handed to the search.
            let legal = generate_legal_moves(&mut board);
            if legal.is_empty() {
                result = Some(if board.in_check(board.side_to_move) {
                    (
                        match board.side_to_move {
                            Color::White => GameResult::BlackWin,
                            Color::Black => GameResult::WhiteWin,
                        },
                        Termination::Mate,
                    )
                } else {
                    (GameResult::Draw, Termination::Stalemate)
                });
                break;
            }
            if board.is_repetition() {
                result = Some((GameResult::Draw, Termination::Repetition));
                break;
            }
            if board.halfmove_clock >= 100 {
                result = Some((GameResult::Draw, Termination::FiftyMove));
                break;
            }

            let side = board.side_to_move;
            let si = side as usize;

            let found = self.mcts.search_selfplay_with_soa(
                &mut board,
                snapshot,
                &ctx,
                &mut self.scratch,
                cfg,
                ply,
                rng,
                &mut self.noise,
                soa,
            )?;

            entropy_sum += found.policy_entropy;
            entropy_n += 1;

            // The spike set of THIS root position is what earned the credit;
            // captured cleanly by the root forward pass before tree simulations.
            let spikes = found.root_spikes.clone();
            self.ledger
                .tag(side, &spikes, &found.root_claw_mask);

            // TD error against this side's own previous position. The opponent
            // moves in between, so the lookahead is two plies, not one.
            if let Some(prev_v) = self.prev_value[si] {
                let target = if cfg.use_value_baseline {
                    cfg.gamma * found.root_value
                } else {
                    found.root_value
                };
                let delta = target - prev_v;
                self.ledger
                    .apply_td_error(side, delta, &self.prev_spikes[si]);

                // Aversive channel: a collapse in a side's own value between its
                // own moves is a blunder event. This is the only place the 1.6x
                // PPL1 asymmetry is allowed to act.
                let drop_cp = value_cp(prev_v) - value_cp(found.root_value);
                if drop_cp > cfg.blunder_cp_threshold as f32 {
                    blunders += 1;
                    // Bounded at one full win: `atanh` makes a mate-level collapse
                    // worth ~1500 cp, and an unbounded extra would dwarf the TD
                    // error it is supposed to supplement.
                    let depth = (drop_cp / 300.0).min(1.0);
                    let extra = -(cfg.blunder_ppl1_scale - 1.0) * depth;
                    self.ledger
                        .apply_td_error(side, extra, &self.prev_spikes[si]);
                }
            }

            self.prev_value[si] = Some(found.root_value);
            self.prev_spikes[si].clear();
            self.prev_spikes[si].extend_from_slice(&spikes);

            if ply == 0 {
                opening = found.mv.to_uci();
            }

            // Ring memory: record the opening decision *before* the move is
            // made, so the key identifies the position it was chosen from.
            if ply < OPENING_PLY_LIMIT {
                self.ledger.record_opening(OpeningEvent {
                    key: board.zobrist_key,
                    packed_move: pack_move(found.mv),
                    skeleton: CentralComplex::classify_pawn_skeleton(&board),
                    side,
                });
            }

            if !board.make_move(found.mv) {
                // Should be unreachable: the move came from the legal list.
                result = Some((GameResult::Draw, Termination::Aborted));
                break;
            }
            ctx.advance_from_history(&board);
            ply += 1;

            // Adjudication. Without it a weak network spends most of its
            // compute shuffling toward threefold repetition.
            let material = crate::snn::connectome::material_balance(&board);
            if material.abs() >= cfg.adjudicate_material_cp {
                let sign = material.signum();
                if sign == material_sign {
                    material_run += 1;
                } else {
                    material_sign = sign;
                    material_run = 1;
                }
                if material_run >= cfg.adjudicate_material_plies {
                    result = Some((
                        if sign > 0 {
                            GameResult::WhiteWin
                        } else {
                            GameResult::BlackWin
                        },
                        Termination::AdjudicatedMaterial,
                    ));
                    break;
                }
            } else {
                material_run = 0;
                material_sign = 0;
            }

            if value_cp(found.root_value).abs() <= cfg.adjudicate_quiet_cp as f32
                && material.abs() <= cfg.adjudicate_quiet_cp
            {
                quiet_run += 1;
                if quiet_run >= cfg.adjudicate_quiet_plies {
                    result = Some((GameResult::Draw, Termination::AdjudicatedQuiet));
                    break;
                }
            } else {
                quiet_run = 0;
            }
        }

        let (result, termination) =
            result.unwrap_or((GameResult::Draw, Termination::PlyLimit));

        // Terminal credit, strictly zero-sum across the two colours.
        for side in [Color::White, Color::Black] {
            let si = side as usize;
            let z = if result == GameResult::Draw {
                cfg.draw_penalty
            } else {
                result.z_for(side)
            };
            let v_end = self.prev_value[si].unwrap_or(0.0);
            let spikes = std::mem::take(&mut self.prev_spikes[si]);
            self.ledger.apply_terminal(side, z, v_end, &spikes);
            self.prev_spikes[si] = spikes;
        }

        self.ledger.close_opening_line(result.z());
        self.ledger.end_game();

        Some(GameSummary {
            result,
            termination,
            plies: ply,
            mean_policy_entropy: if entropy_n > 0 {
                entropy_sum / entropy_n as f32
            } else {
                0.0
            },
            blunder_events: blunders,
            opening_uci: opening,
            final_fen: board.to_fen(),
        })
    }
}

/// The centipawn reading implied by a search value.
///
/// Leaf values enter the tree as `(cp / 300).tanh()` (see `engine::mcts`), so a
/// backed-up root value comes back out through `atanh`, not through a multiply.
/// The linear version understates a swing by `1 / (1 - v^2)`: 1.1x at v = 0.3,
/// 1.8x at v = 0.67, 5.3x at v = 0.9. Since `blunder_cp_threshold` is measured in
/// centipawns, that error is what silenced the aversive channel in exactly the
/// positions where it should fire loudest -- a won position collapsing to a
/// drawn one sits deep in the saturated tail, and reads as a small drop.
///
/// The clamp is the reason the answer stays finite at a terminal +-1, where the
/// true swing is a mate: 0.9999 converts to roughly 1485 cp.
fn value_cp(v: f32) -> f32 {
    v.clamp(-0.9999, 0.9999).atanh() * 300.0
}

#[cfg(test)]
mod tests {
    use super::value_cp;

    #[test]
    fn value_cp_inverts_the_leaf_squash() {
        for cp in [-400i32, -120, 0, 5, 120, 400] {
            let squashed = (cp as f32 / 300.0).tanh();
            let back = value_cp(squashed);
            assert!(
                (back - cp as f32).abs() < 1.0,
                "{cp} cp read back as {back}"
            );
        }
    }

    /// The bug this replaces. A root value collapsing from 0.9 to 0.5 is a drop
    /// of 277 centipawns, but the linear inverse reported 120 -- under both the
    /// 250 default and the 150 the curriculum runner sets, so a move that threw
    /// away most of a winning position produced no aversive credit at all.
    #[test]
    fn saturated_swing_is_not_understated() {
        let linear = (0.9f32 - 0.5) * 300.0;
        let true_cp = value_cp(0.9) - value_cp(0.5);
        assert!(true_cp > 2.0 * linear, "{true_cp} vs {linear}");
        assert!(true_cp > 150.0, "the blunder channel must fire above its thresholds");
        assert!(value_cp(1.0).is_finite() && value_cp(-1.0).is_finite());
    }
}
