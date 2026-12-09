use std::sync::Arc;

use super::connectome::{
    claw_mask, combine_eval, material_balance, membrane_from_mask, select_top_k, FlyConnectome,
};
use super::types::*;
use crate::chess::{Board, Color, Move};

/// Frame recording the exact modified state of cells and features for O(Δ) backtracking.
#[derive(Clone)]
pub struct AccumulatorUndoFrame {
    pub dirty_cells: Vec<(u32, u8, f32)>, // (kc_idx, old_claw_active, old_potential)
    pub changed_feats: Vec<(Color, usize, bool)>, // (color, feat_idx, old_val)
    pub old_heat: MotorHeat,
    pub old_raw_mbon: f32,
    pub old_material_cp: i32,
    pub old_cx_cp: i32,
    pub old_side: Color,
    pub old_spikes_white: u32,
    pub old_spikes_black: u32,
    pub old_spikes: Vec<u32>,
}

impl Default for AccumulatorUndoFrame {
    fn default() -> Self {
        Self {
            dirty_cells: Vec::with_capacity(1024),
            changed_feats: Vec::with_capacity(16),
            old_heat: MotorHeat::new(),
            old_raw_mbon: 0.0,
            old_material_cp: 0,
            old_cx_cp: 0,
            old_side: Color::White,
            old_spikes_white: 0,
            old_spikes_black: 0,
            old_spikes: Vec::with_capacity(2048),
        }
    }
}

/// Spiking-NNUE (S-NNUE) Differential Spike Accumulator.
///
/// Maintains an inverted index `feature -> [(kc_idx, claw_idx)]` so that a move
/// only has to touch the Kenyon Cells whose receptors actually changed, instead
/// of re-running all 65,536 cells.
///
/// # Exactness
///
/// The previous implementation accumulated `+/- weight` deltas straight into the
/// membrane potential. That is only valid for a **linear** dendrite, and the
/// network's dendrite is not linear — it has the gamma coincidence term. The
/// accumulator therefore silently computed a different function from
/// `FlyConnectome::evaluate` (it also used a different material table and a
/// different blend), while its own unit test only checked self-consistency and
/// so stayed green.
///
/// This version keeps a per-cell 8-bit `claw_active` mask, flips the bits that
/// changed, and then **recomputes** the affected cells through the very same
/// [`membrane_from_mask`] the dense path uses. Because the value is recomputed
/// rather than accumulated, floating-point summation order is identical and the
/// incremental result is bit-for-bit equal to a full resync — which is what
/// `test_delta_update_is_bit_exact` asserts.
#[derive(Clone)]
pub struct SpikeAccumulator {
    /// Inverted index for the White hemisphere: feature -> [(kc_idx, claw_idx)]
    white_feature_to_kc: Arc<Vec<Vec<(u32, u8)>>>,
    /// Inverted index for the Black hemisphere: feature -> [(kc_idx, claw_idx)]
    black_feature_to_kc: Arc<Vec<Vec<(u32, u8)>>>,
    /// Membrane potential of all 65,536 Kenyon Cells.
    potential: Vec<f32>,
    /// Per-cell bitmask of currently active claws. This is the state that makes
    /// the non-linear incremental update exact.
    claw_active: Vec<u8>,
    /// Firing bitset (65,536 bits).
    fired: Vec<u64>,
    /// Currently active spikes.
    spikes: Vec<u32>,
    /// Reusable Top-K selection buffer.
    sel: Vec<(u32, f32)>,
    /// Cells whose mask changed during the current delta.
    dirty: Vec<u32>,
    dirty_mark: Vec<u64>,
    /// Policy head for the current position.
    heat: MotorHeat,
    /// Cached MBON raw readout.
    raw_mbon: f32,
    /// Cached material balance, centipawns, positive for White.
    material_cp: i32,
    /// Cached Central Complex bonus, already clamped.
    cx_cp: i32,
    /// Effective receptor vectors, indexed by `Color as usize`.
    feats: [[bool; NUM_INPUT_FEATURES]; 2],
    spikes_white: u32,
    spikes_black: u32,
    side_to_move: Color,
    /// Generation / epoch tracker.
    pub generation: u64,
    /// Reversible undo stack for O(Δ) minimax tree search (one frame per ply).
    pub undo_stack: Vec<AccumulatorUndoFrame>,
}

impl SpikeAccumulator {
    /// Build the inverted index from the connectome's claw distribution.
    ///
    /// The index depends only on the claw *topology*, which is fixed outside of
    /// `reset_nte`. Rebuild the accumulator if the topology ever changes.
    pub fn new(connectome: &FlyConnectome) -> Self {
        let mut white_feature_to_kc = vec![Vec::with_capacity(64); NUM_INPUT_FEATURES];
        let mut black_feature_to_kc = vec![Vec::with_capacity(64); NUM_INPUT_FEATURES];

        for i in 0..NUM_KC_PER_HEMISPHERE {
            let cell = &connectome.kenyon_cells[i];
            for (claw_idx, claw) in cell.claws.iter().enumerate() {
                let feat = claw.feature_idx as usize & (NUM_INPUT_FEATURES - 1);
                white_feature_to_kc[feat].push((i as u32, claw_idx as u8));
            }
        }

        for i in NUM_KC_PER_HEMISPHERE..TOTAL_KENYON_CELLS {
            let cell = &connectome.kenyon_cells[i];
            for (claw_idx, claw) in cell.claws.iter().enumerate() {
                let feat = claw.feature_idx as usize & (NUM_INPUT_FEATURES - 1);
                black_feature_to_kc[feat].push((i as u32, claw_idx as u8));
            }
        }

        Self {
            white_feature_to_kc: Arc::new(white_feature_to_kc),
            black_feature_to_kc: Arc::new(black_feature_to_kc),
            potential: vec![0.0; TOTAL_KENYON_CELLS],
            claw_active: vec![0u8; TOTAL_KENYON_CELLS],
            fired: vec![0u64; TOTAL_KENYON_CELLS / 64],
            spikes: Vec::with_capacity(NUM_KC_PER_HEMISPHERE),
            sel: Vec::with_capacity(NUM_KC_PER_HEMISPHERE),
            dirty: Vec::with_capacity(4096),
            dirty_mark: vec![0u64; TOTAL_KENYON_CELLS / 64],
            heat: MotorHeat::new(),
            raw_mbon: 0.0,
            material_cp: 0,
            cx_cp: 0,
            feats: [[false; NUM_INPUT_FEATURES]; 2],
            spikes_white: 0,
            spikes_black: 0,
            side_to_move: Color::White,
            generation: connectome.generation,
            undo_stack: Vec::with_capacity(32),
        }
    }

    /// Full recomputation from a board state.
    pub fn sync_with_board(
        &mut self,
        board: &Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
    ) -> EvalOut {
        FlyConnectome::effective_features(
            board,
            Color::White,
            ctx,
            &mut self.feats[Color::White as usize],
        );
        FlyConnectome::effective_features(
            board,
            Color::Black,
            ctx,
            &mut self.feats[Color::Black as usize],
        );

        for i in 0..NUM_KC_PER_HEMISPHERE {
            let claws = &connectome.kenyon_cells[i].claws;
            let mask = claw_mask(claws, &self.feats[Color::White as usize]);
            self.claw_active[i] = mask;
            self.potential[i] = membrane_from_mask(claws, mask);
        }
        for i in NUM_KC_PER_HEMISPHERE..TOTAL_KENYON_CELLS {
            let claws = &connectome.kenyon_cells[i].claws;
            let mask = claw_mask(claws, &self.feats[Color::Black as usize]);
            self.claw_active[i] = mask;
            self.potential[i] = membrane_from_mask(claws, mask);
        }

        self.finish_position(board, connectome, ctx)
    }

    /// Incremental differential update for a move (Spiking-NNUE core).
    pub fn update_move_delta(
        &mut self,
        m: Move,
        board_before: &Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
    ) -> EvalOut {
        let mut board_after = board_before.clone();
        board_after.make_move(m);

        self.dirty.clear();
        for w in self.dirty_mark.iter_mut() {
            *w = 0;
        }

        let mut next = [false; NUM_INPUT_FEATURES];

        for color in [Color::White, Color::Black] {
            let ci = color as usize;
            FlyConnectome::effective_features(&board_after, color, ctx, &mut next);

            for feat_idx in 0..NUM_INPUT_FEATURES {
                if self.feats[ci][feat_idx] == next[feat_idx] {
                    continue;
                }
                let is_added = next[feat_idx];
                self.feats[ci][feat_idx] = is_added;

                let index = if color == Color::White {
                    &self.white_feature_to_kc[feat_idx]
                } else {
                    &self.black_feature_to_kc[feat_idx]
                };

                for &(kc_idx, claw_idx) in index.iter() {
                    let kc = kc_idx as usize;
                    if is_added {
                        self.claw_active[kc] |= 1u8 << claw_idx;
                    } else {
                        self.claw_active[kc] &= !(1u8 << claw_idx);
                    }
                    let word = kc / 64;
                    let bit = 1u64 << (kc % 64);
                    if self.dirty_mark[word] & bit == 0 {
                        self.dirty_mark[word] |= bit;
                        self.dirty.push(kc_idx);
                    }
                }
            }
        }

        // Recompute — not accumulate — so the result is bit-identical to a full
        // resync even with the non-linear coincidence term.
        for &kc_idx in &self.dirty {
            let kc = kc_idx as usize;
            let claws = &connectome.kenyon_cells[kc].claws;
            self.potential[kc] = membrane_from_mask(claws, self.claw_active[kc]);
        }

        self.finish_position(&board_after, connectome, ctx)
    }

    /// Push a move onto the search stack with incremental differential update (Spiking-NNUE).
    /// Saves exact previous states of modified cells and features to enable O(Δ) backtracking.
    pub fn push_move(
        &mut self,
        ply: usize,
        m: Move,
        board_before: &Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
    ) -> EvalOut {
        if ply >= self.undo_stack.len() {
            self.undo_stack.resize_with(ply + 1, AccumulatorUndoFrame::default);
        }

        let frame = &mut self.undo_stack[ply];
        frame.dirty_cells.clear();
        frame.changed_feats.clear();
        frame.old_heat = self.heat;
        frame.old_raw_mbon = self.raw_mbon;
        frame.old_material_cp = self.material_cp;
        frame.old_cx_cp = self.cx_cp;
        frame.old_side = self.side_to_move;
        frame.old_spikes_white = self.spikes_white;
        frame.old_spikes_black = self.spikes_black;
        frame.old_spikes.clear();
        frame.old_spikes.extend_from_slice(&self.spikes);

        let mut board_after = board_before.clone();
        board_after.make_move(m);

        self.dirty.clear();
        for w in self.dirty_mark.iter_mut() {
            *w = 0;
        }

        let mut next = [false; NUM_INPUT_FEATURES];

        for color in [Color::White, Color::Black] {
            let ci = color as usize;
            FlyConnectome::effective_features(&board_after, color, ctx, &mut next);

            for feat_idx in 0..NUM_INPUT_FEATURES {
                if self.feats[ci][feat_idx] == next[feat_idx] {
                    continue;
                }
                let old_val = self.feats[ci][feat_idx];
                let is_added = next[feat_idx];
                self.feats[ci][feat_idx] = is_added;
                frame.changed_feats.push((color, feat_idx, old_val));

                let index = if color == Color::White {
                    &self.white_feature_to_kc[feat_idx]
                } else {
                    &self.black_feature_to_kc[feat_idx]
                };

                for &(kc_idx, claw_idx) in index.iter() {
                    let kc = kc_idx as usize;
                    let word = kc / 64;
                    let bit = 1u64 << (kc % 64);
                    if self.dirty_mark[word] & bit == 0 {
                        self.dirty_mark[word] |= bit;
                        self.dirty.push(kc_idx);
                        frame.dirty_cells.push((kc_idx, self.claw_active[kc], self.potential[kc]));
                    }
                    if is_added {
                        self.claw_active[kc] |= 1u8 << claw_idx;
                    } else {
                        self.claw_active[kc] &= !(1u8 << claw_idx);
                    }
                }
            }
        }

        for &kc_idx in &self.dirty {
            let kc = kc_idx as usize;
            let claws = &connectome.kenyon_cells[kc].claws;
            self.potential[kc] = membrane_from_mask(claws, self.claw_active[kc]);
        }

        self.finish_position(&board_after, connectome, ctx)
    }

    /// Backtrack one move on the search stack by restoring modified cells and features.
    pub fn pop_move(&mut self, ply: usize) {
        if ply >= self.undo_stack.len() {
            return;
        }
        let frame = &self.undo_stack[ply];

        // Restore dirty cells
        for &(kc_idx, old_claw_active, old_potential) in &frame.dirty_cells {
            let kc = kc_idx as usize;
            self.claw_active[kc] = old_claw_active;
            self.potential[kc] = old_potential;
        }

        // Restore changed features
        for &(color, feat_idx, old_val) in &frame.changed_feats {
            self.feats[color as usize][feat_idx] = old_val;
        }

        // Restore scalars & spikes
        self.heat = frame.old_heat;
        self.raw_mbon = frame.old_raw_mbon;
        self.material_cp = frame.old_material_cp;
        self.cx_cp = frame.old_cx_cp;
        self.side_to_move = frame.old_side;
        self.spikes_white = frame.old_spikes_white;
        self.spikes_black = frame.old_spikes_black;
        self.spikes.clear();
        self.spikes.extend_from_slice(&frame.old_spikes);

        // Restore fired mask
        self.fired.fill(0);
        for &idx in &self.spikes {
            let i = idx as usize;
            self.fired[i / 64] |= 1u64 << (i % 64);
        }
    }

    /// Read the current EvalOut without recomputing from scratch.
    #[inline]
    pub fn current_eval_out(&self, ctx: &RootCtx) -> EvalOut {
        let cp = combine_eval(self.material_cp, self.raw_mbon, self.cx_cp, ctx);
        let side_adjusted = match self.side_to_move {
            Color::White => cp,
            Color::Black => -cp,
        };
        EvalOut {
            cp,
            side_adjusted,
            raw_mbon: self.raw_mbon,
            material_cp: self.material_cp,
            cx_cp: self.cx_cp,
            spikes_white: self.spikes_white,
            spikes_black: self.spikes_black,
            win_probability: 1.0 / (1.0 + (-(cp as f32) / 400.0).exp()),
            top_k: ctx.top_k,
        }
    }

    /// Read the current EvalOut adjusted for a specific board's side to move.
    #[inline]
    pub fn current_eval_for_board(&self, board: &Board, ctx: &RootCtx) -> EvalOut {
        let cp = combine_eval(self.material_cp, self.raw_mbon, self.cx_cp, ctx);
        let side_adjusted = match board.side_to_move {
            Color::White => cp,
            Color::Black => -cp,
        };
        EvalOut {
            cp,
            side_adjusted,
            raw_mbon: self.raw_mbon,
            material_cp: self.material_cp,
            cx_cp: self.cx_cp,
            spikes_white: self.spikes_white,
            spikes_black: self.spikes_black,
            win_probability: 1.0 / (1.0 + (-(cp as f32) / 400.0).exp()),
            top_k: ctx.top_k,
        }
    }

    /// Shared tail: lateral inhibition, policy head, MBON readout, centipawns.
    fn finish_position(
        &mut self,
        board: &Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
    ) -> EvalOut {
        self.spikes.clear();
        for w in self.fired.iter_mut() {
            *w = 0;
        }

        self.spikes_white = select_top_k(
            &mut self.sel,
            &self.potential,
            &connectome.kenyon_cells,
            0,
            NUM_KC_PER_HEMISPHERE,
            ctx.top_k,
            &mut self.spikes,
            &mut self.fired,
        );
        self.spikes_black = select_top_k(
            &mut self.sel,
            &self.potential,
            &connectome.kenyon_cells,
            NUM_KC_PER_HEMISPHERE,
            TOTAL_KENYON_CELLS,
            ctx.top_k,
            &mut self.spikes,
            &mut self.fired,
        );

        self.heat.clear();
        for &idx in &self.spikes {
            let cell = &connectome.kenyon_cells[idx as usize];
            if cell.motor_weight.abs() > 0.001 {
                let from = (cell.motor_source as usize) & 63;
                let to = (cell.motor_target as usize) & 63;
                let w = cell.motor_weight;
                self.heat.moves[from][to] += w;
                self.heat.source_heat[from] += w;
                self.heat.target_heat[to] += w;
            }
        }

        let mut raw = connectome.eval_mbon.bias;
        for &idx in &self.spikes {
            raw += connectome.eval_mbon.weights[idx as usize];
        }
        self.raw_mbon = raw;

        self.material_cp = material_balance(board);
        self.cx_cp = connectome
            .central_complex
            .evaluate(board, Color::White)
            .clamp(-CX_CP_CLAMP, CX_CP_CLAMP);
        self.side_to_move = board.side_to_move;

        let cp = combine_eval(self.material_cp, self.raw_mbon, self.cx_cp, ctx);
        let side_adjusted = match self.side_to_move {
            Color::White => cp,
            Color::Black => -cp,
        };

        EvalOut {
            cp,
            side_adjusted,
            raw_mbon: self.raw_mbon,
            material_cp: self.material_cp,
            cx_cp: self.cx_cp,
            spikes_white: self.spikes_white,
            spikes_black: self.spikes_black,
            win_probability: 1.0 / (1.0 + (-(cp as f32) / 400.0).exp()),
            top_k: ctx.top_k,
        }
    }

    /// Absolute evaluation in centipawns for the last synchronised position.
    #[inline]
    pub fn final_eval(&self, ctx: &RootCtx) -> i32 {
        combine_eval(self.material_cp, self.raw_mbon, self.cx_cp, ctx)
    }

    #[inline]
    pub fn get_active_spikes(&self) -> &[u32] {
        &self.spikes
    }

    #[inline]
    pub fn heat(&self) -> &MotorHeat {
        &self.heat
    }

    #[inline]
    pub fn is_fired(&self, idx: u32) -> bool {
        let i = idx as usize;
        (self.fired[i / 64] >> (i % 64)) & 1 == 1
    }

    #[inline]
    pub fn membrane_potentials(&self) -> &[f32] {
        &self.potential
    }

    /// Per-cell bitmask of claws whose receptor is currently active.
    ///
    /// Identical in meaning to `EvalScratch::claw_mask`, and the equivalence is
    /// asserted by the cross-validation test: plasticity may be driven from
    /// either path.
    #[inline]
    pub fn claw_active(&self) -> &[u8] {
        &self.claw_active
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::movegen::generate_legal_moves;
    use crate::snn::BrainIO;

    #[test]
    fn test_accumulator_push_pop_reversibility() {
        let brain = BrainIO::create_default_pretrained_brain();
        let mut acc = SpikeAccumulator::new(&brain);
        let mut fresh = SpikeAccumulator::new(&brain);

        let mut board = Board::from_fen(
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
        ).unwrap();

        let ctx = RootCtx::for_position(&board);
        let root_eval = acc.sync_with_board(&board, &brain, &ctx);
        let root_potentials = acc.membrane_potentials().to_vec();
        let root_claws = acc.claw_active().to_vec();

        let moves = generate_legal_moves(&mut board);
        assert!(!moves.is_empty());
        let m1 = moves[0];

        // Ply 0: Push move m1
        let eval_m1 = acc.push_move(0, m1, &board, &brain, &ctx);
        let mut board_after_m1 = board.clone();
        board_after_m1.make_move(m1);

        let fresh_eval_m1 = fresh.sync_with_board(&board_after_m1, &brain, &ctx);
        assert_eq!(eval_m1, fresh_eval_m1, "push_move diverged from fresh sync on m1");

        // Ply 1: Push move m2
        let moves_m1 = generate_legal_moves(&mut board_after_m1);
        assert!(!moves_m1.is_empty());
        let m2 = moves_m1[0];

        let eval_m2 = acc.push_move(1, m2, &board_after_m1, &brain, &ctx);
        let mut board_after_m2 = board_after_m1.clone();
        board_after_m2.make_move(m2);

        let fresh_eval_m2 = fresh.sync_with_board(&board_after_m2, &brain, &ctx);
        assert_eq!(eval_m2, fresh_eval_m2, "push_move diverged from fresh sync on m2");

        // Pop ply 1: Backtrack to S1 (after m1)
        acc.pop_move(1);
        assert_eq!(
            acc.current_eval_out(&ctx),
            eval_m1,
            "pop_move(1) eval did not restore eval_m1"
        );
        fresh.sync_with_board(&board_after_m1, &brain, &ctx);
        for (i, (&a, &b)) in acc.membrane_potentials().iter().zip(fresh.membrane_potentials().iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "potential mismatch after pop_move(1) at cell {i}");
        }

        // Pop ply 0: Backtrack to root S0
        acc.pop_move(0);
        assert_eq!(
            acc.current_eval_out(&ctx),
            root_eval,
            "pop_move(0) eval did not restore root_eval"
        );
        for (i, (&a, &b)) in acc.membrane_potentials().iter().zip(root_potentials.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "potential mismatch after pop_move(0) at cell {i}");
        }
        assert_eq!(acc.claw_active(), &root_claws[..], "claw_active mismatch after pop_move(0)");
    }
}

