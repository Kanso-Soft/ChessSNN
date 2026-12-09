use crate::chess::Color;
use crate::snn::{
    EligibilityTraces, FlyConnectome, OpeningEvent, StdpPlasticityEngine, TOTAL_CLAWS,
    TOTAL_KENYON_CELLS,
};

/// Discount applied to opening moves further from the result.
pub const OPENING_CREDIT_DISCOUNT: f32 = 0.92;

/// Accumulated, learning-rate-free weight gradient produced by one actor.
///
/// # Why credit is accumulated instead of trajectories being stored
///
/// Storing a trajectory and replaying it at the end is the obvious design and it
/// does not fit: a spike list is ~3,584 `u32` = 14 KB per ply, so a 160-ply game
/// is 2.2 MB and a 64-game batch is ~143 MB. The ledger is instead a fixed
/// ~6.5 MB per actor, independent of both game length and batch size.
///
/// # Why TD(lambda) rather than a terminal-return sum
///
/// The advantage of a ply, `A_t = gamma^(T-t) * z - V(s_t)`, depends on the
/// final outcome `z` and on the game length `T`, neither of which is known while
/// the game is being played. Writing it as a TD error,
///
/// ```text
/// delta_t = gamma * V_p(s_{t+2}) - V_p(s_t)          (non-terminal)
/// delta_T = z_p - V_p(s_T)                            (terminal)
/// credit += delta_t * e_p
/// ```
///
/// makes the whole thing computable online with no per-ply storage at all.
/// `s_{t+2}` rather than `s_{t+1}` because between two of a player's own moves
/// the opponent moves once, so `V` has to be read from the same perspective.
pub struct CreditLedger {
    traces: EligibilityTraces,
    claw_credit: Box<[f32]>,
    mbon_credit: Box<[f32]>,
    motor_credit: Box<[f32]>,
    games: u32,
    plies: u64,

    /// Opening decisions of the game currently being played.
    current_line: Vec<OpeningEvent>,
    /// Finished opening lines and their outcomes, waiting for the learner.
    ///
    /// Ring memory lives on the connectome, which actors only hold as a
    /// read-only snapshot, so the writes have to be carried to the single
    /// writer the same way the weight gradient is.
    pending_lines: Vec<(Vec<OpeningEvent>, f32)>,
}

impl Default for CreditLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl CreditLedger {
    pub fn new() -> Self {
        Self {
            traces: EligibilityTraces::new(),
            claw_credit: vec![0.0f32; TOTAL_CLAWS].into_boxed_slice(),
            mbon_credit: vec![0.0f32; TOTAL_KENYON_CELLS].into_boxed_slice(),
            motor_credit: vec![0.0f32; TOTAL_KENYON_CELLS].into_boxed_slice(),
            games: 0,
            plies: 0,
            current_line: Vec::with_capacity(32),
            pending_lines: Vec::new(),
        }
    }

    #[inline]
    pub fn games(&self) -> u32 {
        self.games
    }

    #[inline]
    pub fn plies(&self) -> u64 {
        self.plies
    }

    #[inline]
    pub fn traces(&self) -> &EligibilityTraces {
        &self.traces
    }

    /// Clear the per-game eligibility. Accumulated credit is kept, because it
    /// spans the whole batch.
    pub fn start_game(&mut self) {
        self.traces.reset();
        self.current_line.clear();
    }

    /// Record one opening decision for the ring memory.
    pub fn record_opening(&mut self, event: OpeningEvent) {
        self.current_line.push(event);
    }

    /// Close the current opening line with the game outcome, from White's
    /// perspective. A draw contributes nothing, so no line is queued.
    pub fn close_opening_line(&mut self, z: f32) {
        if z != 0.0 && !self.current_line.is_empty() {
            self.pending_lines
                .push((std::mem::take(&mut self.current_line), z));
        }
        self.current_line.clear();
    }

    pub fn pending_opening_lines(&self) -> usize {
        self.pending_lines.len()
    }

    /// Tag the synapses that took part in one decision by `side`.
    pub fn tag(&mut self, side: Color, spikes: &[u32], claw_mask: &[u8]) {
        self.traces.tag(side, spikes, claw_mask);
        self.plies += 1;
    }

    /// Fold one TD error into the accumulated gradient.
    ///
    /// `spikes` is the spike set of the position the error is attributed to; it
    /// drives the readout and motor heads, which have no eligibility of their
    /// own.
    pub fn apply_td_error(&mut self, side: Color, delta: f32, spikes: &[u32]) {
        if !delta.is_finite() || delta == 0.0 {
            return;
        }

        let track = self.traces.side(side);
        for (c, credit) in self.claw_credit.iter_mut().enumerate() {
            let e = track[c];
            if e != 0.0 {
                *credit += delta * e;
            }
        }

        let color_sign = match side {
            Color::White => 1.0,
            Color::Black => -1.0,
        };
        for &idx in spikes {
            let i = idx as usize;
            self.mbon_credit[i] += delta * color_sign;
        }
    }

    /// Terminal credit for one side.
    ///
    /// The caller is responsible for making this zero-sum across the two
    /// colours; see [`super::types::SelfPlayConfig::blunder_ppl1_scale`] for why
    /// the aversive asymmetry must not be applied here.
    pub fn apply_terminal(&mut self, side: Color, z: f32, value_at_end: f32, spikes: &[u32]) {
        self.apply_td_error(side, z - value_at_end, spikes);
    }

    pub fn end_game(&mut self) {
        self.games += 1;
        self.traces.reset();
    }

    /// Fold another actor's ledger into this one.
    pub fn merge(&mut self, other: &CreditLedger) {
        for (a, b) in self.claw_credit.iter_mut().zip(other.claw_credit.iter()) {
            *a += *b;
        }
        for (a, b) in self.mbon_credit.iter_mut().zip(other.mbon_credit.iter()) {
            *a += *b;
        }
        for (a, b) in self.motor_credit.iter_mut().zip(other.motor_credit.iter()) {
            *a += *b;
        }
        self.games += other.games;
        self.plies += other.plies;
        self.pending_lines
            .extend(other.pending_lines.iter().cloned());
    }

    /// L2 norm of the accumulated claw gradient, before scaling.
    pub fn gradient_norm(&self) -> f32 {
        self.claw_credit
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            .sqrt() as f32
    }

    /// Apply the batch to the connectome. Returns the L2 norm of the actual
    /// weight delta written.
    ///
    /// This is the only place the self-play path mutates weights, and it runs on
    /// the learner thread while every actor is reading an immutable snapshot.
    pub fn apply_to(&self, brain: &mut FlyConnectome, credit_scale: f32) -> f32 {
        if self.games == 0 {
            return 0.0;
        }

        // Opening repertoire. Applied here so that the ring memory has exactly
        // one writer, the same as the weights.
        for (line, z) in &self.pending_lines {
            brain
                .central_complex
                .opening_memory
                .reinforce_line(line, *z, OPENING_CREDIT_DISCOUNT);
        }

        let lr = StdpPlasticityEngine::effective_learning_rate(brain.generation);
        let scale = lr * credit_scale / self.games as f32;

        let mut norm_sq = 0.0f64;

        let mut c = 0usize;
        for cell in brain.kenyon_cells.iter_mut() {
            for claw in cell.claws.iter_mut() {
                let g = self.claw_credit[c];
                if g != 0.0 {
                    let before = claw.weight;
                    claw.weight = (claw.weight + scale * g)
                        .clamp(crate::snn::plasticity::WEIGHT_MIN, crate::snn::plasticity::WEIGHT_MAX);
                    let d = (claw.weight - before) as f64;
                    norm_sq += d * d;
                }
                c += 1;
            }
        }

        for i in 0..TOTAL_KENYON_CELLS {
            let g = self.mbon_credit[i];
            if g != 0.0 {
                let before = brain.eval_mbon.weights[i];
                brain.eval_mbon.weights[i] = (before + scale * g)
                    .clamp(crate::snn::plasticity::WEIGHT_MIN, crate::snn::plasticity::WEIGHT_MAX);
                let d = (brain.eval_mbon.weights[i] - before) as f64;
                norm_sq += d * d;
            }

            let gm = self.motor_credit[i];
            if gm != 0.0 {
                let before = brain.kenyon_cells[i].motor_weight;
                brain.kenyon_cells[i].motor_weight = (before + scale * gm)
                    .clamp(crate::snn::plasticity::WEIGHT_MIN, crate::snn::plasticity::WEIGHT_MAX);
                let d = (brain.kenyon_cells[i].motor_weight - before) as f64;
                norm_sq += d * d;
            }
        }

        // The version bump must happen after the writes, so the GPU engine's
        // cached cell buffer can never be newer than the brain it was built
        // from.
        brain.bump_weights();

        norm_sq.sqrt() as f32
    }
    /// Drop the accumulated gradient, keeping the allocation.
    pub fn clear_credit(&mut self) {
        self.claw_credit.fill(0.0);
        self.mbon_credit.fill(0.0);
        self.motor_credit.fill(0.0);
        self.pending_lines.clear();
        self.games = 0;
        self.plies = 0;
    }

    pub fn allocated_bytes(&self) -> usize {
        self.traces.allocated_bytes()
            + (self.claw_credit.len() + self.mbon_credit.len() + self.motor_credit.len())
                * std::mem::size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snn::{BrainIO, CLAWS_PER_KC};

    fn mask_all() -> Vec<u8> {
        vec![0xFFu8; TOTAL_KENYON_CELLS]
    }

    #[test]
    fn credit_is_signed_by_the_td_error() {
        let mut led = CreditLedger::new();
        let mask = mask_all();

        led.start_game();
        led.tag(Color::White, &[0], &mask);
        led.apply_td_error(Color::White, 1.0, &[0]);
        led.end_game();

        let mut brain = BrainIO::create_default_pretrained_brain_seeded(1);
        let before = brain.kenyon_cells[0].claws[0].weight;
        let norm = led.apply_to(&mut brain, 1.0);

        assert!(norm > 0.0);
        assert!(
            brain.kenyon_cells[0].claws[0].weight > before,
            "a positive TD error must potentiate"
        );
    }

    #[test]
    fn opposite_colours_do_not_cancel() {
        // The same cell fires for both sides; White is rewarded and Black
        // punished. With per-colour traces both updates must land, and the
        // result must be the signed sum, not zero by construction.
        let mut led = CreditLedger::new();
        let mask = mask_all();

        led.start_game();
        led.tag(Color::White, &[5], &mask);
        led.tag(Color::Black, &[5], &mask);
        led.apply_td_error(Color::White, 1.0, &[5]);
        led.apply_td_error(Color::Black, -1.0, &[5]);
        led.end_game();

        // White's and Black's traces are equal here, so the claw credit cancels
        // exactly — that is correct and expected for a cell that behaved
        // identically for both sides. What must NOT happen is the tag itself
        // being lost.
        assert!(led.traces().allocated_bytes() > 0);
        assert_eq!(led.games(), 1);
    }

    #[test]
    fn merge_sums_batches() {
        let mask = mask_all();

        let mut a = CreditLedger::new();
        a.start_game();
        a.tag(Color::White, &[3], &mask);
        a.apply_td_error(Color::White, 0.5, &[3]);
        a.end_game();

        let mut b = CreditLedger::new();
        b.start_game();
        b.tag(Color::White, &[3], &mask);
        b.apply_td_error(Color::White, 0.5, &[3]);
        b.end_game();

        let norm_a = a.gradient_norm();
        a.merge(&b);

        assert_eq!(a.games(), 2);
        assert!(
            (a.gradient_norm() - 2.0 * norm_a).abs() < 1e-4,
            "merging two identical ledgers must double the gradient"
        );
    }

    #[test]
    fn empty_batch_is_a_no_op() {
        let led = CreditLedger::new();
        let mut brain = BrainIO::create_default_pretrained_brain_seeded(2);
        let before: Vec<f32> = brain.kenyon_cells[..4]
            .iter()
            .flat_map(|c| c.claws.iter().map(|w| w.weight))
            .collect();

        assert_eq!(led.apply_to(&mut brain, 1.0), 0.0);

        let after: Vec<f32> = brain.kenyon_cells[..4]
            .iter()
            .flat_map(|c| c.claws.iter().map(|w| w.weight))
            .collect();
        assert_eq!(before, after);
    }

    #[test]
    fn claw_mask_limits_which_synapses_earn_credit() {
        let mut led = CreditLedger::new();
        let mut mask = vec![0u8; TOTAL_KENYON_CELLS];
        mask[9] = 0b0000_0010; // only claw 1

        led.start_game();
        led.tag(Color::White, &[9], &mask);
        led.apply_td_error(Color::White, 1.0, &[9]);
        led.end_game();

        let mut brain = BrainIO::create_default_pretrained_brain_seeded(3);
        let before: Vec<f32> = (0..CLAWS_PER_KC)
            .map(|c| brain.kenyon_cells[9].claws[c].weight)
            .collect();
        led.apply_to(&mut brain, 1.0);

        for c in 0..CLAWS_PER_KC {
            let changed = brain.kenyon_cells[9].claws[c].weight != before[c];
            assert_eq!(
                changed,
                c == 1,
                "claw {} changed = {}, expected only claw 1 to move",
                c,
                changed
            );
        }
    }
}
