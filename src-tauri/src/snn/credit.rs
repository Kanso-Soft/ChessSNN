use super::types::{CLAWS_PER_KC, TOTAL_KENYON_CELLS};
use crate::chess::Color;

/// Total number of Kenyon Cell input synapses: 65,536 cells x 8 claws.
pub const TOTAL_CLAWS: usize = TOTAL_KENYON_CELLS * CLAWS_PER_KC;

/// Decay of the eligibility trace, applied **per own move**, not per ply.
pub const TRACE_DECAY: f32 = 0.85;

/// Multiplier applied to a trace once its credit has been cashed in.
pub const TRACE_POST_REWARD_DECAY: f32 = 0.5;

/// Per-colour synaptic eligibility traces.
///
/// # Why this does not live on `FlyConnectome`
///
/// A trace is *training* state, not brain state. It was already
/// `#[serde(skip)]`, it is never read during inference, and keeping it inside
/// `SynapseClaw` cost 4 bytes in the hottest struct in the engine (12 -> 8
/// bytes per claw, 112 -> 84 bytes per Kenyon Cell once removed).
///
/// # Why the traces are split by colour
///
/// In self-play both sides are driven by the *same* connectome. The hemispheres
/// do not separate the players: `evaluate` lights up cells in both hemispheres
/// on every position, because a hemisphere encodes a *perspective*, not an
/// identity. A single shared trace would therefore reinforce the winner's and
/// the loser's decisions identically and the learning signal would cancel to
/// approximately zero. Credit has to be split by *who made the move*.
///
/// # Why the trace is gated on claw activity
///
/// The previous implementation incremented every one of a firing cell's eight
/// claws by `1.0`:
///
/// ```text
/// for claw in &mut cell.claws { claw.eligibility_trace += 1.0; }
/// ```
///
/// Since every other write site also touched all eight identically, the traces
/// of a cell's claws were provably equal at all times, and so were their weight
/// deltas. The differences between claw weights inside a cell were therefore
/// frozen at their random initialisation forever:
///
/// ```text
/// w_c(t) - w_c'(t) = w_c(0) - w_c'(0) = const
/// ```
///
/// Only the common mode could learn, so the effective capacity of the KC layer
/// was 65,536 parameters rather than 524,288. Tagging only the synapses whose
/// receptor was actually active is both the biologically correct rule (synaptic
/// eligibility, not somatic) and what restores the missing 8x of capacity.
pub struct EligibilityTraces {
    /// Indexed `[Color as usize][global_claw_index]`.
    /// Global claw index of claw `c` in cell `k` is `k * CLAWS_PER_KC + c`.
    trace: [Box<[f32]>; 2],
}

impl Default for EligibilityTraces {
    fn default() -> Self {
        Self::new()
    }
}

impl EligibilityTraces {
    pub fn new() -> Self {
        Self {
            trace: [
                vec![0.0f32; TOTAL_CLAWS].into_boxed_slice(),
                vec![0.0f32; TOTAL_CLAWS].into_boxed_slice(),
            ],
        }
    }

    #[inline]
    pub fn side(&self, side: Color) -> &[f32] {
        &self.trace[side as usize]
    }

    #[inline]
    pub fn side_mut(&mut self, side: Color) -> &mut [f32] {
        &mut self.trace[side as usize]
    }

    #[inline]
    pub fn get(&self, side: Color, cell: usize, claw: usize) -> f32 {
        self.trace[side as usize][cell * CLAWS_PER_KC + claw]
    }

    /// Tag the synapses that took part in one decision by `side`.
    ///
    /// `claw_mask[k]` is the bitmask of claws of cell `k` whose receptor was
    /// active, as produced by the forward pass ([`crate::snn::EvalScratch`]) or
    /// by the incremental accumulator.
    ///
    /// The decay is applied to this colour's track only. The opposite side's
    /// track is left completely alone, so its traces age **per own move** rather
    /// than per ply — which is the right discount for credit assignment, since
    /// a player's decisions are spaced two plies apart.
    pub fn tag(&mut self, side: Color, spikes: &[u32], claw_mask: &[u8]) {
        debug_assert_eq!(claw_mask.len(), TOTAL_KENYON_CELLS);

        let track = &mut self.trace[side as usize];

        for t in track.iter_mut() {
            *t *= TRACE_DECAY;
        }

        for &idx in spikes {
            let cell = idx as usize;
            let mask = claw_mask[cell];
            if mask == 0 {
                continue;
            }
            let base = cell * CLAWS_PER_KC;
            for c in 0..CLAWS_PER_KC {
                if (mask >> c) & 1 == 1 {
                    track[base + c] += 1.0;
                }
            }
        }
    }

    /// Multiply one colour's whole track by a factor (post-reward decay).
    pub fn scale_side(&mut self, side: Color, factor: f32) {
        for t in self.trace[side as usize].iter_mut() {
            *t *= factor;
        }
    }

    pub fn reset(&mut self) {
        self.trace[0].fill(0.0);
        self.trace[1].fill(0.0);
    }

    pub fn reset_side(&mut self, side: Color) {
        self.trace[side as usize].fill(0.0);
    }

    /// Number of synapses currently carrying a non-zero trace, across both
    /// colours. Reported by the sleep pass as the amount of fatigue cleared.
    pub fn nonzero_count(&self) -> usize {
        self.trace[0].iter().filter(|t| **t != 0.0).count()
            + self.trace[1].iter().filter(|t| **t != 0.0).count()
    }

    /// Largest trace value on either track; useful for spotting a runaway.
    pub fn max_trace(&self) -> f32 {
        let m0 = self.trace[0].iter().copied().fold(0.0f32, f32::max);
        let m1 = self.trace[1].iter().copied().fold(0.0f32, f32::max);
        m0.max(m1)
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.trace[0].len() + self.trace[1].len()) * std::mem::size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask_all() -> Vec<u8> {
        vec![0xFF; TOTAL_KENYON_CELLS]
    }

    #[test]
    fn tag_respects_claw_mask() {
        let mut tr = EligibilityTraces::new();
        let mut mask = vec![0u8; TOTAL_KENYON_CELLS];
        // Only claws 0 and 3 of cell 7 had an active receptor.
        mask[7] = 0b0000_1001;

        tr.tag(Color::White, &[7], &mask);

        assert_eq!(tr.get(Color::White, 7, 0), 1.0);
        assert_eq!(tr.get(Color::White, 7, 3), 1.0);
        for c in [1usize, 2, 4, 5, 6, 7] {
            assert_eq!(
                tr.get(Color::White, 7, c),
                0.0,
                "claw {} had no active receptor and must not be tagged",
                c
            );
        }
    }

    #[test]
    fn claws_of_one_cell_diverge() {
        // The whole point of the gate: two claws of the same cell must be able
        // to accumulate different credit.
        let mut tr = EligibilityTraces::new();
        let mut mask = vec![0u8; TOTAL_KENYON_CELLS];

        mask[0] = 0b0000_0011; // claws 0 and 1
        tr.tag(Color::White, &[0], &mask);
        mask[0] = 0b0000_0001; // only claw 0
        tr.tag(Color::White, &[0], &mask);

        let c0 = tr.get(Color::White, 0, 0);
        let c1 = tr.get(Color::White, 0, 1);
        assert_eq!(c0, TRACE_DECAY * 1.0 + 1.0);
        assert_eq!(c1, TRACE_DECAY * 1.0);
        assert_ne!(c0, c1, "claw traces inside one cell must be able to differ");
    }

    #[test]
    fn colour_tracks_are_independent() {
        let mut tr = EligibilityTraces::new();
        let mask = mask_all();

        tr.tag(Color::White, &[1], &mask);
        assert_eq!(tr.get(Color::White, 1, 0), 1.0);
        assert_eq!(tr.get(Color::Black, 1, 0), 0.0);

        // Tagging Black must not decay White's track.
        tr.tag(Color::Black, &[1], &mask);
        assert_eq!(tr.get(Color::White, 1, 0), 1.0, "White aged on Black's move");
        assert_eq!(tr.get(Color::Black, 1, 0), 1.0);
    }

    #[test]
    fn trace_is_bounded_by_geometric_series() {
        let mut tr = EligibilityTraces::new();
        let mask = mask_all();
        for _ in 0..500 {
            tr.tag(Color::White, &[2], &mask);
        }
        // Fixed point of e <- 0.85 e + 1 is 1 / (1 - 0.85) = 6.666...
        let e = tr.get(Color::White, 2, 0);
        assert!((e - 1.0 / (1.0 - TRACE_DECAY)).abs() < 1e-3, "trace = {}", e);
    }
}
