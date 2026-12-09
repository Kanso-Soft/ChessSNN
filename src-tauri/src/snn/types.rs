use crate::chess::{Board, Color, PieceType, Square};
use serde::{Deserialize, Serialize};

pub const NUM_INPUT_FEATURES: usize = 1024; // 768 pieces + 256 tactical & positional receptors
pub const NUM_KC_PER_HEMISPHERE: usize = 32768;
pub const TOTAL_KENYON_CELLS: usize = 65536; // 32768 White + 32768 Black
pub const CLAWS_PER_KC: usize = 8;
pub const BRANCHES_PER_KC: usize = CLAWS_PER_KC / 2; // 4 dendritic branches, claws paired (2b, 2b+1)
pub const TOP_K_ACTIVE_SPIKES: usize = 1792; // ~5.47% sparse activation (1792 / 32768, 3584 total)

pub const GAMMA_DENDRITIC: f32 = 0.75; // Non-linear dendritic coincidence amplification

// ---------------------------------------------------------------------------
// Evaluation calibration
// ---------------------------------------------------------------------------

/// Numerator of the spike-count normalisation `scale = EVAL_SCALE_C / sqrt(K)`.
///
/// The legacy formula was `100.0 / (K / 128.0) = 12800 / K`, i.e. `O(1/K)`.
/// That is only correct if the MBON weights of the *added* spikes have the same
/// mean as the existing ones. They do not: Top-K expansion appends the
/// **lowest-ranked** cells, whose MBON weights are uncorrelated with rank and
/// therefore approximately zero-mean. For zero-mean summands
/// `sd(sum_{k in S} W_k) = sigma * sqrt(K)`, so the scale-invariant divisor is
/// `sqrt(K)`, not `K`.
///
/// The constant is calibrated so that the baseline `K = TOP_K_ACTIVE_SPIKES`
/// reproduces the legacy magnitude exactly:
///   legacy(1792) = 12800 / 1792     = 7.142857
///   new(1792)    = C / sqrt(1792)   = C / 42.332
///   => C = 7.142857 * 42.332        = 302.37
/// Only the *dependence* on K changes; baseline behaviour is preserved.
pub const EVAL_SCALE_C: f32 = 302.37;

use std::sync::atomic::{AtomicU32, Ordering};

/// Hard clamp on the SNN contribution, in centipawns (±2 pawns by default).
///
/// Ensures neural evaluations act as a positional guide and cannot override
/// material losses (Knight = 320 cp, Rook = 500 cp, Queen = 900 cp).
///
/// This is the single source of truth for the default; the runtime value lives
/// in [`GLOBAL_SNN_CP_CLAMP`] and every reset path must come back to this
/// constant rather than repeating the literal.
pub const DEFAULT_SNN_CP_CLAMP: u32 = 200;

/// Inclusive bounds accepted from IPC and from `arena_stats.json`, both of
/// which are untrusted input.
pub const SNN_CP_CLAMP_MIN: u32 = 10;
pub const SNN_CP_CLAMP_MAX: u32 = 2000;

/// The user-tunable clamp.
///
/// This is *the setting*. It must never be read from inside a search: a value
/// that changes between two nodes of one tree makes their backed-up scores
/// incommensurable (FM-1). Searches read the frozen copy in
/// [`RootCtx::snn_cp_clamp`], which is taken once per position.
pub static GLOBAL_SNN_CP_CLAMP: AtomicU32 = AtomicU32::new(DEFAULT_SNN_CP_CLAMP);

#[inline]
pub fn get_global_snn_cp_clamp() -> f32 {
    GLOBAL_SNN_CP_CLAMP.load(Ordering::Relaxed) as f32
}

#[inline]
pub fn set_global_snn_cp_clamp(val: u32) {
    GLOBAL_SNN_CP_CLAMP.store(
        val.clamp(SNN_CP_CLAMP_MIN, SNN_CP_CLAMP_MAX),
        Ordering::Relaxed,
    );
}

/// Hard clamp on the Central Complex spatial bonus, in centipawns.
pub const CX_CP_CLAMP: i32 = 250;

// ---------------------------------------------------------------------------
// Octopamine (neurohormonal "panic" gain)
// ---------------------------------------------------------------------------

pub const OCTO_FRIENDLY_CHECK: f32 = 1.0;
pub const OCTO_ENEMY_CHECK: f32 = 0.7;
pub const OCTO_QUEEN_ATTACKED: f32 = 0.65;
/// Per-**game-ply** decay. Applied by `RootCtx::advance_from_history`, never
/// inside a search (see FM-1: a per-`evaluate()` decay made node values depend
/// on traversal order and on the wall-clock budget).
pub const OCTO_PLY_DECAY: f32 = 0.85;
pub const OCTO_FLOOR: f32 = 0.02;

// ---------------------------------------------------------------------------
// Short-Term Plasticity (receptor-level tension trace)
// ---------------------------------------------------------------------------

/// `rho = exp(-1/tau)` with `tau = 4` plies.
pub const STP_RHO: f32 = 0.779;
/// Trace level above which a decayed receptor still counts as active.
pub const STP_GATE: f32 = 0.35;

// ---------------------------------------------------------------------------
// BCM homeostatic sliding threshold
// ---------------------------------------------------------------------------

/// Target firing rate per cell = K / N = 1792 / 32768.
pub const BCM_TARGET_RATE: f32 = 0.0547;
/// Learning rate of the sliding threshold.
pub const BCM_THETA_LR: f32 = 0.002;
/// Exponential forgetting factor of the per-cell firing-rate estimate.
pub const BCM_RATE_DECAY: f32 = 0.99;
pub const THRESHOLD_MIN: f32 = 0.02;
pub const THRESHOLD_MAX: f32 = 2.5;

// ---------------------------------------------------------------------------
// Safe homeostatic sleep
// ---------------------------------------------------------------------------

/// Magnitude above which a weight is treated as anomalously inflated and gets
/// pulled back by the Oja-style radial term.
///
/// Everything below this is left **completely untouched**. The previous sleep
/// pass zeroed every `|w| < 0.025` and multiplied all survivors by `0.98`. A 1M
/// position distillation run deposits per-weight deltas on the order of
/// `0.010..0.020`, so that pass deleted the distilled knowledge outright and
/// shrank whatever survived — which is why the win rate collapsed from ~70% to
/// ~50% after a sleep cycle.
pub const SLEEP_OJA_RHO: f32 = 1.8;

/// Multiplier on the excess above [`SLEEP_OJA_RHO`]. At `0.20` and `|w| = 2.0`
/// the correction is about `-0.094` per sleep, so recovery from saturation takes
/// 2-3 sleep cycles without overshooting.
pub const SLEEP_OJA_ETA: f32 = 0.20;

/// One dendritic claw: a synapse from a receptor onto a Kenyon Cell.
///
/// The eligibility trace used to live here. It is *training* state, never read
/// during inference, and it now lives in [`crate::snn::EligibilityTraces`]:
/// that removes 4 bytes from the hottest struct in the engine and is what makes
/// per-colour credit assignment possible at all.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SynapseClaw {
    pub feature_idx: u16,
    pub weight: f32,
}

/// A Kenyon Cell.
///
/// Note the deliberate absence of `membrane_potential` and `fired`: those are
/// *scratch* state belonging to whoever is running the forward pass, not to the
/// connectome. Keeping them here forced `evaluate(&mut self)`, which (a) made
/// the search single-threaded by construction and (b) produced the FM-2 heat-map
/// aliasing bug. They now live in [`EvalScratch`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KenyonCell {
    pub claws: [SynapseClaw; CLAWS_PER_KC],
    pub threshold: f32,
    /// Exponentially-weighted firing rate, driving the BCM sliding threshold.
    #[serde(default)]
    pub fire_rate: f32,
    /// Ply index at which `fire_rate` was last brought up to date. Lets the BCM
    /// update stay `O(K)` while still applying the decay for the plies the cell
    /// stayed silent.
    #[serde(default)]
    pub bcm_last_ply: u32,
    /// Motor action projection (Descending Neuron link for Policy Head)
    #[serde(default)]
    pub motor_source: u8, // 0..63 square from which this KC votes for movement
    #[serde(default)]
    pub motor_target: u8, // 0..63 square to which this KC votes for destination
    #[serde(default)]
    pub motor_weight: f32, // Motor synaptic weight
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MBONNeuron {
    pub name: String,
    pub weights: Vec<f32>, // Size = TOTAL_KENYON_CELLS
    pub bias: f32,
}

// ---------------------------------------------------------------------------
// MotorHeat — policy head output for ONE specific position
// ---------------------------------------------------------------------------

/// Descending-neuron heat map produced by a forward pass.
///
/// This used to be cached on `FlyConnectome` (`cached_from_heat` /
/// `cached_to_heat`). That was FM-2: `quiescence()` internally calls
/// `evaluate()`, overwriting the cache, so the root of the hybrid search read
/// the heat map of an arbitrary quiescence leaf. Heat is derived state of a
/// *specific position* and is now passed explicitly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotorHeat {
    pub moves: [[f32; 64]; 64],
    pub source_heat: [f32; 64],
    pub target_heat: [f32; 64],
}

impl Default for MotorHeat {
    fn default() -> Self {
        Self {
            moves: [[0.0; 64]; 64],
            source_heat: [0.0; 64],
            target_heat: [0.0; 64],
        }
    }
}

impl MotorHeat {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn clear(&mut self) {
        for row in self.moves.iter_mut() {
            row.fill(0.0);
        }
        self.source_heat.fill(0.0);
        self.target_heat.fill(0.0);
    }

    #[inline]
    pub fn vote(&self, from_sq: usize, to_sq: usize) -> f32 {
        let from = from_sq & 63;
        let to = to_sq & 63;
        // Direct learned pair synergy + 2D spatial marginal projections (from/to attention)
        self.moves[from][to] + 0.25 * (self.source_heat[from] + self.target_heat[to])
    }
}

// ---------------------------------------------------------------------------
// RootCtx — evaluation context frozen for the whole duration of one search
// ---------------------------------------------------------------------------

/// Everything that modulates evaluation but is **not** a function of the board
/// alone: the STP tension trace, the octopamine level, and the Top-K / scale
/// derived from it.
///
/// # Invariant (FM-1)
///
/// > For all nodes `n1, n2` within a single search, `eval(n)` must be
/// > measurable with respect to `(position(n), root_ctx)` and nothing else.
///
/// Previously octopamine was mutated *inside* `evaluate()`, so:
///   * it decayed `0.85^n` with the number of expanded nodes, making evaluation
///     a function of the time budget and CPU speed (non-reproducible);
///   * `top_k` and therefore the cp scale differed between nodes of one tree,
///     so back-propagated values were not commensurable.
///
/// `RootCtx` is advanced exactly once per real game ply by
/// [`RootCtx::advance_from_history`] and is read-only (`&self`) during search.
#[derive(Debug, Clone)]
pub struct RootCtx {
    /// Per-receptor decaying tension trace, tau ~= 4 plies, **one vector per
    /// perspective** (index = `Color as usize`). The two hemispheres see
    /// perspective-flipped receptor vectors, so a single White-derived trace
    /// applied to the Black hemisphere would be spatially mirrored nonsense.
    pub stp_trace: [[f32; NUM_INPUT_FEATURES]; 2],
    /// Frozen neurohormonal gain in [0, 1].
    pub octopamine: f32,
    /// Active spikes per hemisphere, derived from `octopamine`.
    pub top_k: usize,
    /// Centipawn conversion factor `EVAL_SCALE_C / sqrt(top_k)`.
    pub eval_scale: f32,
    /// Frozen copy of [`GLOBAL_SNN_CP_CLAMP`], in centipawns.
    ///
    /// Snapshotted here rather than read inside `combine_eval` so that every
    /// node of one search clamps identically. Reading the atomic per node let
    /// a UI slider change the evaluation mid-tree, after which backed-up MCTS
    /// values and TT entries from different nodes were no longer comparable.
    pub snn_cp_clamp: f32,
    /// When false, `stp_trace` is ignored by feature gating. Search paths that
    /// must remain strictly Markovian (e.g. the accumulator equivalence test)
    /// use a context with STP disabled.
    pub stp_enabled: bool,
}

impl Default for RootCtx {
    fn default() -> Self {
        let mut ctx = Self {
            stp_trace: [[0.0; NUM_INPUT_FEATURES]; 2],
            octopamine: 0.0,
            top_k: TOP_K_ACTIVE_SPIKES,
            eval_scale: 0.0,
            snn_cp_clamp: DEFAULT_SNN_CP_CLAMP as f32,
            stp_enabled: true,
        };
        ctx.recompute_derived();
        ctx
    }
}

impl RootCtx {
    pub fn new() -> Self {
        Self::default()
    }

    /// A context with no temporal memory at all: no STP, no octopamine.
    /// Evaluation under this context is a pure function of the board.
    pub fn markovian() -> Self {
        let mut ctx = Self::default();
        ctx.stp_enabled = false;
        ctx
    }

    /// Octopamine implied by a position, independent of any history.
    pub fn octopamine_for_position(board: &Board) -> f32 {
        if board.in_check(board.side_to_move) {
            return OCTO_FRIENDLY_CHECK;
        }
        if board.in_check(board.side_to_move.opposite()) {
            return OCTO_ENEMY_CHECK;
        }
        let side_idx = board.side_to_move as usize;
        let friendly_queen = board.pieces[side_idx][PieceType::Queen as usize];
        if friendly_queen != 0 {
            let q_sq = Square(friendly_queen.trailing_zeros() as u8);
            if board.is_square_attacked(q_sq, board.side_to_move.opposite()) {
                return OCTO_QUEEN_ATTACKED;
            }
        }
        0.0
    }

    /// Dynamic APL sparsity: an octopamine burst relaxes lateral inhibition,
    /// widening Top-K from 1792 up to 3584 per hemisphere.
    #[inline]
    pub fn top_k_for(octopamine: f32) -> usize {
        ((TOP_K_ACTIVE_SPIKES as f32 * (1.0 + octopamine)) as usize)
            .clamp(TOP_K_ACTIVE_SPIKES, NUM_KC_PER_HEMISPHERE)
    }

    #[inline]
    pub fn recompute_derived(&mut self) {
        self.top_k = Self::top_k_for(self.octopamine);
        self.eval_scale = EVAL_SCALE_C / (self.top_k as f32).sqrt();
        // Taken here, at context construction, and never again for the life of
        // this context. Every `RootCtx` constructor funnels through this call.
        self.snn_cp_clamp = get_global_snn_cp_clamp();
    }

    /// Advance the context by exactly one **real** game ply.
    ///
    /// Call this once after a move is actually played on the board, never from
    /// inside a search.
    pub fn advance_from_history(&mut self, board: &Board) {
        // 1. Short-term plasticity: leaky integration of each perspective's
        //    receptor vector.
        let mut feats = [false; NUM_INPUT_FEATURES];
        for color in [Color::White, Color::Black] {
            crate::snn::connectome::FlyConnectome::extract_features_into(board, color, &mut feats);
            let trace = &mut self.stp_trace[color as usize];
            for i in 0..NUM_INPUT_FEATURES {
                let x = if feats[i] { 1.0f32 } else { 0.0f32 };
                trace[i] = STP_RHO * trace[i] + (1.0 - STP_RHO) * x;
            }
        }

        // 2. Octopamine: position-driven surge, otherwise per-ply decay.
        let surge = Self::octopamine_for_position(board);
        if surge > 0.0 {
            self.octopamine = surge;
        } else {
            self.octopamine *= OCTO_PLY_DECAY;
            if self.octopamine < OCTO_FLOOR {
                self.octopamine = 0.0;
            }
        }

        self.recompute_derived();
    }

    /// One-shot context for a position with no prior history. Used by UI probes,
    /// tests and any caller that just wants "the evaluation of this FEN".
    pub fn for_position(board: &Board) -> Self {
        let mut ctx = Self::default();
        ctx.octopamine = Self::octopamine_for_position(board);
        ctx.recompute_derived();
        ctx
    }

    /// Reset temporal state at the start of a new game.
    pub fn reset(&mut self) {
        self.stp_trace[0].fill(0.0);
        self.stp_trace[1].fill(0.0);
        self.octopamine = 0.0;
        self.recompute_derived();
    }

    /// True if receptor `i` of the given perspective is still under residual
    /// tension.
    #[inline(always)]
    pub fn stp_active(&self, color: Color, i: usize) -> bool {
        self.stp_enabled && self.stp_trace[color as usize][i] > STP_GATE
    }
}

// ---------------------------------------------------------------------------
// EvalScratch — per-thread reusable buffers
// ---------------------------------------------------------------------------

/// All mutable state of a forward pass.
///
/// The legacy `evaluate()` allocated, on **every single call**:
///   * `Vec<(usize, f32)>` of 65536 entries      = 1024 KB
///   * two `to_vec()` slices of 32768 entries    =  512 KB
///   * `active_indices` + a `clone()` of it      =   ~28 KB
/// i.e. ~1.5 MB of allocation per evaluated node. All of it is now pre-allocated
/// once and reused.
///
/// One `EvalScratch` per thread; it is never shared.
pub struct EvalScratch {
    /// Membrane potential of every Kenyon Cell.
    pub potential: Vec<f32>,
    /// Firing bitset, 65536 bits = 1024 u64 (vs 64 KB of `bool`).
    pub fired: Vec<u64>,
    /// Reusable Top-K selection buffer.
    pub sel: Vec<(u32, f32)>,
    /// Indices of firing cells for the current position.
    pub spikes: Vec<u32>,
    /// Policy head output for the current position.
    pub heat: MotorHeat,
    /// Receptor vectors, kept here to avoid 1 KB stack copies per call.
    pub feats_white: [bool; NUM_INPUT_FEATURES],
    pub feats_black: [bool; NUM_INPUT_FEATURES],
    /// Per-cell bitmask of claws whose receptor was active on this position.
    ///
    /// Produced as a by-product of the forward pass and consumed by
    /// [`crate::snn::EligibilityTraces::tag`], so that plasticity tags only the
    /// synapses that actually carried signal instead of all eight claws of a
    /// firing cell.
    pub claw_mask: Vec<u8>,
    /// Per-(block, claw) activity bitmask for the dense kernels, laid out the
    /// way the SIMD sweep wants it: byte `bi * CLAWS_PER_KC + c` holds one bit
    /// per cell of block `bi`, so a block's eight claws are eight contiguous
    /// loads.
    ///
    /// Derived once per position from the same CSR index the sparse kernel
    /// walks, which costs one scattered write per *active* claw (~29k) instead
    /// of one bit test per cell-claw pair (524,288). The latter was measured at
    /// 245 us of a 439 us forward pass, i.e. more than the arithmetic and the
    /// whole 3.25 MB weight sweep put together.
    pub lane_masks: Vec<u8>,
    /// Cells the sparse kernel touched on the last pass, i.e. the only cells
    /// whose `claw_mask` and `potential` entries are meaningful after it runs.
    /// Kept so the next pass can clear exactly those instead of memsetting the
    /// whole 64 KB mask array.
    pub sparse_touched: Vec<u32>,
    /// True when `claw_mask` was last written by a kernel other than the sparse
    /// one, so `sparse_touched` no longer describes which entries are non-zero.
    ///
    /// The sparse kernel clears only the cells it touched last time, which is a
    /// large saving over memsetting 64 KB — but it is only valid while the
    /// sparse kernel is the sole writer. A dense pass with `want_claw_mask`
    /// writes all 65,536 entries, and an incremental clear would then leave
    /// stale non-zero masks behind, so cells would fail the `mask == 0` test,
    /// never enter the touched list, and accumulate claw bits on top of a
    /// previous position's.
    sparse_mask_foreign: bool,
    /// Whether `claw_mask` reflects the position of the most recent forward
    /// pass. Search-mode passes skip building it, and tagging plasticity from a
    /// stale mask would silently credit the wrong synapses — so reads go
    /// through [`EvalScratch::claw_mask`], which panics instead.
    claw_mask_valid: bool,
    /// Number of white-hemisphere spikes in `spikes` (the rest are black).
    pub spikes_white: u32,
}

impl Default for EvalScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl EvalScratch {
    pub fn new() -> Self {
        Self {
            potential: vec![0.0; TOTAL_KENYON_CELLS],
            fired: vec![0u64; TOTAL_KENYON_CELLS / 64],
            sel: Vec::with_capacity(NUM_KC_PER_HEMISPHERE),
            spikes: Vec::with_capacity(NUM_KC_PER_HEMISPHERE),
            heat: MotorHeat::new(),
            feats_white: [false; NUM_INPUT_FEATURES],
            feats_black: [false; NUM_INPUT_FEATURES],
            claw_mask: vec![0u8; TOTAL_KENYON_CELLS],
            lane_masks: vec![0u8; crate::snn::soa::N_BLOCKS * CLAWS_PER_KC],
            sparse_touched: Vec::with_capacity(TOTAL_KENYON_CELLS / 2),
            sparse_mask_foreign: false,
            claw_mask_valid: false,
            spikes_white: 0,
        }
    }

    #[inline]
    pub fn is_fired(&self, idx: u32) -> bool {
        let i = idx as usize;
        (self.fired[i / 64] >> (i % 64)) & 1 == 1
    }

    #[inline]
    pub fn spikes(&self) -> &[u32] {
        &self.spikes
    }

    /// Per-cell claw mask of the last forward pass.
    ///
    /// # Panics
    ///
    /// If the last pass ran in search mode and did not build the mask. That is
    /// a programming error: plasticity would otherwise tag synapses according
    /// to some earlier, unrelated position.
    #[inline]
    pub fn claw_mask(&self) -> &[u8] {
        assert!(
            self.claw_mask_valid,
            "claw_mask is stale: the last forward pass ran in search mode. \
             Use evaluate_for_training() when the result feeds plasticity."
        );
        &self.claw_mask
    }

    #[inline]
    pub fn claw_mask_is_valid(&self) -> bool {
        self.claw_mask_valid
    }

    #[inline]
    pub fn set_claw_mask_valid(&mut self, valid: bool) {
        self.claw_mask_valid = valid;
    }

    /// Record that a non-sparse kernel has just written the whole mask array.
    #[inline]
    pub fn mark_mask_written_densely(&mut self) {
        self.sparse_mask_foreign = true;
    }

    /// Take the flag, telling the sparse kernel whether it must do a full clear.
    #[inline]
    pub fn take_mask_foreign(&mut self) -> bool {
        std::mem::replace(&mut self.sparse_mask_foreign, false)
    }

    #[inline]
    pub fn heat(&self) -> &MotorHeat {
        &self.heat
    }

    /// Total bytes held by the reusable buffers. Used by the allocation test.
    pub fn allocated_bytes(&self) -> usize {
        self.potential.capacity() * std::mem::size_of::<f32>()
            + self.fired.capacity() * std::mem::size_of::<u64>()
            + self.sel.capacity() * std::mem::size_of::<(u32, f32)>()
            + self.spikes.capacity() * std::mem::size_of::<u32>()
            + self.claw_mask.capacity()
            + self.sparse_touched.capacity() * std::mem::size_of::<u32>()
    }
}

// ---------------------------------------------------------------------------
// EvalOut — result of a forward pass
// ---------------------------------------------------------------------------

/// Scalar result of [`FlyConnectome::evaluate`].
///
/// Deliberately `Copy` and allocation-free. The spike list and the heat map are
/// *not* inlined here: a `Vec<u32>` field would reintroduce one allocation per
/// evaluated node, defeating the whole point of [`EvalScratch`]. They live in
/// the scratch buffer and are read via `sc.spikes()` / `sc.heat()` immediately
/// after the call. Callers that need an owned, serialisable snapshot (the UI,
/// telemetry) use [`FlyConnectome::telemetry_from`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvalOut {
    /// Absolute evaluation in centipawns (> 0 favours White).
    pub cp: i32,
    /// Evaluation from the side-to-move's perspective.
    pub side_adjusted: i32,
    /// Raw MBON readout before centipawn conversion.
    pub raw_mbon: f32,
    /// Material balance component, in centipawns.
    pub material_cp: i32,
    /// Central Complex component, in centipawns (already clamped).
    pub cx_cp: i32,
    pub spikes_white: u32,
    pub spikes_black: u32,
    pub win_probability: f32,
    /// Top-K actually used, copied from the context for traceability.
    pub top_k: usize,
}

impl EvalOut {
    #[inline]
    pub fn total_spikes(&self) -> u32 {
        self.spikes_white + self.spikes_black
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainTelemetry {
    pub active_spikes_white: u32,
    pub active_spikes_black: u32,
    pub total_active_spikes: u32,
    pub dopamine_level: f32,
    #[serde(default)]
    pub octopamine_level: f32,
    #[serde(default)]
    pub pam_level: f32,
    #[serde(default)]
    pub ppl1_level: f32,
    pub recent_reward: f32,
    pub eval_centipawns: i32,
    pub win_probability: f32,
    pub generation: u64,
    pub games_played: u64,
    pub active_kc_indices: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepReport {
    /// Always `0` since the safe-sleep rewrite. Retained so that persisted
    /// reports and the existing UI keep deserialising.
    pub synapses_pruned: usize,
    pub total_synapses_examined: usize,
    /// Number of weights the Oja radial term actually pulled back.
    pub weights_normalized: usize,
    /// Now reports [`SLEEP_OJA_RHO`], the regularisation threshold, rather than
    /// a pruning cutoff.
    pub noise_cutoff: f32,
    pub memory_retention_pct: f32,
    pub duration_ms: u64,
    pub message: String,
    /// Eligibility traces cleared. Zero when sleep is invoked without a
    /// training session's [`crate::snn::EligibilityTraces`] to clear.
    #[serde(default)]
    pub traces_cleared: usize,
    /// Largest absolute weight seen before regularisation. A value pinned at the
    /// clamp is the signature of the rank-collapse pathology.
    #[serde(default)]
    pub max_abs_weight_before: f32,
    #[serde(default)]
    pub max_abs_weight_after: f32,
}
