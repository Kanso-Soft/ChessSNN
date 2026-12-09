use super::connectome::{
    combine_eval, material_balance, select_top_k_candidates, select_top_k_soa, FlyConnectome,
};
use super::types::*;
use crate::chess::{Board, Color};

/// Kenyon Cells per AoSoA block: one AVX2 `__m256` of lanes.
pub const BLOCK: usize = 8;
pub const N_BLOCKS: usize = TOTAL_KENYON_CELLS / BLOCK;

/// Hot data for `BLOCK` Kenyon Cells, laid out claw-major.
///
/// `feat[c * BLOCK + j]` and `w[c * BLOCK + j]` are claw `c` of cell `j`, so
/// `w[c * BLOCK .. c * BLOCK + BLOCK]` is exactly one 256-bit vector holding
/// claw `c` of all eight cells. The whole branch computation then runs 8 cells
/// wide with no shuffles at all.
///
/// 128 + 256 = 384 bytes = six cache lines exactly, with no padding. The
/// threshold lives in a separate linear array because the forward pass streams
/// it once per cell rather than per claw.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct KcBlock {
    pub feat: [u16; CLAWS_PER_KC * BLOCK],
    pub w: [f32; CLAWS_PER_KC * BLOCK],
}

impl Default for KcBlock {
    fn default() -> Self {
        Self {
            feat: [0; CLAWS_PER_KC * BLOCK],
            w: [0.0; CLAWS_PER_KC * BLOCK],
        }
    }
}

/// Which forward-pass kernel to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalKernel {
    /// Portable reference implementation. The single source of truth: every
    /// other kernel is tested for **bit-exact** agreement with it.
    Scalar,
    Avx2,
    Avx512,
    /// Picks between the dense and sparse kernels per position, from the exact
    /// amount of work each would do. This is the default.
    Auto,
    /// Skips every cell that has no active claw at all.
    ///
    /// Such a cell has a membrane potential of exactly `0.0`, and since every
    /// threshold is strictly positive it can never win Top-K. Measured density
    /// says 58-85% of the 65,536 cells are in that state on a typical position.
    /// What that *used* to imply about cost turned out to be wrong: the dense
    /// kernels' expense was not the 3.25 MB sweep but the 524,288 per-cell-claw
    /// bit tests they used to derive their lane masks, and once those are built
    /// once per position from this kernel's own CSR index, the dense path beats
    /// sparse above ~11.6k active claws. See [`SPARSE_CLAW_BUDGET`].
    Sparse,
    /// Hardware WebGPU compute shader pipeline (DirectX 12 / Vulkan / Metal).
    WebGpu,
}

/// Active-claw count at which the sparse and dense kernels cost the same.
///
/// Re-measured in search mode (`want_claw_mask = false`, best of 3 x 150
/// back-to-back evals) *after* the dense kernels stopped deriving their own lane
/// masks, which made them roughly twice as fast and moved the whole curve down
/// by a factor of ~2.6. Sparse/dense wall time by exact work count:
///
/// | claws  | 10,573 | 12,594 | 14,986 | 16,967 | 24,211 | 25,726 | 29,298 | 34,434 |
/// |--------|--------|--------|--------|--------|--------|--------|--------|--------|
/// | ratio  | 0.89   | 1.07   | 1.25   | 1.36   | 1.72   | 1.85   | 2.06   | 2.25   |
///
/// So parity sits near 11.6k and the previous 28k was buying a 1.9x *loss* on
/// every crowded endgame and early middlegame. The sparse win that is left is
/// narrow -- 11% at 10.6k -- which is why the budget now sits just below the
/// measured crossing instead of on it.
///
/// One caveat the single-thread numbers cannot see: the dense sweep touches
/// 3.25 MB per thread, so under the six-thread swarm search the two kernels
/// compete for L3 differently than they do here. Anything within ~10% is a
/// coin flip on that account, and the budget is deliberately on the dense side
/// of the crossing rather than tuned to the last percent.
///
/// Every number here comes from the `sparse_budget_calibration_reports_kernel_choice`
/// test in this module, run with `--nocapture`; re-run it before changing this
/// constant.
pub const SPARSE_CLAW_BUDGET: u32 = 11_000;

/// Weight updates tolerated before the AoSoA mirror is considered stale.
///
/// Rebuilding costs ~2.6 ms over 524,288 claws, so rebuilding on every bump is
/// not affordable; serving a whole game from one snapshot, which is what keying
/// on `generation` alone did, is not correct either.
///
/// The arena bumps roughly twice per ply (the dopamine pass, plus
/// `reinforce_move` when it actually matches a cell), so 24 rebuilds the mirror
/// about every 12 plies: three or four rebuilds in a 40-ply game, ~10 ms total,
/// against a Turbo move budget of 30 ms spread over the whole game.
pub const SOA_WEIGHT_DRIFT_REBUILD: u64 = 24;

impl EvalKernel {
    /// Best *dense* kernel available on this CPU.
    ///
    /// Never returns [`Self::Sparse`] or [`Self::Auto`]: whether the sparse path
    /// is usable depends on the connectome and the position, not on the CPU.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                return Self::Avx512;
            }
            if is_x86_feature_detected!("avx2") {
                return Self::Avx2;
            }
        }
        Self::Scalar
    }
}

/// Cache-friendly mirror of a connectome's *hot* data.
///
/// # Why a mirror instead of changing `FlyConnectome`
///
/// Plasticity writes through `kenyon_cells[i].claws[c].weight` in a dozen
/// places and the struct is what gets serialised. Rebuilding all of that around
/// an AoSoA layout would be a large, risky change for no correctness benefit.
/// Instead the authoritative store stays as it is and this mirror is derived
/// from it.
///
/// # When to rebuild
///
/// The mirror is a snapshot of the weights. It is valid exactly as long as the
/// weights do not change, which is the natural granularity anyway:
///
/// * self-play actors hold an immutable `Arc<FlyConnectome>` for a whole batch,
///   so one build per batch covers thousands of evaluations;
/// * a search runs over a connectome that is constant for its whole duration.
///
/// `generation_tag` records what it was built from; [`Self::is_stale_for`] is a
/// cheap guard against using a mirror whose source has since been trained.
pub struct ConnectomeSoA {
    blocks: Box<[KcBlock]>,
    thresholds: Box<[f32]>,

    // ---- sparse path ----
    /// CSR offsets over buckets `hemisphere * NUM_INPUT_FEATURES + feature`.
    index_offsets: Box<[u32]>,
    /// CSR payload: `(cell << 3) | claw`, grouped by bucket.
    index_entries: Box<[u32]>,
    /// Weights in **cell-major** order, `cell * CLAWS_PER_KC + claw`.
    ///
    /// The AoSoA blocks are claw-major, which is what makes the SIMD kernel
    /// shuffle-free but scatters a single cell's eight weights across 256 bytes.
    /// The sparse kernel reads one cell at a time, so it needs the transpose:
    /// eight contiguous floats, one 32-byte line per cell.
    w_cell_major: Box<[f32]>,
    /// False if any threshold is non-positive, which would break the "an
    /// untouched cell can never fire" argument the sparse kernel rests on.
    sparse_ok: bool,

    generation_tag: u64,
    games_tag: u64,
    weights_tag: u64,
}

impl ConnectomeSoA {
    pub fn from_connectome(c: &FlyConnectome) -> Self {
        let mut blocks = vec![KcBlock::default(); N_BLOCKS].into_boxed_slice();
        let mut thresholds = vec![0.0f32; TOTAL_KENYON_CELLS].into_boxed_slice();

        for (bi, block) in blocks.iter_mut().enumerate() {
            for j in 0..BLOCK {
                let cell_idx = bi * BLOCK + j;
                let cell = &c.kenyon_cells[cell_idx];
                thresholds[cell_idx] = cell.threshold;
                for claw in 0..CLAWS_PER_KC {
                    // Indices are validated here, once, instead of being masked
                    // on every access inside the inner loop.
                    let f = cell.claws[claw].feature_idx as usize & (NUM_INPUT_FEATURES - 1);
                    block.feat[claw * BLOCK + j] = f as u16;
                    block.w[claw * BLOCK + j] = cell.claws[claw].weight;
                }
            }
        }

        // Inverted index, built with a counting pass so the payload lands in one
        // exact allocation instead of 2,048 growing vectors.
        const BUCKETS: usize = 2 * NUM_INPUT_FEATURES;
        let mut counts = vec![0u32; BUCKETS + 1];
        for cell in 0..TOTAL_KENYON_CELLS {
            let hemi = if cell < NUM_KC_PER_HEMISPHERE { 0 } else { 1 };
            for claw in 0..CLAWS_PER_KC {
                let f = c.kenyon_cells[cell].claws[claw].feature_idx as usize
                    & (NUM_INPUT_FEATURES - 1);
                counts[hemi * NUM_INPUT_FEATURES + f + 1] += 1;
            }
        }
        for b in 0..BUCKETS {
            counts[b + 1] += counts[b];
        }
        let index_offsets: Box<[u32]> = counts.clone().into_boxed_slice();

        let mut cursor = counts;
        let mut index_entries = vec![0u32; TOTAL_KENYON_CELLS * CLAWS_PER_KC].into_boxed_slice();
        let mut w_cell_major =
            vec![0.0f32; TOTAL_KENYON_CELLS * CLAWS_PER_KC].into_boxed_slice();

        for cell in 0..TOTAL_KENYON_CELLS {
            let hemi = if cell < NUM_KC_PER_HEMISPHERE { 0 } else { 1 };
            for claw in 0..CLAWS_PER_KC {
                let synapse = &c.kenyon_cells[cell].claws[claw];
                let f = synapse.feature_idx as usize & (NUM_INPUT_FEATURES - 1);
                w_cell_major[cell * CLAWS_PER_KC + claw] = synapse.weight;

                let bucket = hemi * NUM_INPUT_FEATURES + f;
                let slot = cursor[bucket] as usize;
                cursor[bucket] += 1;
                index_entries[slot] = ((cell as u32) << 3) | claw as u32;
            }
        }

        let sparse_ok = thresholds.iter().all(|t| *t > 0.0 && t.is_finite());

        Self {
            blocks,
            thresholds,
            index_offsets,
            index_entries,
            w_cell_major,
            sparse_ok,
            generation_tag: c.generation,
            games_tag: c.games_played,
            weights_tag: c.weights_version,
        }
    }

    /// True when two connectomes would produce byte-identical mirrors, so one
    /// [`ConnectomeSoA`] can serve both.
    ///
    /// This must list exactly the inputs [`Self::from_connectome`] reads: claw
    /// feature indices and weights, cell thresholds, and the three tags it
    /// copies. Everything else is deliberately absent. `fire_rate` and
    /// `bcm_last_ply` are plasticity scratch, and the `central_complex` weights
    /// plus the MBON readout are read from the connectome at eval time, not
    /// baked into the mirror -- which is why five of the seven swarm members,
    /// who differ from each other *only* in those four scalars, mirror for free.
    /// If `from_connectome` ever starts reading another field, add it here or
    /// mirror sharing goes silently wrong.
    pub fn same_mirror_source(a: &FlyConnectome, b: &FlyConnectome) -> bool {
        if a.kenyon_cells.len() != b.kenyon_cells.len()
            || a.generation != b.generation
            || a.games_played != b.games_played
            || a.weights_version != b.weights_version
        {
            return false;
        }
        a.kenyon_cells.iter().zip(b.kenyon_cells.iter()).all(|(x, y)| {
            x.threshold.to_bits() == y.threshold.to_bits()
                && x.claws.iter().zip(y.claws.iter()).all(|(p, q)| {
                    p.feature_idx == q.feature_idx && p.weight.to_bits() == q.weight.to_bits()
                })
        })
    }

    /// Extract 32-bit feature bit words for GPU evaluation.
    pub fn extract_feature_words(board: &Board, ctx: &RootCtx, white_words: &mut [u32; 32], black_words: &mut [u32; 32]) {
        let mut feats_white = [false; NUM_INPUT_FEATURES];
        let mut feats_black = [false; NUM_INPUT_FEATURES];
        FlyConnectome::effective_features(board, Color::White, ctx, &mut feats_white);
        FlyConnectome::effective_features(board, Color::Black, ctx, &mut feats_black);
        let white_bits = pack_features(&feats_white);
        let black_bits = pack_features(&feats_black);
        for w in 0..16 {
            let val = white_bits.word(w);
            white_words[w * 2] = val as u32;
            white_words[w * 2 + 1] = (val >> 32) as u32;
        }
        for w in 0..16 {
            let val = black_bits.word(w);
            black_words[w * 2] = val as u32;
            black_words[w * 2 + 1] = (val >> 32) as u32;
        }
    }

    /// Fastest kernel that is valid for *this* connectome on *this* CPU.
    pub fn best_kernel(&self) -> EvalKernel {
        if self.sparse_ok {
            EvalKernel::Auto
        } else {
            EvalKernel::detect()
        }
    }

    /// Exact number of claw activations the sparse kernel would perform.
    ///
    /// Read straight out of the CSR offsets, so this is the real work count
    /// rather than an estimate from the active-feature count: claws are not
    /// distributed uniformly across receptors, and a position dominated by
    /// heavily-connected receptors does more work than its feature count
    /// suggests. Costs one addition per active receptor, about 130 in total.
    fn sparse_work(&self, white: &FeatureBits, black: &FeatureBits) -> u32 {
        let mut total = 0u32;
        for hemi in 0..2usize {
            let bits = if hemi == 0 { white } else { black };
            let base = hemi * NUM_INPUT_FEATURES;
            for word in 0..(NUM_INPUT_FEATURES / 64) {
                let mut w = bits.word(word);
                while w != 0 {
                    let f = word * 64 + w.trailing_zeros() as usize;
                    w &= w - 1;
                    let b = base + f;
                    total += self.index_offsets[b + 1] - self.index_offsets[b];
                }
            }
        }
        total
    }

    /// Whether the sparse kernel's precondition holds.
    pub fn sparse_available(&self) -> bool {
        self.sparse_ok
    }

    /// True if `c` has been trained since this mirror was built.
    ///
    /// A conservative check on the counters the training loops bump; it cannot
    /// detect a hand-edited weight, so callers that mutate weights directly are
    /// responsible for rebuilding.
    pub fn is_stale_for(&self, c: &FlyConnectome) -> bool {
        if self.generation_tag != c.generation || self.games_tag != c.games_played {
            return true;
        }
        // Intra-game weight drift. `generation` and `games_played` only move
        // between games, so without this the mirror served the same claw weights
        // and the same BCM thresholds for a whole game while plasticity was
        // rewriting them every ply.
        //
        // That mattered most for BCM. A cell that spikes every ply converges to
        // `fire_rate = 1.0`, so its threshold climbs by
        // `BCM_THETA_LR * (1.0 - BCM_TARGET_RATE) = 0.00189` per ply, about
        // 0.076 over a 40-ply game -- and every bit of it was invisible to
        // Top-K, which reads `self.thresholds` from the frozen mirror. The
        // defence against rank collapse was inert for the exact duration it was
        // supposed to be acting.
        c.weights_version.wrapping_sub(self.weights_tag) >= SOA_WEIGHT_DRIFT_REBUILD
    }

    /// Bytes the dense kernels stream on every evaluation.
    pub fn hot_bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<KcBlock>()
            + self.thresholds.len() * std::mem::size_of::<f32>()
    }

    /// Total resident bytes, dense mirror plus sparse index.
    pub fn total_bytes(&self) -> usize {
        self.hot_bytes()
            + self.index_offsets.len() * std::mem::size_of::<u32>()
            + self.index_entries.len() * std::mem::size_of::<u32>()
            + self.w_cell_major.len() * std::mem::size_of::<f32>()
    }

    #[inline]
    pub fn thresholds(&self) -> &[f32] {
        &self.thresholds
    }

    /// Full forward pass using the best kernel this CPU offers.
    ///
    /// `mbon` supplies the readout weights, the Central Complex and the motor
    /// head, none of which are in the hot path and none of which are mirrored.
    pub fn evaluate(
        &self,
        board: &Board,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        mbon: &FlyConnectome,
    ) -> EvalOut {
        self.evaluate_with(self.best_kernel(), board, ctx, sc, mbon, false)
    }

    /// Forward pass that also materialises the per-cell claw mask, which
    /// plasticity needs in order to tag only the synapses that carried signal.
    ///
    /// Search does not need it, and producing it costs a transpose of the lane
    /// masks over every one of the 65,536 cells — measurably more than the
    /// branch arithmetic itself. So it is opt-in, and `EvalScratch` records
    /// whether the current mask is valid so that a search-mode pass followed by
    /// a plasticity call panics instead of silently tagging stale synapses.
    pub fn evaluate_for_training(
        &self,
        board: &Board,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        mbon: &FlyConnectome,
    ) -> EvalOut {
        self.evaluate_with(self.best_kernel(), board, ctx, sc, mbon, true)
    }

    pub fn evaluate_with(
        &self,
        kernel: EvalKernel,
        board: &Board,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        mbon: &FlyConnectome,
        want_claw_mask: bool,
    ) -> EvalOut {
        FlyConnectome::effective_features(board, Color::White, ctx, &mut sc.feats_white);
        FlyConnectome::effective_features(board, Color::Black, ctx, &mut sc.feats_black);

        let white_bits = pack_features(&sc.feats_white);
        let black_bits = pack_features(&sc.feats_black);

        // Resolve Auto, then refuse Sparse if the connectome cannot support it.
        let kernel = match kernel {
            EvalKernel::Auto => {
                if self.sparse_ok && self.sparse_work(&white_bits, &black_bits) <= SPARSE_CLAW_BUDGET
                {
                    EvalKernel::Sparse
                } else {
                    EvalKernel::detect()
                }
            }
            EvalKernel::Sparse if !self.sparse_ok => EvalKernel::detect(),
            k => k,
        };
        sc.set_claw_mask_valid(want_claw_mask || kernel == EvalKernel::Sparse);

        if kernel == EvalKernel::Sparse {
            self.potentials_sparse(&white_bits, &black_bits, sc);
            return self.finish_sparse(board, ctx, sc, mbon);
        }

        if want_claw_mask {
            sc.mark_mask_written_densely();
        }

        match kernel {
            // Handled above by the early return; the fallback rebinding makes
            // this arm unreachable, but the match must stay exhaustive.
            EvalKernel::Sparse | EvalKernel::Auto => {
                unreachable!("sparse and auto are resolved before this match")
            }
            EvalKernel::Scalar => {
                self.potentials_scalar(&white_bits, 0, N_BLOCKS / 2, sc, want_claw_mask);
                self.potentials_scalar(&black_bits, N_BLOCKS / 2, N_BLOCKS, sc, want_claw_mask);
            }
            EvalKernel::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("avx2") {
                        self.fill_lane_masks(&white_bits, &black_bits, sc);
                        // SAFETY: guarded by the runtime feature check.
                        unsafe {
                            self.potentials_avx2(0, N_BLOCKS / 2, sc, want_claw_mask);
                            self.potentials_avx2(N_BLOCKS / 2, N_BLOCKS, sc, want_claw_mask);
                        }
                    } else {
                        self.potentials_scalar(&white_bits, 0, N_BLOCKS / 2, sc, want_claw_mask);
                        self.potentials_scalar(&black_bits, N_BLOCKS / 2, N_BLOCKS, sc, want_claw_mask);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    self.potentials_scalar(&white_bits, 0, N_BLOCKS / 2, sc, want_claw_mask);
                    self.potentials_scalar(&black_bits, N_BLOCKS / 2, N_BLOCKS, sc, want_claw_mask);
                }
            }
            EvalKernel::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("avx512f") {
                        // SAFETY: guarded by the runtime feature check.
                        unsafe {
                            self.potentials_avx512(&white_bits, 0, N_BLOCKS / 2, sc, want_claw_mask);
                            self.potentials_avx512(&black_bits, N_BLOCKS / 2, N_BLOCKS, sc, want_claw_mask);
                        }
                    } else if is_x86_feature_detected!("avx2") {
                        self.fill_lane_masks(&white_bits, &black_bits, sc);
                        unsafe {
                            self.potentials_avx2(0, N_BLOCKS / 2, sc, want_claw_mask);
                            self.potentials_avx2(N_BLOCKS / 2, N_BLOCKS, sc, want_claw_mask);
                        }
                    } else {
                        self.potentials_scalar(&white_bits, 0, N_BLOCKS / 2, sc, want_claw_mask);
                        self.potentials_scalar(&black_bits, N_BLOCKS / 2, N_BLOCKS, sc, want_claw_mask);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    self.potentials_scalar(&white_bits, 0, N_BLOCKS / 2, sc, want_claw_mask);
                    self.potentials_scalar(&black_bits, N_BLOCKS / 2, N_BLOCKS, sc, want_claw_mask);
                }
            }
            EvalKernel::WebGpu => {
                let mut gpu_success = false;
                if let Some(engine_arc) = super::wgpu_engine::get_gpu_engine() {
                    if let Ok(mut engine) = engine_arc.lock() {
                        engine.sync_weights(mbon);
                        let mut white_words = [0u32; 32];
                        let mut black_words = [0u32; 32];
                        for w in 0..16 {
                            let val = white_bits.word(w);
                            white_words[w * 2] = val as u32;
                            white_words[w * 2 + 1] = (val >> 32) as u32;
                        }
                        for w in 0..16 {
                            let val = black_bits.word(w);
                            black_words[w * 2] = val as u32;
                            black_words[w * 2 + 1] = (val >> 32) as u32;
                        }
                        if engine.compute_potentials(&white_words, &black_words, &mut sc.potential).is_ok() {
                            gpu_success = true;
                        }
                    }
                }
                if !gpu_success {
                    // Transparent fallback to CPU reference kernel
                    self.potentials_scalar(&white_bits, 0, N_BLOCKS / 2, sc, want_claw_mask);
                    self.potentials_scalar(&black_bits, N_BLOCKS / 2, N_BLOCKS, sc, want_claw_mask);
                }
            }
        }

        self.finish(board, ctx, sc, mbon)
    }

    /// Reference kernel. Every other kernel must reproduce this bit for bit.
    fn potentials_scalar(
        &self,
        bits: &FeatureBits,
        block_lo: usize,
        block_hi: usize,
        sc: &mut EvalScratch,
        want_claw_mask: bool,
    ) {
        for bi in block_lo..block_hi {
            let block = &self.blocks[bi];
            for j in 0..BLOCK {
                let cell = bi * BLOCK + j;
                let mut mask = 0u8;
                for c in 0..CLAWS_PER_KC {
                    let f = block.feat[c * BLOCK + j] as usize;
                    mask |= (bits.get(f) as u8) << c;
                }
                if want_claw_mask {
                    sc.claw_mask[cell] = mask;
                }
                sc.potential[cell] = membrane_block_scalar(block, j, mask);
            }
        }
    }

    /// Fill [`EvalScratch::lane_masks`] for one position: byte `bi * 8 + c` says
    /// which of block `bi`'s eight cells have claw `c` on an active receptor.
    ///
    /// # Why this exists
    ///
    /// The AVX2 sweep used to derive those bytes inline, one bit test per
    /// cell-claw pair. That is 524,288 tests per position against ~29,000
    /// *active* claws, and it was measured as 245 us of a 439 us forward pass:
    /// more than the arithmetic and the whole 3.25 MB weight sweep together.
    /// Walking the CSR index the sparse kernel already builds turns the cost
    /// into one scattered byte OR per active claw.
    ///
    /// Both routes compute the same eight masks, so the sweep that consumes them
    /// is unchanged and stays bit-exact with the scalar reference -- which is
    /// what makes this safe to measure rather than reason about.
    fn fill_lane_masks(&self, white: &FeatureBits, black: &FeatureBits, sc: &mut EvalScratch) {
        sc.lane_masks.fill(0);
        for hemi in 0..2usize {
            let bits = if hemi == 0 { white } else { black };
            let base = hemi * NUM_INPUT_FEATURES;

            for word in 0..(NUM_INPUT_FEATURES / 64) {
                let mut w = bits.word(word);
                while w != 0 {
                    let f = word * 64 + w.trailing_zeros() as usize;
                    w &= w - 1;

                    let lo = self.index_offsets[base + f] as usize;
                    let hi = self.index_offsets[base + f + 1] as usize;

                    for &entry in &self.index_entries[lo..hi] {
                        let cell = (entry >> 3) as usize;
                        let claw = (entry & 7) as usize;
                        sc.lane_masks[(cell / BLOCK) * CLAWS_PER_KC + claw] |= 1u8 << (cell % BLOCK);
                    }
                }
            }
        }
    }

    /// AVX2 kernel, eight Kenyon Cells per iteration.
    ///
    /// Consumes the lane masks [`Self::fill_lane_masks`] built for this position
    /// and writes no scratch other than `potential` (and `claw_mask` when
    /// asked), so the two calls that cover the white and the black hemisphere
    /// can share one buffer.
    ///
    /// # Bit-exactness
    ///
    /// Deliberately **no FMA**, despite the CPU having it. `fma(a,b,c)` rounds
    /// once where `a*b + c` rounds twice, so an FMA kernel would differ from the
    /// scalar reference in the last bit. That matters here far more than usual:
    /// a 1-ulp difference reorders the Top-K selection, which changes which
    /// cells fire, which changes the move played. The engine would then produce
    /// different games on machines with and without FMA. Plain `mul`/`add` in
    /// the scalar order keeps the two kernels identical.
    ///
    /// # SAFETY
    ///
    /// Caller must have verified `avx2` at runtime and filled
    /// `sc.lane_masks` for this position.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn potentials_avx2(
        &self,
        block_lo: usize,
        block_hi: usize,
        sc: &mut EvalScratch,
        want_claw_mask: bool,
    ) {
        use std::arch::x86_64::*;

        let gamma = _mm256_set1_ps(GAMMA_DENDRITIC);
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let signbit = _mm256_set1_ps(-0.0f32);

        for bi in block_lo..block_hi {
            let block = &self.blocks[bi];
            let base_cell = bi * BLOCK;

            // This block's eight claw masks, one byte each, prebuilt for this
            // position by `fill_lane_masks`.
            let mut lane_masks = [0u8; CLAWS_PER_KC];
            lane_masks.copy_from_slice(&sc.lane_masks[bi * CLAWS_PER_KC..(bi + 1) * CLAWS_PER_KC]);

            // Per-cell claw mask, transposed back out of the lane masks.
            // Only materialised when plasticity is going to consume it: the
            // transpose is 64 shift/or pairs per block and costs more than the
            // branch arithmetic it accompanies.
            if want_claw_mask {
                for j in 0..BLOCK {
                    let mut m = 0u8;
                    for c in 0..CLAWS_PER_KC {
                        m |= ((lane_masks[c] >> j) & 1) << c;
                    }
                    *sc.claw_mask.get_unchecked_mut(base_cell + j) = m;
                }
            }

            let mut acc = zero;

            for b in 0..BRANCHES_PER_KC {
                let c0 = 2 * b;
                let c1 = c0 + 1;

                let m0 = _mm256_load_si256(
                    LANE_MASK.0.get_unchecked(lane_masks[c0] as usize).as_ptr().cast(),
                );
                let m1 = _mm256_load_si256(
                    LANE_MASK.0.get_unchecked(lane_masks[c1] as usize).as_ptr().cast(),
                );

                // 32-byte aligned: the struct is align(64) and the offset is a
                // multiple of BLOCK * 4 = 32.
                let w0 = _mm256_load_ps(block.w.as_ptr().add(c0 * BLOCK));
                let w1 = _mm256_load_ps(block.w.as_ptr().add(c1 * BLOCK));

                // w_eff = w when the receptor is active, +0.0 otherwise. The AND
                // reproduces the scalar `if mask { w } else { 0.0 }` exactly,
                // including the sign of zero.
                let e0 = _mm256_and_ps(w0, _mm256_castsi256_ps(m0));
                let e1 = _mm256_and_ps(w1, _mm256_castsi256_ps(m1));

                let linear = _mm256_add_ps(e0, e1);
                let prod = _mm256_mul_ps(e0, e1);

                // coincidence = gamma * prod * signum(e0), only where prod > 0.
                // `prod > 0` implies both claws active and sharing a sign, so
                // signum(e0) is exactly +-1.0 and copysign reproduces it.
                let gp = _mm256_mul_ps(gamma, prod);
                let sign = _mm256_or_ps(one, _mm256_and_ps(e0, signbit));
                let coin_raw = _mm256_mul_ps(gp, sign);
                let positive = _mm256_cmp_ps(prod, zero, _CMP_GT_OQ);
                let coin = _mm256_and_ps(coin_raw, positive);

                acc = _mm256_add_ps(acc, _mm256_add_ps(linear, coin));
            }

            _mm256_storeu_ps(sc.potential.as_mut_ptr().add(base_cell), acc);
        }
    }

    /// AVX-512 kernel, sixteen Kenyon Cells per iteration (two AoSoA blocks).
    ///
    /// # Bit-exactness
    ///
    /// Deliberately **no FMA** (`_mm512_mul_ps` followed by `_mm512_add_ps`),
    /// strictly preserving bit-exact parity with scalar and AVX2 reference
    /// implementations.
    ///
    /// # SAFETY
    ///
    /// Caller must have verified `avx512f` at runtime.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn potentials_avx512(
        &self,
        bits: &FeatureBits,
        block_lo: usize,
        block_hi: usize,
        sc: &mut EvalScratch,
        want_claw_mask: bool,
    ) {
        use std::arch::x86_64::*;

        let gamma = _mm512_set1_ps(GAMMA_DENDRITIC);
        let one = _mm512_set1_ps(1.0);
        let zero = _mm512_setzero_ps();
        let signbit = _mm512_set1_ps(-0.0f32);

        let mut bi = block_lo;
        while bi < block_hi {
            let b0 = &self.blocks[bi];
            let b1 = &self.blocks[bi + 1];
            let base_cell = bi * BLOCK;

            let mut lane_masks0 = [0u8; CLAWS_PER_KC];
            let mut lane_masks1 = [0u8; CLAWS_PER_KC];
            let mut lane_masks16 = [0u16; CLAWS_PER_KC];

            for c in 0..CLAWS_PER_KC {
                let mut m0 = 0u8;
                let mut m1 = 0u8;
                let row = c * BLOCK;
                for j in 0..BLOCK {
                    let f0 = *b0.feat.get_unchecked(row + j) as usize;
                    let f1 = *b1.feat.get_unchecked(row + j) as usize;
                    m0 |= (bits.get(f0) as u8) << j;
                    m1 |= (bits.get(f1) as u8) << j;
                }
                lane_masks0[c] = m0;
                lane_masks1[c] = m1;
                lane_masks16[c] = (m0 as u16) | ((m1 as u16) << 8);
            }

            if want_claw_mask {
                for j in 0..BLOCK {
                    let mut m0 = 0u8;
                    let mut m1 = 0u8;
                    for c in 0..CLAWS_PER_KC {
                        m0 |= ((lane_masks0[c] >> j) & 1) << c;
                        m1 |= ((lane_masks1[c] >> j) & 1) << c;
                    }
                    *sc.claw_mask.get_unchecked_mut(base_cell + j) = m0;
                    *sc.claw_mask.get_unchecked_mut(base_cell + BLOCK + j) = m1;
                }
            }

            let mut acc = zero;

            for b in 0..BRANCHES_PER_KC {
                let c0 = 2 * b;
                let c1 = c0 + 1;

                let m0: __mmask16 = lane_masks16[c0];
                let m1: __mmask16 = lane_masks16[c1];

                let w0_lo = _mm256_load_ps(b0.w.as_ptr().add(c0 * BLOCK));
                let w0_hi = _mm256_load_ps(b1.w.as_ptr().add(c0 * BLOCK));
                let w0 = _mm512_insertf32x8(_mm512_castps256_ps512(w0_lo), w0_hi, 1);

                let w1_lo = _mm256_load_ps(b0.w.as_ptr().add(c1 * BLOCK));
                let w1_hi = _mm256_load_ps(b1.w.as_ptr().add(c1 * BLOCK));
                let w1 = _mm512_insertf32x8(_mm512_castps256_ps512(w1_lo), w1_hi, 1);

                let e0 = _mm512_maskz_mov_ps(m0, w0);
                let e1 = _mm512_maskz_mov_ps(m1, w1);

                let linear = _mm512_add_ps(e0, e1);
                let prod = _mm512_mul_ps(e0, e1);

                let gp = _mm512_mul_ps(gamma, prod);
                let sign = _mm512_or_ps(one, _mm512_and_ps(e0, signbit));
                let coin_raw = _mm512_mul_ps(gp, sign);
                let positive_mask = _mm512_cmp_ps_mask(prod, zero, _CMP_GT_OQ);
                let coin = _mm512_maskz_mov_ps(positive_mask, coin_raw);

                acc = _mm512_add_ps(acc, _mm512_add_ps(linear, coin));
            }

            _mm512_storeu_ps(sc.potential.as_mut_ptr().add(base_cell), acc);
            bi += 2;
        }
    }

    /// Sparse kernel: touch only the cells that have at least one active claw.
    ///
    /// A cell whose claws are all silent has a membrane potential of exactly
    /// `0.0`, and its score in the Top-K contest is `0 - threshold`, which is
    /// negative for every positive threshold. It therefore cannot fire, and only
    /// 15-42% of cells have any active claw on a real position.
    ///
    /// Skipping the rest is a smaller saving than that density suggests: what
    /// the dense kernels were actually paying for was deriving their lane masks,
    /// one bit test per cell-claw pair, and that work is now shared with this
    /// kernel instead of duplicated. Sparse therefore only wins below
    /// [`SPARSE_CLAW_BUDGET`], where the `claw_mask` gather is cheaper than the
    /// 3.25 MB sweep it replaces.
    ///
    /// Note this leaves `potential` and `claw_mask` meaningful **only** for the
    /// cells in `sc.sparse_touched`; everything else keeps whatever the previous
    /// call left there. That is safe because the candidate Top-K never reads
    /// them, and it is why the entries are cleared by walking the previous
    /// touched list rather than memsetting 64 KB.
    fn potentials_sparse(&self, white: &FeatureBits, black: &FeatureBits, sc: &mut EvalScratch) {
        if sc.take_mask_foreign() {
            // Another kernel owns the current contents; the touched list does
            // not describe them, so nothing short of a full clear is correct.
            sc.claw_mask.fill(0);
        } else {
            for &cell in &sc.sparse_touched {
                sc.claw_mask[cell as usize] = 0;
            }
        }
        sc.sparse_touched.clear();

        for hemi in 0..2usize {
            let bits = if hemi == 0 { white } else { black };
            let base = hemi * NUM_INPUT_FEATURES;

            for word in 0..(NUM_INPUT_FEATURES / 64) {
                let mut w = bits.word(word);
                while w != 0 {
                    let f = word * 64 + w.trailing_zeros() as usize;
                    w &= w - 1;

                    let bucket = base + f;
                    let lo = self.index_offsets[bucket] as usize;
                    let hi = self.index_offsets[bucket + 1] as usize;

                    for &entry in &self.index_entries[lo..hi] {
                        let cell = (entry >> 3) as usize;
                        let claw = entry & 7;
                        let mask = &mut sc.claw_mask[cell];
                        if *mask == 0 {
                            sc.sparse_touched.push(cell as u32);
                        }
                        *mask |= 1u8 << claw;
                    }
                }
            }
        }

        for &cell in &sc.sparse_touched {
            let c = cell as usize;
            let base = c * CLAWS_PER_KC;
            sc.potential[c] = membrane_cell_major(
                &self.w_cell_major[base..base + CLAWS_PER_KC],
                sc.claw_mask[c],
            );
        }
    }

    /// Tail for the sparse kernel: Top-K restricted to the touched candidates.
    fn finish_sparse(
        &self,
        board: &Board,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        mbon: &FlyConnectome,
    ) -> EvalOut {
        sc.spikes.clear();
        sc.fired.fill(0);

        // The touched list is built by walking features in order, so it is not
        // sorted by hemisphere. Partition it once instead of scanning twice.
        let split = itertools_partition(&mut sc.sparse_touched, NUM_KC_PER_HEMISPHERE as u32);

        let (white_candidates, black_candidates) = sc.sparse_touched.split_at(split);

        let white_count = select_top_k_candidates(
            &mut sc.sel,
            &sc.potential,
            &self.thresholds,
            white_candidates,
            ctx.top_k,
            &mut sc.spikes,
            &mut sc.fired,
        );
        let black_count = select_top_k_candidates(
            &mut sc.sel,
            &sc.potential,
            &self.thresholds,
            black_candidates,
            ctx.top_k,
            &mut sc.spikes,
            &mut sc.fired,
        );
        sc.spikes_white = white_count;

        self.assemble(board, ctx, sc, mbon, white_count, black_count)
    }

    /// Shared tail: lateral inhibition, policy head, readout, centipawns.
    fn finish(
        &self,
        board: &Board,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        mbon: &FlyConnectome,
    ) -> EvalOut {
        sc.spikes.clear();
        sc.fired.fill(0);

        let white_count = select_top_k_soa(
            &mut sc.sel,
            &sc.potential,
            &self.thresholds,
            0,
            NUM_KC_PER_HEMISPHERE,
            ctx.top_k,
            &mut sc.spikes,
            &mut sc.fired,
        );
        let black_count = select_top_k_soa(
            &mut sc.sel,
            &sc.potential,
            &self.thresholds,
            NUM_KC_PER_HEMISPHERE,
            TOTAL_KENYON_CELLS,
            ctx.top_k,
            &mut sc.spikes,
            &mut sc.fired,
        );
        sc.spikes_white = white_count;

        self.assemble(board, ctx, sc, mbon, white_count, black_count)
    }

    /// Policy head, readout and centipawn assembly, shared by every kernel so
    /// that the float summation order cannot drift between them.
    fn assemble(
        &self,
        board: &Board,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        mbon: &FlyConnectome,
        white_count: u32,
        black_count: u32,
    ) -> EvalOut {
        sc.heat.clear();
        for &idx in &sc.spikes {
            let cell = &mbon.kenyon_cells[idx as usize];
            if cell.motor_weight.abs() > 0.001 {
                let from = (cell.motor_source as usize) & 63;
                let to = (cell.motor_target as usize) & 63;
                let w = cell.motor_weight;
                sc.heat.moves[from][to] += w;
                sc.heat.source_heat[from] += w;
                sc.heat.target_heat[to] += w;
            }
        }

        let mut raw_mbon = mbon.eval_mbon.bias;
        for &idx in &sc.spikes {
            raw_mbon += mbon.eval_mbon.weights[idx as usize];
        }

        let material_cp = material_balance(board);
        let cx_cp = mbon
            .central_complex
            .evaluate(board, Color::White)
            .clamp(-CX_CP_CLAMP, CX_CP_CLAMP);
        let cp = combine_eval(material_cp, raw_mbon, cx_cp, ctx);

        let side_adjusted = match board.side_to_move {
            Color::White => cp,
            Color::Black => -cp,
        };

        EvalOut {
            cp,
            side_adjusted,
            raw_mbon,
            material_cp,
            cx_cp,
            spikes_white: white_count,
            spikes_black: black_count,
            win_probability: 1.0 / (1.0 + (-(cp as f32) / 400.0).exp()),
            top_k: ctx.top_k,
        }
    }
}

/// Membrane potential from eight contiguous cell-major weights.
///
/// Same arithmetic and same ordering as
/// [`super::connectome::membrane_from_mask`]; only the stride differs.
#[inline(always)]
fn membrane_cell_major(w: &[f32], mask: u8) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..BRANCHES_PER_KC {
        let c0 = 2 * b;
        let c1 = c0 + 1;

        let w0 = if (mask >> c0) & 1 == 1 { w[c0] } else { 0.0 };
        let w1 = if (mask >> c1) & 1 == 1 { w[c1] } else { 0.0 };

        let linear = w0 + w1;
        let prod = w0 * w1;
        let coincidence = if prod > 0.0 {
            GAMMA_DENDRITIC * prod * w0.signum()
        } else {
            0.0
        };

        sum += linear + coincidence;
    }
    sum
}

/// In-place partition of the touched list so every index below `pivot` comes
/// first. Returns the length of that prefix.
#[inline]
fn itertools_partition(v: &mut [u32], pivot: u32) -> usize {
    let mut lo = 0usize;
    let mut hi = v.len();
    while lo < hi {
        if v[lo] < pivot {
            lo += 1;
        } else {
            hi -= 1;
            v.swap(lo, hi);
        }
    }
    lo
}

/// Membrane potential of cell `j` inside a block, from a claw mask.
///
/// Identical arithmetic and identical ordering to
/// [`super::connectome::membrane_from_mask`], just reading from the AoSoA
/// layout.
#[inline(always)]
fn membrane_block_scalar(block: &KcBlock, j: usize, mask: u8) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..BRANCHES_PER_KC {
        let c0 = 2 * b;
        let c1 = c0 + 1;

        let w0 = if (mask >> c0) & 1 == 1 {
            block.w[c0 * BLOCK + j]
        } else {
            0.0
        };
        let w1 = if (mask >> c1) & 1 == 1 {
            block.w[c1 * BLOCK + j]
        } else {
            0.0
        };

        let linear = w0 + w1;
        let prod = w0 * w1;
        let coincidence = if prod > 0.0 {
            GAMMA_DENDRITIC * prod * w0.signum()
        } else {
            0.0
        };

        sum += linear + coincidence;
    }
    sum
}

/// 1024 receptors as a bitset, so a claw's activity is one shift and one AND
/// instead of a byte load from a 1 KB array.
pub struct FeatureBits([u64; NUM_INPUT_FEATURES / 64]);

impl FeatureBits {
    #[inline(always)]
    pub fn get(&self, f: usize) -> bool {
        (self.0[f >> 6] >> (f & 63)) & 1 == 1
    }

    /// Raw 64-bit word, for iterating set receptors with `trailing_zeros`.
    #[inline(always)]
    pub fn word(&self, i: usize) -> u64 {
        self.0[i]
    }
}

#[inline]
pub fn pack_features(feats: &[bool; NUM_INPUT_FEATURES]) -> FeatureBits {
    let mut bits = [0u64; NUM_INPUT_FEATURES / 64];
    for (i, &on) in feats.iter().enumerate() {
        if on {
            bits[i >> 6] |= 1u64 << (i & 63);
        }
    }
    FeatureBits(bits)
}

/// `u8` lane mask expanded to eight 32-bit lanes of all-ones / all-zeros.
/// 256 entries x 32 B = 8 KB, comfortably L1-resident.
#[repr(align(32))]
pub struct LaneMasks([[i32; 8]; 256]);

static LANE_MASK: LaneMasks = LaneMasks(build_lane_masks());

const fn build_lane_masks() -> [[i32; 8]; 256] {
    let mut table = [[0i32; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut j = 0usize;
        while j < 8 {
            table[m][j] = if (m >> j) & 1 == 1 { -1 } else { 0 };
            j += 1;
        }
        m += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snn::connectome::membrane_from_mask;
    use crate::snn::BrainIO;

    fn brain() -> FlyConnectome {
        BrainIO::create_default_pretrained_brain_seeded(0x00C0_FFEE_D1CE)
    }

    fn boards() -> Vec<Board> {
        [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
            "rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
        ]
        .iter()
        .map(|f| Board::from_fen(f).unwrap())
        .collect()
    }

    /// Positions whose sparse work counts step from a king-and-pawn endgame up
    /// to the full opening array, for bracketing the dense/sparse crossover.
    ///
    /// `boards()` is deliberately not extended with these: it is the input set
    /// for the bit-exactness tests, where every extra position costs each of
    /// them a few more milliseconds, and it has no opinion about density.
    fn density_ladder() -> Vec<Board> {
        [
            "4k3/8/8/3pP3/4K3/8/8/8 w - - 0 1",
            "4k3/pppp1ppp/8/4p3/3P4/8/PPP1PPPP/4K3 w - - 0 1",
            "r3k3/pppppppp/8/8/8/8/PPPPPPPP/R3K3 w KQkq - 0 1",
            "r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w KQkq - 0 1",
        ]
        .iter()
        .map(|f| Board::from_fen(f).unwrap())
        .collect()
    }

    #[test]
    fn soa_scalar_matches_aos_bit_for_bit() {
        let b = brain();
        let soa = ConnectomeSoA::from_connectome(&b);
        let mut a = EvalScratch::new();
        let mut c = EvalScratch::new();

        for board in boards() {
            let ctx = RootCtx::for_position(&board);
            let reference = b.evaluate(&board, &ctx, &mut a);
            let mirror = soa.evaluate_with(EvalKernel::Scalar, &board, &ctx, &mut c, &b, true);

            assert_eq!(reference, mirror, "on {}", board.to_fen());
            assert_eq!(
                reference.raw_mbon.to_bits(),
                mirror.raw_mbon.to_bits(),
                "raw MBON differs on {}",
                board.to_fen()
            );
            for i in 0..TOTAL_KENYON_CELLS {
                assert_eq!(
                    a.potential[i].to_bits(),
                    c.potential[i].to_bits(),
                    "potential of cell {} differs on {}",
                    i,
                    board.to_fen()
                );
            }
            assert_eq!(a.claw_mask, c.claw_mask);
            assert_eq!(a.spikes, c.spikes);
        }
    }

    #[test]
    fn avx2_matches_scalar_bit_for_bit() {
        if !is_x86_feature_detected!("avx2") {
            eprintln!("avx2 unavailable; skipping");
            return;
        }

        let b = brain();
        let soa = ConnectomeSoA::from_connectome(&b);
        let mut s = EvalScratch::new();
        let mut v = EvalScratch::new();

        for board in boards() {
            let ctx = RootCtx::for_position(&board);
            let scalar = soa.evaluate_with(EvalKernel::Scalar, &board, &ctx, &mut s, &b, true);
            let avx2 = soa.evaluate_with(EvalKernel::Avx2, &board, &ctx, &mut v, &b, true);

            assert_eq!(scalar, avx2, "on {}", board.to_fen());
            for i in 0..TOTAL_KENYON_CELLS {
                assert_eq!(
                    s.potential[i].to_bits(),
                    v.potential[i].to_bits(),
                    "potential of cell {} differs on {}",
                    i,
                    board.to_fen()
                );
            }
            assert_eq!(s.claw_mask, v.claw_mask, "claw masks differ on {}", board.to_fen());
            assert_eq!(s.spikes, v.spikes, "spike sets differ on {}", board.to_fen());
        }
    }

    #[test]
    fn avx512_matches_scalar_bit_for_bit() {
        if !is_x86_feature_detected!("avx512f") {
            eprintln!("avx512f unavailable; skipping");
            return;
        }

        let b = brain();
        let soa = ConnectomeSoA::from_connectome(&b);
        let mut s = EvalScratch::new();
        let mut v = EvalScratch::new();

        for board in boards() {
            let ctx = RootCtx::for_position(&board);
            let scalar = soa.evaluate_with(EvalKernel::Scalar, &board, &ctx, &mut s, &b, true);
            let avx512 = soa.evaluate_with(EvalKernel::Avx512, &board, &ctx, &mut v, &b, true);

            assert_eq!(scalar, avx512, "on {}", board.to_fen());
            for i in 0..TOTAL_KENYON_CELLS {
                assert_eq!(
                    s.potential[i].to_bits(),
                    v.potential[i].to_bits(),
                    "potential of cell {} differs on {}",
                    i,
                    board.to_fen()
                );
            }
            assert_eq!(s.claw_mask, v.claw_mask, "claw masks differ on {}", board.to_fen());
            assert_eq!(s.spikes, v.spikes, "spike sets differ on {}", board.to_fen());
        }
    }

    /// Exhaustive check of the branch arithmetic over every mask and a spread of
    /// weight signs, including the zero and equal-magnitude edges.
    /// The sparse kernel must agree with the dense one exactly, not merely
    /// closely: a 1-ulp difference reorders Top-K and changes the played move.
    #[test]
    fn sparse_matches_dense_bit_for_bit() {
        let b = brain();
        let soa = ConnectomeSoA::from_connectome(&b);
        assert!(soa.sparse_available(), "seeded brain must have positive thresholds");

        let mut d = EvalScratch::new();
        let mut sp = EvalScratch::new();

        // Run the whole sequence twice so the second pass exercises the
        // incremental clearing of the previous touched list.
        for _ in 0..2 {
            for board in boards() {
                let ctx = RootCtx::for_position(&board);
                let dense = soa.evaluate_with(EvalKernel::Avx2, &board, &ctx, &mut d, &b, true);
                let sparse = soa.evaluate_with(EvalKernel::Sparse, &board, &ctx, &mut sp, &b, true);

                assert_eq!(dense, sparse, "on {}", board.to_fen());
                assert_eq!(
                    dense.raw_mbon.to_bits(),
                    sparse.raw_mbon.to_bits(),
                    "raw MBON differs on {}",
                    board.to_fen()
                );
                assert_eq!(d.spikes, sp.spikes, "spike sets differ on {}", board.to_fen());
                assert_eq!(d.heat, sp.heat, "heat differs on {}", board.to_fen());

                // Potentials and masks agree on every cell the sparse kernel
                // touched; untouched cells are provably non-firing and are left
                // alone by design.
                for &cell in &sp.sparse_touched {
                    let c = cell as usize;
                    assert_eq!(
                        d.potential[c].to_bits(),
                        sp.potential[c].to_bits(),
                        "potential of touched cell {} differs on {}",
                        c,
                        board.to_fen()
                    );
                    assert_eq!(d.claw_mask[c], sp.claw_mask[c], "mask of cell {}", c);
                }

                // The converse: every cell the dense pass found active must be
                // in the touched list, or the sparse kernel skipped a live cell.
                for c in 0..TOTAL_KENYON_CELLS {
                    if d.claw_mask[c] != 0 {
                        assert!(
                            sp.sparse_touched.contains(&(c as u32)),
                            "cell {} had active claws but was not touched on {}",
                            c,
                            board.to_fen()
                        );
                    }
                }
            }
        }
    }

    /// The sparse kernel rests on "a cell with no active claw cannot fire".
    /// That is only true while thresholds are positive, so the precondition is
    /// checked rather than assumed.
    #[test]
    fn sparse_is_refused_when_a_threshold_is_not_positive() {
        let mut b = brain();
        let soa_ok = ConnectomeSoA::from_connectome(&b);
        assert!(soa_ok.sparse_available());
        assert_eq!(soa_ok.best_kernel(), EvalKernel::Auto);

        b.kenyon_cells[123].threshold = 0.0;
        let soa_bad = ConnectomeSoA::from_connectome(&b);
        assert!(!soa_bad.sparse_available());
        assert_ne!(soa_bad.best_kernel(), EvalKernel::Sparse);
        assert_ne!(soa_bad.best_kernel(), EvalKernel::Auto);

        // Asking for it anyway must silently fall back, not produce a wrong
        // answer.
        let mut a = EvalScratch::new();
        let mut c = EvalScratch::new();
        let board = boards()[1].clone();
        let ctx = RootCtx::for_position(&board);
        let reference = b.evaluate(&board, &ctx, &mut a);
        let fallback = soa_bad.evaluate_with(EvalKernel::Sparse, &board, &ctx, &mut c, &b, true);
        assert_eq!(reference, fallback);
    }

    /// Auto must pick the sparse kernel on a thin endgame and the dense one on
    /// a dense middlegame, and must agree with both bit for bit either way.
    #[test]
    fn auto_selects_by_position_density_and_stays_exact() {
        let b = brain();
        let soa = ConnectomeSoA::from_connectome(&b);
        let mut auto_sc = EvalScratch::new();
        let mut ref_sc = EvalScratch::new();

        let endgame = Board::from_fen("8/8/4k3/8/8/4K3/4P3/8 w - - 0 1").unwrap();
        let middlegame = Board::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();

        let ctx_e = RootCtx::for_position(&endgame);
        let ctx_m = RootCtx::for_position(&middlegame);

        let (we, be) = (
            pack_features(&{
                let mut f = [false; NUM_INPUT_FEATURES];
                FlyConnectome::effective_features(&endgame, Color::White, &ctx_e, &mut f);
                f
            }),
            pack_features(&{
                let mut f = [false; NUM_INPUT_FEATURES];
                FlyConnectome::effective_features(&endgame, Color::Black, &ctx_e, &mut f);
                f
            }),
        );
        let (wm, bm) = (
            pack_features(&{
                let mut f = [false; NUM_INPUT_FEATURES];
                FlyConnectome::effective_features(&middlegame, Color::White, &ctx_m, &mut f);
                f
            }),
            pack_features(&{
                let mut f = [false; NUM_INPUT_FEATURES];
                FlyConnectome::effective_features(&middlegame, Color::Black, &ctx_m, &mut f);
                f
            }),
        );

        let work_e = soa.sparse_work(&we, &be);
        let work_m = soa.sparse_work(&wm, &bm);
        assert!(
            work_e <= SPARSE_CLAW_BUDGET,
            "endgame work {} should be under the budget",
            work_e
        );
        assert!(
            work_m > SPARSE_CLAW_BUDGET,
            "middlegame work {} should exceed the budget",
            work_m
        );
        assert!(work_e < work_m);

        // Whichever branch Auto takes, the answer must match the reference.
        for (board, ctx) in [(&endgame, &ctx_e), (&middlegame, &ctx_m)] {
            let reference = b.evaluate(board, ctx, &mut ref_sc);
            let auto = soa.evaluate_with(EvalKernel::Auto, board, ctx, &mut auto_sc, &b, true);
            assert_eq!(reference, auto, "on {}", board.to_fen());
            assert_eq!(ref_sc.spikes, auto_sc.spikes);
        }
    }

    /// Kernels must be interchangeable on a single `EvalScratch`.
    ///
    /// The sparse kernel clears masks incrementally from its own touched list.
    /// A dense pass in between writes all 65,536 entries, which that list does
    /// not describe — so without an explicit hand-off the sparse pass would
    /// leave stale bits set, skip the affected cells and compute potentials from
    /// a mixture of two positions.
    #[test]
    fn kernels_are_interchangeable_on_one_scratch() {
        let b = brain();
        let soa = ConnectomeSoA::from_connectome(&b);

        let mut shared = EvalScratch::new();
        let mut fresh = EvalScratch::new();

        let order = [
            EvalKernel::Sparse,
            EvalKernel::Avx2,
            EvalKernel::Sparse,
            EvalKernel::Scalar,
            EvalKernel::Sparse,
            EvalKernel::Auto,
            EvalKernel::Sparse,
        ];

        for (i, kernel) in order.iter().enumerate() {
            for board in boards() {
                let ctx = RootCtx::for_position(&board);

                let got = soa.evaluate_with(*kernel, &board, &ctx, &mut shared, &b, true);
                // A pristine scratch is by construction free of carry-over.
                let want = soa.evaluate_with(*kernel, &board, &ctx, &mut fresh, &b, true);

                assert_eq!(
                    got,
                    want,
                    "step {} with {:?} carried state over on {}",
                    i,
                    kernel,
                    board.to_fen()
                );
                assert_eq!(shared.spikes, fresh.spikes, "step {} spikes", i);

                // And both agree with the AoS reference.
                let mut ref_sc = EvalScratch::new();
                assert_eq!(got, b.evaluate(&board, &ctx, &mut ref_sc));
            }
        }
    }

    /// The AoS reference path also writes masks densely, so it must hand off to
    /// the sparse kernel the same way.
    #[test]
    fn aos_reference_hands_off_to_sparse() {
        let b = brain();
        let soa = ConnectomeSoA::from_connectome(&b);
        let mut sc = EvalScratch::new();

        for board in boards() {
            let ctx = RootCtx::for_position(&board);
            b.evaluate(&board, &ctx, &mut sc);
            let sparse = soa.evaluate_with(EvalKernel::Sparse, &board, &ctx, &mut sc, &b, true);

            let mut fresh = EvalScratch::new();
            let want = soa.evaluate_with(EvalKernel::Sparse, &board, &ctx, &mut fresh, &b, true);
            assert_eq!(sparse, want, "on {}", board.to_fen());
        }
    }

    #[test]
    fn hemisphere_partition_is_correct() {
        let mut v: Vec<u32> = vec![70000, 5, 40000, 1, 33000, 32767, 32768];
        let split = itertools_partition(&mut v, NUM_KC_PER_HEMISPHERE as u32);
        assert!(v[..split].iter().all(|&x| x < 32768));
        assert!(v[split..].iter().all(|&x| x >= 32768));
        assert_eq!(split, 3);
    }

    #[test]
    fn block_scalar_matches_membrane_from_mask_for_every_mask() {
        let weights: [f32; CLAWS_PER_KC] =
            [2.0, -2.0, 0.0, 1.5, -0.75, 0.75, -1e-7, 1e-7];

        let mut claws = [SynapseClaw { feature_idx: 0, weight: 0.0 }; CLAWS_PER_KC];
        let mut block = KcBlock::default();
        for c in 0..CLAWS_PER_KC {
            claws[c].weight = weights[c];
            block.w[c * BLOCK] = weights[c];
        }

        for mask in 0u16..256 {
            let m = mask as u8;
            let reference = membrane_from_mask(&claws, m);
            let via_block = membrane_block_scalar(&block, 0, m);
            assert_eq!(
                reference.to_bits(),
                via_block.to_bits(),
                "mask {:08b}: {} vs {}",
                m,
                reference,
                via_block
            );
        }
    }

    #[test]
    fn lane_mask_table_is_correct() {
        for m in 0usize..256 {
            for j in 0..8 {
                let expected = if (m >> j) & 1 == 1 { -1i32 } else { 0 };
                assert_eq!(LANE_MASK.0[m][j], expected, "m={} j={}", m, j);
            }
        }
    }

    #[test]
    fn feature_bitset_roundtrips() {
        let mut feats = [false; NUM_INPUT_FEATURES];
        for i in (0..NUM_INPUT_FEATURES).step_by(7) {
            feats[i] = true;
        }
        let bits = pack_features(&feats);
        for i in 0..NUM_INPUT_FEATURES {
            assert_eq!(bits.get(i), feats[i], "bit {}", i);
        }
    }

    #[test]
    fn staleness_is_detected() {
        let mut b = brain();
        let soa = ConnectomeSoA::from_connectome(&b);
        assert!(!soa.is_stale_for(&b));

        b.games_played += 1;
        assert!(soa.is_stale_for(&b), "a trained connectome must invalidate the mirror");
    }

    /// Calibration harness behind [`SPARSE_CLAW_BUDGET`], not an assertion.
    ///
    /// The budget is a crossover point between two kernels, so it goes stale
    /// whenever the mirror layout, the claw count or the CPU changes -- and the
    /// only way to re-derive it is to ask which kernel `Auto` picks per position
    /// and how each one actually times there. Re-run with
    /// `cargo test --release --lib -- --ignored sparse_budget_calibration --nocapture`
    /// before editing the constant; the printed sparse/dense ratios are what the
    /// constant's comment cites.
    ///
    /// `#[ignore]`d rather than left in the default set: it is a four-second
    /// timing loop, `cargo test` runs it on the same cores as everything else,
    /// and `distillation::tests::test_distillation_parallel_batch` asserts a
    /// 10-second wall-clock budget that loses to the contention.
    #[test]
    #[ignore = "wall-clock calibration probe; competes with timing-sensitive tests"]
    fn sparse_budget_calibration_reports_kernel_choice() {
        let b = brain();
        let soa = ConnectomeSoA::from_connectome(&b);
        let mut sc = EvalScratch::new();
        println!(
            "budget={} detect={:?} sparse_ok={}",
            SPARSE_CLAW_BUDGET,
            EvalKernel::detect(),
            soa.sparse_ok
        );
        for board in boards().into_iter().chain(density_ladder()) {
            let ctx = RootCtx::for_position(&board);
            FlyConnectome::effective_features(&board, Color::White, &ctx, &mut sc.feats_white);
            FlyConnectome::effective_features(&board, Color::Black, &ctx, &mut sc.feats_black);
            let white = pack_features(&sc.feats_white);
            let black = pack_features(&sc.feats_black);
            let work = soa.sparse_work(&white, &black);
            let picked = if soa.sparse_ok && work <= SPARSE_CLAW_BUDGET {
                EvalKernel::Sparse
            } else {
                EvalKernel::detect()
            };
            println!(
                "{:<74} work={:>6} ({:>5.1}% of budget) -> {:?}",
                board.to_fen(),
                work,
                100.0 * work as f64 / SPARSE_CLAW_BUDGET as f64,
                picked
            );

            // Which side of the budget is cheaper *at* the boundary. The Auto
            // rule assumes sparse wins while work <= budget; on a position that
            // lands at ~100% of it the assumption is exactly as marginal as the
            // number looks, and the dense kernel's cost is flat in occupancy.
            let mut best_sparse = u128::MAX;
            let mut best_dense = u128::MAX;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                for _ in 0..150 {
                    let _ = soa.evaluate_with(EvalKernel::Sparse, &board, &ctx, &mut sc, &b, false);
                }
                best_sparse = best_sparse.min(t.elapsed().as_micros());
                let t = std::time::Instant::now();
                for _ in 0..150 {
                    let _ = soa.evaluate_with(EvalKernel::Avx2, &board, &ctx, &mut sc, &b, false);
                }
                best_dense = best_dense.min(t.elapsed().as_micros());
            }
            println!(
                "    150 evals: sparse {:>7} us ({:>5.2} us/eval) | dense {:>7} us ({:>5.2} us/eval) | sparse/dense {:.2}",
                best_sparse,
                best_sparse as f64 / 150.0,
                best_dense,
                best_dense as f64 / 150.0,
                best_sparse as f64 / best_dense as f64
            );
        }
    }
}
