use super::central_complex::CentralComplex;
use super::credit::EligibilityTraces;
use super::types::*;
use crate::chess::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks, Board, Color, Move,
    PieceType, Square,
};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlyConnectome {
    pub kenyon_cells: Vec<KenyonCell>, // 65536 cells (0..32767: White, 32768..65535: Black)
    pub eval_mbon: MBONNeuron,
    pub central_complex: CentralComplex,
    pub dopamine: f32,
    /// Telemetry mirror of the live `RootCtx::octopamine`. Evaluation no longer
    /// reads this field (see FM-1); the arena writes it for the UI and for
    /// persistence across restarts.
    #[serde(default)]
    pub octopamine: f32,
    #[serde(default)]
    pub pam_dopamine: f32,
    #[serde(default)]
    pub ppl1_dopamine: f32,
    pub generation: u64,
    pub games_played: u64,
    /// Monotonic ply counter driving the lazy BCM rate decay.
    #[serde(default)]
    pub bcm_ply: u32,
    /// Bumped on **every** weight write, unlike `generation` which only ticks
    /// on a coarse schedule.
    ///
    /// This is the invalidation signal for the GPU compute engine: its cell
    /// buffer is a cached copy of the claws, and re-uploading 4 MB per
    /// evaluation would cost more than the evaluation. Keying that cache on
    /// `generation` alone is wrong, because plasticity rewrites weights on
    /// every batch while `generation` in distillation only advances once per
    /// 1000 positions — the GPU would then evaluate thousands of positions
    /// against a connectome that no longer exists. Two differently-seeded
    /// fresh brains also share `generation == 1`, so the version must move on
    /// creation too.
    #[serde(default)]
    pub weights_version: u64,
}

impl FlyConnectome {
    /// Call at every site that mutates claw, MBON or motor weights.
    #[inline]
    pub fn bump_weights(&mut self) {
        self.weights_version = self.weights_version.wrapping_add(1);
    }
}

// ---------------------------------------------------------------------------
// Canonical dendritic arithmetic — the single source of truth
// ---------------------------------------------------------------------------

/// Membrane potential of one Kenyon Cell given a bitmask of active claws.
///
/// This function is the **only** place where the dendritic formula exists.
/// Both the dense path ([`FlyConnectome::evaluate`]) and the incremental path
/// ([`crate::snn::SpikeAccumulator`]) call it with the same mask, which is what
/// makes them bit-for-bit identical rather than merely close.
///
/// Per branch `b` over claw pair `(2b, 2b+1)`, with `w_eff = w * x`:
///
/// ```text
/// V_b = (w0e + w1e) + gamma * relu(w0e * w1e) * sgn(w0e)
/// ```
///
/// The `relu * sgn` form replaces the previous `gamma * w0 * w1`, which was
/// **even in sign** and therefore pathological: a maximally inhibitory pair
/// `w0 = w1 = -2` produced a linear `-4` plus a coincidence of `+3`, net `-1`,
/// i.e. adding a second strongly inhibitory input made the cell *more*
/// excitable than a single one (`-2`). Synergy now only fires when both claws
/// agree in sign and always amplifies in that same direction; conflicting
/// evidence produces no synergy at all.
#[inline(always)]
pub fn membrane_from_mask(claws: &[SynapseClaw; CLAWS_PER_KC], mask: u8) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..BRANCHES_PER_KC {
        let c0 = 2 * b;
        let c1 = c0 + 1;

        let w0 = if (mask >> c0) & 1 == 1 { claws[c0].weight } else { 0.0 };
        let w1 = if (mask >> c1) & 1 == 1 { claws[c1].weight } else { 0.0 };

        let linear = w0 + w1;
        let prod = w0 * w1;
        // prod > 0 implies both claws are active AND share a sign.
        let coincidence = if prod > 0.0 {
            GAMMA_DENDRITIC * prod * w0.signum()
        } else {
            0.0
        };

        sum += linear + coincidence;
    }
    sum
}

/// Bitmask of claws whose receptor is currently active.
#[inline(always)]
pub fn claw_mask(claws: &[SynapseClaw; CLAWS_PER_KC], feats: &[bool; NUM_INPUT_FEATURES]) -> u8 {
    let mut mask = 0u8;
    for c in 0..CLAWS_PER_KC {
        let f = claws[c].feature_idx as usize & (NUM_INPUT_FEATURES - 1);
        mask |= (feats[f] as u8) << c;
    }
    mask
}

/// APL lateral inhibition: Top-K winner-take-all over `[lo, hi)`.
///
/// Shared by the dense and incremental paths so that tie-breaking inside
/// `select_nth_unstable_by` is identical. Returns the number of cells that
/// actually fired (potential strictly above threshold).
pub fn select_top_k(
    sel: &mut Vec<(u32, f32)>,
    potential: &[f32],
    cells: &[KenyonCell],
    lo: usize,
    hi: usize,
    k: usize,
    spikes: &mut Vec<u32>,
    fired: &mut [u64],
) -> u32 {
    let mut positives = 0u32;
    for i in lo..hi {
        if potential[i] - cells[i].threshold > 0.0 {
            positives += 1;
        }
    }
    if (positives as usize) <= k {
        let mut count = 0u32;
        for i in lo..hi {
            if potential[i] - cells[i].threshold > 0.0 {
                spikes.push(i as u32);
                fired[i / 64] |= 1u64 << (i % 64);
                count += 1;
            }
        }
        return count;
    }

    sel.clear();
    sel.reserve(positives as usize);
    for i in lo..hi {
        let diff = potential[i] - cells[i].threshold;
        if diff > 0.0 {
            sel.push((i as u32, diff));
        }
    }

    let k = k.min(sel.len());
    if k > 0 && k < sel.len() {
        sel.select_nth_unstable_by(k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let start = spikes.len();
    let mut count = 0u32;
    for i in 0..k {
        let (idx, v) = sel[i];
        if v > 0.0 {
            spikes.push(idx);
            fired[(idx as usize) / 64] |= 1u64 << ((idx as usize) % 64);
            count += 1;
        }
    }
    // Canonical order: ascending cell index.
    spikes[start..].sort_unstable();
    count
}

/// `select_top_k` over a hemisphere whose thresholds live in a contiguous SoA
/// slice (the mirror's `thresholds` store) instead of the strided AoS cell
/// array. Values are identical — `ConnectomeSoA::from_connectome` copies the
/// thresholds bit-for-bit — so the two functions are interchangeable wherever
/// the slice is at hand, and the sparse/dense parity tests pin that.
///
/// On top of the cheaper reads it carries an exact fast path: every threshold
/// is strictly positive, so a score `potential - threshold` is > 0.0 exactly
/// when the cell can be emitted, and positive scores strictly outrank
/// non-positive ones. When the number of positive-score cells is <= k, the
/// full path below emits *exactly the positive cells* — so one ascending scan
/// is output-identical (same set, same canonical ascending order, and no tie
/// can be resolved differently because the emitted set no longer depends on
/// the quickselect) while skipping the 32k-entry candidate vector, the
/// partition and the sort. The count uses the same `> 0.0` predicate the
/// emitter tests, so the branch is decided on the same floats; NaN scores fail
/// it in both paths.
///
/// Measured (`examples/topk_positives_probe.rs`, synthesised
/// `0x00C0_FFEE_D1CE` brain): the fast path fires on ~65% of hemispheres over
/// a varied-density position set (mean positives 1383 = 77% of k = 1792);
/// count+emit then reads ~28-31 µs against ~92-120 µs for the full tail, and
/// the count scan that pays for the branch is ~2.5 µs on the SoA slice. The
/// first draft put this path on the AoS `cells[i].threshold` reads instead —
/// interleaved A/B runs of `bench_phases` showed that variant is a wash (the
/// 84-byte-strided threshold scan costs what the gather it replaces saves),
/// which is why this function takes the slice.
pub fn select_top_k_soa(
    sel: &mut Vec<(u32, f32)>,
    potential: &[f32],
    thresholds: &[f32],
    lo: usize,
    hi: usize,
    k: usize,
    spikes: &mut Vec<u32>,
    fired: &mut [u64],
) -> u32 {
    let mut positives = 0u32;
    for i in lo..hi {
        if potential[i] - thresholds[i] > 0.0 {
            positives += 1;
        }
    }
    if (positives as usize) <= k {
        let mut count = 0u32;
        for i in lo..hi {
            if potential[i] - thresholds[i] > 0.0 {
                spikes.push(i as u32);
                fired[i / 64] |= 1u64 << (i % 64);
                count += 1;
            }
        }
        // The scan is already in ascending cell-index order — the canonical
        // order the sort in the full path exists to produce.
        return count;
    }

    sel.clear();
    sel.reserve(positives as usize);
    for i in lo..hi {
        let diff = potential[i] - thresholds[i];
        if diff > 0.0 {
            sel.push((i as u32, diff));
        }
    }

    let k = k.min(sel.len());
    if k > 0 && k < sel.len() {
        sel.select_nth_unstable_by(k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let start = spikes.len();
    let mut count = 0u32;
    for i in 0..k {
        let (idx, v) = sel[i];
        if v > 0.0 {
            spikes.push(idx);
            fired[(idx as usize) / 64] |= 1u64 << ((idx as usize) % 64);
            count += 1;
        }
    }
    spikes[start..].sort_unstable();
    count
}

/// Top-K over an explicit candidate list.
///
/// Cells absent from `candidates` are assumed to have a potential of exactly
/// `0.0`. Since every threshold is strictly positive, their score `0 - theta` is
/// negative and they can never be selected, so restricting the scan to the
/// candidates is exact rather than approximate. `ConnectomeSoA` verifies the
/// positive-threshold precondition when it is built and falls back to the dense
/// kernel if it does not hold.
pub fn select_top_k_candidates(
    sel: &mut Vec<(u32, f32)>,
    potential: &[f32],
    thresholds: &[f32],
    candidates: &[u32],
    k: usize,
    spikes: &mut Vec<u32>,
    fired: &mut [u64],
) -> u32 {
    sel.clear();
    sel.reserve(candidates.len());
    for &idx in candidates {
        let i = idx as usize;
        sel.push((idx, potential[i] - thresholds[i]));
    }

    let k = k.min(sel.len());
    if k > 0 && k < sel.len() {
        sel.select_nth_unstable_by(k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let start = spikes.len();
    let mut count = 0u32;
    for i in 0..k {
        let (idx, v) = sel[i];
        if v > 0.0 {
            spikes.push(idx);
            fired[(idx as usize) / 64] |= 1u64 << ((idx as usize) % 64);
            count += 1;
        }
    }
    spikes[start..].sort_unstable();
    count
}

/// Canonical centipawn assembly. Used by every evaluation path.
///
/// Previously `evaluate()` computed `material + snn + cx` while
/// `SpikeAccumulator::final_eval()` computed `material*0.8 + snn*0.2` with a
/// different queen value (950 vs 900) and no CX term — two different functions
/// claiming to be the same evaluation.
#[inline]
pub fn combine_eval(material_cp: i32, raw_mbon: f32, cx_cp: i32, ctx: &RootCtx) -> i32 {
    let snn_cp = (raw_mbon * ctx.eval_scale).clamp(-ctx.snn_cp_clamp, ctx.snn_cp_clamp) as i32;
    material_cp + snn_cp + cx_cp.clamp(-CX_CP_CLAMP, CX_CP_CLAMP)
}

/// Canonical material balance, in centipawns, positive for White.
#[inline]
pub fn material_balance(board: &Board) -> i32 {
    let mut diff = 0i32;
    for pt in PieceType::ALL {
        let w = board.pieces[0][pt as usize].count_ones() as i32;
        let b = board.pieces[1][pt as usize].count_ones() as i32;
        diff += (w - b) * pt.value();
    }
    diff
}

impl FlyConnectome {
    /// Fresh connectome seeded from the OS entropy source.
    pub fn new_random() -> Self {
        Self::new_from_rng(&mut rand::thread_rng())
    }

    /// Fresh connectome built from a fixed seed.
    ///
    /// Claw topology, weights, thresholds and motor projections are all drawn
    /// from the seeded stream, so the result is reproducible across runs and
    /// machines. Regression tests build their brains this way: assertions about
    /// evaluation values are meaningless against a `thread_rng()` connectome
    /// that differs on every execution.
    pub fn new_seeded(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut brain = Self::new_from_rng(&mut rng);
        // A seed identifies exactly one brain, so the version is derived from
        // it rather than from the rng stream (which `new_from_rng` has already
        // consumed). Distinct seeds then cannot collide on the GPU's cache key.
        brain.weights_version = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1);
        brain
    }

    fn new_from_rng<R: Rng>(rng: &mut R) -> Self {
        let mut kenyon_cells = Vec::with_capacity(TOTAL_KENYON_CELLS);

        // Feature pool indices 0..1024
        let feature_indices: Vec<u16> = (0..NUM_INPUT_FEATURES as u16).collect();

        for _ in 0..TOTAL_KENYON_CELLS {
            let chosen = feature_indices.choose_multiple(&mut *rng, CLAWS_PER_KC);
            let mut claws = [SynapseClaw { feature_idx: 0, weight: 0.0 }; CLAWS_PER_KC];

            for (i, &feat) in chosen.enumerate() {
                claws[i] = SynapseClaw { feature_idx: feat, weight: rng.gen_range(-0.5..0.5) };
            }

            kenyon_cells.push(KenyonCell {
                claws,
                threshold: rng.gen_range(0.2..0.8),
                fire_rate: BCM_TARGET_RATE,
                bcm_last_ply: 0,
                motor_source: rng.gen_range(0..64),
                motor_target: rng.gen_range(0..64),
                motor_weight: rng.gen_range(-0.1..0.1),
            });
        }

        let eval_mbon = MBONNeuron {
            name: "MBON_Eval".to_string(),
            weights: (0..TOTAL_KENYON_CELLS).map(|_| rng.gen_range(-0.1..0.1)).collect(),
            bias: 0.0,
        };

        Self {
            kenyon_cells,
            eval_mbon,
            central_complex: CentralComplex::new(),
            dopamine: 0.0,
            octopamine: 0.0,
            pam_dopamine: 0.0,
            ppl1_dopamine: 0.0,
            generation: 1,
            games_played: 0,
            bcm_ply: 0,
            // A fresh brain's version is drawn from the same stream that seeded
            // its weights, so two differently-seeded brains never share a
            // version — the GPU's cell cache is keyed on this and would
            // otherwise evaluate one brain with another's synapses.
            weights_version: rng.gen::<u64>().max(1),
        }
    }

    /// Extract the 1024-receptor vector into a caller-owned buffer.
    ///
    /// Pure function of `(board, color)` — deliberately free of any temporal
    /// state, because [`RootCtx::advance_from_history`] feeds its own STP trace
    /// from this output and must not observe the trace it is computing.
    pub fn extract_features_into(
        board: &Board,
        color: Color,
        feats: &mut [bool; NUM_INPUT_FEATURES],
    ) {
        feats.fill(false);
        let flip = color == Color::Black;

        // 1. Piece-Square Channels (Features 0..768)
        for c_idx in 0..2 {
            let actual_color = if c_idx == 0 { Color::White } else { Color::Black };
            let perspective_color_offset = if actual_color == color { 0 } else { 6 };

            for pt_idx in 0..6 {
                let mut bb = board.pieces[c_idx][pt_idx];
                let piece_channel = perspective_color_offset + pt_idx;

                while bb != 0 {
                    let sq = bb.trailing_zeros() as u8;
                    let pers_sq = if flip {
                        let rank = 7 - (sq / 8);
                        let file = sq % 8;
                        rank * 8 + file
                    } else {
                        sq
                    };

                    let feat_idx = (piece_channel * 64 + pers_sq as usize) % 768;
                    feats[feat_idx] = true;

                    bb &= bb - 1;
                }
            }
        }

        // 2. Castling Rights (Features 768..772)
        let (f_kingside, f_queenside, e_kingside, e_queenside) = match color {
            Color::White => (
                board.castling.white_kingside,
                board.castling.white_queenside,
                board.castling.black_kingside,
                board.castling.black_queenside,
            ),
            Color::Black => (
                board.castling.black_kingside,
                board.castling.black_queenside,
                board.castling.white_kingside,
                board.castling.white_queenside,
            ),
        };
        feats[768] = f_kingside;
        feats[769] = f_queenside;
        feats[770] = e_kingside;
        feats[771] = e_queenside;

        // 3. Side to Move & En-Passant (Features 772..774)
        feats[772] = board.side_to_move == color;
        feats[773] = board.en_passant.is_some();

        // 4. King Danger Ring (Features 774..838, 64 squares)
        let enemy_king_sq = board.king_square(color.opposite());
        let enemy_king_ring = king_attacks(enemy_king_sq) | enemy_king_sq.bitboard();
        let mut e_ring = enemy_king_ring;
        while e_ring != 0 {
            let s = e_ring.trailing_zeros() as u8;
            if board.is_square_attacked(Square(s), color) {
                let pers_s = if flip { (7 - (s / 8)) * 8 + (s % 8) } else { s };
                feats[774 + (pers_s as usize % 64)] = true;
            }
            e_ring &= e_ring - 1;
        }

        // 5. King Safety Zone (Features 838..902, 64 squares)
        let friendly_king_sq = board.king_square(color);
        let friendly_king_ring = king_attacks(friendly_king_sq) | friendly_king_sq.bitboard();
        let mut f_ring = friendly_king_ring;
        while f_ring != 0 {
            let s = f_ring.trailing_zeros() as u8;
            if board.is_square_attacked(Square(s), color.opposite()) {
                let pers_s = if flip { (7 - (s / 8)) * 8 + (s % 8) } else { s };
                feats[838 + (pers_s as usize % 64)] = true;
            }
            f_ring &= f_ring - 1;
        }

        // 6. Center Dominance & Outposts (Features 902..966, 64 squares)
        let friendly_idx = color as usize;
        let f_pawns = board.pieces[friendly_idx][PieceType::Pawn as usize];
        let f_knights = board.pieces[friendly_idx][PieceType::Knight as usize];
        for s in 0..64u8 {
            let sq = Square(s);
            if (pawn_attacks(sq, color.opposite()) & f_pawns != 0)
                || (knight_attacks(sq) & f_knights != 0)
            {
                let pers_s = if flip { (7 - (s / 8)) * 8 + (s % 8) } else { s };
                feats[902 + (pers_s as usize % 64)] = true;
            }
        }

        // 7. Open Files (Features 966..974, 8 files)
        let all_pawns = board.pieces[0][0] | board.pieces[1][0];
        for f in 0..8 {
            let file_mask = 0x0101010101010101u64 << f;
            if all_pawns & file_mask == 0 {
                feats[966 + f] = true;
            }
        }

        // 8. Semi-Open Files for Friendly Side (Features 974..982, 8 files)
        for f in 0..8 {
            let file_mask = 0x0101010101010101u64 << f;
            if f_pawns & file_mask == 0 {
                feats[974 + f] = true;
            }
        }

        // 9. Friendly Passed Pawns (Features 982..990, 8 files)
        let enemy_pawns = board.pieces[color.opposite() as usize][PieceType::Pawn as usize];
        let mut p_bb = f_pawns;
        while p_bb != 0 {
            let sq = Square(p_bb.trailing_zeros() as u8);
            let f = sq.file() as usize;
            let r = sq.rank() as usize;
            let ahead_mask = match color {
                Color::White => !((1u64 << ((r + 1) * 8)) - 1),
                Color::Black => (1u64 << (r * 8)) - 1,
            };
            let adj_files = (0x0101010101010101u64 << f)
                | (if f > 0 { 0x0101010101010101u64 << (f - 1) } else { 0 })
                | (if f < 7 { 0x0101010101010101u64 << (f + 1) } else { 0 });
            if (enemy_pawns & adj_files & ahead_mask) == 0 {
                feats[982 + f] = true;
            }
            p_bb &= p_bb - 1;
        }

        // 10. Enemy Passed Pawns (Features 990..998, 8 files)
        let mut ep_bb = enemy_pawns;
        while ep_bb != 0 {
            let sq = Square(ep_bb.trailing_zeros() as u8);
            let f = sq.file() as usize;
            let r = sq.rank() as usize;
            let ahead_mask = match color.opposite() {
                Color::White => !((1u64 << ((r + 1) * 8)) - 1),
                Color::Black => (1u64 << (r * 8)) - 1,
            };
            let adj_files = (0x0101010101010101u64 << f)
                | (if f > 0 { 0x0101010101010101u64 << (f - 1) } else { 0 })
                | (if f < 7 { 0x0101010101010101u64 << (f + 1) } else { 0 });
            if (f_pawns & adj_files & ahead_mask) == 0 {
                feats[990 + f] = true;
            }
            ep_bb &= ep_bb - 1;
        }

        // 11. Check Status (Features 998..1000)
        feats[998] = board.in_check(color.opposite()); // Enemy in check
        feats[999] = board.in_check(color); // Friendly in check

        // 12. Minor Piece Activity (Features 1000..1004)
        let f_bishops = board.pieces[friendly_idx][PieceType::Bishop as usize];
        let f_rooks = board.pieces[friendly_idx][PieceType::Rook as usize];
        let f_queens = board.pieces[friendly_idx][PieceType::Queen as usize];
        feats[1000] = f_bishops.count_ones() >= 2; // Bishop pair
        feats[1001] = f_rooks.count_ones() >= 2; // Connected rooks potential
        feats[1002] = f_queens != 0; // Queen present
        feats[1003] = enemy_king_sq.file() == 6 || enemy_king_sq.file() == 2; // Enemy king castled

        // 13. Advanced Tactical & Positional Features (Features 1004..1024)
        let outpost_squares = [
            Square::from_coords(3, 3), // d4
            Square::from_coords(4, 3), // e4
            Square::from_coords(3, 4), // d5
            Square::from_coords(4, 4), // e5
            Square::from_coords(2, 3), // c4
            Square::from_coords(5, 3), // f4
            Square::from_coords(2, 4), // c5
            Square::from_coords(5, 4), // f5
        ];
        for (i, &sq) in outpost_squares.iter().enumerate() {
            if (sq.bitboard() & f_knights) != 0 {
                if (pawn_attacks(sq, color.opposite()) & f_pawns) != 0 {
                    feats[1004 + i] = true;
                }
            }
        }

        // 1012..1014: Rooks on 7th rank (pig on 7th)
        let seventh_rank_mask = match color {
            Color::White => 0x00FF000000000000u64,
            Color::Black => 0x000000000000FF00u64,
        };
        let second_rank_mask = match color {
            Color::White => 0x000000000000FF00u64,
            Color::Black => 0x00FF000000000000u64,
        };
        let e_rooks = board.pieces[1 - friendly_idx][PieceType::Rook as usize];
        feats[1012] = (f_rooks & seventh_rank_mask) != 0;
        feats[1013] = (e_rooks & second_rank_mask) != 0;

        // 1014..1018: Absolute Pins (Friendly & Enemy)
        let all_occ = board.occupancies[2];
        let e_bishops = board.pieces[1 - friendly_idx][PieceType::Bishop as usize];
        let e_queens = board.pieces[1 - friendly_idx][PieceType::Queen as usize];
        let diag_attackers = e_bishops | e_queens;
        let orth_attackers = e_rooks | e_queens;

        let king_diag_rays = bishop_attacks(friendly_king_sq, all_occ);
        feats[1014] = (king_diag_rays & diag_attackers) != 0;

        let king_orth_rays = rook_attacks(friendly_king_sq, all_occ);
        feats[1015] = (king_orth_rays & orth_attackers) != 0;

        let f_diag_attackers = f_bishops | f_queens;
        let enemy_diag_rays = bishop_attacks(enemy_king_sq, all_occ);
        feats[1016] = (enemy_diag_rays & f_diag_attackers) != 0;

        let f_orth_attackers = f_rooks | f_queens;
        let enemy_orth_rays = rook_attacks(enemy_king_sq, all_occ);
        feats[1017] = (enemy_orth_rays & f_orth_attackers) != 0;

        // 1018: Doubled rooks on open / semi-open file
        for f in 0..8 {
            let file_mask = 0x0101010101010101u64 << f;
            if (f_rooks & file_mask).count_ones() >= 2 {
                feats[1018] = true;
                break;
            }
        }

        // 1019: Battery (Queen + Bishop aligned on diagonal)
        if f_queens != 0 && f_bishops != 0 {
            let q_sq = Square(f_queens.trailing_zeros() as u8);
            feats[1019] = (bishop_attacks(q_sq, all_occ) & f_bishops) != 0;
        }

        // 1020: Protected passed pawn presence
        feats[1020] = feats[982..990].iter().any(|&b| b);

        // 1021: King pawn shield intact
        feats[1021] = match color {
            Color::White => {
                (f_pawns & 0x000000000000E000u64 != 0) || (f_pawns & 0x0000000000000700u64 != 0)
            }
            Color::Black => {
                (f_pawns & 0x00E0000000000000u64 != 0) || (f_pawns & 0x0700000000000000u64 != 0)
            }
        };

        // 1022: Space dominance (pawns on 4th rank or beyond)
        let space_mask = match color {
            Color::White => 0x000000FFFF000000u64,
            Color::Black => 0x00000000FFFF0000u64,
        };
        feats[1022] = (f_pawns & space_mask).count_ones() >= 3;

        // 1023: Development lead (3+ minor pieces active)
        let back_rank = match color {
            Color::White => 0x00000000000000FFu64,
            Color::Black => 0xFF00000000000000u64,
        };
        feats[1023] = ((f_knights | f_bishops) & !back_rank).count_ones() >= 3;
    }

    /// Convenience wrapper returning the receptor vector by value.
    #[inline]
    pub fn extract_features(board: &Board, color: Color) -> [bool; NUM_INPUT_FEATURES] {
        let mut feats = [false; NUM_INPUT_FEATURES];
        Self::extract_features_into(board, color, &mut feats);
        feats
    }

    /// Receptor vector actually seen by the network: raw features with the
    /// frozen STP tension trace overlaid.
    ///
    /// Every evaluation path must go through this function, otherwise the dense
    /// and incremental paths would disagree about which receptors are on.
    #[inline]
    pub fn effective_features(
        board: &Board,
        color: Color,
        ctx: &RootCtx,
        feats: &mut [bool; NUM_INPUT_FEATURES],
    ) {
        Self::extract_features_into(board, color, feats);
        Self::apply_stp(feats, ctx, color);
    }

    /// Overlay the frozen STP tension trace onto a freshly extracted receptor
    /// vector. A receptor that was active in the recent past stays active while
    /// its trace is above `STP_GATE`, which is how "this square is still under
    /// tactical tension two plies later" is represented.
    #[inline]
    fn apply_stp(feats: &mut [bool; NUM_INPUT_FEATURES], ctx: &RootCtx, color: Color) {
        if !ctx.stp_enabled {
            return;
        }
        let c = color as usize;
        for i in 0..NUM_INPUT_FEATURES {
            if !feats[i] && ctx.stp_trace[c][i] > STP_GATE {
                feats[i] = true;
            }
        }
    }

    /// Forward pass over all 65,536 Kenyon Cells.
    ///
    /// `&self`: the connectome is immutable during search. This is enforced by
    /// the compiler, which is the point — the previous `&mut self` signature
    /// made both the FM-1 octopamine drift and the FM-2 heat aliasing possible,
    /// and made any form of search parallelism impossible.
    ///
    /// All mutable state lives in `sc`; all history-dependent modulation lives
    /// in `ctx` and is read-only here.
    pub fn evaluate(&self, board: &Board, ctx: &RootCtx, sc: &mut EvalScratch) -> EvalOut {
        // The AoS reference path always materialises the claw mask: it is the
        // implementation plasticity is written against. That also means it
        // overwrites every entry, so a following sparse pass must not trust its
        // incremental clear.
        sc.set_claw_mask_valid(true);
        sc.mark_mask_written_densely();

        // 1. Receptors (+ frozen short-term tension trace)
        Self::effective_features(board, Color::White, ctx, &mut sc.feats_white);
        Self::effective_features(board, Color::Black, ctx, &mut sc.feats_black);

        // 2. Membrane potentials
        for i in 0..NUM_KC_PER_HEMISPHERE {
            let mask = claw_mask(&self.kenyon_cells[i].claws, &sc.feats_white);
            sc.claw_mask[i] = mask;
            sc.potential[i] = membrane_from_mask(&self.kenyon_cells[i].claws, mask);
        }
        for i in NUM_KC_PER_HEMISPHERE..TOTAL_KENYON_CELLS {
            let mask = claw_mask(&self.kenyon_cells[i].claws, &sc.feats_black);
            sc.claw_mask[i] = mask;
            sc.potential[i] = membrane_from_mask(&self.kenyon_cells[i].claws, mask);
        }

        // 3. APL lateral inhibition, per hemisphere
        sc.spikes.clear();
        sc.fired.fill(0);

        let white_count = select_top_k(
            &mut sc.sel,
            &sc.potential,
            &self.kenyon_cells,
            0,
            NUM_KC_PER_HEMISPHERE,
            ctx.top_k,
            &mut sc.spikes,
            &mut sc.fired,
        );
        let black_count = select_top_k(
            &mut sc.sel,
            &sc.potential,
            &self.kenyon_cells,
            NUM_KC_PER_HEMISPHERE,
            TOTAL_KENYON_CELLS,
            ctx.top_k,
            &mut sc.spikes,
            &mut sc.fired,
        );
        sc.spikes_white = white_count;

        // 4. Policy motor head for THIS position
        sc.heat.clear();
        for &idx in &sc.spikes {
            let cell = &self.kenyon_cells[idx as usize];
            if cell.motor_weight.abs() > 0.001 {
                let from = (cell.motor_source as usize) & 63;
                let to = (cell.motor_target as usize) & 63;
                let w = cell.motor_weight;
                sc.heat.moves[from][to] += w;
                sc.heat.source_heat[from] += w;
                sc.heat.target_heat[to] += w;
            }
        }

        // 5. MBON readout
        let mut raw_mbon = self.eval_mbon.bias;
        for &idx in &sc.spikes {
            raw_mbon += self.eval_mbon.weights[idx as usize];
        }

        // 6. Assemble centipawns
        let material_cp = material_balance(board);
        let cx_raw = self.central_complex.evaluate(board, Color::White);
        let cx_cp = cx_raw.clamp(-CX_CP_CLAMP, CX_CP_CLAMP);
        let cp = combine_eval(material_cp, raw_mbon, cx_cp, ctx);

        let side_adjusted = match board.side_to_move {
            Color::White => cp,
            Color::Black => -cp,
        };
        let win_probability = 1.0 / (1.0 + (-(cp as f32) / 400.0).exp());

        EvalOut {
            cp,
            side_adjusted,
            raw_mbon,
            material_cp,
            cx_cp,
            spikes_white: white_count,
            spikes_black: black_count,
            win_probability,
            top_k: ctx.top_k,
        }
    }

    /// Owned, serialisable snapshot for the UI. Allocates; never call from a
    /// search hot path.
    pub fn telemetry_from(&self, out: &EvalOut, sc: &EvalScratch, ctx: &RootCtx) -> BrainTelemetry {
        BrainTelemetry {
            active_spikes_white: out.spikes_white,
            active_spikes_black: out.spikes_black,
            total_active_spikes: out.total_spikes(),
            dopamine_level: self.dopamine,
            octopamine_level: ctx.octopamine,
            pam_level: self.pam_dopamine,
            ppl1_level: self.ppl1_dopamine,
            recent_reward: 0.0,
            eval_centipawns: out.cp,
            win_probability: out.win_probability,
            generation: self.generation,
            games_played: self.games_played,
            active_kc_indices: sc.spikes.clone(),
        }
    }

    /// Score a candidate move using the policy head of a **specific** position.
    ///
    /// `heat` must be the heat map produced by `evaluate()` for the same board
    /// that `mv` is legal in. Passing it explicitly is the fix for FM-2.
    pub fn score_move_prior(&self, heat: &MotorHeat, mv: &Move, board: &Board) -> i32 {
        let ring = self.central_complex.compute_ring_state(board);
        self.score_move_prior_with_ring(heat, mv, board, &ring)
    }

    /// Score a candidate move with a precomputed Central Complex `RingNeurons` state.
    pub fn score_move_prior_with_ring(
        &self,
        heat: &MotorHeat,
        mv: &Move,
        board: &Board,
        ring: &crate::snn::central_complex::RingNeurons,
    ) -> i32 {
        let mut score = 0i32;

        // 1. Two-Head Policy Motor Head Prior (Descending Neuron projection)
        let policy_vote = heat.vote(mv.from.0 as usize, mv.to.0 as usize);
        score += (policy_vote * 40.0).clamp(-500.0, 500.0) as i32;

        // 2. Central Complex (CX) Spatial Guidance with precomputed ring
        score += self.central_complex.score_move_guidance_with_ring(mv, board, ring);

        // 3. Tactical Heuristics (MVV-LVA)
        if let Some(victim) = board.piece_at(mv.to) {
            let attacker = board
                .piece_at(mv.from)
                .map(|p| p.piece_type)
                .unwrap_or(PieceType::Pawn);
            score += 10000 + victim.piece_type.value() * 10 - attacker.value();
        } else if !mv.is_en_passant {
            // Tactical Hanging Guard: heavily penalize suicidal quiet blunders detected by SEE
            let see_val = crate::chess::see::see(board, *mv);
            if see_val < 0 {
                score += see_val * 2;
            }
        }
        if mv.promotion.is_some() {
            score += 9000;
        }
        if mv.is_castling {
            score += 400; // Encourage early castling safety
        }

        // 4. Center control incentive
        let center_dist = (3.5 - mv.to.file() as f32).abs() + (3.5 - mv.to.rank() as f32).abs();
        score += ((7.0 - center_dist) * 20.0) as i32;

        // 5. Opening king safety invariant: heavily penalize suicidal f2-f3 / f7-f6 before move 6
        if board.fullmove_number <= 6 {
            let from = mv.from.0;
            let to = mv.to.0;
            let is_f_pawn_push = (from == 13 && to == 21) || (from == 53 && to == 45);
            if is_f_pawn_push && board.piece_at(mv.from).map(|p| p.piece_type == PieceType::Pawn).unwrap_or(false) {
                score -= 1500; // Strong penalty against early diagonal king exposure
            }
        }

        score
    }

    /// Score a candidate move purely by the fly's policy (SNN Motor Heat + Central Complex + tactical safety),
    /// without the +10,000 MVV-LVA alpha-beta move ordering blanket that forces captures over positional moves.
    pub fn score_distillation_policy_prior(
        &self,
        heat: &MotorHeat,
        mv: &Move,
        board: &Board,
        ring: &crate::snn::central_complex::RingNeurons,
    ) -> i32 {
        let mut score = 0i32;

        // 1. Two-Head Policy Motor Head Prior (Descending Neuron projection)
        let policy_vote = heat.vote(mv.from.0 as usize, mv.to.0 as usize);
        score += (policy_vote * 60.0).clamp(-800.0, 800.0) as i32;

        // 2. Central Complex (CX) Spatial Guidance with precomputed ring
        score += self.central_complex.score_move_guidance_with_ring(mv, board, ring);

        // 3. Tactical Hanging Guard: penalize blunders detected by Static Exchange Evaluation (SEE)
        let see_val = crate::chess::see::see(board, *mv);
        if see_val < 0 {
            score += see_val * 2; // Penalize losing trades / hanging pieces
        } else if see_val > 0 {
            score += (see_val * 3) / 2; // Sound captures get rewarded by material gain, not blanket 10,000
        }

        if mv.promotion.is_some() {
            score += 800;
        }
        if mv.is_castling {
            score += 150;
        }

        // 4. Center control incentive
        let center_dist = (3.5 - mv.to.file() as f32).abs() + (3.5 - mv.to.rank() as f32).abs();
        score += ((7.0 - center_dist) * 15.0) as i32;

        // 5. Opening king safety: penalize suicidal early f-pawn pushes
        if board.fullmove_number <= 6 {
            let from = mv.from.0;
            let to = mv.to.0;
            let is_f_pawn_push = (from == 13 && to == 21) || (from == 53 && to == 45);
            if is_f_pawn_push && board.piece_at(mv.from).map(|p| p.piece_type == PieceType::Pawn).unwrap_or(false) {
                score -= 1000;
            }
        }

        score
    }

    /// Safe homeostatic sleep.
    ///
    /// # What this deliberately does NOT do
    ///
    /// The previous implementation pruned every `|w| < 0.025` to exactly zero
    /// and multiplied every survivor by `0.98`. Both operations are destructive
    /// to distilled knowledge:
    ///
    /// * a 1M-position distillation run deposits per-weight deltas of roughly
    ///   `0.010..0.020`, so the pruning cutoff sat *above* the entire learned
    ///   signal and erased it;
    /// * the blind `0.98` rescale then shrank whatever had survived, once per
    ///   sleep cycle, compounding geometrically.
    ///
    /// Measured effect: win rate dropping from ~70% back to ~50% after a sleep.
    ///
    /// # What it does instead
    ///
    /// 1. Clears accumulated neurohormonal stress.
    /// 2. Clears eligibility traces (the actual "fatigue" state).
    /// 3. Applies an Oja-style radial pull **only** to anomalously inflated
    ///    weights, `|w| > SLEEP_OJA_RHO`:
    ///
    /// ```text
    /// w <- w - eta * (w^2 / rho^2 - 1) * w        for |w| > rho
    /// ```
    ///
    /// For `|w| <= rho` the correction term is not merely small, it is *not
    /// applied at all*, so fine-grained distilled synapses are bit-for-bit
    /// preserved. The radial form has `|w| = rho` as its unique attracting
    /// fixed point, so saturated weights walk back toward the shell instead of
    /// sitting dead against the clamp.
    /// 4. Runs the symmetric O(N) half of the BCM homeostasis (see
    ///    [`super::plasticity::StdpPlasticityEngine::apply_bcm_homeostasis`]),
    ///    which only ever touches thresholds — never weights.
    /// `traces` is the eligibility state of the current training session, if
    /// one is active. Sleep clears it; invoked from the UI outside a session
    /// there is simply no fatigue to clear and `None` is correct.
    pub fn sleep_consolidation(&mut self, traces: Option<&mut EligibilityTraces>) -> SleepReport {
        let start = std::time::Instant::now();

        let mut examined_count = 0usize;
        let mut regularized_count = 0usize;
        let traces_cleared = match traces {
            Some(t) => {
                let n = t.nonzero_count();
                t.reset();
                n
            }
            None => 0,
        };
        let mut max_before = 0.0f32;
        let mut max_after = 0.0f32;
        let bcm_now = self.bcm_ply;

        #[inline]
        fn oja_pullback(w: f32) -> f32 {
            // Only inflated weights are touched; everything else is returned
            // completely unchanged.
            if w.abs() <= SLEEP_OJA_RHO {
                return w;
            }
            let excess = (w * w) / (SLEEP_OJA_RHO * SLEEP_OJA_RHO) - 1.0;
            let pulled = w - SLEEP_OJA_ETA * excess * w;
            // The step is far too small to overshoot at any reachable weight,
            // but guard the sign anyway so this can never invert a synapse.
            if pulled * w <= 0.0 {
                SLEEP_OJA_RHO * w.signum()
            } else {
                pulled
            }
        }

        for kc in self.kenyon_cells.iter_mut() {
            for claw in &mut kc.claws {
                examined_count += 1;

                max_before = max_before.max(claw.weight.abs());
                let new_w = oja_pullback(claw.weight);
                if new_w != claw.weight {
                    claw.weight = new_w;
                    regularized_count += 1;
                }
                max_after = max_after.max(claw.weight.abs());
            }

            examined_count += 1;
            max_before = max_before.max(kc.motor_weight.abs());
            let new_mw = oja_pullback(kc.motor_weight);
            if new_mw != kc.motor_weight {
                kc.motor_weight = new_mw;
                regularized_count += 1;
            }
            max_after = max_after.max(kc.motor_weight.abs());

            // Symmetric BCM sweep. The O(K) per-ply update can only push the
            // thresholds of cells that fired; permanently silent cells need the
            // opposite push so they can re-enter the competition, and that is
            // inherently O(N). Thresholds only — weights are never involved.
            let elapsed = bcm_now.saturating_sub(kc.bcm_last_ply).min(512);
            if elapsed > 0 {
                kc.fire_rate *= BCM_RATE_DECAY.powi(elapsed as i32);
            }
            let delta = BCM_THETA_LR * (kc.fire_rate - BCM_TARGET_RATE);
            kc.threshold = (kc.threshold + delta).clamp(THRESHOLD_MIN, THRESHOLD_MAX);

            kc.fire_rate = BCM_TARGET_RATE;
            kc.bcm_last_ply = 0;
        }

        for w in self.eval_mbon.weights.iter_mut() {
            examined_count += 1;
            max_before = max_before.max(w.abs());
            let new_w = oja_pullback(*w);
            if new_w != *w {
                *w = new_w;
                regularized_count += 1;
            }
            max_after = max_after.max(w.abs());
        }

        // Clear accumulated neurohormonal stress.
        self.octopamine = 0.0;
        self.pam_dopamine = 0.0;
        self.ppl1_dopamine = 0.0;
        self.dopamine = 0.0;
        self.bcm_ply = 0;

        // The Oja pass rewrote weights above the rho shell; the GPU's cached
        // cell buffer must not survive that.
        if regularized_count > 0 {
            self.bump_weights();
        }

        let duration_ms = start.elapsed().as_millis() as u64;

        SleepReport {
            synapses_pruned: 0,
            total_synapses_examined: examined_count,
            weights_normalized: regularized_count,
            noise_cutoff: SLEEP_OJA_RHO,
            // Nothing is ever deleted any more.
            memory_retention_pct: 100.0,
            duration_ms,
            message: match crate::i18n::current_lang() {
                crate::i18n::AppLang::En => format!(
                    "Safe sleep finished in {} ms. Synapses examined: {}. Pruned: 0 (pruning disabled). Soft Oja regularization applied to {} bloated weights (|w| > {}). Fatigue traces cleared: {}. Peak |w|: {:.3} -> {:.3}. Memory retained: 100%.",
                    duration_ms,
                    examined_count,
                    regularized_count,
                    SLEEP_OJA_RHO,
                    traces_cleared,
                    max_before,
                    max_after
                ),
                crate::i18n::AppLang::Ru => format!(
                    "Безопасный сон завершён за {} мс. Синапсов осмотрено: {}. Отсечено: 0 (прунинг отключён). Мягкая регуляризация Ойи применена к {} раздутым весам (|w| > {}). Очищено следов усталости: {}. Пик |w|: {:.3} -> {:.3}. Память сохранена на 100%.",
                    duration_ms,
                    examined_count,
                    regularized_count,
                    SLEEP_OJA_RHO,
                    traces_cleared,
                    max_before,
                    max_after
                ),
                crate::i18n::AppLang::Uk => format!(
                    "Безпечний сон завершено за {} мс. Синапсів оглянуто: {}. Відсічено: 0 (прунінг вимкнено). М'яку регуляризацію Ойї застосовано до {} роздутих ваг (|w| > {}). Очищено слідів втоми: {}. Пік |w|: {:.3} -> {:.3}. Пам'ять збережено на 100%.",
                    duration_ms,
                    examined_count,
                    regularized_count,
                    SLEEP_OJA_RHO,
                    traces_cleared,
                    max_before,
                    max_after
                ),
            },
            traces_cleared,
            max_abs_weight_before: max_before,
            max_abs_weight_after: max_after,
        }
    }

    /// Complete reset of weights and generation back to fresh random SNN baseline
    pub fn reset_weights(&mut self) {
        *self = Self::new_random();
        // `new_random` draws its own version, but the caller's brain identity is
        // unchanged and any cached copy of the old weights must be dropped.
        self.bump_weights();
    }

    /// Reset NTE-specific spatial glomeruli bindings back to uniform random distribution
    pub fn reset_nte(&mut self) {
        let mut rng = rand::thread_rng();
        let feature_indices: Vec<u16> = (0..NUM_INPUT_FEATURES as u16).collect();

        for kc in self.kenyon_cells.iter_mut() {
            let chosen = feature_indices.choose_multiple(&mut rng, CLAWS_PER_KC);
            for (i, &feat) in chosen.enumerate() {
                kc.claws[i] = SynapseClaw { feature_idx: feat, weight: rng.gen_range(-0.5..0.5) };
            }
            kc.threshold = rng.gen_range(0.2..0.8);
            kc.fire_rate = BCM_TARGET_RATE;
            kc.bcm_last_ply = 0;
            kc.motor_source = rng.gen_range(0..64);
            kc.motor_target = rng.gen_range(0..64);
            kc.motor_weight = rng.gen_range(-0.1..0.1);
        }

        for w in self.eval_mbon.weights.iter_mut() {
            *w = rng.gen_range(-0.1..0.1);
        }
        self.eval_mbon.bias = 0.0;
        self.central_complex = CentralComplex::new();
        self.dopamine = 0.0;
        self.octopamine = 0.0;
        self.pam_dopamine = 0.0;
        self.ppl1_dopamine = 0.0;
        self.generation = 1;
        self.games_played = 0;
        self.bcm_ply = 0;

        // Every claw, MBON weight and motor head was rewritten: the GPU's cached
        // cell buffer is now describing a brain that no longer exists.
        self.bump_weights();
    }
}
