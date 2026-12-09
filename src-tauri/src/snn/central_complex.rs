use crate::chess::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
    Board, Color, Move, PieceType, Square,
};
use super::opening_memory::OpeningRingMemory;
use serde::{Deserialize, Serialize};

/// Drosophila Central Complex (CX) Vector Engine with Ring Neurons & Attractor Memory.
///
/// Models the primary navigation and action-selection neuropils of the insect brain:
/// 1. **Ellipsoid Body (EB)**: 16-wedge circular compass toroid (E-PG heading neurons).
///    Tracks the angular distribution of piece activity and pawn structure along the 8 board files:
///    - Wedges 0..7: White spatial heading vector across files A..H.
///    - Wedges 8..15: Black spatial heading vector across files A..H.
///    A continuous attractor network (CAN) forms an activity bump indicating the active
///    axis of flank attack or coordinated convergence.
///
/// 2. **Protocerebral Bridge (PB)**: 16 glomeruli (8 per hemisphere) tracking topological
///    structural tension across files, pawn locks, and phase transitions.
///
/// 3. **Fan-shaped Body (FB)**: Action selection and spatial navigation layers computing
///    opposing asphyxiation (mobility restriction), center dominance, and flank exposure.
///
/// 4. **Episodic Pawn Skeleton Topology**: Recognizes canonical structural landmarks
///    (French/Caro-Kann, Sicilian Asymmetric, King's Indian, Open Center, Endgame Passed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PawnSkeletonType {
    /// Open Center: e4-e5 or open d/e files with fluid tactical lines.
    OpenCenter,
    /// Closed Center (French / Caro-Kann): advanced, interlocked central pawn chains (e5 vs e6/d5).
    ClosedFrenchCaro,
    /// Asymmetric Flank (Sicilian): asymmetric c/d pawn exchanges and wing counter-thrusts.
    AsymmetricFlank,
    /// King's Indian: c4/d5/e4 wedge facing d6/e5 with flank storm potential.
    KingsIndian,
    /// Endgame Passed: 5 or fewer pawns, passed pawns dominating conversion.
    EndgamePassed,
    /// Fluid Dynamic: flexible, developing uncommitted pawn structure.
    FluidDynamic,
}

impl Default for PawnSkeletonType {
    fn default() -> Self {
        Self::FluidDynamic
    }
}

/// Dynamic Ring Neuron state of the Drosophila Central Complex.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RingNeurons {
    /// 16 heading wedges of the Ellipsoid Body (EB).
    /// Wedges 0..7: White file activation [A..H].
    /// Wedges 8..15: Black file activation [A..H].
    pub eb_wedges: [f32; 16],
    /// 16 glomeruli of the Protocerebral Bridge (PB) tracking topological structural tension.
    pub pb_glomeruli: [f32; 16],
    /// Active pawn skeleton landmark recognized by episodic ring memory.
    pub skeleton: PawnSkeletonType,
}

impl Default for RingNeurons {
    fn default() -> Self {
        Self {
            eb_wedges: [0.0; 16],
            pb_glomeruli: [0.0; 16],
            skeleton: PawnSkeletonType::FluidDynamic,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CentralComplex {
    pub king_attack_weight: f32,
    pub mobility_weight: f32,
    pub center_weight: f32,
    pub safety_weight: f32,
    #[serde(default)]
    pub ring_neurons: RingNeurons,
    /// Opening repertoire the engine writes for itself from its own games.
    ///
    /// Ring neurons in the fly's ellipsoid body store landmark-to-heading
    /// associations written by experience; this is the same idea with the pawn
    /// skeleton plus position identity as the landmark and a move as the
    /// heading. Read-only during search, updated only when a real game ends.
    #[serde(default)]
    pub opening_memory: OpeningRingMemory,
}

impl Default for CentralComplex {
    fn default() -> Self {
        Self {
            king_attack_weight: 1.5,
            mobility_weight: 0.8,
            center_weight: 1.2,
            safety_weight: 1.0,
            ring_neurons: RingNeurons::default(),
            opening_memory: OpeningRingMemory::new(),
        }
    }
}

impl CentralComplex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates the positional/spatial bonus in centipawns for the side to move.
    /// Positive: advantageous spatial strangle / attack vector for `color`.
    /// Negative: cramped or exposed position.
    pub fn evaluate(&self, board: &Board, color: Color) -> i32 {
        self.features(board, color)
            .weighted(self)
            .clamp(-250.0, 250.0) as i32
    }

    /// The weight-independent spatial features of a position, in raw units.
    ///
    /// Split out of [`Self::evaluate`] so a caller can ask what a *move* did to
    /// the spatial picture. The role profiles of the swarm differ only in the four
    /// weights, and applied at the leaf that difference is a level shift of tens of
    /// centipawns and a ranking difference of one or two -- which a blend cannot
    /// see, because a softmax over scores is exactly shift-invariant. At the root
    /// the same weights act on a *delta*, where they rank. See
    /// `crate::engine::swarm::SwarmConfig::role_root_gain`.
    pub fn features(&self, board: &Board, color: Color) -> SpatialFeatures {
        let us = color;
        let them = color.opposite();

        // 1. Ellipsoid Body (EB): King Attack Vectors
        let us_king_pressure = self.compute_king_attack_pressure(board, us, them);
        let them_king_pressure = self.compute_king_attack_pressure(board, them, us);
        let net_king_pressure = us_king_pressure - them_king_pressure;

        // 2. Fan-shaped Body (FB): Mobility Asphyxiation
        let (us_controlled, them_controlled) = self.compute_controlled_squares(board);
        let us_mobility = us_controlled.count_ones() as i32;
        let them_mobility = them_controlled.count_ones() as i32;
        let net_mobility = us_mobility - them_mobility;

        // 3. Center Dominance (e4, d4, e5, d5 and extended center c3..f6)
        let center_mask: u64 = 0x00003C3C3C3C0000; // ranks 3..6, files c..f
        let us_center = (us_controlled & center_mask).count_ones() as i32;
        let them_center = (them_controlled & center_mask).count_ones() as i32;
        let net_center = us_center - them_center;

        // 4. Friendly King Safety / Open Lines Exposure
        let us_king_exposure = self.compute_king_exposure(board, us);
        let them_king_exposure = self.compute_king_exposure(board, them);
        let net_safety = them_king_exposure - us_king_exposure;

        // 5. Ellipsoid Body Ring Convergence
        let ring_bonus = self.evaluate_ring_convergence(board, color);

        SpatialFeatures {
            king_pressure: net_king_pressure,
            mobility: net_mobility,
            center: net_center,
            safety: net_safety,
            ring: ring_bonus,
        }
    }

    /// Computes King Attack Pressure:
    /// Measures how many friendly pieces are attacking the Chebyshev distance <= 1 ring
    /// surrounding the enemy King.
    pub fn compute_king_attack_pressure(
        &self,
        board: &Board,
        attacker_color: Color,
        defender_color: Color,
    ) -> i32 {
        let enemy_king_sq = board.king_square(defender_color);
        let king_ring = king_attacks(enemy_king_sq) | enemy_king_sq.bitboard();
        let att_idx = attacker_color as usize;
        let occupied = board.occupancies[2];

        let mut pressure = 0i32;

        // Pawns attacking king ring
        let pawns = board.pieces[att_idx][PieceType::Pawn as usize];
        let mut p_bb = pawns;
        while p_bb != 0 {
            let sq = Square(p_bb.trailing_zeros() as u8);
            if pawn_attacks(sq, attacker_color) & king_ring != 0 {
                pressure += 2;
            }
            p_bb &= p_bb - 1;
        }

        // Knights attacking king ring
        let knights = board.pieces[att_idx][PieceType::Knight as usize];
        let mut n_bb = knights;
        while n_bb != 0 {
            let sq = Square(n_bb.trailing_zeros() as u8);
            let hits = (knight_attacks(sq) & king_ring).count_ones() as i32;
            pressure += hits * 3;
            n_bb &= n_bb - 1;
        }

        // Bishops attacking king ring
        let bishops = board.pieces[att_idx][PieceType::Bishop as usize];
        let mut b_bb = bishops;
        while b_bb != 0 {
            let sq = Square(b_bb.trailing_zeros() as u8);
            let hits = (bishop_attacks(sq, occupied) & king_ring).count_ones() as i32;
            pressure += hits * 3;
            b_bb &= b_bb - 1;
        }

        // Rooks attacking king ring
        let rooks = board.pieces[att_idx][PieceType::Rook as usize];
        let mut r_bb = rooks;
        while r_bb != 0 {
            let sq = Square(r_bb.trailing_zeros() as u8);
            let hits = (rook_attacks(sq, occupied) & king_ring).count_ones() as i32;
            pressure += hits * 4;
            r_bb &= r_bb - 1;
        }

        // Queens attacking king ring
        let queens = board.pieces[att_idx][PieceType::Queen as usize];
        let mut q_bb = queens;
        while q_bb != 0 {
            let sq = Square(q_bb.trailing_zeros() as u8);
            let hits = (queen_attacks(sq, occupied) & king_ring).count_ones() as i32;
            pressure += hits * 6;
            q_bb &= q_bb - 1;
        }

        pressure
    }

    /// Computes controlled squares bitmasks for both White and Black.
    pub fn compute_controlled_squares(&self, board: &Board) -> (u64, u64) {
        let occupied = board.occupancies[2];
        let mut white_controlled = 0u64;
        let mut black_controlled = 0u64;

        for c_idx in 0..2 {
            let color = if c_idx == 0 { Color::White } else { Color::Black };
            let mut controlled = 0u64;

            // Pawns
            let mut pawns = board.pieces[c_idx][PieceType::Pawn as usize];
            while pawns != 0 {
                let sq = Square(pawns.trailing_zeros() as u8);
                controlled |= pawn_attacks(sq, color);
                pawns &= pawns - 1;
            }

            // Knights
            let mut knights = board.pieces[c_idx][PieceType::Knight as usize];
            while knights != 0 {
                let sq = Square(knights.trailing_zeros() as u8);
                controlled |= knight_attacks(sq);
                knights &= knights - 1;
            }

            // Bishops
            let mut bishops = board.pieces[c_idx][PieceType::Bishop as usize];
            while bishops != 0 {
                let sq = Square(bishops.trailing_zeros() as u8);
                controlled |= bishop_attacks(sq, occupied);
                bishops &= bishops - 1;
            }

            // Rooks
            let mut rooks = board.pieces[c_idx][PieceType::Rook as usize];
            while rooks != 0 {
                let sq = Square(rooks.trailing_zeros() as u8);
                controlled |= rook_attacks(sq, occupied);
                rooks &= rooks - 1;
            }

            // Queens
            let mut queens = board.pieces[c_idx][PieceType::Queen as usize];
            while queens != 0 {
                let sq = Square(queens.trailing_zeros() as u8);
                controlled |= queen_attacks(sq, occupied);
                queens &= queens - 1;
            }

            // King
            let king_sq = board.king_square(color);
            controlled |= king_attacks(king_sq);

            if c_idx == 0 {
                white_controlled = controlled;
            } else {
                black_controlled = controlled;
            }
        }

        (white_controlled, black_controlled)
    }

    /// Computes king exposure penalty: open files and missing pawn shelter near king.
    pub fn compute_king_exposure(&self, board: &Board, color: Color) -> i32 {
        let king_sq = board.king_square(color);
        let k_file = king_sq.file();
        let k_rank = king_sq.rank();

        let mut exposure = 0i32;

        // Check 3 files: k_file - 1, k_file, k_file + 1
        let min_f = if k_file > 0 { k_file - 1 } else { 0 };
        let max_f = if k_file < 7 { k_file + 1 } else { 7 };

        let c_idx = color as usize;
        let own_pawns = board.pieces[c_idx][PieceType::Pawn as usize];

        for f in min_f..=max_f {
            let file_mask = 0x0101010101010101u64 << f;
            let pawns_on_file = own_pawns & file_mask;
            if pawns_on_file == 0 {
                exposure += 2; // Completely open file directly in front of king
            } else {
                // Distance of closest pawn to king
                let pawn_ranks: Vec<u8> = (0..8)
                    .filter(|&r| (pawns_on_file & (1u64 << (r * 8 + f))) != 0)
                    .collect();
                if let Some(&closest_r) = pawn_ranks.first() {
                    let diff = (closest_r as i32 - k_rank as i32).abs();
                    if diff > 2 {
                        exposure += 1; // Shield is advanced too far
                    }
                }
            }
        }

        // Opening suicidal king exposure: opening f2-f3 (White) or f7-f6 (Black)
        // exposes the e1-h4 / e8-h5 diagonal before castling
        if board.fullmove_number <= 10 {
            match color {
                Color::White => {
                    let f2_sq = Square(13);
                    let f_pawn_at_f2 = board
                        .piece_at(f2_sq)
                        .map(|p| p.piece_type == PieceType::Pawn && p.color == Color::White)
                        .unwrap_or(false);
                    let b_queens = board.pieces[1][PieceType::Queen as usize];
                    let b_bishops = board.pieces[1][PieceType::Bishop as usize];
                    if king_sq.0 == 4 && !f_pawn_at_f2 && (b_queens != 0 || b_bishops != 0) {
                        exposure += 40; // Massive ~120 cp penalty in CX evaluation
                    }
                }
                Color::Black => {
                    let f7_sq = Square(53);
                    let f_pawn_at_f7 = board
                        .piece_at(f7_sq)
                        .map(|p| p.piece_type == PieceType::Pawn && p.color == Color::Black)
                        .unwrap_or(false);
                    let w_queens = board.pieces[0][PieceType::Queen as usize];
                    let w_bishops = board.pieces[0][PieceType::Bishop as usize];
                    if king_sq.0 == 60 && !f_pawn_at_f7 && (w_queens != 0 || w_bishops != 0) {
                        exposure += 40; // Massive ~120 cp penalty in CX evaluation
                    }
                }
            }
        }

        exposure
    }

    /// Computes the Ellipsoid Body (EB) 16-wedge ring attractor state and
    /// Protocerebral Bridge (PB) topological state for this board.
    pub fn compute_ring_state(&self, board: &Board) -> RingNeurons {
        let mut eb_wedges = [0.0f32; 16];
        let mut pb_glomeruli = [0.0f32; 16];

        let w_pawns = board.pieces[0][PieceType::Pawn as usize];
        let b_pawns = board.pieces[1][PieceType::Pawn as usize];
        let w_knights = board.pieces[0][PieceType::Knight as usize];
        let b_knights = board.pieces[1][PieceType::Knight as usize];
        let w_bishops = board.pieces[0][PieceType::Bishop as usize];
        let b_bishops = board.pieces[1][PieceType::Bishop as usize];
        let w_rooks = board.pieces[0][PieceType::Rook as usize];
        let b_rooks = board.pieces[1][PieceType::Rook as usize];
        let w_queens = board.pieces[0][PieceType::Queen as usize];
        let b_queens = board.pieces[1][PieceType::Queen as usize];

        let mut w_raw = [0.0f32; 8];
        let mut b_raw = [0.0f32; 8];

        for f in 0..8 {
            let file_mask = 0x0101010101010101u64 << f;
            w_raw[f] = (w_pawns & file_mask).count_ones() as f32 * 1.0
                + ((w_knights | w_bishops) & file_mask).count_ones() as f32 * 1.5
                + ((w_rooks | w_queens) & file_mask).count_ones() as f32 * 2.0;

            b_raw[f] = (b_pawns & file_mask).count_ones() as f32 * 1.0
                + ((b_knights | b_bishops) & file_mask).count_ones() as f32 * 1.5
                + ((b_rooks | b_queens) & file_mask).count_ones() as f32 * 2.0;
        }

        // Biological continuous attractor network (CAN) lateral smoothing across the 8 file wedges:
        // E_i = 0.6 * W_i + 0.2 * (W_{i-1} + W_{i+1})
        for f in 0..8 {
            let left = if f == 0 { 7 } else { f - 1 };
            let right = if f == 7 { 0 } else { f + 1 };
            eb_wedges[f] = 0.6 * w_raw[f] + 0.2 * (w_raw[left] + w_raw[right]);
            eb_wedges[8 + f] = 0.6 * b_raw[f] + 0.2 * (b_raw[left] + b_raw[right]);
        }

        // PB Glomeruli 0..7: Open / semi-open files tension
        for f in 0..8 {
            let file_mask = 0x0101010101010101u64 << f;
            let all_p = (w_pawns | b_pawns) & file_mask;
            if all_p == 0 {
                pb_glomeruli[f] = 1.0; // Completely open
            } else if (w_pawns & file_mask) == 0 || (b_pawns & file_mask) == 0 {
                pb_glomeruli[f] = 0.5; // Semi-open
            }
        }

        // PB Glomeruli 8..11: Central pawn tension (e4, d4, e5, d5)
        let center_e4 = 1u64 << 28;
        let center_d4 = 1u64 << 27;
        let center_e5 = 1u64 << 36;
        let center_d5 = 1u64 << 35;
        if (w_pawns & center_e4) != 0 && (b_pawns & center_e5) != 0 {
            pb_glomeruli[8] = 1.0; // Locked e4/e5
        }
        if (w_pawns & center_d4) != 0 && (b_pawns & center_d5) != 0 {
            pb_glomeruli[9] = 1.0; // Locked d4/d5
        }
        if (w_pawns & center_e4) != 0 && (b_pawns & center_d5) != 0 {
            pb_glomeruli[10] = 0.8;
        }
        if (w_pawns & center_d4) != 0 && (b_pawns & center_e5) != 0 {
            pb_glomeruli[11] = 0.8;
        }

        // PB Glomeruli 12..15: Flank exposure indicators
        let wk_file = board.king_square(Color::White).file() as usize;
        let bk_file = board.king_square(Color::Black).file() as usize;
        pb_glomeruli[12] = if wk_file >= 5 { 1.0 } else { 0.0 }; // White kingside
        pb_glomeruli[13] = if wk_file <= 2 { 1.0 } else { 0.0 }; // White queenside
        pb_glomeruli[14] = if bk_file >= 5 { 1.0 } else { 0.0 }; // Black kingside
        pb_glomeruli[15] = if bk_file <= 2 { 1.0 } else { 0.0 }; // Black queenside

        let skeleton = Self::classify_pawn_skeleton(board);

        RingNeurons {
            eb_wedges,
            pb_glomeruli,
            skeleton,
        }
    }

    /// Classifies the global pawn skeleton topology into episodic landmark memory.
    pub fn classify_pawn_skeleton(board: &Board) -> PawnSkeletonType {
        let w_pawns = board.pieces[0][PieceType::Pawn as usize];
        let b_pawns = board.pieces[1][PieceType::Pawn as usize];
        let total_pawns = (w_pawns | b_pawns).count_ones();

        if total_pawns <= 5 {
            return PawnSkeletonType::EndgamePassed;
        }

        let e4_sq = 1u64 << 28;
        let d4_sq = 1u64 << 27;
        let c4_sq = 1u64 << 26;
        let e5_sq = 1u64 << 36;
        let d5_sq = 1u64 << 35;
        let c5_sq = 1u64 << 34;
        let e6_sq = 1u64 << 44;
        let d6_sq = 1u64 << 43;

        // King's Indian: White has c4, d5, e4 wedge; Black has d6, e5
        if (w_pawns & c4_sq) != 0
            && (w_pawns & d5_sq) != 0
            && (w_pawns & e4_sq) != 0
            && (b_pawns & d6_sq) != 0
            && (b_pawns & e5_sq) != 0
        {
            return PawnSkeletonType::KingsIndian;
        }

        // Closed French/Caro: White e5, d4 against Black e6/d5 or c6/d5
        if (w_pawns & e5_sq) != 0 && (w_pawns & d4_sq) != 0 && (b_pawns & (e6_sq | d5_sq)) != 0 {
            return PawnSkeletonType::ClosedFrenchCaro;
        }

        // Sicilian Asymmetric Flank: Black c5 pawn against White d4/e4
        if (b_pawns & c5_sq) != 0 && (w_pawns & (e4_sq | d4_sq)) != 0 {
            return PawnSkeletonType::AsymmetricFlank;
        }

        // Open Center: d-file has no pawns, e4/e5 fluid or open
        let d_file_pawns = (w_pawns | b_pawns) & 0x0808080808080808u64;
        if d_file_pawns == 0 {
            return PawnSkeletonType::OpenCenter;
        }

        PawnSkeletonType::FluidDynamic
    }

    /// Evaluates the directional convergence of the Ellipsoid Body ring bump toward the enemy king.
    /// Returns a symmetric bonus in centipawns.
    pub fn evaluate_ring_convergence(&self, board: &Board, color: Color) -> i32 {
        let us = color;
        let them = color.opposite();

        let enemy_king_file = board.king_square(them).file() as usize;
        let own_king_file = board.king_square(us).file() as usize;

        let w_offset = if us == Color::White { 0 } else { 8 };
        let b_offset = if us == Color::White { 8 } else { 0 };

        let ring = self.compute_ring_state(board);

        // Friendly pressure on the 3 files surrounding enemy king
        let min_ef = enemy_king_file.saturating_sub(1);
        let max_ef = (enemy_king_file + 1).min(7);
        let mut us_attack_bump = 0.0f32;
        for f in min_ef..=max_ef {
            us_attack_bump += ring.eb_wedges[w_offset + f];
        }

        // Enemy pressure on the 3 files surrounding friendly king
        let min_of = own_king_file.saturating_sub(1);
        let max_of = (own_king_file + 1).min(7);
        let mut them_attack_bump = 0.0f32;
        for f in min_of..=max_of {
            them_attack_bump += ring.eb_wedges[b_offset + f];
        }

        let net_bump = us_attack_bump - them_attack_bump;
        // Scaled to gentle +-6 cp
        (net_bump * 1.5).clamp(-6.0, 6.0) as i32
    }

    /// Scores a candidate move based on Central Complex spatial guidance.
    pub fn score_move_guidance(&self, m: &Move, board: &Board) -> i32 {
        let ring = self.compute_ring_state(board);
        self.score_move_guidance_with_ring(m, board, &ring)
    }

    /// Scores a candidate move using a precomputed `RingNeurons` state.
    /// Reuses `ring.skeleton` and `ring.eb_wedges` without reclassifying the board.
    pub fn score_move_guidance_with_ring(&self, m: &Move, board: &Board, ring: &RingNeurons) -> i32 {
        let us = board.side_to_move;
        let them = us.opposite();
        let enemy_king_sq = board.king_square(them);

        let mut score = 0i32;

        // 0. Learned opening repertoire (O(1) lookup with precomputed skeleton)
        if !self.opening_memory.is_empty() {
            score += self
                .opening_memory
                .prior_bonus(board.zobrist_key, *m, ring.skeleton);
        }

        // 1. Heading vector toward enemy king
        let prev_dist = (m.from.file() as i32 - enemy_king_sq.file() as i32).abs()
            + (m.from.rank() as i32 - enemy_king_sq.rank() as i32).abs();
        let new_dist = (m.to.file() as i32 - enemy_king_sq.file() as i32).abs()
            + (m.to.rank() as i32 - enemy_king_sq.rank() as i32).abs();

        if new_dist < prev_dist {
            score += 25; // Move converges on enemy king
        }

        // 2. Direct attack on enemy king danger zone
        let king_ring = king_attacks(enemy_king_sq) | enemy_king_sq.bitboard();
        if (1u64 << m.to.0) & king_ring != 0 {
            score += 30; // Moving piece directly into enemy king perimeter
        }

        // 3. Tactical Defense Guard: Heavily penalize jumping pieces into enemy pawn attacks
        let enemy_pawns = board.pieces[them as usize][PieceType::Pawn as usize];
        let pawn_danger = match them {
            Color::White => {
                let left = (enemy_pawns & !0x0101010101010101) << 7;
                let right = (enemy_pawns & !0x8080808080808080) << 9;
                (left | right) & (1u64 << m.to.0) != 0
            }
            Color::Black => {
                let left = (enemy_pawns & !0x8080808080808080) >> 7;
                let right = (enemy_pawns & !0x0101010101010101) >> 9;
                (left | right) & (1u64 << m.to.0) != 0
            }
        };
        let is_non_pawn = board
            .piece_at(m.from)
            .map(|p| p.piece_type != PieceType::Pawn)
            .unwrap_or(false);
        if pawn_danger && is_non_pawn {
            score -= 250; // Strongly avoid blundering knight/bishop/rook/queen to a pawn
        }

        // 4. Center dominance bonus (e4, d4, e5, d5)
        let to_sq = m.to.0;
        if to_sq == 27 || to_sq == 28 || to_sq == 35 || to_sq == 36 {
            score += 50;
        } else if [18, 19, 20, 21, 26, 29, 34, 37, 42, 43, 44, 45].contains(&to_sq) {
            score += 25;
        }

        // 5. Ellipsoid Body Ring Attractor alignment bonus
        let to_file = m.to.file() as usize;
        let w_offset = if us == Color::White { 0 } else { 8 };
        let mut best_file = 0;
        let mut max_act = ring.eb_wedges[w_offset];
        for f in 1..8 {
            if ring.eb_wedges[w_offset + f] > max_act {
                max_act = ring.eb_wedges[w_offset + f];
                best_file = f;
            }
        }
        if to_file == best_file {
            score += 15; // Moving piece along the dominant active heading vector
        }

        score
    }
}

/// Raw spatial features of one position, before any role weight is applied.
///
/// Every field is already net of the opponent's ("our king pressure minus
/// theirs"), so the difference between two positions is what a move bought.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpatialFeatures {
    pub king_pressure: i32,
    pub mobility: i32,
    pub center: i32,
    pub safety: i32,
    /// Ring convergence bonus, which no role profile touches and which is
    /// therefore carried at a fixed weight of 1.0.
    pub ring: i32,
}

impl SpatialFeatures {
    /// `self - other`: what one move did to the spatial picture.
    pub fn delta_from(&self, root: &SpatialFeatures) -> SpatialFeatures {
        SpatialFeatures {
            king_pressure: self.king_pressure - root.king_pressure,
            mobility: self.mobility - root.mobility,
            center: self.center - root.center,
            safety: self.safety - root.safety,
            ring: self.ring - root.ring,
        }
    }

    /// The spatial score these features would get under `cc`, in centipawns and
    /// **unclamped**. The clamp in [`CentralComplex::evaluate`] exists to keep the
    /// material balance dominant at a leaf; a root-level role bias is a difference
    /// of two of these and does not need it.
    pub fn weighted(&self, cc: &CentralComplex) -> f32 {
        (self.king_pressure as f32 * cc.king_attack_weight * 2.5)
            + (self.mobility as f32 * cc.mobility_weight * 0.5)
            + (self.center as f32 * cc.center_weight * 1.0)
            + (self.safety as f32 * cc.safety_weight * 3.0)
            + (self.ring as f32)
    }
}
