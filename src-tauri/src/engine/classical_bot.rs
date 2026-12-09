use crate::chess::{generate_legal_moves, Board, Color, Move, PieceType};
use std::collections::HashMap;
use std::time::Instant;

pub const INFINITY: i32 = 1_000_000;
pub const MATE_VALUE: i32 = 100_000;

// PeSTO Piece-Square Tables (White perspective, 0..63 where 0=a1, 7=h1, 56=a8, 63=h8)
const MG_PAWN_TABLE: [i32; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
     98, 134,  61,  95,  68, 126,  34, -11,
     -6,   7,  26,  31,  65,  56,  25, -20,
    -14,  13,   6,  21,  23,  12,  17, -23,
    -27,  -2,  -5,  12,  17,   6,  10, -25,
    -26,  -4,  -4, -10,   3,   3,  33, -12,
    -35,  -1, -20, -23, -15,  24,  38, -22,
      0,   0,   0,   0,   0,   0,   0,   0,
];

const MG_KNIGHT_TABLE: [i32; 64] = [
    -167, -89, -34, -49,  61, -97, -15, -107,
     -73, -41,  72,  36,  23,  62,   7,  -17,
     -47,  60,  37,  65,  84, 129,  73,   44,
      -9,  17,  19,  53,  37,  69,  18,   22,
     -13,   4,  16,  13,  28,  19,  21,   -8,
     -23,  -9,  12,  10,  19,  17,  25,  -16,
     -29, -53, -12,  -3,  -1,  18, -14,  -19,
    -105, -21, -58, -33, -17, -28, -19,  -23,
];

const MG_BISHOP_TABLE: [i32; 64] = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
];

const MG_ROOK_TABLE: [i32; 64] = [
     32,  42,  32,  51,  63,   9,  31,  43,
     27,  32,  58,  62,  80,  67,  26,  44,
     -5,  19,  26,  36,  17,  45,  61,  16,
    -24, -11,   7,  26,  24,  35,  -8, -20,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -19, -13,   1,  17,  16,   7, -37, -26,
];

const MG_QUEEN_TABLE: [i32; 64] = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
];

const MG_KING_TABLE: [i32; 64] = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
];

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct TTEntry {
    depth: u8,
    score: i32,
    best_move: Option<Move>,
}

/// Handcrafted classical Minimax/Alpha-Beta chess engine
/// Uses PeSTO Piece-Square Tables (PST) and material heuristics (1800 Elo baseline).
pub struct ClassicalBot {
    tt: HashMap<u64, TTEntry>,
    nodes: u64,
    start_time: Instant,
    time_limit_ms: u64,
    stop_search: bool,
}

pub type StockfishBot = ClassicalBot; // Backward compatibility alias

impl ClassicalBot {
    pub fn new() -> Self {
        Self {
            tt: HashMap::with_capacity(32768),
            nodes: 0,
            start_time: Instant::now(),
            time_limit_ms: 1000,
            stop_search: false,
        }
    }

    /// Pure classical evaluation from White's perspective (centipawns)
    pub fn evaluate_classical(board: &Board) -> i32 {
        let mut score = 0i32;
        let piece_values = [100, 320, 330, 500, 950, 20000];

        for c_idx in 0..2 {
            let sign = if c_idx == 0 { 1 } else { -1 };
            let is_black = c_idx == 1;

            for pt_idx in 0..6 {
                let mut bb = board.pieces[c_idx][pt_idx];
                let base_val = piece_values[pt_idx];

                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    let table_sq = if is_black {
                        let rank = 7 - (sq / 8);
                        let file = sq % 8;
                        rank * 8 + file
                    } else {
                        sq
                    };

                    let pst_val = match pt_idx {
                        0 => MG_PAWN_TABLE[table_sq],
                        1 => MG_KNIGHT_TABLE[table_sq],
                        2 => MG_BISHOP_TABLE[table_sq],
                        3 => MG_ROOK_TABLE[table_sq],
                        4 => MG_QUEEN_TABLE[table_sq],
                        5 => MG_KING_TABLE[table_sq],
                        _ => 0,
                    };

                    score += sign * (base_val + pst_val);
                    bb &= bb - 1;
                }
            }

            // Bishop pair bonus (+35 cp)
            if board.pieces[c_idx][PieceType::Bishop as usize].count_ones() >= 2 {
                score += sign * 35;
            }

            // Open file rook bonus (+25 cp)
            let mut rooks = board.pieces[c_idx][PieceType::Rook as usize];
            while rooks != 0 {
                let sq = rooks.trailing_zeros() as usize;
                let file = sq % 8;
                let file_mask = 0x0101010101010101u64 << file;
                let friendly_pawns = board.pieces[c_idx][PieceType::Pawn as usize] & file_mask;
                let enemy_pawns = board.pieces[1 - c_idx][PieceType::Pawn as usize] & file_mask;
                if friendly_pawns == 0 {
                    if enemy_pawns == 0 {
                        score += sign * 25;
                    } else {
                        score += sign * 15;
                    }
                }
                rooks &= rooks - 1;
            }
        }

        match board.side_to_move {
            Color::White => score,
            Color::Black => -score,
        }
    }

    /// Search the best move using classical Minimax / Alpha-Beta
    pub fn search_best_move(
        &mut self,
        board: &mut Board,
        max_depth: u8,
        time_limit_ms: u64,
    ) -> Option<(Move, i32)> {
        self.nodes = 0;
        self.start_time = Instant::now();
        self.time_limit_ms = time_limit_ms;
        self.stop_search = false;

        let mut legal_moves = generate_legal_moves(board);
        if legal_moves.is_empty() {
            return None;
        }
        if legal_moves.len() == 1 {
            return Some((legal_moves[0], 0));
        }

        let mut best_move = legal_moves[0];
        let mut best_score = -INFINITY;

        for depth in 1..=max_depth {
            let mut alpha = -INFINITY;
            let beta = INFINITY;

            self.order_moves(&mut legal_moves, board);

            let mut current_best_move = legal_moves[0];
            let mut current_best_score = -INFINITY;

            for &m in &legal_moves {
                if !board.make_move(m) {
                    continue;
                }

                let score = -self.negamax(board, depth - 1, -beta, -alpha);
                board.unmake_move(m);

                if self.stop_search {
                    break;
                }

                if score > current_best_score {
                    current_best_score = score;
                    current_best_move = m;
                }
                if score > alpha {
                    alpha = score;
                }
            }

            if !self.stop_search {
                best_move = current_best_move;
                best_score = current_best_score;
            } else {
                break;
            }
        }

        Some((best_move, best_score))
    }

    fn order_moves(&self, moves: &mut [Move], board: &Board) {
        moves.sort_by_cached_key(|m| {
            let mut priority = 0i32;

            if let Some(entry) = self.tt.get(&board.zobrist_key) {
                if entry.best_move == Some(*m) {
                    priority += 100_000;
                }
            }

            if let Some(victim) = board.piece_at(m.to) {
                let attacker = board
                    .piece_at(m.from)
                    .map(|p| p.piece_type)
                    .unwrap_or(PieceType::Pawn);
                priority += 10_000 + victim.piece_type.value() * 10 - attacker.value();
            }

            if let Some(promo) = m.promotion {
                priority += 8_000 + promo.value();
            }

            if m.is_castling {
                priority += 500;
            }

            -priority
        });
    }

    fn negamax(&mut self, board: &mut Board, depth: u8, mut alpha: i32, beta: i32) -> i32 {
        self.nodes += 1;

        if (self.nodes & 1023) == 0 {
            if self.start_time.elapsed().as_millis() as u64 >= self.time_limit_ms {
                self.stop_search = true;
                return alpha;
            }
        }

        if board.is_repetition() || board.halfmove_clock >= 100 {
            return 0;
        }

        if depth == 0 {
            return self.quiescence(board, alpha, beta);
        }

        let mut legal_moves = generate_legal_moves(board);
        if legal_moves.is_empty() {
            if board.in_check(board.side_to_move) {
                return -MATE_VALUE + depth as i32;
            } else {
                return 0;
            }
        }

        self.order_moves(&mut legal_moves, board);

        let mut best_score = -INFINITY;
        let mut best_move = None;

        for &m in &legal_moves {
            if !board.make_move(m) {
                continue;
            }

            let score = -self.negamax(board, depth - 1, -beta, -alpha);
            board.unmake_move(m);

            if self.stop_search {
                return alpha;
            }

            if score > best_score {
                best_score = score;
                best_move = Some(m);
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                break;
            }
        }

        self.tt.insert(
            board.zobrist_key,
            TTEntry {
                depth,
                score: best_score,
                best_move,
            },
        );

        best_score
    }

    fn quiescence(&mut self, board: &mut Board, mut alpha: i32, beta: i32) -> i32 {
        self.nodes += 1;

        let stand_pat = Self::evaluate_classical(board);
        if stand_pat >= beta {
            return beta;
        }
        if stand_pat > alpha {
            alpha = stand_pat;
        }

        let legal_moves = generate_legal_moves(board);
        let mut captures = Vec::new();
        for m in legal_moves {
            if board.piece_at(m.to).is_some() || m.is_en_passant || m.promotion.is_some() {
                captures.push(m);
            }
        }

        self.order_moves(&mut captures, board);

        for &m in &captures {
            if !board.make_move(m) {
                continue;
            }

            let score = -self.quiescence(board, -beta, -alpha);
            board.unmake_move(m);

            if score >= beta {
                return beta;
            }
            if score > alpha {
                alpha = score;
            }
        }

        alpha
    }
}
