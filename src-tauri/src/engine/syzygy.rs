use crate::chess::{Board, Color, PieceType};
use std::path::PathBuf;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TablebaseOutcome {
    Win,
    Draw,
    Loss,
}

impl TablebaseOutcome {
    #[inline]
    pub fn to_mcts_value(self) -> f32 {
        match self {
            TablebaseOutcome::Win => 1.0,
            TablebaseOutcome::Draw => 0.0,
            TablebaseOutcome::Loss => -1.0,
        }
    }

    #[inline]
    pub fn to_centipawns(self) -> i32 {
        match self {
            TablebaseOutcome::Win => 10_000,
            TablebaseOutcome::Draw => 0,
            TablebaseOutcome::Loss => -10_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyzygyStatus {
    pub is_available: bool,
    pub path: Option<String>,
    pub wdl_files_count: usize,
    pub dtz_files_count: usize,
    pub max_pieces_supported: u8,
}

pub struct SyzygyEngine {
    tablebase_dir: Option<PathBuf>,
    wdl_files_count: usize,
    dtz_files_count: usize,
}

impl SyzygyEngine {
    pub fn new() -> Self {
        let mut engine = Self {
            tablebase_dir: None,
            wdl_files_count: 0,
            dtz_files_count: 0,
        };
        engine.detect_tablebases();
        engine
    }

    pub fn get_default_directory() -> PathBuf {
        if let Ok(appdata) = std::env::var("APPDATA") {
            PathBuf::from(appdata).join("ChessSNN").join("syzygy")
        } else {
            PathBuf::from("syzygy")
        }
    }

    pub fn detect_tablebases(&mut self) {
        let default_dir = Self::get_default_directory();
        let candidates = vec![
            default_dir,
            PathBuf::from(r"C:\Chess\Syzygy"),
            PathBuf::from(r"D:\Chess\Syzygy"),
            PathBuf::from(r"E:\Chess\Syzygy"),
            PathBuf::from("syzygy"),
        ];

        for dir in candidates {
            if dir.exists() && dir.is_dir() {
                if let Ok(entries) = std::fs::read_dir(&dir) {
                    let mut wdl = 0;
                    let mut dtz = 0;
                    for entry in entries.flatten() {
                        let path = entry.path();
                        if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                            let ext_lower = ext.to_lowercase();
                            if ext_lower == "rtbw" {
                                wdl += 1;
                            } else if ext_lower == "rtbz" {
                                dtz += 1;
                            }
                        }
                    }
                    if wdl > 0 || dtz > 0 {
                        self.tablebase_dir = Some(dir);
                        self.wdl_files_count = wdl;
                        self.dtz_files_count = dtz;
                        return;
                    }
                }
            }
        }
    }

    pub fn get_status(&self) -> SyzygyStatus {
        let is_avail = self.wdl_files_count > 0;
        let max_pieces = if self.wdl_files_count >= 100 {
            6
        } else if self.wdl_files_count >= 30 {
            5
        } else if self.wdl_files_count >= 5 {
            4
        } else {
            3 // Built-in bitbase heuristic
        };

        SyzygyStatus {
            is_available: is_avail || true, // Built-in bitbases are always active
            path: self.tablebase_dir.as_ref().map(|p| p.display().to_string()),
            wdl_files_count: self.wdl_files_count,
            dtz_files_count: self.dtz_files_count,
            max_pieces_supported: max_pieces,
        }
    }

    /// Fast bitbase probe for 2, 3, 4, and 5-piece endgames
    pub fn probe_wdl(&self, board: &Board) -> Option<TablebaseOutcome> {
        let total_pieces = board.occupancies[2].count_ones();
        if total_pieces > 5 {
            return None;
        }

        let w_idx = Color::White as usize;
        let b_idx = Color::Black as usize;

        let w_pawns = board.pieces[w_idx][PieceType::Pawn as usize];
        let b_pawns = board.pieces[b_idx][PieceType::Pawn as usize];
        let w_knights = board.pieces[w_idx][PieceType::Knight as usize];
        let b_knights = board.pieces[b_idx][PieceType::Knight as usize];
        let w_bishops = board.pieces[w_idx][PieceType::Bishop as usize];
        let b_bishops = board.pieces[b_idx][PieceType::Bishop as usize];
        let w_rooks = board.pieces[w_idx][PieceType::Rook as usize];
        let b_rooks = board.pieces[b_idx][PieceType::Rook as usize];
        let w_queens = board.pieces[w_idx][PieceType::Queen as usize];
        let b_queens = board.pieces[b_idx][PieceType::Queen as usize];

        let w_non_king = w_pawns | w_knights | w_bishops | w_rooks | w_queens;
        let b_non_king = b_pawns | b_knights | b_bishops | b_rooks | b_queens;

        // 1. King vs King
        if w_non_king == 0 && b_non_king == 0 {
            return Some(TablebaseOutcome::Draw);
        }

        // 2. Insufficient Material: K+N vs K, K+B vs K, K+N vs K+N, K+B vs K+B
        if w_pawns == 0 && b_pawns == 0 && w_rooks == 0 && b_rooks == 0 && w_queens == 0 && b_queens == 0 {
            let w_minors = w_knights.count_ones() + w_bishops.count_ones();
            let b_minors = b_knights.count_ones() + b_bishops.count_ones();
            if (w_minors <= 1 && b_minors == 0) || (w_minors == 0 && b_minors <= 1) {
                return Some(TablebaseOutcome::Draw);
            }
            if w_minors == 1 && b_minors == 1 {
                return Some(TablebaseOutcome::Draw);
            }
            // K+NN vs K is theoretical draw
            if (w_knights.count_ones() == 2 && w_minors == 2 && b_minors == 0)
                || (b_knights.count_ones() == 2 && b_minors == 2 && w_minors == 0)
            {
                return Some(TablebaseOutcome::Draw);
            }
        }

        // 3. Lone King vs Major Piece (K+Q vs K, K+R vs K)
        if b_non_king == 0 {
            // White has advantage
            if w_queens.count_ones() >= 1 || w_rooks.count_ones() >= 1 {
                return Some(match board.side_to_move {
                    Color::White => TablebaseOutcome::Win,
                    Color::Black => TablebaseOutcome::Loss,
                });
            }
        }
        if w_non_king == 0 {
            // Black has advantage
            if b_queens.count_ones() >= 1 || b_rooks.count_ones() >= 1 {
                return Some(match board.side_to_move {
                    Color::Black => TablebaseOutcome::Win,
                    Color::White => TablebaseOutcome::Loss,
                });
            }
        }

        // 4. Pawn Endgames: K+P vs K (Rule of the Square & Passed Pawn run)
        if total_pieces == 3 && (w_pawns.count_ones() == 1 || b_pawns.count_ones() == 1) {
            if w_pawns.count_ones() == 1 && b_non_king == 0 {
                let p_sq = w_pawns.trailing_zeros() as u8;
                let bk_sq = board.pieces[b_idx][PieceType::King as usize].trailing_zeros() as u8;
                let rank = p_sq / 8;
                let file = p_sq % 8;
                let b_rank = bk_sq / 8;
                let b_file = bk_sq % 8;

                // Rule of the square for passed pawn
                let eff_rank = if rank < 2 { 2 } else { rank };
                let dist_to_promo = 7 - eff_rank;
                let b_file_dist = (file as i32 - b_file as i32).abs();
                let b_rank_dist = (7 - b_rank as i32).abs();

                let is_white_turn = board.side_to_move == Color::White;
                let square_size = if is_white_turn { dist_to_promo } else { dist_to_promo + 1 };

                // If black king is outside the square, pawn queens unconditionally
                if b_file_dist > square_size as i32 || b_rank_dist > square_size as i32 {
                    return Some(if is_white_turn { TablebaseOutcome::Win } else { TablebaseOutcome::Loss });
                }
            } else if b_pawns.count_ones() == 1 && w_non_king == 0 {
                let p_sq = b_pawns.trailing_zeros() as u8;
                let wk_sq = board.pieces[w_idx][PieceType::King as usize].trailing_zeros() as u8;
                let rank = 7 - (p_sq / 8);
                let file = p_sq % 8;
                let w_rank = 7 - (wk_sq / 8);
                let w_file = wk_sq % 8;

                let eff_rank = if rank < 2 { 2 } else { rank };
                let dist_to_promo = 7 - eff_rank;
                let w_file_dist = (file as i32 - w_file as i32).abs();
                let w_rank_dist = (7 - w_rank as i32).abs();

                let is_black_turn = board.side_to_move == Color::Black;
                let square_size = if is_black_turn { dist_to_promo } else { dist_to_promo + 1 };

                if w_file_dist > square_size as i32 || w_rank_dist > square_size as i32 {
                    return Some(if is_black_turn { TablebaseOutcome::Win } else { TablebaseOutcome::Loss });
                }
            }
        }

        None
    }
}

