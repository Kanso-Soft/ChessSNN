use super::bitboard::*;
use super::types::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UndoState {
    pub captured: Option<PieceType>,
    pub castling: CastlingRights,
    pub en_passant: Option<Square>,
    pub halfmove_clock: u32,
    pub zobrist_key: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Board {
    // [Color][PieceType]
    pub pieces: [[u64; 6]; 2],
    // [White, Black, Both]
    pub occupancies: [u64; 3],
    pub side_to_move: Color,
    pub castling: CastlingRights,
    pub en_passant: Option<Square>,
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
    pub zobrist_key: u64,
    #[serde(skip)]
    pub history: Vec<UndoState>,
    #[serde(skip)]
    pub position_history: Vec<u64>,
    #[serde(skip)]
    pub move_history: Vec<Move>,
}

impl Default for Board {
    fn default() -> Self {
        Self::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .unwrap_or_else(|_| panic!("Default FEN must be valid"))
    }
}

impl Board {
    pub fn empty() -> Self {
        Self {
            pieces: [[0; 6]; 2],
            occupancies: [0; 3],
            side_to_move: Color::White,
            castling: CastlingRights {
                white_kingside: false,
                white_queenside: false,
                black_kingside: false,
                black_queenside: false,
            },
            en_passant: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            zobrist_key: 0,
            history: Vec::with_capacity(256),
            position_history: Vec::with_capacity(256),
            move_history: Vec::with_capacity(256),
        }
    }

    pub fn update_occupancies(&mut self) {
        self.occupancies[0] = self.pieces[0][0]
            | self.pieces[0][1]
            | self.pieces[0][2]
            | self.pieces[0][3]
            | self.pieces[0][4]
            | self.pieces[0][5];
        self.occupancies[1] = self.pieces[1][0]
            | self.pieces[1][1]
            | self.pieces[1][2]
            | self.pieces[1][3]
            | self.pieces[1][4]
            | self.pieces[1][5];
        self.occupancies[2] = self.occupancies[0] | self.occupancies[1];
    }

    #[inline(always)]
    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        let mask = sq.bitboard();
        if self.occupancies[2] & mask == 0 {
            return None;
        }
        for color_idx in 0..2 {
            if self.occupancies[color_idx] & mask != 0 {
                let color = if color_idx == 0 { Color::White } else { Color::Black };
                for (pt_idx, pt) in PieceType::ALL.iter().enumerate() {
                    if self.pieces[color_idx][pt_idx] & mask != 0 {
                        return Some(Piece {
                            piece_type: *pt,
                            color,
                        });
                    }
                }
            }
        }
        None
    }

    #[inline(always)]
    pub fn king_square(&self, color: Color) -> Square {
        let king_bb = self.pieces[color as usize][PieceType::King as usize];
        if king_bb == 0 {
            Square(0) // Fallback if no king on board
        } else {
            Square(king_bb.trailing_zeros() as u8)
        }
    }

    pub fn is_square_attacked(&self, sq: Square, by_color: Color) -> bool {
        let by_idx = by_color as usize;
        let occupied = self.occupancies[2];

        // Pawn attacks
        let pawn_mask = pawn_attacks(sq, by_color.opposite());
        if pawn_mask & self.pieces[by_idx][PieceType::Pawn as usize] != 0 {
            return true;
        }

        // Knight attacks
        let knight_mask = knight_attacks(sq);
        if knight_mask & self.pieces[by_idx][PieceType::Knight as usize] != 0 {
            return true;
        }

        // King attacks
        let king_mask = king_attacks(sq);
        if king_mask & self.pieces[by_idx][PieceType::King as usize] != 0 {
            return true;
        }

        // Bishop/Queen diagonal attacks
        let diag_mask = bishop_attacks(sq, occupied);
        let bishops_queens = self.pieces[by_idx][PieceType::Bishop as usize]
            | self.pieces[by_idx][PieceType::Queen as usize];
        if diag_mask & bishops_queens != 0 {
            return true;
        }

        // Rook/Queen orthogonal attacks
        let ortho_mask = rook_attacks(sq, occupied);
        let rooks_queens = self.pieces[by_idx][PieceType::Rook as usize]
            | self.pieces[by_idx][PieceType::Queen as usize];
        if ortho_mask & rooks_queens != 0 {
            return true;
        }

        false
    }

    #[inline(always)]
    pub fn in_check(&self, color: Color) -> bool {
        let k_sq = self.king_square(color);
        self.is_square_attacked(k_sq, color.opposite())
    }

    pub fn make_move(&mut self, mv: Move) -> bool {
        let us = self.side_to_move;
        let us_idx = us as usize;
        let them = us.opposite();
        let them_idx = them as usize;

        let from_bb = mv.from.bitboard();
        let to_bb = mv.to.bitboard();

        let moving_piece = match self.piece_at(mv.from) {
            Some(p) if p.color == us => p.piece_type,
            _ => return false,
        };

        // Determine capture
        let mut captured = None;
        if mv.is_en_passant {
            let cap_sq = match us {
                Color::White => Square(mv.to.0 - 8),
                Color::Black => Square(mv.to.0 + 8),
            };
            self.pieces[them_idx][PieceType::Pawn as usize] ^= cap_sq.bitboard();
            captured = Some(PieceType::Pawn);
        } else if self.occupancies[them_idx] & to_bb != 0 {
            for pt_idx in 0..6 {
                if self.pieces[them_idx][pt_idx] & to_bb != 0 {
                    self.pieces[them_idx][pt_idx] ^= to_bb;
                    captured = Some(PieceType::ALL[pt_idx]);
                    break;
                }
            }
        }

        // Save undo state
        self.history.push(UndoState {
            captured,
            castling: self.castling,
            en_passant: self.en_passant,
            halfmove_clock: self.halfmove_clock,
            zobrist_key: self.zobrist_key,
        });

        // Move the piece
        self.pieces[us_idx][moving_piece as usize] ^= from_bb;
        let placed_piece = mv.promotion.unwrap_or(moving_piece);
        self.pieces[us_idx][placed_piece as usize] |= to_bb;

        // Castling rook move
        if mv.is_castling {
            match (us, mv.to.0) {
                (Color::White, 6) => {
                    // White O-O: h1 -> f1
                    self.pieces[0][PieceType::Rook as usize] ^= Square(7).bitboard() | Square(5).bitboard();
                }
                (Color::White, 2) => {
                    // White O-O-O: a1 -> d1
                    self.pieces[0][PieceType::Rook as usize] ^= Square(0).bitboard() | Square(3).bitboard();
                }
                (Color::Black, 62) => {
                    // Black O-O: h8 -> f8
                    self.pieces[1][PieceType::Rook as usize] ^= Square(63).bitboard() | Square(61).bitboard();
                }
                (Color::Black, 58) => {
                    // Black O-O-O: a8 -> d8
                    self.pieces[1][PieceType::Rook as usize] ^= Square(56).bitboard() | Square(59).bitboard();
                }
                _ => {}
            }
        }

        // Update castling rights
        if moving_piece == PieceType::King {
            match us {
                Color::White => {
                    self.castling.white_kingside = false;
                    self.castling.white_queenside = false;
                }
                Color::Black => {
                    self.castling.black_kingside = false;
                    self.castling.black_queenside = false;
                }
            }
        } else if moving_piece == PieceType::Rook {
            match (us, mv.from.0) {
                (Color::White, 0) => self.castling.white_queenside = false,
                (Color::White, 7) => self.castling.white_kingside = false,
                (Color::Black, 56) => self.castling.black_queenside = false,
                (Color::Black, 63) => self.castling.black_kingside = false,
                _ => {}
            }
        }
        if captured == Some(PieceType::Rook) {
            match (them, mv.to.0) {
                (Color::White, 0) => self.castling.white_queenside = false,
                (Color::White, 7) => self.castling.white_kingside = false,
                (Color::Black, 56) => self.castling.black_queenside = false,
                (Color::Black, 63) => self.castling.black_kingside = false,
                _ => {}
            }
        }

        // En passant square
        if moving_piece == PieceType::Pawn && (mv.from.0 as i32 - mv.to.0 as i32).abs() == 16 {
            self.en_passant = Some(match us {
                Color::White => Square(mv.from.0 + 8),
                Color::Black => Square(mv.from.0 - 8),
            });
        } else {
            self.en_passant = None;
        }

        // Halfmove clock
        if moving_piece == PieceType::Pawn || captured.is_some() {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }

        if us == Color::Black {
            self.fullmove_number += 1;
        }

        self.side_to_move = them;
        self.update_occupancies();

        // Check legality (king cannot be in check)
        if self.in_check(us) {
            self.unmake_move_internal(mv, false);
            return false;
        }

        self.recalculate_zobrist();
        self.position_history.push(self.zobrist_key);
        self.move_history.push(mv);
        true
    }

    pub fn undo(&mut self) -> Option<Move> {
        let mv = *self.move_history.last()?;
        self.unmake_move(mv);
        Some(mv)
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let c = color as usize;
        (self.pieces[c][PieceType::Knight as usize]
            | self.pieces[c][PieceType::Bishop as usize]
            | self.pieces[c][PieceType::Rook as usize]
            | self.pieces[c][PieceType::Queen as usize])
            != 0
    }

    pub fn make_null_move(&mut self) {
        let prev_ep = self.en_passant;
        self.history.push(UndoState {
            captured: None,
            castling: self.castling,
            en_passant: self.en_passant,
            halfmove_clock: self.halfmove_clock,
            zobrist_key: self.zobrist_key,
        });

        self.en_passant = None;
        self.side_to_move = self.side_to_move.opposite();
        self.halfmove_clock += 1;

        let mut key = self.zobrist_key ^ ZOBRIST_SIDE;
        if let Some(ep) = prev_ep {
            key ^= ZOBRIST_EP[ep.file() as usize];
        }
        self.zobrist_key = key;
        self.position_history.push(self.zobrist_key);
    }

    pub fn unmake_null_move(&mut self) {
        let undo = match self.history.pop() {
            Some(u) => u,
            None => return,
        };
        self.position_history.pop();
        self.castling = undo.castling;
        self.en_passant = undo.en_passant;
        self.halfmove_clock = undo.halfmove_clock;
        self.zobrist_key = undo.zobrist_key;
        self.side_to_move = self.side_to_move.opposite();
    }

    pub fn unmake_move(&mut self, mv: Move) {
        self.unmake_move_internal(mv, true);
    }

    fn unmake_move_internal(&mut self, mv: Move, pop_history: bool) {
        let undo = match self.history.pop() {
            Some(u) => u,
            None => return,
        };
        if pop_history {
            self.position_history.pop();
            self.move_history.pop();
        }

        let them = self.side_to_move;
        let us = them.opposite();
        let us_idx = us as usize;
        let them_idx = them as usize;

        let from_bb = mv.from.bitboard();
        let to_bb = mv.to.bitboard();

        let placed_piece = mv.promotion.unwrap_or_else(|| {
            self.piece_at(mv.to).map(|p| p.piece_type).unwrap_or(PieceType::Pawn)
        });

        // Remove piece from target
        self.pieces[us_idx][placed_piece as usize] ^= to_bb;
        // Restore moving piece to source
        let moving_piece = if mv.promotion.is_some() {
            PieceType::Pawn
        } else {
            placed_piece
        };
        self.pieces[us_idx][moving_piece as usize] |= from_bb;

        // Restore captured piece
        if let Some(cap) = undo.captured {
            if mv.is_en_passant {
                let cap_sq = match us {
                    Color::White => Square(mv.to.0 - 8),
                    Color::Black => Square(mv.to.0 + 8),
                };
                self.pieces[them_idx][PieceType::Pawn as usize] |= cap_sq.bitboard();
            } else {
                self.pieces[them_idx][cap as usize] |= to_bb;
            }
        }

        // Restore castling rook
        if mv.is_castling {
            match (us, mv.to.0) {
                (Color::White, 6) => {
                    self.pieces[0][PieceType::Rook as usize] ^= Square(7).bitboard() | Square(5).bitboard();
                }
                (Color::White, 2) => {
                    self.pieces[0][PieceType::Rook as usize] ^= Square(0).bitboard() | Square(3).bitboard();
                }
                (Color::Black, 62) => {
                    self.pieces[1][PieceType::Rook as usize] ^= Square(63).bitboard() | Square(61).bitboard();
                }
                (Color::Black, 58) => {
                    self.pieces[1][PieceType::Rook as usize] ^= Square(56).bitboard() | Square(59).bitboard();
                }
                _ => {}
            }
        }

        self.castling = undo.castling;
        self.en_passant = undo.en_passant;
        self.halfmove_clock = undo.halfmove_clock;
        self.zobrist_key = undo.zobrist_key;

        if us == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_sub(1);
        }

        self.side_to_move = us;
        self.update_occupancies();
    }

    pub fn is_repetition(&self) -> bool {
        let current_key = self.zobrist_key;
        let mut count = 0;
        for &k in self.position_history.iter().rev() {
            if k == current_key {
                count += 1;
                if count >= 3 {
                    return true;
                }
            }
        }
        false
    }

    /// 2-fold repetition check for use inside search tree.
    /// Returns true if the current position has been seen at least once before
    /// in the game history or the current search branch.
    #[inline(always)]
    pub fn is_repetition_2fold(&self) -> bool {
        let current_key = self.zobrist_key;
        let mut count = 0;
        for &k in self.position_history.iter().rev() {
            if k == current_key {
                count += 1;
                if count >= 2 {
                    return true;
                }
            }
        }
        false
    }

    pub fn recalculate_zobrist(&mut self) {
        // Fast Zobrist hash calculation
        let mut key: u64 = 0;
        for c in 0..2 {
            for pt in 0..6 {
                let mut bb = self.pieces[c][pt];
                while bb != 0 {
                    let sq = bb.trailing_zeros();
                    key ^= zobrist_piece(c, pt, sq as usize);
                    bb &= bb - 1;
                }
            }
        }
        if self.side_to_move == Color::Black {
            key ^= ZOBRIST_SIDE;
        }
        if self.castling.white_kingside { key ^= ZOBRIST_CASTLE[0]; }
        if self.castling.white_queenside { key ^= ZOBRIST_CASTLE[1]; }
        if self.castling.black_kingside { key ^= ZOBRIST_CASTLE[2]; }
        if self.castling.black_queenside { key ^= ZOBRIST_CASTLE[3]; }
        if let Some(ep) = self.en_passant {
            key ^= ZOBRIST_EP[ep.file() as usize];
        }
        self.zobrist_key = key;
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.is_empty() {
            return Err(crate::i18n::tr(
                "Empty FEN string",
                "Пустая строка FEN",
                "Порожній рядок FEN",
            )
            .to_string());
        }

        let mut board = Board::empty();
        let rows: Vec<&str> = parts[0].split('/').collect();
        if rows.len() != 8 {
            return Err(crate::i18n::tr(
                "Invalid number of FEN rows",
                "Неверное количество строк в FEN",
                "Неправильна кількість рядків у FEN",
            )
            .to_string());
        }

        for (row_idx, row_str) in rows.iter().enumerate() {
            let rank = 7 - row_idx as u8;
            let mut file = 0u8;
            for ch in row_str.chars() {
                if let Some(digit) = ch.to_digit(10) {
                    file += digit as u8;
                } else {
                    if file >= 8 {
                        return Err(crate::i18n::tr(
                            "Invalid FEN file index",
                            "Неверный индекс вертикали в FEN",
                            "Неправильний індекс вертикалі у FEN",
                        )
                        .to_string());
                    }
                    let sq = Square::from_coords(file, rank);
                    let (color, piece_type) = match ch {
                        'P' => (Color::White, PieceType::Pawn),
                        'N' => (Color::White, PieceType::Knight),
                        'B' => (Color::White, PieceType::Bishop),
                        'R' => (Color::White, PieceType::Rook),
                        'Q' => (Color::White, PieceType::Queen),
                        'K' => (Color::White, PieceType::King),
                        'p' => (Color::Black, PieceType::Pawn),
                        'n' => (Color::Black, PieceType::Knight),
                        'b' => (Color::Black, PieceType::Bishop),
                        'r' => (Color::Black, PieceType::Rook),
                        'q' => (Color::Black, PieceType::Queen),
                        'k' => (Color::Black, PieceType::King),
                        _ => {
                            return Err(match crate::i18n::current_lang() {
                                crate::i18n::AppLang::En => format!("Unknown FEN character: {ch}"),
                                crate::i18n::AppLang::Ru => format!("Неизвестный символ в FEN: {ch}"),
                                crate::i18n::AppLang::Uk => format!("Невідомий символ у FEN: {ch}"),
                            });
                        }
                    };
                    board.pieces[color as usize][piece_type as usize] |= sq.bitboard();
                    file += 1;
                }
            }
        }

        // Side to move
        if parts.len() > 1 {
            board.side_to_move = match parts[1] {
                "w" => Color::White,
                "b" => Color::Black,
                _ => {
                    return Err(crate::i18n::tr(
                        "Invalid side to move in FEN",
                        "Некорректная очередь хода в FEN",
                        "Некоректна черга ходу в FEN",
                    )
                    .to_string());
                }
            };
        }

        // Castling
        if parts.len() > 2 {
            board.castling.white_kingside = parts[2].contains('K');
            board.castling.white_queenside = parts[2].contains('Q');
            board.castling.black_kingside = parts[2].contains('k');
            board.castling.black_queenside = parts[2].contains('q');
        }

        // En passant
        if parts.len() > 3 && parts[3] != "-" {
            board.en_passant = Square::from_algebraic(parts[3]);
        }

        // Halfmove clock
        if parts.len() > 4 {
            board.halfmove_clock = parts[4].parse().unwrap_or(0);
        }

        // Fullmove number
        if parts.len() > 5 {
            board.fullmove_number = parts[5].parse().unwrap_or(1);
        }

        board.update_occupancies();
        board.recalculate_zobrist();
        board.position_history.push(board.zobrist_key);

        Ok(board)
    }

    pub fn to_fen(&self) -> String {
        let mut res = String::with_capacity(64);
        for rank in (0..8).rev() {
            let mut empty_count = 0;
            for file in 0..8 {
                let sq = Square::from_coords(file, rank);
                if let Some(piece) = self.piece_at(sq) {
                    if empty_count > 0 {
                        res.push_str(&empty_count.to_string());
                        empty_count = 0;
                    }
                    let ch = match (piece.color, piece.piece_type) {
                        (Color::White, PieceType::Pawn) => 'P',
                        (Color::White, PieceType::Knight) => 'N',
                        (Color::White, PieceType::Bishop) => 'B',
                        (Color::White, PieceType::Rook) => 'R',
                        (Color::White, PieceType::Queen) => 'Q',
                        (Color::White, PieceType::King) => 'K',
                        (Color::Black, PieceType::Pawn) => 'p',
                        (Color::Black, PieceType::Knight) => 'n',
                        (Color::Black, PieceType::Bishop) => 'b',
                        (Color::Black, PieceType::Rook) => 'r',
                        (Color::Black, PieceType::Queen) => 'q',
                        (Color::Black, PieceType::King) => 'k',
                    };
                    res.push(ch);
                } else {
                    empty_count += 1;
                }
            }
            if empty_count > 0 {
                res.push_str(&empty_count.to_string());
            }
            if rank > 0 {
                res.push('/');
            }
        }

        // Side
        res.push(' ');
        res.push(match self.side_to_move {
            Color::White => 'w',
            Color::Black => 'b',
        });

        // Castling
        res.push(' ');
        let mut castling_str = String::new();
        if self.castling.white_kingside { castling_str.push('K'); }
        if self.castling.white_queenside { castling_str.push('Q'); }
        if self.castling.black_kingside { castling_str.push('k'); }
        if self.castling.black_queenside { castling_str.push('q'); }
        if castling_str.is_empty() {
            res.push('-');
        } else {
            res.push_str(&castling_str);
        }

        // En passant
        res.push(' ');
        if let Some(ep) = self.en_passant {
            res.push_str(&ep.to_algebraic());
        } else {
            res.push('-');
        }

        // Clocks
        res.push_str(&format!(" {} {}", self.halfmove_clock, self.fullmove_number));
        res
    }
}

// Zobrist pseudo-random constants
const ZOBRIST_SIDE: u64 = 0x180E_D2C3_A9B4_E5F6;
const ZOBRIST_CASTLE: [u64; 4] = [
    0x2D4F_5A6B_7C8E_9F01,
    0x3E5A_6B7C_8D9E_0F12,
    0x4F6B_7C8D_9E0F_1A23,
    0x5A7C_8D9E_0F1A_2B34,
];
const ZOBRIST_EP: [u64; 8] = [
    0x6B8D_9E0F_1A2B_3C45, 0x7C9E_0F1A_2B3C_4D56, 0x8D0F_1A2B_3C4D_5E67, 0x9E1A_2B3C_4D5E_6F78,
    0x0F2B_3C4D_5E6F_7A89, 0x1A3C_4D5E_6F7A_8B90, 0x2B4D_5E6F_7A8B_9C01, 0x3C5E_6F7A_8B9C_0D12,
];

#[inline(always)]
fn zobrist_piece(color: usize, pt: usize, sq: usize) -> u64 {
    // Deterministic pseudo-random number generator for piece-square hash
    let idx = (color * 6 + pt) * 64 + sq;
    let mut x = (idx as u64).wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}
