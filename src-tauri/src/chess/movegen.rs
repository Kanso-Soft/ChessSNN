use super::bitboard::*;
use super::board::Board;
use super::types::*;

pub struct MoveList {
    pub moves: [Move; 256],
    pub count: usize,
}

impl MoveList {
    pub fn new() -> Self {
        Self {
            moves: [Move::new(Square(0), Square(0)); 256],
            count: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        if self.count < 256 {
            self.moves[self.count] = mv;
            self.count += 1;
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.count]
    }
}

pub fn generate_pseudo_legal_moves(board: &Board, moves: &mut MoveList) {
    let us = board.side_to_move;
    let us_idx = us as usize;
    let them_idx = us.opposite() as usize;

    let our_pieces = board.occupancies[us_idx];
    let their_pieces = board.occupancies[them_idx];
    let all_occupied = board.occupancies[2];
    let empty_squares = !all_occupied;

    // --- 1. PAWN MOVES ---
    let pawns = board.pieces[us_idx][PieceType::Pawn as usize];
    match us {
        Color::White => {
            // Single push
            let single_push = (pawns << 8) & empty_squares;
            let mut bb = single_push & !RANK_8;
            while bb != 0 {
                let to_sq = Square(bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 - 8);
                moves.push(Move::new(from_sq, to_sq));
                bb &= bb - 1;
            }

            // Promotions on single push
            let mut promo_bb = single_push & RANK_8;
            while promo_bb != 0 {
                let to_sq = Square(promo_bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 - 8);
                for promo in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight] {
                    let mut m = Move::new(from_sq, to_sq);
                    m.promotion = Some(promo);
                    moves.push(m);
                }
                promo_bb &= promo_bb - 1;
            }

            // Double push
            let double_push = ((single_push & RANK_3) << 8) & empty_squares;
            let mut bb = double_push;
            while bb != 0 {
                let to_sq = Square(bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 - 16);
                moves.push(Move::new(from_sq, to_sq));
                bb &= bb - 1;
            }

            // Captures West (North-West +7)
            let cap_west = ((pawns & !FILE_A) << 7) & their_pieces;
            let mut bb = cap_west & !RANK_8;
            while bb != 0 {
                let to_sq = Square(bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 - 7);
                moves.push(Move::new(from_sq, to_sq));
                bb &= bb - 1;
            }
            let mut promo_bb = cap_west & RANK_8;
            while promo_bb != 0 {
                let to_sq = Square(promo_bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 - 7);
                for promo in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight] {
                    let mut m = Move::new(from_sq, to_sq);
                    m.promotion = Some(promo);
                    moves.push(m);
                }
                promo_bb &= promo_bb - 1;
            }

            // Captures East (North-East +9)
            let cap_east = ((pawns & !FILE_H) << 9) & their_pieces;
            let mut bb = cap_east & !RANK_8;
            while bb != 0 {
                let to_sq = Square(bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 - 9);
                moves.push(Move::new(from_sq, to_sq));
                bb &= bb - 1;
            }
            let mut promo_bb = cap_east & RANK_8;
            while promo_bb != 0 {
                let to_sq = Square(promo_bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 - 9);
                for promo in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight] {
                    let mut m = Move::new(from_sq, to_sq);
                    m.promotion = Some(promo);
                    moves.push(m);
                }
                promo_bb &= promo_bb - 1;
            }

            // En Passant
            if let Some(ep_sq) = board.en_passant {
                let ep_attackers = pawn_attacks(ep_sq, Color::Black) & pawns;
                let mut bb = ep_attackers;
                while bb != 0 {
                    let from_sq = Square(bb.trailing_zeros() as u8);
                    let mut m = Move::new(from_sq, ep_sq);
                    m.is_en_passant = true;
                    moves.push(m);
                    bb &= bb - 1;
                }
            }
        }
        Color::Black => {
            // Single push
            let single_push = (pawns >> 8) & empty_squares;
            let mut bb = single_push & !RANK_1;
            while bb != 0 {
                let to_sq = Square(bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 + 8);
                moves.push(Move::new(from_sq, to_sq));
                bb &= bb - 1;
            }

            // Promotions on single push
            let mut promo_bb = single_push & RANK_1;
            while promo_bb != 0 {
                let to_sq = Square(promo_bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 + 8);
                for promo in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight] {
                    let mut m = Move::new(from_sq, to_sq);
                    m.promotion = Some(promo);
                    moves.push(m);
                }
                promo_bb &= promo_bb - 1;
            }

            // Double push
            let double_push = ((single_push & RANK_6) >> 8) & empty_squares;
            let mut bb = double_push;
            while bb != 0 {
                let to_sq = Square(bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 + 16);
                moves.push(Move::new(from_sq, to_sq));
                bb &= bb - 1;
            }

            // Captures West (South-West -9)
            let cap_west = ((pawns & !FILE_A) >> 9) & their_pieces;
            let mut bb = cap_west & !RANK_1;
            while bb != 0 {
                let to_sq = Square(bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 + 9);
                moves.push(Move::new(from_sq, to_sq));
                bb &= bb - 1;
            }
            let mut promo_bb = cap_west & RANK_1;
            while promo_bb != 0 {
                let to_sq = Square(promo_bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 + 9);
                for promo in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight] {
                    let mut m = Move::new(from_sq, to_sq);
                    m.promotion = Some(promo);
                    moves.push(m);
                }
                promo_bb &= promo_bb - 1;
            }

            // Captures East (South-East -7)
            let cap_east = ((pawns & !FILE_H) >> 7) & their_pieces;
            let mut bb = cap_east & !RANK_1;
            while bb != 0 {
                let to_sq = Square(bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 + 7);
                moves.push(Move::new(from_sq, to_sq));
                bb &= bb - 1;
            }
            let mut promo_bb = cap_east & RANK_1;
            while promo_bb != 0 {
                let to_sq = Square(promo_bb.trailing_zeros() as u8);
                let from_sq = Square(to_sq.0 + 7);
                for promo in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight] {
                    let mut m = Move::new(from_sq, to_sq);
                    m.promotion = Some(promo);
                    moves.push(m);
                }
                promo_bb &= promo_bb - 1;
            }

            // En Passant
            if let Some(ep_sq) = board.en_passant {
                let ep_attackers = pawn_attacks(ep_sq, Color::White) & pawns;
                let mut bb = ep_attackers;
                while bb != 0 {
                    let from_sq = Square(bb.trailing_zeros() as u8);
                    let mut m = Move::new(from_sq, ep_sq);
                    m.is_en_passant = true;
                    moves.push(m);
                    bb &= bb - 1;
                }
            }
        }
    }

    // --- 2. KNIGHT MOVES ---
    let mut knights = board.pieces[us_idx][PieceType::Knight as usize];
    while knights != 0 {
        let from_sq = Square(knights.trailing_zeros() as u8);
        let mut attacks = knight_attacks(from_sq) & !our_pieces;
        while attacks != 0 {
            let to_sq = Square(attacks.trailing_zeros() as u8);
            moves.push(Move::new(from_sq, to_sq));
            attacks &= attacks - 1;
        }
        knights &= knights - 1;
    }

    // --- 3. BISHOP MOVES ---
    let mut bishops = board.pieces[us_idx][PieceType::Bishop as usize];
    while bishops != 0 {
        let from_sq = Square(bishops.trailing_zeros() as u8);
        let mut attacks = bishop_attacks(from_sq, all_occupied) & !our_pieces;
        while attacks != 0 {
            let to_sq = Square(attacks.trailing_zeros() as u8);
            moves.push(Move::new(from_sq, to_sq));
            attacks &= attacks - 1;
        }
        bishops &= bishops - 1;
    }

    // --- 4. ROOK MOVES ---
    let mut rooks = board.pieces[us_idx][PieceType::Rook as usize];
    while rooks != 0 {
        let from_sq = Square(rooks.trailing_zeros() as u8);
        let mut attacks = rook_attacks(from_sq, all_occupied) & !our_pieces;
        while attacks != 0 {
            let to_sq = Square(attacks.trailing_zeros() as u8);
            moves.push(Move::new(from_sq, to_sq));
            attacks &= attacks - 1;
        }
        rooks &= rooks - 1;
    }

    // --- 5. QUEEN MOVES ---
    let mut queens = board.pieces[us_idx][PieceType::Queen as usize];
    while queens != 0 {
        let from_sq = Square(queens.trailing_zeros() as u8);
        let mut attacks = queen_attacks(from_sq, all_occupied) & !our_pieces;
        while attacks != 0 {
            let to_sq = Square(attacks.trailing_zeros() as u8);
            moves.push(Move::new(from_sq, to_sq));
            attacks &= attacks - 1;
        }
        queens &= queens - 1;
    }

    // --- 6. KING MOVES & CASTLING ---
    let king_sq = board.king_square(us);
    let mut k_attacks = king_attacks(king_sq) & !our_pieces;
    while k_attacks != 0 {
        let to_sq = Square(k_attacks.trailing_zeros() as u8);
        moves.push(Move::new(king_sq, to_sq));
        k_attacks &= k_attacks - 1;
    }

    // Castling moves (if not in check)
    let them = us.opposite();
    if !board.in_check(us) {
        match us {
            Color::White => {
                // White Kingside (e1->g1: squares f1(5), g1(6) must be empty and not attacked)
                if board.castling.white_kingside
                    && (all_occupied & (Square(5).bitboard() | Square(6).bitboard()) == 0)
                    && !board.is_square_attacked(Square(5), them)
                    && !board.is_square_attacked(Square(6), them)
                {
                    let mut m = Move::new(Square(4), Square(6));
                    m.is_castling = true;
                    moves.push(m);
                }
                // White Queenside (e1->c1: squares d1(3), c1(2), b1(1) empty, d1 & c1 not attacked)
                if board.castling.white_queenside
                    && (all_occupied & (Square(1).bitboard() | Square(2).bitboard() | Square(3).bitboard()) == 0)
                    && !board.is_square_attacked(Square(3), them)
                    && !board.is_square_attacked(Square(2), them)
                {
                    let mut m = Move::new(Square(4), Square(2));
                    m.is_castling = true;
                    moves.push(m);
                }
            }
            Color::Black => {
                // Black Kingside (e8->g8: squares f8(61), g8(62) empty & safe)
                if board.castling.black_kingside
                    && (all_occupied & (Square(61).bitboard() | Square(62).bitboard()) == 0)
                    && !board.is_square_attacked(Square(61), them)
                    && !board.is_square_attacked(Square(62), them)
                {
                    let mut m = Move::new(Square(60), Square(62));
                    m.is_castling = true;
                    moves.push(m);
                }
                // Black Queenside (e8->c8: squares d8(59), c8(58), b8(57) empty, d8 & c8 safe)
                if board.castling.black_queenside
                    && (all_occupied & (Square(57).bitboard() | Square(58).bitboard() | Square(59).bitboard()) == 0)
                    && !board.is_square_attacked(Square(59), them)
                    && !board.is_square_attacked(Square(58), them)
                {
                    let mut m = Move::new(Square(60), Square(58));
                    m.is_castling = true;
                    moves.push(m);
                }
            }
        }
    }
}

pub fn generate_legal_moves(board: &mut Board) -> Vec<Move> {
    let mut list = MoveList::new();
    generate_pseudo_legal_moves(board, &mut list);
    let mut legal_moves = Vec::with_capacity(list.count);

    for &m in list.as_slice() {
        if board.make_move(m) {
            board.unmake_move(m);
            legal_moves.push(m);
        }
    }

    legal_moves
}

pub fn generate_legal_captures(board: &mut Board) -> Vec<Move> {
    let mut list = MoveList::new();
    generate_pseudo_legal_moves(board, &mut list);
    let mut legal_captures = Vec::with_capacity(list.count.min(16));

    for &m in list.as_slice() {
        if board.piece_at(m.to).is_some() || m.is_en_passant || m.promotion.is_some() {
            if board.make_move(m) {
                board.unmake_move(m);
                legal_captures.push(m);
            }
        }
    }

    legal_captures
}

const RANK_3: u64 = 0x0000000000FF0000;
const RANK_6: u64 = 0x0000FF0000000000;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_legal_captures_matches_filtered_legal_moves() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ];

        for fen in &fens {
            let mut board = Board::from_fen(fen).unwrap();
            let all_legal = generate_legal_moves(&mut board);
            let expected_captures: Vec<Move> = all_legal
                .into_iter()
                .filter(|m| board.piece_at(m.to).is_some() || m.is_en_passant || m.promotion.is_some())
                .collect();

            let actual_captures = generate_legal_captures(&mut board);

            assert_eq!(
                actual_captures.len(),
                expected_captures.len(),
                "Capture count mismatch for FEN: {fen}"
            );
            for m in &expected_captures {
                assert!(
                    actual_captures.contains(m),
                    "Capture move {:?} missing in actual captures for FEN: {fen}",
                    m.to_uci()
                );
            }
        }
    }
}


