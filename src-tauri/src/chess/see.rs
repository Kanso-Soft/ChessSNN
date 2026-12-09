use super::bitboard::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use super::board::Board;
use super::types::{Color, Move, PieceType, Square};

/// Every piece of either colour that attacks `sq` under the given occupancy.
///
/// Taking `occupied` as a parameter (rather than reading `board.occupancies[2]`)
/// is what makes x-ray discovery work during the SEE swap loop: once a front
/// attacker is lifted off the board, the slider behind it appears in the next
/// call.
pub fn attackers_to(board: &Board, sq: Square, occupied: u64) -> u64 {
    let w = Color::White as usize;
    let b = Color::Black as usize;

    let white_pawns = board.pieces[w][PieceType::Pawn as usize];
    let black_pawns = board.pieces[b][PieceType::Pawn as usize];
    let knights =
        board.pieces[w][PieceType::Knight as usize] | board.pieces[b][PieceType::Knight as usize];
    let kings =
        board.pieces[w][PieceType::King as usize] | board.pieces[b][PieceType::King as usize];
    let bishops_queens = board.pieces[w][PieceType::Bishop as usize]
        | board.pieces[b][PieceType::Bishop as usize]
        | board.pieces[w][PieceType::Queen as usize]
        | board.pieces[b][PieceType::Queen as usize];
    let rooks_queens = board.pieces[w][PieceType::Rook as usize]
        | board.pieces[b][PieceType::Rook as usize]
        | board.pieces[w][PieceType::Queen as usize]
        | board.pieces[b][PieceType::Queen as usize];

    // `pawn_attacks(sq, c)` = squares a pawn of colour `c` standing on `sq`
    // attacks, so the squares a White pawn attacks `sq` from are given by
    // `pawn_attacks(sq, Black)`.
    (pawn_attacks(sq, Color::Black) & white_pawns)
        | (pawn_attacks(sq, Color::White) & black_pawns)
        | (knight_attacks(sq) & knights)
        | (king_attacks(sq) & kings)
        | (bishop_attacks(sq, occupied) & bishops_queens)
        | (rook_attacks(sq, occupied) & rooks_queens)
}

/// Least valuable piece of `side` among `attackers`. Returns its single-bit
/// bitboard and piece type.
#[inline]
fn least_valuable_attacker(
    board: &Board,
    attackers: u64,
    side: Color,
) -> Option<(u64, PieceType)> {
    let idx = side as usize;
    for pt in [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ] {
        let subset = attackers & board.pieces[idx][pt as usize];
        if subset != 0 {
            return Some((subset & subset.wrapping_neg(), pt));
        }
    }
    None
}

/// Static Exchange Evaluation of a capture, in centipawns, from the perspective
/// of the side to move.
///
/// Returns `>= 0` when the move sequence on `mv.to` does not lose material.
/// Safe quiet moves score `0`. Suicidal / hanging quiet moves return a negative
/// score reflecting the material lost in the exchange.
///
/// This is a *static* estimate: it resolves the exchange on a single square and
/// deliberately ignores pins, discovered attacks and promotions during the
/// sequence. That is the standard trade-off, and it is sufficient for the use it
/// has here — deciding whether a move is exempt from the soft blunder penalty.
pub fn see(board: &Board, mv: Move) -> i32 {
    let to = mv.to;

    let attacker_pt = match board.piece_at(mv.from) {
        Some(p) => p.piece_type,
        None => return 0,
    };

    let (captured_value, is_quiet) = if mv.is_en_passant {
        (PieceType::Pawn.value(), false)
    } else {
        match board.piece_at(to) {
            Some(p) => (p.piece_type.value(), false),
            None => (0, true),
        }
    };

    let mut gain = [0i32; 32];
    let mut depth = 0usize;
    gain[0] = captured_value;

    let mut occupied = board.occupancies[2] & !mv.from.bitboard();
    if is_quiet {
        occupied |= to.bitboard();
    } else if mv.is_en_passant {
        // Remove the pawn captured en passant, which does not sit on `to`.
        let captured_sq = match board.side_to_move {
            Color::White => Square(to.0 - 8),
            Color::Black => Square(to.0 + 8),
        };
        occupied &= !captured_sq.bitboard();
    }

    let mut current_pt = attacker_pt;
    let mut side = board.side_to_move.opposite();
    let mut attackers = attackers_to(board, to, occupied) & occupied;

    loop {
        depth += 1;
        if depth >= 32 {
            break;
        }

        // Value if the exchange stops right here.
        gain[depth] = current_pt.value() - gain[depth - 1];

        let (lva_bb, lva_pt) = match least_valuable_attacker(board, attackers, side) {
            Some(v) => v,
            None => break,
        };

        occupied &= !lva_bb;
        // Recompute to pick up any slider x-rayed behind the piece just removed.
        attackers = attackers_to(board, to, occupied) & occupied;

        current_pt = lva_pt;
        side = side.opposite();
    }

    // Negamax the gain stack backwards: each side may decline to recapture.
    while depth > 1 {
        depth -= 1;
        gain[depth - 1] = -std::cmp::max(-gain[depth - 1], gain[depth]);
    }

    gain[0]
}

/// Whether `mv` gives check to the opponent. Used by the root safety filter's
/// exemption list; a sacrifice with check is the signature of a forced line and
/// must never be pruned on a depth-0 material estimate.
pub fn gives_check(board: &Board, mv: Move) -> bool {
    let mut next = board.clone();
    if !next.make_move(mv) {
        return false;
    }
    // `make_move` flips the side to move, so the side now to move is the one
    // that would be in check.
    next.in_check(next.side_to_move)
}
