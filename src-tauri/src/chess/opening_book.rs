use super::movegen::generate_legal_moves;
use super::types::Move;
use super::Board;
use rand::Rng;
use std::collections::HashMap;
use std::sync::LazyLock;

/// Grandmaster Opening Book containing core classical and modern openings
/// (Sicilian, Ruy Lopez, Italian, Queen's Gambit, King's Indian, Nimzo-Indian,
/// French, Caro-Kann, English, Reti).
/// Returns a weighted choice within the first 8-10 plies in 0.00 ms.
pub struct OpeningBook;

type BookEntry = &'static [(&'static str, u32)];

static BOOK_TABLE: LazyLock<HashMap<&'static str, BookEntry>> = LazyLock::new(|| {
    let mut m = HashMap::new();

    // 1. Initial Position
    m.insert(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
        &[
            ("e2e4", 45), // King's Pawn
            ("d2d4", 40), // Queen's Pawn
            ("c2c4", 10), // English Opening
            ("g1f3", 5),  // Reti Opening
        ][..],
    );

    // ----------------------------------------------------
    // 2. Responses to 1. e4
    // ----------------------------------------------------
    m.insert(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3",
        &[
            ("c7c5", 45), // Sicilian Defense
            ("e7e5", 35), // Open Game (1... e5)
            ("e7e6", 10), // French Defense
            ("c7c6", 10), // Caro-Kann Defense
        ][..],
    );

    // 2.1 Sicilian Defense (1. e4 c5)
    m.insert(
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6",
        &[
            ("g1f3", 80), // Open Sicilian
            ("c2c3", 10), // Alapin
            ("b1c3", 10), // Closed Sicilian
        ][..],
    );
    m.insert(
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -",
        &[
            ("d7d6", 50), // Najdorf / Dragon prep
            ("b8c6", 30), // Classical / Sveshnikov
            ("e7e6", 20), // Kan / Taimanov / Scheveningen
        ][..],
    );
    // Open Sicilian 2... d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 (Najdorf)
    m.insert(
        "rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -",
        &[("d2d4", 95), ("f1b5", 5)][..],
    );
    m.insert(
        "rnbqkbnr/pp2pppp/3p4/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq -",
        &[("f3d4", 100)][..],
    );
    m.insert(
        "rnbqkbnr/pp2pppp/3p4/8/3NP3/8/PPP2PPP/RNBQKB1R b KQkq -",
        &[("g8f6", 95), ("e7e5", 5)][..],
    );
    m.insert(
        "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq -",
        &[
            ("a7a6", 60), // Najdorf
            ("g7g6", 25), // Dragon
            ("e7e6", 15), // Scheveningen
        ][..],
    );

    // 2.2 Open Game (1. e4 e5)
    m.insert(
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6",
        &[
            ("g1f3", 90), // King's Knight
            ("f1c4", 5),  // Bishop's Opening
            ("b1c3", 5),  // Vienna Game
        ][..],
    );
    m.insert(
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -",
        &[
            ("b8c6", 85), // Main line
            ("g8f6", 15), // Petrov's Defense
        ][..],
    );
    // 1. e4 e5 2. Nf3 Nc6 -> 3. Bb5 (Ruy Lopez) / 3. Bc4 (Italian) / 3. d4 (Scotch)
    m.insert(
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -",
        &[
            ("f1b5", 55), // Ruy Lopez (Spanish)
            ("f1c4", 35), // Italian Game
            ("d2d4", 10), // Scotch Game
        ][..],
    );
    // Italian Game: 3. Bc4 Bc5 / 3... Nf6
    m.insert(
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq -",
        &[
            ("f8c5", 60), // Giuoco Piano
            ("g8f6", 40), // Two Knights Defense
        ][..],
    );
    // Ruy Lopez: 3. Bb5 a6 4. Ba4 Nf6 5. O-O
    m.insert(
        "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq -",
        &[
            ("a7a6", 75), // Morphy Defense
            ("g8f6", 25), // Berlin Defense
        ][..],
    );
    m.insert(
        "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq -",
        &[("b5a4", 95), ("b5c6", 5)][..],
    );
    m.insert(
        "r1bqkbnr/1ppp1ppp/p1n5/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R b KQkq -",
        &[("g8f6", 95)][..],
    );
    m.insert(
        "r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQ1RK1 b kq -",
        &[
            ("f8e7", 80), // Closed Ruy Lopez
            ("b7b5", 20), // Arkhangelsk / Open
        ][..],
    );

    // 2.3 French Defense (1. e4 e6 2. d4 d5)
    m.insert(
        "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
        &[("d2d4", 95)][..],
    );
    m.insert(
        "rnbqkbnr/pppp1ppp/4p3/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq d3",
        &[("d7d5", 95)][..],
    );
    m.insert(
        "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq d6",
        &[
            ("b1c3", 55), // Paulsen / Winawer
            ("b1d2", 30), // Tarrasch
            ("e4e5", 15), // Advance
        ][..],
    );

    // 2.4 Caro-Kann Defense (1. e4 c6 2. d4 d5)
    m.insert(
        "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
        &[("d2d4", 95)][..],
    );
    m.insert(
        "rnbqkbnr/pp1ppppp/2p5/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq d3",
        &[("d7d5", 95)][..],
    );
    m.insert(
        "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq d6",
        &[
            ("b1c3", 55), // Classical / Modern
            ("e4e5", 35), // Advance Variation
            ("e4d5", 10), // Exchange Variation
        ][..],
    );

    // 2.5 Nimzowitsch Defense (1. e4 Nc6)
    m.insert(
        "r1bqkbnr/pppppppp/2n5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
        &[("d2d4", 80), ("g1f3", 20)][..],
    );
    m.insert(
        "r1bqkbnr/pppppppp/2n5/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq d3",
        &[("d7d5", 85), ("e7e5", 15)][..],
    );
    m.insert(
        "r1bqkbnr/ppp1pppp/2n5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq -",
        &[("b1c3", 70), ("e4e5", 20), ("e4d5", 10)][..],
    );

    // ----------------------------------------------------
    // 3. Responses to 1. d4
    // ----------------------------------------------------
    m.insert(
        "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3",
        &[
            ("g8f6", 50), // Indian Defenses
            ("d7d5", 40), // Queen's Pawn / QGD
            ("e7e6", 10), // Horwitz / French transpositions
        ][..],
    );

    // 3.1 Queen's Gambit (1. d4 d5 2. c4)
    m.insert(
        "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq d6",
        &[
            ("c2c4", 85), // Queen's Gambit
            ("g1f3", 15), // London System / Colle
        ][..],
    );
    m.insert(
        "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3",
        &[
            ("e7e6", 50), // Queen's Gambit Declined
            ("c7c6", 35), // Slav Defense
            ("d5c4", 15), // Queen's Gambit Accepted
        ][..],
    );
    // QGD: 1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Nf3 Be7
    m.insert(
        "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq -",
        &[("b1c3", 80), ("g1f3", 20)][..],
    );
    m.insert(
        "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq -",
        &[("g8f6", 85), ("c7c6", 15)][..],
    );

    // 3.2 Indian Defenses (1. d4 Nf6 2. c4)
    m.insert(
        "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq -",
        &[
            ("c2c4", 80), // Main lines
            ("g1f3", 15), // London / Torre
            ("c1g5", 5),  // Trompowsky
        ][..],
    );
    m.insert(
        "rnbqkb1r/pppppppp/5n2/8/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3",
        &[
            ("e7e6", 45), // Nimzo / Queen's Indian / Bogo
            ("g7g6", 40), // King's Indian / Grunfeld
            ("c7c5", 15), // Benoni / Benko
        ][..],
    );
    // 1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 (Nimzo-Indian)
    m.insert(
        "rnbqkb1r/pppp1ppp/4pn2/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq -",
        &[("b1c3", 60), ("g1f3", 40)][..],
    );
    m.insert(
        "rnbqkb1r/pppp1ppp/4pn2/8/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq -",
        &[
            ("f8b4", 75), // Nimzo-Indian
            ("d7d5", 25), // QGD transposition
        ][..],
    );
    // 1. d4 Nf6 2. c4 g6 3. Nc3 Bg7 4. e4 d6 (King's Indian)
    m.insert(
        "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq -",
        &[("b1c3", 85), ("g1f3", 15)][..],
    );
    m.insert(
        "rnbqkb1r/pppppp1p/5np1/8/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq -",
        &[
            ("f8g7", 70), // King's Indian
            ("d7d5", 30), // Grunfeld Defense
        ][..],
    );
    m.insert(
        "rnbqkb1r/ppppppbp/5np1/8/2PPP3/2N5/PP3PPP/R1BQKBNR b KQkq e3",
        &[("d7d6", 95)][..],
    );

    // 3.3 Queen's Knight Defense to 1. d4 (1. d4 Nc6)
    m.insert(
        "r1bqkbnr/pppppppp/2n5/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq -",
        &[("g1f3", 60), ("c2c4", 40)][..],
    );

    // ----------------------------------------------------
    // 4. English Opening (1. c4)
    // ----------------------------------------------------
    m.insert(
        "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq c3",
        &[
            ("e7e5", 40), // Reversed Sicilian
            ("g8f6", 35), // Anglo-Indian
            ("c7c5", 20), // Symmetrical English
            ("e7e6", 5),
        ][..],
    );

    // ----------------------------------------------------
    // 5. Reti Opening (1. Nf3)
    // ----------------------------------------------------
    m.insert(
        "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq -",
        &[
            ("d7d5", 50),
            ("g8f6", 40),
            ("c7c5", 10),
        ][..],
    );

    // ----------------------------------------------------
    // 6. Van 't Kruijs / Dunst / Sleipnir (1. Nc3)
    // ----------------------------------------------------
    m.insert(
        "rnbqkbnr/pppppppp/8/8/8/2N5/PPPPPPPP/R1BQKBNR b KQkq -",
        &[
            ("d7d5", 50),
            ("e7e5", 35),
            ("g8f6", 15),
        ][..],
    );
    // 1. Nc3 e5 2. Nf3
    m.insert(
        "rnbqkbnr/pppp1ppp/8/4p3/8/2N2N2/PPPPPPPP/R1BQKB1R b KQkq -",
        &[
            ("b8c6", 80),
            ("d7d6", 20),
        ][..],
    );
    // 1. Nc3 e5 2. e4
    m.insert(
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq e3",
        &[
            ("g8f6", 50),
            ("b8c6", 50),
        ][..],
    );
    // 1. Nc3 d5 2. d4
    m.insert(
        "rnbqkbnr/ppp1pppp/8/3p4/3P4/2N5/PPP1PPPP/R1BQKBNR b KQkq -",
        &[
            ("g8f6", 60),
            ("c7c6", 40),
        ][..],
    );
    // 1. Nc3 d5 2. Nf3
    m.insert(
        "rnbqkbnr/ppp1pppp/8/3p4/8/2N2N2/PPPPPPPP/R1BQKB1R b KQkq -",
        &[
            ("g8f6", 80),
            ("c7c6", 20),
        ][..],
    );
    // 1. Nc3 d5 2. e4
    m.insert(
        "rnbqkbnr/ppp1pppp/8/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq e3",
        &[
            ("d5e4", 50),
            ("d5d4", 50),
        ][..],
    );

    // 2.2 Nimzowitsch Defense to 1. e4 (1. e4 Nc6)
    m.insert(
        "r1bqkbnr/pppppppp/2n5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
        &[
            ("d2d4", 80),
            ("g1f3", 20),
        ][..],
    );
    // 1. Nc3 d5 2. Nf3 Nf6 3. e3
    m.insert(
        "rnbqkb1r/ppp1pppp/5n2/3p4/8/2N1PN2/PPPP1PPP/R1BQKB1R b KQkq -",
        &[("c7c5", 50), ("e7e6", 50)][..],
    );
    // 1. Nc3 d5 2. Nf3 Nf6 3. e3 e6 4. d4 (or 4. Bd3)
    m.insert(
        "rnbqkb1r/ppp2ppp/4pn2/3p4/3P4/2N1PN2/PPP2PPP/R1BQKB1R b KQkq d3",
        &[("c7c5", 80), ("f8e7", 20)][..],
    );
    m.insert(
        "rnbqkb1r/ppp2ppp/4pn2/3p4/8/2NBPN2/PPPP1PPP/R1BQK2R b KQkq -",
        &[("c7c5", 70), ("f8e7", 30)][..],
    );
    // 1. Nc3 e5 2. Nf3 Nc6 3. e3
    m.insert(
        "r1bqkbnr/pppp1ppp/2n5/4p3/8/2N1PN2/PPPP1PPP/R1BQKB1R b KQkq -",
        &[("g8f6", 80), ("d7d6", 20)][..],
    );
    // 1. d4 Nc6 2. Nf3 d5
    m.insert(
        "r1bqkbnr/ppp1pppp/2n5/3p4/3P4/5N2/PPP1PPPP/RNBQKB1R w KQkq -",
        &[("c2c4", 80), ("e2e3", 20)][..],
    );
    // 1. d4 Nc6 2. c4 e5
    m.insert(
        "r1bqkbnr/pppp1ppp/2n5/4p3/2PP4/8/PP2PPPP/RNBQKBNR w KQkq e6",
        &[("d4d5", 90), ("d4e5", 10)][..],
    );
    // 1. Nc3 d5 2. Nf3 c6 3. e3
    m.insert(
        "rnbqkbnr/pp2pppp/2p5/3p4/8/2N1PN2/PPPP1PPP/R1BQKB1R b KQkq -",
        &[("g8f6", 80), ("c8g4", 20)][..],
    );
    // 1. d4 Nc6 2. Nf3 Nf6
    m.insert(
        "r1bqkb1r/pppppppp/2n2n2/8/3P4/5N2/PPP1PPPP/RNBQKB1R w KQkq -",
        &[("c2c4", 80), ("e2e3", 20)][..],
    );
    // 1. d4 Nc6 2. Nf3 Nf6 3. c4
    m.insert(
        "r1bqkb1r/pppppppp/2n2n2/8/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq c3",
        &[("e7e6", 60), ("d7d5", 40)][..],
    );
    // 1. d4 Nc6 2. Nf3 Nf6 3. c4 e6
    m.insert(
        "r1bqkb1r/pppp1ppp/2n1pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq -",
        &[("b1c3", 80), ("g2g3", 20)][..],
    );

    m
});

impl OpeningBook {
    /// Probe the grandmaster opening book for the current board position.
    /// Returns Some(Move) if the position is in the book and the move is legal.
    pub fn probe(board: &mut Board) -> Option<Move> {
        // Grandmaster opening book applies strictly up to move 8 (16 plies)
        if board.fullmove_number > 8 {
            return None;
        }

        let key = Self::extract_position_key(board);
        let entries = BOOK_TABLE.get(key.as_str())?;

        let total_weight: u32 = entries.iter().map(|(_, w)| *w).sum();
        if total_weight == 0 {
            return None;
        }

        let mut rng = rand::thread_rng();
        let mut pick = rng.gen_range(0..total_weight);

        let mut chosen_uci = entries[0].0;
        for &(uci, weight) in *entries {
            if pick < weight {
                chosen_uci = uci;
                break;
            }
            pick -= weight;
        }

        // Validate that chosen UCI move is strictly legal in the current position
        let legal_moves = generate_legal_moves(board);
        legal_moves.into_iter().find(|m| m.to_uci() == chosen_uci)
    }

    /// Extract position key matching FEN without halfmove and fullmove counters
    /// Format: "<piece placement> <side> <castling> <en_passant>"
    fn extract_position_key(board: &Board) -> String {
        let full_fen = board.to_fen();
        let parts: Vec<&str> = full_fen.split_whitespace().collect();
        if parts.len() >= 4 {
            format!("{} {} {} {}", parts[0], parts[1], parts[2], parts[3])
        } else {
            full_fen
        }
    }
}
