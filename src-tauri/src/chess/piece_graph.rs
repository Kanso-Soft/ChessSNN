use super::bitboard::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use super::board::Board;
use super::see::attackers_to;
use super::types::{Color, PieceType, Square};
use serde::{Deserialize, Serialize};

/// Kind of relation between two pieces on the board.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    /// Source attacks an enemy piece on the target square.
    Attacks,
    /// Source defends a friendly piece on the target square.
    Defends,
    /// Source would attack the target if a single blocker moved away.
    XRay,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PieceEdge {
    pub from: u8,
    pub to: u8,
    pub relation: Relation,
    /// Value of the piece on `to`, in centipawns.
    pub target_value: i32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PieceNode {
    pub square: u8,
    pub piece: PieceType,
    pub color: Color,
    /// Out-degree: how many relations this piece originates.
    pub out_degree: u16,
    /// In-degree: how many relations point at it.
    pub in_degree: u16,
    /// Attackers minus defenders on this square.
    pub pressure: i16,
    /// Total value this piece is responsible for defending.
    pub defensive_load: i32,
    /// Graph influence, used to pick the god piece.
    pub influence: f32,
}

/// Directed interaction graph of one position.
///
/// Small by construction — at most 32 pieces — so this is built per position
/// without any of the machinery the connectome graph needs.
///
/// # Where the metrics go
///
/// **Not** into the receptor layer. All 1024 receptors are assigned, and
/// changing that map would alter every claw's meaning and invalidate every
/// trained brain on disk. The metrics are consumed through the Central Complex
/// guidance path instead, which is already bounded at +-45 cp so a graph
/// heuristic can reorder candidate moves but never outvote material.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PieceGraph {
    pub nodes: Vec<PieceNode>,
    pub edges: Vec<PieceEdge>,
    /// Square of the piece with the greatest graph influence, if any.
    pub god_piece: Option<u8>,
    pub god_piece_color: Option<Color>,
    /// How disconnected the defensive chain around each king is, in `[0, 1]`.
    /// Index by `Color as usize`. Higher means more isolated.
    pub flank_isolation: [f32; 2],
    /// Pieces defending more material than they can afford to lose.
    pub overloaded: Vec<u8>,
    /// Friendly pieces with more attackers than defenders.
    pub hanging: [u8; 2],
}

impl PieceGraph {
    /// Build the interaction graph for `board`.
    pub fn build(board: &Board) -> Self {
        let occ = board.occupancies[2];
        let mut nodes: Vec<PieceNode> = Vec::with_capacity(32);
        let mut index = [usize::MAX; 64];

        for sq in 0..64u8 {
            if let Some(p) = board.piece_at(Square(sq)) {
                index[sq as usize] = nodes.len();
                nodes.push(PieceNode {
                    square: sq,
                    piece: p.piece_type,
                    color: p.color,
                    out_degree: 0,
                    in_degree: 0,
                    pressure: 0,
                    defensive_load: 0,
                    influence: 0.0,
                });
            }
        }

        let mut edges: Vec<PieceEdge> = Vec::with_capacity(128);

        for i in 0..nodes.len() {
            let from = Square(nodes[i].square);
            let color = nodes[i].color;
            let reach = Self::reach(board, from, nodes[i].piece, color, occ);

            let mut bb = reach;
            while bb != 0 {
                let to = (bb.trailing_zeros() as u8) & 63;
                bb &= bb - 1;

                let Some(target) = board.piece_at(Square(to)) else {
                    continue;
                };
                let j = index[to as usize];
                if j == usize::MAX {
                    continue;
                }

                let relation = if target.color == color {
                    Relation::Defends
                } else {
                    Relation::Attacks
                };
                let value = target.piece_type.value();

                edges.push(PieceEdge {
                    from: from.0,
                    to,
                    relation,
                    target_value: value,
                });

                nodes[i].out_degree += 1;
                nodes[j].in_degree += 1;
                if relation == Relation::Defends {
                    nodes[i].defensive_load += value;
                }
            }

            // X-rays: what this slider would hit if one blocker stepped aside.
            if matches!(
                nodes[i].piece,
                PieceType::Bishop | PieceType::Rook | PieceType::Queen
            ) {
                let mut behind = Self::xray(board, from, nodes[i].piece, occ) & !reach;
                while behind != 0 {
                    let to = (behind.trailing_zeros() as u8) & 63;
                    behind &= behind - 1;
                    if let Some(target) = board.piece_at(Square(to)) {
                        if target.color != color {
                            edges.push(PieceEdge {
                                from: from.0,
                                to,
                                relation: Relation::XRay,
                                target_value: target.piece_type.value(),
                            });
                            nodes[i].out_degree += 1;
                            if index[to as usize] != usize::MAX {
                                nodes[index[to as usize]].in_degree += 1;
                            }
                        }
                    }
                }
            }
        }

        // Pressure: attackers minus defenders on each occupied square.
        for node in nodes.iter_mut() {
            let sq = Square(node.square);
            let enemy = attackers_to(board, sq, occ)
                & board.occupancies[node.color.opposite() as usize];
            let friend =
                attackers_to(board, sq, occ) & board.occupancies[node.color as usize];
            node.pressure = enemy.count_ones() as i16 - friend.count_ones() as i16;
        }

        // Influence: reach, plus what the piece holds together, discounted by
        // how contested it is itself. A piece that defends a lot but is under
        // fire is a liability, not a hub.
        for node in nodes.iter_mut() {
            let value = node.piece.value() as f32;
            node.influence = node.out_degree as f32 * 1.0
                + node.defensive_load as f32 / 100.0
                + value / 300.0
                - node.pressure.max(0) as f32 * 1.5;
        }

        let god = nodes
            .iter()
            .filter(|n| n.piece != PieceType::King)
            .max_by(|a, b| {
                a.influence
                    .partial_cmp(&b.influence)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|n| (n.square, n.color));

        let overloaded: Vec<u8> = nodes
            .iter()
            .filter(|n| {
                n.piece != PieceType::King
                    && n.defensive_load > n.piece.value()
                    && n.pressure >= 0
            })
            .map(|n| n.square)
            .collect();

        let mut hanging = [0u8; 2];
        for node in nodes.iter() {
            if node.pressure > 0 && node.piece != PieceType::King {
                hanging[node.color as usize] = hanging[node.color as usize].saturating_add(1);
            }
        }

        let flank_isolation = [
            Self::flank_isolation(board, &nodes, Color::White),
            Self::flank_isolation(board, &nodes, Color::Black),
        ];

        Self {
            nodes,
            edges,
            god_piece: god.map(|g| g.0),
            god_piece_color: god.map(|g| g.1),
            flank_isolation,
            overloaded,
            hanging,
        }
    }

    /// Squares a piece attacks or defends from `from`.
    fn reach(board: &Board, from: Square, piece: PieceType, color: Color, occ: u64) -> u64 {
        match piece {
            PieceType::Pawn => pawn_attacks(from, color),
            PieceType::Knight => knight_attacks(from),
            PieceType::Bishop => bishop_attacks(from, occ),
            PieceType::Rook => rook_attacks(from, occ),
            PieceType::Queen => bishop_attacks(from, occ) | rook_attacks(from, occ),
            PieceType::King => king_attacks(from),
        }
        .max(0)
            & !from.bitboard()
            & {
                let _ = board;
                u64::MAX
            }
    }

    /// Squares the slider would reach with every first blocker removed.
    fn xray(board: &Board, from: Square, piece: PieceType, occ: u64) -> u64 {
        let direct = Self::reach(board, from, piece, Color::White, occ);
        let thinner = occ & !direct;
        match piece {
            PieceType::Bishop => bishop_attacks(from, thinner),
            PieceType::Rook => rook_attacks(from, thinner),
            PieceType::Queen => bishop_attacks(from, thinner) | rook_attacks(from, thinner),
            _ => 0,
        }
    }

    /// How disconnected the defensive chain around a king is.
    ///
    /// `0.0` means every square next to the king is covered by a friendly
    /// piece; `1.0` means none of them is.
    fn flank_isolation(board: &Board, nodes: &[PieceNode], color: Color) -> f32 {
        let king = board.king_square(color);
        let ring = king_attacks(king);
        if ring == 0 {
            return 1.0;
        }

        let occ = board.occupancies[2];
        // The king must not count as its own shelter. `attackers_to` includes
        // it, and a king trivially covers every square of its own ring, so
        // leaving it in made every position look perfectly sheltered.
        let own = board.occupancies[color as usize];
        let own_without_king = own & !board.pieces[color as usize][PieceType::King as usize];

        let mut covered = 0u32;
        let mut total = 0u32;

        let mut bb = ring;
        while bb != 0 {
            let sq = Square((bb.trailing_zeros() as u8) & 63);
            bb &= bb - 1;
            total += 1;

            // A ring square counts as covered when a friendly piece stands on
            // it, or when a friendly piece other than the king defends it.
            let occupied_by_us = own & sq.bitboard() != 0;
            let defended = attackers_to(board, sq, occ) & own_without_king != 0;
            if occupied_by_us || defended {
                covered += 1;
            }
        }

        let _ = nodes;
        if total == 0 {
            1.0
        } else {
            1.0 - covered as f32 / total as f32
        }
    }

    /// Bounded positional bonus derived from the graph, in centipawns.
    ///
    /// Consumed by the Central Complex, whose total contribution is clamped at
    /// +-45 cp, so this can reorder near-equal moves and nothing more.
    pub fn guidance_bonus(&self, color: Color) -> i32 {
        let us = color as usize;
        let them = color.opposite() as usize;

        // Our king's shelter is more connected than theirs.
        let shelter = ((self.flank_isolation[them] - self.flank_isolation[us]) * 18.0) as i32;

        // They have more loose pieces than we do.
        let loose = (self.hanging[them] as i32 - self.hanging[us] as i32) * 6;

        // Their god piece is overloaded: a concrete tactical lever.
        let overload = self
            .god_piece_color
            .filter(|c| *c != color)
            .map(|_| {
                self.overloaded
                    .iter()
                    .filter(|sq| {
                        self.nodes
                            .iter()
                            .any(|n| n.square == **sq && n.color != color)
                    })
                    .count() as i32
                    * 4
            })
            .unwrap_or(0);

        (shelter + loose + overload).clamp(-30, 30)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(fen: &str) -> Board {
        Board::from_fen(fen).unwrap()
    }

    #[test]
    fn start_position_is_symmetric() {
        let g = PieceGraph::build(&b(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ));

        assert_eq!(g.nodes.len(), 32, "all 32 pieces must become nodes");
        assert!(!g.edges.is_empty());

        // A mirrored position must give mirrored king shelter.
        assert!(
            (g.flank_isolation[0] - g.flank_isolation[1]).abs() < 1e-6,
            "start position must be symmetric: {:?}",
            g.flank_isolation
        );
        // And no side should be better off.
        assert_eq!(g.guidance_bonus(Color::White), g.guidance_bonus(Color::Black));
        // Nothing is hanging in the start position.
        assert_eq!(g.hanging, [0, 0]);
    }

    #[test]
    fn a_hanging_piece_is_detected() {
        // Black knight on a5, attacked by the b4 pawn and defended by nothing.
        //
        // Deliberately far from both kings: a knight nearer its own king would
        // also cover ring squares, and the shelter term would then dominate the
        // hanging term. That is correct behaviour, but it would stop this test
        // from measuring what it claims to.
        let g = PieceGraph::build(&b("4k3/8/8/n7/1P6/8/8/4K3 w - - 0 1"));
        let knight = g
            .nodes
            .iter()
            .find(|n| n.piece == PieceType::Knight)
            .expect("the knight must be a node");
        assert!(
            knight.pressure > 0,
            "an undefended attacked piece must show positive pressure: {}",
            knight.pressure
        );
        assert_eq!(
            g.flank_isolation[0], g.flank_isolation[1],
            "this position is shelter-neutral, so only the hanging term may differ"
        );
        assert_eq!(g.hanging[Color::Black as usize], 1);
        assert_eq!(g.hanging[Color::White as usize], 0);

        // And White should read the position as better on that axis.
        assert!(g.guidance_bonus(Color::White) > g.guidance_bonus(Color::Black));
    }

    #[test]
    fn defend_and_attack_edges_are_distinguished() {
        // White rook on a1 defends the a4 pawn; black rook on h4 attacks it.
        let g = PieceGraph::build(&b("4k3/8/8/8/P6r/8/8/R3K3 w - - 0 1"));

        let defends = g
            .edges
            .iter()
            .any(|e| e.relation == Relation::Defends && e.to == Square::from_algebraic("a4").unwrap().0);
        let attacks = g
            .edges
            .iter()
            .any(|e| e.relation == Relation::Attacks && e.to == Square::from_algebraic("a4").unwrap().0);

        assert!(defends, "the rook on a1 defends the a4 pawn");
        assert!(attacks, "the rook on h4 attacks the a4 pawn");
    }

    #[test]
    fn xray_is_found_through_a_blocker() {
        // White rook a1, own pawn a4, black queen a7: the rook x-rays the queen.
        let g = PieceGraph::build(&b("4k3/q7/8/8/P7/8/8/R3K3 w - - 0 1"));
        let a7 = Square::from_algebraic("a7").unwrap().0;
        assert!(
            g.edges
                .iter()
                .any(|e| e.relation == Relation::XRay && e.to == a7),
            "the rook must x-ray the queen through its own pawn"
        );
    }

    #[test]
    fn exposed_king_scores_higher_isolation() {
        let sheltered = PieceGraph::build(&b("4k3/8/8/8/8/8/5PPP/6K1 w - - 0 1"));
        let naked = PieceGraph::build(&b("4k3/8/8/8/8/8/8/6K1 w - - 0 1"));

        assert!(
            naked.flank_isolation[Color::White as usize]
                > sheltered.flank_isolation[Color::White as usize],
            "a bare king must be more isolated: {} vs {}",
            naked.flank_isolation[Color::White as usize],
            sheltered.flank_isolation[Color::White as usize]
        );
        for v in sheltered.flank_isolation.iter().chain(naked.flank_isolation.iter()) {
            assert!((0.0..=1.0).contains(v), "isolation out of range: {}", v);
        }
    }

    #[test]
    fn god_piece_is_never_a_king_and_is_on_the_board() {
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            let board = b(fen);
            let g = PieceGraph::build(&board);
            let sq = g.god_piece.expect("a position with pieces must have a god piece");
            let node = g.nodes.iter().find(|n| n.square == sq).unwrap();
            assert_ne!(node.piece, PieceType::King, "the king is excluded");
            assert!(board.piece_at(Square(sq)).is_some());
        }
    }

    #[test]
    fn guidance_is_bounded() {
        for fen in [
            "4k3/8/8/4n3/3P4/8/8/4K3 w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
            "4k3/8/8/8/8/8/8/6K1 w - - 0 1",
        ] {
            let g = PieceGraph::build(&b(fen));
            for c in [Color::White, Color::Black] {
                let v = g.guidance_bonus(c);
                assert!(
                    (-30..=30).contains(&v),
                    "guidance escaped its bound on {}: {}",
                    fen,
                    v
                );
            }
        }
    }

    #[test]
    fn empty_of_pieces_does_not_panic() {
        // Kings only: the graph must still build and report nothing exciting.
        let g = PieceGraph::build(&b("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
        assert_eq!(g.nodes.len(), 2);
        assert!(g.god_piece.is_none(), "only kings are present, and kings are excluded");
        assert!(g.overloaded.is_empty());
    }
}
