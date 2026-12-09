use super::types::{Color, Square};

pub const FILE_A: u64 = 0x0101010101010101;
pub const FILE_B: u64 = 0x0202020202020202;
pub const FILE_G: u64 = 0x4040404040404040;
pub const FILE_H: u64 = 0x8080808080808080;

pub const RANK_1: u64 = 0x00000000000000FF;
pub const RANK_2: u64 = 0x000000000000FF00;
pub const RANK_4: u64 = 0x00000000FF000000;
pub const RANK_5: u64 = 0x000000FF00000000;
pub const RANK_7: u64 = 0x00FF000000000000;
pub const RANK_8: u64 = 0xFF00000000000000;

pub struct AttackTables {
    pub knight_attacks: [u64; 64],
    pub king_attacks: [u64; 64],
    pub white_pawn_attacks: [u64; 64],
    pub black_pawn_attacks: [u64; 64],
    pub rays: [[u64; 64]; 8], // 8 directions
}

// Ray directions:
// 0: North (+8), 1: South (-8), 2: East (+1), 3: West (-1)
// 4: North-East (+9), 5: North-West (+7), 6: South-East (-7), 7: South-West (-9)
pub const DIR_NORTH: usize = 0;
pub const DIR_SOUTH: usize = 1;
pub const DIR_EAST: usize = 2;
pub const DIR_WEST: usize = 3;
pub const DIR_NORTH_EAST: usize = 4;
pub const DIR_NORTH_WEST: usize = 5;
pub const DIR_SOUTH_EAST: usize = 6;
pub const DIR_SOUTH_WEST: usize = 7;

impl AttackTables {
    pub fn init() -> Self {
        let mut knight_attacks = [0u64; 64];
        let mut king_attacks = [0u64; 64];
        let mut white_pawn_attacks = [0u64; 64];
        let mut black_pawn_attacks = [0u64; 64];
        let mut rays = [[0u64; 64]; 8];

        for sq in 0..64 {
            let bb = 1u64 << sq;
            let file = sq % 8;
            let rank = sq / 8;

            // Knight
            let mut k_att = 0u64;
            let offsets: [(i32, i32); 8] = [
                (1, 2), (2, 1), (-1, 2), (-2, 1),
                (1, -2), (2, -1), (-1, -2), (-2, -1),
            ];
            for (df, dr) in offsets {
                let nf = file as i32 + df;
                let nr = rank as i32 + dr;
                if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                    k_att |= 1u64 << (nr * 8 + nf);
                }
            }
            knight_attacks[sq] = k_att;

            // King
            let mut kg_att = 0u64;
            let king_offsets: [(i32, i32); 8] = [
                (0, 1), (0, -1), (1, 0), (-1, 0),
                (1, 1), (1, -1), (-1, 1), (-1, -1),
            ];
            for (df, dr) in king_offsets {
                let nf = file as i32 + df;
                let nr = rank as i32 + dr;
                if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                    kg_att |= 1u64 << (nr * 8 + nf);
                }
            }
            king_attacks[sq] = kg_att;

            // Pawns
            // White: attacks north-west (+7) and north-east (+9)
            let mut wp_att = 0u64;
            if file > 0 && rank < 7 {
                wp_att |= bb << 7;
            }
            if file < 7 && rank < 7 {
                wp_att |= bb << 9;
            }
            white_pawn_attacks[sq] = wp_att;

            // Black: attacks south-west (-9) and south-east (-7)
            let mut bp_att = 0u64;
            if file > 0 && rank > 0 {
                bp_att |= bb >> 9;
            }
            if file < 7 && rank > 0 {
                bp_att |= bb >> 7;
            }
            black_pawn_attacks[sq] = bp_att;

            // Rays
            // North
            for r in (rank + 1)..8 {
                rays[DIR_NORTH][sq] |= 1u64 << (r * 8 + file);
            }
            // South
            for r in (0..rank).rev() {
                rays[DIR_SOUTH][sq] |= 1u64 << (r * 8 + file);
            }
            // East
            for f in (file + 1)..8 {
                rays[DIR_EAST][sq] |= 1u64 << (rank * 8 + f);
            }
            // West
            for f in (0..file).rev() {
                rays[DIR_WEST][sq] |= 1u64 << (rank * 8 + f);
            }
            // North-East
            let mut f = file + 1;
            let mut r = rank + 1;
            while f < 8 && r < 8 {
                rays[DIR_NORTH_EAST][sq] |= 1u64 << (r * 8 + f);
                f += 1;
                r += 1;
            }
            // North-West
            let mut f = file as i32 - 1;
            let mut r = rank + 1;
            while f >= 0 && r < 8 {
                rays[DIR_NORTH_WEST][sq] |= 1u64 << (r * 8 + f as usize);
                f -= 1;
                r += 1;
            }
            // South-East
            let mut f = file + 1;
            let mut r = rank as i32 - 1;
            while f < 8 && r >= 0 {
                rays[DIR_SOUTH_EAST][sq] |= 1u64 << (r as usize * 8 + f);
                f += 1;
                r -= 1;
            }
            // South-West
            let mut f = file as i32 - 1;
            let mut r = rank as i32 - 1;
            while f >= 0 && r >= 0 {
                rays[DIR_SOUTH_WEST][sq] |= 1u64 << (r as usize * 8 + f as usize);
                f -= 1;
                r -= 1;
            }
        }

        Self {
            knight_attacks,
            king_attacks,
            white_pawn_attacks,
            black_pawn_attacks,
            rays,
        }
    }

    #[inline(always)]
    pub fn get_ray_attacks(&self, dir: usize, sq: usize, occupied: u64) -> u64 {
        let ray = self.rays[dir][sq];
        let blockers = ray & occupied;
        if blockers == 0 {
            return ray;
        }
        // First blocker in ray direction:
        let first_blocker_sq = match dir {
            DIR_NORTH | DIR_EAST | DIR_NORTH_EAST | DIR_NORTH_WEST => {
                blockers.trailing_zeros() as usize
            }
            DIR_SOUTH | DIR_WEST | DIR_SOUTH_EAST | DIR_SOUTH_WEST => {
                63 - blockers.leading_zeros() as usize
            }
            _ => 0,
        };
        // Ray minus the ray beyond blocker:
        ray ^ self.rays[dir][first_blocker_sq]
    }

    #[inline(always)]
    pub fn get_bishop_attacks(&self, sq: usize, occupied: u64) -> u64 {
        self.get_ray_attacks(DIR_NORTH_EAST, sq, occupied)
            | self.get_ray_attacks(DIR_NORTH_WEST, sq, occupied)
            | self.get_ray_attacks(DIR_SOUTH_EAST, sq, occupied)
            | self.get_ray_attacks(DIR_SOUTH_WEST, sq, occupied)
    }

    #[inline(always)]
    pub fn get_rook_attacks(&self, sq: usize, occupied: u64) -> u64 {
        self.get_ray_attacks(DIR_NORTH, sq, occupied)
            | self.get_ray_attacks(DIR_SOUTH, sq, occupied)
            | self.get_ray_attacks(DIR_EAST, sq, occupied)
            | self.get_ray_attacks(DIR_WEST, sq, occupied)
    }

    #[inline(always)]
    pub fn get_queen_attacks(&self, sq: usize, occupied: u64) -> u64 {
        self.get_bishop_attacks(sq, occupied) | self.get_rook_attacks(sq, occupied)
    }
}

// Global lazy-evaluated or statically initialized singleton
use std::sync::OnceLock;

pub fn tables() -> &'static AttackTables {
    static TABLES: OnceLock<AttackTables> = OnceLock::new();
    TABLES.get_or_init(AttackTables::init)
}

#[inline(always)]
pub fn knight_attacks(sq: Square) -> u64 {
    tables().knight_attacks[sq.0 as usize]
}

#[inline(always)]
pub fn king_attacks(sq: Square) -> u64 {
    tables().king_attacks[sq.0 as usize]
}

#[inline(always)]
pub fn pawn_attacks(sq: Square, color: Color) -> u64 {
    match color {
        Color::White => tables().white_pawn_attacks[sq.0 as usize],
        Color::Black => tables().black_pawn_attacks[sq.0 as usize],
    }
}

#[inline(always)]
pub fn bishop_attacks(sq: Square, occupied: u64) -> u64 {
    tables().get_bishop_attacks(sq.0 as usize, occupied)
}

#[inline(always)]
pub fn rook_attacks(sq: Square, occupied: u64) -> u64 {
    tables().get_rook_attacks(sq.0 as usize, occupied)
}

#[inline(always)]
pub fn queen_attacks(sq: Square, occupied: u64) -> u64 {
    tables().get_queen_attacks(sq.0 as usize, occupied)
}
