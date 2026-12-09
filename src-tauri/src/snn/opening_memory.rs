use super::central_complex::PawnSkeletonType;
use crate::chess::{Color, Move, PieceType, Square};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Plies during which a move is considered part of the opening and eligible for
/// ring-memory recording.
pub const OPENING_PLY_LIMIT: u32 = 24;

/// Maximum number of learned associations.
///
/// Fixed so the table cannot grow without bound across a long training run and
/// so the serialised brain stays a predictable size: 8,192 entries at 24 bytes
/// is 192 KB.
pub const RING_MEMORY_CAPACITY: usize = 8_192;

/// Learning rate of a single reinforcement event.
pub const RING_LEARN_RATE: f32 = 0.08;

/// Bound on a learned preference.
pub const RING_WEIGHT_LIMIT: f32 = 1.0;

/// Largest prior bonus the memory may contribute to a move, in the same units
/// `score_move_guidance` works in.
///
/// Deliberately small next to MVV-LVA's `10000` and the policy head's `±500`:
/// learned opening preference is a tie-breaker between reasonable moves, never
/// a reason to hang a piece. It also composes correctly with the soft blunder
/// filter, which multiplies the resulting prior rather than replacing it, so a
/// remembered move that turns out to lose material is still suppressed.
pub const RING_PRIOR_LIMIT: i32 = 180;

/// One learned association: "from this structure and this position, this move
/// worked out".
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OpeningTrace {
    /// Zobrist key of the position the move was played from.
    pub key: u64,
    /// Move, packed as `from << 10 | to << 4 | promotion`.
    pub packed_move: u16,
    /// Structural landmark that was active, so the same position reached with a
    /// different pawn skeleton does not inherit the association.
    pub skeleton: PawnSkeletonType,
    /// Learned preference in `[-RING_WEIGHT_LIMIT, RING_WEIGHT_LIMIT]`.
    pub weight: f32,
    /// How many times this association has been reinforced.
    pub visits: u32,
}

/// One opening decision, recorded while the game is being played.
#[derive(Debug, Clone, Copy)]
pub struct OpeningEvent {
    pub key: u64,
    pub packed_move: u16,
    pub skeleton: PawnSkeletonType,
    /// Side that played the move, so the outcome is credited from its own
    /// perspective.
    pub side: Color,
}

#[inline]
pub fn pack_move(m: Move) -> u16 {
    let promo = match m.promotion {
        Some(PieceType::Knight) => 1u16,
        Some(PieceType::Bishop) => 2,
        Some(PieceType::Rook) => 3,
        Some(PieceType::Queen) => 4,
        _ => 0,
    };
    ((m.from.0 as u16) << 10) | ((m.to.0 as u16) << 4) | promo
}

#[inline]
pub fn unpack_move(packed: u16) -> (Square, Square, Option<PieceType>) {
    let from = Square(((packed >> 10) & 0x3F) as u8);
    let to = Square(((packed >> 4) & 0x3F) as u8);
    let promo = match packed & 0xF {
        1 => Some(PieceType::Knight),
        2 => Some(PieceType::Bishop),
        3 => Some(PieceType::Rook),
        4 => Some(PieceType::Queen),
        _ => None,
    };
    (from, to, promo)
}

/// Self-learned opening repertoire held in the Central Complex ring memory.
///
/// # Biological framing
///
/// Ellipsoid-body ring neurons in *Drosophila* store landmark-to-heading
/// associations that are written by experience rather than wired in. The chess
/// analogue implemented here is a landmark-to-plan association: the pawn
/// skeleton plus the position identity is the landmark, and the move that
/// historically led to a good outcome is the heading.
///
/// # What this is not
///
/// It is not a replacement for the Polyglot book, which supplies grandmaster
/// lines instantly and is consulted first. This table is what the engine writes
/// for *itself* from its own games, including lines no book covers.
///
/// # Bounds
///
/// Capacity is fixed, the per-entry weight is clamped, and the contribution to
/// a move prior is clamped again at [`RING_PRIOR_LIMIT`]. A learned preference
/// can reorder candidate moves; it can never outvote material.
#[derive(Debug, Clone, Serialize)]
pub struct OpeningRingMemory {
    entries: Vec<OpeningTrace>,
    /// Total reinforcement events ever applied, for telemetry.
    #[serde(default)]
    pub updates: u64,
    #[serde(skip)]
    index: HashMap<(u64, u16, PawnSkeletonType), usize>,
}

impl<'de> Deserialize<'de> for OpeningRingMemory {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawOpeningRingMemory {
            entries: Vec<OpeningTrace>,
            #[serde(default)]
            updates: u64,
        }
        let raw = RawOpeningRingMemory::deserialize(deserializer)?;
        let mut index = HashMap::with_capacity(raw.entries.len());
        for (i, e) in raw.entries.iter().enumerate() {
            index.insert((e.key, e.packed_move, e.skeleton), i);
        }
        Ok(Self {
            entries: raw.entries,
            updates: raw.updates,
            index,
        })
    }
}

impl Default for OpeningRingMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl OpeningRingMemory {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            updates: 0,
            index: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[OpeningTrace] {
        &self.entries
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
        self.updates = 0;
    }

    #[inline]
    fn find(&self, key: u64, packed_move: u16, skeleton: PawnSkeletonType) -> Option<usize> {
        self.index.get(&(key, packed_move, skeleton)).copied()
    }

    /// Learned preference for `mv` from a position, or `0.0` if unknown.
    #[inline]
    pub fn preference(&self, key: u64, mv: Move, skeleton: PawnSkeletonType) -> f32 {
        let packed = pack_move(mv);
        match self.find(key, packed, skeleton) {
            Some(i) => self.entries[i].weight,
            None => 0.0,
        }
    }

    /// Prior bonus for `mv`, already clamped to [`RING_PRIOR_LIMIT`].
    #[inline]
    pub fn prior_bonus(&self, key: u64, mv: Move, skeleton: PawnSkeletonType) -> i32 {
        if self.entries.is_empty() {
            return 0;
        }
        let w = self.preference(key, mv, skeleton);
        if w == 0.0 {
            return 0;
        }
        ((w * RING_PRIOR_LIMIT as f32) as i32).clamp(-RING_PRIOR_LIMIT, RING_PRIOR_LIMIT)
    }

    /// Score used to decide which association to evict when the table is full.
    ///
    /// Weakly-held and rarely-seen knowledge goes first: a strong preference
    /// confirmed many times survives, a single noisy observation does not.
    #[inline]
    fn retention(e: &OpeningTrace) -> f32 {
        e.weight.abs() * (1.0 + e.visits as f32).ln()
    }

    /// Reinforce one association toward `reward`, which is the outcome of the
    /// game from the perspective of the side that played the move.
    ///
    /// The update is an exponential move toward the target rather than an
    /// accumulation, so a line that keeps losing is unlearned at the same rate
    /// it was learned and the weight cannot drift out of its bound.
    pub fn reinforce(&mut self, event: &OpeningEvent, reward: f32) {
        if !reward.is_finite() || reward == 0.0 {
            return;
        }
        let target = reward.clamp(-RING_WEIGHT_LIMIT, RING_WEIGHT_LIMIT);

        if let Some(i) = self.find(event.key, event.packed_move, event.skeleton) {
            let e = &mut self.entries[i];
            e.weight += RING_LEARN_RATE * (target - e.weight);
            e.weight = e.weight.clamp(-RING_WEIGHT_LIMIT, RING_WEIGHT_LIMIT);
            e.visits = e.visits.saturating_add(1);
            self.updates += 1;
            return;
        }

        let fresh = OpeningTrace {
            key: event.key,
            packed_move: event.packed_move,
            skeleton: event.skeleton,
            weight: RING_LEARN_RATE * target,
            visits: 1,
        };

        if self.entries.len() < RING_MEMORY_CAPACITY {
            let idx = self.entries.len();
            self.entries.push(fresh);
            self.index.insert((event.key, event.packed_move, event.skeleton), idx);
        } else {
            // Evict the least-retained association, but only if the newcomer is
            // not itself the weakest thing in the table — otherwise a stream of
            // one-off positions would churn out established knowledge.
            let (weakest, weakest_score) = self
                .entries
                .iter()
                .enumerate()
                .map(|(i, e)| (i, Self::retention(e)))
                .fold((0usize, f32::INFINITY), |acc, x| if x.1 < acc.1 { x } else { acc });

            if Self::retention(&fresh) > weakest_score {
                let old = self.entries[weakest];
                self.index.remove(&(old.key, old.packed_move, old.skeleton));
                self.entries[weakest] = fresh;
                self.index.insert((fresh.key, fresh.packed_move, fresh.skeleton), weakest);
            } else {
                return;
            }
        }
        self.updates += 1;
    }

    /// Reinforce a whole opening line from a finished game.
    ///
    /// `z` is the outcome from White's perspective; each event is credited from
    /// the perspective of whoever played it, and earlier moves are discounted
    /// because they are less causally responsible for the result.
    pub fn reinforce_line(&mut self, events: &[OpeningEvent], z: f32, discount: f32) {
        if !z.is_finite() || z == 0.0 || events.is_empty() {
            return;
        }
        let n = events.len();
        for (i, event) in events.iter().enumerate() {
            // The last opening move carries full credit; earlier ones decay.
            let depth_from_end = (n - 1 - i) as i32;
            let weight = discount.powi(depth_from_end);
            let signed = if event.side == Color::White { z } else { -z };
            self.reinforce(event, signed * weight);
        }
    }

    /// Drop associations that never grew past noise, freeing room for real
    /// knowledge. Returns how many were removed.
    pub fn prune_weak(&mut self, min_abs_weight: f32) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|e| e.weight.abs() >= min_abs_weight || e.visits > 3);
        let pruned = before - self.entries.len();
        if pruned > 0 {
            self.index.clear();
            for (i, e) in self.entries.iter().enumerate() {
                self.index.insert((e.key, e.packed_move, e.skeleton), i);
            }
        }
        pruned
    }

    /// Strongest learned preferences, for the UI.
    pub fn top_lines(&self, n: usize) -> Vec<OpeningTrace> {
        let mut sorted = self.entries.clone();
        sorted.sort_by(|a, b| {
            Self::retention(b)
                .partial_cmp(&Self::retention(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sorted.truncate(n);
        sorted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(key: u64, from: u8, to: u8, side: Color) -> OpeningEvent {
        OpeningEvent {
            key,
            packed_move: pack_move(Move::new(Square(from), Square(to))),
            skeleton: PawnSkeletonType::FluidDynamic,
            side,
        }
    }

    #[test]
    fn move_packing_roundtrips() {
        for from in [0u8, 12, 28, 63] {
            for to in [1u8, 27, 35, 62] {
                for promo in [None, Some(PieceType::Queen), Some(PieceType::Knight)] {
                    let mut m = Move::new(Square(from), Square(to));
                    m.promotion = promo;
                    let (f, t, p) = unpack_move(pack_move(m));
                    assert_eq!(f.0, from);
                    assert_eq!(t.0, to);
                    assert_eq!(p, promo);
                }
            }
        }
    }

    #[test]
    fn unknown_position_contributes_nothing() {
        let mem = OpeningRingMemory::new();
        let m = Move::new(Square(12), Square(28));
        assert_eq!(mem.prior_bonus(0xDEAD, m, PawnSkeletonType::FluidDynamic), 0);
    }

    #[test]
    fn winning_line_is_reinforced_and_losing_line_is_unlearned() {
        let mut mem = OpeningRingMemory::new();
        let e = ev(1, 12, 28, Color::White);
        let m = Move::new(Square(12), Square(28));

        for _ in 0..20 {
            mem.reinforce(&e, 1.0);
        }
        let learned = mem.preference(1, m, PawnSkeletonType::FluidDynamic);
        assert!(learned > 0.5, "a repeatedly winning move must be preferred: {}", learned);
        assert!(mem.prior_bonus(1, m, PawnSkeletonType::FluidDynamic) > 0);

        // The same line then starts losing; it must be unlearned, not stuck.
        for _ in 0..40 {
            mem.reinforce(&e, -1.0);
        }
        let unlearned = mem.preference(1, m, PawnSkeletonType::FluidDynamic);
        assert!(
            unlearned < 0.0,
            "a line that keeps losing must lose its preference: {}",
            unlearned
        );
    }

    #[test]
    fn weight_stays_inside_its_bound() {
        let mut mem = OpeningRingMemory::new();
        let e = ev(2, 11, 27, Color::White);
        for _ in 0..500 {
            mem.reinforce(&e, 5.0); // deliberately out of range
        }
        let w = mem.preference(2, Move::new(Square(11), Square(27)), PawnSkeletonType::FluidDynamic);
        assert!(w <= RING_WEIGHT_LIMIT + 1e-6, "weight escaped: {}", w);
        assert!(
            mem.prior_bonus(2, Move::new(Square(11), Square(27)), PawnSkeletonType::FluidDynamic)
                <= RING_PRIOR_LIMIT
        );
    }

    #[test]
    fn black_moves_are_credited_from_black_perspective() {
        let mut mem = OpeningRingMemory::new();
        let white = ev(10, 12, 28, Color::White);
        let black = ev(11, 52, 36, Color::Black);

        // White wins: z = +1.
        for _ in 0..20 {
            mem.reinforce_line(&[white, black], 1.0, 1.0);
        }

        let wp = mem.preference(10, Move::new(Square(12), Square(28)), PawnSkeletonType::FluidDynamic);
        let bp = mem.preference(11, Move::new(Square(52), Square(36)), PawnSkeletonType::FluidDynamic);
        assert!(wp > 0.0, "White's move in a White win must be reinforced: {}", wp);
        assert!(bp < 0.0, "Black's move in a White win must be discouraged: {}", bp);
    }

    #[test]
    fn earlier_moves_get_less_credit() {
        let mut mem = OpeningRingMemory::new();
        let first = ev(20, 12, 28, Color::White);
        let last = ev(21, 6, 21, Color::White);

        for _ in 0..10 {
            mem.reinforce_line(&[first, last], 1.0, 0.5);
        }

        let a = mem.preference(20, Move::new(Square(12), Square(28)), PawnSkeletonType::FluidDynamic);
        let b = mem.preference(21, Move::new(Square(6), Square(21)), PawnSkeletonType::FluidDynamic);
        assert!(b > a, "the move closer to the result must carry more credit: {} vs {}", a, b);
    }

    #[test]
    fn capacity_is_bounded_and_evicts_the_weakest() {
        let mut mem = OpeningRingMemory::new();

        // Establish one strongly-held association.
        let anchor = ev(0xABCDEF, 12, 28, Color::White);
        for _ in 0..30 {
            mem.reinforce(&anchor, 1.0);
        }

        // Flood with weak one-off observations.
        for k in 1..(RING_MEMORY_CAPACITY as u64 + 5_000) {
            mem.reinforce(&ev(k, 1, 18, Color::White), 0.05);
        }

        assert!(
            mem.len() <= RING_MEMORY_CAPACITY,
            "table grew past its capacity: {}",
            mem.len()
        );
        assert!(
            mem.preference(0xABCDEF, Move::new(Square(12), Square(28)), PawnSkeletonType::FluidDynamic)
                > 0.5,
            "an established association must survive a flood of noise"
        );
    }

    #[test]
    fn skeleton_discriminates_identical_positions() {
        let mut mem = OpeningRingMemory::new();
        let m = Move::new(Square(12), Square(28));

        let mut open = ev(77, 12, 28, Color::White);
        open.skeleton = PawnSkeletonType::OpenCenter;
        for _ in 0..20 {
            mem.reinforce(&open, 1.0);
        }

        assert!(mem.preference(77, m, PawnSkeletonType::OpenCenter) > 0.0);
        assert_eq!(
            mem.preference(77, m, PawnSkeletonType::KingsIndian),
            0.0,
            "a different structural landmark must not inherit the association"
        );
    }

    #[test]
    fn draws_do_not_move_weights() {
        let mut mem = OpeningRingMemory::new();
        let e = ev(5, 12, 28, Color::White);
        mem.reinforce_line(&[e], 0.0, 1.0);
        assert!(mem.is_empty(), "a drawn game must not create an association");
    }
}
