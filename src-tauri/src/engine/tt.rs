use crate::chess::Move;

pub const DEFAULT_TT_SIZE_POWER: u32 = 20; // 2^20 = 1,048,576 entries (~25-32 MB)

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum TTFlag {
    Exact = 0,
    LowerBound = 1, // Beta cutoff (fail-high: score >= beta)
    UpperBound = 2, // All-node (fail-low: score <= alpha)
}

#[derive(Clone, Copy, Debug)]
pub struct TTEntry {
    pub key: u64,
    pub depth: u8,
    pub score: i32,
    pub flag: TTFlag,
    pub best_move: Option<Move>,
}

impl TTEntry {
    pub const fn empty() -> Self {
        Self {
            key: 0,
            depth: 0,
            score: 0,
            flag: TTFlag::UpperBound,
            best_move: None,
        }
    }
}

/// High-performance Flat Transposition Table of power-of-two size.
///
/// Eliminates all hash-table overhead (SipHash / buckets / allocations),
/// indexing via a single bitwise AND `key as usize & mask` for 1-cycle access.
#[derive(Clone, Debug)]
pub struct FlatTranspositionTable {
    entries: Vec<TTEntry>,
    mask: usize,
}

impl FlatTranspositionTable {
    pub fn new() -> Self {
        Self::with_power(DEFAULT_TT_SIZE_POWER)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        let size = capacity.next_power_of_two().max(1024);
        let power = size.trailing_zeros();
        Self::with_power(power)
    }

    pub fn with_power(power: u32) -> Self {
        let size = 1usize << power.clamp(10, 24);
        Self {
            entries: vec![TTEntry::empty(); size],
            mask: size - 1,
        }
    }

    #[inline(always)]
    pub fn get(&self, key: &u64) -> Option<&TTEntry> {
        let idx = (*key as usize) & self.mask;
        let entry = &self.entries[idx];
        if entry.key == *key && entry.key != 0 {
            Some(entry)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn probe(&self, key: u64) -> Option<TTEntry> {
        let idx = (key as usize) & self.mask;
        let entry = self.entries[idx];
        if entry.key == key && entry.key != 0 {
            Some(entry)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn insert(&mut self, key: u64, entry: TTEntry) {
        let idx = (key as usize) & self.mask;
        let slot = &mut self.entries[idx];
        // Depth-preferred replacement with exact flag upgrade
        if slot.key == 0
            || slot.key != key
            || entry.depth >= slot.depth
            || entry.flag == TTFlag::Exact
        {
            let best_move = entry.best_move.or(if slot.key == key {
                slot.best_move
            } else {
                None
            });
            *slot = TTEntry {
                key,
                depth: entry.depth,
                score: entry.score,
                flag: entry.flag,
                best_move,
            };
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        for entry in self.entries.iter_mut() {
            entry.key = 0;
            entry.depth = 0;
            entry.score = 0;
            entry.best_move = None;
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl Default for FlatTranspositionTable {
    fn default() -> Self {
        Self::new()
    }
}
