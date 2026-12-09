//! How many of the 65,536 Kenyon Cells does the brain actually use?
//!
//! ```text
//! cargo run --release --example brain_capacity
//! ```
//!
//! This is the measurement that decides whether shrinking the connectome is
//! free. The dense kernel streams all `TOTAL_KENYON_CELLS` blocks per eval
//! (3.25 MB, the entire hot working set), so a smaller brain is proportionally
//! cheaper -- but only if the cells being dropped were never going to fire. Top-K
//! keeps exactly `ctx.top_k` cells per hemisphere per position, so the question
//! is how many *distinct* cells ever appear in that set across realistic play.
//!
//! Reports, over a walk of real game positions:
//!   - distinct cells that fired at least once, per hemisphere and total;
//!   - the same as a share of the roster, and the coverage curve -- how many
//!     positions it takes to see 50/90/99% of the cells that ever fire;
//!   - mean distinct cells per position, which bounds what a search that only
//!     ever sees quiet middlegames can reach.
//!
//! Interpretation: if the union is a small fraction of the roster then the brain
//! is over-provisioned and a smaller `TOTAL_KENYON_CELLS` costs nothing but
//! speed. If the union covers most of the roster, the capacity is in use and
//! shrinking it trades strength for speed -- the strength probe, not this
//! example, is then the tool to price that trade.
//!
//! **Measured 2026-09-22, and it is the second case.** Over 2,440 positions the
//! union is 51.6% of the roster; over 9,738 it is 63.1%; over 38,792 it is 70.8%.
//! The 99% point tracks the sample size (2317 / 9042 / 33367 positions), which
//! is the signature of a union that has not closed rather than one approaching a
//! plateau. Halving the roster to 16,384 per hemisphere is already too small for
//! the 16,900 white cells measured firing in the *smallest* of those samples, and
//! quartering overflows 2.1x. The dense kernel's full-roster sweep is not waste --
//! it is the cost of capacity the brain is actually using -- so a smaller brain
//! buys speed with strength, not for free. What is genuinely free per position is
//! the ~95% of cells that never fire *there*, and that is the sparse kernel's
//! 434.4 vs 456.8 us, which is why its margin is small.

use chess_snn_backend_lib::chess::{generate_legal_moves, Board};
use chess_snn_backend_lib::snn::{
    BrainIO, ConnectomeSoA, EvalScratch, RootCtx, NUM_KC_PER_HEMISPHERE, TOP_K_ACTIVE_SPIKES,
    TOTAL_KENYON_CELLS,
};
use std::collections::HashSet;
use std::time::Instant;

const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Deterministic xorshift, matching the probe's hand-rolled `Rng` so the walk is
/// reproducible run to run.
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// One game-shaped walk of quiet-ish positions; the probe's sampler without its
/// accept filter, because this example wants volume, not curation.
fn walk(seed: u64, len: usize) -> Vec<Board> {
    let mut rng = Rng(seed);
    let mut board = Board::from_fen(START).expect("start fen");
    let mut out = Vec::with_capacity(len);
    out.push(board.clone());
    for _ in 0..len {
        let legal = generate_legal_moves(&mut board);
        if legal.is_empty() {
            break;
        }
        let mv = legal[rng.below(legal.len())];
        if !board.make_move(mv) {
            break;
        }
        out.push(board.clone());
    }
    out
}

fn main() {
    let brain = BrainIO::create_default_pretrained_brain_seeded(777);
    let soa = ConnectomeSoA::from_connectome(&brain);
    let mut sc = EvalScratch::new();

    let mut ever_fired: HashSet<u32> = HashSet::new();
    let mut ever_fired_white: HashSet<u32> = HashSet::new();
    let mut ever_fired_black: HashSet<u32> = HashSet::new();
    // Position index at which each cell was first seen, for the coverage curve.
    let mut first_seen: Vec<u32> = Vec::new();
    let mut per_position_sum = 0usize;

    // `walks` is an argument so the coverage curve can be extrapolated: if the
    // union keeps growing with more positions, the measured share is a lower
    // bound and the roster is genuinely in use.
    let walks = std::env::args()
        .nth(1)
        .and_then(|a| a.parse::<usize>().ok())
        .unwrap_or(WALKS);

    let t0 = Instant::now();
    let mut n = 0usize;
    for w in 0..walks {
        for board in walk(SEED ^ w as u64, WALK_LEN) {
            let mut ctx = RootCtx::markovian();
            ctx.reset();
            ctx.advance_from_history(&board);
            let _ = soa.evaluate(&board, &ctx, &mut sc, &brain);
            n += 1;
            per_position_sum += sc.spikes.len();
            for &cell in &sc.spikes {
                if ever_fired.insert(cell) {
                    first_seen.push(n as u32);
                }
                if cell < NUM_KC_PER_HEMISPHERE as u32 {
                    ever_fired_white.insert(cell);
                } else {
                    ever_fired_black.insert(cell);
                }
            }
        }
    }
    let elapsed = t0.elapsed();

    println!(
        "evaluated {} positions in {:.1} ms ({:.1} us/eval), top_k = {} per hemisphere",
        n,
        elapsed.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1e6 / n as f64,
        TOP_K_ACTIVE_SPIKES,
    );
    println!();
    println!(
        "distinct cells fired at least once: {} of {} ({:.1}%)",
        ever_fired.len(),
        TOTAL_KENYON_CELLS,
        100.0 * ever_fired.len() as f64 / TOTAL_KENYON_CELLS as f64
    );
    println!(
        "  white hemisphere: {} of {} ({:.1}%)",
        ever_fired_white.len(),
        NUM_KC_PER_HEMISPHERE,
        100.0 * ever_fired_white.len() as f64 / NUM_KC_PER_HEMISPHERE as f64
    );
    println!(
        "  black hemisphere: {} of {} ({:.1}%)",
        ever_fired_black.len(),
        NUM_KC_PER_HEMISPHERE,
        100.0 * ever_fired_black.len() as f64 / NUM_KC_PER_HEMISPHERE as f64
    );
    println!(
        "mean distinct firing cells per position: {:.0} ({:.2}% of the roster)",
        per_position_sum as f64 / n as f64,
        100.0 * per_position_sum as f64 / n as f64 / TOTAL_KENYON_CELLS as f64
    );

    // Coverage curve: how far through the walk set do we have to go to have seen
    // a given share of the union? A flat curve means the union is closed early
    // and more positions would not find more cells; a rising one means the union
    // is still open and this measurement is a lower bound.
    let mut seen: Vec<u32> = first_seen;
    seen.sort_unstable();
    let union = seen.len();
    for frac in [0.5f64, 0.9, 0.99] {
        let idx = ((union as f64 * frac).ceil() as usize).saturating_sub(1).min(union.saturating_sub(1));
        println!(
            "  {:.0}% of the union reached after {} of {} positions",
            frac * 100.0,
            seen[idx],
            n
        );
    }

    // The capacity claim, stated as a number to check against a smaller roster:
    // the pretrained brain assigns cells to features at construction, so a
    // smaller roster means fewer cells per feature, not a different union.
    println!();
    println!("if the roster were smaller at the same 5.47% activation rate:");
    for factor in [2usize, 4] {
        let new_hemi = NUM_KC_PER_HEMISPHERE / factor;
        let top_k = TOP_K_ACTIVE_SPIKES / factor;
        println!(
            "  /{}: {} cells ({} per hemisphere), top_k {} -- the measured white \
             union of {} is {:.1}x the new per-hemisphere capacity",
            factor,
            TOTAL_KENYON_CELLS / factor,
            new_hemi,
            top_k,
            ever_fired_white.len(),
            ever_fired_white.len() as f64 / new_hemi as f64
        );
    }
}

const WALK_LEN: usize = 60;
const WALKS: usize = 40;
const SEED: u64 = 0x5DEECE66D;
