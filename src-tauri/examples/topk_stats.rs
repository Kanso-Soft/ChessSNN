//! How much of the dense Top-K tail is skippable, measured on real positions.
//!
//! The dense tail spends ~145 us of a ~215 us AVX2 pass, and the two obvious
//! ideas for shrinking it are already closed: reading thresholds through the SoA
//! mirror instead of the AoS `KenyonCell` saves ~4 us a hemisphere, and there is
//! no cheaper way to pick a winner out of 32,768 candidates than looking at
//! 32,768 candidates. Except that there is, and it depends on a fact nobody has
//! counted: `select_top_k` builds a `(index, score)` pair for **every** cell in
//! the hemisphere, while a cell can only be emitted if its score is strictly
//! positive, i.e. if its potential cleared its own threshold. Every cell that
//! fails that test is pushed, partitioned, and then thrown away by the `v > 0.0`
//! guard at emission.
//!
//! So the question is how many cells actually clear threshold. If that number is
//! well below `TOP_K_ACTIVE_SPIKES`, the quickselect is partitioning a list whose
//! useful content is a small prefix of it, and the whole tail can be replaced by
//! one scan that emits the clearing cells directly -- no `sel` buffer, no
//! partition, no sort (an ascending scan is already canonically ordered).
//!
//! Two things decide whether that is worth building, and both are counted here:
//!
//!   1. The distribution of `above = #{ potential > threshold }` per hemisphere,
//!      against `ctx.top_k`.
//!   2. How often `above > top_k`, i.e. how often the k-boundary genuinely binds
//!      and the fast path would have to fall back.
//!
//! It also settles the safety question the same way the sparse kernel already
//! does: for every position it runs the shipped `select_top_k` and the filtered
//! scan and asserts they produce the identical spike list, not merely the
//! identical *set* -- because the MBON readout is a float sum and the sort is
//! what makes the two kernels agree bit-for-bit.
//!
//! ```text
//! CHESSSNN_STORAGE_DIR=/tmp/scratch cargo run --release --example topk_stats
//! ```
//!
//! The timing rows compare three dense tails over the same potentials: the
//! shipped AoS one, a filtered one that still quickselects (the always-correct
//! variant), and a filtered one that skips the partition when the boundary does
//! not bind. Scalar loops throughout, so the filtered numbers are a floor on the
//! win rather than the win itself.

use chess_snn_backend_lib::chess::Board;
use chess_snn_backend_lib::snn::connectome::select_top_k;
use chess_snn_backend_lib::snn::{
    BrainIO, ConnectomeSoA, EvalKernel, EvalScratch, FlyConnectome, RootCtx,
    NUM_KC_PER_HEMISPHERE, TOTAL_KENYON_CELLS,
};
use std::cmp::Ordering;
use std::time::Instant;

const ITERS: usize = 300;

const FENS: [&str; 12] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
    "r2q1rk1/ppp2ppp/2n5/3pN3/3P4/8/PPP2PPP/R2Q1RK1 w - - 0 10",
    "r2b1rk1/ppp2ppp/3n4/3N4/3P4/8/PPP2PPP/R2Q1RK1 b - - 0 11",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
    "8/8/4k3/8/3K4/4r3/6P1/8 w - - 0 1",
    "r2qkb1r/ppp2ppp/2n2n2/1B1pP3/3P4/2N2N2/PPP2PPP/R1BQK2R w KQkq - 0 7",
    "rnbq1rk1/ppp1ppbp/3p2np/8/2PPP3/2N5/PP2BPPP/R1BQK1NR w KQ - 0 7",
    "r5rk/pp4pp/2n2n2/1N1p4/3P4/5NP1/PP3P1P/R5K1 w - - 0 15",
];

fn bench<F: FnMut()>(mut f: F) -> f64 {
    for _ in 0..20 {
        f();
    }
    let start = Instant::now();
    for _ in 0..ITERS {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / ITERS as f64
}

/// `#{ i in [lo,hi) : potential[i] > threshold[i] }`, and the indices themselves.
///
/// An ascending scan, which is the order `select_top_k` canonicalises to, so the
/// list it builds is directly comparable to the shipped spike list.
fn scan_above(
    potential: &[f32],
    thresholds: &[f32],
    lo: usize,
    hi: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    for i in lo..hi {
        if potential[i] > thresholds[i] {
            out.push(i as u32);
        }
    }
}

/// The shipped dense tail, but partitioning only the cells that cleared
/// threshold. Correct for every input: dropped cells all have a negative score
/// and could never survive the `v > 0.0` emission guard, so the only thing the
/// shorter list can change is which cell wins an exact tie at the k-boundary.
fn tail_filtered_select(
    sel: &mut Vec<(u32, f32)>,
    potential: &[f32],
    thresholds: &[f32],
    above: &[u32],
    k: usize,
    spikes: &mut Vec<u32>,
    fired: &mut [u64],
) -> u32 {
    sel.clear();
    sel.reserve(above.len());
    for &idx in above {
        let i = idx as usize;
        sel.push((idx, potential[i] - thresholds[i]));
    }
    let k = k.min(sel.len());
    if k > 0 && k < sel.len() {
        sel.select_nth_unstable_by(k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
        });
    }
    let start = spikes.len();
    let mut count = 0u32;
    for i in 0..k {
        let (idx, v) = sel[i];
        if v > 0.0 {
            spikes.push(idx);
            fired[idx as usize / 64] |= 1u64 << (idx as usize % 64);
            count += 1;
        }
    }
    spikes[start..].sort_unstable();
    count
}

/// The fast path: when the boundary does not bind, the winner set is the whole
/// scan, which is already sorted, so neither the partition nor the sort runs.
fn tail_filtered_direct(
    potential: &[f32],
    thresholds: &[f32],
    above: &[u32],
    k: usize,
    spikes: &mut Vec<u32>,
    fired: &mut [u64],
) -> Option<u32> {
    if above.len() > k {
        return None;
    }
    for &idx in above {
        let i = idx as usize;
        std::hint::black_box(potential[i] - thresholds[i]);
        spikes.push(idx);
        fired[i / 64] |= 1u64 << (i % 64);
    }
    Some(above.len() as u32)
}

/// Percentiles of a sorted sample.
fn pct(sorted: &[usize], p: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let i = ((sorted.len() as f64 - 1.0) * p) as usize;
    sorted[i]
}

fn main() {
    let brain: FlyConnectome = BrainIO::create_default_pretrained_brain_seeded(0x00C0_FFEE_D1CE);
    let soa = ConnectomeSoA::from_connectome(&brain);
    let ctx = RootCtx::markovian();
    let thresholds: Vec<f32> = soa.thresholds().to_vec();
    let mut sc = EvalScratch::new();

    println!("top_k per hemisphere = {}", ctx.top_k);
    println!(
        "cells per hemisphere   = {NUM_KC_PER_HEMISPHERE}\n"
    );

    let mut counts: Vec<usize> = Vec::new();
    let mut binding = 0usize;
    let mut hemispheres = 0usize;
    let mut mismatches = 0usize;
    let mut mismatch_first: Option<String> = None;

    for fen in FENS.iter() {
        let board = Board::from_fen(fen).expect("fen");
        sc.potential.fill(0.0);
        soa.evaluate_with(
            EvalKernel::Avx2,
            &board,
            &ctx,
            &mut sc,
            &brain,
            false,
        );

        for (lo, hi, name) in [
            (0usize, NUM_KC_PER_HEMISPHERE, "white"),
            (NUM_KC_PER_HEMISPHERE, TOTAL_KENYON_CELLS, "black"),
        ] {
            let mut above: Vec<u32> = Vec::new();
            scan_above(&sc.potential, &thresholds, lo, hi, &mut above);
            counts.push(above.len());
            hemispheres += 1;
            if above.len() > ctx.top_k {
                binding += 1;
            }

            // Reference: the shipped dense tail over the same potentials.
            let mut ref_spikes: Vec<u32> = Vec::new();
            let mut ref_fired = vec![0u64; TOTAL_KENYON_CELLS / 64];
            let mut sel_ref: Vec<(u32, f32)> = Vec::new();
            let ref_count = select_top_k(
                &mut sel_ref,
                &sc.potential,
                &brain.kenyon_cells,
                lo,
                hi,
                ctx.top_k,
                &mut ref_spikes,
                &mut ref_fired,
            );

            // Candidate: filtered + direct, falling back to filtered + select.
            let mut fast_spikes: Vec<u32> = Vec::new();
            let mut fast_fired = vec![0u64; TOTAL_KENYON_CELLS / 64];
            let mut sel_fast: Vec<(u32, f32)> = Vec::new();
            let fast_count = match tail_filtered_direct(
                &sc.potential,
                &thresholds,
                &above,
                ctx.top_k,
                &mut fast_spikes,
                &mut fast_fired,
            ) {
                Some(c) => c,
                None => tail_filtered_select(
                    &mut sel_fast,
                    &sc.potential,
                    &thresholds,
                    &above,
                    ctx.top_k,
                    &mut fast_spikes,
                    &mut fast_fired,
                ),
            };

            let same = ref_spikes == fast_spikes
                && ref_count == fast_count
                && ref_fired == fast_fired;
            if !same {
                mismatches += 1;
                if mismatch_first.is_none() {
                    mismatch_first = Some(format!(
                        "{fen} {name}: ref {ref_count} spikes / fast {fast_count}, \
                         above={}, first diff at {:?}",
                        above.len(),
                        ref_spikes
                            .iter()
                            .zip(fast_spikes.iter())
                            .position(|(a, b)| a != b)
                            .unwrap_or(usize::MAX),
                    ));
                }
            }
        }
    }

    counts.sort_unstable();
    println!("--- distribution of cells above threshold, per hemisphere ---");
    println!(
        "  min {:>6}   p10 {:>6}   p25 {:>6}   median {:>6}",
        pct(&counts, 0.0),
        pct(&counts, 0.10),
        pct(&counts, 0.25),
        pct(&counts, 0.50)
    );
    println!(
        "  p75 {:>6}   p90 {:>6}   p99 {:>6}   max {:>6}   mean {:>6.0}",
        pct(&counts, 0.75),
        pct(&counts, 0.90),
        pct(&counts, 0.99),
        *counts.last().unwrap_or(&0),
        counts.iter().sum::<usize>() as f64 / counts.len().max(1) as f64
    );
    println!(
        "  k-boundary binds (above > top_k) in {binding}/{hemispheres} hemispheres"
    );
    println!(
        "  median scan is {:.1}% of the hemisphere the shipped tail builds a list for",
        100.0 * pct(&counts, 0.50) as f64 / NUM_KC_PER_HEMISPHERE as f64
    );
    if mismatches == 0 {
        println!("  filtered spike list == shipped spike list on all {hemispheres} hemispheres");
    } else {
        println!("  MISMATCH on {mismatches}/{hemispheres}: {}", mismatch_first.unwrap());
    }

    // Timing, on the position whose scan is nearest the median.
    let mut timed = EvalScratch::new();
    let median = pct(&counts, 0.50);
    let mut pick: Option<Board> = None;
    let mut best_gap = usize::MAX;
    for fen in FENS.iter() {
        let board = Board::from_fen(fen).expect("fen");
        timed.potential.fill(0.0);
        soa.evaluate_with(EvalKernel::Avx2, &board, &ctx, &mut timed, &brain, false);
        let mut above: Vec<u32> = Vec::new();
        scan_above(&timed.potential, &thresholds, 0, NUM_KC_PER_HEMISPHERE, &mut above);
        let gap = above.len().abs_diff(median);
        if gap < best_gap {
            best_gap = gap;
            pick = Some(board);
        }
    }
    let board = pick.expect("a position");
    timed.potential.fill(0.0);
    soa.evaluate_with(EvalKernel::Avx2, &board, &ctx, &mut timed, &brain, false);
    let mut above: Vec<u32> = Vec::new();
    scan_above(
        &timed.potential,
        &thresholds,
        0,
        NUM_KC_PER_HEMISPHERE,
        &mut above,
    );
    let above_len = above.len();

    println!("\n--- timing one hemisphere ({} cells above threshold, top_k {}) ---", above_len, ctx.top_k);
    let shipped = bench(|| {
        timed.spikes.clear();
        std::hint::black_box(select_top_k(
            &mut timed.sel,
            &timed.potential,
            &brain.kenyon_cells,
            0,
            NUM_KC_PER_HEMISPHERE,
            ctx.top_k,
            &mut timed.spikes,
            &mut timed.fired,
        ));
    });
    let scan_only = bench(|| {
        scan_above(&timed.potential, &thresholds, 0, NUM_KC_PER_HEMISPHERE, &mut above);
        std::hint::black_box(above.len());
    });
    let filtered_select = bench(|| {
        scan_above(&timed.potential, &thresholds, 0, NUM_KC_PER_HEMISPHERE, &mut above);
        timed.spikes.clear();
        std::hint::black_box(tail_filtered_select(
            &mut timed.sel,
            &timed.potential,
            &thresholds,
            &above,
            ctx.top_k,
            &mut timed.spikes,
            &mut timed.fired,
        ));
    });
    let filtered_direct = bench(|| {
        scan_above(&timed.potential, &thresholds, 0, NUM_KC_PER_HEMISPHERE, &mut above);
        timed.spikes.clear();
        if above_len <= ctx.top_k {
            std::hint::black_box(tail_filtered_direct(
                &timed.potential,
                &thresholds,
                &above,
                ctx.top_k,
                &mut timed.spikes,
                &mut timed.fired,
            ));
        } else {
            std::hint::black_box(tail_filtered_select(
                &mut timed.sel,
                &timed.potential,
                &thresholds,
                &above,
                ctx.top_k,
                &mut timed.spikes,
                &mut timed.fired,
            ));
        }
    });

    println!("  shipped (build 32k pairs + partition + emit) {shipped:>7.1} us");
    println!("  scan of the potentials alone                 {scan_only:>7.1} us");
    println!("  scan + partition over the survivors          {filtered_select:>7.1} us");
    println!("  scan + direct emit (fast path)               {filtered_direct:>7.1} us");
    println!(
        "  => both hemispheres: {:.1} us -> {:.1} us, i.e. {:.0}% of the shipped tail",
        shipped * 2.0,
        filtered_direct * 2.0,
        100.0 * filtered_direct / shipped
    );
}
