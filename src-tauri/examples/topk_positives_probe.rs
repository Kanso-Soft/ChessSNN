//! Does the exact Top-K fast path fire, and what would it save?
//!
//! `select_top_k` (the dense path's Top-K tail, 144.8 µs = 67% of the
//! post-lane-mask pass) pushes `(cell, potential - threshold)` for every cell in
//! the hemisphere, partitions with `select_nth_unstable_by`, then emits the
//! winners with `v > 0.0` in ascending index order. Every threshold is strictly
//! positive, so a cell with a non-positive score can never be emitted: if the
//! number of cells whose score is strictly positive is `<= k`, the emitted set
//! is *exactly* the positive cells, and emitting them in one ascending scan --
//! skipping the candidate vector, the quickselect and the sort -- is
//! output-identical with zero tie risk. The same predicate
//! (`potential - threshold > 0.0`) is used for the count, so the fast path and
//! the fallback branch on the same floats the emitter would test.
//!
//! This probe measures the two things the decision needs:
//!
//! 1. How often the fast path actually fires: the distribution of
//!    positive-score cells per hemisphere over positions of varied density,
//!    against `ctx.top_k` (the same `k` the evaluate pass hands to
//!    `select_top_k`).
//! 2. What it would cost when it fires: a timed count+emit scan against the
//!    full push+partition+emit+sort path, per hemisphere.
//!
//! Outcome, and the trap it caught: the first implementation hung the fast
//! path on the strided AoS `cells[i].threshold` reads, and interleaved A/B
//! runs of `bench_phases` showed it to be a wash — an 84-byte-strided scan
//! over 32k cells costs what the gather it replaces saves. The timings below
//! are contiguous-SoA based, which is why they look far better; the fix was
//! `connectome::select_top_k_soa`, which takes the mirror's `thresholds`
//! slice. Wired into `ConnectomeSoA::finish`, the full pass dropped
//! 263/316 µs → 190/183 µs (~28-30%) in interleaved runs. The AoS
//! `select_top_k` (incremental/reference paths) intentionally keeps the
//! plain form.
//!
//! Usage: `cargo run --release --example topk_positives_probe`
//! (storage is not touched; the brain is the synthesised seed used by
//! `bench_phases`, so the timings are comparable with its Top-K figures).

use chess_snn_backend_lib::chess::Board;
use chess_snn_backend_lib::snn::connectome::select_top_k;
use chess_snn_backend_lib::snn::{
    BrainIO, ConnectomeSoA, EvalKernel, EvalScratch, FlyConnectome, RootCtx,
    NUM_KC_PER_HEMISPHERE, TOTAL_KENYON_CELLS,
};
use std::time::Instant;

const ITERS: usize = 2000;

const FENS: [&str; 10] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
    "8/8/4k3/8/3K4/4r3/6P1/8 w - - 0 1",
    "r2q1rk1/ppp2ppp/2n5/3pN3/3P4/8/PPP2PPP/R2Q1RK1 w - - 0 10",
    "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
    "4k3/1Q6/8/8/8/8/1q6/4K3 w - - 0 1",
    "r4rk1/1bp1qppp/p1np1n2/1p2p1B1/2B1P3/2NP1N2/PPPQ1PPP/R4RK1 w - - 0 9",
];

fn bench<F: FnMut()>(mut f: F) -> f64 {
    for _ in 0..50 {
        f();
    }
    let start = Instant::now();
    for _ in 0..ITERS {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / ITERS as f64
}

fn main() {
    let brain: FlyConnectome = BrainIO::create_default_pretrained_brain_seeded(0x00C0_FFEE_D1CE);
    let soa = ConnectomeSoA::from_connectome(&brain);
    let ctx = RootCtx::markovian();
    let mut sc = EvalScratch::new();
    let th = soa.thresholds().to_vec();
    let k = ctx.top_k;
    println!("k per hemisphere = {k}   kernel = Avx2 (dense, full potential field)\n");

    let mut fired = 0usize;
    let mut hemispheres = 0usize;
    let mut pos_total = 0u64;

    println!("{:<58} {:>7} {:>7} {:>8}", "position", "white+", "black+", "max/k");
    for fen in FENS.iter() {
        let board = Board::from_fen(fen).expect("fen");
        soa.evaluate_with(EvalKernel::Avx2, &board, &ctx, &mut sc, &brain, false);
        let pot = &sc.potential;
        let mut counts = [0u64; 2];
        for (h, lo) in [(0usize, 0usize), (1usize, NUM_KC_PER_HEMISPHERE)] {
            let hi = lo + NUM_KC_PER_HEMISPHERE;
            let mut pos = 0u64;
            for i in lo..hi {
                if pot[i] - th[i] > 0.0 {
                    pos += 1;
                }
            }
            counts[h] = pos;
            pos_total += pos;
            hemispheres += 1;
            if (pos as usize) <= k {
                fired += 1;
            }
        }
        let max_pos = counts[0].max(counts[1]);
        let short: String = fen.chars().take(30).collect();
        println!(
            "{:<58} {:>7} {:>7} {:>7.1}%",
            short,
            counts[0],
            counts[1],
            100.0 * max_pos as f64 / k as f64
        );
    }
    println!(
        "\nfast path (positives <= k) fires for {fired}/{hemispheres} hemispheres; mean positives = {:.0} ({}% of k)",
        pos_total as f64 / hemispheres as f64,
        100.0 * pos_total as f64 / (hemispheres as u64 * k as u64) as f64
    );

    // Timed: full path vs count+emit scan, on the densest and a sparse position.
    println!("\nper-hemisphere timing ({} iters, white half):", ITERS);
    for fen in [FENS[2], FENS[4], FENS[5]] {
        let board = Board::from_fen(fen).expect("fen");
        soa.evaluate_with(EvalKernel::Avx2, &board, &ctx, &mut sc, &brain, false);
        let pot = sc.potential.clone();
        let lo = 0usize;
        let hi = NUM_KC_PER_HEMISPHERE;

        let full = bench(|| {
            let mut spikes: Vec<u32> = Vec::with_capacity(4096);
            let mut fired_buf = [0u64; TOTAL_KENYON_CELLS / 64];
            let mut sel: Vec<(u32, f32)> = Vec::with_capacity(hi - lo);
            select_top_k(
                &mut sel, &pot, &brain.kenyon_cells, lo, hi, k, &mut spikes, &mut fired_buf,
            );
            std::hint::black_box(&spikes);
        });

        let fast = bench(|| {
            let mut spikes: Vec<u32> = Vec::with_capacity(4096);
            let mut fired_buf = [0u64; TOTAL_KENYON_CELLS / 64];
            let mut positives = 0u32;
            for i in lo..hi {
                if pot[i] - th[i] > 0.0 {
                    positives += 1;
                }
            }
            if (positives as usize) <= k {
                for i in lo..hi {
                    if pot[i] - th[i] > 0.0 {
                        spikes.push(i as u32);
                        fired_buf[i / 64] |= 1u64 << (i % 64);
                    }
                }
            }
            std::hint::black_box(&spikes);
            std::hint::black_box(positives);
        });

        let short: String = fen.chars().take(30).collect();
        println!(
            "{:<58} full {:>7.1} µs   count+emit {:>7.1} µs",
            short, full, fast
        );
    }
}
