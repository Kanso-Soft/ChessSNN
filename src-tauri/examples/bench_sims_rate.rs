//! What one MCTS simulation costs, measured on the two routes that spend them.
//!
//! `SpeedBudgets` (arena) and `SelfPlayConfig` (training) both carry `sims`
//! ceilings derived from a throughput number, and the number they were derived
//! from is now stale by construction: it was taken when a leaf evaluation cost
//! ~0.40 ms, and the dense lane-mask precompute took the AVX2 forward pass to
//! ~0.22 ms. Rather than double the ceilings by arithmetic -- which would assume
//! the whole search is one forward pass, when it also contains tree walking,
//! move generation, root quiescence and the transposition table -- this example
//! re-measures the end-to-end rate on the routes as the engine actually runs
//! them.
//!
//! ```text
//!   cargo run --release --example bench_sims_rate
//! ```
//!
//! Two rates per route, because they answer different questions:
//!
//!   * **clock-bound** -- `time_per_move_ms = 2000`, simulation cap lifted. This
//!     is the asymptotic rate, and it is what a millisecond budget converts into.
//!     The arena's tier `sims` ceilings come from here.
//!   * **fixed 200 sims** -- the shipped `sims_per_move` rung. Every search pays
//!     a fixed cost the asymptote hides (tree setup, the root evaluation, and for
//!     self-play one extra *training-mode* forward pass to capture the claw
//!     mask), so at 200 simulations the effective rate is lower than the
//!     clock-bound one. `selfplay_throughput` measured the same gap from the
//!     other direction and fitted it at ~11 ms/ply of fixed cost.
//!
//! Single-thread on purpose: the arena and the trainer both run searches on
//! worker threads, so these are best-case rates. `selfplay_throughput`'s 0.75
//! sims/ms at eight concurrent workers against the ~1.5 a single thread reached
//! is the size of the discount to expect.
//!
//! Measured on the shipped brain (AMD Ryzen 5 5600, release build, kernel
//! `Auto`):
//!
//! ```text
//!   route      aggregate            sims      ms   sims/ms   ms/sim
//!   hybrid     sharp clock         34784    8011      4.34    0.230
//!   self-play  sharp clock         35200    8014      4.39    0.228
//!   hybrid     sparse clock       110304    4001     27.57    0.036
//!   self-play  sparse clock       112160    4000     28.04    0.036
//!   hybrid     sharp @200            800     239      3.35    0.299
//!   self-play  sharp @200            800     181      4.42    0.226
//! ```
//!
//! Three things to take from the table rather than from the code:
//!
//!   * **The rate is a property of the position, not the machine** -- 4.3 sims/ms
//!     crowded, 28 sparse, and a tree that collapses to terminal nodes reaches 43.
//!     A `sims` ceiling sized on the sparse rate would never bind where the search
//!     is expensive, so the arena's are derived from the sharp class.
//!   * **The two routes now cost the same per simulation** (4.34 against 4.39).
//!     Hybrid's reputation as the slower one is a fixed cost, not a rate: its
//!     200-sim row reads 0.299 ms/sim against its own 0.230 asymptote, while
//!     self-play's 200-sim row already sits on its asymptote. Where the arena's
//!     short tiers live, hybrid is still the one to size from.
//!   * **Sparse is cheap because the kernel is cheap**, not because the tree
//!     collapses: the balanced rook endgame cannot terminate early and still runs
//!     at 12.5 sims/ms, three times the sharp class.
//!
//! What this does not measure: games per hour. That is `selfplay_throughput`'s
//! question, and its 278 ms/ply predates this change.

use chess_snn_backend_lib::chess::Board;
use chess_snn_backend_lib::engine::{MctsEngine, SearchEngine, SelfPlayConfig, SpeedBudgets};
use chess_snn_backend_lib::persistence::load_persistent_brain;
use chess_snn_backend_lib::snn::{ConnectomeSoA, EvalScratch, FlyConnectome, RootCtx};
use rand::{rngs::StdRng, SeedableRng};
use std::time::Instant;

/// Milliseconds handed to each clock-bound search. Long enough that the fixed
/// per-search cost is a rounding error in the rate, short enough that the whole
/// example is under a minute.
const CLOCK_MS: u64 = 2000;
/// "No simulation cap" without risking an overflow in the loop's own counter.
const NO_CAP: u32 = u32::MAX / 4;
/// "No clock". Not zero: `run_simulations` compares elapsed milliseconds against
/// the limit, so `0` stops the search after its first clock check at simulation
/// 32 instead of letting the simulation cap be the only authority.
const NO_CLOCK: u64 = u64::MAX;
/// The shipped training rung, measured as a cost rather than a budget.
const SHIPPED_SIMS: u32 = 200;

fn positions() -> Vec<(&'static str, &'static str, &'static str)> {
    vec![
        (
            "sharp",
            "start",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ),
        (
            "sharp",
            "opening",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        ),
        (
            "sharp",
            "middlegame",
            "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
        ),
        (
            "sharp",
            "tactics",
            "r2q1rk1/ppp2ppp/2n5/3pN3/3P4/8/PPP2PPP/R2Q1RK1 w - - 0 10",
        ),
        // Sparse but *balanced*: the tree cannot terminate early, so if this row
        // is fast the reason is the cheap sparse kernel, and if it is slow the
        // reason the others are fast is playouts running out the clock.
        (
            "sparse",
            "rook-endgame",
            "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        ),
        // Materially lost for White, so self-play rollouts resolve immediately.
        (
            "sparse",
            "collapsed",
            "8/8/4k3/8/3K4/4r3/6P1/8 w - - 0 1",
        ),
    ]
}

/// A rate in sims/ms, plus the two derived numbers every consumer of it wants.
struct Rate {
    sims: u64,
    ms: u64,
}

impl Rate {
    fn sims_per_ms(&self) -> f64 {
        self.sims as f64 / self.ms.max(1) as f64
    }
    fn ms_per_sim(&self) -> f64 {
        self.ms as f64 / (self.sims.max(1)) as f64
    }
}

fn row(route: &str, label: &str, r: &Rate) {
    println!(
        "  {:<10} {:<17} {:>7} {:>7.0} {:>9.2} {:>8.3}",
        route,
        label,
        r.sims,
        r.ms,
        r.sims_per_ms(),
        r.ms_per_sim()
    );
}

/// Hybrid route: root safety filter, then PUCT over the SoA leaf evaluation.
/// `SearchEngine` and `MctsEngine` are fresh per call so no transposition table
/// carries knowledge from one timed search to the next.
fn hybrid(
    fen: &str,
    brain: &FlyConnectome,
    soa: &ConnectomeSoA,
    ctx: &RootCtx,
    sc: &mut EvalScratch,
    max_sims: u32,
    clock_ms: u64,
) -> Rate {
    let mut board = Board::from_fen(fen).unwrap();
    let mut mcts = MctsEngine::new();
    let mut engine = SearchEngine::new();
    let t0 = Instant::now();
    let found = mcts.search_best_move_hybrid_with_soa(
        &mut board,
        brain,
        ctx,
        sc,
        max_sims,
        clock_ms,
        &mut engine,
        Some(soa),
    );
    let ms = t0.elapsed().as_millis() as u64;
    let sims = found.map(|(_, _, s)| s.simulations_completed).unwrap_or(0);
    Rate {
        sims: sims as u64,
        ms,
    }
}

/// Self-play route: the one that generates training data. Past
/// `temperature_plies` it plays the visit argmax, so the result is deterministic
/// apart from the leaf evaluation's own path through the tree.
fn selfplay(
    fen: &str,
    brain: &FlyConnectome,
    soa: &ConnectomeSoA,
    ctx: &RootCtx,
    sc: &mut EvalScratch,
    max_sims: u32,
    clock_ms: u64,
) -> Rate {
    let mut cfg = SelfPlayConfig::default();
    cfg.dirichlet_epsilon = 0.0;
    cfg.sims_per_move = max_sims;
    cfg.time_per_move_ms = clock_ms;

    let mut board = Board::from_fen(fen).unwrap();
    let mut mcts = MctsEngine::new();
    let mut rng = StdRng::seed_from_u64(0xC0FFEE);
    let mut noise = Vec::new();
    let t0 = Instant::now();
    let found = mcts.search_selfplay_with_soa(
        &mut board,
        brain,
        ctx,
        sc,
        &cfg,
        cfg.temperature_plies + 1,
        &mut rng,
        &mut noise,
        Some(soa),
    );
    let ms = t0.elapsed().as_millis() as u64;
    Rate {
        sims: found.map(|s| s.simulations as u64).unwrap_or(0),
        ms,
    }
}

/// Summed rate over the rows of one position class. Sims per millisecond is not
/// a property of the machine alone: a search whose rollouts run out the board
/// early buys far more simulations a millisecond than one that keeps evaluating
/// leaves, so averaging across classes would report neither.
fn aggregate(rows: &[(&'static str, Rate)], class: &str) -> Rate {
    let kept: Vec<&Rate> = rows.iter().filter(|(c, _)| *c == class).map(|(_, r)| r).collect();
    Rate {
        sims: kept.iter().map(|r| r.sims).sum(),
        ms: kept.iter().map(|r| r.ms).sum(),
    }
}

/// One summed row per (route, rows) pair, restricted to one position class.
fn summarise(class: &str, mode: &str, routes: &[(&str, &[(&'static str, Rate)])]) -> Vec<Rate> {
    routes
        .iter()
        .map(|(route, rows)| {
            let r = aggregate(rows, class);
            row(route, &format!("{} {}", class, mode), &r);
            r
        })
        .collect()
}

fn main() {
    // Loading the shipped brain is the point of the exercise: the rate depends on
    // how dense this brain's claws are, so a synthesised default would report a
    // number that belongs to no run in the app.
    let brain = load_persistent_brain().expect(
        "bench_sims_rate needs the persistent brain; set CHESSSNN_STORAGE_DIR to a directory \
         holding a copy of fly_brain_state.snn",
    );
    let soa = ConnectomeSoA::from_connectome(&brain);
    let ctx = RootCtx::markovian();
    let mut sc = EvalScratch::new();

    println!("kernel: {:?}", soa.best_kernel());
    println!("clock per search: {} ms\n", CLOCK_MS);

    // A search's first iterations are cold: the leaf evaluation's vectors, the
    // tree's node arena and the transposition table all allocate on demand.
    let first = positions()[0].2;
    let _ = hybrid(first, &brain, &soa, &ctx, &mut sc, NO_CAP, CLOCK_MS);
    let _ = selfplay(first, &brain, &soa, &ctx, &mut sc, NO_CAP, CLOCK_MS);

    println!(
        "  {:<10} {:<17} {:>7} {:>7} {:>9} {:>8}",
        "route", "position", "sims", "ms", "sims/ms", "ms/sim"
    );

    let mut hy_clock: Vec<(&'static str, Rate)> = Vec::new();
    let mut sp_clock: Vec<(&'static str, Rate)> = Vec::new();
    let mut hy_fixed: Vec<(&'static str, Rate)> = Vec::new();
    let mut sp_fixed: Vec<(&'static str, Rate)> = Vec::new();

    for (class, label, fen) in positions() {
        let r = hybrid(fen, &brain, &soa, &ctx, &mut sc, NO_CAP, CLOCK_MS);
        row("hybrid", label, &r);
        hy_clock.push((class, r));

        let r = selfplay(fen, &brain, &soa, &ctx, &mut sc, NO_CAP, CLOCK_MS);
        row("self-play", label, &r);
        sp_clock.push((class, r));

        let r = hybrid(fen, &brain, &soa, &ctx, &mut sc, SHIPPED_SIMS, NO_CLOCK);
        row("hybrid", &format!("{}@{}", label, SHIPPED_SIMS), &r);
        hy_fixed.push((class, r));

        let r = selfplay(fen, &brain, &soa, &ctx, &mut sc, SHIPPED_SIMS, NO_CLOCK);
        row("self-play", &format!("{}@{}", label, SHIPPED_SIMS), &r);
        sp_fixed.push((class, r));
    }

    println!(
        "\n  {:<10} {:<17} {:>7} {:>7} {:>9} {:>8}",
        "route", "aggregate", "sims", "ms", "sims/ms", "ms/sim"
    );
    let clock = summarise(
        "sharp",
        "clock",
        &[("hybrid", &hy_clock), ("self-play", &sp_clock)],
    );
    summarise(
        "sparse",
        "clock",
        &[("hybrid", &hy_clock), ("self-play", &sp_clock)],
    );
    summarise(
        "sharp",
        &format!("@{}", SHIPPED_SIMS),
        &[("hybrid", &hy_fixed), ("self-play", &sp_fixed)],
    );

    // The arena sizes its tiers in milliseconds and clamps them with `sims`, so
    // the number it needs is what the hybrid route buys per millisecond in the
    // positions it spends most of its clock in. `sharp` is the conservative
    // choice: the sparse rows run an order of magnitude faster, and a ceiling
    // sized on them would never bind where the search is actually expensive.
    let hy_sharp = &clock[0];
    println!(
        "\nTier ceilings from the sharp-position hybrid rate ({:.2} sims/ms):",
        hy_sharp.sims_per_ms()
    );
    let b = SpeedBudgets::default();
    println!("  {:<10} {:>7} {:>10} {:>10}", "tier", "ms", "shipped", "measured");
    for (name, ms, shipped) in [
        ("turbo", b.turbo_ms, b.turbo_sims),
        ("50x", b.speed_50x_ms, b.speed_50x_sims),
        ("10x", b.speed_10x_ms, b.speed_10x_sims),
        ("1x", b.speed_1x_ms, b.speed_1x_sims),
    ] {
        println!(
            "  {:<10} {:>7} {:>10} {:>10}",
            name,
            ms,
            shipped,
            (hy_sharp.sims_per_ms() * ms as f64) as u32
        );
    }

    // What the shipped training rung really costs a ply, at the rate that
    // includes the fixed per-search cost the asymptote hides. Averaged over the
    // class the trainer spends its hours in.
    let sharp = positions().iter().filter(|(c, _, _)| *c == "sharp").count() as f64;
    println!(
        "\nSelf-play at {} sims, sharp positions: {:.0} ms/ply single-threaded.",
        SHIPPED_SIMS,
        aggregate(&sp_fixed, "sharp").ms as f64 / sharp
    );
    println!(
        "Games per hour is `selfplay_throughput`'s question, not this one: it runs ten workers at once, \
         and whatever those workers cost each other is a discount a single-threaded rate cannot see."
    );
}
