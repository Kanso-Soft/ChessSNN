//! Forward-pass throughput benchmark.
//!
//! ```text
//! cargo run --release --example bench_forward
//! ```
//!
//! Reports nanoseconds per full 65,536-cell evaluation and the implied
//! evaluations per second, for every available kernel. Any claim about a
//! speed-up in this project should be backed by a run of this.

use chess_snn_backend_lib::chess::Board;
use chess_snn_backend_lib::snn::{BrainIO, ConnectomeSoA, EvalKernel, EvalScratch, RootCtx};
use std::time::Instant;

const WARMUP: usize = 20;
const ITERS: usize = 200;

fn positions() -> Vec<Board> {
    [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ]
    .iter()
    .map(|f| Board::from_fen(f).unwrap())
    .collect()
}

fn bench<F: FnMut(&Board)>(name: &str, boards: &[Board], mut f: F) -> f64 {
    for b in boards.iter().cycle().take(WARMUP) {
        f(b);
    }
    let start = Instant::now();
    for b in boards.iter().cycle().take(ITERS) {
        f(b);
    }
    let elapsed = start.elapsed();
    let ns = elapsed.as_nanos() as f64 / ITERS as f64;
    println!(
        "  {:<28} {:>9.1} us/eval   {:>9.0} eval/s",
        name,
        ns / 1000.0,
        1e9 / ns
    );
    ns
}

fn main() {
    println!("CPU features: avx2={} fma={}", is_x86_feature_detected!("avx2"), is_x86_feature_detected!("fma"));
    println!("Kernel selected at runtime: {:?}\n", EvalKernel::detect());

    let brain = BrainIO::create_default_pretrained_brain_seeded(0x00C0_FFEE_D1CE);
    let boards = positions();
    let ctx = RootCtx::markovian();
    let mut sc = EvalScratch::new();

    println!("Dense forward pass, 65,536 Kenyon Cells:");

    let aos = bench("AoS reference (&FlyConnectome)", &boards, |b| {
        std::hint::black_box(brain.evaluate(b, &ctx, &mut sc));
    });

    let build = Instant::now();
    let soa = ConnectomeSoA::from_connectome(&brain);
    let build_ms = build.elapsed().as_secs_f64() * 1000.0;

    let soa_scalar = bench("SoA scalar", &boards, |b| {
        std::hint::black_box(soa.evaluate_with(EvalKernel::Scalar, b, &ctx, &mut sc, &brain, false));
    });

    let soa_avx2 = if is_x86_feature_detected!("avx2") {
        bench("SoA AVX2", &boards, |b| {
            std::hint::black_box(soa.evaluate_with(EvalKernel::Avx2, b, &ctx, &mut sc, &brain, false));
        })
    } else {
        f64::NAN
    };

    let soa_sparse = bench("SoA sparse", &boards, |b| {
        std::hint::black_box(soa.evaluate_with(EvalKernel::Sparse, b, &ctx, &mut sc, &brain, false));
    });

    let soa_auto = bench("SoA auto (per-position)", &boards, |b| {
        std::hint::black_box(soa.evaluate_with(EvalKernel::Auto, b, &ctx, &mut sc, &brain, false));
    });

    // Training passes additionally materialise the per-cell claw mask that
    // plasticity tags, which is a different amount of work per kernel. Measuring
    // them in the same column as search-mode passes once made the sparse kernel
    // look like it had nearly caught the dense one, when in fact the two numbers
    // were not the same experiment.
    println!("\nSame kernels in training mode (want_claw_mask = true):");

    let t_avx2 = if is_x86_feature_detected!("avx2") {
        bench("SoA AVX2 + mask", &boards, |b| {
            std::hint::black_box(soa.evaluate_with(EvalKernel::Avx2, b, &ctx, &mut sc, &brain, true));
        })
    } else {
        f64::NAN
    };

    let t_sparse = bench("SoA sparse + mask", &boards, |b| {
        std::hint::black_box(soa.evaluate_with(EvalKernel::Sparse, b, &ctx, &mut sc, &brain, true));
    });

    let t_auto = bench("SoA auto + mask", &boards, |b| {
        std::hint::black_box(soa.evaluate_with(EvalKernel::Auto, b, &ctx, &mut sc, &brain, true));
    });

    println!("\nMemory:");
    println!("  AoS  kenyon_cells          {:>9.2} MB", brain.kenyon_cells.len() as f64 * std::mem::size_of::<chess_snn_backend_lib::snn::KenyonCell>() as f64 / 1048576.0);
    println!("  SoA  hot working set       {:>9.2} MB", soa.hot_bytes() as f64 / 1048576.0);
    println!("  SoA  total resident        {:>9.2} MB", soa.total_bytes() as f64 / 1048576.0);
    println!("  SoA  build time            {:>9.2} ms", build_ms);

    println!("\nSpeed-up vs AoS reference:");
    println!("  SoA scalar                 {:>9.2}x", aos / soa_scalar);
    if soa_avx2.is_finite() {
        println!("  SoA AVX2                   {:>9.2}x", aos / soa_avx2);
    }
    println!("  SoA sparse                 {:>9.2}x", aos / soa_sparse);
    println!("  SoA auto                   {:>9.2}x", aos / soa_auto);
    println!("\nTraining-mode cost, dense vs sparse:");
    if t_avx2.is_finite() {
        println!("  SoA AVX2 + mask            {:>9.1} us/eval", t_avx2 / 1000.0);
    }
    println!("  SoA sparse + mask          {:>9.1} us/eval", t_sparse / 1000.0);
    println!("  SoA auto + mask            {:>9.1} us/eval", t_auto / 1000.0);
    println!("\nAuto-selected kernel: {:?}", soa.best_kernel());
}
