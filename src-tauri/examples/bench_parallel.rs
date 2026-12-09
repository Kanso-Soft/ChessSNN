use chess_snn_backend_lib::chess::Board;
use chess_snn_backend_lib::snn::{BrainIO, ConnectomeSoA, EvalKernel, EvalScratch, RootCtx};
use rayon::prelude::*;
use std::time::Instant;

fn main() {
    let brain = BrainIO::create_default_pretrained_brain_seeded(0x00C0_FFEE_D1CE);
    let soa = ConnectomeSoA::from_connectome(&brain);
    let board = Board::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
    let ctx = RootCtx::for_position(&board);
    const PER_THREAD: usize = 120;

    println!("{:>8} {:>14} {:>16} {:>10}", "threads", "eval/s total", "eval/s per thread", "scaling");
    let mut single = 0.0f64;
    for threads in [1usize, 2, 4, 6, 12] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        // warmup
        pool.install(|| (0..threads).into_par_iter().for_each(|_| {
            let mut sc = EvalScratch::new();
            for _ in 0..20 { std::hint::black_box(soa.evaluate_with(EvalKernel::Auto, &board, &ctx, &mut sc, &brain, true)); }
        }));
        let t = Instant::now();
        pool.install(|| (0..threads).into_par_iter().for_each(|_| {
            let mut sc = EvalScratch::new();
            for _ in 0..PER_THREAD { std::hint::black_box(soa.evaluate_with(EvalKernel::Auto, &board, &ctx, &mut sc, &brain, true)); }
        }));
        let secs = t.elapsed().as_secs_f64();
        let total = (threads * PER_THREAD) as f64 / secs;
        if threads == 1 { single = total; }
        println!("{:>8} {:>14.0} {:>16.0} {:>9.2}x", threads, total, total / threads as f64, total / single);
    }
}
