use chess_snn_backend_lib::chess::{Board, Color};
use chess_snn_backend_lib::snn::{FlyConnectome, RootCtx, NUM_INPUT_FEATURES, TOTAL_KENYON_CELLS, CLAWS_PER_KC};

fn main() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
    ];
    let brain = chess_snn_backend_lib::snn::BrainIO::create_default_pretrained_brain_seeded(1);
    let mut feats = [false; NUM_INPUT_FEATURES];
    println!("{:<52} {:>6} {:>7} {:>10} {:>9}", "FEN", "act.f", "act.f%", "act.claws", "cells>0%");
    for f in fens {
        let b = Board::from_fen(f).unwrap();
        let ctx = RootCtx::for_position(&b);
        let mut total_active_f = 0usize;
        let mut active_claws = 0usize;
        let mut touched = vec![false; TOTAL_KENYON_CELLS];
        for (ci, color) in [Color::White, Color::Black].iter().enumerate() {
            FlyConnectome::effective_features(&b, *color, &ctx, &mut feats);
            total_active_f += feats.iter().filter(|x| **x).count();
            let lo = ci * (TOTAL_KENYON_CELLS / 2);
            let hi = lo + TOTAL_KENYON_CELLS / 2;
            for i in lo..hi {
                for c in 0..CLAWS_PER_KC {
                    let fi = brain.kenyon_cells[i].claws[c].feature_idx as usize & (NUM_INPUT_FEATURES - 1);
                    if feats[fi] { active_claws += 1; touched[i] = true; }
                }
            }
        }
        let tc = touched.iter().filter(|x| **x).count();
        println!("{:<52} {:>6} {:>6.1}% {:>10} {:>8.1}%",
            &f[..f.len().min(52)],
            total_active_f / 2,
            100.0 * (total_active_f as f64 / 2.0) / NUM_INPUT_FEATURES as f64,
            active_claws,
            100.0 * tc as f64 / TOTAL_KENYON_CELLS as f64);
    }
}
