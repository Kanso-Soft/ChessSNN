use chess_snn_backend_lib::chess::{generate_legal_moves, Board};
use chess_snn_backend_lib::engine::SearchEngine;
use chess_snn_backend_lib::snn::{BrainIO, RootCtx};
use std::time::Instant;

fn main() {
    let brain = chess_snn_backend_lib::persistence::load_persistent_brain()
        .unwrap_or_else(BrainIO::create_default_pretrained_brain);
    let mut engine = SearchEngine::new();
    let mut ctx = RootCtx::new();
    ctx.reset();
    ctx.advance_from_history(&Board::default());

    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/8/PPPP1PPP/RNBQK2R w KQkq - 3 3",
    ];

    println!("position,depth_budget,actual_ms,status,nodes");
    for fen in &fens {
        let mut b = Board::from_fen(fen).unwrap();
        for &(depth, ms) in &[(3u8, 30u64), (4u8, 60u64), (6u8, 150u64)] {
            let legal = generate_legal_moves(&mut b);
            if legal.is_empty() { continue; }
            let t0 = Instant::now();
            let res = engine.search_best_move_with_soa(
                &mut b, &brain, &ctx, &mut Default::default(), depth, ms, None);
            let el = t0.elapsed().as_millis();
            let status = if el > ms as u128 * 2 { "OVERRUN" } else { "complete" };
            println!("{},{},{},{},{},{}", &fen[..12], depth, ms, el, status, engine.nodes_visited);
            let _ = res;
        }
    }
}