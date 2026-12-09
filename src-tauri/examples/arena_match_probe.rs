use chess_snn_backend_lib::chess::{generate_legal_moves, Board, Color};
use chess_snn_backend_lib::engine::classical_bot::ClassicalBot;
use chess_snn_backend_lib::engine::SearchEngine;
use chess_snn_backend_lib::snn::{BrainIO, ConnectomeSoA, EvalScratch, RootCtx};
use std::time::Instant;

fn main() {
    println!("============================================================");
    println!("     CHESS-SNN AUTONOMOUS ARENA GPU MATCH PROBE            ");
    println!("============================================================");

    let brain = BrainIO::create_default_pretrained_brain();
    let soa = ConnectomeSoA::from_connectome(&brain);

    // Verify GPU engine availability
    let gpu_avail = chess_snn_backend_lib::snn::wgpu_engine::get_gpu_engine().is_some();
    println!("GPU Engine Available: {}", if gpu_avail { "YES (RTX 5070 / WGPU)" } else { "NO (CPU Only)" });

    let num_games = 6;
    let turbo_depth = 4u8;
    let turbo_ms = 150u64;

    let mut fly_wins = 0;
    let mut opponent_wins = 0;
    let mut draws = 0;
    let mut total_fly_nodes = 0u64;
    let mut total_fly_time_ms = 0u128;

    println!("\nStarting {} Turbo games (Fly vs Classical Bot, {}ms/move):", num_games, turbo_ms);
    println!("------------------------------------------------------------");

    for game_idx in 1..=num_games {
        let fly_is_white = game_idx % 2 == 1;
        let mut board = Board::default();
        let mut ctx = RootCtx::new();
        ctx.reset();
        ctx.advance_from_history(&board);

        let mut fly_engine = SearchEngine::new();
        fly_engine.use_gpu = gpu_avail;
        let mut scratch = EvalScratch::new();

        let mut classical_engine = ClassicalBot::new();

        let mut move_count = 0;
        let mut move_uci_list = Vec::new();
        let mut consecutive_white_lead = 0;
        let mut consecutive_black_lead = 0;
        let game_start = Instant::now();

        print!("Game {:2}/{}: Fly as {:5} ... ", game_idx, num_games, if fly_is_white { "WHITE" } else { "BLACK" });

        let mut result = "Draw (length)";

        while move_count < 160 {
            let legal = generate_legal_moves(&mut board);
            if legal.is_empty() {
                if board.in_check(board.side_to_move) {
                    if (board.side_to_move == Color::White) == fly_is_white {
                        result = "Opponent Win (Checkmate)";
                        opponent_wins += 1;
                    } else {
                        result = "Fly WIN (Checkmate)";
                        fly_wins += 1;
                    }
                } else {
                    result = "Draw (Stalemate)";
                    draws += 1;
                }
                break;
            }

            // Draw by 3-fold repetition or 50-move rule
            if board.is_repetition() || board.halfmove_clock >= 100 {
                result = "Draw (Repetition/50-move)";
                draws += 1;
                break;
            }

            // Material adjudication: if one side is winning by >= 600cp (a rook) for 4 plies
            let mat = chess_snn_backend_lib::snn::connectome::material_balance(&board);
            if mat >= 600 {
                consecutive_white_lead += 1;
                consecutive_black_lead = 0;
            } else if mat <= -600 {
                consecutive_black_lead += 1;
                consecutive_white_lead = 0;
            } else {
                consecutive_white_lead = 0;
                consecutive_black_lead = 0;
            }

            if consecutive_white_lead >= 4 {
                if fly_is_white {
                    result = "Fly WIN (Adjudication +600cp)";
                    fly_wins += 1;
                } else {
                    result = "Opponent Win (Adjudication +600cp)";
                    opponent_wins += 1;
                }
                break;
            } else if consecutive_black_lead >= 4 {
                if !fly_is_white {
                    result = "Fly WIN (Adjudication +600cp)";
                    fly_wins += 1;
                } else {
                    result = "Opponent Win (Adjudication +600cp)";
                    opponent_wins += 1;
                }
                break;
            }

            let is_fly_turn = (board.side_to_move == Color::White) == fly_is_white;
            let chosen_move = if is_fly_turn {
                // 1. Grandmaster Opening Book for first 16 plies
                let book_m = if move_count < 16 {
                    chess_snn_backend_lib::chess::OpeningBook::probe(&mut board)
                } else {
                    None
                };

                if let Some(bm) = book_m {
                    Some(bm)
                } else {
                    let t0 = Instant::now();
                    let res = fly_engine.search_best_move_lazy_smp(
                        &mut board,
                        &brain,
                        &ctx,
                        &mut scratch,
                        turbo_depth,
                        turbo_ms,
                        Some(&soa),
                        4,
                    );
                    let elapsed = t0.elapsed().as_millis();
                    total_fly_time_ms += elapsed;
                    total_fly_nodes += fly_engine.nodes_visited as u64;
                    res.map(|r| r.0).or_else(|| legal.first().copied())
                }
            } else {
                let res = classical_engine.search_best_move(&mut board, 3, 30);
                res.map(|r| r.0).or_else(|| legal.first().copied())
            };

            match chosen_move {
                Some(m) => {
                    move_uci_list.push(m.to_uci());
                    board.make_move(m);
                    ctx.advance_from_history(&board);
                    move_count += 1;
                }
                None => break,
            }
        }

        if move_count >= 160 && result.starts_with("Draw") {
            draws += 1;
        }

        let dur = game_start.elapsed().as_secs_f32();
        println!("{} in {} plies ({:.1}s)", result, move_count, dur);
        println!("   Moves: {}", move_uci_list.join(" "));
        println!("   FEN:   {}", board.to_fen());
    }

    let total_games = fly_wins + opponent_wins + draws;
    let winrate = if total_games > 0 {
        (fly_wins as f32 + 0.5 * draws as f32) / (total_games as f32) * 100.0
    } else {
        0.0
    };

    println!("============================================================");
    println!("                      FINAL RESULTS                         ");
    println!("============================================================");
    println!("Fly Score:      {}W - {}D - {}L", fly_wins, draws, opponent_wins);
    println!("Winrate:        {:.1}%", winrate);
    println!("Fly Nodes:      {} total ({:.0} nodes/sec)",
        total_fly_nodes,
        if total_fly_time_ms > 0 { (total_fly_nodes as f64 * 1000.0) / total_fly_time_ms as f64 } else { 0.0 }
    );
    println!("Total Search:   {:.2}s active thinking", total_fly_time_ms as f64 / 1000.0);
    println!("============================================================");
}
