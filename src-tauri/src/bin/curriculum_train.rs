use chess_snn_backend_lib::chess::{generate_legal_moves, Board, Color, Move, OpeningBook};
use chess_snn_backend_lib::engine::arbiter::TrainingArbiter;
use chess_snn_backend_lib::engine::distillation::DistillationTrainer;
use chess_snn_backend_lib::engine::real_stockfish::RealStockfishUci;
use chess_snn_backend_lib::engine::search::SearchEngine;
use chess_snn_backend_lib::engine::selfplay::{SelfPlayConfig, SelfPlayRunner};
use chess_snn_backend_lib::snn::{
    BrainIO, ConnectomeSoA, EligibilityTraces, EvalScratch, FlyConnectome,
    NteConnectomeBridge, RootCtx,
};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn banner(msg: &str) {
    let line = "=".repeat(60);
    println!("\n{line}");
    println!("  {msg}");
    println!("{line}");
}

fn play_match_game(
    game_idx: usize,
    fly_color: Color,
    connectome: &Arc<Mutex<FlyConnectome>>,
    sf_elo: u32,
    sf_movetime_ms: u64,
    override_mode: Option<&str>,
    verbose: bool,
) -> (i32, usize) {
    let opening_seeds = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
        "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 1 2",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 2 5",
        "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    ];
    let seed_fen = opening_seeds[game_idx % opening_seeds.len()];
    let mut board = Board::from_fen(seed_fen).unwrap_or_default();
    let mut scratch = EvalScratch::new();
    let mut search_engine = SearchEngine::new();
    let mut mcts_engine = chess_snn_backend_lib::engine::mcts::MctsEngine::new();
    let mut ctx = RootCtx::for_position(&board);
    let mut game_moves = 0usize;
    let mut game_over = false;
    let mut outcome = 0i32;
    let mut eval_white_prev = 0i32;

    while !game_over && game_moves < 120 {
        let side = board.side_to_move;
        let is_fly_turn = side == fly_color;
        let legal = generate_legal_moves(&mut board);
        if legal.is_empty() {
            game_over = true;
            if board.in_check(board.side_to_move) {
                outcome = match side { Color::White => -1, Color::Black => 1 };
            }
            break;
        }
        let selected_move: Option<Move> = if is_fly_turn {
            let book_m = if game_moves < 16 { OpeningBook::probe(&mut board) } else { None };
            if let Some(bm) = book_m {
                Some(bm)
            } else {
                let brain = connectome.lock().unwrap();
                let soa = ConnectomeSoA::from_connectome(&brain);
                let mode = override_mode.unwrap_or_else(|| {
                    chess_snn_backend_lib::engine::arena::dispatch_auto_mode(&board, 3)
                });
                match mode {
                    "hybrid" => {
                        let res = mcts_engine.search_best_move_hybrid_with_soa(
                            &mut board, &brain, &ctx, &mut scratch, 800, 150,
                            &mut search_engine, Some(&soa),
                        );
                        res.map(|r| r.0).or_else(|| {
                            search_engine.search_best_move_with_soa(
                                &mut board, &brain, &ctx, &mut scratch, 7, 150, Some(&soa)
                            ).map(|r| r.0)
                        }).or_else(|| legal.first().copied())
                    }
                    _ => {
                        search_engine
                            .search_best_move_with_soa(
                                &mut board, &brain, &ctx, &mut scratch, 7, 150, Some(&soa)
                            )
                            .map(|r| r.0)
                            .or_else(|| legal.first().copied())
                    }
                }
            }
        } else {
            if RealStockfishUci::is_available() {
                RealStockfishUci::search_best_move(&board.to_fen(), 4, sf_movetime_ms, Some(sf_elo))
                    .ok().flatten()
                    .and_then(|(uci, _)| legal.iter().find(|m| m.to_uci() == uci).copied())
                    .or_else(|| legal.first().copied())
            } else {
                let mut bot = chess_snn_backend_lib::engine::classical_bot::ClassicalBot::new();
                bot.search_best_move(&mut board, 4, 30).map(|r| r.0).or_else(|| legal.first().copied())
            }
        };
        match selected_move {
            Some(m) => {
                if verbose && game_idx == 0 {
                    println!("  [G0-Ply {:2}] {:5} played: {:5}  (eval={})",
                        game_moves + 1, if is_fly_turn { "FLY" } else { "SF" }, m.to_uci(), eval_white_prev);
                }
                board.make_move(m);
                game_moves += 1;
                ctx.advance_from_history(&board);
                eval_white_prev = {
                    let brain = connectome.lock().unwrap();
                    brain.evaluate(&board, &ctx, &mut scratch).cp
                };
                let mat = chess_snn_backend_lib::snn::material_balance(&board);
                if board.halfmove_clock >= 50 || board.is_repetition() {
                    game_over = true; outcome = 0;
                } else if game_moves >= 60 && mat.abs() >= 600 {
                    game_over = true; outcome = if mat > 0 { 1 } else { -1 };
                }
            }
            None => { game_over = true; }
        }
    }
    if !game_over || outcome == 0 {
        let mat = chess_snn_backend_lib::snn::material_balance(&board);
        outcome = if mat >= 200 { 1 } else if mat <= -200 { -1 } else { 0 };
    }
    let fly_result = match fly_color { Color::White => outcome, Color::Black => -outcome };
    (fly_result, game_moves)
}

fn run_benchmark(
    label: &str, mode: Option<&str>, n: usize,
    sf_elo: u32, sf_ms: u64,
    brain: &Arc<Mutex<FlyConnectome>>,
) -> (f32, u64, u64, u64) {
    banner(&format!("{label}  [vs SF-{sf_elo}, {n} games]"));
    let (mut wins, mut draws, mut losses) = (0u64, 0u64, 0u64);
    for i in 0..n {
        let fly_color = if i % 2 == 0 { Color::White } else { Color::Black };
        let (result, plies) = play_match_game(i, fly_color, brain, sf_elo, sf_ms, mode, i == 0);
        match result { 1 => wins += 1, 0 => draws += 1, _ => losses += 1 }
        if (i + 1) % 5 == 0 || result == 1 || i == 0 {
            let wr = (wins as f32 * 100.0 + draws as f32 * 50.0) / ((i + 1) as f32);
            println!("  Game {:3}/{n}: {} | W{wins}-D{draws}-L{losses} | WR {wr:.1}% | {plies} plies",
                i + 1, match result { 1 => "FLY WIN  ✅", 0 => "DRAW  ➖", _ => "SF WIN  ❌" });
        }
    }
    let wr = (wins as f32 * 100.0 + draws as f32 * 50.0) / n as f32;
    println!("  >>> {label} FINAL: {wr:.1}%  W{wins} D{draws} L{losses}");
    (wr, wins, losses, draws)
}

fn run_distillation(
    label: &str, positions: u32,
    brain_arc: &Arc<Mutex<FlyConnectome>>,
    arbiter: &Arc<TrainingArbiter>,
    ctx0: &RootCtx, sc0: &mut EvalScratch,
) {
    banner(label);
    let trainer = DistillationTrainer::new();
    let t0 = Instant::now();
    if let Err(e) = trainer.start_massive_distillation(brain_arc.clone(), None, arbiter.clone(), positions) {
        eprintln!("[Distillation] Error: {:?}", e);
        return;
    }
    while trainer.is_running.load(Ordering::SeqCst) {
        let p = trainer.get_progress();
        print!("\r  [{:.1}%] {}/{} | {:.0} pos/s | loss {:.3} | dop {:.2}",
            p.accuracy_pct, p.positions_completed, p.total_target,
            p.speed_pos_per_sec, p.current_loss, p.current_dopamine);
        std::io::Write::flush(&mut std::io::stdout()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1000));
    }
    println!("\n  Done in {:.1}s", t0.elapsed().as_secs_f32());
    {
        let mut b = brain_arc.lock().unwrap();
        let mut traces = EligibilityTraces::new();
        b.sleep_consolidation(Some(&mut traces));
        let out = b.evaluate(&Board::default(), ctx0, sc0);
        b.eval_mbon.bias -= out.raw_mbon;
        let out2 = b.evaluate(&Board::default(), ctx0, sc0);
        println!("  Calibrated: cp={} raw_mbon={:.2}", out2.cp, out2.raw_mbon);
    }
}

fn run_selfplay(label: &str, n_games: u64, brain_arc: &Arc<Mutex<FlyConnectome>>, arbiter: &Arc<TrainingArbiter>) {
    banner(label);
    let runner = SelfPlayRunner::new(brain_arc.clone(), arbiter.clone());
    let cfg = SelfPlayConfig {
        num_workers: (num_cpus::get().saturating_sub(2)).max(1),
        sims_per_move: 400,
        time_per_move_ms: 150,
        max_plies: 120,
        batch_games: 10,
        temperature: 1.0,
        temperature_plies: 30,
        dirichlet_alpha: 0.3,
        dirichlet_epsilon: 0.25,
        gamma: 0.97,
        use_value_baseline: true,
        draw_penalty: -0.05,
        blunder_cp_threshold: 150,
        ..Default::default()
    };
    if let Err(e) = runner.start(Some(cfg)) {
        eprintln!("[SelfPlay] Error: {:?}", e);
        return;
    }
    let t0 = Instant::now();
    loop {
        let tel = runner.telemetry();
        let done = tel.games_completed;
        print!("\r  [{done:4}/{n_games}] W{} D{} L{} | {:.1}s",
            tel.white_wins + tel.black_wins, tel.draws,
            done.saturating_sub(tel.white_wins + tel.black_wins + tel.draws),
            t0.elapsed().as_secs_f32());
        std::io::Write::flush(&mut std::io::stdout()).unwrap();
        if done >= n_games { runner.stop(); break; }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    runner.shutdown_and_join();
    println!("\n  Self-play done in {:.1}s", t0.elapsed().as_secs_f32());
}

fn save(brain: &FlyConnectome, tag: &str) {
    let base = std::env::var("CHESSSNN_EXPORT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| chess_snn_backend_lib::persistence::get_storage_dir());
    let _ = std::fs::create_dir_all(&base);
    for p in [base.join(format!("{tag}.snn")),
              chess_snn_backend_lib::persistence::get_brain_path()] {
        match BrainIO::save_to_file(brain, &p) {
            Ok(_) => println!("  Saved: {}", p.display()),
            Err(e) => eprintln!("  Save error {}: {e}", p.display()),
        }
    }
}

fn main() {
    banner("CHESS-SNN CURRICULUM TRAINING  (fresh brain, from scratch)");
    println!("  Phase 1: Distil vs SF-1200  (1 000 000 positions)");
    println!("  Phase 2: Self-play RL       (500 games)");
    println!("  Phase 3: Distil vs SF-2000  (500 000 positions)");
    println!("  Phase 4: Self-play RL       (500 games)");
    println!("  Phase 5: Distil vs SF-2400  (300 000 positions)");
    println!("  Phase 6: Self-play RL       (300 games)");
    println!("  Benchmark: vs SF-3600       (50 x 3 modes)");

    // 0. Fresh brain — no golden file, no AppData
    println!("\n[Init] Creating fresh brain…");
    let mut brain = BrainIO::create_default_pretrained_brain();
    println!("  {} Kenyon cells, gen {}", brain.kenyon_cells.len(), brain.generation);

    // NTE infusion if available via CHESSSNN_NTE_PATH or storage dir
    let nte = std::env::var("CHESSSNN_NTE_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| chess_snn_backend_lib::persistence::get_storage_dir().join("NTE_Chess_SNN.json"));
    if nte.exists() {
        match NteConnectomeBridge::infuse_nte_topology(&mut brain, Some(&nte)) {
            Ok(r) => println!("  NTE: {} KCs, {} synapses", r.kenyon_cells_configured, r.total_synapses_recalibrated),
            Err(e) => println!("  NTE skipped: {e}"),
        }
    }

    // Calibrate starting position to 0 cp
    let ctx0 = RootCtx::for_position(&Board::default());
    let mut sc0 = EvalScratch::new();
    let out0 = brain.evaluate(&Board::default(), &ctx0, &mut sc0);
    brain.eval_mbon.bias -= out0.raw_mbon;
    let out1 = brain.evaluate(&Board::default(), &ctx0, &mut sc0);
    println!("  Start calibration: cp={} raw_mbon={:.2}", out1.cp, out1.raw_mbon);

    let brain_arc = Arc::new(Mutex::new(brain));
    let arbiter   = Arc::new(TrainingArbiter::new());

    // Phase 1: SF-1200
    run_distillation("Phase 1: Distil vs SF-1200 (1M pos)", 1_000_000, &brain_arc, &arbiter, &ctx0, &mut sc0);
    let (wr1, w1, l1, d1) = run_benchmark("Sanity check", Some("alphabeta"), 10, 1200, 40, &brain_arc);
    println!("  Phase 1 result: {wr1:.1}% W{w1} D{d1} L{l1}");
    save(&brain_arc.lock().unwrap(), "curriculum_phase1");

    // Phase 2: Self-play
    run_selfplay("Phase 2: Self-play RL (500 games)", 500, &brain_arc, &arbiter);
    save(&brain_arc.lock().unwrap(), "curriculum_phase2");

    // Phase 3: SF-2000
    run_distillation("Phase 3: Distil vs SF-2000 (500k pos)", 500_000, &brain_arc, &arbiter, &ctx0, &mut sc0);
    let (wr3, w3, l3, d3) = run_benchmark("Sanity check", Some("alphabeta"), 10, 2000, 40, &brain_arc);
    println!("  Phase 3 result: {wr3:.1}% W{w3} D{d3} L{l3}");
    save(&brain_arc.lock().unwrap(), "curriculum_phase3");

    // Phase 4: Self-play
    run_selfplay("Phase 4: Self-play RL (500 games)", 500, &brain_arc, &arbiter);
    save(&brain_arc.lock().unwrap(), "curriculum_phase4");

    // Phase 5: SF-2400
    run_distillation("Phase 5: Distil vs SF-2400 (300k pos)", 300_000, &brain_arc, &arbiter, &ctx0, &mut sc0);
    let (wr5, w5, l5, d5) = run_benchmark("Sanity check", Some("alphabeta"), 10, 2400, 40, &brain_arc);
    println!("  Phase 5 result: {wr5:.1}% W{w5} D{d5} L{l5}");
    save(&brain_arc.lock().unwrap(), "curriculum_phase5");

    // Phase 6: Self-play
    run_selfplay("Phase 6: Self-play RL (300 games)", 300, &brain_arc, &arbiter);
    save(&brain_arc.lock().unwrap(), "curriculum_phase6");

    // Final benchmark vs SF-3600
    let (wr_ab, fw_ab, sf_ab, d_ab) = run_benchmark("Alpha-Beta", Some("alphabeta"), 50, 3600, 40, &brain_arc);
    let (wr_au, fw_au, sf_au, d_au) = run_benchmark("Auto",       None,              50, 3600, 40, &brain_arc);
    let (wr_hy, fw_hy, sf_hy, d_hy) = run_benchmark("Hybrid",     Some("hybrid"),    50, 3600, 40, &brain_arc);

    let overall = (wr_ab + wr_au + wr_hy) / 3.0;
    banner("CURRICULUM TRAINING COMPLETE — FINAL RESULTS vs SF-3600");
    println!("  Alpha-Beta:  {wr_ab:.1}%  W{fw_ab} D{d_ab} L{sf_ab}");
    println!("  Auto:        {wr_au:.1}%  W{fw_au} D{d_au} L{sf_au}");
    println!("  Hybrid:      {wr_hy:.1}%  W{fw_hy} D{d_hy} L{sf_hy}");
    println!("  Overall avg: {overall:.1}%");
    save(&brain_arc.lock().unwrap(), &format!("curriculum_final_{:.0}pct", overall));
}
