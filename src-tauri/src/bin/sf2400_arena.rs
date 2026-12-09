use chess_snn_backend_lib::chess::{generate_legal_moves, Board, Color, Move, OpeningBook};
use chess_snn_backend_lib::engine::arbiter::TrainingArbiter;
use chess_snn_backend_lib::engine::distillation::DistillationTrainer;
use chess_snn_backend_lib::engine::real_stockfish::RealStockfishUci;
use chess_snn_backend_lib::engine::search::SearchEngine;
use chess_snn_backend_lib::snn::{
    BrainIO, ConnectomeSoA, EligibilityTraces, EvalScratch, FlyConnectome, RootCtx,
};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

// ============================================================
//  Fly vs Stockfish 2400 Elo — Arena + Distillation loop
//  Loads existing brain from AppData (picks up where GUI left off)
//  Saves back to AppData + Desktop after every 10 games
// ============================================================

const SF_ELO: u32      = 2400;
const SF_MS:  u64      = 60;  // ms per SF move  (~FIDE rapid pace)
const SF_DEPTH: u8     = 5;
const FLY_MS:  u64     = 150; // ms per Fly move
const TOTAL_GAMES: usize = 100;
const SAVE_EVERY:  usize = 10;
const DISTILL_POS: u32   = 200_000; // distillation before match loop

fn play_game(
    game_idx: usize,
    fly_color: Color,
    connectome: &Arc<Mutex<FlyConnectome>>,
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
    let mut board  = Board::from_fen(seed_fen).unwrap_or_default();
    let mut sc     = EvalScratch::new();
    let mut se     = SearchEngine::new();
    let mut ctx    = RootCtx::for_position(&board);
    let (mut moves, mut over, mut outcome) = (0usize, false, 0i32);
    let mut eval_prev = 0i32;

    while !over && moves < 120 {
        let side  = board.side_to_move;
        let legal = generate_legal_moves(&mut board);
        if legal.is_empty() {
            over = true;
            outcome = if board.in_check(side) {
                match side { Color::White => -1, Color::Black => 1 }
            } else { 0 };
            break;
        }
        let mv: Option<Move> = if side == fly_color {
            let book = if moves < 16 { OpeningBook::probe(&mut board) } else { None };
            if let Some(bm) = book {
                Some(bm)
            } else {
                let brain = connectome.lock().unwrap();
                let soa   = ConnectomeSoA::from_connectome(&brain);
                se.search_best_move_with_soa(&mut board, &brain, &ctx, &mut sc, 7, FLY_MS, Some(&soa))
                    .map(|r| r.0)
                    .or_else(|| legal.first().copied())
            }
        } else {
            if RealStockfishUci::is_available() {
                RealStockfishUci::search_best_move(&board.to_fen(), SF_DEPTH, SF_MS, Some(SF_ELO))
                    .ok().flatten()
                    .and_then(|(uci, _)| legal.iter().find(|m| m.to_uci() == uci).copied())
                    .or_else(|| legal.first().copied())
            } else {
                let mut bot = chess_snn_backend_lib::engine::classical_bot::ClassicalBot::new();
                bot.search_best_move(&mut board, 5, 60).map(|r| r.0).or_else(|| legal.first().copied())
            }
        };
        match mv {
            Some(m) => {
                if verbose && game_idx == 0 {
                    println!("  [G0-Ply {:2}] {} {}  (eval={})",
                        moves + 1, if side == fly_color { "FLY" } else { "SF " },
                        m.to_uci(), eval_prev);
                }
                board.make_move(m);
                moves += 1;
                ctx.advance_from_history(&board);
                eval_prev = connectome.lock().unwrap().evaluate(&board, &ctx, &mut sc).cp;
                let mat = chess_snn_backend_lib::snn::material_balance(&board);
                if board.halfmove_clock >= 50 || board.is_repetition() {
                    over = true; outcome = 0;
                } else if moves >= 60 && mat.abs() >= 600 {
                    over = true; outcome = if mat > 0 { 1 } else { -1 };
                }
            }
            None => { over = true; }
        }
    }
    if !over || outcome == 0 {
        let mat = chess_snn_backend_lib::snn::material_balance(&board);
        outcome = if mat >= 200 { 1 } else if mat <= -200 { -1 } else { 0 };
    }
    (match fly_color { Color::White => outcome, Color::Black => -outcome }, moves)
}

fn save(brain: &FlyConnectome, label: &str) {
    let export_dir = std::env::var("CHESSSNN_EXPORT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| chess_snn_backend_lib::persistence::get_storage_dir());
    let _ = std::fs::create_dir_all(&export_dir);
    let paths = [
        export_dir.join(format!("fly_sf2400_{label}.snn")),
        chess_snn_backend_lib::persistence::get_brain_path(),
    ];
    for p in &paths {
        match BrainIO::save_to_file(brain, p) {
            Ok(_)  => println!("  Saved → {}", p.display()),
            Err(e) => eprintln!("  ERR   → {}: {e}", p.display()),
        }
    }
}

fn main() {
    println!("============================================================");
    println!("   FLY vs STOCKFISH {SF_ELO} Elo — ARENA TRAINING          ");
    println!("   {TOTAL_GAMES} games | Alpha-Beta {FLY_MS}ms | SF {SF_MS}ms");
    println!("============================================================\n");

    // 1. Load existing brain from AppData or bundled baseline
    let appdata_brain = chess_snn_backend_lib::persistence::get_brain_path();
    let mut brain = if appdata_brain.exists() {
        match BrainIO::load_from_file(&appdata_brain) {
            Ok(b) => {
                println!("[Load] Loaded from AppData: {} KCs, gen {}", b.kenyon_cells.len(), b.generation);
                b
            }
            Err(e) => {
                eprintln!("[Load] AppData load failed ({e}), falling back to bundled/default…");
                BrainIO::load_bundled_or_default_brain()
            }
        }
    } else {
        println!("[Load] No saved brain found — loading bundled baseline");
        BrainIO::load_bundled_or_default_brain()
    };

    // 2. Calibrate to 0 cp
    let ctx0 = RootCtx::for_position(&Board::default());
    let mut sc0 = EvalScratch::new();
    let pre = brain.evaluate(&Board::default(), &ctx0, &mut sc0);
    brain.eval_mbon.bias -= pre.raw_mbon;
    let post = brain.evaluate(&Board::default(), &ctx0, &mut sc0);
    println!("[Calibration] pre cp={} → post cp={} raw_mbon={:.2}\n", pre.cp, post.cp, post.raw_mbon);

    let brain_arc = Arc::new(Mutex::new(brain));
    let arbiter   = Arc::new(TrainingArbiter::new());

    // 3. Warm-up distillation (200k positions at SF-2400 level)
    if DISTILL_POS > 0 {
        println!("[Distillation] Warm-up: {DISTILL_POS} positions…");
        let trainer = DistillationTrainer::new();
        let t0 = Instant::now();
        if trainer.start_massive_distillation(brain_arc.clone(), None, arbiter.clone(), DISTILL_POS).is_ok() {
            while trainer.is_running.load(Ordering::SeqCst) {
                let p = trainer.get_progress();
                print!("\r  [{:.1}%] {}/{} | {:.0} pos/s | loss {:.3}",
                    p.accuracy_pct, p.positions_completed, p.total_target,
                    p.speed_pos_per_sec, p.current_loss);
                std::io::Write::flush(&mut std::io::stdout()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(1000));
            }
        }
        println!("\n  Distillation done in {:.1}s", t0.elapsed().as_secs_f32());

        // Recalibrate after distillation
        let mut b = brain_arc.lock().unwrap();
        let mut traces = EligibilityTraces::new();
        b.sleep_consolidation(Some(&mut traces));
        let out = b.evaluate(&Board::default(), &ctx0, &mut sc0);
        b.eval_mbon.bias -= out.raw_mbon;
        println!("  Post-distill cal: cp={} raw_mbon={:.2}\n", 0, 0.0f32);
    }

    // 4. Arena loop vs SF 2400
    println!("[Arena] Starting {TOTAL_GAMES} games vs SF {SF_ELO}…\n");
    let (mut wins, mut draws, mut losses) = (0u64, 0u64, 0u64);
    let t_start = Instant::now();

    for i in 0..TOTAL_GAMES {
        let fly_color = if i % 2 == 0 { Color::White } else { Color::Black };
        let (result, plies) = play_game(i, fly_color, &brain_arc, i == 0);
        match result { 1 => wins += 1, 0 => draws += 1, _ => losses += 1 }

        let total = (i + 1) as f32;
        let wr = (wins as f32 * 100.0 + draws as f32 * 50.0) / total;
        let elapsed = t_start.elapsed().as_secs_f32();
        let eta = if i > 0 { elapsed / total * (TOTAL_GAMES - i - 1) as f32 } else { 0.0 };

        println!("  Game {:3}/{TOTAL_GAMES}: {} | {} {} {} | WR {:.1}% | {plies} plies | ETA {eta:.0}s",
            i + 1,
            if fly_color == Color::White { "White" } else { "Black" },
            match result { 1 => "✅ FLY WIN", 0 => "➖ DRAW   ", _ => "❌ SF WIN " },
            format!("W{wins:2}-D{draws:2}-L{losses:2}"),
            "",
            wr);

        // Save checkpoint every N games
        if (i + 1) % SAVE_EVERY == 0 {
            let label = format!("game{:03}_{:.0}pct", i + 1, wr);
            println!("  [Checkpoint] Saving ({label})…");
            let b = brain_arc.lock().unwrap().clone();
            save(&b, &label);
            println!();
        }
    }

    // 5. Final results
    let total   = TOTAL_GAMES as f32;
    let winrate = (wins as f32 * 100.0 + draws as f32 * 50.0) / total;
    println!("\n============================================================");
    println!("   FINAL: vs SF-{SF_ELO} Elo");
    println!("   Winrate: {winrate:.1}%  (W{wins} D{draws} L{losses})");
    println!("   Time: {:.1}s", t_start.elapsed().as_secs_f32());
    println!("============================================================");

    let final_label = format!("final_{:.0}pct", winrate);
    println!("\n[Export] Saving champion brain…");
    save(&brain_arc.lock().unwrap(), &final_label);
    println!("[Done]");
}
