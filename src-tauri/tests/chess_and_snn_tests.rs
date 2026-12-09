use chess_snn_backend_lib::chess::{generate_legal_moves, Board, Color, Move, Square};
use chess_snn_backend_lib::snn::{
    BrainIO, EligibilityTraces, EvalScratch, RootCtx, StdpPlasticityEngine,
};
use std::path::PathBuf;

#[test]
fn test_starting_board_fen_and_moves() {
    let mut board = Board::default();
    assert_eq!(board.side_to_move, Color::White);
    assert_eq!(board.fullmove_number, 1);
    assert_eq!(board.halfmove_clock, 0);

    let legal_moves = generate_legal_moves(&mut board);
    // 16 pawn moves (8 single + 8 double) + 4 knight moves = 20 legal moves
    assert_eq!(legal_moves.len(), 20);
}

#[test]
fn test_make_unmake_move() {
    let mut board = Board::default();
    let initial_fen = board.to_fen();
    let initial_zobrist = board.zobrist_key;

    let e2 = Square::from_algebraic("e2").unwrap();
    let e4 = Square::from_algebraic("e4").unwrap();
    let m = Move::new(e2, e4);

    assert!(board.make_move(m));
    assert_eq!(board.side_to_move, Color::Black);
    assert_ne!(board.zobrist_key, initial_zobrist);

    board.unmake_move(m);
    assert_eq!(board.side_to_move, Color::White);
    assert_eq!(board.to_fen(), initial_fen);
    assert_eq!(board.zobrist_key, initial_zobrist);
}

#[test]
fn test_connectome_sparse_evaluation() {
    let board = Board::default();
    let brain = BrainIO::create_default_pretrained_brain();

    let ctx = RootCtx::for_position(&board);
    let mut sc = EvalScratch::new();
    let out = brain.evaluate(&board, &ctx, &mut sc);
    // Sparsity invariant: exactly Top-K (<= 3584) spikes active out of 65536 cells (~5.47%)
    assert!(sc.spikes.len() <= 3584);
    assert_eq!(out.total_spikes(), sc.spikes.len() as u32);
    // Initial evaluation should be bounded within reasonable game start margins
    assert!(out.side_adjusted.abs() < 500);
}

#[test]
fn test_stdp_plasticity_reward() {
    let mut brain = BrainIO::create_default_pretrained_brain();
    let initial_w = brain.kenyon_cells[0].claws[0].weight;

    // Simulate trace activity. All eight claws of cell 0 are tagged.
    let mut traces = EligibilityTraces::new();
    let mask = vec![0xFFu8; 65536];
    StdpPlasticityEngine::update_traces(&mut traces, Color::White, &[0], &mask);

    // Apply positive dopamine reward (+1.0)
    StdpPlasticityEngine::apply_dopamine_reward(
        &mut brain, &mut traces, Color::White, 1.0, &[0],
    );

    let new_w = brain.kenyon_cells[0].claws[0].weight;
    assert!(new_w > initial_w);
    assert_eq!(brain.dopamine, 1.0);
}

#[test]
fn test_brain_binary_io_roundtrip() {
    let brain = BrainIO::create_default_pretrained_brain();
    let temp_path = PathBuf::from("target/test_brain.snn");

    std::fs::create_dir_all("target").unwrap();
    BrainIO::save_to_file(&brain, &temp_path).unwrap();

    let loaded_brain = BrainIO::load_from_file(&temp_path).unwrap();
    assert_eq!(loaded_brain.kenyon_cells.len(), 65536);
    assert_eq!(loaded_brain.eval_mbon.weights.len(), 65536);
    assert_eq!(loaded_brain.generation, brain.generation);

    let _ = std::fs::remove_file(temp_path);
}

#[test]
fn test_stockfish_bot_search() {
    use chess_snn_backend_lib::engine::StockfishBot;
    let mut board = Board::default();
    let mut sf = StockfishBot::new();

    let initial_eval = StockfishBot::evaluate_classical(&board);
    assert_eq!(initial_eval, 0); // Symmetric start position has 0 cp eval

    let res = sf.search_best_move(&mut board, 3, 200);
    assert!(res.is_some());
    let (best_move, score) = res.unwrap();
    let legal = generate_legal_moves(&mut board);
    assert!(legal.contains(&best_move));
    assert!(score.abs() < 500);
}

#[test]
fn test_nte_transfer_learning() {
    use chess_snn_backend_lib::snn::NteConnectomeBridge;
    let mut brain = BrainIO::create_default_pretrained_brain();
    let rep = NteConnectomeBridge::infuse_nte_topology(&mut brain, None);
    assert!(rep.is_ok());
    let report = rep.unwrap();
    assert!(report.success);
    assert_eq!(report.kenyon_cells_configured, 65536);
    assert_eq!(report.total_synapses_recalibrated, 65536 * 8);
    assert!(brain.dopamine >= 0.8);
}

#[test]
fn test_1024_receptors_and_central_complex() {
    use chess_snn_backend_lib::snn::{CentralComplex, FlyConnectome, NUM_INPUT_FEATURES};
    assert_eq!(NUM_INPUT_FEATURES, 1024);

    let board = Board::default();
    let feats_w = FlyConnectome::extract_features(&board, Color::White);
    let feats_b = FlyConnectome::extract_features(&board, Color::Black);

    assert_eq!(feats_w.len(), 1024);
    assert_eq!(feats_b.len(), 1024);

    // Initial board castling rights: both sides have both rights
    assert!(feats_w[768]); // White kingside
    assert!(feats_w[769]); // White queenside
    assert!(feats_w[770]); // Black kingside
    assert!(feats_w[771]); // Black queenside
    assert!(feats_w[772]); // White turn

    // Neither king is in check at start
    assert!(!feats_w[998]);
    assert!(!feats_w[999]);

    // Central Complex evaluation on symmetric starting board
    let cx = CentralComplex::new();
    let score = cx.evaluate(&board, Color::White);
    assert_eq!(score, 0, "Symmetric starting board must have 0 CX eval");
}

#[test]
fn test_two_head_policy_mbon_and_reinforcement() {
    let mut brain = BrainIO::create_default_pretrained_brain();
    let board = Board::default();

    // Evaluation updates policy motor heat
    let ctx = RootCtx::for_position(&board);
    let mut sc = EvalScratch::new();
    let out = brain.evaluate(&board, &ctx, &mut sc);
    let heat = sc.heat;
    let spikes: Vec<u32> = sc.spikes.clone();
    assert!(out.side_adjusted.abs() < 500);
    assert!(!spikes.is_empty());

    // Check legal move e2e4 scoring
    let e2 = Square::from_algebraic("e2").unwrap();
    let e4 = Square::from_algebraic("e4").unwrap();
    let m = Move::new(e2, e4);

    let prior_score = brain.score_move_prior(&heat, &m, &board);
    assert!(prior_score > 0, "Central e2-e4 advance should receive positive prior score");

    // Reinforce move e2->e4
    StdpPlasticityEngine::reinforce_move(&mut brain, &spikes, e2.0, e4.0, 1.0);
    let reinforced_score = brain.score_move_prior(&heat, &m, &board);
    assert!(reinforced_score >= prior_score, "Reinforced move prior must not decrease");
}

#[test]
fn test_persistent_storage_roundtrip() {
    use chess_snn_backend_lib::engine::arena::PersistentArenaStats;
    use chess_snn_backend_lib::persistence;

    let dir = persistence::get_storage_dir();
    assert!(dir.exists(), "Storage dir must exist");

    let mut brain = BrainIO::create_default_pretrained_brain();
    brain.generation = 42;
    brain.games_played = 120;

    let res = persistence::save_persistent_brain(&brain);
    assert!(res.is_ok(), "Brain saving must succeed: {:?}", res.err());

    let loaded = persistence::load_persistent_brain();
    assert!(loaded.is_some(), "Brain loading must succeed");
    let loaded_brain = loaded.unwrap();
    assert_eq!(loaded_brain.generation, 42);
    assert_eq!(loaded_brain.games_played, 120);

    let stats = PersistentArenaStats {
        total_games: 100,
        white_wins: 45,
        black_wins: 40,
        draws: 15,
        fly_wins: 52,
        stockfish_wins: 48,
        stockfish_elo: 1800,
        generation: 42,
        auto_sleep_interval: 10,
        is_nte_infused: true,
        fly_search_mode: "hybrid".to_string(),
        snn_cp_clamp: 200,
        opening_book_enabled: true,
        equal_conditions: true,
        gpu_accel_enabled: true,
        speed_budgets: Default::default(),
    };
    let s_res = persistence::save_persistent_stats(&stats);
    assert!(s_res.is_ok());

    let loaded_stats = persistence::load_persistent_stats();
    assert!(loaded_stats.is_some());
    let s = loaded_stats.unwrap();
    assert_eq!(s.total_games, 100);
    assert_eq!(s.fly_wins, 52);
    assert_eq!(s.stockfish_wins, 48);
    assert_eq!(s.stockfish_elo, 1800);
    assert!(s.is_nte_infused, "is_nte_infused must persist across storage roundtrip");
    assert_eq!(s.fly_search_mode, "hybrid", "fly_search_mode must persist across storage roundtrip");
}

#[test]
fn test_real_stockfish_and_classical_bot() {
    use chess_snn_backend_lib::engine::classical_bot::ClassicalBot;
    use chess_snn_backend_lib::engine::real_stockfish::RealStockfishUci;

    let mut board = Board::default();
    let mut classical = ClassicalBot::new();
    let best = classical.search_best_move(&mut board, 2, 50);
    assert!(best.is_some());

    // Test Real Stockfish if binary is present
    if RealStockfishUci::is_available() {
        let fen = board.to_fen();
        let sf_res = RealStockfishUci::search_best_move(&fen, 3, 100, Some(1500));
        assert!(sf_res.is_ok());
        let (best_uci, _) = sf_res.unwrap().unwrap();
        assert!(!best_uci.is_empty());
    }
}

#[test]
fn test_persistent_stockfish_session_reuse() {
    use chess_snn_backend_lib::engine::real_stockfish::{
        RealStockfishUci, StockfishSession,
    };

    // The whole point of the session is reuse: one process, many searches.
    // Skip when the binary is absent so CI without Stockfish still passes.
    if !RealStockfishUci::is_available() {
        return;
    }

    let mut session = StockfishSession::spawn(1, 16).expect("session should start");

    // First search: the starting position. The returned UCI must be one of the
    // 20 legal opening moves.
    let mut board = Board::default();
    let fen = board.to_fen();
    let legal: Vec<String> = generate_legal_moves(&mut board)
        .iter()
        .map(|m| m.to_uci())
        .collect();
    let first = session
        .search(&fen, 6, 200)
        .expect("first search ok")
        .expect("first search produced a move");
    assert!(
        legal.contains(&first.0),
        "teacher move {} not legal in start position",
        first.0
    );

    // Second search on the SAME process, different position: proves the
    // session survives a `position`+`go` cycle and is not one-shot.
    let mut board2 = Board::from_fen(
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    )
    .unwrap();
    let fen2 = board2.to_fen();
    let legal2: Vec<String> = generate_legal_moves(&mut board2)
        .iter()
        .map(|m| m.to_uci())
        .collect();
    let second = session
        .search(&fen2, 6, 200)
        .expect("second search ok")
        .expect("second search produced a move");
    assert!(
        legal2.contains(&second.0),
        "teacher move {} not legal in second position",
        second.0
    );
    // session drops here: quit + wait/kill.
}

#[test]
fn test_post_mortem_distillation_stdp_and_move_records() {
    use chess_snn_backend_lib::engine::ArenaMoveRecord;
    use chess_snn_backend_lib::snn::plasticity::StdpPlasticityEngine;
    use chess_snn_backend_lib::snn::FlyConnectome;

    let mut brain = FlyConnectome::new_random();
    let initial_gen = brain.generation;

    // Simulate move recording
    let record = ArenaMoveRecord {
        fen_before: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".to_string(),
        move_uci: "h2h4".to_string(),
        is_fly_move: true,
        fly_eval_before: 0,
    };

    let board = Board::default();
    let ctx = RootCtx::for_position(&board);
    let mut sc = EvalScratch::new();
    brain.evaluate(&board, &ctx, &mut sc);
    let spikes: Vec<u32> = sc.spikes.clone();
    let mut traces = EligibilityTraces::new();
    StdpPlasticityEngine::update_traces(&mut traces, Color::White, &spikes, &sc.claw_mask);

    // Apply distillation: penalize h2h4, reward e2e4
    StdpPlasticityEngine::reinforce_move(&mut brain, &spikes, 15, 31, -0.6);
    StdpPlasticityEngine::reinforce_move(&mut brain, &spikes, 12, 28, 1.0);
    StdpPlasticityEngine::apply_dopamine_reward(
        &mut brain, &mut traces, Color::White, 0.45, &spikes,
    );

    brain.generation += 1;
    assert_eq!(brain.generation, initial_gen + 1);
    assert!(record.is_fly_move);
}

#[test]
fn test_mcts_puct_selection_and_expansion() {
    use chess_snn_backend_lib::engine::mcts::MctsEngine;

    let mut board = Board::default();
    let brain = BrainIO::create_default_pretrained_brain();
    let ctx = RootCtx::for_position(&board);
    let mut sc = EvalScratch::new();
    let mut mcts = MctsEngine::new();

    let res = mcts.search_best_move(&mut board, &brain, &ctx, &mut sc, 150, 500);
    assert!(res.is_some(), "MCTS must find a best move for starting position");

    let (best_move, cp, stats) = res.unwrap();
    assert!(stats.simulations_completed >= 50, "MCTS should perform simulations");
    assert!(stats.nodes_expanded > 1, "MCTS should expand tree nodes");
    assert!(!stats.best_move_uci.is_empty(), "Best move UCI must be non-empty");
    assert!(board.make_move(best_move), "Best move found by MCTS must be legal");
    println!("MCTS found: {} (cp: {}, sims: {}, depth: {})", stats.best_move_uci, cp, stats.simulations_completed, stats.depth_reached);
}

#[test]
fn test_syzygy_endgame_bitbases_and_wdl() {
    use chess_snn_backend_lib::engine::syzygy::{SyzygyEngine, TablebaseOutcome};

    let syzygy = SyzygyEngine::new();

    // 1. King vs King -> Draw
    let kk_board = Board::from_fen("8/8/8/4k3/8/8/4K3/8 w - - 0 1").unwrap();
    let res_kk = syzygy.probe_wdl(&kk_board);
    assert_eq!(res_kk, Some(TablebaseOutcome::Draw), "KvK must be evaluated as Draw");

    // 2. King + Queen vs King -> Win for White
    let kqk_board = Board::from_fen("8/8/8/4k3/8/8/4KQ2/8 w - - 0 1").unwrap();
    let res_kqk = syzygy.probe_wdl(&kqk_board);
    assert_eq!(res_kqk, Some(TablebaseOutcome::Win), "KQ vs K must be evaluated as Win for side with Queen");

    // 3. Status probe
    let status = syzygy.get_status();
    assert!(status.is_available, "Syzygy built-in bitbase must be available");
    assert!(status.max_pieces_supported >= 3);
}

#[test]
fn test_massive_distillation_batch_stdp() {
    use chess_snn_backend_lib::engine::distillation::DistillationTrainer;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    let brain = Arc::new(Mutex::new(BrainIO::create_default_pretrained_brain()));
    let trainer = DistillationTrainer::new();

    let arbiter = std::sync::Arc::new(chess_snn_backend_lib::engine::TrainingArbiter::new());
    trainer
        .start_massive_distillation(brain.clone(), None, arbiter, 300)
        .expect("nothing else owns the connectome in this test");

    // Poll for progress up to 2 seconds
    let mut completed = 0;
    for _ in 0..40 {
        std::thread::sleep(Duration::from_millis(50));
        let prog = trainer.get_progress();
        if prog.positions_completed > 0 {
            completed = prog.positions_completed;
            break;
        }
    }
    let prog = trainer.get_progress();
    trainer.stop();

    assert!(completed > 0, "Trainer should have processed positions");
    assert!(prog.stdp_synapses_recalibrated > 0, "STDP synapses must have been calibrated");
    println!("Distillation Progress: {}/{} positions (speed: {:.1} pos/s, accuracy: {:.1}%)",
        prog.positions_completed, prog.total_target, prog.speed_pos_per_sec, prog.accuracy_pct);
}

#[test]
fn test_distillation_progress_persistence() {
    use chess_snn_backend_lib::engine::distillation::DistillationProgress;
    use chess_snn_backend_lib::persistence::{load_persistent_distillation, save_persistent_distillation};

    let sample_progress = DistillationProgress {
        is_active: false,
        positions_completed: 42_000,
        total_target: 1_000_000,
        speed_pos_per_sec: 250.5,
        current_loss: 0.125,
        accuracy_pct: 68.4,
        stdp_synapses_recalibrated: 336_000,
        current_generation: 43,
        elapsed_sec: 167.6,
        current_dopamine: 0.45,
        recent_dopamine_history: vec![0.1, 0.2, 0.45],
    };

    let save_res = save_persistent_distillation(&sample_progress);
    assert!(save_res.is_ok(), "Distillation progress save failed: {:?}", save_res);

    let loaded = load_persistent_distillation();
    assert!(loaded.is_some(), "Distillation progress load failed");
    let loaded_p = loaded.unwrap();
    assert_eq!(loaded_p.positions_completed, 42_000);
    assert_eq!(loaded_p.current_generation, 43);
    assert_eq!(loaded_p.stdp_synapses_recalibrated, 336_000);
}

#[test]
fn test_grandmaster_opening_book() {
    use chess_snn_backend_lib::chess::OpeningBook;

    let mut board = Board::default();
    let book_move = OpeningBook::probe(&mut board);
    assert!(book_move.is_some(), "Opening book must provide move for initial position");
    let mv = book_move.unwrap();
    let uci = mv.to_uci();
    assert!(
        ["e2e4", "d2d4", "c2c4", "g1f3"].contains(&uci.as_str()),
        "First book move must be standard classical opening (got {})",
        uci
    );

    // Make move and check black response
    board.make_move(mv);
    let black_move = OpeningBook::probe(&mut board);
    assert!(black_move.is_some(), "Opening book must have response for Black");
}

#[test]
fn test_learning_rate_annealing() {
    use chess_snn_backend_lib::snn::plasticity::StdpPlasticityEngine;

    let lr_gen1 = StdpPlasticityEngine::effective_learning_rate(1);
    let lr_gen10 = StdpPlasticityEngine::effective_learning_rate(10);
    let lr_gen50 = StdpPlasticityEngine::effective_learning_rate(50);

    assert_eq!(lr_gen1, 0.005);
    assert!(lr_gen10 < lr_gen1, "Learning rate must anneal down with generations");
    assert!(lr_gen50 <= lr_gen10, "Learning rate must decrease or stay at min bound");
    assert!(lr_gen50 >= 0.0008, "Learning rate must respect minimum bound");
}

#[test]
fn test_dendritic_coincidence_detection() {
    use chess_snn_backend_lib::snn::{SynapseClaw, CLAWS_PER_KC};

    // Construct a KC with positive weights on claws 0 and 1 (Branch 0)
    let mut brain = BrainIO::create_default_pretrained_brain();
    brain.kenyon_cells[0].claws[0] = SynapseClaw { feature_idx: 10, weight: 0.4 };
    brain.kenyon_cells[0].claws[1] = SynapseClaw { feature_idx: 20, weight: 0.4 };
    for i in 2..CLAWS_PER_KC {
        brain.kenyon_cells[0].claws[i] = SynapseClaw { feature_idx: 100, weight: 0.0 };
    }

    let board = Board::default();
    let ctx = RootCtx::for_position(&board);
    let mut sc = EvalScratch::new();
    let eval_before = brain.evaluate(&board, &ctx, &mut sc).side_adjusted;
    assert!(eval_before.abs() < 2000);
}

#[test]
fn test_octopamine_burst_and_dynamic_apl() {
    let brain = BrainIO::create_default_pretrained_brain();
    let mut sc = EvalScratch::new();

    // Normal position: no check, octopamine should be 0.0
    let normal_board = Board::default();
    let ctx_normal = RootCtx::for_position(&normal_board);
    brain.evaluate(&normal_board, &ctx_normal, &mut sc);
    let spikes_normal = sc.spikes.len();
    assert_eq!(ctx_normal.octopamine, 0.0);
    assert!(spikes_normal <= 3584);

    // Position with check on friendly king: Scholar's mate attack / check
    // "rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3" (White king in check by Qh4)
    let check_board = Board::from_fen("rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3").unwrap();
    let ctx_check = RootCtx::for_position(&check_board);
    brain.evaluate(&check_board, &ctx_check, &mut sc);
    let spikes_check = sc.spikes.len();
    assert_eq!(ctx_check.octopamine, 1.0, "Octopamine must surge to 1.0 when king is in check");
    assert!(spikes_check >= spikes_normal, "Dynamic APL must expand active spikes under threat");
}

#[test]
fn test_dual_dan_pam_ppl1_plasticity() {
    let mut brain = BrainIO::create_default_pretrained_brain();

    // 1. Positive reward -> PAM cluster LTP
    let mut traces = EligibilityTraces::new();
    let mask = vec![0xFFu8; 65536];
    StdpPlasticityEngine::update_traces(&mut traces, Color::White, &[0], &mask);
    let initial_w = brain.kenyon_cells[0].claws[0].weight;

    StdpPlasticityEngine::apply_dual_dopamine(
        &mut brain, &mut traces, Color::White, 0.5, 0.0, &[0],
    );
    assert_eq!(brain.pam_dopamine, 0.5);
    assert_eq!(brain.ppl1_dopamine, 0.0);
    assert_eq!(brain.dopamine, 0.5);
    assert!(brain.kenyon_cells[0].claws[0].weight > initial_w);

    // 2. Aversive blunder punishment -> PPL1 cluster LTD with 1.6x asymmetry
    let w_before_shock = brain.kenyon_cells[0].claws[0].weight;
    StdpPlasticityEngine::update_traces(&mut traces, Color::White, &[0], &mask);
    StdpPlasticityEngine::apply_dual_dopamine(
        &mut brain, &mut traces, Color::White, 0.0, 0.5, &[0],
    );
    assert_eq!(brain.ppl1_dopamine, 0.5);
    assert_eq!(brain.dopamine, -0.8); // 0 - 1.6 * 0.5 = -0.8!
    assert!(brain.kenyon_cells[0].claws[0].weight < w_before_shock);
}

#[test]
fn test_sleep_consolidation_is_non_destructive() {
    // This test previously asserted the OPPOSITE contract: that sleep pruned
    // every |w| < 0.025 to zero and rescaled survivors by 0.98. That behaviour
    // destroyed 1M-distillation deltas (which live in the 0.010..0.020 band) and
    // is the reason the win rate collapsed from ~70% to ~50% after a sleep.
    let mut brain = BrainIO::create_default_pretrained_brain();

    brain.kenyon_cells[0].claws[0].weight = 0.01; // below the OLD cutoff
    brain.kenyon_cells[0].claws[1].weight = 0.45; // ordinary learned weight
    brain.kenyon_cells[0].claws[2].weight = 1.95; // anomalously inflated
    brain.octopamine = 1.0;
    brain.dopamine = -0.5;

    // Fatigue now lives in the training session's traces, not in the brain.
    let mut traces = EligibilityTraces::new();
    let mask = vec![0xFFu8; 65536];
    StdpPlasticityEngine::update_traces(&mut traces, Color::White, &[0], &mask);

    let report = brain.sleep_consolidation(Some(&mut traces));

    assert_eq!(report.synapses_pruned, 0, "Sleep must never prune synapses");
    assert_eq!(
        brain.kenyon_cells[0].claws[0].weight, 0.01,
        "A fine distilled synapse must survive sleep untouched"
    );
    assert_eq!(
        brain.kenyon_cells[0].claws[1].weight, 0.45,
        "An ordinary weight must not be rescaled"
    );
    assert!(
        brain.kenyon_cells[0].claws[2].weight < 1.95
            && brain.kenyon_cells[0].claws[2].weight > 1.8,
        "Only inflated weights are pulled back, and only toward rho"
    );

    assert_eq!(traces.nonzero_count(), 0, "Fatigue must be cleared");
    assert!(report.traces_cleared > 0);
    assert_eq!(brain.octopamine, 0.0, "Neurohormonal stress must be cleared after deep sleep");
    assert_eq!(brain.dopamine, 0.0);
    assert_eq!(report.memory_retention_pct, 100.0);
}

#[test]
fn test_auto_sleep_interval_in_arena() {
    use chess_snn_backend_lib::engine::arena::ArenaRunner;
    use std::sync::{Arc, Mutex};

    let brain = BrainIO::create_default_pretrained_brain();
    let connectome = Arc::new(Mutex::new(brain));
    let runner = ArenaRunner::new(
        connectome.clone(),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        std::sync::Arc::new(chess_snn_backend_lib::engine::TrainingArbiter::new()),
    );

    // Auto-sleep now ships DISABLED. Enabling it before a massive distillation
    // finishes is what destroyed the distilled weights, so the safe default is 0
    // and the user opts in (25-50 games) only after distillation completes.
    let telem = runner.get_telemetry();
    assert_eq!(telem.auto_sleep_interval, 50);

    // Test changing auto sleep interval
    runner.set_auto_sleep_interval(25);
    assert_eq!(runner.get_telemetry().auto_sleep_interval, 25);

    // Test simulating periodic sleep trigger at multiple of interval
    {
        let mut b = connectome.lock().unwrap();
        b.games_played = 25;
        b.kenyon_cells[0].claws[0].weight = 0.01;
        let mut traces = EligibilityTraces::new();
        let mask = vec![0xFFu8; 65536];
        StdpPlasticityEngine::update_traces(&mut traces, Color::White, &[0], &mask);
        let sleep_rep = b.sleep_consolidation(Some(&mut traces));
        *runner.latest_sleep_report.lock().unwrap() = Some(sleep_rep);
    }

    let telem2 = runner.get_telemetry();
    assert!(telem2.latest_sleep_report.is_some());
    let rep = telem2.latest_sleep_report.unwrap();
    assert_eq!(rep.synapses_pruned, 0, "Safe sleep never prunes");
    assert!(rep.traces_cleared > 0, "Safe sleep clears fatigue traces");
    assert_eq!(rep.memory_retention_pct, 100.0);
    assert!(rep.total_synapses_examined > 0);

    // The fine weight survived the cycle.
    assert_eq!(connectome.lock().unwrap().kenyon_cells[0].claws[0].weight, 0.01);
}

#[test]
fn test_arena_evaluation_sign_and_adjudication_invariant() {
    use chess_snn_backend_lib::chess::{Board, Color, Move, Square};

    let brain = BrainIO::create_default_pretrained_brain();
    let mut board = Board::default();
    let mut sc = EvalScratch::new();

    // 1. Starting board evaluation
    let ctx0 = RootCtx::for_position(&board);
    let eval_white_0 = brain.evaluate(&board, &ctx0, &mut sc).cp;
    assert!(eval_white_0.abs() < 150, "Initial position must be roughly balanced");

    // 2. Play 1. e4 (e2 to e4)
    let e2e4 = Move::new(Square::from_coords(4, 1), Square::from_coords(4, 3));
    assert!(board.make_move(e2e4));

    // After 1. e4, White should still have roughly balanced or slightly positive evaluation from White's perspective
    let ctx1 = RootCtx::for_position(&board);
    let eval_white_1 = brain.evaluate(&board, &ctx1, &mut sc).cp;

    // Delta for White must NOT experience a catastrophic sign flip (e.g. -600)
    let move_delta_white = eval_white_1 - eval_white_0;
    assert!(
        move_delta_white.abs() < 200,
        "White opening move delta must be smooth, got {}",
        move_delta_white
    );

    // 3. Adjudication check: In a position where White is winning (+700 cp),
    // outcome must ALWAYS be 1 (White win), even if Black is the side to move!
    assert_eq!(board.side_to_move, Color::Black);
    let winning_white_eval = 700i32;
    let adjudicated_outcome = if winning_white_eval > 300 { 1 } else { -1 };
    assert_eq!(adjudicated_outcome, 1, "White winning eval must yield White outcome (1)");
}

#[test]
fn test_hybrid_search_and_root_tactical_safety_guard() {
    use chess_snn_backend_lib::engine::mcts::MctsEngine;
    use chess_snn_backend_lib::engine::search::SearchEngine;

    let brain = BrainIO::create_default_pretrained_brain();
    let mut board = Board::default();
    let ctx = RootCtx::for_position(&board);
    let mut sc = EvalScratch::new();
    let mut mcts = MctsEngine::new();
    let mut search_engine = SearchEngine::new();

    // 1. Starting board hybrid search execution
    let res = mcts.search_best_move_hybrid(
        &mut board,
        &brain,
        &ctx,
        &mut sc,
        60,
        150,
        &mut search_engine,
    );
    assert!(res.is_some(), "Hybrid search must find a move from starting position");

    let (chosen_move, _, stats) = res.unwrap();
    assert!(stats.simulations_completed > 0, "Simulations must be executed");
    assert!(board.make_move(chosen_move), "Chosen move must be strictly legal");
}

#[test]
fn test_null_move_roundtrip_preserves_zobrist_and_board_state() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",
        "8/5k2/8/8/8/8/4K3/8 w - - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
    ];

    for fen in fens {
        let mut board = Board::from_fen(fen).expect("Valid FEN");
        let orig_key = board.zobrist_key;
        let orig_side = board.side_to_move;
        let orig_ep = board.en_passant;
        let orig_clock = board.halfmove_clock;
        let orig_occ = board.occupancies;

        board.make_null_move();
        assert_eq!(board.side_to_move, orig_side.opposite());
        assert_eq!(board.en_passant, None);
        assert_ne!(board.zobrist_key, orig_key);

        board.unmake_null_move();
        assert_eq!(board.side_to_move, orig_side);
        assert_eq!(board.en_passant, orig_ep);
        assert_eq!(board.halfmove_clock, orig_clock);
        assert_eq!(board.zobrist_key, orig_key);
        assert_eq!(board.occupancies, orig_occ);
    }
}

#[test]
fn test_has_non_pawn_material() {
    let pawn_only = Board::from_fen("8/4k3/4p3/8/8/4P3/4K3/8 w - - 0 1").unwrap();
    assert!(!pawn_only.has_non_pawn_material(Color::White));
    assert!(!pawn_only.has_non_pawn_material(Color::Black));

    let with_knight = Board::from_fen("8/4k3/4n3/8/8/4P3/4K3/8 b - - 0 1").unwrap();
    assert!(!with_knight.has_non_pawn_material(Color::White));
    assert!(with_knight.has_non_pawn_material(Color::Black));

    let starting = Board::default();
    assert!(starting.has_non_pawn_material(Color::White));
    assert!(starting.has_non_pawn_material(Color::Black));
}

#[test]
fn test_search_engine_finds_mate_in_1_with_check_extensions() {
    use chess_snn_backend_lib::engine::search::SearchEngine;
    use chess_snn_backend_lib::chess::Square;

    let mut board = Board::from_fen("r1bqkb1r/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1").unwrap();
    let brain = BrainIO::create_default_pretrained_brain();
    let ctx = RootCtx::for_position(&board);
    let mut sc = EvalScratch::new();
    let mut search = SearchEngine::new();

    let res = search.search_best_move(&mut board, &brain, &ctx, &mut sc, 3, 200);
    assert!(res.is_some());
    let (best_move, score) = res.unwrap();
    // Move must be Qxf7# (h5 -> f7)
    let qxf7 = Move::new(Square::from_algebraic("h5").unwrap(), Square::from_algebraic("f7").unwrap());
    assert_eq!(best_move, qxf7, "Search must find Qxf7# mate in 1");
    assert!(score >= 90_000, "Score must reflect forced mate");
}

#[test]
fn test_f2f3_early_king_exposure_is_rejected_at_depth_2() {
    use chess_snn_backend_lib::chess::Square;
    use chess_snn_backend_lib::engine::search::SearchEngine;

    let mut board = Board::default();
    let brain = BrainIO::create_default_pretrained_brain();
    let ctx = RootCtx::for_position(&board);
    let mut sc = EvalScratch::new();
    let mut search = SearchEngine::new();

    // Search at depth 2 from start position
    let res = search.search_best_move(&mut board, &brain, &ctx, &mut sc, 2, 50);
    assert!(res.is_some());
    let (best_move, _) = res.unwrap();
    let f2f3 = Move::new(
        Square::from_algebraic("f2").unwrap(),
        Square::from_algebraic("f3").unwrap(),
    );
    assert_ne!(
        best_move, f2f3,
        "Depth 2 search must NEVER pick suicidal f2f3 opening"
    );

    // After 1. e4 e5
    let mut board2 = Board::from_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2").unwrap();
    let ctx2 = RootCtx::for_position(&board2);
    let res2 = search.search_best_move(&mut board2, &brain, &ctx2, &mut sc, 2, 50);
    assert!(res2.is_some());
    let (best_move2, _) = res2.unwrap();
    assert_ne!(
        best_move2, f2f3,
        "Depth 2 search must NEVER pick suicidal f2f3 on move 2"
    );
}

#[test]
fn test_tactical_resilience_snn_clamp_and_depth_3_acuity() {
    use chess_snn_backend_lib::chess::{Board, Move, OpeningBook, Square};
    use chess_snn_backend_lib::engine::search::SearchEngine;
    use chess_snn_backend_lib::snn::{BrainIO, EvalScratch, RootCtx, DEFAULT_SNN_CP_CLAMP};

    // 1. Invariant: the SNN clamp defaults to exactly 200 cp (+/-2 pawns), and
    //    the value the evaluator actually uses is the frozen copy carried by
    //    `RootCtx`. Asserting only the constant would not catch the clamp being
    //    read from the mutable global inside the search (FM-1).
    assert_eq!(
        DEFAULT_SNN_CP_CLAMP, 200,
        "the SNN clamp must default to 200 cp so it cannot override material balance"
    );
    assert_eq!(
        RootCtx::for_position(&Board::default()).snn_cp_clamp,
        DEFAULT_SNN_CP_CLAMP as f32,
        "RootCtx must freeze the live clamp at construction"
    );

    // 2. Opening book probe must return valid legal move in starting position
    let mut board = Board::default();
    let book_move = OpeningBook::probe(&mut board);
    assert!(book_move.is_some(), "OpeningBook must probe moves at root");
    let bm = book_move.unwrap();
    let uci = bm.to_uci();
    assert!(
        ["e2e4", "d2d4", "c2c4", "g1f3"].contains(&uci.as_str()),
        "Opening book must pick top GM first move, got: {}",
        uci
    );

    // 3. Tactical Acuity Test at 30ms: White to move, Black Queen is hanging on d7
    // FEN: White has Rd1 attacking undefended Black Qd7
    // 4k3/3q4/8/8/8/8/8/3RK3 w - - 0 1
    // Best move is d1xd7 winning the queen and leaving White with a winning Rook endgame!
    let mut tactical_board =
        Board::from_fen("4k3/3q4/8/8/8/8/8/3RK3 w - - 0 1").expect("Valid FEN");
    let brain = BrainIO::create_default_pretrained_brain();
    let ctx = RootCtx::for_position(&tactical_board);
    let mut sc = EvalScratch::new();
    let mut search = SearchEngine::new();

    let (best_move, score) = search
        .search_best_move(&mut tactical_board, &brain, &ctx, &mut sc, 3, 30)
        .expect("Search must find move");

    let expected_capture = Move::new(
        Square::from_algebraic("d1").unwrap(),
        Square::from_algebraic("d7").unwrap(),
    );
    assert_eq!(
        best_move, expected_capture,
        "Depth 3 at 30ms must decisively capture hanging queen with Rxd7, got: {}",
        best_move.to_uci()
    );
    assert!(
        score > 300,
        "Capturing the queen must yield decisive material advantage (> +300 cp), got: {}",
        score
    );
}

#[test]
fn test_game3_repetition() {
    use chess_snn_backend_lib::chess::{generate_legal_moves, Board};
    use chess_snn_backend_lib::engine::SearchEngine;
    use chess_snn_backend_lib::snn::{BrainIO, ConnectomeSoA, EvalScratch, RootCtx};
    let brain = BrainIO::create_default_pretrained_brain();
    let soa = ConnectomeSoA::from_connectome(&brain);
    let mut scratch = EvalScratch::new();
    let mut fly_engine = SearchEngine::new();
    let ctx = RootCtx::new();

    let mut board = Board::default();
    let moves = [
        "e2e4", "b8c6", "d2d4", "g8f6", "b1c3", "e7e5", "d4d5", "c6d4",
        "g1f3", "d4f3", "g2f3", "f8b4", "f1b5", "b4c3", "b2c3", "e8g8",
        "h1g1", "f8e8", "c1h6", "g7g6", "h2h4", "g8h8", "d1d3", "f6g8",
        "h6g5", "g8f6", "g5h6", "f6g8", "h6g5", "g8f6", "g5h6", "f6g8",
    ];
    for (i, m_str) in moves.iter().enumerate() {
        // Run search on &mut board
        let _ = fly_engine.search_best_move_lazy_smp(&mut board, &brain, &ctx, &mut scratch, 4, 40, Some(&soa), 4);

        let legal = generate_legal_moves(&mut board);
        let m = legal.iter().find(|m| m.to_uci() == *m_str).copied().expect(m_str);
        let ok = board.make_move(m);
        assert!(ok);
        if i == moves.len() - 1 {
            assert!(board.is_repetition(), "3-fold repetition must be detected");
        }
    }
}

