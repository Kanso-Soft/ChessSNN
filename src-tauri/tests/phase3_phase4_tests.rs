use chess_snn_backend_lib::chess::{Board, Color, Move, Square};
use chess_snn_backend_lib::engine::mcts::MctsEngine;
use chess_snn_backend_lib::engine::search::SearchEngine;
use chess_snn_backend_lib::engine::selfplay::Actor;
use chess_snn_backend_lib::engine::SelfPlayConfig;
use chess_snn_backend_lib::snn::central_complex::{CentralComplex, PawnSkeletonType};
use chess_snn_backend_lib::snn::{BrainIO, ConnectomeSoA, EvalScratch, FlyConnectome, RootCtx};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::sync::atomic::AtomicBool;

const TEST_SEED: u64 = 0x00C0_FFEE_D1CE;

fn test_brain() -> FlyConnectome {
    BrainIO::create_default_pretrained_brain_seeded(TEST_SEED)
}

#[test]
fn test_soa_mcts_search_consistency() {
    let brain = test_brain();
    let soa = ConnectomeSoA::from_connectome(&brain);
    let mut board1 = Board::default();
    let mut board2 = Board::default();
    let ctx1 = RootCtx::for_position(&board1);
    let ctx2 = RootCtx::for_position(&board2);
    let mut sc1 = EvalScratch::new();
    let mut sc2 = EvalScratch::new();
    let mut mcts1 = MctsEngine::new();
    let mut mcts2 = MctsEngine::new();

    // Search with SoA acceleration
    let res_soa = mcts1.search_best_move_with_soa(&mut board1, &brain, &ctx1, &mut sc1, 30, 1000, Some(&soa));
    assert!(res_soa.is_some(), "MCTS with SoA should find a move");
    let (best_move_soa, score_soa, stats_soa) = res_soa.unwrap();
    assert!(score_soa.abs() < 100000);
    assert!(stats_soa.simulations_completed > 0);

    // Search without SoA acceleration (fallback path)
    let res_std = mcts2.search_best_move(&mut board2, &brain, &ctx2, &mut sc2, 30, 1000);
    assert!(res_std.is_some(), "MCTS fallback should find a move");
    let (best_move_std, score_std, stats_std) = res_std.unwrap();
    assert!(score_std.abs() < 100000);
    assert!(stats_std.simulations_completed > 0);

    assert!(board1.make_move(best_move_soa));
    assert!(board2.make_move(best_move_std));
}

#[test]
fn test_soa_alphabeta_search_consistency() {
    let brain = test_brain();
    let soa = ConnectomeSoA::from_connectome(&brain);
    let mut board1 = Board::default();
    let mut board2 = Board::default();
    let mut engine = SearchEngine::new();
    let ctx1 = RootCtx::for_position(&board1);
    let ctx2 = RootCtx::for_position(&board2);
    let mut sc1 = EvalScratch::new();
    let mut sc2 = EvalScratch::new();

    let best_soa = engine.search_best_move_with_soa(&mut board1, &brain, &ctx1, &mut sc1, 2, 5000, Some(&soa));
    let best_std = engine.search_best_move(&mut board2, &brain, &ctx2, &mut sc2, 2, 5000);

    assert!(best_soa.is_some());
    assert!(best_std.is_some());
    let (mv_soa, score_soa) = best_soa.unwrap();
    let (mv_std, score_std) = best_std.unwrap();

    assert_eq!(mv_soa, mv_std);
    assert_eq!(score_soa, score_std);
}

#[test]
fn test_selfplay_with_soa_accrues_credit_in_ledger() {
    let brain = test_brain();
    let soa = ConnectomeSoA::from_connectome(&brain);
    let mut actor = Actor::new();
    let mut rng = StdRng::seed_from_u64(1);
    let running = AtomicBool::new(true);
    let paused = AtomicBool::new(false);

    let cfg = SelfPlayConfig {
        num_workers: 1,
        sims_per_move: 10,
        time_per_move_ms: 0,
        max_plies: 6,
        batch_games: 1,
        temperature_plies: 4,
        adjudicate_quiet_plies: 6,
        adjudicate_material_plies: 4,
        ..Default::default()
    }
    .sanitised();

    let summary = actor
        .play_game_with_soa(&brain, Some(&soa), &cfg, &mut rng, &running, &paused)
        .expect("Actor should complete game");

    assert!(summary.plies > 0);
    assert_eq!(actor.ledger.games(), 1);
    assert!(actor.ledger.plies() > 0, "Plies must be tagged into the ledger");
    assert!(actor.ledger.gradient_norm() > 0.0, "Finished game must leave non-zero gradient");
}

#[test]
fn test_central_complex_symmetric_starting_position() {
    let board = Board::default();
    let cx = CentralComplex::new();

    let score = cx.evaluate(&board, Color::White);
    assert_eq!(score, 0, "Starting position must evaluate to exact zero for symmetry");

    // Check heading wedges symmetry across White vs Black files
    let ring = cx.compute_ring_state(&board);
    for f in 0..8 {
        let diff = (ring.eb_wedges[f] - ring.eb_wedges[8 + f]).abs();
        assert!(diff < 1e-4, "White and Black file wedges must be symmetric: wedge[{}] vs wedge[{}]", f, 8 + f);
    }
}

#[test]
fn test_central_complex_pawn_skeleton_classification() {
    // 1. Open center: d-file completely open
    let open_board = Board::from_fen("rnbqkbnr/ppp2ppp/8/8/8/8/PPP2PPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let skel_open = CentralComplex::classify_pawn_skeleton(&open_board);
    assert_eq!(skel_open, PawnSkeletonType::OpenCenter);

    // 2. Closed French/Caro center: White e5 + d4 against Black e6 + d5
    let french_board = Board::from_fen("rnbqkbnr/ppp2ppp/4p3/3pP3/3P4/8/PPP2PPP/RNBQKBNR b KQkq - 0 3").unwrap();
    let skel_french = CentralComplex::classify_pawn_skeleton(&french_board);
    assert_eq!(skel_french, PawnSkeletonType::ClosedFrenchCaro);

    // 3. Kings Indian center: White c4 + d5 + e4 vs Black d6 + e5
    let kid_board = Board::from_fen("rnbq1rk1/ppp2pbp/3p1np1/3Pp3/2P1P3/2N5/PP3PPP/R1BQKBNR w KQ - 0 7").unwrap();
    let skel_kid = CentralComplex::classify_pawn_skeleton(&kid_board);
    assert_eq!(skel_kid, PawnSkeletonType::KingsIndian);

    // 4. Endgame Passed pawn
    let passed_board = Board::from_fen("8/8/P7/8/8/8/8/k6K w - - 0 1").unwrap();
    let skel_passed = CentralComplex::classify_pawn_skeleton(&passed_board);
    assert_eq!(skel_passed, PawnSkeletonType::EndgamePassed);
}

#[test]
fn test_central_complex_heading_guidance_bias() {
    let board = Board::default();
    let cx = CentralComplex::new();

    // In starting position, e2-e4 is a central advance move
    let e2e4 = Move::new(
        Square::from_algebraic("e2").unwrap(),
        Square::from_algebraic("e4").unwrap(),
    );

    let bonus = cx.score_move_guidance(&e2e4, &board);
    // Central pawn advance aligns with heading wedges
    assert!(bonus >= 0, "Central pawn advance should receive non-negative heading guidance");
}

#[test]
fn test_central_complex_ring_convergence_bounded() {
    let cx = CentralComplex::new();
    let boards = [
        Board::default(),
        Board::from_fen("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2").unwrap(),
        Board::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4").unwrap(),
        Board::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap(),
    ];

    for b in &boards {
        let convergence = cx.evaluate_ring_convergence(b, Color::White);
        assert!(convergence >= -6 && convergence <= 6, "Ring convergence must be bounded in [-6, 6] cp, got {}", convergence);
    }
}
