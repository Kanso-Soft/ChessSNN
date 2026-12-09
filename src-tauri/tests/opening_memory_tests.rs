//! Level 3: the engine writing its own opening repertoire into the Central
//! Complex ring memory.
//!
//! These are end-to-end tests: they check that the loop actually closes, not
//! just that the data structure behaves.

use chess_snn_backend_lib::chess::{generate_legal_moves, Board, Color, Move, Square};
use chess_snn_backend_lib::engine::selfplay::ledger::OPENING_CREDIT_DISCOUNT;
use chess_snn_backend_lib::engine::selfplay::{Actor, CreditLedger};
use chess_snn_backend_lib::engine::{SelfPlayConfig, SelfPlayRunner, TrainingArbiter, TrainingOwner};
use chess_snn_backend_lib::snn::central_complex::PawnSkeletonType;
use chess_snn_backend_lib::snn::opening_memory::{pack_move, RING_PRIOR_LIMIT};
use chess_snn_backend_lib::snn::{
    BrainIO, CentralComplex, EvalScratch, FlyConnectome, OpeningEvent, RootCtx,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

const SEED: u64 = 0x00C0_FFEE_D1CE;

fn brain() -> FlyConnectome {
    BrainIO::create_default_pretrained_brain_seeded(SEED)
}

fn fast_config() -> SelfPlayConfig {
    SelfPlayConfig {
        num_workers: 2,
        sims_per_move: 10,
        time_per_move_ms: 0,
        max_plies: 40,
        batch_games: 1,
        temperature_plies: 8,
        adjudicate_quiet_plies: 15,
        adjudicate_material_plies: 6,
        adjudicate_material_cp: 300,
        ..Default::default()
    }
    .sanitised()
}

/// A brand-new brain must play exactly as it did before the ring memory
/// existed: an empty repertoire contributes nothing.
#[test]
fn empty_memory_does_not_change_move_priors() {
    let b = brain();
    assert!(b.central_complex.opening_memory.is_empty());

    let mut board = Board::default();
    let mut sc = EvalScratch::new();
    let ctx = RootCtx::for_position(&board);
    b.evaluate(&board, &ctx, &mut sc);
    let heat = sc.heat;

    for m in generate_legal_moves(&mut board) {
        let with_cx = b.central_complex.score_move_guidance(&m, &board);
        // Same call again: deterministic, and with no entries the memory branch
        // is skipped entirely.
        assert_eq!(with_cx, b.central_complex.score_move_guidance(&m, &board));
        // The prior must be finite and unaffected by an empty table.
        assert!(b.score_move_prior(&heat, &m, &board).abs() < 1_000_000);
    }
}

/// Reinforcing a line must actually raise that move's prior in the real
/// scoring path, not just the table's internal weight.
#[test]
fn learned_line_raises_the_move_prior() {
    let mut b = brain();
    let board = Board::default();
    let e2e4 = Move::new(Square(12), Square(28));
    let d2d4 = Move::new(Square(11), Square(27));

    let before_e4 = b.central_complex.score_move_guidance(&e2e4, &board);
    let before_d4 = b.central_complex.score_move_guidance(&d2d4, &board);

    let event = OpeningEvent {
        key: board.zobrist_key,
        packed_move: pack_move(e2e4),
        skeleton: CentralComplex::classify_pawn_skeleton(&board),
        side: Color::White,
    };
    for _ in 0..40 {
        b.central_complex.opening_memory.reinforce(&event, 1.0);
    }

    let after_e4 = b.central_complex.score_move_guidance(&e2e4, &board);
    let after_d4 = b.central_complex.score_move_guidance(&d2d4, &board);

    assert!(
        after_e4 > before_e4,
        "a learned move must gain prior: {} -> {}",
        before_e4,
        after_e4
    );
    assert_eq!(
        after_d4, before_d4,
        "an unrelated move must be untouched by the association"
    );
    assert!(
        after_e4 - before_e4 <= RING_PRIOR_LIMIT,
        "the bonus must stay inside its bound"
    );
}

/// The bonus must never be large enough to outvote material. A learned quiet
/// move must still score far below capturing a queen.
#[test]
fn learned_preference_cannot_outvote_material() {
    let mut b = brain();
    // White to move, can capture a hanging queen on d5 with the c4 bishop.
    let mut board =
        Board::from_fen("rnb1kbnr/ppp1pppp/8/3q4/2B5/8/PPPP1PPP/RNBQK1NR w KQkq - 0 4").unwrap();
    let legal = generate_legal_moves(&mut board);

    let capture = legal
        .iter()
        .copied()
        .find(|m| board.piece_at(m.to).map(|p| p.piece_type.value() >= 900).unwrap_or(false))
        .expect("this position must contain a queen capture");
    let quiet = legal
        .iter()
        .copied()
        .find(|m| board.piece_at(m.to).is_none())
        .expect("this position must contain a quiet move");

    let skeleton = CentralComplex::classify_pawn_skeleton(&board);
    let event = OpeningEvent {
        key: board.zobrist_key,
        packed_move: pack_move(quiet),
        skeleton,
        side: Color::White,
    };
    for _ in 0..200 {
        b.central_complex.opening_memory.reinforce(&event, 1.0);
    }

    let mut sc = EvalScratch::new();
    let ctx = RootCtx::for_position(&board);
    b.evaluate(&board, &ctx, &mut sc);
    let heat = sc.heat;

    let capture_prior = b.score_move_prior(&heat, &capture, &board);
    let quiet_prior = b.score_move_prior(&heat, &quiet, &board);

    assert!(
        capture_prior > quiet_prior,
        "a maximally learned quiet move ({}) must still lose to a queen capture ({})",
        quiet_prior,
        capture_prior
    );
}

/// Ring memory must survive a save/load round trip, or the repertoire is lost
/// on every restart.
#[test]
fn memory_survives_serialisation() {
    let mut b = brain();
    let board = Board::default();
    let mv = Move::new(Square(12), Square(28));
    let event = OpeningEvent {
        key: board.zobrist_key,
        packed_move: pack_move(mv),
        skeleton: CentralComplex::classify_pawn_skeleton(&board),
        side: Color::White,
    };
    for _ in 0..30 {
        b.central_complex.opening_memory.reinforce(&event, 1.0);
    }
    let learned = b
        .central_complex
        .opening_memory
        .preference(board.zobrist_key, mv, CentralComplex::classify_pawn_skeleton(&board));
    assert!(learned > 0.0);

    let json = serde_json::to_string(&b).expect("serialise");
    let restored: FlyConnectome = serde_json::from_str(&json).expect("deserialise");

    assert_eq!(
        restored.central_complex.opening_memory.len(),
        b.central_complex.opening_memory.len()
    );
    assert_eq!(
        restored.central_complex.opening_memory.preference(
            board.zobrist_key,
            mv,
            CentralComplex::classify_pawn_skeleton(&board)
        ),
        learned
    );
}

/// A brain saved before the ring memory existed must still load.
#[test]
fn brains_without_the_field_still_load() {
    let b = brain();
    let mut value = serde_json::to_value(&b).expect("serialise");
    value["central_complex"]
        .as_object_mut()
        .unwrap()
        .remove("opening_memory");

    let restored: FlyConnectome =
        serde_json::from_value(value).expect("a pre-ring-memory brain must still deserialise");
    assert!(restored.central_complex.opening_memory.is_empty());
}

/// The self-play actor must record opening decisions and hand them to the
/// learner, and the learner must write them into the brain.
#[test]
fn self_play_closes_the_opening_learning_loop() {
    let snapshot = brain();
    let cfg = fast_config();
    let mut actor = Actor::new();
    let mut rng = StdRng::seed_from_u64(4);
    let running = AtomicBool::new(true);
    let paused = AtomicBool::new(false);

    // Play until a decisive game shows up; draws teach nothing by design.
    let mut decisive = false;
    for _ in 0..12 {
        let summary = actor
            .play_game(&snapshot, &cfg, &mut rng, &running, &paused)
            .expect("games must complete");
        if summary.result != chess_snn_backend_lib::engine::GameResult::Draw {
            decisive = true;
        }
        if actor.ledger.pending_opening_lines() > 0 {
            break;
        }
    }

    // Not a skip. If the seed stops producing a decisive game the assertions
    // below never run, and this test silently degrades into a no-op that still
    // reports green. A broken harness is a failure, not a reason to pass.
    assert!(
        decisive,
        "harness invariant violated: 12 games from seed 4 produced no decisive \
         result, so the opening-learning loop was never exercised"
    );
    assert!(
        actor.ledger.pending_opening_lines() > 0,
        "a decisive game must queue its opening line"
    );

    let mut trainee = brain();
    assert!(trainee.central_complex.opening_memory.is_empty());

    actor.ledger.apply_to(&mut trainee, cfg.credit_scale);

    assert!(
        !trainee.central_complex.opening_memory.is_empty(),
        "the learner must have written the opening repertoire"
    );
    assert!(trainee.central_complex.opening_memory.updates > 0);
}

/// Ledgers merge their opening lines too, so a Rayon batch does not drop the
/// repertoire of every actor but the first.
#[test]
fn opening_lines_merge_across_actors() {
    let board = Board::default();
    let skeleton = CentralComplex::classify_pawn_skeleton(&board);
    let mk = |from: u8, to: u8| OpeningEvent {
        key: board.zobrist_key,
        packed_move: pack_move(Move::new(Square(from), Square(to))),
        skeleton,
        side: Color::White,
    };

    let mut a = CreditLedger::new();
    a.start_game();
    a.record_opening(mk(12, 28));
    a.close_opening_line(1.0);
    a.end_game();

    let mut b_led = CreditLedger::new();
    b_led.start_game();
    b_led.record_opening(mk(11, 27));
    b_led.close_opening_line(1.0);
    b_led.end_game();

    a.merge(&b_led);
    assert_eq!(a.pending_opening_lines(), 2);

    let mut trainee = brain();
    a.apply_to(&mut trainee, 1.0);

    let mem = &trainee.central_complex.opening_memory;
    assert!(mem.preference(board.zobrist_key, Move::new(Square(12), Square(28)), skeleton) > 0.0);
    assert!(
        mem.preference(board.zobrist_key, Move::new(Square(11), Square(27)), skeleton) > 0.0,
        "the second actor's line must not be dropped by the merge"
    );
}

/// A full self-play session must leave a non-empty repertoire behind.
#[test]
fn self_play_session_builds_a_repertoire() {
    let arbiter = Arc::new(TrainingArbiter::new());
    let trainee = Arc::new(Mutex::new(brain()));
    let runner = SelfPlayRunner::new(trainee.clone(), arbiter.clone());

    runner.start(Some(fast_config())).expect("nothing owns the brain");

    let mut learned = false;
    for _ in 0..400 {
        std::thread::sleep(std::time::Duration::from_millis(50));
        if !trainee
            .lock()
            .unwrap()
            .central_complex
            .opening_memory
            .is_empty()
        {
            learned = true;
            break;
        }
    }
    runner.stop();
    for _ in 0..400 {
        if arbiter.current() == TrainingOwner::Idle {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }

    assert!(
        learned,
        "a running self-play session must write an opening repertoire within 20 s"
    );

    let brain_now = trainee.lock().unwrap();
    let mem = &brain_now.central_complex.opening_memory;
    assert!(mem.updates > 0);
    for e in mem.entries() {
        assert!(e.weight.is_finite() && e.weight.abs() <= 1.0, "weight {}", e.weight);
        assert!(e.visits > 0);
    }
}

/// The discount must actually be applied: the move closest to the result gets
/// the most credit.
#[test]
fn discount_favours_moves_closer_to_the_result() {
    let mut mem = chess_snn_backend_lib::snn::OpeningRingMemory::new();
    let skeleton = PawnSkeletonType::FluidDynamic;
    let line: Vec<OpeningEvent> = (0..6)
        .map(|i| OpeningEvent {
            key: 1000 + i as u64,
            packed_move: pack_move(Move::new(Square(12), Square(28))),
            skeleton,
            side: Color::White,
        })
        .collect();

    for _ in 0..15 {
        mem.reinforce_line(&line, 1.0, OPENING_CREDIT_DISCOUNT);
    }

    let first = mem.preference(1000, Move::new(Square(12), Square(28)), skeleton);
    let last = mem.preference(1005, Move::new(Square(12), Square(28)), skeleton);
    assert!(
        last > first,
        "later opening moves must carry more credit: {} vs {}",
        first,
        last
    );
}
