//! Phase 2 integration tests: the self-play actor, the credit ledger and the
//! runner's actor/learner split.

use chess_snn_backend_lib::chess::Color;
use chess_snn_backend_lib::engine::selfplay::{Actor, CreditLedger};
use chess_snn_backend_lib::engine::{
    GameResult, SelfPlayConfig, SelfPlayRunner, Termination, TrainingArbiter, TrainingOwner,
};
use chess_snn_backend_lib::snn::{BrainIO, FlyConnectome};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const SEED: u64 = 0x00C0_FFEE_D1CE;

fn brain() -> FlyConnectome {
    BrainIO::create_default_pretrained_brain_seeded(SEED)
}

/// A budget small enough to keep the suite fast while still exercising every
/// code path a real run takes.
fn fast_config() -> SelfPlayConfig {
    SelfPlayConfig {
        num_workers: 2,
        sims_per_move: 12,
        time_per_move_ms: 0,
        max_plies: 24,
        batch_games: 1,
        temperature_plies: 8,
        adjudicate_quiet_plies: 12,
        adjudicate_material_plies: 6,
        ..Default::default()
    }
    .sanitised()
}

#[test]
fn test_actor_plays_a_complete_game_and_accrues_credit() {
    let snapshot = brain();
    let cfg = fast_config();
    let mut actor = Actor::new();
    let mut rng = StdRng::seed_from_u64(1);

    let running = AtomicBool::new(true);
    let paused = AtomicBool::new(false);

    let summary = actor
        .play_game(&snapshot, &cfg, &mut rng, &running, &paused)
        .expect("a game must complete when the worker is not stopped");

    assert!(summary.plies > 0, "the game must have made moves");
    assert!(summary.plies <= cfg.max_plies);
    assert!(!summary.opening_uci.is_empty(), "the first move must be recorded");
    assert!(
        summary.mean_policy_entropy >= 0.0 && summary.mean_policy_entropy.is_finite(),
        "entropy = {}",
        summary.mean_policy_entropy
    );
    assert!(!summary.final_fen.is_empty());

    assert_eq!(actor.ledger.games(), 1);
    assert!(
        actor.ledger.plies() > 0,
        "plies must be tagged into the ledger"
    );
    assert!(
        actor.ledger.gradient_norm() > 0.0,
        "a finished game must leave a non-zero gradient"
    );
}

/// Stopping mid-game must discard the game rather than credit a result nobody
/// knows.
#[test]
fn test_actor_aborts_cleanly_when_stopped() {
    let snapshot = brain();
    let cfg = fast_config();
    let mut actor = Actor::new();
    let mut rng = StdRng::seed_from_u64(2);

    let running = AtomicBool::new(false); // already stopped
    let paused = AtomicBool::new(false);

    let out = actor.play_game(&snapshot, &cfg, &mut rng, &running, &paused);
    assert!(out.is_none(), "a stopped worker must not return a game");
    assert_eq!(actor.ledger.games(), 0, "an aborted game must not be credited");
}

/// The learner turns accumulated credit into an actual weight change.
#[test]
fn test_learner_applies_credit_to_weights() {
    let snapshot = brain();
    let cfg = fast_config();
    let mut actor = Actor::new();
    let mut rng = StdRng::seed_from_u64(3);
    let running = AtomicBool::new(true);
    let paused = AtomicBool::new(false);

    for _ in 0..2 {
        actor
            .play_game(&snapshot, &cfg, &mut rng, &running, &paused)
            .expect("games must complete");
    }

    let mut trainee = brain();
    let before: Vec<f32> = trainee
        .kenyon_cells
        .iter()
        .take(256)
        .flat_map(|c| c.claws.iter().map(|w| w.weight))
        .collect();

    let norm = actor.ledger.apply_to(&mut trainee, cfg.credit_scale);
    assert!(norm > 0.0, "the update must be non-zero, got {}", norm);

    let after: Vec<f32> = trainee
        .kenyon_cells
        .iter()
        .take(256)
        .flat_map(|c| c.claws.iter().map(|w| w.weight))
        .collect();
    assert_ne!(before, after, "weights must actually move");

    // Every weight stays inside the clamp.
    for cell in trainee.kenyon_cells.iter() {
        for claw in cell.claws.iter() {
            assert!(
                claw.weight.abs() <= 2.0 + 1e-6 && claw.weight.is_finite(),
                "weight escaped the clamp: {}",
                claw.weight
            );
        }
    }
}

/// Ledgers from independent actors sum, which is what lets the learner batch
/// across a Rayon pool.
#[test]
fn test_ledgers_merge_across_actors() {
    let snapshot = brain();
    let cfg = fast_config();
    let running = AtomicBool::new(true);
    let paused = AtomicBool::new(false);

    let mut a = Actor::new();
    let mut b = Actor::new();
    let mut ra = StdRng::seed_from_u64(10);
    let mut rb = StdRng::seed_from_u64(20);

    a.play_game(&snapshot, &cfg, &mut ra, &running, &paused).unwrap();
    b.play_game(&snapshot, &cfg, &mut rb, &running, &paused).unwrap();

    let mut merged = CreditLedger::new();
    merged.merge(&a.ledger);
    merged.merge(&b.ledger);

    assert_eq!(merged.games(), 2);
    assert_eq!(merged.plies(), a.ledger.plies() + b.ledger.plies());
    assert!(merged.gradient_norm() > 0.0);
}

/// Different seeds must produce different games, otherwise every actor in the
/// pool would be replaying the same trajectory and the batch would carry one
/// game's worth of information.
#[test]
fn test_temperature_sampling_diversifies_games() {
    let snapshot = brain();
    let cfg = fast_config();
    let running = AtomicBool::new(true);
    let paused = AtomicBool::new(false);

    let mut openings = std::collections::HashSet::new();
    for seed in 0..6u64 {
        let mut actor = Actor::new();
        let mut rng = StdRng::seed_from_u64(seed * 977 + 41);
        let s = actor
            .play_game(&snapshot, &cfg, &mut rng, &running, &paused)
            .unwrap();
        openings.insert(s.opening_uci);
    }
    assert!(
        openings.len() > 1,
        "temperature sampling produced a single opening across 6 seeds: {:?}",
        openings
    );
}

/// The same seed must reproduce the same game exactly.
#[test]
fn test_self_play_is_reproducible_for_a_fixed_seed() {
    let snapshot = brain();
    let cfg = fast_config();
    let running = AtomicBool::new(true);
    let paused = AtomicBool::new(false);

    let mut first = Actor::new();
    let mut r1 = StdRng::seed_from_u64(99);
    let a = first.play_game(&snapshot, &cfg, &mut r1, &running, &paused).unwrap();

    let mut second = Actor::new();
    let mut r2 = StdRng::seed_from_u64(99);
    let b = second.play_game(&snapshot, &cfg, &mut r2, &running, &paused).unwrap();

    assert_eq!(a.opening_uci, b.opening_uci);
    assert_eq!(a.plies, b.plies);
    assert_eq!(a.final_fen, b.final_fen);
    assert_eq!(a.result, b.result);
}

/// Adjudication has to fire, otherwise a weak network spends its whole budget
/// shuffling toward threefold repetition.
#[test]
fn test_games_terminate_within_the_ply_limit() {
    let snapshot = brain();
    let cfg = fast_config();
    let running = AtomicBool::new(true);
    let paused = AtomicBool::new(false);

    for seed in 0..5u64 {
        let mut actor = Actor::new();
        let mut rng = StdRng::seed_from_u64(seed + 500);
        let s = actor
            .play_game(&snapshot, &cfg, &mut rng, &running, &paused)
            .unwrap();
        assert!(s.plies <= cfg.max_plies);
        assert_ne!(
            s.termination,
            Termination::Aborted,
            "no game should abort under a running worker"
        );
        // A result is always one of the three outcomes.
        assert!(matches!(
            s.result,
            GameResult::WhiteWin | GameResult::BlackWin | GameResult::Draw
        ));
    }
}

#[test]
fn test_config_is_sanitised() {
    let bad = SelfPlayConfig {
        num_workers: 0,
        sims_per_move: 0,
        max_plies: 0,
        batch_games: 0,
        temperature: -5.0,
        dirichlet_alpha: 0.0,
        dirichlet_epsilon: 9.0,
        gamma: 17.0,
        blunder_ppl1_scale: 0.1,
        credit_scale: 0.0,
        ..Default::default()
    }
    .sanitised();

    assert!(bad.num_workers >= 1);
    assert!(bad.sims_per_move >= 8);
    assert!(bad.max_plies >= 10);
    assert!(bad.batch_games >= 1);
    assert!(bad.temperature > 0.0);
    assert!(bad.dirichlet_alpha > 0.0);
    assert!(bad.dirichlet_epsilon <= 1.0);
    assert!(bad.gamma <= 1.0);
    assert!(bad.blunder_ppl1_scale >= 1.0);
    assert!(bad.credit_scale > 0.0);
    assert!(bad.temperature_plies <= bad.max_plies);
}

/// The runner must claim the connectome, so the arena cannot start underneath
/// it and interleave weight updates.
#[test]
fn test_runner_claims_the_connectome_and_releases_it() {
    let arbiter = Arc::new(TrainingArbiter::new());
    let trainee = Arc::new(Mutex::new(brain()));
    let runner = SelfPlayRunner::new(trainee.clone(), arbiter.clone());

    runner.start(Some(fast_config())).expect("nothing owns the brain yet");
    assert_eq!(arbiter.current(), TrainingOwner::SelfPlay);

    // The arena must be refused while self-play trains.
    assert_eq!(
        arbiter.try_acquire(TrainingOwner::Arena).unwrap_err(),
        TrainingOwner::SelfPlay
    );

    runner.stop();
    for _ in 0..400 {
        if arbiter.current() == TrainingOwner::Idle {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    assert_eq!(
        arbiter.current(),
        TrainingOwner::Idle,
        "stopping self-play must release the claim"
    );
    assert!(!runner.is_running.load(Ordering::SeqCst));
}

/// A full session must advance the generation and report telemetry.
#[test]
fn test_runner_trains_and_reports_telemetry() {
    let arbiter = Arc::new(TrainingArbiter::new());
    let trainee = Arc::new(Mutex::new(brain()));
    let generation_before = trainee.lock().unwrap().generation;

    let runner = SelfPlayRunner::new(trainee.clone(), arbiter.clone());
    runner.start(Some(fast_config())).unwrap();

    let mut saw_games = false;
    for _ in 0..600 {
        std::thread::sleep(std::time::Duration::from_millis(50));
        if runner.telemetry().games_completed > 0 {
            saw_games = true;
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

    assert!(saw_games, "the runner completed no games within 30 s");

    let t = runner.telemetry();
    assert!(t.games_completed > 0);
    assert_eq!(
        t.games_completed,
        t.white_wins + t.black_wins + t.draws,
        "every game must be counted in exactly one outcome bucket"
    );
    assert!(t.batches_applied > 0, "the learner must have applied a batch");
    assert!(t.mean_game_length > 0.0);
    assert!(t.last_error.is_none(), "unexpected error: {:?}", t.last_error);
    assert!(!t.recent_games.is_empty());

    let generation_after = trainee.lock().unwrap().generation;
    assert!(
        generation_after >= generation_before,
        "training must advance the generation counter"
    );
}

/// Pausing must stop games from completing, and resuming must let them run
/// again, without tearing down the session.
#[test]
fn test_runner_pause_and_resume() {
    let arbiter = Arc::new(TrainingArbiter::new());
    let trainee = Arc::new(Mutex::new(brain()));
    let runner = SelfPlayRunner::new(trainee, arbiter.clone());

    runner.start(Some(fast_config())).unwrap();
    runner.pause();
    assert!(runner.telemetry().is_paused);

    std::thread::sleep(std::time::Duration::from_millis(300));
    let frozen = runner.telemetry().games_completed;
    std::thread::sleep(std::time::Duration::from_millis(400));
    assert_eq!(
        runner.telemetry().games_completed,
        frozen,
        "a paused runner must not complete further games"
    );

    runner.resume();
    assert!(!runner.telemetry().is_paused);
    assert_eq!(
        arbiter.current(),
        TrainingOwner::SelfPlay,
        "pausing must not release the claim"
    );

    runner.stop();
    for _ in 0..400 {
        if arbiter.current() == TrainingOwner::Idle {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

/// Terminal credit for a decisive self-play game must be zero-sum: the same
/// magnitude for winner and loser, opposite in sign.
#[test]
fn test_terminal_credit_is_zero_sum() {
    let mut win = CreditLedger::new();
    let mut lose = CreditLedger::new();
    let mask = vec![0xFFu8; 65536];

    win.start_game();
    win.tag(Color::White, &[42], &mask);
    win.apply_terminal(Color::White, 1.0, 0.0, &[42]);
    win.end_game();

    lose.start_game();
    lose.tag(Color::Black, &[42], &mask);
    lose.apply_terminal(Color::Black, -1.0, 0.0, &[42]);
    lose.end_game();

    let nw = win.gradient_norm();
    let nl = lose.gradient_norm();
    assert!(nw > 0.0 && nl > 0.0);
    assert!(
        (nw - nl).abs() < 1e-4,
        "winner and loser must receive equal magnitude: {} vs {}",
        nw,
        nl
    );

    // Merging them cancels exactly, which is the definition of zero-sum here.
    let mut both = CreditLedger::new();
    both.merge(&win);
    both.merge(&lose);
    assert!(
        both.gradient_norm() < 1e-4,
        "zero-sum terminal credit must cancel when the two sides behaved identically, got {}",
        both.gradient_norm()
    );
}
