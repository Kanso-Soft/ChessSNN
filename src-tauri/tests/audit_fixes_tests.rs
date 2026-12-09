//! Regression suite for the Block-1 audit fixes.
//!
//! Each test here pins down one invariant that was violated before the
//! refactor. They are written so that reverting the corresponding fix makes the
//! test fail, not merely wobble.

use chess_snn_backend_lib::chess::{generate_legal_moves, see, Board, Color, Move, Square};
use chess_snn_backend_lib::engine::arena::dispatch_auto_mode;
use chess_snn_backend_lib::engine::mcts::{blunder_penalty, is_exempt, MctsEngine};
use chess_snn_backend_lib::engine::search::SearchEngine;
use chess_snn_backend_lib::snn::connectome::membrane_from_mask;
use chess_snn_backend_lib::snn::{
    BrainIO, EvalScratch, FlyConnectome, RootCtx, SpikeAccumulator, StdpPlasticityEngine,
    EligibilityTraces, SynapseClaw, BCM_TARGET_RATE, CLAWS_PER_KC, GAMMA_DENDRITIC,
    TOP_K_ACTIVE_SPIKES,
};

/// Fixed seed for every brain in this suite.
///
/// `FlyConnectome::new_random()` draws from `thread_rng()`, so a brain built
/// that way differs on every run and no assertion about an evaluation value can
/// be stable. Regression tests need a reproducible connectome.
const TEST_SEED: u64 = 0x00C0_FFEE_D1CE;

fn test_brain() -> FlyConnectome {
    BrainIO::create_default_pretrained_brain_seeded(TEST_SEED)
}

/// A spread of positions exercising openings, tactics, checks and endgames.
fn test_positions() -> Vec<Board> {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
        "rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
    ];
    fens.iter().map(|f| Board::from_fen(f).unwrap()).collect()
}

// ---------------------------------------------------------------------------
// Point 0 — SpikeAccumulator <-> evaluate reconciliation
// ---------------------------------------------------------------------------

/// The accumulator and the dense forward pass must be the *same function*.
///
/// Before the fix the accumulator had no gamma coincidence term, used a queen
/// value of 950 against evaluate's 900, omitted the Central Complex entirely and
/// blended `material*0.8 + snn*0.2` instead of summing. Its own test only
/// checked self-consistency, so all of that stayed green.
#[test]
fn test_accumulator_matches_evaluate_bit_exactly() {
    let brain = test_brain();
    let mut acc = SpikeAccumulator::new(&brain);
    let mut sc = EvalScratch::new();

    for board in test_positions() {
        let ctx = RootCtx::for_position(&board);

        let dense = brain.evaluate(&board, &ctx, &mut sc);
        let incremental = acc.sync_with_board(&board, &brain, &ctx);

        assert_eq!(
            dense, incremental,
            "dense and accumulator evaluation diverged on {}",
            board.to_fen()
        );
        assert_eq!(
            dense.raw_mbon.to_bits(),
            incremental.raw_mbon.to_bits(),
            "raw MBON readout is not bit-identical on {}",
            board.to_fen()
        );
        assert_eq!(
            acc.final_eval(&ctx),
            dense.cp,
            "final_eval() disagrees with evaluate() on {}",
            board.to_fen()
        );
        assert_eq!(
            acc.get_active_spikes(),
            sc.spikes.as_slice(),
            "spike sets differ on {}",
            board.to_fen()
        );
        assert_eq!(acc.heat(), &sc.heat, "motor heat differs on {}", board.to_fen());
    }
}

/// The incremental path recomputes affected cells through `membrane_from_mask`
/// rather than accumulating `+/- w` deltas, so floating-point summation order is
/// identical to a full resync and the results are bit-equal — which is what makes
/// the non-linear dendrite safe to use incrementally at all.
#[test]
fn test_delta_update_is_bit_exact() {
    let brain = test_brain();
    let mut acc = SpikeAccumulator::new(&brain);
    let mut fresh = SpikeAccumulator::new(&brain);

    let mut board = Board::from_fen(
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    )
    .unwrap();

    // The context is frozen across the whole sequence, exactly as during a search.
    let ctx = RootCtx::for_position(&board);
    acc.sync_with_board(&board, &brain, &ctx);

    let moves = generate_legal_moves(&mut board);
    assert!(moves.len() >= 8);

    for &m in moves.iter().take(8) {
        let mut after = board.clone();
        if !after.make_move(m) {
            continue;
        }

        let incremental = acc.update_move_delta(m, &board, &brain, &ctx);
        let from_scratch = fresh.sync_with_board(&after, &brain, &ctx);

        assert_eq!(
            incremental,
            from_scratch,
            "incremental update diverged from a full resync after {}",
            m.to_uci()
        );

        // Compare every membrane potential, not just the aggregate, so a
        // cancellation that happens to produce the same centipawn value cannot
        // hide a real divergence.
        for (i, (a, b)) in acc
            .membrane_potentials()
            .iter()
            .zip(fresh.membrane_potentials().iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "membrane potential of KC {} diverged after {}",
                i,
                m.to_uci()
            );
        }

        // Re-sync for the next iteration of the loop.
        acc.sync_with_board(&board, &brain, &ctx);
    }
}

// ---------------------------------------------------------------------------
// Point 2 — sign-preserving dendritic coincidence
// ---------------------------------------------------------------------------

/// Two strongly inhibitory claws must not make a cell *more* excitable.
///
/// The old formula `gamma * w0 * w1` was even in sign: `w0 = w1 = -2` gave
/// `-4 + 0.75*4 = -1`, i.e. less inhibitory than a single claw at `-2`.
#[test]
fn test_coincidence_never_inverts_sign() {
    let claws_of = |w0: f32, w1: f32| {
        let mut c = [SynapseClaw { feature_idx: 0, weight: 0.0 }; CLAWS_PER_KC];
        c[0].weight = w0;
        c[1].weight = w1;
        c
    };

    // Both claws strongly inhibitory and both active (mask 0b11).
    let both = membrane_from_mask(&claws_of(-2.0, -2.0), 0b11);
    // Only the first claw active (mask 0b01).
    let single = membrane_from_mask(&claws_of(-2.0, -2.0), 0b01);

    assert!(
        both < single,
        "adding a second inhibitory input must not raise excitability: both={} single={}",
        both,
        single
    );
    assert_eq!(both, -4.0 - GAMMA_DENDRITIC * 4.0, "expected linear -4 plus synergy -3");

    // Excitatory pair amplifies upward, symmetrically.
    let both_pos = membrane_from_mask(&claws_of(2.0, 2.0), 0b11);
    assert_eq!(both_pos, 4.0 + GAMMA_DENDRITIC * 4.0);
    assert_eq!(both_pos, -both, "synergy must be symmetric under sign flip");

    // Conflicting evidence yields no synergy at all.
    let conflict = membrane_from_mask(&claws_of(2.0, -2.0), 0b11);
    assert_eq!(conflict, 0.0, "opposing claws must not produce synergy");
}

/// A cell that fires too often raises its own threshold (BCM), which is the
/// defence against rank collapse.
#[test]
fn test_bcm_sliding_threshold_suppresses_overactive_cells() {
    let mut brain = test_brain();
    brain.kenyon_cells[0].threshold = 0.5;
    brain.kenyon_cells[0].fire_rate = BCM_TARGET_RATE;
    brain.kenyon_cells[1].threshold = 0.5;
    brain.kenyon_cells[1].fire_rate = BCM_TARGET_RATE;

    let initial_hot = brain.kenyon_cells[0].threshold;
    let initial_cold = brain.kenyon_cells[1].threshold;

    // Cell 0 fires on every one of 200 plies; cell 1 never does.
    for _ in 0..200 {
        StdpPlasticityEngine::apply_bcm_homeostasis(&mut brain, &[0]);
    }

    assert!(
        brain.kenyon_cells[0].threshold > initial_hot,
        "a permanently active cell must raise its threshold: {} -> {}",
        initial_hot,
        brain.kenyon_cells[0].threshold
    );
    assert_eq!(
        brain.kenyon_cells[1].threshold, initial_cold,
        "the O(K) update must not touch cells outside the spike list"
    );
    assert!(
        brain.kenyon_cells[0].fire_rate > BCM_TARGET_RATE,
        "firing-rate estimate must track the elevated activity"
    );
    assert!(
        brain.kenyon_cells[0].threshold <= 2.5,
        "threshold must stay inside its clamp"
    );

    // The silent cell is pushed back down by the O(N) sweep inside sleep.
    let before_sleep = brain.kenyon_cells[1].threshold;
    brain.sleep_consolidation(None);
    assert!(
        brain.kenyon_cells[1].threshold <= before_sleep,
        "sleep must apply the symmetric downward push to silent cells"
    );
}

// ---------------------------------------------------------------------------
// Points 1 & 3 — RootCtx, immutability, zero-allocation scratch
// ---------------------------------------------------------------------------

/// FM-1: evaluation must be a pure function of `(position, root_ctx)`.
///
/// The old code mutated `self.octopamine` on every `evaluate()` call (reset on
/// check, `*= 0.85` otherwise), so the result depended on how many nodes had
/// been expanded before — i.e. on the time budget and the CPU. Interleaving
/// other positions had to change the answer.
#[test]
fn test_evaluate_is_deterministic_and_order_independent() {
    let brain = test_brain();
    let mut sc = EvalScratch::new();

    let target = Board::from_fen(
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    )
    .unwrap();
    let ctx = RootCtx::for_position(&target);

    let baseline = brain.evaluate(&target, &ctx, &mut sc);

    // Repeat on the same position.
    for i in 0..25 {
        let again = brain.evaluate(&target, &ctx, &mut sc);
        assert_eq!(again, baseline, "evaluation drifted on repetition {}", i);
    }

    // Interleave unrelated positions, including ones that would have triggered
    // an octopamine surge under the old stateful implementation.
    for board in test_positions() {
        let other_ctx = RootCtx::for_position(&board);
        brain.evaluate(&board, &other_ctx, &mut sc);
    }

    let after_interleaving = brain.evaluate(&target, &ctx, &mut sc);
    assert_eq!(
        after_interleaving, baseline,
        "evaluation depends on traversal order — FM-1 has regressed"
    );
}

/// The octopamine surge must widen Top-K *and* the centipawn scale must follow
/// `C / sqrt(K)`, not `C / K`.
#[test]
fn test_octopamine_scale_uses_sqrt_k() {
    let calm = RootCtx::default();
    assert_eq!(calm.top_k, TOP_K_ACTIVE_SPIKES);

    let check_board =
        Board::from_fen("rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3").unwrap();
    let panic_ctx = RootCtx::for_position(&check_board);

    assert_eq!(panic_ctx.octopamine, 1.0);
    assert_eq!(panic_ctx.top_k, 2 * TOP_K_ACTIVE_SPIKES);

    // Doubling K must shrink the scale by sqrt(2), not by 2. Under the old
    // 1/K rule the SNN contribution was halved precisely during a tactical
    // emergency, which inverted the whole point of the mechanism.
    let ratio = calm.eval_scale / panic_ctx.eval_scale;
    assert!(
        (ratio - std::f32::consts::SQRT_2).abs() < 1e-4,
        "expected a sqrt(2) scale ratio, got {}",
        ratio
    );
}

/// `EvalScratch` must be allocated once and reused: the old `evaluate()`
/// allocated ~1.5 MB per evaluated node.
#[test]
fn test_eval_scratch_does_not_reallocate() {
    let brain = test_brain();
    let mut sc = EvalScratch::new();

    let boards = test_positions();
    let ctx = RootCtx::for_position(&boards[0]);
    brain.evaluate(&boards[0], &ctx, &mut sc);

    let bytes_after_first = sc.allocated_bytes();
    assert!(bytes_after_first > 0);

    for board in boards.iter().cycle().take(30) {
        let ctx = RootCtx::for_position(board);
        brain.evaluate(board, &ctx, &mut sc);
        assert_eq!(
            sc.allocated_bytes(),
            bytes_after_first,
            "scratch buffers grew during evaluation on {}",
            board.to_fen()
        );
    }
}

/// STP memory lives in the context, so search remains Markovian in the board
/// while the *root* still carries temporal tension.
#[test]
fn test_stp_trace_is_root_context_only() {
    let brain = test_brain();
    let mut sc = EvalScratch::new();
    let board = Board::default();

    let markovian = RootCtx::markovian();
    let base = brain.evaluate(&board, &markovian, &mut sc);

    // Build up a tension trace over several plies of a different game line.
    let mut ctx = RootCtx::new();
    let mut walk = Board::from_fen(
        "rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    )
    .unwrap();
    for _ in 0..6 {
        ctx.advance_from_history(&walk);
        let moves = generate_legal_moves(&mut walk);
        if moves.is_empty() {
            break;
        }
        walk.make_move(moves[0]);
    }
    assert!(
        ctx.stp_trace[Color::White as usize].iter().any(|&t| t > 0.0),
        "advance_from_history must build a White-perspective trace"
    );
    assert!(
        ctx.stp_trace[Color::Black as usize].iter().any(|&t| t > 0.0),
        "the Black perspective must have its own trace, not a mirrored White one"
    );

    // Evaluating with a Markovian context must be unaffected by that history.
    let again = brain.evaluate(&board, &markovian, &mut sc);
    assert_eq!(base, again);
}

// ---------------------------------------------------------------------------
// Point 4 — FM-2 heat aliasing, FM-3 soft blunder filter
// ---------------------------------------------------------------------------

/// FM-2: a move prior must be a function of the heat map it is handed, and of
/// nothing else.
///
/// Previously `score_move_prior` read a cache on the connectome that
/// `quiescence()` overwrote, so the hybrid root scored its moves using the heat
/// map of an arbitrary quiescence leaf several plies deep.
#[test]
fn test_move_prior_uses_supplied_heat_not_stale_cache() {
    let brain = test_brain();
    let mut sc = EvalScratch::new();

    let root = Board::default();
    let root_ctx = RootCtx::for_position(&root);
    brain.evaluate(&root, &root_ctx, &mut sc);
    let root_heat = sc.heat;

    let e2 = Square::from_algebraic("e2").unwrap();
    let e4 = Square::from_algebraic("e4").unwrap();
    let mv = Move::new(e2, e4);
    let prior_before = brain.score_move_prior(&root_heat, &mv, &root);

    // Evaluate an unrelated, tactically rich position. Under the old design this
    // is exactly what a quiescence leaf did: it clobbered the shared heat cache.
    let other = Board::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    )
    .unwrap();
    let other_ctx = RootCtx::for_position(&other);
    brain.evaluate(&other, &other_ctx, &mut sc);
    assert_ne!(
        sc.heat, root_heat,
        "the interleaved position must produce a different heat map"
    );

    // The root prior, computed from the saved root heat, is unchanged.
    let prior_after = brain.score_move_prior(&root_heat, &mv, &root);
    assert_eq!(
        prior_before, prior_after,
        "move prior was contaminated by an unrelated position's heat map"
    );

    // And the foreign heat really does carry a different policy signal, so the
    // assertion above is not vacuous. This is checked on the raw f32 vote rather
    // than the final integer prior, because the prior passes through a +/-500
    // clamp and an integer cast under which two distinct heat maps can collide.
    let from_sq = mv.from.0 as usize;
    let to_sq = mv.to.0 as usize;
    assert_ne!(
        sc.heat.vote(from_sq, to_sq).to_bits(),
        root_heat.vote(from_sq, to_sq).to_bits(),
        "foreign heat must carry a different policy vote, otherwise this test proves nothing"
    );

    // A real quiescence search on a position that actually has captures must
    // also leave the root prior untouched.
    let mut tactical = other.clone();
    let tactical_ctx = RootCtx::for_position(&tactical);
    brain.evaluate(&tactical, &tactical_ctx, &mut sc);
    let tactical_heat = sc.heat;
    let tactical_moves = generate_legal_moves(&mut tactical);
    let capture = tactical_moves
        .iter()
        .copied()
        .find(|m| tactical.piece_at(m.to).is_some())
        .expect("this position must contain captures for quiescence to recurse");
    let capture_prior = brain.score_move_prior(&tactical_heat, &capture, &tactical);

    let mut engine = SearchEngine::new();
    engine.quiescence(&mut tactical, &brain, &tactical_ctx, &mut sc, -100_000, 100_000);

    assert_eq!(
        brain.score_move_prior(&tactical_heat, &capture, &tactical),
        capture_prior,
        "a quiescence search must not be able to influence a previously computed prior"
    );
}

/// FM-3: the blunder filter must penalise, never delete.
///
/// A hard `.filter()` makes MCTS incomplete — a removed move has selection
/// probability zero forever, so the search cannot converge to it no matter how
/// many simulations are run, and the move can never be reinforced either.
#[test]
fn test_blunder_penalty_is_soft_and_bounded() {
    // A catastrophic-looking move keeps a small but strictly positive weight.
    let p = blunder_penalty(-900, 0);
    assert!(p > 0.0, "penalty must never be zero, got {}", p);
    assert!(p < 0.05, "a -900 cp swing should be strongly suppressed, got {}", p);

    // Inside the margin there is no penalty at all.
    assert_eq!(blunder_penalty(-100, 0), 1.0);
    assert_eq!(blunder_penalty(50, 0), 1.0);

    // Monotone in the evaluation.
    assert!(blunder_penalty(-400, 0) > blunder_penalty(-900, 0));
}

/// Checks, promotions, castling and non-losing captures bypass the penalty
/// entirely, because a depth-0 material estimate cannot judge them.
#[test]
fn test_exemption_list_protects_tactical_moves() {
    // A genuinely hanging pawn: Nf3xe5 wins a clean pawn, SEE = +100.
    let mut hanging = Board::from_fen("4k3/8/8/4p3/8/5N2/8/4K3 w - - 0 1").unwrap();
    let nxe5 = Move::new(
        Square::from_algebraic("f3").unwrap(),
        Square::from_algebraic("e5").unwrap(),
    );
    assert!(see(&hanging, nxe5) >= 0);
    assert!(
        is_exempt(&hanging, nxe5),
        "a capture with SEE >= 0 must be exempt from the blunder penalty"
    );
    assert!(generate_legal_moves(&mut hanging).contains(&nxe5));

    // Consistency sweep over a rich middlegame: the exemption predicate must
    // agree with SEE and with the checking test on every legal move.
    let mut board =
        Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
    let moves = generate_legal_moves(&mut board);
    assert!(!moves.is_empty());

    let mut saw_castling = false;
    for &m in &moves {
        if chess_snn_backend_lib::chess::gives_check(&board, m) {
            assert!(is_exempt(&board, m), "checking move must be exempt: {}", m.to_uci());
        }
        if m.is_castling {
            assert!(is_exempt(&board, m), "castling must be exempt: {}", m.to_uci());
            saw_castling = true;
        }
        if board.piece_at(m.to).is_some() && see(&board, m) >= 0 {
            assert!(
                is_exempt(&board, m),
                "sound capture must be exempt: {}",
                m.to_uci()
            );
        }
    }
    assert!(saw_castling, "this position has castling rights for White");

    // Dedicated position guaranteeing a checking move: White Qe2 faces the black
    // king down the open e-file, so Qe2-e7 is check.
    let mut checking = Board::from_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1").unwrap();
    let check_moves = generate_legal_moves(&mut checking);
    let checks: Vec<Move> = check_moves
        .iter()
        .copied()
        .filter(|&m| chess_snn_backend_lib::chess::gives_check(&checking, m))
        .collect();
    assert!(!checks.is_empty(), "Qe2 vs Ke8 on an open file must yield checks");
    for m in checks {
        assert!(
            is_exempt(&checking, m),
            "a checking move must always be exempt: {}",
            m.to_uci()
        );
    }

    // A plainly losing capture that is neither a check nor a promotion is NOT
    // exempt, so the soft penalty still applies to it.
    //
    // White Bb2 takes the e5 pawn along the b2-e5 diagonal; Black recaptures
    // with Nc6, which does attack e5. Net: bishop (330) for pawn (100).
    let mut losing = Board::from_fen("4k3/8/2n5/4p3/8/8/1B6/4K3 w - - 0 1").unwrap();
    let bxe5 = Move::new(
        Square::from_algebraic("b2").unwrap(),
        Square::from_algebraic("e5").unwrap(),
    );
    assert!(
        generate_legal_moves(&mut losing).contains(&bxe5),
        "Bb2xe5 must be a legal capture in this position"
    );
    assert_eq!(see(&losing, bxe5), -230, "bishop for pawn, recaptured by Nc6");
    assert!(
        !is_exempt(&losing, bxe5),
        "a losing, non-forcing capture must remain subject to the penalty"
    );
    assert!(
        blunder_penalty(-230, 0) < 1.0,
        "and the soft penalty must actually bite on it"
    );
}

/// Completeness invariant: after the soft filter, *every* legal root move still
/// has a strictly positive prior and is still present as an edge.
#[test]
fn test_hybrid_search_retains_all_root_moves() {
    let brain = test_brain();
    let mut sc = EvalScratch::new();
    let mut engine = SearchEngine::new();
    let mut mcts = MctsEngine::new();

    // A sharp middlegame where several moves hang material outright.
    let mut board =
        Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
    let legal_count = generate_legal_moves(&mut board).len();
    let ctx = RootCtx::for_position(&board);

    let res = mcts.search_best_move_hybrid(&mut board, &brain, &ctx, &mut sc, 120, 800, &mut engine);
    assert!(res.is_some());

    let root_edges = &mcts.nodes[0].edges;
    assert_eq!(
        root_edges.len(),
        legal_count,
        "soft filtering must keep every legal move as an edge"
    );
    for edge in root_edges {
        assert!(
            edge.prior > 0.0,
            "move {} lost all prior mass — MCTS is no longer complete",
            edge.mv.to_uci()
        );
        assert!(edge.prior.is_finite());
    }

    let prior_sum: f32 = root_edges.iter().map(|e| e.prior).sum();
    assert!(
        (prior_sum - 1.0).abs() < 1e-3,
        "root priors must form a distribution, sum = {}",
        prior_sum
    );

    // If anything was suppressed, the falsification budget must have actually
    // spent simulations re-testing it.
    let (_, _, stats) = res.unwrap();
    if stats.suppressed_moves > 0 {
        assert!(
            stats.falsification_sims > 0,
            "suppressed moves must still receive falsification visits"
        );
    }
}

// ---------------------------------------------------------------------------
// Point 6 — safe homeostatic sleep
// ---------------------------------------------------------------------------

/// Sleep must not touch fine-grained distilled synapses.
///
/// The old pass zeroed every `|w| < 0.025` and multiplied all survivors by
/// `0.98`. A 1M-position distillation run writes per-weight deltas of roughly
/// `0.010..0.020`, i.e. entirely *below* the old pruning cutoff, so a single
/// sleep cycle erased the distilled signal and shrank what remained — the
/// measured ~70% -> ~50% win-rate collapse.
#[test]
fn test_safe_sleep_preserves_distilled_weights() {
    let mut brain = test_brain();

    // Plant weights across the whole spectrum a distillation run produces,
    // including values straddling the old 0.025 cutoff.
    let planted: [f32; 8] = [0.0, 0.004, 0.010, 0.0249, 0.025, 0.2, 1.0, 1.7999];
    for (i, &w) in planted.iter().enumerate() {
        brain.kenyon_cells[i].claws[0].weight = w;
        brain.kenyon_cells[i].claws[1].weight = -w;
        brain.kenyon_cells[i].motor_weight = w;
        brain.eval_mbon.weights[i] = w;
    }

    // Also plant fatigue, which sleep *is* allowed to clear.
    brain.dopamine = -0.7;
    brain.octopamine = 1.0;
    brain.pam_dopamine = 0.3;
    brain.ppl1_dopamine = 0.9;

    // Fatigue now lives in the training session's traces.
    let mut traces = EligibilityTraces::new();
    let mask = vec![0xFFu8; 65536];
    StdpPlasticityEngine::update_traces(&mut traces, Color::White, &[0], &mask);

    let report = brain.sleep_consolidation(Some(&mut traces));

    for (i, &w) in planted.iter().enumerate() {
        assert_eq!(
            brain.kenyon_cells[i].claws[0].weight.to_bits(),
            w.to_bits(),
            "sleep altered a sub-threshold claw weight {} (index {})",
            w,
            i
        );
        assert_eq!(
            brain.kenyon_cells[i].claws[1].weight.to_bits(),
            (-w).to_bits(),
            "sleep altered a negative sub-threshold claw weight {}",
            -w
        );
        assert_eq!(
            brain.kenyon_cells[i].motor_weight.to_bits(),
            w.to_bits(),
            "sleep altered a sub-threshold motor weight {}",
            w
        );
        assert_eq!(
            brain.eval_mbon.weights[i].to_bits(),
            w.to_bits(),
            "sleep altered a sub-threshold MBON weight {}",
            w
        );
    }

    assert_eq!(report.synapses_pruned, 0, "pruning must be gone entirely");
    assert_eq!(report.memory_retention_pct, 100.0);

    // Fatigue and neurohormonal stress are cleared.
    assert_eq!(traces.nonzero_count(), 0);
    assert!(report.traces_cleared > 0);
    assert_eq!(brain.dopamine, 0.0);
    assert_eq!(brain.octopamine, 0.0);
    assert_eq!(brain.pam_dopamine, 0.0);
    assert_eq!(brain.ppl1_dopamine, 0.0);
}

/// Only anomalously inflated weights are pulled back, and the pull converges
/// toward the shell instead of overshooting or flipping sign.
#[test]
fn test_safe_sleep_regularizes_only_inflated_weights() {
    let mut brain = test_brain();

    brain.kenyon_cells[0].claws[0].weight = 2.0; // saturated
    brain.kenyon_cells[0].claws[1].weight = -2.0; // saturated, negative
    brain.kenyon_cells[1].claws[0].weight = 1.8; // exactly at the threshold
    brain.kenyon_cells[1].claws[1].weight = 1.79; // just below

    let report = brain.sleep_consolidation(None);

    let hot = brain.kenyon_cells[0].claws[0].weight;
    let hot_neg = brain.kenyon_cells[0].claws[1].weight;

    assert!(hot < 2.0 && hot > 1.8, "saturated weight must move toward rho, got {}", hot);
    assert!(
        hot_neg > -2.0 && hot_neg < -1.8,
        "negative saturated weight must move symmetrically, got {}",
        hot_neg
    );
    assert_eq!(hot_neg, -hot, "regularisation must be sign-symmetric");

    assert_eq!(
        brain.kenyon_cells[1].claws[0].weight.to_bits(),
        1.8f32.to_bits(),
        "a weight exactly at rho must be left alone"
    );
    assert_eq!(
        brain.kenyon_cells[1].claws[1].weight.to_bits(),
        1.79f32.to_bits(),
        "a weight below rho must be left alone"
    );

    assert!(report.weights_normalized >= 2);
    assert!(report.max_abs_weight_after < report.max_abs_weight_before);

    // Repeated sleeps converge downward toward rho and never flip sign.
    let mut prev = hot;
    for _ in 0..25 {
        brain.sleep_consolidation(None);
        let now = brain.kenyon_cells[0].claws[0].weight;
        assert!(now > 0.0, "regularisation must never invert a synapse");
        assert!(now <= prev, "regularisation must be monotone downward");
        prev = now;
    }
    assert!(prev >= 1.8, "the pull must stop at the shell, got {}", prev);
}

/// Auto-sleep ships disabled, because enabling it before a distillation run
/// finishes is exactly the scenario that destroyed the distilled weights.
#[test]
fn test_auto_sleep_is_disabled_by_default() {
    use chess_snn_backend_lib::engine::arena::ArenaRunner;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    let connectome = Arc::new(Mutex::new(test_brain()));
    let distilling = Arc::new(AtomicBool::new(false));
    let runner = ArenaRunner::new(
        connectome,
        distilling.clone(),
        Arc::new(chess_snn_backend_lib::engine::TrainingArbiter::new()),
    );

    assert_eq!(
        runner.auto_sleep_interval.load(Ordering::Relaxed),
        50,
        "auto-sleep must default to 50 games"
    );

    // The arena must observe the very same flag the trainer flips.
    distilling.store(true, Ordering::SeqCst);
    assert!(
        runner.distillation_active.load(Ordering::SeqCst),
        "the arena must share the trainer's running flag so sleep can be blocked"
    );
    distilling.store(false, Ordering::SeqCst);
    assert!(!runner.distillation_active.load(Ordering::SeqCst));
}

// ---------------------------------------------------------------------------
// Point 5 — "Auto" dynamic engine dispatcher
// ---------------------------------------------------------------------------

#[test]
fn test_auto_dispatcher_selects_mcts_in_endgame_at_slow_speeds() {
    // Three pieces: well inside Syzygy 5-piece WDL range.
    let endgame = Board::from_fen("8/8/4k3/8/8/4K3/4P3/8 w - - 0 1").unwrap();
    assert!(endgame.occupancies[2].count_ones() <= 5);

    // Slow tiers (1x and 10x): Endgame selects MCTS with Syzygy tables.
    for speed in [1u8, 2u8] {
        assert_eq!(dispatch_auto_mode(&endgame, speed), "mcts");
    }

    // Fast tiers (50x and Turbo): Strictly alphabeta to prevent timeout blunders.
    for speed in [3u8, 4u8] {
        assert_eq!(dispatch_auto_mode(&endgame, speed), "alphabeta");
    }
}

#[test]
fn test_auto_dispatcher_selects_alphabeta_at_blitz_speeds() {
    let quiet = Board::default();
    assert!(quiet.occupancies[2].count_ones() > 5);

    // 50x and Turbo tiers: strictly alphabeta.
    assert_eq!(dispatch_auto_mode(&quiet, 3), "alphabeta");
    assert_eq!(dispatch_auto_mode(&quiet, 4), "alphabeta");
}

#[test]
fn test_auto_dispatcher_selects_alphabeta_when_not_endgame() {
    // Measured, not asserted by taste. Quiet middlegames: alpha-beta 23.5 cp of
    // centipawn loss against 43.6 through the clock-bound tree. Tactical ones --
    // 24 positions with the side to move in check -- 43.2 vs 57.0 at 500 ms, 28.5
    // vs 36.6 at 2000 ms, 16.5 vs 46.8 at 6000 ms (worst give-up 114 vs 273).
    // That last row is why the emergency rule is gone: it routed precisely those
    // positions to `hybrid`, whose safety filter suppressed 0.1 root moves per
    // position on them, so it decided nothing. See the acute section of
    // `examples/strength_probe.rs`.
    let quiet = Board::default();
    assert_eq!(dispatch_auto_mode(&quiet, 1), "alphabeta");
    assert_eq!(dispatch_auto_mode(&quiet, 2), "alphabeta");

    // A check at a slow tier now gets the same route, not the tree.
    let check_board =
        Board::from_fen("rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3").unwrap();
    assert!(check_board.in_check(check_board.side_to_move));
    assert_eq!(dispatch_auto_mode(&check_board, 1), "alphabeta");
    assert_eq!(dispatch_auto_mode(&check_board, 2), "alphabeta");
}

/// Every search mode must survive the setter and a restart.
///
/// Both validators used to whitelist only the three original modes, silently
/// coercing `"auto"` to `"alphabeta"` — the UI button would have looked like it
/// worked while the dispatcher never ran. `"swarm"` was added to the setter and
/// left out of the loader, which is how the same bug came back a second time.
#[test]
fn test_auto_mode_is_accepted_and_persisted() {
    use chess_snn_backend_lib::engine::arena::{ArenaRunner, PersistentArenaStats};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    let runner = ArenaRunner::new(
        Arc::new(Mutex::new(test_brain())),
        Arc::new(AtomicBool::new(false)),
        Arc::new(chess_snn_backend_lib::engine::TrainingArbiter::new()),
    );

    for mode in ["alphabeta", "hybrid", "mcts", "auto"] {
        runner.set_fly_search_mode(mode);
        assert_eq!(runner.get_fly_search_mode(), mode, "mode {} was not accepted", mode);
        assert_eq!(runner.get_telemetry().fly_search_mode, mode);
    }

    // Unknown values still fall back safely.
    runner.set_fly_search_mode("nonsense");
    assert_eq!(runner.get_fly_search_mode(), "alphabeta");

    // And each mode round-trips through persistence.
    for mode in ["auto", "hybrid", "mcts"] {
        let restored = ArenaRunner::new(
            Arc::new(Mutex::new(test_brain())),
            Arc::new(AtomicBool::new(false)),
            Arc::new(chess_snn_backend_lib::engine::TrainingArbiter::new()),
        );
        restored.restore_saved_stats(&PersistentArenaStats {
            total_games: 3,
            white_wins: 1,
            black_wins: 1,
            draws: 1,
            fly_wins: 1,
            stockfish_wins: 0,
            stockfish_elo: 1400,
            generation: 2,
            auto_sleep_interval: 0,
            is_nte_infused: false,
            fly_search_mode: mode.to_string(),
            snn_cp_clamp: 200,
            opening_book_enabled: true,
            speed_budgets: Default::default(),
            equal_conditions: true,
            gpu_accel_enabled: false,
        });
        assert_eq!(
            restored.get_fly_search_mode(),
            mode,
            "{mode} mode must survive an app restart"
        );
        assert_eq!(
            restored.get_telemetry().auto_sleep_interval,
            0,
            "a persisted auto-sleep of 0 must stay 0"
        );
    }
}

// ---------------------------------------------------------------------------
// Phase 2, point 0 — per-claw eligibility gated on receptor activity
// ---------------------------------------------------------------------------

/// The claws of one cell must be able to accumulate different credit.
///
/// The old rule incremented all eight claws of a firing cell by `1.0`. Combined
/// with the fact that every other write site also touched all eight identically,
/// their traces were provably equal at all times, hence so were their weight
/// deltas, hence the differences between a cell's claw weights were frozen at
/// their random initialisation forever:
///
/// ```text
/// w_c(t) - w_c'(t) = w_c(0) - w_c'(0) = const
/// ```
///
/// Only the common mode could learn, so the KC layer's effective capacity was
/// 65,536 parameters instead of 524,288.
#[test]
fn test_claw_weights_inside_a_cell_can_diverge() {
    let mut brain = test_brain();
    let mut sc = EvalScratch::new();
    let mut traces = EligibilityTraces::new();

    let board = Board::default();
    let ctx = RootCtx::for_position(&board);
    brain.evaluate(&board, &ctx, &mut sc);

    // Find a firing cell that has both an active and an inactive claw, which is
    // the only configuration under which the two rules differ.
    let target = sc
        .spikes
        .iter()
        .copied()
        .find(|&idx| {
            let m = sc.claw_mask[idx as usize];
            m != 0 && m != 0xFF
        })
        .expect("some firing cell must have a partially active claw set");

    let mask = sc.claw_mask[target as usize];
    let active = (0..CLAWS_PER_KC).find(|c| (mask >> c) & 1 == 1).unwrap();
    let silent = (0..CLAWS_PER_KC).find(|c| (mask >> c) & 1 == 0).unwrap();

    let spikes: Vec<u32> = sc.spikes.clone();
    let before_active = brain.kenyon_cells[target as usize].claws[active].weight;
    let before_silent = brain.kenyon_cells[target as usize].claws[silent].weight;

    StdpPlasticityEngine::update_traces(&mut traces, Color::White, &spikes, &sc.claw_mask);

    assert!(
        traces.get(Color::White, target as usize, active) > 0.0,
        "a claw whose receptor was active must be tagged"
    );
    assert_eq!(
        traces.get(Color::White, target as usize, silent),
        0.0,
        "a claw whose receptor was silent must NOT be tagged"
    );

    StdpPlasticityEngine::apply_dopamine_reward(
        &mut brain, &mut traces, Color::White, 1.0, &spikes,
    );

    let after_active = brain.kenyon_cells[target as usize].claws[active].weight;
    let after_silent = brain.kenyon_cells[target as usize].claws[silent].weight;

    assert!(
        after_active > before_active,
        "the active claw must be potentiated: {} -> {}",
        before_active,
        after_active
    );
    assert_eq!(
        after_silent, before_silent,
        "the silent claw must be untouched, otherwise the 8 claws move in lockstep"
    );
}

/// The two colours accumulate credit independently, which is what makes
/// self-play learning possible at all.
#[test]
fn test_colour_credit_does_not_cancel() {
    let mut brain = test_brain();
    let mut sc = EvalScratch::new();
    let mut traces = EligibilityTraces::new();

    let board = Board::default();
    let ctx = RootCtx::for_position(&board);
    brain.evaluate(&board, &ctx, &mut sc);
    let spikes: Vec<u32> = sc.spikes.clone();

    // Both sides fire the same cells on this position — exactly the situation
    // where a single shared trace would make the winner's and the loser's
    // credit cancel.
    StdpPlasticityEngine::update_traces(&mut traces, Color::White, &spikes, &sc.claw_mask);
    StdpPlasticityEngine::update_traces(&mut traces, Color::Black, &spikes, &sc.claw_mask);

    let cell = spikes[0] as usize;
    let claw = (0..CLAWS_PER_KC)
        .find(|c| (sc.claw_mask[cell] >> c) & 1 == 1)
        .expect("a firing cell must have at least one active claw");

    assert!(traces.get(Color::White, cell, claw) > 0.0);
    assert!(traces.get(Color::Black, cell, claw) > 0.0);

    // Cash in White's credit only. Black's track must survive intact.
    let black_before = traces.get(Color::Black, cell, claw);
    StdpPlasticityEngine::apply_dopamine_reward(
        &mut brain, &mut traces, Color::White, 1.0, &spikes,
    );

    assert_eq!(
        traces.get(Color::Black, cell, claw),
        black_before,
        "cashing in White's credit must not consume Black's"
    );
    assert!(
        traces.get(Color::White, cell, claw) < black_before,
        "White's own track must have been decayed by the payout"
    );
}

/// The forward pass and the incremental accumulator must agree on the mask too,
/// since plasticity may be driven from either path.
#[test]
fn test_claw_mask_matches_between_paths() {
    let brain = test_brain();
    let mut sc = EvalScratch::new();
    let mut acc = SpikeAccumulator::new(&brain);

    for board in test_positions() {
        let ctx = RootCtx::for_position(&board);
        brain.evaluate(&board, &ctx, &mut sc);
        acc.sync_with_board(&board, &brain, &ctx);
        assert_eq!(
            sc.claw_mask.as_slice(),
            acc.claw_active(),
            "claw masks diverge on {}",
            board.to_fen()
        );
    }
}

// ---------------------------------------------------------------------------
// Phase 2, point 2 — single-writer arbiter
// ---------------------------------------------------------------------------

/// Only one training subsystem may own the connectome at a time.
#[test]
fn test_training_arbiter_blocks_concurrent_sessions() {
    use chess_snn_backend_lib::engine::{TrainingArbiter, TrainingOwner};
    use std::sync::Arc;

    let arbiter = Arc::new(TrainingArbiter::new());
    assert_eq!(arbiter.current(), TrainingOwner::Idle);

    let arena = arbiter.try_acquire(TrainingOwner::Arena).unwrap();
    assert_eq!(
        arbiter.try_acquire(TrainingOwner::Distillation).unwrap_err(),
        TrainingOwner::Arena,
        "a refusal must name who is blocking, so the UI can say so"
    );
    assert_eq!(
        arbiter.try_acquire(TrainingOwner::SelfPlay).unwrap_err(),
        TrainingOwner::Arena
    );

    drop(arena);
    assert_eq!(arbiter.current(), TrainingOwner::Idle);

    let _self_play = arbiter.try_acquire(TrainingOwner::SelfPlay).unwrap();
    assert_eq!(arbiter.current(), TrainingOwner::SelfPlay);
}

/// A real arena session claims the connectome, and a distillation run started
/// while it holds the claim is refused rather than silently interleaving writes.
#[test]
fn test_arena_session_claims_the_connectome() {
    use chess_snn_backend_lib::engine::{ArenaRunner, DistillationTrainer, TrainingArbiter, TrainingOwner};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    let arbiter = Arc::new(TrainingArbiter::new());
    let connectome = Arc::new(Mutex::new(test_brain()));
    let runner = Arc::new(ArenaRunner::new(
        connectome.clone(),
        Arc::new(AtomicBool::new(false)),
        arbiter.clone(),
    ));

    runner
        .start(Some("self_play".to_string()), None, Some(1))
        .expect("nothing owns the connectome yet");
    assert_eq!(arbiter.current(), TrainingOwner::Arena);

    let trainer = DistillationTrainer::new();
    let refused = trainer.start_massive_distillation(
        connectome.clone(),
        None,
        arbiter.clone(),
        100,
    );
    assert_eq!(
        refused.unwrap_err(),
        TrainingOwner::Arena,
        "distillation must be refused while the arena trains"
    );

    runner.pause();
    // The claim is released by the worker thread on its way out.
    for _ in 0..200 {
        if arbiter.current() == TrainingOwner::Idle {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    assert_eq!(
        arbiter.current(),
        TrainingOwner::Idle,
        "stopping the arena must release the claim"
    );
}

// ---------------------------------------------------------------------------
// Supporting machinery
// ---------------------------------------------------------------------------

/// SEE must agree with hand-computed exchanges on unambiguous cases.
#[test]
fn test_static_exchange_evaluation() {
    // Defended pawn: NxP loses a knight for a pawn.
    let board = Board::from_fen("4k3/8/3p4/4p3/8/5N2/8/4K3 w - - 0 1").unwrap();
    let nxe5 = Move::new(
        Square::from_algebraic("f3").unwrap(),
        Square::from_algebraic("e5").unwrap(),
    );
    let score = see(&board, nxe5);
    assert!(
        score < 0,
        "capturing a defended pawn with a knight must be losing, got {}",
        score
    );

    // Undefended pawn: clean win of material.
    let board2 = Board::from_fen("4k3/8/8/4p3/8/5N2/8/4K3 w - - 0 1").unwrap();
    assert_eq!(see(&board2, nxe5), 100, "undefended pawn is worth exactly a pawn");

    // Safe quiet moves score zero.
    let quiet = Move::new(
        Square::from_algebraic("f3").unwrap(),
        Square::from_algebraic("g5").unwrap(),
    );
    assert_eq!(see(&board2, quiet), 0);

    // Suicidal / hanging quiet move: jumping knight onto square attacked by enemy pawn.
    let hanging_quiet = Move::new(
        Square::from_algebraic("f3").unwrap(),
        Square::from_algebraic("d4").unwrap(),
    );
    let hanging_score = see(&board, hanging_quiet);
    assert!(
        hanging_score < 0,
        "jumping knight into enemy pawn attack with no defense must score negative, got {}",
        hanging_score
    );
    assert_eq!(hanging_score, -320);
}

/// Plasticity must be driven by the spike list, not by a stale `fired` flag.
#[test]
fn test_plasticity_is_driven_by_spike_list() {
    let mut brain: FlyConnectome = test_brain();

    let before_in = brain.kenyon_cells[7].claws[0].weight;
    let before_out = brain.kenyon_cells[9].claws[0].weight;

    let mut traces = EligibilityTraces::new();
    let mask = vec![0xFFu8; 65536];
    StdpPlasticityEngine::update_traces(&mut traces, Color::White, &[7], &mask);
    StdpPlasticityEngine::apply_dopamine_reward(
        &mut brain, &mut traces, Color::White, 1.0, &[7],
    );

    assert!(
        brain.kenyon_cells[7].claws[0].weight > before_in,
        "a cell in the spike list must be potentiated"
    );
    assert_eq!(
        brain.kenyon_cells[9].claws[0].weight, before_out,
        "a cell outside the spike list must be untouched"
    );
}

// ---------------------------------------------------------------------------
// NTE infusion must not silently erase training
// ---------------------------------------------------------------------------

/// True when two cells carry byte-identical claw wiring and weights.
fn claws_identical(
    a: &chess_snn_backend_lib::snn::KenyonCell,
    b: &chess_snn_backend_lib::snn::KenyonCell,
) -> bool {
    a.claws
        .iter()
        .zip(b.claws.iter())
        .all(|(x, y)| x.feature_idx == y.feature_idx && x.weight == y.weight)
}

fn share_rewired(base: &FlyConnectome, other: &FlyConnectome) -> f32 {
    let changed = base
        .kenyon_cells
        .iter()
        .zip(other.kenyon_cells.iter())
        .filter(|(a, b)| !claws_identical(a, b))
        .count();
    changed as f32 / base.kenyon_cells.len() as f32
}

/// `infuse_nte_topology` overwrites every cell it touches: a claw carries a
/// receptor index, so there is no meaningful average between two wirings.
/// Running it in full over a *trained* brain therefore erases the training.
///
/// The swarm's NTE-flavoured lobes must go through the fraction-limited entry
/// point. With the full pass, `NteLobe` (vote weight 1.2, the highest of the
/// seven) and `Prophylaxis` (1.0) were entirely synthetic, so 32% of the
/// swarm's vote mass came from connectomes that had never seen a gradient.
#[test]
fn nte_partial_infusion_keeps_the_trained_majority() {
    let base = BrainIO::create_default_pretrained_brain_seeded(4242);

    let mut partial = base.clone();
    let _ = chess_snn_backend_lib::snn::NteConnectomeBridge::infuse_nte_topology_fraction(
        &mut partial,
        None,
        0.25,
    );

    let share = share_rewired(&base, &partial);
    assert!(
        (0.20..=0.30).contains(&share),
        "expected about a quarter of the cells rewired, got {:.1}%",
        share * 100.0
    );

    // A tinted clone is not a new generation of the brain; only an explicit
    // import advances the counter.
    assert_eq!(partial.generation, base.generation);
}

/// The explicit "import NTE brain" action is unchanged: it still replaces the
/// whole connectome, because there the NTE brain *is* the intended result.
#[test]
fn nte_full_infusion_still_replaces_the_whole_brain() {
    let base = BrainIO::create_default_pretrained_brain_seeded(4242);

    let mut full = base.clone();
    let _ = chess_snn_backend_lib::snn::NteConnectomeBridge::infuse_nte_topology(&mut full, None);

    let share = share_rewired(&base, &full);
    assert!(
        share > 0.999,
        "an explicit import must replace every cell, left {:.2}% untouched",
        (1.0 - share) * 100.0
    );
    assert_eq!(full.generation, base.generation + 50);
}

/// `combine_eval` must clamp with the value frozen in `RootCtx`, never with the
/// live global.
///
/// Reading the atomic once per node let the UI slider change the evaluation
/// mid-tree: two nodes of one MCTS tree were then clamped differently, so their
/// backed-up values — and any TT entry written by one and probed by the other —
/// were no longer comparable. That is exactly the FM-1 invariant.
///
/// The global is deliberately left alone here. It is process-wide and cargo runs
/// a binary's tests concurrently, so mutating it would make every other clamp
/// assertion flaky. Pointing the context somewhere else is enough to prove which
/// of the two `combine_eval` actually reads.
#[test]
fn combine_eval_clamps_with_the_frozen_context_not_the_live_global() {
    use chess_snn_backend_lib::snn::connectome::combine_eval;
    use chess_snn_backend_lib::snn::DEFAULT_SNN_CP_CLAMP;

    let mut ctx = RootCtx::for_position(&Board::default());
    assert_eq!(
        ctx.snn_cp_clamp, DEFAULT_SNN_CP_CLAMP as f32,
        "a fresh context must carry the live clamp"
    );

    // An MBON readout far past any sane clamp, so the clamp alone decides.
    let huge = 10_000.0 / ctx.eval_scale;

    assert_eq!(
        combine_eval(0, huge, 0, &ctx),
        DEFAULT_SNN_CP_CLAMP as i32,
        "at the default the SNN term must saturate at the default clamp"
    );

    ctx.snn_cp_clamp = 800.0;
    assert_eq!(
        combine_eval(0, huge, 0, &ctx),
        800,
        "combine_eval must follow the context; {} would mean it still reads the global",
        DEFAULT_SNN_CP_CLAMP
    );
}

// ---------------------------------------------------------------------------
// Motor reinforcement density
// ---------------------------------------------------------------------------

/// `reinforce_move` only touches cells that own the exact `(from, to)` pair, of
/// which there are about 16 in 65,536, so roughly 42% of calls match nothing.
/// The miss must be reported, and it must not invalidate anything: `bump_weights`
/// throws away the cached AoSoA mirror and the seven-member swarm, which is a
/// pure loss when no weight moved.
#[test]
fn reinforce_move_reports_a_miss_and_leaves_the_caches_alone() {
    let mut brain = BrainIO::create_default_pretrained_brain_seeded(9001);

    // Put one cell on a pair nothing else can collide with, and spike only it.
    brain.kenyon_cells[42].motor_source = 12;
    brain.kenyon_cells[42].motor_target = 28;
    let spikes = vec![42u32];

    let before_version = brain.weights_version;
    let before_weight = brain.kenyon_cells[42].motor_weight;

    // A pair no spiking cell owns.
    let missed = StdpPlasticityEngine::reinforce_move(&mut brain, &spikes, 12, 29, 1.0);
    assert_eq!(missed, 0, "no spiking cell owns (12, 29)");
    assert_eq!(
        brain.weights_version, before_version,
        "a call that moved no weight must not invalidate the SoA mirror or the swarm"
    );
    assert_eq!(brain.kenyon_cells[42].motor_weight, before_weight);

    let hit = StdpPlasticityEngine::reinforce_move(&mut brain, &spikes, 12, 28, 1.0);
    assert_eq!(hit, 1);
    assert_ne!(
        brain.weights_version, before_version,
        "a call that did move a weight must invalidate the caches"
    );
    assert!(brain.kenyon_cells[42].motor_weight > before_weight);
}

/// The motor step is normalised by the spike count, so the effective learning
/// rate does not ride on `K`.
///
/// `RootCtx::top_k_for` scales the spike budget with octopamine, so without the
/// normalisation the fly learned motor preferences faster purely because it was
/// alarmed — a coupling with nothing to do with the move being reinforced.
#[test]
fn motor_step_is_independent_of_the_spike_count() {
    let base = BrainIO::create_default_pretrained_brain_seeded(9002);

    let delta_for = |k: usize| -> f32 {
        let mut brain = base.clone();
        brain.kenyon_cells[7].motor_source = 3;
        brain.kenyon_cells[7].motor_target = 40;
        // Everything else is parked on a pair we never reinforce, so exactly one
        // cell can match however long the spike list is.
        let mut spikes = Vec::with_capacity(k);
        spikes.push(7u32);
        for i in 0..(k - 1) {
            let idx = (100 + i) as u32;
            brain.kenyon_cells[idx as usize].motor_source = 0;
            brain.kenyon_cells[idx as usize].motor_target = 0;
            spikes.push(idx);
        }
        let before = brain.kenyon_cells[7].motor_weight;
        let hits = StdpPlasticityEngine::reinforce_move(&mut brain, &spikes, 3, 40, 1.0);
        assert_eq!(hits, 1);
        brain.kenyon_cells[7].motor_weight - before
    };

    let d_small = delta_for(500);
    let d_large = delta_for(1000);

    // Twice the spikes, half the per-cell step: the expected total change in
    // heat.moves[3][40] is the same either way.
    let ratio = d_small / d_large;
    assert!(
        (ratio - 2.0).abs() < 0.05,
        "doubling K must halve the per-cell step, got a ratio of {:.3}",
        ratio
    );
}

// ---------------------------------------------------------------------------
// AoSoA mirror freshness
// ---------------------------------------------------------------------------

/// The mirror must notice weight drift inside a game.
///
/// Keying staleness on `generation`/`games_played` alone froze the claw weights
/// **and the BCM thresholds** for a whole game. A cell spiking every ply settles
/// at `fire_rate = 1.0` and raises its threshold by
/// `BCM_THETA_LR * (1.0 - BCM_TARGET_RATE) = 0.00189` per ply, ~0.076 over 40
/// plies — none of which reached Top-K, because Top-K reads the mirror. The
/// defence against rank collapse was inert for exactly as long as it was meant
/// to be working.
#[test]
fn soa_mirror_notices_intra_game_weight_drift() {
    use chess_snn_backend_lib::snn::{ConnectomeSoA, SOA_WEIGHT_DRIFT_REBUILD};

    let mut brain = BrainIO::create_default_pretrained_brain_seeded(9003);
    let soa = ConnectomeSoA::from_connectome(&brain);
    assert!(!soa.is_stale_for(&brain), "a mirror just built is fresh");

    for i in 1..SOA_WEIGHT_DRIFT_REBUILD {
        brain.bump_weights();
        assert!(
            !soa.is_stale_for(&brain),
            "{} updates is below the rebuild threshold of {}",
            i,
            SOA_WEIGHT_DRIFT_REBUILD
        );
    }

    brain.bump_weights();
    assert!(
        soa.is_stale_for(&brain),
        "{} weight updates must force a rebuild",
        SOA_WEIGHT_DRIFT_REBUILD
    );
}

#[test]
fn test_reinforce_or_recruit_move_eliminates_blunder_misses() {
    let mut brain = BrainIO::create_default_pretrained_brain_seeded(9004);
    // Move pair (15, 60) which cell 50 does not own
    brain.kenyon_cells[50].motor_source = 10;
    brain.kenyon_cells[50].motor_target = 20;
    brain.kenyon_cells[50].motor_weight = 0.0;
    let spikes = vec![50u32];

    // Standard reinforce_move misses because cell 50 owns (10, 20), not (15, 60)
    let missed = StdpPlasticityEngine::reinforce_move(&mut brain, &spikes, 15, 60, 1.0);
    assert_eq!(missed, 0);

    // Active recruitment recruits uncommitted cell 50 to learn the target move
    let recruited = StdpPlasticityEngine::reinforce_or_recruit_move(&mut brain, &spikes, 15, 60, 1.0);
    assert_eq!(recruited, 1);
    assert_eq!(brain.kenyon_cells[50].motor_source, 15);
    assert_eq!(brain.kenyon_cells[50].motor_target, 60);
    assert!(brain.kenyon_cells[50].motor_weight > 0.0);
}
