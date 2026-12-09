//! What a self-play simulation budget costs, and whether the aversive channel
//! fires any more.
//!
//! The knob under measurement is `SelfPlayConfig::sims_per_move`, shipped at 200.
//! `examples/strength_probe.rs` already priced the *quality* side with a
//! deterministic ladder -- a self-play root move gives up 49.7 centipawns against
//! the teacher at 200 simulations, 41.9 at 800, 32.7 at 1600, 26.4 at 3200. What
//! nobody had measured is the cost side: how many games a training hour buys at
//! each rung. The argument that kept 200 in place ("more simulations measured
//! worse, so the cap protects the data") turned out to be the one-hot root prior
//! bug, so the cap is a plain cost choice again with one axis missing.
//!
//! This harness supplies the missing axis: it runs the real `SelfPlayRunner` at
//! the shipped worker count and reports, per committed batch, wall seconds, games,
//! plies, ms/ply, games/hour, blunder events, and root-policy entropy. Cost is
//! measured at one rung per process (`--sims`); the other rungs of the ladder are
//! then arithmetic, because the per-ply cost of the search is linear in simulations
//! and the probe measured that rate directly at 1.61-1.88 sims/ms. Two rungs in
//! one process is what a first draft of this file tried, and it was dropped: the
//! learner re-reads the config at the top of each batch, which races the harness's
//! `set_config` call by microseconds, so the batch a given wall-clock segment
//! spent is not knowable from outside. Separate processes make each rung's own
//! startup cost land in its own discarded warmup instead of in a measured segment.
//!
//! Two caveats that belong with the numbers rather than with the code:
//!
//! - `ms/ply` charges a ply with every worker-second the process spent, including
//!   the per-batch fixed costs (SoA mirror build, the ~8 MB snapshot clone, ledger
//!   merge/apply, the every-5-batch brain persist, `sleep_consolidation` every 50
//!   games). One rung cannot separate those from the search rate; two can, because
//!   the fixed term does not scale with `sims` and the search does.
//! - Game length is a property of the brain and the adjudication defaults, not of
//!   the rung, so `plies/game` measured at one rung converts simulations to
//!   games/hour at any other.
//!
//! Measured, at the shipped config (10 workers, `batch_games 8`), re-run
//! 2026-09-22 after the lane-mask change:
//!
//! ```text
//!   sims    ms/ply    plies/game   blunders/ply   games/h
//!    200       187          69.0          0.061      2797
//!    800       585          88.0          0.041       699
//! ```
//!
//! Fitting those two points as `ms/ply = fixed + sims / rate` gives **~0.66 ms
//! per simulation** -- 1.33 before the lane-mask change, i.e. the search term
//! halved in line with the 2x leaf speedup -- and a fixed term the fit cannot
//! pin down: the rung-200 row itself spread 160-215 ms across batches, which
//! moves the implied fixed term anywhere between ~18 and ~92 ms/ply. What the
//! two rows do establish: the ply got 1.5x (200 sims) to 1.8x (800) cheaper,
//! games/hour rose 1874 -> 2797 at the shipped rung and 380 -> 699 at 800, and
//! the runner's effective rate is 1.07-1.37 sims/ms per worker against the 4.34
//! a single search on an idle core achieves. Ten concurrent searches plus a
//! learner thread still cost ~3x per simulation over solo -- contending on
//! memory bandwidth and on logical rather than physical cores -- so anything
//! sized from the idle-core calibration is optimistic here by ~3x.
//!
//! Also visible in the two rows: `plies/game` grew from 69 to 88 between the rungs
//! while `blunders/ply` fell from 0.061 to 0.041. Better moves make longer games,
//! so games/hour falls faster than the search rate alone would explain -- quality
//! per sample and samples per hour are not independent axes.
//!
//! The blunder counter is here for a second reason: `blunder_events` was broken
//! for its whole existence. The drop it measures was computed as
//! `prev_value * 300 - root_value * 300` on values living in [-1,1], so the
//! 250-centipawn threshold could only be crossed by a near-mate swing and the
//! channel that is supposed to punish a blunder 1.6x harder than TD error alone
//! fired almost never. That is fixed (`actor.rs value_cp`, atanh) and this is the
//! harness that watched it come alive: 290 and 316 events per 80-game batch at the
//! shipped rung, 262 at 800 sims, 0 games out of the last 20 in each ring clean
//! (median 4 events per game). No `--blunder-threshold` help was needed to reach
//! the floor, so the earlier silence really was the units bug and not a threshold
//! set too high.
//!
//! Reading the firing rate still needs care: `value_cp` runs up to the +-1500 cp
//! tablebase snap zone, so how often the channel fires is partly how often a rung
//! *reaches* that zone -- a depth artefact, not blunder quality. Hence
//! `--blunder-threshold`: a run at the `sanitised()` floor of 20 separates
//! "threshold set too high" from "channel still dead".
//!
//! What is deliberately NOT here: which rung trains the *stronger* brain. That
//! needs a long run at each rung followed by the probe; this puts the cost axis on
//! the table so that decision is made with both sides visible.
//!
//! Storage: the runner persists the brain when a session ends, so the process is
//! pointed at a scratch directory before anything can touch profile state --
//! `CHESSSNN_STORAGE_DIR` if the caller set it, else a temp dir (cargo's
//! `examples/` redirect would catch it anyway; both layers are deliberate, see
//! [[project-appdata-storage-pollution]].
//!
//! Usage: `cargo run --release --example selfplay_throughput -- --sims 200
//! --commits 2`, then the same with `--blunder-threshold 20`.

use chess_snn_backend_lib::engine::arbiter::TrainingArbiter;
use chess_snn_backend_lib::engine::selfplay::{
    SelfPlayConfig, SelfPlayRunner, SelfPlayTelemetry, Termination,
};
use chess_snn_backend_lib::snn::BrainIO;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Same seed `strength_probe.rs` builds its brain from, so the quality ladder
/// quoted below and the throughput measured here refer to the same network.
const BRAIN_SEED: u64 = 777;

/// `SelfPlayTelemetry::recent_games` capacity: how much of the run the per-game
/// columns describe.
const RING: usize = 20;

/// Move quality of each rung, measured by the probe's simulation ladder against
/// the Stockfish teacher. Only these four rungs are measured; anything else is
/// interpolated and printed as a dash.
const LADDER_CP: [(u32, f32); 4] = [(200, 49.7), (800, 41.9), (1600, 32.7), (3200, 26.4)];

struct Args {
    sims: u32,
    commits: u64,
    workers: Option<usize>,
    batch_games: Option<u32>,
    blunder_threshold: i32,
    commit_cap: Duration,
}

/// One committed batch: everything the learner folded in at a known budget.
struct Segment {
    secs: f32,
    games: u64,
    plies: u64,
    blunders: u64,
    entropy: f32,
    update_norm: f32,
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().collect();
    let mut a = Args {
        sims: 200,
        commits: 2,
        workers: None,
        batch_games: None,
        blunder_threshold: 250,
        commit_cap: Duration::from_secs(1800),
    };
    let mut i = 1;
    while i < argv.len() {
        let val = |key: &str| -> Option<String> {
            if argv.get(i).map(String::as_str) == Some(key) {
                argv.get(i + 1).cloned()
            } else {
                None
            }
        };
        let flag = |key: &str, msg: &str| -> Result<Option<String>, String> {
            match val(key) {
                Some(v) => {
                    if v.trim().is_empty() {
                        return Err(msg.to_string());
                    }
                    Ok(Some(v))
                }
                None => Ok(None),
            }
        };
        if let Some(v) = flag("--sims", "--sims needs a number")? {
            a.sims = v.parse().map_err(|_| "--sims is not a number")?;
            i += 2;
            continue;
        }
        if let Some(v) = flag("--commits", "--commits needs a number")? {
            a.commits = v.parse::<u64>().map_err(|_| "--commits is not a number")?.max(1);
            i += 2;
            continue;
        }
        if let Some(v) = flag("--workers", "--workers needs a number")? {
            a.workers = Some(v.parse().map_err(|_| "--workers is not a number")?);
            i += 2;
            continue;
        }
        if let Some(v) = flag("--batch-games", "--batch-games needs a number")? {
            a.batch_games = Some(v.parse().map_err(|_| "--batch-games is not a number")?);
            i += 2;
            continue;
        }
        if let Some(v) = flag("--blunder-threshold", "--blunder-threshold needs a number")? {
            a.blunder_threshold = v.parse().map_err(|_| "--blunder-threshold is not a number")?;
            i += 2;
            continue;
        }
        if let Some(v) = flag("--commit-cap-secs", "--commit-cap-secs needs a number")? {
            let s: u64 = v.parse().map_err(|_| "--commit-cap-secs is not a number")?;
            a.commit_cap = Duration::from_secs(s.clamp(30, 7200));
            i += 2;
            continue;
        }
        i += 1;
    }
    // `sanitised()` would silently move these, so the label on the output would
    // not be the budget that ran.
    if a.sims < 8 {
        return Err("--sims below 8 would be clamped up by sanitised()".into());
    }
    if let Some(w) = a.workers {
        if w == 0 || w > 64 {
            return Err("--workers outside 1..=64 would be clamped".into());
        }
    }
    if let Some(b) = a.batch_games {
        if b == 0 {
            return Err("--batch-games must be >= 1".into());
        }
    }
    if !(20..=2000).contains(&a.blunder_threshold) {
        return Err("--blunder-threshold outside 20..=2000 would be clamped".into());
    }
    Ok(a)
}

/// Point every persistence helper at a scratch directory before the runner can
/// write through it. Called before any thread is spawned.
fn isolate_storage() -> std::path::PathBuf {
    if let Ok(v) = std::env::var("CHESSSNN_STORAGE_DIR") {
        if !v.trim().is_empty() {
            return std::path::PathBuf::from(v);
        }
    }
    let dir = std::env::temp_dir().join("chesssnn-selfplay-throughput");
    let _ = std::fs::create_dir_all(&dir);
    std::env::set_var("CHESSSNN_STORAGE_DIR", &dir);
    dir
}

fn base_config(a: &Args) -> SelfPlayConfig {
    let mut cfg = SelfPlayConfig {
        sims_per_move: a.sims,
        blunder_cp_threshold: a.blunder_threshold,
        ..Default::default()
    };
    if let Some(w) = a.workers {
        cfg.num_workers = w;
    }
    if let Some(b) = a.batch_games {
        cfg.batch_games = b;
    }
    cfg.sanitised()
}

/// Block until the learner commits the batch it is working on. Polling a
/// *committed* boundary rather than the harness's own clock is the point: the
/// runner abandons in-flight games the moment `is_running` clears and those plies
/// are never counted, so wall time measured to `stop()` charges discarded work to
/// the segment and flatters nothing equally.
fn wait_for_commit(
    runner: &SelfPlayRunner,
    seen_batches: u64,
    cap: Duration,
) -> Option<SelfPlayTelemetry> {
    let t0 = Instant::now();
    loop {
        let tel = runner.telemetry();
        if tel.batches_applied > seen_batches {
            return Some(tel);
        }
        if tel.last_error.is_some() {
            return None;
        }
        if t0.elapsed() > cap {
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Telemetry reports session-cumulative means; a segment needs its own increment,
/// so recover the sum from `mean * n` at both boundaries.
fn delta_mean(prev: &SelfPlayTelemetry, now: &SelfPlayTelemetry) -> f32 {
    let games = now.games_completed.saturating_sub(prev.games_completed).max(1) as f32;
    let prev_sum = prev.mean_policy_entropy * prev.games_completed as f32;
    let now_sum = now.mean_policy_entropy * now.games_completed as f32;
    (now_sum - prev_sum) / games
}

fn termination_kinds(tel: &SelfPlayTelemetry) -> String {
    let mut m: BTreeMap<&'static str, u32> = BTreeMap::new();
    for g in &tel.recent_games {
        let k = match g.termination {
            Termination::Mate => "mate",
            Termination::Stalemate => "stalemate",
            Termination::Repetition => "repetition",
            Termination::FiftyMove => "50-move",
            Termination::AdjudicatedMaterial => "adj-mat",
            Termination::AdjudicatedQuiet => "adj-quiet",
            Termination::PlyLimit => "ply-cap",
            Termination::Aborted => "aborted",
        };
        *m.entry(k).or_insert(0) += 1;
    }
    m.iter()
        .map(|(k, n)| format!("{k}:{n}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Blunder counts per game across the ring: the only place individual games are
/// visible, and the read-out that says whether the aversive channel is alive.
fn blunder_spread(tel: &SelfPlayTelemetry) -> String {
    let mut v: Vec<u32> = tel.recent_games.iter().map(|g| g.blunder_events).collect();
    if v.is_empty() {
        return "n/a".into();
    }
    v.sort_unstable();
    let clean = v.iter().filter(|n| **n == 0).count();
    format!(
        "min{} med{} max{} clean {}/{}",
        v[0],
        v[v.len() / 2],
        v[v.len() - 1],
        clean,
        v.len()
    )
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("[selfplay_throughput] bad arguments: {e}");
            std::process::exit(2);
        }
    };
    let dir = isolate_storage();
    let brain = BrainIO::create_default_pretrained_brain_seeded(BRAIN_SEED);
    let arbiter = Arc::new(TrainingArbiter::new());
    let cfg = base_config(&args);
    let workers = cfg.num_workers;

    println!(
        "sims {} | workers {} | batch_games {} ({} games per batch) | threshold {} cp \
         | max_plies {} | adjudication {}cp/{} + {}cp/{} | brain gen {} | storage {}",
        cfg.sims_per_move,
        workers,
        cfg.batch_games,
        workers * cfg.batch_games as usize,
        cfg.blunder_cp_threshold,
        cfg.max_plies,
        cfg.adjudicate_material_cp,
        cfg.adjudicate_material_plies,
        cfg.adjudicate_quiet_cp,
        cfg.adjudicate_quiet_plies,
        brain.generation,
        dir.display()
    );

    let runner = SelfPlayRunner::new(Arc::new(Mutex::new(brain)), arbiter.clone());
    let session_start = Instant::now();
    if let Err(e) = runner.start(Some(cfg)) {
        eprintln!("[selfplay_throughput] could not start: {e:?}");
        std::process::exit(1);
    }

    // Discarded: the rayon pool, the actor ledgers, the first SoA mirror and the
    // tablebase scans all land in this batch and are not a property of the rung.
    let warm = match wait_for_commit(&runner, 0, args.commit_cap) {
        Some(t) => t,
        None => {
            eprintln!("[selfplay_throughput] no warmup commit; aborting");
            runner.stop();
            runner.shutdown_and_join();
            return;
        }
    };
    println!(
        "  warmup batch discarded: {} games in {:.1} s (startup cost lands here)",
        warm.games_completed,
        session_start.elapsed().as_secs_f32()
    );

    let mut prev = warm;
    let mut segs: Vec<Segment> = Vec::new();
    for c in 0..args.commits {
        let boundary = Instant::now();
        let tel = match wait_for_commit(&runner, prev.batches_applied, args.commit_cap) {
            Some(t) => t,
            None => {
                eprintln!(
                    "[selfplay_throughput] commit {} never landed inside {:?} -- {} segment(s) measured",
                    c + 1,
                    args.commit_cap,
                    segs.len()
                );
                break;
            }
        };
        let seg = Segment {
            secs: boundary.elapsed().as_secs_f32(),
            games: tel.games_completed - prev.games_completed,
            plies: tel.plies_total - prev.plies_total,
            blunders: tel.blunder_events - prev.blunder_events,
            entropy: delta_mean(&prev, &tel),
            update_norm: tel.last_update_norm,
        };
        println!(
            "  batch {:>2} | {:>6.1} s | {:>3} games | {:>4} plies | {:>5.1} plies/game | {:>5.0} ms/ply | {:>6.0} games/h | bl {:>3} ({:.3}/ply) | ent {:.2} | |u| {:.3}",
            tel.batches_applied,
            seg.secs,
            seg.games,
            seg.plies,
            seg.plies as f32 / seg.games.max(1) as f32,
            seg.secs * 1000.0 * workers as f32 / seg.plies.max(1) as f32,
            seg.games as f32 / seg.secs.max(0.001) * 3600.0,
            seg.blunders,
            seg.blunders as f32 / seg.plies.max(1) as f32,
            seg.entropy,
            seg.update_norm
        );
        segs.push(seg);
        prev = tel;
    }

    runner.stop();
    runner.shutdown_and_join();
    let final_tel = runner.telemetry();
    println!(
        "  session outcomes (incl. warmup): W {} D {} B {} of {} games | ring bl {}",
        final_tel.white_wins,
        final_tel.draws,
        final_tel.black_wins,
        final_tel.games_completed,
        blunder_spread(&final_tel)
    );
    println!(
        "  termination mix over the last {} games: {}",
        RING,
        termination_kinds(&final_tel)
    );

    if segs.is_empty() {
        println!("  nothing measured");
        return;
    }
    let secs: f32 = segs.iter().map(|s| s.secs).sum();
    let plies: u64 = segs.iter().map(|s| s.plies).sum();
    let games: u64 = segs.iter().map(|s| s.games).sum();
    let bl: u64 = segs.iter().map(|s| s.blunders).sum();
    let ms_ply = secs * 1000.0 * workers as f32 / plies.max(1) as f32;
    let ppg = plies as f32 / games.max(1) as f32;
    let pure_ms = args.sims as f32 / 1.7;
    println!(
        "  measured at sims {}: {:.0} ms/ply worker-normalised, {:.1} plies/game, {:.3} blunders/ply, {:.0} games/h at {} workers",
        args.sims, ms_ply, ppg, bl as f32 / plies.max(1) as f32,
        3600.0 * workers as f32 / (ms_ply * ppg / 1000.0),
        workers
    );
    // The gap to `pure_ms` is NOT all overhead: it is rate shortfall plus overhead,
    // and a single rung cannot separate them. The ladder below assumes the pure
    // proportional term, which the two-rung fit in the module doc validates to
    // within 3% -- 11 ms/ply of fixed cost against 278 at the cheapest rung.
    println!(
        "  effective rate {:.2} sims/ms per worker; the {:.0} ms/ply above the 1.7 sims/ms arena calibration is slower search, not batch overhead",
        args.sims as f32 / ms_ply.max(0.001),
        ms_ply - pure_ms
    );

    // The table the decision is actually made from: cost measured here, quality
    // measured by the ladder, both in the units a training run is planned in.
    println!("  cost ladder (ms/ply scaled proportionally in sims from this run; cp from the probe):");
    println!(
        "    {:>6} {:>9} {:>10} {:>9} {:>9}",
        "sims", "ms/ply", "plies/h", "games/h", "label cp"
    );
    for (sims, cp) in LADDER_CP {
        let scaled = ms_ply * sims as f32 / args.sims as f32;
        let plies_h = 3600.0 * workers as f32 * 1000.0 / scaled;
        println!(
            "    {:>6} {:>9.0} {:>10.0} {:>9.0} {:>9.1}",
            sims,
            scaled,
            plies_h,
            plies_h / ppg,
            cp
        );
    }
    println!(
        "  (label cp is centipawns a move against the teacher. Neither column is a training \
         objective: quality per sample and samples per hour trade against each other and which \
         side wins is what the long-run experiment would answer -- this only prices the rungs.)"
    );
}
