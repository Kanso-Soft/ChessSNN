use super::actor::Actor;
use super::ledger::CreditLedger;
use super::types::{GameResult, GameSummary, SelfPlayConfig, SelfPlayTelemetry};
use crate::engine::arbiter::{TrainingArbiter, TrainingOwner};
use crate::snn::FlyConnectome;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

const RECENT_GAMES_KEPT: usize = 20;

/// Games between Oja/BCM regularisation passes.
///
/// Without this the Top-K feedback loop drives a subpopulation of claws to the
/// ±2.0 clamp and nothing ever pulls them back: the arena runs the same pass
/// every 50 games, and a self-play session without it ends with ~6% of all
/// synapses pinned at the clamp. It is applied here, under the learner's lock
/// and *before* the snapshot is published, so the next batch's actors play
/// against the regularised brain rather than the saturated one.
const SLEEP_INTERVAL_GAMES: u64 = 50;

/// Live, per-game progress counters.
///
/// The learner only writes telemetry once an entire batch has finished, which
/// with the default configuration is minutes apart. Without these counters the
/// UI would sit on frozen numbers for that whole stretch, which looks exactly
/// like a hung trainer. Actors fold each *finished* game in as it completes, so
/// `telemetry()` can add the in-flight progress to the committed totals on
/// every poll.
///
/// Every field is a counter that is only ever incremented by actor threads and
/// only ever zeroed by the learner after the actor pool has been joined, so
/// `Relaxed` ordering is sufficient.
pub struct LiveProgress {
    games_completed: AtomicU64,
    white_wins: AtomicU64,
    black_wins: AtomicU64,
    draws: AtomicU64,
    plies_total: AtomicU64,
    blunder_events: AtomicU64,
    /// `f32::to_bits`, summed with a compare-exchange loop: atomic float add is
    /// not a thing, and the value only needs to be consistent when read back.
    entropy_sum_bits: AtomicU32,
    entropy_n: AtomicU64,
}

impl LiveProgress {
    pub fn new() -> Self {
        Self {
            games_completed: AtomicU64::new(0),
            white_wins: AtomicU64::new(0),
            black_wins: AtomicU64::new(0),
            draws: AtomicU64::new(0),
            plies_total: AtomicU64::new(0),
            blunder_events: AtomicU64::new(0),
            entropy_sum_bits: AtomicU32::new(0),
            entropy_n: AtomicU64::new(0),
        }
    }

    /// Fold one finished game into the live view. Called from actor threads.
    pub fn record_game(&self, s: &GameSummary) {
        self.games_completed.fetch_add(1, Ordering::Relaxed);
        self.plies_total.fetch_add(s.plies as u64, Ordering::Relaxed);
        self.blunder_events
            .fetch_add(s.blunder_events as u64, Ordering::Relaxed);
        match s.result {
            GameResult::WhiteWin => {
                self.white_wins.fetch_add(1, Ordering::Relaxed);
            }
            GameResult::BlackWin => {
                self.black_wins.fetch_add(1, Ordering::Relaxed);
            }
            GameResult::Draw => {
                self.draws.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.add_entropy(s.mean_policy_entropy);
        self.entropy_n.fetch_add(1, Ordering::Relaxed);
    }

    fn add_entropy(&self, v: f32) {
        let mut bits = self.entropy_sum_bits.load(Ordering::Relaxed);
        loop {
            let new = (f32::from_bits(bits) + v).to_bits();
            match self.entropy_sum_bits.compare_exchange_weak(
                bits,
                new,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => bits = current,
            }
        }
    }
    fn entropy_sum(&self) -> f32 {
        f32::from_bits(self.entropy_sum_bits.load(Ordering::Relaxed))
    }

    /// Zero the in-flight view.
    ///
    /// Called by the learner strictly after the actor pool has been joined, so
    /// no actor thread can be mid-`record_game`. The learner then adds the same
    /// games to the committed totals, which is why clearing here cannot drop
    /// work: the two sides swap simultaneously.
    pub fn reset(&self) {
        self.games_completed.store(0, Ordering::Relaxed);
        self.white_wins.store(0, Ordering::Relaxed);
        self.black_wins.store(0, Ordering::Relaxed);
        self.draws.store(0, Ordering::Relaxed);
        self.plies_total.store(0, Ordering::Relaxed);
        self.blunder_events.store(0, Ordering::Relaxed);
        self.entropy_sum_bits.store(0, Ordering::Relaxed);
        self.entropy_n.store(0, Ordering::Relaxed);
    }
    fn snapshot(&self) -> LiveSnapshot {
        LiveSnapshot {
            games_completed: self.games_completed.load(Ordering::Relaxed),
            white_wins: self.white_wins.load(Ordering::Relaxed),
            black_wins: self.black_wins.load(Ordering::Relaxed),
            draws: self.draws.load(Ordering::Relaxed),
            plies_total: self.plies_total.load(Ordering::Relaxed),
            blunder_events: self.blunder_events.load(Ordering::Relaxed),
            entropy_sum: self.entropy_sum(),
            entropy_n: self.entropy_n.load(Ordering::Relaxed),
        }
    }
}

struct LiveSnapshot {
    games_completed: u64,
    white_wins: u64,
    black_wins: u64,
    draws: u64,
    plies_total: u64,
    blunder_events: u64,
    entropy_sum: f32,
    entropy_n: u64,
}

/// Monotonic milliseconds since the first timing query (used for live games/min).
fn now_ms() -> u64 {
    static START_EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let origin = START_EPOCH.get_or_init(Instant::now);
    origin.elapsed().as_millis() as u64 + 1
}

/// Add an `f32` into an `AtomicU32` holding `to_bits` of a running sum.
fn add_entropy_bits(bits: &AtomicU32, v: f32) {
    let mut cur = bits.load(Ordering::Relaxed);
    loop {
        let new = (f32::from_bits(cur) + v).to_bits();
        match bits.compare_exchange_weak(cur, new, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

/// Background self-play trainer.
///
/// # Actor / learner split
///
/// Actors play against an **immutable snapshot** of the connectome held behind
/// an `Arc`, taken once per batch. They never hold a lock while playing: a
/// reader clones the `Arc` and releases the `RwLock` immediately, so N threads
/// search concurrently with zero synchronisation. That is possible only because
/// `evaluate` takes `&self` — with the old `&mut self` signature no form of
/// search parallelism was expressible at all.
///
/// The learner is the single writer. It merges the actors' credit ledgers,
/// applies one update under the connectome mutex, and publishes a fresh
/// snapshot. Actors therefore compute gradients against a snapshot that is at
/// most one batch stale, which is ordinary off-policy staleness for
/// asynchronous RL and is reported as such in the telemetry.
pub struct SelfPlayRunner {
    pub is_running: Arc<AtomicBool>,
    pub is_paused: Arc<AtomicBool>,

    /// Read-only snapshot the actors play against.
    snapshot: Arc<RwLock<Arc<FlyConnectome>>>,
    /// The live brain. Only the learner writes to it.
    trainee: Arc<Mutex<FlyConnectome>>,

    config: Arc<RwLock<SelfPlayConfig>>,
    telemetry: Arc<RwLock<SelfPlayTelemetry>>,
    arbiter: Arc<TrainingArbiter>,

    games_completed: Arc<AtomicU64>,

    /// In-flight games finished since the last batch committed. Actors write to
    /// it; the learner zeroes it once the batch is folded into the committed
    /// totals, so the two never double-count.
    live: Arc<LiveProgress>,
    /// Wall-clock start of the current session, for the live games/min readout.
    session_start_ms: Arc<AtomicU64>,
    /// Session-cumulative entropy, stored as `f32::to_bits` so the live poll can
    /// fold in in-flight games without the committed mean being overwritten by
    /// each batch.
    cum_entropy_sum_bits: Arc<AtomicU32>,
    cum_entropy_n: Arc<AtomicU64>,

    /// Handle of the learner/actor worker so a shutdown can wait for the final
    /// brain persist instead of the process being killed mid-batch.
    worker: Arc<Mutex<Option<std::thread::JoinHandle<()>>>>,
}

impl SelfPlayRunner {
    pub fn new(
        trainee: Arc<Mutex<FlyConnectome>>,
        arbiter: Arc<TrainingArbiter>,
    ) -> Self {
        let initial = trainee
            .lock()
            .map(|b| Arc::new(b.clone()))
            .unwrap_or_else(|p| Arc::new(p.into_inner().clone()));

        Self {
            is_running: Arc::new(AtomicBool::new(false)),
            is_paused: Arc::new(AtomicBool::new(false)),
            snapshot: Arc::new(RwLock::new(initial)),
            trainee,
            config: Arc::new(RwLock::new(SelfPlayConfig::default())),
            telemetry: Arc::new(RwLock::new(SelfPlayTelemetry::default())),
            arbiter,
            games_completed: Arc::new(AtomicU64::new(0)),
            live: Arc::new(LiveProgress::new()),
            session_start_ms: Arc::new(AtomicU64::new(0)),
            cum_entropy_sum_bits: Arc::new(AtomicU32::new(0)),
            cum_entropy_n: Arc::new(AtomicU64::new(0)),
            worker: Arc::new(Mutex::new(None)),
        }
    }

    /// Stop the session and block until the learner has persisted the brain.
    ///
    /// The worker's final persist only runs if the loop is allowed to exit;
    /// killing the process mid-session throws away every weight written since
    /// the last periodic save. Window-close routes through here.
    pub fn shutdown_and_join(&self) {
        self.stop();
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let deadline = Instant::now() + std::time::Duration::from_secs(5);
                while !handle.is_finished() && Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
            }
        }
    }

    pub fn config(&self) -> SelfPlayConfig {
        self.config
            .read()
            .map(|c| c.clone())
            .unwrap_or_default()
    }

    pub fn set_config(&self, cfg: SelfPlayConfig) {
        if let Ok(mut c) = self.config.write() {
            *c = cfg.sanitised();
        }
    }

    pub fn telemetry(&self) -> SelfPlayTelemetry {
        let mut t = self
            .telemetry
            .read()
            .map(|t| t.clone())
            .unwrap_or_default();

        let live = self.live.snapshot();
        if live.games_completed > 0 {
            // Fold in the games the actors finished since the last batch
            // committed, so a poll mid-batch sees progress instead of a frozen
            // snapshot from minutes ago.
            t.games_completed += live.games_completed;
            t.white_wins += live.white_wins;
            t.black_wins += live.black_wins;
            t.draws += live.draws;
            t.plies_total += live.plies_total;
            t.blunder_events += live.blunder_events;
            if t.games_completed > 0 {
                t.mean_game_length = t.plies_total as f32 / t.games_completed as f32;
            }
            if live.entropy_n > 0 {
                // Fold the live games into the session-cumulative mean.
                let cum_n = self.cum_entropy_n.load(Ordering::Relaxed);
                let cum_sum = f32::from_bits(self.cum_entropy_sum_bits.load(Ordering::Relaxed));
                let n = cum_n + live.entropy_n;
                if n > 0 {
                    t.mean_policy_entropy = (cum_sum + live.entropy_sum) / n as f32;
                }
            }
        }

        t.is_running = self.is_running.load(Ordering::Relaxed);
        t.is_paused = self.is_paused.load(Ordering::Relaxed);

        // Live rate: over the whole session, not just up to the last batch.
        let start_ms = self.session_start_ms.load(Ordering::Relaxed);
        if t.is_running && start_ms > 0 {
            let elapsed_min = now_ms().saturating_sub(start_ms) as f32 / 60_000.0;
            if elapsed_min > 0.0 {
                t.games_per_min = t.games_completed as f32 / elapsed_min;
            }
        }

        t
    }

    pub fn pause(&self) {
        self.is_paused.store(true, Ordering::SeqCst);
    }

    pub fn resume(&self) {
        self.is_paused.store(false, Ordering::SeqCst);
    }

    /// Request a stop. The worker finishes the current ply and exits; the claim
    /// on the connectome is released by the worker thread on its way out.
    pub fn stop(&self) {
        self.is_running.store(false, Ordering::SeqCst);
        self.is_paused.store(false, Ordering::SeqCst);
    }

    /// Start the self-play session.
    ///
    /// Fails if another subsystem owns the connectome.
    pub fn start(&self, cfg: Option<SelfPlayConfig>) -> Result<(), TrainingOwner> {
        if let Some(c) = cfg {
            self.set_config(c);
        }
        if self.is_running.load(Ordering::SeqCst) {
            return Ok(());
        }

        let claim = self.arbiter.try_acquire(TrainingOwner::SelfPlay)?;
        self.is_running.store(true, Ordering::SeqCst);
        self.is_paused.store(false, Ordering::SeqCst);

        // Fresh session: all live and cumulative counters start at zero so the
        // first poll shows a clean baseline instead of the previous run's tail.
        self.live.reset();
        self.games_completed.store(0, Ordering::SeqCst);
        self.cum_entropy_sum_bits.store(0, Ordering::SeqCst);
        self.cum_entropy_n.store(0, Ordering::SeqCst);
        self.session_start_ms.store(now_ms(), Ordering::SeqCst);

        let is_running = self.is_running.clone();
        let is_paused = self.is_paused.clone();
        let snapshot = self.snapshot.clone();
        let trainee = self.trainee.clone();
        let config = self.config.clone();
        let telemetry = self.telemetry.clone();
        let games_completed = self.games_completed.clone();
        let live = self.live.clone();
        let cum_entropy_sum_bits = self.cum_entropy_sum_bits.clone();
        let cum_entropy_n = self.cum_entropy_n.clone();

        if let Ok(mut t) = telemetry.write() {
            *t = SelfPlayTelemetry {
                is_running: true,
                num_workers: config.read().map(|c| c.num_workers).unwrap_or(1),
                ..Default::default()
            };
        }

        let worker = std::thread::spawn(move || {
            let _claim = claim; // released when this thread returns
            let session_start = Instant::now();

            // Rayon pool sized from the config, so the UI and the learner keep
            // a core each instead of competing with the actors.
            let cfg0 = config.read().map(|c| c.clone()).unwrap_or_default().sanitised();
            let pool = match rayon::ThreadPoolBuilder::new()
                .num_threads(cfg0.num_workers)
                .thread_name(|i| format!("selfplay-actor-{i}"))
                .build()
            {
                Ok(p) => p,
                Err(e) => {
                    if let Ok(mut t) = telemetry.write() {
                        t.last_error = Some(format!(
                            "{}: {e}",
                            crate::i18n::tr(
                                "Failed to create thread pool",
                                "Не удалось создать пул потоков",
                                "Не вдалося створити пул потоків",
                            )
                        ));
                        t.is_running = false;
                    }
                    is_running.store(false, Ordering::SeqCst);
                    return;
                }
            };

            // Actors are long-lived: ~6.5 MB of ledger and ~1.3 MB of scratch
            // each, allocated once for the whole session.
            let mut actors: Vec<Actor> = (0..cfg0.num_workers).map(|_| Actor::new()).collect();
            let mut seed_counter: u64 = 0xA5A5_1234_5678_9ABC;
            let mut merged = CreditLedger::new();
            let mut batches: u64 = 0;

            while is_running.load(Ordering::SeqCst) {
                let cfg = config
                    .read()
                    .map(|c| c.clone())
                    .unwrap_or_default()
                    .sanitised();

                // Take the snapshot once per batch; the lock is released
                // immediately so actors never contend on it.
                let snap: Arc<FlyConnectome> = match snapshot.read() {
                    Ok(g) => g.clone(),
                    Err(p) => p.into_inner().clone(),
                };
                let soa = Arc::new(crate::snn::ConnectomeSoA::from_connectome(&snap));

                let games_per_actor = cfg.batch_games.max(1);
                let run_flag = &is_running;
                let pause_flag = &is_paused;
                let cfg_ref = &cfg;
                let snap_ref: &FlyConnectome = &snap;
                let soa_ref: &crate::snn::ConnectomeSoA = &soa;

                let summaries: Vec<GameSummary> = pool.install(|| {
                    actors
                        .par_iter_mut()
                        .enumerate()
                        .flat_map_iter(|(i, actor)| {
                            let mut rng =
                                StdRng::seed_from_u64(seed_counter ^ ((i as u64) << 32));
                            let mut out = Vec::with_capacity(games_per_actor as usize);
                            for _ in 0..games_per_actor {
                                if !run_flag.load(Ordering::Relaxed) {
                                    break;
                                }
                                if let Some(s) = actor.play_game_with_soa(
                                    snap_ref, Some(soa_ref), cfg_ref, &mut rng, run_flag, pause_flag,
                                ) {
                                    // Count the game the instant it lands, not
                                    // when the whole batch finishes: this is
                                    // what keeps the UI moving during a batch
                                    // that can take minutes to complete.
                                    live.record_game(&s);
                                    out.push(s);
                                }
                            }
                            out
                        })
                        .collect()
                });

                seed_counter = seed_counter.wrapping_mul(6364136223846793005).wrapping_add(1);

                if summaries.is_empty() {
                    // Stopped before a single game finished.
                    continue;
                }

                // The actor pool is joined here, so no actor can be mid-game.
                // Fold the in-flight view into the committed totals by clearing
                // it *before* the fetch_add below: the committed side then
                // picks the games up, and the two never sum to 2x.
                live.reset();

                // ---- learner: single writer ----
                merged.clear_credit();
                for actor in actors.iter_mut() {
                    merged.merge(&actor.ledger);
                    actor.ledger.clear_credit();
                }

                let (norm, generation) = {
                    let mut brain = match trainee.lock() {
                        Ok(b) => b,
                        Err(p) => p.into_inner(),
                    };
                    let norm = merged.apply_to(&mut brain, cfg.credit_scale);

                    // A batch lands `num_workers * batch_games` games at once,
                    // which can step straight over a multiple of the interval,
                    // so trigger on *crossing* a boundary rather than landing on
                    // one — otherwise the pass would never fire at typical
                    // worker counts.
                    let played_before = brain.games_played;
                    brain.games_played += summaries.len() as u64;
                    brain.generation = (brain.games_played / 3) + 1;

                    // Periodic regularisation: pulls clamps back toward the
                    // SLEEP_OJA_RHO shell and gives permanently silent cells the
                    // symmetric BCM push the O(K) per-ply pass cannot deliver.
                    // The learner is the sole writer here, so this needs no
                    // extra lock.
                    let crossed = played_before / SLEEP_INTERVAL_GAMES
                        != brain.games_played / SLEEP_INTERVAL_GAMES;
                    if crossed {
                        brain.sleep_consolidation(None);
                    }

                    (norm, brain.generation)
                };

                // Publish the new snapshot for the next batch.
                {
                    let fresh = match trainee.lock() {
                        Ok(b) => Arc::new(b.clone()),
                        Err(p) => Arc::new(p.into_inner().clone()),
                    };
                    if let Ok(mut s) = snapshot.write() {
                        *s = fresh;
                    }
                }

                batches += 1;
                games_completed.fetch_add(summaries.len() as u64, Ordering::Relaxed);

                if let Ok(mut t) = telemetry.write() {
                    for s in &summaries {
                        match s.result {
                            GameResult::WhiteWin => t.white_wins += 1,
                            GameResult::BlackWin => t.black_wins += 1,
                            GameResult::Draw => t.draws += 1,
                        }
                        t.plies_total += s.plies as u64;
                        t.blunder_events += s.blunder_events as u64;
                    }
                    t.games_completed = games_completed.load(Ordering::Relaxed);
                    t.batches_applied = batches;
                    t.last_update_norm = norm;
                    t.generation = generation;
                    t.num_workers = cfg.num_workers;

                    let elapsed_min = session_start.elapsed().as_secs_f32() / 60.0;
                    t.games_per_min = if elapsed_min > 0.0 {
                        t.games_completed as f32 / elapsed_min
                    } else {
                        0.0
                    };
                    t.mean_game_length = if t.games_completed > 0 {
                        t.plies_total as f32 / t.games_completed as f32
                    } else {
                        0.0
                    };

                    let entropy_sum: f32 =
                        summaries.iter().map(|s| s.mean_policy_entropy).sum();
                    // Session-cumulative mean, so one cold batch cannot make the
                    // health metric look collapsed (or elated) on its own.
                    add_entropy_bits(&cum_entropy_sum_bits, entropy_sum);
                    cum_entropy_n.fetch_add(summaries.len() as u64, Ordering::Relaxed);
                    let n = cum_entropy_n.load(Ordering::Relaxed);
                    t.mean_policy_entropy = f32::from_bits(cum_entropy_sum_bits.load(Ordering::Relaxed)) / n as f32;

                    for s in summaries {
                        t.recent_games.push(s);
                    }
                    let overflow = t.recent_games.len().saturating_sub(RECENT_GAMES_KEPT);
                    if overflow > 0 {
                        t.recent_games.drain(0..overflow);
                    }
                }

                // Persist off the hot path.
                if batches % 5 == 0 {
                    let seq = crate::persistence::next_save_seq();
                    let snap_for_save = match trainee.lock() {
                        Ok(b) => b.clone(),
                        Err(p) => p.into_inner().clone(),
                    };
                    std::thread::spawn(move || {
                        let _ = crate::persistence::save_persistent_brain_seq(&snap_for_save, seq);
                    });
                }
            }

            // Final persist on the way out.
            let final_brain = match trainee.lock() {
                Ok(b) => b.clone(),
                Err(p) => p.into_inner().clone(),
            };
            let _ = crate::persistence::save_persistent_brain(&final_brain);

            if let Ok(mut t) = telemetry.write() {
                t.is_running = false;
                t.is_paused = false;
            }
            is_running.store(false, Ordering::SeqCst);
        });

        // Keep the handle so window-close can wait for the final brain persist.
        if let Ok(mut guard) = self.worker.lock() {
            *guard = Some(worker);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Termination;
    use crate::snn::BrainIO;

    /// The bug this guards against: telemetry was written only at batch
    /// boundaries, so with a batch of 8 games the UI polled frozen numbers for
    /// the whole batch. A finished game must be visible to a poll *before* the
    /// batch commits.
    #[test]
    fn live_progress_visible_between_batches() {
        let runner = SelfPlayRunner::new(
            Arc::new(Mutex::new(BrainIO::create_default_pretrained_brain_seeded(11))),
            Arc::new(TrainingArbiter::new()),
        );

        // No games yet: the live view is a no-op, telemetry stays at zero.
        let t0 = runner.telemetry();
        assert_eq!(t0.games_completed, 0);

        // One finished game lands in the live view without any batch commit.
        let summary = GameSummary {
            result: GameResult::WhiteWin,
            termination: Termination::PlyLimit,
            plies: 40,
            mean_policy_entropy: 1.5,
            blunder_events: 2,
            opening_uci: "e2e4".to_string(),
            final_fen: "8/8/8/8/8/8/8/8 w - - 0 1".to_string(),
        };
        runner.live.record_game(&summary);

        let t1 = runner.telemetry();
        assert_eq!(t1.games_completed, 1, "a finished game must be visible immediately");
        assert_eq!(t1.white_wins, 1);
        assert_eq!(t1.plies_total, 40);
        assert_eq!(t1.blunder_events, 2);
        assert_eq!(t1.mean_game_length, 40.0);
        assert!((t1.mean_policy_entropy - 1.5).abs() < 1e-5);

        // The learner folds the batch in and clears the live view. After that a
        // poll must still see the game — once, not twice.
        runner.live.reset();
        runner
            .games_completed
            .fetch_add(1, Ordering::SeqCst);
        add_entropy_bits(&runner.cum_entropy_sum_bits, 1.5);
        runner.cum_entropy_n.fetch_add(1, Ordering::SeqCst);
        {
            // Exactly what the learner writes at batch commit.
            let mut t = runner.telemetry.write().unwrap();
            t.games_completed = runner.games_completed.load(Ordering::SeqCst);
            t.white_wins = 1;
            t.mean_policy_entropy = f32::from_bits(runner.cum_entropy_sum_bits.load(Ordering::SeqCst))
                / runner.cum_entropy_n.load(Ordering::SeqCst) as f32;
        }

        let t2 = runner.telemetry();
        assert_eq!(t2.games_completed, 1, "committed game must not be double-counted");
        assert_eq!(t2.white_wins, 1);
        assert!((t2.mean_policy_entropy - 1.5).abs() < 1e-5);
    }

    /// `record_game` is called from actor threads; a read-modify-write race
    /// would lose games. This hammers it from several threads and checks the
    /// totals sum correctly.
    #[test]
    fn live_progress_is_thread_safe() {
        let live = LiveProgress::new();
        const N: usize = 4000;
        let summary = GameSummary {
            result: GameResult::Draw,
            termination: Termination::PlyLimit,
            plies: 10,
            mean_policy_entropy: 1.0,
            blunder_events: 1,
            opening_uci: String::new(),
            final_fen: String::new(),
        };

        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..N {
                        live.record_game(&summary);
                    }
                });
            }
        });

        let snap = live.snapshot();
        assert_eq!(snap.games_completed, (8 * N) as u64);
        assert_eq!(snap.draws, (8 * N) as u64);
        assert_eq!(snap.plies_total, (8 * N * 10) as u64);
        assert_eq!(snap.blunder_events, (8 * N) as u64);
        assert_eq!(snap.entropy_n, (8 * N) as u64);
        assert!((snap.entropy_sum - (8 * N) as f32).abs() < 1.0);
    }

    /// Regression: bumping on the exact multiple of the interval never fired at
    /// real worker counts, because a batch steps `num_workers * batch_games`
    /// games at once and skips over it.
    #[test]
    fn sleep_boundary_is_detected_on_crossing() {
        // A batch that steps 48 -> 112 crosses the 50 boundary even though
        // neither endpoint is a multiple of 50.
        let before: u64 = 48;
        let after: u64 = 112;
        assert!(before / SLEEP_INTERVAL_GAMES != after / SLEEP_INTERVAL_GAMES);

        // And a batch that stays within one interval must not trigger.
        let same = 112 + 30;
        assert_eq!(after / SLEEP_INTERVAL_GAMES, same / SLEEP_INTERVAL_GAMES);
    }
}
