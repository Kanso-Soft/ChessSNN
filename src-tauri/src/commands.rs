use crate::chess::{generate_legal_moves, Board, Color, PieceType, Square};
use crate::engine::{ArenaRunner, ArenaTelemetry, CoachAnalysis, CoachEngine, PostMortemDistillReport, SearchEngine};
use crate::snn::{BrainIO, EvalScratch, FlyConnectome, RootCtx, SleepReport};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use tauri::State;

#[inline]
fn lock_or_err<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>, String> {
    mutex.lock().map_err(|_| {
        crate::i18n::tr(
            "Internal state was corrupted after a thread panic",
            "Внутреннее состояние повреждено после сбоя потока",
            "Внутрішній стан пошкоджено після збою потоку",
        )
        .to_string()
    })
}

#[tauri::command]
pub async fn frontend_ready(
    window: tauri::WebviewWindow,
    tracker: State<'_, Arc<crate::desktop::WindowTracker>>,
) -> Result<(), String> {
    tracker.show_once(&window);
    crate::desktop::log_event(&format!("Frontend ready: {}", window.label()));
    Ok(())
}

#[tauri::command]
pub async fn set_app_language(lang: String) -> Result<String, String> {
    Ok(crate::i18n::set_lang(&lang).as_code().to_string())
}

#[tauri::command]
pub async fn get_app_language() -> Result<String, String> {
    Ok(crate::i18n::current_lang().as_code().to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoardStateDto {
    pub fen: String,
    pub turn: String, // "w" or "b"
    pub in_check: bool,
    pub is_game_over: bool,
    pub game_result: Option<String>,
    pub legal_moves: Vec<String>, // List of UCIs
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
}

pub struct AppState {
    pub board: Arc<Mutex<Board>>,
    pub connectome: Arc<Mutex<FlyConnectome>>,
    pub arena_runner: Arc<ArenaRunner>,
    pub distillation_trainer: Arc<crate::engine::DistillationTrainer>,
    pub syzygy_engine: Arc<crate::engine::SyzygyEngine>,
    pub training_arbiter: Arc<crate::engine::TrainingArbiter>,
    pub self_play_runner: Arc<crate::engine::SelfPlayRunner>,
    /// Built lazily: seven members plus their SoA mirrors cost about 66 MB, so
    /// the swarm is only materialised if the user actually asks for it.
    ///
    /// Held as an `Arc` so a caller can clone it out and drop the lock before
    /// searching. `decide` runs for hundreds of milliseconds and needs nothing
    /// from the live connectome, so holding either mutex across it would
    /// serialise the whole backend behind one move.
    ///
    /// Cached topology. Building costs ~50-100 ms over 524,288 claws, so it is
    /// never rebuilt from a search — only on demand or after training.
    pub graph_cache: Arc<Mutex<Option<crate::snn::ConnectomeGraphTopology>>>,
    /// Set when the brain file could not be read at startup and was archived.
    /// Surfaced to the UI so a silent recovery cannot go unnoticed.
    pub brain_recovery: Arc<Mutex<Option<crate::persistence::BrainRecoveryNotice>>>,
}

fn build_board_state_dto(board: &mut Board) -> BoardStateDto {
    let turn = match board.side_to_move {
        Color::White => "w".to_string(),
        Color::Black => "b".to_string(),
    };
    let in_check = board.in_check(board.side_to_move);
    let legal = generate_legal_moves(board);

    let (is_game_over, game_result) = if legal.is_empty() {
        if in_check {
            let res = match board.side_to_move {
                Color::White => crate::i18n::tr("Black wins (Checkmate)", "Победа Чёрных (Мат)", "Перемога Чорних (Мат)"),
                Color::Black => crate::i18n::tr("White wins (Checkmate)", "Победа Белых (Мат)", "Перемога Білих (Мат)"),
            };
            (true, Some(res.to_string()))
        } else {
            (
                true,
                Some(crate::i18n::tr("Draw (Stalemate)", "Ничья (Пат)", "Нічия (Пат)").to_string()),
            )
        }
    } else if board.is_repetition() || board.halfmove_clock >= 100 {
        (
            true,
            Some(
                crate::i18n::tr(
                    "Draw (50-move rule or threefold repetition)",
                    "Ничья (Правило 50 ходов или 3-кратное повторение)",
                    "Нічия (Правило 50 ходів або 3-разове повторення)",
                )
                .to_string(),
            ),
        )
    } else {
        (false, None)
    };

    BoardStateDto {
        fen: board.to_fen(),
        turn,
        in_check,
        is_game_over,
        game_result,
        legal_moves: legal.iter().map(|m| m.to_uci()).collect(),
        halfmove_clock: board.halfmove_clock,
        fullmove_number: board.fullmove_number,
    }
}

#[tauri::command]
pub async fn get_board_state(state: State<'_, AppState>) -> Result<BoardStateDto, String> {
    let mut board = lock_or_err(&state.board)?.clone();
    Ok(build_board_state_dto(&mut board))
}

#[tauri::command]
pub async fn make_player_move(
    from: String,
    to: String,
    promotion: Option<String>,
    state: State<'_, AppState>,
) -> Result<BoardStateDto, String> {
    let from_sq = Square::from_algebraic(&from).ok_or_else(|| {
        crate::i18n::tr(
            "Invalid from square",
            "Некорректное начальное поле",
            "Некоректне початкове поле",
        )
        .to_string()
    })?;
    let to_sq = Square::from_algebraic(&to).ok_or_else(|| {
        crate::i18n::tr(
            "Invalid to square",
            "Некорректное целевое поле",
            "Некоректне цільове поле",
        )
        .to_string()
    })?;

    let promo = match promotion.as_deref() {
        Some("q") | Some("Q") => Some(PieceType::Queen),
        Some("r") | Some("R") => Some(PieceType::Rook),
        Some("b") | Some("B") => Some(PieceType::Bishop),
        Some("n") | Some("N") => Some(PieceType::Knight),
        _ => None,
    };

    let mut board = lock_or_err(&state.board)?;
    let legal = generate_legal_moves(&mut board);

    // Find matching legal move
    let matched_move = legal.into_iter().find(|m| {
        if m.from != from_sq || m.to != to_sq {
            return false;
        }
        if m.promotion.is_some() {
            promo.is_none() || m.promotion == promo || promo == Some(PieceType::Queen)
        } else {
            true
        }
    });

    match matched_move {
        Some(m) => {
            if board.make_move(m) {
                Ok(build_board_state_dto(&mut board))
            } else {
                Err(crate::i18n::tr(
                    "Illegal move execution",
                    "Ошибка выполнения недопустимого хода",
                    "Помилка виконання неприпустимого ходу",
                )
                .to_string())
            }
        }
        None => Err(crate::i18n::tr(
            "Move is not in legal move list",
            "Ход отсутствует в списке легальных ходов",
            "Хід відсутній у списку легальних ходів",
        )
        .to_string()),
    }
}

#[tauri::command]
pub async fn undo_player_move(
    steps: Option<usize>,
    state: State<'_, AppState>,
) -> Result<BoardStateDto, String> {
    let mut board = lock_or_err(&state.board)?;
    let count = steps.unwrap_or(1).clamp(1, 100);
    for _ in 0..count {
        if board.undo().is_none() {
            break;
        }
    }
    Ok(build_board_state_dto(&mut board))
}

#[tauri::command]
pub async fn reset_board(state: State<'_, AppState>) -> Result<BoardStateDto, String> {
    let mut board = lock_or_err(&state.board)?;
    *board = Board::default();
    state.arena_runner.reset_board();
    Ok(build_board_state_dto(&mut board))
}

#[tauri::command]
pub async fn load_fen(fen: String, state: State<'_, AppState>) -> Result<BoardStateDto, String> {
    let new_board = Board::from_fen(&fen)?;
    let mut board = lock_or_err(&state.board)?;
    *board = new_board;
    Ok(build_board_state_dto(&mut board))
}

#[tauri::command]
pub async fn get_coach_analysis(
    depth: Option<u8>,
    time_limit_ms: Option<u64>,
    engine_type: Option<String>,
    state: State<'_, AppState>,
) -> Result<CoachAnalysis, String> {
    let board_arc = state.board.clone();
    let connectome_arc = state.connectome.clone();

    // Spawn on blocking pool to ensure zero frame drop on UI thread
    tauri::async_runtime::spawn_blocking(move || {
        let mut board = lock_or_err(&board_arc)?.clone();
        let d = depth.unwrap_or(3).clamp(1, 6);
        let t = time_limit_ms.unwrap_or(400).clamp(50, 3000);
        let eng = engine_type.unwrap_or_else(|| "fly".to_string());

        let analysis = match eng.as_str() {
            "stockfish" => {
                if crate::engine::RealStockfishUci::is_available() {
                    CoachEngine::analyze_real_stockfish(&mut board, d, t, None)
                } else {
                    CoachEngine::analyze_classical(&mut board, d, t)
                }
            }
            "classic" => CoachEngine::analyze_classical(&mut board, d, t),
            _ => {
                let brain = lock_or_err(&connectome_arc)?.clone();
                // One-shot analysis of a supplied FEN: the context is derived
                // from the position, since no game history is available here.
                let ctx = RootCtx::for_position(&board);
                let mut scratch = EvalScratch::new();
                CoachEngine::analyze(&mut board, &brain, &ctx, &mut scratch, d, t)
            }
        };
        Ok(analysis)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn get_fly_move(
    depth: Option<u8>,
    time_limit_ms: Option<u64>,
    opponent_type: Option<String>,
    state: State<'_, AppState>,
) -> Result<Option<String>, String> {
    let board_arc = state.board.clone();
    let connectome_arc = state.connectome.clone();
    let arena_runner = state.arena_runner.clone();

    tauri::async_runtime::spawn_blocking(move || {
        let d = depth.unwrap_or(3).clamp(1, 6);
        let t = time_limit_ms.unwrap_or(300).clamp(50, 3000);
        let opp = opponent_type.unwrap_or_else(|| "fly".to_string());

        // Clone the board and drop the lock before searching so concurrent reads,
        // board resets, and UI commands never stall behind a multi-second search.
        let (mut board_copy, root_fen, book_move) = {
            let mut board = lock_or_err(&board_arc)?;
            let fen = board.to_fen();
            let bm = if opp != "stockfish" && opp != "classic" && arena_runner.get_opening_book_enabled() {
                crate::chess::OpeningBook::probe(&mut board)
            } else {
                None
            };
            (board.clone(), fen, bm)
        };

        let chosen_move = if let Some(bm) = book_move {
            Some(bm)
        } else {
            match opp.as_str() {
                "stockfish" => {
                    let mut picked = None;
                    if crate::engine::RealStockfishUci::is_available() {
                        if let Ok(Some((uci, _))) =
                            crate::engine::RealStockfishUci::search_best_move(&root_fen, d, t, None)
                        {
                            let legal = generate_legal_moves(&mut board_copy);
                            picked = legal.iter().find(|m| m.to_uci() == uci).copied();
                        }
                    }
                    if picked.is_none() {
                        let mut bot = crate::engine::ClassicalBot::new();
                        picked = bot.search_best_move(&mut board_copy, d, t).map(|(m, _)| m);
                    }
                    picked
                }
                "classic" => {
                    let mut bot = crate::engine::ClassicalBot::new();
                    bot.search_best_move(&mut board_copy, d, t).map(|(m, _)| m)
                }
                "fly_alphabeta" => {
                    let brain = lock_or_err(&connectome_arc)?.clone();
                    let soa = crate::snn::ConnectomeSoA::from_connectome(&brain);
                    let ctx = RootCtx::for_position(&board_copy);
                    let mut scratch = EvalScratch::new();
                    let mut engine = SearchEngine::new();
                    engine
                        .search_best_move_with_soa(&mut board_copy, &brain, &ctx, &mut scratch, d, t, Some(&soa))
                        .map(|(m, _)| m)
                }
                _ => {
                    let brain = lock_or_err(&connectome_arc)?.clone();
                    let soa = crate::snn::ConnectomeSoA::from_connectome(&brain);
                    let ctx = RootCtx::for_position(&board_copy);
                    let mut scratch = EvalScratch::new();
                    let mut mcts = crate::engine::MctsEngine::new();
                    let max_sims = (d as u32) * 500;
                    if let Some((m, _, stats)) =
                        mcts.search_best_move_with_soa(&mut board_copy, &brain, &ctx, &mut scratch, max_sims, t, Some(&soa))
                    {
                        println!(
                            "[MCTS PUCT] Move: {} (Simulations: {}, Q: {:.3}, Syzygy hits: {})",
                            m.to_uci(),
                            stats.simulations_completed,
                            stats.root_q,
                            stats.syzygy_hits
                        );
                        Some(m)
                    } else {
                        let mut engine = SearchEngine::new();
                        engine
                            .search_best_move_with_soa(&mut board_copy, &brain, &ctx, &mut scratch, d, t, Some(&soa))
                            .map(|(m, _)| m)
                    }
                }
            }
        };

        let Some(m) = chosen_move else {
            return Ok(None);
        };

        // Commit only if the board was not reset/modified while searching.
        let mut board = lock_or_err(&board_arc)?;
        if board.to_fen() != root_fen {
            return Ok(None);
        }
        if board.make_move(m) {
            Ok(Some(m.to_uci()))
        } else {
            Ok(None)
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn start_arena_simulation(
    mode: Option<String>,
    fly_role: Option<String>,
    target_runs: Option<u32>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    state
        .arena_runner
        .start(mode, fly_role, target_runs)
        .map_err(|busy| match crate::i18n::current_lang() {
            crate::i18n::AppLang::En => format!(
                "Training is currently held by {}. Stop it before starting Arena.",
                busy.label()
            ),
            crate::i18n::AppLang::Ru => format!(
                "Обучение уже занято подсистемой: {}. Остановите её, прежде чем запускать Арену.",
                busy.label()
            ),
            crate::i18n::AppLang::Uk => format!(
                "Навчання зараз зайняте підсистемою: {}. Зупиніть її перед запуском Арени.",
                busy.label()
            ),
        })?;
    Ok(())
}

#[tauri::command]
pub async fn set_arena_auto_distill(
    enabled: bool,
    state: State<'_, AppState>,
) -> Result<(), String> {
    state.arena_runner.set_auto_distill(enabled);
    Ok(())
}

#[tauri::command]
pub async fn pause_arena_simulation(state: State<'_, AppState>) -> Result<(), String> {
    state.arena_runner.pause();
    Ok(())
}

#[tauri::command]
pub async fn set_arena_speed(speed: u8, state: State<'_, AppState>) -> Result<(), String> {
    state.arena_runner.set_speed(speed);
    Ok(())
}

#[tauri::command]
pub async fn set_arena_fly_search_mode(mode: String, state: State<'_, AppState>) -> Result<(), String> {
    state.arena_runner.set_fly_search_mode(&mode);
    state.arena_runner.auto_save_state();
    Ok(())
}

#[tauri::command]
pub async fn get_arena_telemetry(state: State<'_, AppState>) -> Result<ArenaTelemetry, String> {
    Ok(state.arena_runner.get_telemetry())
}

#[tauri::command]
pub async fn get_snn_cp_clamp(state: State<'_, AppState>) -> Result<u32, String> {
    Ok(state.arena_runner.get_snn_cp_clamp())
}

#[tauri::command]
pub async fn set_snn_cp_clamp(clamp_cp: u32, state: State<'_, AppState>) -> Result<u32, String> {
    let val = state.arena_runner.set_snn_cp_clamp(clamp_cp);
    state.arena_runner.auto_save_state();
    Ok(val)
}

#[tauri::command]
pub async fn reset_snn_cp_clamp(state: State<'_, AppState>) -> Result<u32, String> {
    let val = state.arena_runner.reset_snn_cp_clamp();
    state.arena_runner.auto_save_state();
    Ok(val)
}

#[tauri::command]
pub async fn get_opening_book_enabled(state: State<'_, AppState>) -> Result<bool, String> {
    Ok(state.arena_runner.get_opening_book_enabled())
}

#[tauri::command]
pub async fn set_opening_book_enabled(enabled: bool, state: State<'_, AppState>) -> Result<bool, String> {
    let val = state.arena_runner.set_opening_book_enabled(enabled);
    state.arena_runner.auto_save_state();
    Ok(val)
}

#[tauri::command]
pub async fn get_equal_conditions(state: State<'_, AppState>) -> Result<bool, String> {
    Ok(state.arena_runner.get_equal_conditions())
}

#[tauri::command]
pub async fn set_equal_conditions(enabled: bool, state: State<'_, AppState>) -> Result<bool, String> {
    let val = state.arena_runner.set_equal_conditions(enabled);
    state.arena_runner.auto_save_state();
    Ok(val)
}

#[tauri::command]
pub async fn get_gpu_accel(state: State<'_, AppState>) -> Result<bool, String> {
    Ok(state.arena_runner.get_gpu_accel())
}

#[tauri::command]
pub async fn set_gpu_accel(enabled: bool, state: State<'_, AppState>) -> Result<bool, String> {
    let val = state.arena_runner.set_gpu_accel(enabled);
    state.arena_runner.auto_save_state();
    Ok(val)
}

#[tauri::command]
pub async fn get_speed_budgets(state: State<'_, AppState>) -> Result<crate::engine::SpeedBudgets, String> {
    Ok(state.arena_runner.get_speed_budgets())
}

#[tauri::command]
pub async fn set_speed_budgets(budgets: crate::engine::SpeedBudgets, state: State<'_, AppState>) -> Result<crate::engine::SpeedBudgets, String> {
    let val = state.arena_runner.set_speed_budgets(budgets);
    state.arena_runner.auto_save_state();
    Ok(val)
}

#[tauri::command]
pub async fn reset_speed_budgets(state: State<'_, AppState>) -> Result<crate::engine::SpeedBudgets, String> {
    let val = state.arena_runner.reset_speed_budgets();
    state.arena_runner.auto_save_state();
    Ok(val)
}

#[tauri::command]
pub async fn export_brain(path: String, state: State<'_, AppState>) -> Result<String, String> {
    let connectome_arc = state.connectome.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let brain = lock_or_err(&connectome_arc)?.clone();
        let p = PathBuf::from(&path);
        BrainIO::save_to_file(&brain, &p)?;
        Ok(format!(
            "{} {}",
            crate::i18n::tr(
                "Brain model exported to",
                "Модель мозга успешно экспортирована в",
                "Модель мозку успішно експортовано до",
            ),
            p.display()
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn load_brain(path: String, state: State<'_, AppState>) -> Result<String, String> {
    let connectome_arc = state.connectome.clone();
    let arena = state.arena_runner.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let p = PathBuf::from(&path);
        let loaded = BrainIO::load_from_file(&p)?;
        let seq = crate::persistence::next_save_seq();
        {
            let mut brain = lock_or_err(&connectome_arc)?;
            *brain = loaded.clone();
        }
        arena.latest_dopamine.store(loaded.dopamine.to_bits(), std::sync::atomic::Ordering::Relaxed);
        arena.current_generation.store(loaded.generation, std::sync::atomic::Ordering::Relaxed);
        let _ = crate::persistence::save_persistent_brain_seq(&loaded, seq);
        arena.is_nte_infused.store(true, std::sync::atomic::Ordering::SeqCst);
        arena.auto_save_state();
        Ok(format!(
            "{} {}",
            crate::i18n::tr(
                "Brain model loaded from",
                "Модель мозга успешно загружена из",
                "Модель мозку успішно завантажено з",
            ),
            p.display()
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn import_nte_brain(
    path: Option<String>,
    state: State<'_, AppState>,
) -> Result<crate::snn::NteTransferReport, String> {
    let connectome_arc = state.connectome.clone();
    let arena = state.arena_runner.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let p_buf = path.map(PathBuf::from);
        let (report, snap, seq) = {
            let mut brain = lock_or_err(&connectome_arc)?;
            let rep = crate::snn::NteConnectomeBridge::infuse_nte_topology(&mut brain, p_buf.as_deref())?;
            arena.latest_dopamine.store(brain.dopamine.to_bits(), std::sync::atomic::Ordering::Relaxed);
            arena.current_generation.store(brain.generation, std::sync::atomic::Ordering::Relaxed);
            arena.is_nte_infused.store(true, std::sync::atomic::Ordering::SeqCst);
            let s = crate::persistence::next_save_seq();
            (rep, brain.clone(), s)
        };
        let _ = crate::persistence::save_persistent_brain_seq(&snap, seq);
        arena.auto_save_state();
        Ok(report)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn reset_brain_weights(state: State<'_, AppState>) -> Result<String, String> {
    let connectome_arc = state.connectome.clone();
    let arena = state.arena_runner.clone();
    let trainer = state.distillation_trainer.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut fresh_brain = BrainIO::create_default_pretrained_brain();
        let default_board = crate::chess::Board::default();
        let default_ctx = crate::snn::RootCtx::for_position(&default_board);
        let mut sc = crate::snn::EvalScratch::new();
        let out = fresh_brain.evaluate(&default_board, &default_ctx, &mut sc);
        fresh_brain.eval_mbon.bias -= out.raw_mbon;
        fresh_brain.generation = 1;
        fresh_brain.dopamine = 0.0;
        fresh_brain.octopamine = 0.0;
        fresh_brain.central_complex.opening_memory.clear();

        let seq = crate::persistence::next_save_seq();
        {
            let mut brain_guard = lock_or_err(&connectome_arc)?;
            *brain_guard = fresh_brain.clone();
        }
        arena.latest_dopamine.store(0.0f32.to_bits(), std::sync::atomic::Ordering::Relaxed);
        arena.latest_octopamine.store(0.0f32.to_bits(), std::sync::atomic::Ordering::Relaxed);
        arena.current_generation.store(1, std::sync::atomic::Ordering::Relaxed);
        arena.is_nte_infused.store(false, std::sync::atomic::Ordering::SeqCst);

        arena.reset_stats();
        trainer.reset();

        let _ = crate::persistence::save_persistent_brain_seq(&fresh_brain, seq);
        arena.auto_save_state();
        Ok(crate::i18n::tr(
            "Fly connectome and accumulated experience reset to Gen 1 (0 games, 0 positions)",
            "Мозг Мухи и весь накопленный опыт успешно сброшены в абсолютный 0 (Gen 1, 0 партий, 0 позиций)",
            "Мозок Мухи та весь накопичений досвід успішно скинуто в абсолютний 0 (Gen 1, 0 партій, 0 позицій)",
        )
        .to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn reset_nte_experience(state: State<'_, AppState>) -> Result<String, String> {
    let connectome_arc = state.connectome.clone();
    let arena = state.arena_runner.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (snap, seq) = {
            let mut brain = lock_or_err(&connectome_arc)?;
            brain.reset_nte();
            arena.latest_dopamine.store(brain.dopamine.to_bits(), std::sync::atomic::Ordering::Relaxed);
            arena.current_generation.store(brain.generation, std::sync::atomic::Ordering::Relaxed);
            arena.is_nte_infused.store(false, std::sync::atomic::Ordering::SeqCst);
            let s = crate::persistence::next_save_seq();
            (brain.clone(), s)
        };
        let _ = crate::persistence::save_persistent_brain_seq(&snap, seq);
        arena.auto_save_state();
        Ok(crate::i18n::tr(
            "NTE experience cleared; topology restored to baseline SNN",
            "Опыт NTE успешно сброшен, топология возвращена к стандартной SNN",
            "Досвід NTE успішно скинуто, топологію повернуто до базової SNN",
        )
        .to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn reset_arena_stats(state: State<'_, AppState>) -> Result<String, String> {
    state.arena_runner.reset_stats();
    Ok(crate::i18n::tr(
        "Match and game statistics reset",
        "Статистика матчей и партий успешно обнулена",
        "Статистику матчів і партій успішно обнулено",
    )
    .to_string())
}

#[tauri::command]
pub async fn reset_arena_settings(state: State<'_, AppState>) -> Result<ArenaTelemetry, String> {
    state.arena_runner.reset_settings();
    Ok(state.arena_runner.get_telemetry())
}

#[tauri::command]
pub async fn set_arena_stockfish_elo(elo: u32, state: State<'_, AppState>) -> Result<(), String> {
    state.arena_runner.set_stockfish_elo(elo);
    Ok(())
}

#[tauri::command]
pub async fn get_storage_info(state: State<'_, AppState>) -> Result<crate::persistence::StorageInfo, String> {
    let brain = lock_or_err(&state.connectome)?;
    Ok(crate::persistence::get_storage_info(&brain))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StockfishStatusDto {
    pub is_available: bool,
    pub binary_path: Option<String>,
}

#[tauri::command]
pub async fn check_stockfish_status() -> Result<StockfishStatusDto, String> {
    let path = crate::engine::RealStockfishUci::find_binary();
    Ok(StockfishStatusDto {
        is_available: path.is_some(),
        binary_path: path.map(|p| p.to_string_lossy().to_string()),
    })
}

#[tauri::command]
pub async fn distill_last_game_with_stockfish(
    state: State<'_, AppState>,
) -> Result<PostMortemDistillReport, String> {
    let records = state.arena_runner.get_last_game_records();
    if records.is_empty() {
        return Err(crate::i18n::tr(
            "No saved game history to analyze. Run a match in Arena and wait for it to finish or pause it.",
            "Нет сохранённой истории ходов для разбора. Запустите партию в Арене и дождитесь окончания или нажмите паузу.",
            "Немає збереженої історії ходів для розбору. Запустіть партію в Арені та дочекайтесь завершення або натисніть паузу.",
        )
        .to_string());
    }

    let connectome_arc = state.connectome.clone();
    let latest_report_arc = state.arena_runner.latest_distill_report.clone();

    tauri::async_runtime::spawn_blocking(move || {
        let report = crate::engine::arena::distill_game_records(&records, &connectome_arc);
        if let Ok(mut rep_lock) = latest_report_arc.lock() {
            *rep_lock = Some(report.clone());
        }
        Ok(report)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn start_massive_distillation(
    total_target: Option<u32>,
    teacher_mode: Option<String>,
    state: State<'_, AppState>,
) -> Result<String, String> {
    let target = total_target.unwrap_or(1_000_000);
    if let Some(ref tm) = teacher_mode {
        state.distillation_trainer.set_teacher_mode(tm);
    }
    state
        .distillation_trainer
        .start_massive_distillation(
            state.connectome.clone(),
            Some(state.arena_runner.clone()),
            state.training_arbiter.clone(),
            target,
        )
        .map_err(|busy| match crate::i18n::current_lang() {
            crate::i18n::AppLang::En => format!(
                "Training is currently held by {}. Stop it before starting distillation.",
                busy.label()
            ),
            crate::i18n::AppLang::Ru => format!(
                "Обучение уже занято подсистемой: {}. Остановите её, прежде чем запускать дистилляцию.",
                busy.label()
            ),
            crate::i18n::AppLang::Uk => format!(
                "Навчання зараз зайняте підсистемою: {}. Зупиніть її перед запуском дистиляції.",
                busy.label()
            ),
        })?;
    Ok(match crate::i18n::current_lang() {
        crate::i18n::AppLang::En => format!(
            "Massive distillation for {} positions started in background thread pool!",
            target
        ),
        crate::i18n::AppLang::Ru => format!(
            "Массивная дистилляция на {} позиций успешно запущена в фоновом пуле потоков!",
            target
        ),
        crate::i18n::AppLang::Uk => format!(
            "Масивну дистиляцію на {} позицій успішно запущено у фоновому пулі потоків!",
            target
        ),
    })
}

#[tauri::command]
pub async fn get_distillation_teacher_mode(state: State<'_, AppState>) -> Result<String, String> {
    Ok(state.distillation_trainer.get_teacher_mode())
}

#[tauri::command]
pub async fn set_distillation_teacher_mode(mode: String, state: State<'_, AppState>) -> Result<String, String> {
    Ok(state.distillation_trainer.set_teacher_mode(&mode))
}

#[tauri::command]
pub async fn stop_massive_distillation(state: State<'_, AppState>) -> Result<String, String> {
    state.distillation_trainer.stop();
    Ok(crate::i18n::tr(
        "Distillation stopped, current progress saved",
        "Дистилляция остановлена, текущий прогресс зафиксирован",
        "Дистиляцію зупинено, поточний прогрес зафіксовано",
    )
    .to_string())
}

#[tauri::command]
pub async fn get_distillation_progress(
    state: State<'_, AppState>,
) -> Result<crate::engine::DistillationProgress, String> {
    Ok(state.distillation_trainer.get_progress())
}

#[tauri::command]
pub async fn reset_distillation_progress(
    state: State<'_, AppState>,
) -> Result<String, String> {
    state.distillation_trainer.reset();
    Ok(crate::i18n::tr(
        "Distillation progress reset",
        "Прогресс дистилляции успешно сброшен",
        "Прогрес дистиляції успішно скинуто",
    )
    .to_string())
}

#[tauri::command]
pub async fn get_syzygy_status(state: State<'_, AppState>) -> Result<crate::engine::SyzygyStatus, String> {
    Ok(state.syzygy_engine.get_status())
}

#[tauri::command]
pub async fn probe_current_syzygy(
    state: State<'_, AppState>,
) -> Result<Option<crate::engine::TablebaseOutcome>, String> {
    let board = lock_or_err(&state.board)?;
    Ok(state.syzygy_engine.probe_wdl(&board))
}

#[tauri::command]
pub async fn get_mcts_analysis(
    depth: Option<u8>,
    time_limit_ms: Option<u64>,
    state: State<'_, AppState>,
) -> Result<crate::engine::MctsStats, String> {
    let board_arc = state.board.clone();
    let connectome_arc = state.connectome.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut board = lock_or_err(&board_arc)?.clone();
        let brain = lock_or_err(&connectome_arc)?.clone();
        let ctx = RootCtx::for_position(&board);
        let mut scratch = EvalScratch::new();
        let mut mcts = crate::engine::MctsEngine::new();
        let sims = (depth.unwrap_or(3) as u32) * 500;
        let t = time_limit_ms.unwrap_or(400);

        if let Some((_, _, stats)) = mcts.search_best_move(&mut board, &brain, &ctx, &mut scratch, sims, t) {
            Ok(stats)
        } else {
            Err(crate::i18n::tr(
                "MCTS failed to find any legal moves",
                "MCTS не смог найти легальных ходов",
                "MCTS не зміг знайти легальних ходів",
            )
            .to_string())
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn sleep_fly_brain(state: State<'_, AppState>) -> Result<SleepReport, String> {
    let connectome_arc = state.connectome.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut brain = lock_or_err(&connectome_arc)?;
        let report = brain.sleep_consolidation(None);
        let seq = crate::persistence::next_save_seq();
        let snap = brain.clone();
        drop(brain);
        let _ = crate::persistence::save_persistent_brain_seq(&snap, seq);
        Ok(report)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn set_arena_auto_sleep(
    interval: u32,
    state: State<'_, AppState>,
) -> Result<String, String> {
    state.arena_runner.set_auto_sleep_interval(interval);
    state.arena_runner.auto_save_state();
    if interval == 0 {
        Ok(crate::i18n::tr(
            "Fly auto-sleep disabled",
            "Автоматический сон Мухи отключен",
            "Автоматичний сон Мухи вимкнено",
        )
        .to_string())
    } else {
        Ok(match crate::i18n::current_lang() {
            crate::i18n::AppLang::En => format!("Fly auto-sleep set to every {} games", interval),
            crate::i18n::AppLang::Ru => format!("Авто-сон Мухи настроен: каждые {} партий", interval),
            crate::i18n::AppLang::Uk => format!("Авто-сон Мухи налаштовано: кожні {} партій", interval),
        })
    }
}




/// Which subsystem currently owns the right to mutate the connectome.
///
/// The UI uses this to grey out the start buttons of the other trainers instead
/// of letting the user launch a second session that would be refused.
#[tauri::command]
pub async fn get_training_owner(state: State<'_, AppState>) -> Result<String, String> {
    Ok(match state.training_arbiter.current() {
        crate::engine::TrainingOwner::Idle => "idle",
        crate::engine::TrainingOwner::Arena => "arena",
        crate::engine::TrainingOwner::Distillation => "distillation",
        crate::engine::TrainingOwner::SelfPlay => "self_play",
    }
    .to_string())
}

// ---------------------------------------------------------------------------
// Phase 2 — pure self-play reinforcement learning
// ---------------------------------------------------------------------------

#[tauri::command]
pub async fn start_self_play(
    config: Option<crate::engine::SelfPlayConfig>,
    state: State<'_, AppState>,
) -> Result<String, String> {
    state
        .self_play_runner
        .start(config)
        .map_err(|busy| match crate::i18n::current_lang() {
            crate::i18n::AppLang::En => format!(
                "Training is currently held by {}. Stop it before starting Self-Play.",
                busy.label()
            ),
            crate::i18n::AppLang::Ru => format!(
                "Обучение уже занято подсистемой: {}. Остановите её, прежде чем запускать Self-Play.",
                busy.label()
            ),
            crate::i18n::AppLang::Uk => format!(
                "Навчання зараз зайняте підсистемою: {}. Зупиніть її перед запуском Self-Play.",
                busy.label()
            ),
        })?;
    let cfg = state.self_play_runner.config();
    Ok(match crate::i18n::current_lang() {
        crate::i18n::AppLang::En => format!(
            "Self-Play started: {} workers, {} sims/move, batch {} games.",
            cfg.num_workers, cfg.sims_per_move, cfg.batch_games
        ),
        crate::i18n::AppLang::Ru => format!(
            "Self-Play запущен: {} воркеров, {} симуляций на ход, батч {} партий.",
            cfg.num_workers, cfg.sims_per_move, cfg.batch_games
        ),
        crate::i18n::AppLang::Uk => format!(
            "Self-Play запущено: {} воркерів, {} симуляцій на хід, батч {} партій.",
            cfg.num_workers, cfg.sims_per_move, cfg.batch_games
        ),
    })
}

#[tauri::command]
pub async fn stop_self_play(state: State<'_, AppState>) -> Result<String, String> {
    state.self_play_runner.stop();
    Ok(crate::i18n::tr(
        "Self-Play stopped, weights saved.",
        "Self-Play остановлен, веса сохранены.",
        "Self-Play зупинено, ваги збережено.",
    )
    .to_string())
}

#[tauri::command]
pub async fn pause_self_play(paused: bool, state: State<'_, AppState>) -> Result<(), String> {
    if paused {
        state.self_play_runner.pause();
    } else {
        state.self_play_runner.resume();
    }
    Ok(())
}

#[tauri::command]
pub async fn get_self_play_telemetry(
    state: State<'_, AppState>,
) -> Result<crate::engine::SelfPlayTelemetry, String> {
    Ok(state.self_play_runner.telemetry())
}

#[tauri::command]
pub async fn get_self_play_config(
    state: State<'_, AppState>,
) -> Result<crate::engine::SelfPlayConfig, String> {
    Ok(state.self_play_runner.config())
}

#[tauri::command]
pub async fn set_self_play_config(
    config: crate::engine::SelfPlayConfig,
    state: State<'_, AppState>,
) -> Result<crate::engine::SelfPlayConfig, String> {
    state.self_play_runner.set_config(config);
    Ok(state.self_play_runner.config())
}

// ---------------------------------------------------------------------------
// Graph topology engine
// ---------------------------------------------------------------------------

/// Rebuild the cached topology if the brain has been trained since.
/// Never holds `connectome` and `graph_cache` locks at the same time.
fn ensure_graph_arc(
    connectome_arc: &Arc<Mutex<FlyConnectome>>,
    cache_arc: &Arc<Mutex<Option<crate::snn::ConnectomeGraphTopology>>>,
) -> Result<(), String> {
    let generation = lock_or_err(connectome_arc)?.generation;
    {
        let slot = lock_or_err(cache_arc)?;
        if let Some(g) = slot.as_ref() {
            if g.generation() == generation {
                return Ok(());
            }
        }
    }
    let brain_snap = lock_or_err(connectome_arc)?.clone();
    let built = crate::snn::ConnectomeGraphTopology::build(&brain_snap);
    let mut slot = lock_or_err(cache_arc)?;
    *slot = Some(built);
    Ok(())
}

/// Snapshot of the connectome topology for the 3D viewer.
///
/// `sample_nodes` are the highest-influence cells; `top_edges` caps the export
/// so a browser can render it. The full graph is roughly 590,000 edges and is
/// never sent.
#[tauri::command]
pub async fn get_connectome_graph_snapshot(
    sample_nodes: Option<usize>,
    top_edges: Option<usize>,
    state: State<'_, AppState>,
) -> Result<crate::snn::ConnectomeGraphSnapshot, String> {
    let connectome_arc = state.connectome.clone();
    let cache_arc = state.graph_cache.clone();
    tauri::async_runtime::spawn_blocking(move || {
        ensure_graph_arc(&connectome_arc, &cache_arc)?;
        let slot = lock_or_err(&cache_arc)?;
        let g = slot.as_ref().ok_or_else(|| {
            crate::i18n::tr("Graph not built", "Граф не построен", "Граф не побудовано")
        })?;
        Ok(g.snapshot(
            sample_nodes.unwrap_or(2_048).min(16_384),
            top_edges.unwrap_or(4_096).min(50_000),
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Highest-influence Kenyon cells.
#[tauri::command]
pub async fn get_god_neurons(
    top_n: Option<usize>,
    state: State<'_, AppState>,
) -> Result<Vec<crate::snn::GodNeuron>, String> {
    let connectome_arc = state.connectome.clone();
    let cache_arc = state.graph_cache.clone();
    tauri::async_runtime::spawn_blocking(move || {
        ensure_graph_arc(&connectome_arc, &cache_arc)?;
        let slot = lock_or_err(&cache_arc)?;
        let g = slot.as_ref().ok_or_else(|| {
            crate::i18n::tr("Graph not built", "Граф не построен", "Граф не побудовано")
        })?;
        Ok(g.god_neurons(top_n.unwrap_or(64).min(4_096)))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Functional clusters and the receptor bands they draw from.
#[tauri::command]
pub async fn get_connectome_clusters(
    state: State<'_, AppState>,
) -> Result<Vec<crate::snn::ClusterSummary>, String> {
    let connectome_arc = state.connectome.clone();
    let cache_arc = state.graph_cache.clone();
    tauri::async_runtime::spawn_blocking(move || {
        ensure_graph_arc(&connectome_arc, &cache_arc)?;
        let slot = lock_or_err(&cache_arc)?;
        let g = slot.as_ref().ok_or_else(|| {
            crate::i18n::tr("Graph not built", "Граф не построен", "Граф не побудовано")
        })?;
        Ok(g.cluster_summary())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Bridge analysis.
///
/// Advisory only: nothing is pruned. Sleep used to delete every `|w| < 0.025`,
/// which erased the 0.010..0.020 band a distillation run writes into and cost
/// roughly twenty points of win rate. This reports which weak synapses are the
/// sole link between a receptor and a community so that, if pruning is ever
/// enabled, it can be told what it must not touch.
#[tauri::command]
pub async fn analyse_connectome_bridges(
    noise_threshold: Option<f32>,
    state: State<'_, AppState>,
) -> Result<crate::snn::GraphPruneReport, String> {
    let connectome_arc = state.connectome.clone();
    let cache_arc = state.graph_cache.clone();
    tauri::async_runtime::spawn_blocking(move || {
        ensure_graph_arc(&connectome_arc, &cache_arc)?;
        let slot = lock_or_err(&cache_arc)?;
        let g = slot.as_ref().ok_or_else(|| {
            crate::i18n::tr("Graph not built", "Граф не построен", "Граф не побудовано")
        })?;
        Ok(g.analyse_bridges(noise_threshold.unwrap_or(0.025).clamp(0.0001, 1.0)))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Piece interaction graph of a position.
#[tauri::command]
pub async fn get_piece_graph(
    fen: Option<String>,
    state: State<'_, AppState>,
) -> Result<crate::chess::PieceGraph, String> {
    let board = match fen {
        Some(f) => crate::chess::Board::from_fen(&f)?,
        None => lock_or_err(&state.board)?.clone(),
    };
    Ok(crate::chess::PieceGraph::build(&board))
}

/// Startup brain-recovery notice, if the saved connectome was unreadable.
///
/// Returns `None` in the normal case. A silent recovery is the same class of
/// problem as a silent overwrite: without this the user would find out a week
/// later.
#[tauri::command]
pub async fn get_brain_recovery_notice(
    state: State<'_, AppState>,
) -> Result<Option<crate::persistence::BrainRecoveryNotice>, String> {
    Ok(lock_or_err(&state.brain_recovery)?.clone())
}

#[tauri::command]
pub async fn dismiss_brain_recovery_notice(state: State<'_, AppState>) -> Result<(), String> {
    *lock_or_err(&state.brain_recovery)? = None;
    Ok(())
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct GpuDeviceInfo {
    pub available: bool,
    pub adapter_name: String,
    pub backend: String,
}

#[tauri::command]
pub async fn get_gpu_device_info() -> Result<GpuDeviceInfo, String> {
    if let Some(engine_arc) = crate::snn::get_gpu_engine() {
        if let Ok(engine) = engine_arc.lock() {
            return Ok(GpuDeviceInfo {
                available: true,
                adapter_name: engine.adapter_name().to_string(),
                backend: engine.backend_name().to_string(),
            });
        }
    }
    Ok(GpuDeviceInfo {
        available: false,
        adapter_name: "CPU Fallback (SIMD AVX-512/AVX2)".to_string(),
        backend: "CPU".to_string(),
    })
}
