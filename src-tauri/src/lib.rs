pub mod chess;
pub mod commands;
pub mod desktop;
pub mod engine;
pub mod i18n;
pub mod persistence;
pub mod snn;

use commands::*;
use engine::{ArenaRunner, SelfPlayRunner, TrainingArbiter};
use snn::BrainIO;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    desktop::init_diagnostics_and_env();

    let _single_instance = match desktop::acquire_single_instance() {
        Some(guard) => guard,
        None => return,
    };

    // 1. Restore the persisted connectome.
    let (initial_brain, brain_recovery) = match persistence::load_persistent_brain_checked() {
        persistence::BrainLoadOutcome::Loaded(b) => (*b, None),
        persistence::BrainLoadOutcome::Missing => {
            let fresh = BrainIO::load_bundled_or_default_brain();
            let _ = persistence::save_persistent_brain(&fresh);
            (fresh, None)
        }
        persistence::BrainLoadOutcome::Archived(notice) => {
            desktop::log_event(&format!(
                "Brain file corrupted and archived to {} ({} bytes): {}",
                notice.archived_path, notice.archived_bytes, notice.error
            ));
            let fresh = BrainIO::load_bundled_or_default_brain();
            let _ = persistence::save_persistent_brain(&fresh);
            (fresh, Some(*notice))
        }
        persistence::BrainLoadOutcome::Blocked(notice) => {
            desktop::log_event(&format!(
                "Brain file unreadable and blocked from archiving: {}",
                notice.error
            ));
            (BrainIO::create_default_pretrained_brain(), Some(*notice))
        }
    };

    let board = Arc::new(Mutex::new(chess::Board::default()));
    let connectome = Arc::new(Mutex::new(initial_brain));

    // The trainer is built first so the arena can share its "running" flag and
    // hard-block auto-sleep while a massive distillation is in flight.
    let distillation_trainer = Arc::new(crate::engine::DistillationTrainer::new());

    // Single-writer arbiter shared by every training subsystem.
    let training_arbiter = Arc::new(TrainingArbiter::new());

    let arena_runner = Arc::new(ArenaRunner::new(
        connectome.clone(),
        distillation_trainer.is_running.clone(),
        training_arbiter.clone(),
    ));

    let self_play_runner = Arc::new(SelfPlayRunner::new(
        connectome.clone(),
        training_arbiter.clone(),
    ));

    // 2. Restore saved arena statistics if available
    if let Some(stats) = persistence::load_persistent_stats() {
        arena_runner.restore_saved_stats(&stats);
    }
    let syzygy_engine = Arc::new(crate::engine::SyzygyEngine::new());

    let app_state = AppState {
        board,
        connectome,
        arena_runner,
        distillation_trainer,
        syzygy_engine,
        training_arbiter,
        self_play_runner,
        graph_cache: Arc::new(Mutex::new(None)),
        brain_recovery: Arc::new(Mutex::new(brain_recovery)),
    };

    let initial_window_state = desktop::load_window_state().unwrap_or_default();
    let window_tracker = Arc::new(desktop::WindowTracker::new(initial_window_state));
    let shutting_down = Arc::new(AtomicBool::new(false));

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .manage(app_state)
        .manage(window_tracker.clone())
        .setup({
            let tracker = window_tracker.clone();
            move |app| {
                if let Some(main_win) = app.get_webview_window("main") {
                    tracker.restore_on_window(&main_win);
                    desktop::attach_webview_recovery(&main_win);

                    // Safety fallback so window always appears even if frontend_ready is delayed.
                    let win_fallback = main_win.clone();
                    let tracker_fallback = tracker.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(std::time::Duration::from_millis(1200));
                        tracker_fallback.show_once(&win_fallback);
                    });
                }
                Ok(())
            }
        })
        // 3. Persist window bounds & flush all active training workers before process exit.
        .on_window_event({
            let tracker = window_tracker.clone();
            let shutting_down = shutting_down.clone();
            move |window, event| match event {
                tauri::WindowEvent::Moved(_) | tauri::WindowEvent::Resized(_) => {
                    if let Some(wv) = window.app_handle().get_webview_window(window.label()) {
                        tracker.on_moved_or_resized(&wv);
                    }
                }
                tauri::WindowEvent::CloseRequested { api, .. } => {
                    api.prevent_close();
                    if shutting_down.swap(true, Ordering::SeqCst) {
                        return;
                    }
                    let app = window.app_handle().clone();
                    let label = window.label().to_string();
                    if let Some(wv) = app.get_webview_window(&label) {
                        tracker.flush_sync(&wv);
                    }
                    let state = app.state::<AppState>();
                    let arena = state.arena_runner.clone();
                    let distill = state.distillation_trainer.clone();
                    let selfplay = state.self_play_runner.clone();

                    std::thread::spawn(move || {
                        arena.shutdown_and_join();
                        distill.shutdown_and_join();
                        selfplay.shutdown_and_join();
                        if let Some(w) = app.get_webview_window(&label) {
                            let _ = w.destroy();
                        }
                    });
                }
                _ => {}
            }
        })
        .invoke_handler(tauri::generate_handler![
            frontend_ready,
            set_app_language,
            get_app_language,
            get_board_state,
            make_player_move,
            undo_player_move,
            reset_board,
            load_fen,
            get_coach_analysis,
            get_fly_move,
            start_arena_simulation,
            pause_arena_simulation,
            set_arena_speed,
            set_arena_fly_search_mode,
            get_arena_telemetry,
            get_training_owner,
            start_self_play,
            stop_self_play,
            pause_self_play,
            get_self_play_telemetry,
            get_self_play_config,
            get_connectome_graph_snapshot,
            get_god_neurons,
            get_connectome_clusters,
            analyse_connectome_bridges,
            get_piece_graph,
            get_brain_recovery_notice,
            dismiss_brain_recovery_notice,
            set_self_play_config,
            export_brain,
            load_brain,
            import_nte_brain,
            reset_brain_weights,
            reset_nte_experience,
            reset_arena_stats,
            set_arena_stockfish_elo,
            get_storage_info,
            check_stockfish_status,
            set_arena_auto_distill,
            distill_last_game_with_stockfish,
            start_massive_distillation,
            stop_massive_distillation,
            get_distillation_progress,
            reset_distillation_progress,
            get_syzygy_status,
            probe_current_syzygy,
            get_mcts_analysis,
            sleep_fly_brain,
            set_arena_auto_sleep,
            reset_arena_settings,
            get_gpu_device_info,
            get_snn_cp_clamp,
            set_snn_cp_clamp,
            reset_snn_cp_clamp,
            get_opening_book_enabled,
            set_opening_book_enabled,
            get_equal_conditions,
            set_equal_conditions,
            get_gpu_accel,
            set_gpu_accel,
            get_speed_budgets,
            set_speed_budgets,
            reset_speed_budgets,
            get_distillation_teacher_mode,
            set_distillation_teacher_mode,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
