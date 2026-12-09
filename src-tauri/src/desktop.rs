//! Windows desktop lifecycle, single-instance gate, sidecar Job Object,
//! multi-monitor window-state clamping, WebView2 crash recovery, and bounded log.

use crate::persistence;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tauri::{Manager, PhysicalPosition, PhysicalSize};

pub const MIN_WINDOW_WIDTH: u32 = 1280;
pub const MIN_WINDOW_HEIGHT: u32 = 720;
const MAX_LOG_BYTES: u64 = 2 * 1024 * 1024;

static LOG_LOCK: Mutex<()> = Mutex::new(());

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn log_path() -> PathBuf {
    persistence::get_storage_dir().join("chesssnn.log")
}

/// Append a bounded diagnostic line to `%APPDATA%\ChessSNN\chesssnn.log`.
pub fn log_event(message: &str) {
    let Ok(_guard) = LOG_LOCK.lock() else {
        return;
    };
    let path = log_path();
    if let Ok(meta) = fs::metadata(&path) {
        if meta.len() >= MAX_LOG_BYTES {
            let backup = path.with_extension("log.old");
            let _ = fs::remove_file(&backup);
            let _ = fs::rename(&path, &backup);
        }
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "[{}] {}", unix_secs(), message);
    }
}

/// Sanitize release environment flags and install panic logging hook.
pub fn init_diagnostics_and_env() {
    #[cfg(not(debug_assertions))]
    {
        // Prevent injected WebView2 browser flags from weakening release security.
        std::env::remove_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS");
        std::env::remove_var("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER");
    }

    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        log_event(&format!("PANIC: {info}"));
        prev(info);
    }));
}

// ---------------------------------------------------------------------------
// Single-instance gate & existing-window activation (Windows)
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub struct SingleInstanceGuard {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for SingleInstanceGuard {}
#[cfg(windows)]
unsafe impl Sync for SingleInstanceGuard {}

#[cfg(windows)]
impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.handle);
            }
        }
    }
}

#[cfg(not(windows))]
pub struct SingleInstanceGuard;

/// Acquire a process-wide named mutex. Returns `None` if another ChessSNN GUI
/// instance is already active (after attempting to focus its window).
pub fn acquire_single_instance() -> Option<SingleInstanceGuard> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS};
        use windows_sys::Win32::System::Threading::CreateMutexW;

        let name: Vec<u16> = "Local\\ChessSNN_SingleInstance_Mutex_v1\0"
            .encode_utf16()
            .collect();
        let handle = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
        if handle.is_null() {
            log_event("CreateMutexW failed; continuing without single-instance lock");
            return Some(SingleInstanceGuard {
                handle: std::ptr::null_mut(),
            });
        }
        let err = unsafe { GetLastError() };
        if err == ERROR_ALREADY_EXISTS {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(handle);
            }
            focus_existing_window();
            log_event("Second instance detected; activated existing window and exiting.");
            return None;
        }
        Some(SingleInstanceGuard { handle })
    }
    #[cfg(not(windows))]
    {
        Some(SingleInstanceGuard)
    }
}

#[cfg(windows)]
fn focus_existing_window() {
    use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowTextW, IsIconic, IsWindowVisible, SetForegroundWindow, ShowWindow,
        SW_RESTORE, SW_SHOW,
    };

    unsafe extern "system" fn enum_proc(hwnd: HWND, _lparam: LPARAM) -> BOOL {
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let mut buf = [0u16; 256];
        let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        if len > 0 {
            let title = String::from_utf16_lossy(&buf[..len as usize]);
            if title.contains("ChessSNN") {
                if IsIconic(hwnd) != 0 {
                    ShowWindow(hwnd, SW_RESTORE);
                } else {
                    ShowWindow(hwnd, SW_SHOW);
                }
                SetForegroundWindow(hwnd);
                return 0;
            }
        }
        1
    }

    unsafe {
        EnumWindows(Some(enum_proc), 0);
    }
}

// ---------------------------------------------------------------------------
// Win32 Job Object ownership for Stockfish child processes
// ---------------------------------------------------------------------------

#[cfg(windows)]
struct SidecarJob {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for SidecarJob {}
#[cfg(windows)]
unsafe impl Sync for SidecarJob {}

#[cfg(windows)]
static SIDECAR_JOB: OnceLock<Option<SidecarJob>> = OnceLock::new();

#[cfg(windows)]
fn get_sidecar_job() -> Option<windows_sys::Win32::Foundation::HANDLE> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::JobObjects::{
        CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    SIDECAR_JOB
        .get_or_init(|| unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            Some(SidecarJob { handle: job })
        })
        .as_ref()
        .map(|j| j.handle)
}

/// Bind a spawned child process to the parent's `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
/// job object so OS teardown or a crash never leaves orphaned `stockfish.exe` processes.
pub fn assign_child_to_kill_job(child: &std::process::Child) {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;

        if let Some(job) = get_sidecar_job() {
            let proc_handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
            unsafe {
                let _ = AssignProcessToJobObject(job, proc_handle);
            }
        }
    }
    #[cfg(not(windows))]
    let _ = child;
}

// ---------------------------------------------------------------------------
// Persisted Window Placement + Multi-Monitor rcWork Clamp
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowPlacementState {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub maximized: bool,
}

impl Default for WindowPlacementState {
    fn default() -> Self {
        Self {
            x: 100,
            y: 60,
            width: 1280,
            height: 840,
            maximized: false,
        }
    }
}

fn window_state_path() -> PathBuf {
    persistence::get_storage_dir().join("window_state.json")
}

pub fn load_window_state() -> Option<WindowPlacementState> {
    let p = window_state_path();
    let content = fs::read_to_string(p).ok()?;
    serde_json::from_str::<WindowPlacementState>(&content).ok()
}

pub fn save_window_state(state: &WindowPlacementState) {
    let path = window_state_path();
    let tmp = path.with_extension(format!("json.tmp{}", std::process::id()));
    if let Ok(json) = serde_json::to_vec_pretty(state) {
        if let Ok(mut f) = fs::File::create(&tmp) {
            if f.write_all(&json).is_ok() && f.sync_all().is_ok() {
                drop(f);
                if fs::rename(&tmp, &path).is_err() {
                    let _ = fs::remove_file(&tmp);
                }
                return;
            }
        }
        let _ = fs::remove_file(&tmp);
    }
}

#[cfg(windows)]
fn clamp_to_nearest_work_area(state: WindowPlacementState) -> WindowPlacementState {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MonitorFromRect, MONITORINFO, MONITOR_DEFAULTTONEAREST,
    };

    let req_w = state.width.max(MIN_WINDOW_WIDTH) as i32;
    let req_h = state.height.max(MIN_WINDOW_HEIGHT) as i32;
    let rect = RECT {
        left: state.x,
        top: state.y,
        right: state.x.saturating_add(req_w),
        bottom: state.y.saturating_add(req_h),
    };

    unsafe {
        let hmon = MonitorFromRect(&rect, MONITOR_DEFAULTTONEAREST);
        let mut mi: MONITORINFO = std::mem::zeroed();
        mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if GetMonitorInfoW(hmon, &mut mi) == 0 {
            return WindowPlacementState {
                width: req_w as u32,
                height: req_h as u32,
                ..state
            };
        }

        let work = mi.rcWork;
        let work_w = (work.right - work.left).max(640);
        let work_h = (work.bottom - work.top).max(480);

        let clamped_w = req_w.min(work_w).max(MIN_WINDOW_WIDTH.min(work_w as u32) as i32);
        let clamped_h = req_h.min(work_h).max(MIN_WINDOW_HEIGHT.min(work_h as u32) as i32);

        let max_x = (work.right - clamped_w).max(work.left);
        let max_y = (work.bottom - clamped_h).max(work.top);

        let clamped_x = state.x.clamp(work.left, max_x);
        let clamped_y = state.y.clamp(work.top, max_y);

        WindowPlacementState {
            x: clamped_x,
            y: clamped_y,
            width: clamped_w as u32,
            height: clamped_h as u32,
            maximized: state.maximized,
        }
    }
}

#[cfg(not(windows))]
fn clamp_to_nearest_work_area(state: WindowPlacementState) -> WindowPlacementState {
    WindowPlacementState {
        width: state.width.max(MIN_WINDOW_WIDTH),
        height: state.height.max(MIN_WINDOW_HEIGHT),
        ..state
    }
}

/// Tracks normal vs maximized bounds without clobbering normal bounds when snapped/maximized
/// or recording `-32000` minimized sentinel coordinates.
pub struct WindowTracker {
    state: Mutex<WindowPlacementState>,
    last_flush_ms: AtomicU64,
    shown: AtomicBool,
    boot_time: Instant,
}

impl WindowTracker {
    pub fn new(initial: WindowPlacementState) -> Self {
        Self {
            state: Mutex::new(initial),
            last_flush_ms: AtomicU64::new(0),
            shown: AtomicBool::new(false),
            boot_time: Instant::now(),
        }
    }

    pub fn restore_on_window(&self, window: &tauri::WebviewWindow) {
        if let Some(saved) = load_window_state() {
            let clamped = clamp_to_nearest_work_area(saved);
            if let Ok(mut guard) = self.state.lock() {
                *guard = clamped.clone();
            }
            let _ = window.set_size(PhysicalSize::new(clamped.width, clamped.height));
            let _ = window.set_position(PhysicalPosition::new(clamped.x, clamped.y));
            if clamped.maximized {
                let _ = window.maximize();
            }
        } else {
            let _ = window.center();
        }
    }

    pub fn show_once(&self, window: &tauri::WebviewWindow) {
        if !self.shown.swap(true, Ordering::SeqCst) {
            let _ = window.show();
            let _ = window.set_focus();
        }
    }

    pub fn on_moved_or_resized(&self, window: &tauri::WebviewWindow) {
        #[cfg(windows)]
        let (is_zoomed, is_iconic) = {
            use windows_sys::Win32::UI::WindowsAndMessaging::{IsIconic, IsZoomed};
            window
                .hwnd()
                .map(|h| unsafe { (IsZoomed(h.0) != 0, IsIconic(h.0) != 0) })
                .unwrap_or((false, false))
        };
        #[cfg(not(windows))]
        let (is_zoomed, is_iconic) = (
            window.is_maximized().unwrap_or(false),
            window.is_minimized().unwrap_or(false),
        );

        if is_iconic {
            return;
        }

        if let Ok(mut guard) = self.state.lock() {
            guard.maximized = is_zoomed;
            if !is_zoomed {
                if let (Ok(pos), Ok(size)) = (window.outer_position(), window.outer_size()) {
                    // Reject Windows minimized sentinel (-32000) or collapsed sizes
                    if pos.x > -10_000 && pos.y > -10_000 && size.width >= 300 && size.height >= 200 {
                        guard.x = pos.x;
                        guard.y = pos.y;
                        guard.width = size.width.max(MIN_WINDOW_WIDTH);
                        guard.height = size.height.max(MIN_WINDOW_HEIGHT);
                    }
                }
            }
            let now_ms = self.boot_time.elapsed().as_millis() as u64;
            let prev = self.last_flush_ms.load(Ordering::Relaxed);
            if now_ms.saturating_sub(prev) >= 500 {
                self.last_flush_ms.store(now_ms, Ordering::Relaxed);
                let snap = guard.clone();
                std::thread::spawn(move || save_window_state(&snap));
            }
        }
    }

    pub fn flush_sync(&self, window: &tauri::WebviewWindow) {
        self.on_moved_or_resized(window);
        if let Ok(guard) = self.state.lock() {
            save_window_state(&guard);
        }
    }
}

// ---------------------------------------------------------------------------
// WebView2 ProcessFailed recovery
// ---------------------------------------------------------------------------

static RECOVERY_ATTEMPTS: AtomicU32 = AtomicU32::new(0);
static LAST_RECOVERY_SECS: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static RECREATING_WEBVIEW: AtomicBool = AtomicBool::new(false);

pub fn show_startup_fallback(window: tauri::WebviewWindow, tracker: Arc<WindowTracker>) {
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(1200));
        tracker.show_once(&window);
    });
}

#[cfg(windows)]
fn recreate_failed_webview(window: tauri::WebviewWindow) -> tauri::Result<()> {
    let app = window.app_handle().clone();
    let tracker = app.state::<Arc<WindowTracker>>().inner().clone();
    let shutting_down = app.state::<Arc<AtomicBool>>();
    if shutting_down.load(Ordering::Acquire) {
        return Ok(());
    }
    let mut config = app.config().app.windows[0].clone();
    config.label = if window.label() == "main" { "main-recovery" } else { "main" }.into();
    tracker.flush_sync(&window);
    tracker.shown.store(false, Ordering::Release);
    let replacement = tauri::WebviewWindowBuilder::from_config(&app, &config)?.build()?;
    if shutting_down.load(Ordering::Acquire) {
        return replacement.destroy();
    }
    tracker.restore_on_window(&replacement);
    attach_webview_recovery(&replacement);
    show_startup_fallback(replacement, tracker);
    window.destroy()
}

/// Attach a `ProcessFailed` listener to the WebView2 instance so renderer crashes
/// recover with bounded backoff instead of leaving a dead white/blank frame.
pub fn attach_webview_recovery(window: &tauri::WebviewWindow) {
    #[cfg(windows)]
    {
        use webview2_com::Microsoft::Web::WebView2::Win32::{
            ICoreWebView2, ICoreWebView2ProcessFailedEventArgs,
            COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED,
            COREWEBVIEW2_PROCESS_FAILED_KIND_FRAME_RENDER_PROCESS_EXITED,
            COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED,
            COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_UNRESPONSIVE,
        };
        use webview2_com::ProcessFailedEventHandler;
        use windows_core::Result as WinResult;

        let win_clone = window.clone();
        let _ = window.with_webview(move |webview| unsafe {
            let Ok(core): WinResult<ICoreWebView2> = webview.controller().CoreWebView2() else {
                log_event("WebView2: unable to obtain CoreWebView2 interface");
                return;
            };

            let mut token: i64 = 0;
            let handler = ProcessFailedEventHandler::create(Box::new(
                move |sender: Option<ICoreWebView2>,
                      args: Option<ICoreWebView2ProcessFailedEventArgs>|
                      -> WinResult<()> {
                    let mut kind = COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED;
                    if let Some(a) = args.as_ref() {
                        let _ = a.ProcessFailedKind(&mut kind);
                    }

                    log_event(&format!("WebView2 ProcessFailed detected: kind={:?}", kind));

                    let now = unix_secs();
                    let prev = LAST_RECOVERY_SECS.swap(now, Ordering::Relaxed);
                    if now.saturating_sub(prev) > 60 {
                        RECOVERY_ATTEMPTS.store(0, Ordering::Relaxed);
                    }
                    let attempt = RECOVERY_ATTEMPTS.fetch_add(1, Ordering::Relaxed) + 1;

                    if attempt > 3 {
                        log_event("WebView2 recovery exceeded 3 attempts in 60s; entering terminal state.");
                        return Ok(());
                    }

                    if kind == COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED {
                        if !RECREATING_WEBVIEW.swap(true, Ordering::AcqRel) {
                            let w = win_clone.clone();
                            std::thread::spawn(move || {
                                // Leave the failure callback before creating a new controller.
                                std::thread::sleep(std::time::Duration::from_millis(400));
                                match recreate_failed_webview(w.clone()) {
                                    Ok(()) => log_event("WebView2 window recreated"),
                                    Err(e) => {
                                        use tauri_plugin_dialog::DialogExt;
                                        log_event(&format!("WebView2 window recreation failed: {e}"));
                                        w.app_handle().dialog()
                                            .message("The Windows web view stopped. Close and reopen ChessSNN.")
                                            .title("ChessSNN")
                                            .parent(&w)
                                            .show(|_| {});
                                    }
                                }
                                RECREATING_WEBVIEW.store(false, Ordering::Release);
                            });
                        }
                    } else if kind == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED
                        || kind == COREWEBVIEW2_PROCESS_FAILED_KIND_FRAME_RENDER_PROCESS_EXITED
                        || kind == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_UNRESPONSIVE
                    {
                        let delay_ms = 250u64 * (1u64 << (attempt - 1).min(3));
                        let w = win_clone.clone();
                        std::thread::spawn(move || {
                            std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                            let _ = w.reload();
                        });
                    } else if let Some(core_wv) = sender {
                        let _ = core_wv.Reload();
                    }

                    Ok(())
                },
            ));

            if let Err(e) = core.add_ProcessFailed(&handler, &mut token) {
                log_event(&format!("WebView2 add_ProcessFailed failed: {e}"));
            }
        });
    }
    #[cfg(not(windows))]
    let _ = window;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snn::{BrainIO, TOTAL_KENYON_CELLS};

    #[test]
    fn test_bundled_brain_loads_cleanly() {
        let brain = BrainIO::load_bundled_or_default_brain();
        assert_eq!(brain.kenyon_cells.len(), TOTAL_KENYON_CELLS);
        assert!(brain.generation >= 1000);
    }

    #[test]
    fn test_window_clamp_enforces_desktop_floor_on_normal_monitor() {
        let state = WindowPlacementState {
            x: -50_000,
            y: -50_000,
            width: 500,
            height: 400,
            maximized: false,
        };
        let clamped = clamp_to_nearest_work_area(state);
        assert!(clamped.width >= MIN_WINDOW_WIDTH || clamped.width >= 640);
        assert!(clamped.height >= MIN_WINDOW_HEIGHT || clamped.height >= 480);
        assert!(clamped.x > -10_000);
        assert!(clamped.y > -10_000);
    }
}
