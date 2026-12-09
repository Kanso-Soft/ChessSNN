use crate::engine::arena::PersistentArenaStats;
use crate::snn::{BrainIO, FlyConnectome};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageInfo {
    pub storage_dir: String,
    pub brain_path: String,
    pub brain_exists: bool,
    pub stats_exists: bool,
    pub generation: u64,
    pub games_played: u64,
}

/// Resolves user application data directory (survives updates and reinstalls)
///
/// `CHESSSNN_STORAGE_DIR` relocates it, which is how a manual run or a CI job
/// keeps its state out of the profile; a `cargo test` binary gets a scratch
/// directory without being asked -- see [`test_harness_dir`].
pub fn get_storage_dir() -> PathBuf {
    if let Some(dir) = env_storage_dir() {
        return dir;
    }
    if let Some(dir) = test_harness_dir() {
        return dir;
    }

    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            let dir = PathBuf::from(appdata).join("ChessSNN");
            let _ = fs::create_dir_all(&dir);
            return dir;
        }
    }

    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let dir = PathBuf::from(home).join(".config").join("ChessSNN");
            let _ = fs::create_dir_all(&dir);
            return dir;
        }
    }

    let dir = PathBuf::from("ChessSNN_Data");
    let _ = fs::create_dir_all(&dir);
    dir
}

fn env_storage_dir() -> Option<PathBuf> {
    let raw = std::env::var("CHESSSNN_STORAGE_DIR").ok()?;
    if raw.trim().is_empty() {
        return None;
    }
    let dir = PathBuf::from(raw);
    let _ = fs::create_dir_all(&dir);
    Some(dir)
}

/// A `cargo test` binary keeps its state in the temp directory, not the profile.
///
/// Not a courtesy to CI. `test_persistent_storage_roundtrip` saves a synthetic
/// brain through the real `save_persistent_brain`, so every plain `cargo test`
/// run replaced the trained `fly_brain_state.snn` in `%APPDATA%\ChessSNN` with a
/// default brain carrying generation 42, and the distillation test inflated the
/// real progress counter the trainer resumes from. Doing this per test instead
/// would need every future test to remember a setup call; Cargo's own naming
/// covers all of them. Test and bench binaries use `<name>-<16 hex>` under
/// `deps/` or, on newer Cargo versions, `build/chess-snn-backend/<hash>/out/`.
/// Neither layout is used by the installed app.
///
/// `examples/` gets the same treatment: `cargo run --example` produces the same
/// hashed name one directory over, and the probes there build seeded brains
/// rather than loading the profile's, so an example that ever learns to save
/// would destroy the same artifact the tests already did. A deliberately
/// standalone build (`target/release/<name>.exe`, a training run the user started)
/// keeps the real directory, which is the point of the `deps`/`examples` test.
fn test_harness_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    if !is_harness_path(&exe) {
        return None;
    }
    let stem = exe.file_stem()?.to_str()?;
    let dir = std::env::temp_dir().join(format!("chesssnn-test-{stem}"));
    let _ = fs::create_dir_all(&dir);
    Some(dir)
}

fn is_harness_path(exe: &Path) -> bool {
    let Some((_, hash)) = exe.file_stem().and_then(|stem| stem.to_str()).and_then(|stem| stem.rsplit_once('-')) else {
        return false;
    };
    if hash.len() != 16 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return false;
    }
    let Some(parent) = exe.parent() else {
        return false;
    };
    parent.ends_with("deps")
        || parent.ends_with("examples")
        || parent.ends_with(Path::new("build/chess-snn-backend").join(hash).join("out"))
}

pub fn get_brain_path() -> PathBuf {
    get_storage_dir().join("fly_brain_state.snn")
}

pub fn get_stats_path() -> PathBuf {
    get_storage_dir().join("arena_stats.json")
}

pub fn get_distillation_path() -> PathBuf {
    get_storage_dir().join("distillation_progress.json")
}

/// Serialises every write to the storage directory.
///
/// Persistence is performed from detached threads spawned every few thousand
/// positions, so without this two of them stream 4 MB into the same path at
/// once and produce an interleaved file.
static SAVE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Monotonic stamp handed out when a snapshot is taken.
static SAVE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// Highest stamp actually committed to disk.
static LAST_BRAIN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_PROGRESS_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Take a stamp at the moment a snapshot is cloned.
///
/// The stamp, not the completion order of the writer threads, decides which
/// state wins.
pub fn next_save_seq() -> u64 {
    SAVE_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
}

/// Replace `path` atomically: write a sibling temp file, then rename over it.
///
/// A half-written brain is never visible, even if the process dies mid-write,
/// because the rename either happens or it does not.
fn write_atomically<F>(path: &std::path::Path, write: F) -> Result<(), String>
where
    F: FnOnce(&std::path::Path) -> Result<(), String>,
{
    let tmp = path.with_extension(format!(
        "tmp{}",
        std::process::id() as u64 ^ next_save_seq()
    ));

    write(&tmp)?;

    match fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(format!("Atomic replace failed: {e}"))
        }
    }
}

fn load_json_or_archive<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> Option<T> {
    if !path.exists() || !path.is_file() {
        return None;
    }
    match File::open(path) {
        Ok(file) => {
            let reader = BufReader::new(file);
            match serde_json::from_reader(reader) {
                Ok(val) => Some(val),
                Err(err) => {
                    let secs = unix_secs();
                    let archive = path.with_extension(format!("json.corrupt_{secs}"));
                    let _ = fs::rename(path, &archive);
                    crate::desktop::log_event(&format!(
                        "Corrupt JSON archived {} -> {}: {}",
                        path.display(),
                        archive.display(),
                        err
                    ));
                    None
                }
            }
        }
        Err(err) => {
            crate::desktop::log_event(&format!("Failed to open {}: {}", path.display(), err));
            None
        }
    }
}

/// Persist the brain, discarding a snapshot older than one already on disk.
///
/// # Why the stamp is needed
///
/// The distillation loop clones the connectome and hands it to a detached
/// thread every 5,000 positions. Those threads finish in whatever order the OS
/// picks, so a slow writer holding a snapshot from position 40,000 could land
/// *after* a fast writer holding position 45,000 and silently roll the brain
/// back. The symptom is a progress counter that moves backwards, which is what
/// was observed: 42,023 positions and 944,848 recalibrated synapses became
/// 42,016 and 759,104.
///
/// Path-parameterised so it can be exercised without touching the real storage
/// directory. Tests that write to `get_brain_path()` would clobber the user's
/// trained connectome, which is exactly the accident this module exists to
/// prevent.
pub fn save_brain_to(path: &std::path::Path, brain: &FlyConnectome, seq: u64) -> Result<(), String> {
    let _guard = SAVE_LOCK.lock().map_err(|_| "save lock poisoned".to_string())?;

    if seq <= LAST_BRAIN_SEQ.load(std::sync::atomic::Ordering::SeqCst) {
        // A newer snapshot already won; writing this one would be a rollback.
        return Ok(());
    }

    write_atomically(path, |tmp| BrainIO::save_to_file(brain, tmp))?;
    LAST_BRAIN_SEQ.store(seq, std::sync::atomic::Ordering::SeqCst);
    Ok(())
}

pub fn save_persistent_brain_seq(brain: &FlyConnectome, seq: u64) -> Result<(), String> {
    save_brain_to(&get_brain_path(), brain, seq)
}

pub fn save_persistent_brain(brain: &FlyConnectome) -> Result<(), String> {
    save_persistent_brain_seq(brain, next_save_seq())
}

/// What happened when the brain file was read at startup.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainRecoveryNotice {
    /// Where the unreadable file was moved to.
    pub archived_path: String,
    /// Why it could not be read.
    pub error: String,
    pub archived_bytes: u64,
    /// Unix seconds. Formatting a calendar date is the frontend's job.
    pub timestamp_secs: u64,
    /// False when the file could not even be archived, in which case nothing
    /// was overwritten and the original is still in place.
    pub archived: bool,
}

pub enum BrainLoadOutcome {
    Loaded(Box<FlyConnectome>),
    /// No file yet. Writing a fresh brain is correct.
    Missing,
    /// The file was unreadable and has been moved aside. Writing a fresh brain
    /// is now safe, because the original still exists under a new name.
    Archived(Box<BrainRecoveryNotice>),
    /// Unreadable *and* un-archivable, typically because something else holds
    /// the file open. A fresh brain may be used in memory but must NOT be
    /// written to disk, or the original is destroyed.
    Blocked(Box<BrainRecoveryNotice>),
}

fn unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Read a brain file, moving it aside instead of losing it if it is unreadable.
///
/// # Why this is not `Option`
///
/// The previous version was `BrainIO::load_from_file(&path).ok()`, and the
/// caller treated `None` as "no brain yet" and wrote a fresh one over the top.
/// A parse error, a format change or a file held open by another process would
/// therefore have silently destroyed a trained connectome, with no trace that
/// anything had been lost. Distinguishing "absent" from "unreadable" is the
/// whole point.
pub fn load_brain_from(path: &std::path::Path) -> BrainLoadOutcome {
    // Clean up any orphaned temporary files from previous interrupted runs
    if let Some(parent) = path.parent() {
        if let Ok(entries) = fs::read_dir(parent) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    if ext.starts_with("tmp") {
                        let _ = fs::remove_file(p);
                    }
                }
            }
        }
    }

    if !path.exists() || !path.is_file() {
        return BrainLoadOutcome::Missing;
    }

    match BrainIO::load_from_file(path) {
        Ok(brain) => BrainLoadOutcome::Loaded(Box::new(brain)),
        Err(error) => {
            let bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            let secs = unix_secs();

            // Never clobber an existing archive: a second corruption in the
            // same second must not overwrite the first one's evidence.
            let mut archive = path.with_extension(format!("snn.corrupt_{secs}"));
            let mut n = 1u32;
            while archive.exists() {
                archive = path.with_extension(format!("snn.corrupt_{secs}_{n}"));
                n += 1;
            }

            let archived = fs::rename(path, &archive).is_ok()
                || (fs::copy(path, &archive).is_ok() && fs::remove_file(path).is_ok());

            let notice = Box::new(BrainRecoveryNotice {
                archived_path: archive.display().to_string(),
                error,
                archived_bytes: bytes,
                timestamp_secs: secs,
                archived,
            });

            if archived {
                BrainLoadOutcome::Archived(notice)
            } else {
                BrainLoadOutcome::Blocked(notice)
            }
        }
    }
}

pub fn load_persistent_brain_checked() -> BrainLoadOutcome {
    load_brain_from(&get_brain_path())
}

/// Convenience wrapper for callers that only want the brain.
///
/// Still archives an unreadable file as a side effect, so no path through the
/// program can quietly discard one.
pub fn load_persistent_brain() -> Option<FlyConnectome> {
    match load_persistent_brain_checked() {
        BrainLoadOutcome::Loaded(b) => Some(*b),
        _ => None,
    }
}

pub fn save_persistent_stats(stats: &PersistentArenaStats) -> Result<(), String> {
    let _guard = SAVE_LOCK.lock().map_err(|_| "save lock poisoned".to_string())?;
    let path = get_stats_path();
    write_atomically(&path, |tmp| {
        let file = File::create(tmp).map_err(|e| format!("Failed to create stats file: {e}"))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, stats)
            .map_err(|e| format!("JSON serialization error: {e}"))?;
        let file = writer.into_inner().map_err(|e| format!("Flush error: {e}"))?;
        file.sync_all().map_err(|e| format!("Sync error: {e}"))
    })
}

pub fn load_persistent_stats() -> Option<PersistentArenaStats> {
    load_json_or_archive(&get_stats_path())
}

/// Persist distillation progress, discarding a stale snapshot.
pub fn save_persistent_distillation_seq(
    progress: &crate::engine::DistillationProgress,
    seq: u64,
) -> Result<(), String> {
    let _guard = SAVE_LOCK.lock().map_err(|_| "save lock poisoned".to_string())?;

    if seq <= LAST_PROGRESS_SEQ.load(std::sync::atomic::Ordering::SeqCst) {
        return Ok(());
    }

    let path = get_distillation_path();
    write_atomically(&path, |tmp| {
        let file = File::create(tmp).map_err(|e| format!("Failed to create distillation file: {e}"))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, progress)
            .map_err(|e| format!("JSON serialization error: {e}"))?;
        let file = writer.into_inner().map_err(|e| format!("Flush error: {e}"))?;
        file.sync_all().map_err(|e| format!("Sync error: {e}"))
    })?;
    LAST_PROGRESS_SEQ.store(seq, std::sync::atomic::Ordering::SeqCst);
    Ok(())
}

pub fn save_persistent_distillation(progress: &crate::engine::DistillationProgress) -> Result<(), String> {
    save_persistent_distillation_seq(progress, next_save_seq())
}

pub fn load_persistent_distillation() -> Option<crate::engine::DistillationProgress> {
    load_json_or_archive(&get_distillation_path())
}

pub fn get_storage_info(brain: &FlyConnectome) -> StorageInfo {
    let b_path = get_brain_path();
    let s_path = get_stats_path();
    StorageInfo {
        storage_dir: get_storage_dir().to_string_lossy().to_string(),
        brain_path: b_path.to_string_lossy().to_string(),
        brain_exists: b_path.exists(),
        stats_exists: s_path.exists(),
        generation: brain.generation,
        games_played: brain.games_played,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_cargo_harness_paths_and_excludes_the_app() {
        for path in [
            "target/debug/deps/chess_snn_backend_lib-d54aefe639151e91.exe",
            "target/debug/examples/selfplay-d54aefe639151e91.exe",
            concat!(
                "target/debug/build/chess-snn-backend/d54aefe639151e91/out/",
                "chess_snn_backend_lib-d54aefe639151e91.exe"
            ),
        ] {
            assert!(is_harness_path(Path::new(path)), "{path}");
        }
        assert!(!is_harness_path(Path::new("target/release/chess-snn-backend.exe")));
        assert!(!is_harness_path(Path::new("app/out/chess-snn-backend-d54aefe639151e91.exe")));
    }

    /// The guard is the only thing between `cargo test` and the trained brain in
    /// the profile, so it is asserted rather than trusted. If Cargo's naming for
    /// test binaries ever changes, this fails here instead of quietly deleting
    /// somebody's self-play generations.
    #[test]
    fn unit_test_binary_resolves_storage_outside_the_profile() {
        let dir = get_storage_dir();
        assert!(
            dir.starts_with(std::env::temp_dir()),
            "a test binary must get a scratch directory, got {dir:?}"
        );
        assert!(test_harness_dir().is_some(), "harness detection did not fire");
    }
}

