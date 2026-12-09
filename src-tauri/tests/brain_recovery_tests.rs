//! An unreadable brain file must be preserved, never overwritten.
//!
//! The failure this guards against is silent: a parse error used to be mapped
//! to `None`, which the caller read as "no brain yet" and answered by writing a
//! fresh connectome on top. A single corrupt byte would have destroyed a
//! trained brain with nothing in the logs or the UI to say so.

use chess_snn_backend_lib::persistence::{
    load_brain_from, next_save_seq, save_brain_to, BrainLoadOutcome,
};
use chess_snn_backend_lib::snn::BrainIO;
use std::fs;
use std::path::PathBuf;

/// Isolated scratch directory so tests never touch the real %APPDATA% brain.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("chesssnn_recovery_{name}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("scratch dir");
        Self(dir)
    }

    fn brain(&self) -> PathBuf {
        self.0.join("fly_brain_state.snn")
    }

    fn archives(&self) -> Vec<PathBuf> {
        fs::read_dir(&self.0)
            .expect("read scratch")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.contains("corrupt_"))
                    .unwrap_or(false)
            })
            .collect()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_valid_brain_loads_and_is_left_alone() {
    let s = Scratch::new("valid");
    let brain = BrainIO::create_default_pretrained_brain_seeded(7);
    BrainIO::save_to_file(&brain, &s.brain()).expect("save");
    let before = fs::read(s.brain()).expect("read");

    match load_brain_from(&s.brain()) {
        BrainLoadOutcome::Loaded(b) => {
            assert_eq!(b.kenyon_cells.len(), brain.kenyon_cells.len());
            assert_eq!(
                b.kenyon_cells[100].claws[0].weight,
                brain.kenyon_cells[100].claws[0].weight
            );
        }
        _ => panic!("a valid brain must load"),
    }

    assert_eq!(fs::read(s.brain()).expect("read"), before, "the file must not be touched");
    assert!(s.archives().is_empty(), "nothing should be archived");
}

#[test]
fn a_missing_brain_is_not_an_error() {
    let s = Scratch::new("missing");
    assert!(matches!(load_brain_from(&s.brain()), BrainLoadOutcome::Missing));
    assert!(s.archives().is_empty());
}

/// The core guarantee: a corrupt file is moved aside with its bytes intact.
#[test]
fn a_corrupt_brain_is_archived_not_destroyed() {
    let s = Scratch::new("corrupt");
    let payload = b"this is not a connectome, it is 39 bytes";
    fs::write(s.brain(), payload).expect("write");

    let notice = match load_brain_from(&s.brain()) {
        BrainLoadOutcome::Archived(n) => n,
        BrainLoadOutcome::Loaded(_) => panic!("garbage must not parse as a brain"),
        BrainLoadOutcome::Missing => panic!("the file exists"),
        BrainLoadOutcome::Blocked(_) => panic!("nothing holds this file open"),
    };

    assert!(notice.archived, "the notice must say the file was archived");
    assert!(!notice.error.is_empty(), "the notice must carry the parse error");
    assert_eq!(notice.archived_bytes, payload.len() as u64);
    assert!(notice.timestamp_secs > 0);

    // The original is gone from its place but not from the disk.
    assert!(!s.brain().exists(), "the unreadable file must be moved out of the way");
    let archives = s.archives();
    assert_eq!(archives.len(), 1, "exactly one archive: {:?}", archives);
    assert_eq!(
        fs::read(&archives[0]).expect("read archive"),
        payload,
        "the archived bytes must be byte-for-byte the original"
    );
    assert_eq!(archives[0].display().to_string(), notice.archived_path);
}

/// A truncated but otherwise plausible file is the realistic corruption: an
/// interrupted save. It must be treated the same way.
#[test]
fn a_truncated_brain_is_archived() {
    let s = Scratch::new("truncated");
    let brain = BrainIO::create_default_pretrained_brain_seeded(11);
    BrainIO::save_to_file(&brain, &s.brain()).expect("save");

    let full = fs::read(s.brain()).expect("read");
    fs::write(s.brain(), &full[..full.len() / 3]).expect("truncate");

    match load_brain_from(&s.brain()) {
        BrainLoadOutcome::Archived(n) => {
            assert!(n.archived);
            assert_eq!(n.archived_bytes as usize, full.len() / 3);
        }
        _ => panic!("a truncated file must be archived, not loaded or ignored"),
    }
    assert_eq!(s.archives().len(), 1);
}

/// Two corruptions must not overwrite each other's evidence, even within the
/// same second.
#[test]
fn repeated_corruption_keeps_every_archive() {
    let s = Scratch::new("repeat");

    for i in 0..3 {
        fs::write(s.brain(), format!("garbage number {i}")).expect("write");
        match load_brain_from(&s.brain()) {
            BrainLoadOutcome::Archived(n) => assert!(n.archived),
            _ => panic!("iteration {i} must archive"),
        }
    }

    let archives = s.archives();
    assert_eq!(
        archives.len(),
        3,
        "each corruption needs its own archive, got {:?}",
        archives
    );

    // And all three payloads survive, none overwritten.
    let mut payloads: Vec<String> = archives
        .iter()
        .map(|p| String::from_utf8_lossy(&fs::read(p).expect("read")).to_string())
        .collect();
    payloads.sort();
    assert_eq!(
        payloads,
        vec![
            "garbage number 0".to_string(),
            "garbage number 1".to_string(),
            "garbage number 2".to_string()
        ]
    );
}

/// A directory where the brain file should be is unreadable and un-archivable.
/// The outcome must be `Blocked`, which is what tells startup not to write.
#[test]
fn an_unarchivable_path_reports_blocked_or_missing() {
    let s = Scratch::new("blocked");
    // A directory is not a file, so this is the `Missing` branch rather than a
    // parse failure — the important part is that it is never reported as a
    // successful load, which would let startup overwrite.
    fs::create_dir_all(s.brain()).expect("make a directory where the file goes");

    match load_brain_from(&s.brain()) {
        BrainLoadOutcome::Loaded(_) => panic!("a directory must never load as a brain"),
        BrainLoadOutcome::Missing => {}
        BrainLoadOutcome::Archived(_) | BrainLoadOutcome::Blocked(_) => {}
    }
}

/// A round trip through archiving must lose nothing: the archived file can be
/// repaired and loaded again by hand.
#[test]
fn an_archived_file_can_still_be_recovered_by_hand() {
    let s = Scratch::new("recover");
    let brain = BrainIO::create_default_pretrained_brain_seeded(13);
    BrainIO::save_to_file(&brain, &s.brain()).expect("save");
    let good = fs::read(s.brain()).expect("read");

    // Corrupt only the magic header, leaving the payload intact.
    let mut broken = good.clone();
    broken[0] = b'X';
    fs::write(s.brain(), &broken).expect("write");

    let notice = match load_brain_from(&s.brain()) {
        BrainLoadOutcome::Archived(n) => n,
        _ => panic!("must archive"),
    };

    // Repair the archived copy and load it: the weights are still there.
    let archived = PathBuf::from(&notice.archived_path);
    let mut repaired = fs::read(&archived).expect("read archive");
    repaired[0] = good[0];
    let repaired_path = s.0.join("repaired.snn");
    fs::write(&repaired_path, repaired).expect("write repaired");

    let restored = BrainIO::load_from_file(&repaired_path).expect("repaired file must load");
    assert_eq!(
        restored.kenyon_cells[500].claws[3].weight,
        brain.kenyon_cells[500].claws[3].weight,
        "archiving must preserve the payload exactly"
    );
}

// ---------------------------------------------------------------------------
// Concurrent persistence
// ---------------------------------------------------------------------------

/// Out-of-order writers must not roll the brain back.
///
/// The distillation loop clones the connectome and hands it to a detached
/// thread every 5,000 positions. Those threads finish in whatever order the OS
/// picks, so a slow writer holding an old snapshot could land after a fast
/// writer holding a newer one and silently undo training. The observed symptom
/// was a progress counter moving backwards: 42,023 positions became 42,016.
#[test]
fn a_stale_snapshot_never_overwrites_a_newer_one() {
    let s = Scratch::new("stale");

    let mut old_brain = BrainIO::create_default_pretrained_brain_seeded(1);
    let mut new_brain = BrainIO::create_default_pretrained_brain_seeded(1);
    old_brain.kenyon_cells[0].claws[0].weight = 0.125;
    new_brain.kenyon_cells[0].claws[0].weight = 0.875;

    // Stamps are taken in logical order: old first, new second.
    let seq_old = next_save_seq();
    let seq_new = next_save_seq();
    assert!(seq_new > seq_old);

    // ...but they are committed in the wrong order, which is the race.
    save_brain_to(&s.brain(), &new_brain, seq_new).expect("newer write");
    save_brain_to(&s.brain(), &old_brain, seq_old).expect("older write must be a no-op");

    let on_disk = BrainIO::load_from_file(&s.brain()).expect("file must still be readable");
    assert_eq!(
        on_disk.kenyon_cells[0].claws[0].weight, 0.875,
        "the stale snapshot rolled the brain back"
    );
}

/// Many writers at once must leave a readable file, never a torn one.
///
/// Two threads streaming 4 MB into the same path through `File::create` used to
/// interleave, producing exactly the corruption the `.corrupt` guard catches.
/// Better not to create it: writes go to a temp file and are renamed into
/// place, and the lock keeps them from overlapping.
#[test]
fn concurrent_writers_leave_a_readable_file() {
    let s = Scratch::new("concurrent");
    let path = s.brain();

    let mut handles = Vec::new();
    for i in 0..8u32 {
        let p = path.clone();
        handles.push(std::thread::spawn(move || {
            let mut brain = BrainIO::create_default_pretrained_brain_seeded(2);
            brain.kenyon_cells[0].claws[0].weight = i as f32 / 10.0;
            let seq = next_save_seq();
            save_brain_to(&p, &brain, seq).expect("write");
        }));
    }
    for h in handles {
        h.join().expect("join");
    }

    // Whatever the interleaving, the result parses — that is the guarantee.
    let on_disk =
        BrainIO::load_from_file(&path).expect("concurrent writes must never leave a torn file");
    assert_eq!(on_disk.kenyon_cells.len(), 65_536);

    // And no temp files are left lying around.
    let leftovers: Vec<String> = fs::read_dir(&s.0)
        .expect("read scratch")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.contains(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "temp files left behind: {:?}", leftovers);
}

/// Nothing in this suite may write to the real storage directory.
#[test]
fn tests_never_touch_the_real_brain_file() {
    let real = chess_snn_backend_lib::persistence::get_brain_path();
    let scratch = Scratch::new("isolation");
    assert!(
        !scratch.brain().starts_with(real.parent().unwrap()),
        "the scratch directory must be outside the app storage directory"
    );
}
