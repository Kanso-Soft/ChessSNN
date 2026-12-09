use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

// Windows CREATE_NO_WINDOW flag to prevent console flashing
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StockfishCandidate {
    pub uci: String,
    pub centipawns: i32,
    pub confidence: f32,
    pub is_best: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StockfishAnalysisResult {
    pub best_move_uci: String,
    pub eval_centipawns: i32,
    pub win_probability: f32,
    pub depth_searched: u8,
    pub pv_line: Vec<String>,
    pub candidate_moves: Vec<StockfishCandidate>,
    pub threat_assessment: String,
}

pub struct RealStockfishUci;

impl RealStockfishUci {
    /// Detect Stockfish binary location
    pub fn find_binary() -> Option<PathBuf> {
        let mut candidates = Vec::new();

        // 0. Explicit override via environment variable
        if let Ok(custom) = std::env::var("CHESSSNN_STOCKFISH_PATH") {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.exists() && p.is_file() {
                    return Some(p);
                }
            }
        }

        // 1. Check relative to current executable (installed Tauri app)
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                candidates.push(parent.join("stockfish.exe"));
                candidates.push(parent.join("bin").join("stockfish.exe"));
                candidates.push(parent.join("resources").join("bin").join("stockfish.exe"));
                candidates.push(parent.join("resources").join("stockfish.exe"));
            }
        }

        // 2. Check development paths relative to working directory / manifest
        candidates.push(PathBuf::from("bin").join("stockfish.exe"));
        candidates.push(PathBuf::from("src-tauri").join("bin").join("stockfish.exe"));
        candidates.push(PathBuf::from("..").join("src-tauri").join("bin").join("stockfish.exe"));

        for p in candidates {
            if p.exists() && p.is_file() {
                return Some(p);
            }
        }

        // 3. Fallback: check if 'stockfish' or 'stockfish.exe' is in system PATH
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let p = dir.join("stockfish.exe");
                if p.exists() && p.is_file() {
                    return Some(p);
                }
            }
        }

        None
    }

    /// Check if real Stockfish binary is available
    pub fn is_available() -> bool {
        Self::find_binary().is_some()
    }

    /// Run Stockfish search for best move on a position
    pub fn search_best_move(
        fen: &str,
        depth: u8,
        time_limit_ms: u64,
        target_elo: Option<u32>,
    ) -> Result<Option<(String, i32)>, String> {
        let bin_path = Self::find_binary().ok_or_else(|| {
            crate::i18n::tr(
                "Stockfish binary not found (stockfish.exe)",
                "Бинарный файл Stockfish не найден (stockfish.exe)",
                "Бінарний файл Stockfish не знайдено (stockfish.exe)",
            )
            .to_string()
        })?;

        let mut cmd = Command::new(&bin_path);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "{}: {e}",
                crate::i18n::tr(
                    "Failed to launch Stockfish",
                    "Ошибка запуска Stockfish",
                    "Помилка запуску Stockfish",
                )
            )
        })?;
        crate::desktop::assign_child_to_kill_job(&child);

        let mut stdin = child.stdin.take().ok_or_else(|| {
            crate::i18n::tr(
                "Failed to open Stockfish stdin",
                "Не удалось открыть stdin Stockfish",
                "Не вдалося відкрити stdin Stockfish",
            )
            .to_string()
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            crate::i18n::tr(
                "Failed to open Stockfish stdout",
                "Не удалось открыть stdout Stockfish",
                "Не вдалося відкрити stdout Stockfish",
            )
            .to_string()
        })?;

        // 1. Send UCI setup commands
        let mut init_commands = String::new();
        init_commands.push_str("uci\n");
        init_commands.push_str("setoption name Threads value 2\n");
        init_commands.push_str("setoption name Hash value 32\n");

        if let Some(elo) = target_elo {
            if elo >= 3200 {
                init_commands.push_str("setoption name UCI_LimitStrength value false\n");
            } else if elo < 1320 {
                // Stockfish's UCI_Elo cannot be set below 1320.
                // For sub-1320 ratings, use Stockfish's native "Skill Level" (0..20)
                let skill = match elo {
                    e if e <= 900 => 0,
                    e if e <= 1050 => 1,
                    e if e <= 1180 => 2,
                    _ => 3,
                };
                init_commands.push_str("setoption name UCI_LimitStrength value false\n");
                init_commands.push_str(&format!("setoption name Skill Level value {skill}\n"));
            } else {
                let clamped_elo = elo.clamp(1320, 3190);
                init_commands.push_str("setoption name UCI_LimitStrength value true\n");
                init_commands.push_str(&format!("setoption name UCI_Elo value {clamped_elo}\n"));
            }
        } else {
            init_commands.push_str("setoption name UCI_LimitStrength value false\n");
        }

        init_commands.push_str("isready\n");
        init_commands.push_str(&format!("position fen {fen}\n"));
        init_commands.push_str(&format!("go depth {depth} movetime {time_limit_ms}\n"));

        stdin
            .write_all(init_commands.as_bytes())
            .map_err(|e| {
                format!(
                    "{}: {e}",
                    crate::i18n::tr(
                        "Failed to write to Stockfish stdin",
                        "Ошибка записи в stdin Stockfish",
                        "Помилка запису в stdin Stockfish",
                    )
                )
            })?;
        stdin.flush().map_err(|e| e.to_string())?;

        let reader = BufReader::new(stdout);
        let mut best_move = None;
        let mut last_score = 0i32;

        for line_res in reader.lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => break,
            };

            // Parse score from info line: info depth 5 ... score cp 35 ...
            if line.starts_with("info ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                for i in 0..parts.len() {
                    if parts[i] == "score" && i + 2 < parts.len() {
                        if parts[i + 1] == "cp" {
                            if let Ok(cp) = parts[i + 2].parse::<i32>() {
                                last_score = cp;
                            }
                        } else if parts[i + 1] == "mate" {
                            if let Ok(m) = parts[i + 2].parse::<i32>() {
                                last_score = if m > 0 {
                                    100_000 - m * 100
                                } else {
                                    -100_000 - m * 100
                                };
                            }
                        }
                    }
                }
            }

            // Parse bestmove line: bestmove e2e4 ...
            if line.starts_with("bestmove ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() > 1 && parts[1] != "(none)" {
                    best_move = Some(parts[1].to_string());
                }
                break;
            }
        }

        // Graceful quit
        let _ = stdin.write_all(b"quit\n");
        let _ = stdin.flush();
        let _ = child.wait();

        match best_move {
            Some(m) => Ok(Some((m, last_score))),
            None => Ok(None),
        }
    }

    /// Perform rich Grandmaster Coach analysis using real Stockfish 16.1
    pub fn analyze(
        fen: &str,
        depth: u8,
        time_limit_ms: u64,
        target_elo: Option<u32>,
    ) -> Result<StockfishAnalysisResult, String> {
        let bin_path = Self::find_binary().ok_or_else(|| {
            crate::i18n::tr(
                "Stockfish binary not found (stockfish.exe)",
                "Бинарный файл Stockfish не найден (stockfish.exe)",
                "Бінарний файл Stockfish не знайдено (stockfish.exe)",
            )
            .to_string()
        })?;

        let mut cmd = Command::new(&bin_path);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "{}: {e}",
                crate::i18n::tr(
                    "Failed to launch Stockfish",
                    "Ошибка запуска Stockfish",
                    "Помилка запуску Stockfish",
                )
            )
        })?;
        crate::desktop::assign_child_to_kill_job(&child);

        let mut stdin = child.stdin.take().ok_or_else(|| {
            crate::i18n::tr(
                "Failed to open Stockfish stdin",
                "Не удалось открыть stdin Stockfish",
                "Не вдалося відкрити stdin Stockfish",
            )
            .to_string()
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            crate::i18n::tr(
                "Failed to open Stockfish stdout",
                "Не удалось открыть stdout Stockfish",
                "Не вдалося відкрити stdout Stockfish",
            )
            .to_string()
        })?;

        let mut init_commands = String::new();
        init_commands.push_str("uci\n");
        init_commands.push_str("setoption name MultiPV value 3\n"); // Calculate top-3 candidate lines
        init_commands.push_str("setoption name Threads value 2\n");
        init_commands.push_str("setoption name Hash value 32\n");

        if let Some(elo) = target_elo {
            if elo >= 3200 {
                init_commands.push_str("setoption name UCI_LimitStrength value false\n");
            } else if elo < 1320 {
                let skill = match elo {
                    e if e <= 900 => 0,
                    e if e <= 1050 => 1,
                    e if e <= 1180 => 2,
                    _ => 3,
                };
                init_commands.push_str("setoption name UCI_LimitStrength value false\n");
                init_commands.push_str(&format!("setoption name Skill Level value {skill}\n"));
            } else {
                let clamped_elo = elo.clamp(1320, 3190);
                init_commands.push_str("setoption name UCI_LimitStrength value true\n");
                init_commands.push_str(&format!("setoption name UCI_Elo value {clamped_elo}\n"));
            }
        } else {
            init_commands.push_str("setoption name UCI_LimitStrength value false\n");
        }

        init_commands.push_str("isready\n");
        init_commands.push_str(&format!("position fen {fen}\n"));
        init_commands.push_str(&format!("go depth {depth} movetime {time_limit_ms}\n"));

        stdin
            .write_all(init_commands.as_bytes())
            .map_err(|e| {
                format!(
                    "{}: {e}",
                    crate::i18n::tr(
                        "Failed to write to Stockfish stdin",
                        "Ошибка записи в stdin Stockfish",
                        "Помилка запису в stdin Stockfish",
                    )
                )
            })?;
        stdin.flush().map_err(|e| e.to_string())?;

        let reader = BufReader::new(stdout);
        let mut best_move = String::new();
        let mut eval_score = 0i32;
        let mut pv_line = Vec::new();
        let mut candidate_moves = Vec::new();

        for line_res in reader.lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => break,
            };

            if line.starts_with("info ") && line.contains(" multipv ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                let mut pv_idx = 1;
                let mut cp = 0i32;
                let mut pv_moves = Vec::new();

                for i in 0..parts.len() {
                    if parts[i] == "multipv" && i + 1 < parts.len() {
                        if let Ok(idx) = parts[i + 1].parse::<usize>() {
                            pv_idx = idx;
                        }
                    }
                    if parts[i] == "score" && i + 2 < parts.len() {
                        if parts[i + 1] == "cp" {
                            if let Ok(v) = parts[i + 2].parse::<i32>() {
                                cp = v;
                            }
                        } else if parts[i + 1] == "mate" {
                            if let Ok(m) = parts[i + 2].parse::<i32>() {
                                cp = if m > 0 { 100_000 - m * 100 } else { -100_000 - m * 100 };
                            }
                        }
                    }
                    if parts[i] == "pv" {
                        pv_moves = parts[(i + 1)..].iter().map(|s| s.to_string()).collect();
                        break;
                    }
                }

                if let Some(first_move) = pv_moves.first().cloned() {
                    if pv_idx == 1 {
                        eval_score = cp;
                        best_move = first_move.clone();
                        pv_line = pv_moves.clone();
                    }

                    // Update or insert into candidates list
                    if let Some(existing) = candidate_moves.iter_mut().find(|c: &&mut StockfishCandidate| c.uci == first_move) {
                        existing.centipawns = cp;
                    } else if candidate_moves.len() < 5 {
                        candidate_moves.push(StockfishCandidate {
                            uci: first_move,
                            centipawns: cp,
                            confidence: 1.0 / (1.0 + (- (cp as f32) / 400.0).exp()),
                            is_best: pv_idx == 1,
                        });
                    }
                }
            }

            if line.starts_with("bestmove ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() > 1 && parts[1] != "(none)" {
                    if best_move.is_empty() {
                        best_move = parts[1].to_string();
                    }
                }
                break;
            }
        }

        let _ = stdin.write_all(b"quit\n");
        let _ = stdin.flush();
        let _ = child.wait();

        candidate_moves.sort_by(|a, b| b.centipawns.cmp(&a.centipawns));
        for (i, c) in candidate_moves.iter_mut().enumerate() {
            c.is_best = i == 0;
        }

        let win_prob = 1.0 / (1.0 + (- (eval_score as f32) / 400.0).exp());

        Ok(StockfishAnalysisResult {
            best_move_uci: if best_move.is_empty() { "e2e4".to_string() } else { best_move },
            eval_centipawns: eval_score,
            win_probability: win_prob,
            depth_searched: depth,
            pv_line,
            candidate_moves,
            threat_assessment: if eval_score < -200 {
                crate::i18n::tr(
                    "Critical Stockfish pressure: maximum defensive precision required!",
                    "Критическое давление Stockfish: требуется предельная точность в защите!",
                    "Критичний тиск Stockfish: потрібна максимальна точність у захисті!",
                )
                .to_string()
            } else if eval_score > 200 {
                crate::i18n::tr(
                    "Positional advantage: attacking lines are open!",
                    "Позиционное преимущество: атакующие линии вскрыты!",
                    "Позиційна перевага: атакувальні лінії відкриті!",
                )
                .to_string()
            } else {
                crate::i18n::tr(
                    "Dynamic equality: balanced positional struggle.",
                    "Динамическое равенство: плотная позиционная борьба.",
                    "Динамічна рівновага: щільна позиційна боротьба.",
                )
                .to_string()
            },
        })
    }
}

/// A persistent UCI session with a single Stockfish process.
///
/// `RealStockfishUci::search_best_move` spawns and tears down a process for
/// every call. During distillation the teacher is queried once per training
/// sample (hundreds per batch), so process startup plus the `uci`/`isready`
/// handshake — easily 50-150 ms on Windows — would dwarf the search budget
/// itself. Keeping one process alive and reusing it across `position`+`go`
/// cycles removes that overhead: after the handshake a search costs only its
/// own `movetime`.
///
/// The session is *not* internally synchronized. Wrap it in a `Mutex` and build
/// a small pool (one per rayon worker) so parallel sample generation can query
/// several teachers without contending on a single process.
pub struct StockfishSession {
    child: Child,
    stdin: ChildStdin,
    reader: BufReader<ChildStdout>,
}

impl StockfishSession {
    /// Spawn Stockfish and complete the UCI handshake. Returns `Err` if the
    /// binary is missing or the process fails to start / respond, so callers
    /// can fall back to the in-process classical teacher.
    pub fn spawn(threads: usize, hash_mb: usize) -> Result<Self, String> {
        let bin_path = RealStockfishUci::find_binary().ok_or_else(|| {
            crate::i18n::tr(
                "Stockfish binary not found (stockfish.exe)",
                "Бинарный файл Stockfish не найден (stockfish.exe)",
                "Бінарний файл Stockfish не знайдено (stockfish.exe)",
            )
            .to_string()
        })?;

        let mut cmd = Command::new(&bin_path);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "{}: {e}",
                crate::i18n::tr(
                    "Failed to launch Stockfish",
                    "Ошибка запуска Stockfish",
                    "Помилка запуску Stockfish",
                )
            )
        })?;
        crate::desktop::assign_child_to_kill_job(&child);

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| {
                crate::i18n::tr(
                    "Failed to open Stockfish stdin",
                    "Не удалось открыть stdin Stockfish",
                    "Не вдалося відкрити stdin Stockfish",
                )
                .to_string()
            })?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| {
                crate::i18n::tr(
                    "Failed to open Stockfish stdout",
                    "Не удалось открыть stdout Stockfish",
                    "Не вдалося відкрити stdout Stockfish",
                )
                .to_string()
            })?;
        let mut reader = BufReader::new(stdout);

        // Handshake: `uci` -> wait for `uciok`, then options + `isready` ->
        // wait for `readyok`. Blocking reads are safe here because a healthy
        // Stockfish always emits both sentinels promptly after startup.
        writeln!(stdin, "uci").map_err(|e| e.to_string())?;
        stdin.flush().map_err(|e| e.to_string())?;
        Self::expect_sentinel(&mut reader, "uciok")?;

        writeln!(stdin, "setoption name Threads value {}", threads.max(1))
            .map_err(|e| e.to_string())?;
        writeln!(stdin, "setoption name Hash value {}", hash_mb.max(1))
            .map_err(|e| e.to_string())?;
        writeln!(stdin, "setoption name UCI_LimitStrength value false")
            .map_err(|e| e.to_string())?;
        writeln!(stdin, "isready").map_err(|e| e.to_string())?;
        stdin.flush().map_err(|e| e.to_string())?;
        Self::expect_sentinel(&mut reader, "readyok")?;

        Ok(Self {
            child,
            stdin,
            reader,
        })
    }

    /// Search a position and return `(best_move_uci, score_cp)`. The score is
    /// Stockfish's raw UCI evaluation: centipawns from the *side-to-move*
    /// perspective at the root, with mate scores mapped to ±(100000 − mate·100).
    /// Callers that need a White-perspective value must flip the sign for Black.
    ///
    /// `Ok(None)` means the search produced no move (e.g. the process died
    /// mid-search); the caller should treat that as "teacher unavailable" and
    /// fall back, not as a hard error.
    pub fn search(
        &mut self,
        fen: &str,
        depth: u8,
        movetime_ms: u64,
    ) -> Result<Option<(String, i32)>, String> {
        // If the process already exited, fail fast so the caller falls back
        // instead of writing into a dead pipe and blocking on EOF.
        if let Some(status) = self.child.try_wait().map_err(|e| e.to_string())? {
            return Err(format!("Stockfish session terminated early: {status}"));
        }

        writeln!(self.stdin, "position fen {fen}").map_err(|e| e.to_string())?;
        writeln!(self.stdin, "go depth {depth} movetime {movetime_ms}")
            .map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())?;

        let mut best_move: Option<String> = None;
        let mut last_score = 0i32;
        let mut line = String::new();

        loop {
            line.clear();
            let n = self.reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                // EOF: the process closed stdout (crash or quit). Bail with
                // whatever we have; the caller falls back on None.
                break;
            }
            let t = line.trim();

            if t.starts_with("info ") {
                let parts: Vec<&str> = t.split_whitespace().collect();
                for i in 0..parts.len() {
                    if parts[i] == "score" && i + 2 < parts.len() {
                        if parts[i + 1] == "cp" {
                            if let Ok(cp) = parts[i + 2].parse::<i32>() {
                                last_score = cp;
                            }
                        } else if parts[i + 1] == "mate" {
                            if let Ok(m) = parts[i + 2].parse::<i32>() {
                                last_score = if m > 0 {
                                    100_000 - m * 100
                                } else {
                                    -100_000 - m * 100
                                };
                            }
                        }
                    }
                }
            } else if t.starts_with("bestmove ") {
                let parts: Vec<&str> = t.split_whitespace().collect();
                if parts.len() > 1 && parts[1] != "(none)" {
                    best_move = Some(parts[1].to_string());
                }
                break;
            }
        }

        Ok(best_move.map(|m| (m, last_score)))
    }

    fn expect_sentinel(reader: &mut BufReader<ChildStdout>, sentinel: &str) -> Result<(), String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err(format!(
                    "Stockfish closed stdout before emitting `{sentinel}`"
                ));
            }
            if line.trim().starts_with(sentinel) {
                return Ok(());
            }
        }
    }
}

impl Drop for StockfishSession {
    fn drop(&mut self) {
        // Graceful quit with a bounded wait; force kill if wedged so shutdown never hangs.
        let _ = self.stdin.write_all(b"quit\n");
        let _ = self.stdin.flush();
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(300);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return;
                }
            }
        }
    }
}
