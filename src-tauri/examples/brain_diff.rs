//! Does training actually reach the brain file?
//!
//! ```text
//! cargo run --release --example brain_diff -- snapshot   :: запомнить текущее состояние
//! ...погонять арену или дистилляцию, дождаться автосохранения...
//! cargo run --release --example brain_diff               :: сравнить с запомненным
//! ```
//!
//! Paths are resolved from the app's own storage directory, so nothing has to
//! be typed and the command behaves the same in cmd.exe, PowerShell and bash.
//! An explicit `A B` pair still works for comparing two arbitrary `.snn` files.

use chess_snn_backend_lib::persistence;
use chess_snn_backend_lib::snn::{BrainIO, FlyConnectome, CLAWS_PER_KC, TOTAL_KENYON_CELLS};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn snapshot_path() -> PathBuf {
    persistence::get_storage_dir().join("brain_diff_baseline.snn")
}

fn load(label: &str, path: &Path) -> Result<FlyConnectome, String> {
    BrainIO::load_from_file(path).map_err(|e| format!("{label} ({}): {e}", path.display()))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // ---- snapshot mode ----
    if args.first().map(|s| s.as_str()) == Some("snapshot") {
        let live = persistence::get_brain_path();
        if !live.exists() {
            eprintln!("Файла мозга нет: {}", live.display());
            eprintln!("Запустите приложение хотя бы раз, чтобы он появился.");
            return ExitCode::FAILURE;
        }
        let dest = snapshot_path();
        return match std::fs::copy(&live, &dest) {
            Ok(bytes) => {
                println!("Снимок сохранён: {}", dest.display());
                println!("{} байт. Теперь погоняйте обучение и запустите команду без аргументов.", bytes);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("Не удалось сделать снимок: {e}");
                ExitCode::FAILURE
            }
        };
    }

    // ---- diff mode ----
    let (path_a, path_b) = match args.len() {
        0 => (snapshot_path(), persistence::get_brain_path()),
        2 => (PathBuf::from(&args[0]), PathBuf::from(&args[1])),
        _ => {
            eprintln!("Использование:");
            eprintln!("  brain_diff snapshot     — запомнить текущий мозг");
            eprintln!("  brain_diff              — сравнить снимок с текущим");
            eprintln!("  brain_diff <A> <B>      — сравнить два .snn файла");
            return ExitCode::FAILURE;
        }
    };

    if args.is_empty() && !path_a.exists() {
        eprintln!("Снимка ещё нет.");
        eprintln!("Сначала: cargo run --release --example brain_diff -- snapshot");
        return ExitCode::FAILURE;
    }

    let (a, b) = match (load("A", &path_a), load("B", &path_b)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("Не удалось прочитать: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!("A: {}", path_a.display());
    println!("   поколение {}, партий {}", a.generation, a.games_played);
    println!("B: {}", path_b.display());
    println!("   поколение {}, партий {}\n", b.generation, b.games_played);

    let mut topo_diff = 0usize;
    let mut claw_diff = 0usize;
    let mut claw_max = 0.0f32;
    let mut claw_sum = 0.0f64;

    for c in 0..TOTAL_KENYON_CELLS {
        for k in 0..CLAWS_PER_KC {
            let x = &a.kenyon_cells[c].claws[k];
            let y = &b.kenyon_cells[c].claws[k];
            if x.feature_idx != y.feature_idx {
                topo_diff += 1;
            }
            let d = (x.weight - y.weight).abs();
            if d > 0.0 {
                claw_diff += 1;
                claw_sum += d as f64;
                claw_max = claw_max.max(d);
            }
        }
    }

    let mut mbon_diff = 0usize;
    let mut mbon_max = 0.0f32;
    let mut motor_diff = 0usize;
    let mut thr_diff = 0usize;
    for i in 0..TOTAL_KENYON_CELLS {
        let d = (a.eval_mbon.weights[i] - b.eval_mbon.weights[i]).abs();
        if d > 0.0 {
            mbon_diff += 1;
            mbon_max = mbon_max.max(d);
        }
        if a.kenyon_cells[i].motor_weight != b.kenyon_cells[i].motor_weight {
            motor_diff += 1;
        }
        if a.kenyon_cells[i].threshold != b.kenyon_cells[i].threshold {
            thr_diff += 1;
        }
    }

    let total = TOTAL_KENYON_CELLS * CLAWS_PER_KC;
    println!("Топология клешней различается: {} из {}", topo_diff, total);
    println!(
        "Веса клешней различаются:      {} из {} ({:.2}%)",
        claw_diff,
        total,
        100.0 * claw_diff as f64 / total as f64
    );
    if claw_diff > 0 {
        println!(
            "  средняя |дельта| = {:.6}, максимум = {:.6}",
            claw_sum / claw_diff as f64,
            claw_max
        );
    }
    println!(
        "MBON различается:              {} из {} (макс {:.6})",
        mbon_diff, TOTAL_KENYON_CELLS, mbon_max
    );
    println!("Моторные веса различаются:     {}", motor_diff);
    println!("Пороги различаются:            {}", thr_diff);

    println!("\nВЕРДИКТ:");
    if topo_diff > 0 {
        println!("  Топология клешней РАЗНАЯ — это разные мозги, а не обучение одного.");
        println!("  Между снимками сработал сброс: кнопка NTE, «Сброс весов» или «Сброс NTE».");
        println!("  Любое обучение до этого момента потеряно.");
    } else if claw_diff == 0 && mbon_diff == 0 && motor_diff == 0 {
        println!("  Файлы идентичны — обучение НЕ дошло до диска.");
        println!("  Вот здесь уже нужны логи приложения.");
    } else {
        println!("  Топология та же, веса сдвинуты — обучение ДОХОДИТ до диска.");
        if a.generation == b.generation && a.games_played == b.games_played {
            println!(
                "  Замечание: счётчики поколения/партий не изменились — дистилляция их не трогает,\n  \
                 это нормально для неё, но для арены было бы странно."
            );
        }
    }

    ExitCode::SUCCESS
}
