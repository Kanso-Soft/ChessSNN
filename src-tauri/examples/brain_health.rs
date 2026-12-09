use chess_snn_backend_lib::snn::{BrainIO, SLEEP_OJA_RHO, TOTAL_KENYON_CELLS};

fn main() {
    let arg: Option<String> = std::env::args().nth(1);
    let brain = match arg {
        Some(path) => {
            println!("Файл: {}", path);
            match BrainIO::load_from_file(std::path::Path::new(&path)) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("Не удалось прочитать {}: {}", path, e);
                    std::process::exit(1);
                }
            }
        }
        None => match chess_snn_backend_lib::persistence::load_persistent_brain() {
            Some(b) => { println!("Загружен сохранённый мозг из %APPDATA%"); b }
            None => { println!("Сохранённого мозга нет"); BrainIO::create_default_pretrained_brain_seeded(1) }
        },
    };
    println!("Поколение {}, партий сыграно {}\n", brain.generation, brain.games_played);

    let mut hist = [0usize; 8];
    let mut max = 0.0f32; let mut sum = 0.0f64; let mut n = 0usize;
    let mut saturated = 0usize;
    for c in brain.kenyon_cells.iter() {
        for s in c.claws.iter() {
            let a = s.weight.abs();
            max = max.max(a); sum += a as f64; n += 1;
            if a > SLEEP_OJA_RHO { saturated += 1; }
            let b = match a {
                x if x < 0.005 => 0, x if x < 0.010 => 1, x if x < 0.025 => 2,
                x if x < 0.05 => 3, x if x < 0.2 => 4, x if x < 0.8 => 5,
                x if x < 1.8 => 6, _ => 7 };
            hist[b] += 1;
        }
    }
    let labels = ["<0.005","0.005-0.010","0.010-0.025 (дельты 1M)","0.025-0.05","0.05-0.2","0.2-0.8","0.8-1.8",">1.8 (раздутые)"];
    println!("{:<28} {:>10} {:>8}", "диапазон |w|", "синапсов", "доля");
    for (i,l) in labels.iter().enumerate() {
        println!("{:<28} {:>10} {:>7.2}%", l, hist[i], 100.0*hist[i] as f64/n as f64);
    }
    println!("\nсредний |w| = {:.4}, пик = {:.4}", sum/n as f64, max);
    let mut mbon_sat = 0usize;
    for w in brain.eval_mbon.weights.iter() { if w.abs() > SLEEP_OJA_RHO { mbon_sat += 1; } }
    println!("раздутых клешней (|w|>{}): {}  |  раздутых MBON: {}", SLEEP_OJA_RHO, saturated, mbon_sat);

    let thr: Vec<f32> = brain.kenyon_cells.iter().map(|c| c.threshold).collect();
    let tmin = thr.iter().copied().fold(f32::INFINITY, f32::min);
    let tmax = thr.iter().copied().fold(0.0f32, f32::max);
    let tmean: f64 = thr.iter().map(|t| *t as f64).sum::<f64>() / TOTAL_KENYON_CELLS as f64;
    println!("пороги BCM: min {:.3}, среднее {:.3}, max {:.3}", tmin, tmean, tmax);

    println!("\nВЕРДИКТ:");
    if saturated + mbon_sat == 0 {
        println!("  Раздутых весов нет — сон сейчас ничего не подтянет.");
        println!("  Польза только от сброса следов усталости и нейрогормонов.");
    } else {
        println!("  Есть {} раздутых весов — сон их мягко подтянет к {}.", saturated+mbon_sat, SLEEP_OJA_RHO);
    }
}
