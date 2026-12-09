//! Structural audit of a saved connectome: not just weight magnitudes, but
//! whether the network's *connectivity* is still learning.
//!
//! ```text
//! cargo run --release --example brain_audit
//! ```
//!
//! What this answers that `brain_health` does not: saturation is a symptom, and
//! a low saturated count can hide a worse failure mode — a KC layer where a few
//! cells win every position (god neurons) and the rest have been pushed below
//! threshold permanently. That looks like "the weights are fine" while the
//! effective capacity has collapsed to a handful of cells.

use chess_snn_backend_lib::chess::Board;
use chess_snn_backend_lib::snn::{
    BrainIO, ConnectomeSoA, EvalKernel, EvalScratch, RootCtx, TOTAL_KENYON_CELLS,
};
use std::collections::HashMap;

const POSITIONS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
];

fn main() {
    let brain = match chess_snn_backend_lib::persistence::load_persistent_brain() {
        Some(b) => {
            println!(
                "Загружен сохранённый мозг (generation {}, партий {})\n",
                b.generation, b.games_played
            );
            b
        }
        None => {
            println!("Сохранённого мозга нет — используется fresh-seeded.");
            BrainIO::create_default_pretrained_brain_seeded(1)
        }
    };

    // ---------- 1. Weight distribution ----------
    let mut w_hist = [0usize; 8];
    let mut n_saturated = 0usize;
    let mut sum_abs = 0.0f64;
    let mut n = 0usize;
    for kc in brain.kenyon_cells.iter() {
        for s in kc.claws.iter() {
            let a = s.weight.abs();
            sum_abs += a as f64;
            n += 1;
            if a > 1.8 {
                n_saturated += 1;
            }
            let b = match a {
                x if x < 0.005 => 0,
                x if x < 0.05 => 1,
                x if x < 0.2 => 2,
                x if x < 0.8 => 3,
                x if x < 1.2 => 4,
                x if x < 1.8 => 5,
                x if x < 1.99 => 6,
                _ => 7,
            };
            w_hist[b] += 1;
        }
    }
    println!("=== ВЕСА ({} когтей) ===", n);
    let labels = [
        "<0.005 (мёртвые)", "0.005-0.05", "0.05-0.2", "0.2-0.8", "0.8-1.2", "1.2-1.8",
        "1.8-1.99 (насыщ.)", ">=1.99 (на клампе)",
    ];
    for (i, l) in labels.iter().enumerate() {
        println!("  {:<22} {:>8} {:>7.2}%", l, w_hist[i], 100.0 * w_hist[i] as f64 / n as f64);
    }
    println!("  средний |w| = {:.4}", sum_abs / n as f64);
    println!("  на клампе |w|>=2.0: {}", n_saturated);

    // ---------- 2. Threshold distribution ----------
    let mut t_hist = [0usize; 6];
    let mut thr_sum = 0.0f64;
    for kc in brain.kenyon_cells.iter() {
        thr_sum += kc.threshold as f64;
        let b = match kc.threshold {
            x if x <= 0.05 => 0,
            x if x < 0.3 => 1,
            x if x < 0.6 => 2,
            x if x < 1.0 => 3,
            x if x < 2.0 => 4,
            _ => 5,
        };
        t_hist[b] += 1;
    }
    println!("\n=== ПОРОГИ BCM (среднее {:.3}) ===", thr_sum / TOTAL_KENYON_CELLS as f64);
    let tlabels = ["<=0.02 (min clamp)", "0.02-0.3", "0.3-0.6", "0.6-1.0", "1.0-2.0", ">=2.0 (прибито к максимуму)"];
    for (i, l) in tlabels.iter().enumerate() {
        println!("  {:<28} {:>8} {:>7.2}%", l, t_hist[i], 100.0 * t_hist[i] as f64 / TOTAL_KENYON_CELLS as f64);
    }

    // ---------- 3. Structural dead cells ----------
    // A cell whose threshold exceeds what its own claws can *ever* produce is
    // silenced permanently — no input can reach it. This is the real capacity
    // metric, because it is independent of how many positions we sample.
    // Max potential with every claw active: sum |w| over pairs plus the
    // coincidence terms (both claws of a pair sharing a sign).
    let mut unreachable = 0usize;
    let mut margin_sum = 0.0f64;
    let mut n_margin = 0usize;
    let mut worst_margin = f32::INFINITY;
    for kc in brain.kenyon_cells.iter() {
        // Upper bound on |potential|: for each branch, |w0|+|w1| plus
        // |gamma*w0*w1| when the product is positive.
        let mut max_pot = 0.0f32;
        for b in 0..4 {
            let w0 = kc.claws[2 * b].weight;
            let w1 = kc.claws[2 * b + 1].weight;
            let lin = w0.abs() + w1.abs();
            let prod = w0 * w1;
            let coin = if prod > 0.0 {
                chess_snn_backend_lib::snn::GAMMA_DENDRITIC * prod * w0.signum()
            } else {
                0.0
            };
            max_pot += lin + coin.abs();
        }
        let margin = max_pot - kc.threshold;
        if margin < 0.0 {
            unreachable += 1;
        } else {
            margin_sum += margin as f64;
            n_margin += 1;
            worst_margin = worst_margin.min(margin);
        }
    }
    println!("\n=== СТРУКТУРНО МЁРТВЫЕ КЛЕТКИ ===");
    println!(
        "  порог выше достижимого максимума: {} из {} ({:.2}%)",
        unreachable,
        TOTAL_KENYON_CELLS,
        100.0 * unreachable as f64 / TOTAL_KENYON_CELLS as f64
    );
    if n_margin > 0 {
        println!(
            "  запас у живых: средний {:.3}, минимальный {:.3}",
            margin_sum / n_margin as f64,
            worst_margin
        );
    }

    // ---------- 4. Empirical firing: who actually wins Top-K? ----------
    let soa = ConnectomeSoA::from_connectome(&brain);
    let ctx = RootCtx::markovian();
    let mut sc = EvalScratch::new();

    // cell_idx -> number of evaluations (hemisphere slots) where it fired
    let mut fire_counts: HashMap<u32, u32> = HashMap::new();
    let mut total_spikes = 0usize;
    for fen in POSITIONS {
        let board = Board::from_fen(fen).unwrap_or_default();
        soa.evaluate_with(EvalKernel::Scalar, &board, &ctx, &mut sc, &brain, true);
        for &sp in &sc.spikes {
            *fire_counts.entry(sp).or_insert(0) += 1;
        }
        total_spikes += sc.spikes.len();
    }

    let mut counts: Vec<u32> = fire_counts.values().copied().collect();
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let distinct = fire_counts.len();
    // Each position evaluates both hemispheres, so the achievable distinct
    // count is bounded by positions * 2 * TOP_K, not by TOTAL_KENYON_CELLS.
    let achievable = POSITIONS.len() * 2 * chess_snn_backend_lib::snn::TOP_K_ACTIVE_SPIKES;
    println!(
        "\n=== АКТИВНОСТЬ ({} позиций, {} спайков) ===",
        POSITIONS.len(),
        total_spikes
    );
    println!("  различных клеток стреляет: {} (потолок выборки {})", distinct, achievable);
    if !counts.is_empty() && total_spikes > 0 {
        let top10: u32 = counts.iter().take(10).sum();
        println!(
            "  топ-10 клеток дают {:.1}% всех спайков",
            100.0 * top10 as f64 / total_spikes as f64
        );
        let entropy: f64 = counts
            .iter()
            .map(|c| {
                let p = *c as f64 / total_spikes as f64;
                -p * p.ln()
            })
            .sum();
        println!(
            "  энтропия распределения спайков: {:.3} нат (max ln N = {:.2})",
            entropy,
            (distinct as f64).ln()
        );
    }

    // ---------- 5. Verdict ----------
    println!("\n=== ВЕРДИКТ ===");
    let saturated_pct = 100.0 * n_saturated as f64 / n as f64;
    let dead_pct = 100.0 * unreachable as f64 / TOTAL_KENYON_CELLS as f64;
    if saturated_pct > 3.0 {
        println!(
            "  ⚠ Насыщение {:.1}% (>3%) — Top-K петля загнала синапсы к клампу.",
            saturated_pct
        );
        println!("     Лекарство: сон (Oja pullback); в self-play он теперь запускается.");
    } else {
        println!("  ✓ Насыщение {:.1}% — в пределах нормы.", saturated_pct);
    }
    if dead_pct > 5.0 {
        println!(
            "  ⚠ {} ({:.1}%) клеток структурно мертвы: порог выше любого достижимого потенциала.",
            unreachable, dead_pct
        );
        println!("     Это необратимо весами — нужен ресет порогов или сон (BCM-часть).");
    } else {
        println!(
            "  ✓ Структурно мёртвых клеток {:.1}% — ёмкость KC-слоя сохранна.",
            dead_pct
        );
    }
    if distinct < achievable / 2 {
        println!(
            "  ⚠ Активность сконцентрирована: {} клеток из достижимых {}.",
            distinct,
            achievable / 2
        );
    } else {
        println!(
            "  ✓ Разнообразие спайков в норме ({} из {}).",
            distinct, achievable
        );
    }
}
