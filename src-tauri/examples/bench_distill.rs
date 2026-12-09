//! Параллельная vs последовательная фаза дистилляции. Только замер.
use chess_snn_backend_lib::chess::{generate_legal_moves, Board};
use chess_snn_backend_lib::snn::plasticity::StdpPlasticityEngine;
use chess_snn_backend_lib::snn::{BrainIO, ConnectomeSoA, EvalScratch, RootCtx};
use rayon::prelude::*;
use std::time::Instant;

const SEED: &str = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
const BATCH: usize = 256;

fn main() {
    println!("потоков rayon: {}", rayon::current_num_threads());
    let mut brain = BrainIO::create_default_pretrained_brain_seeded(1);

    let t = Instant::now();
    let snap = brain.clone();
    let t_clone = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let soa = ConnectomeSoA::from_connectome(&snap);
    let t_soa = t.elapsed().as_secs_f64() * 1000.0;
    println!("подготовка батча: clone {:.1} ms + SoA {:.1} ms = {:.1} ms\n", t_clone, t_soa, t_clone + t_soa);

    // --- параллельная фаза ---
    let t = Instant::now();
    let samples: Vec<(Vec<u32>, Vec<u8>)> = (0..BATCH)
        .into_par_iter()
        .filter_map(|i| {
            let mut b = Board::from_fen(SEED).ok()?;
            for step in 0..(i % 12) + 1 {
                let mv = generate_legal_moves(&mut b);
                if mv.is_empty() { break; }
                let c = mv[((i + step) * 31) % mv.len()];
                if !b.make_move(c) { break; }
            }
            let legal = generate_legal_moves(&mut b);
            if legal.is_empty() { return None; }
            let ctx = RootCtx::for_position(&b);
            let mut sc = EvalScratch::new();
            soa.evaluate_for_training(&b, &ctx, &mut sc, &snap);
            let idx = sc.spikes.clone();
            let masks: Vec<u8> = idx.iter().map(|&k| sc.claw_mask()[k as usize]).collect();
            let _ = legal.iter().max_by_key(|m| snap.score_move_prior(&sc.heat, m, &b));
            Some((idx, masks))
        })
        .collect();
    let t_par = t.elapsed().as_secs_f64() * 1000.0;

    // --- последовательная фаза под блокировкой ---
    let t = Instant::now();
    for (idx, masks) in &samples {
        StdpPlasticityEngine::apply_distillation_dopamine(&mut brain, 0.75, idx, masks);
        StdpPlasticityEngine::apply_bcm_homeostasis(&mut brain, idx);
        for &k in idx {
            let cell = &mut brain.kenyon_cells[k as usize];
            if cell.motor_source == 12 && cell.motor_target == 28 {
                cell.motor_weight = (cell.motor_weight + 0.05).clamp(-1.5, 1.5);
            }
        }
        for &k in idx {
            let w = brain.eval_mbon.weights[k as usize];
            brain.eval_mbon.weights[k as usize] = (w + 0.001).clamp(-2.0, 2.0);
        }
    }
    let t_ser = t.elapsed().as_secs_f64() * 1000.0;

    let total = t_clone + t_soa + t_par + t_ser;
    println!("батч {} позиций (получено {}):", BATCH, samples.len());
    println!("  подготовка (clone+SoA)  {:>8.1} ms  {:>5.1}%", t_clone + t_soa, 100.0*(t_clone+t_soa)/total);
    println!("  параллельная фаза       {:>8.1} ms  {:>5.1}%", t_par, 100.0*t_par/total);
    println!("  последовательная фаза   {:>8.1} ms  {:>5.1}%", t_ser, 100.0*t_ser/total);
    println!("  ИТОГО                   {:>8.1} ms  -> {:.0} поз/с", total, 1000.0 * BATCH as f64 / total);
    println!("\nспайков на позицию: {}", samples.first().map(|s| s.0.len()).unwrap_or(0));
}
