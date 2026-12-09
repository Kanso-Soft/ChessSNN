//! Where a single forward pass actually spends its time.
//!
//! `bench_forward` reports one number per kernel, which cannot answer whether
//! the dense path still has a win in it: that depends on which phase the time
//! belongs to. This example splits one `EvalKernel::Avx2` pass into the pieces
//! the code is built from:
//!
//! ```text
//! effective_features -> pack_features -> potentials (block sweep)
//!   -> Top-K x 2 hemispheres -> assemble (heat, MBON sum, CX, material)
//! ```
//!
//! Every phase except the block sweep is timed directly and the sweep is what is
//! left over. The Top-K phase is timed twice: once as `ConnectomeSoA::finish`
//! writes it, which reads each cell's threshold through the AoS `KenyonCell`,
//! and once reading the SoA `thresholds` mirror instead. The gap between those
//! two is the number that decides whether the dense path has a cheap win left.
//!
//! ```text
//! CHESSSNN_STORAGE_DIR=/tmp/scratch cargo run --release --example bench_phases
//! ```

use chess_snn_backend_lib::chess::{Board, Color};
use chess_snn_backend_lib::snn::connectome::select_top_k;
use chess_snn_backend_lib::snn::soa::pack_features;
use chess_snn_backend_lib::snn::{
    material_balance, BrainIO, ConnectomeSoA, EvalKernel, EvalScratch, FlyConnectome, KcBlock,
    KenyonCell, RootCtx, NUM_KC_PER_HEMISPHERE, TOTAL_KENYON_CELLS,
};
use std::cmp::Ordering;
use std::time::Instant;

const ITERS: usize = 400;

const FENS: [&str; 4] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
];

fn bench<F: FnMut()>(mut f: F) -> f64 {
    for _ in 0..25 {
        f();
    }
    let start = Instant::now();
    for _ in 0..ITERS {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / ITERS as f64
}

/// The push loop of `select_top_k`, thresholds read through the AoS cell array.
fn build_aos(sel: &mut Vec<(u32, f32)>, pot: &[f32], cells: &[KenyonCell], lo: usize, hi: usize) {
    sel.clear();
    sel.reserve(hi - lo);
    for i in lo..hi {
        sel.push((i as u32, pot[i] - cells[i].threshold));
    }
}

/// The same loop against the SoA mirror: identical values, a fifth of the bytes
/// per cell.
fn build_soa(sel: &mut Vec<(u32, f32)>, pot: &[f32], th: &[f32], lo: usize, hi: usize) {
    sel.clear();
    sel.reserve(hi - lo);
    for i in lo..hi {
        sel.push((i as u32, pot[i] - th[i]));
    }
}

/// The partition step alone, with the comparator `select_top_k` uses.
fn partition(sel: &mut [(u32, f32)], k: usize) {
    if k > 0 && k < sel.len() {
        sel.select_nth_unstable_by(k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
        });
    }
}

/// Emission and canonical ordering, mirroring `select_top_k`.
fn emit(sel: &[(u32, f32)], k: usize, spikes: &mut Vec<u32>, fired: &mut [u64]) {
    let start = spikes.len();
    for i in 0..k.min(sel.len()) {
        let (idx, v) = sel[i];
        if v > 0.0 {
            spikes.push(idx);
            fired[(idx as usize) / 64] |= 1u64 << ((idx as usize) % 64);
        }
    }
    spikes[start..].sort_unstable();
}

fn main() {
    println!(
        "CPU features: avx2={} fma={}",
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("fma")
    );
    println!(
        "size_of::<KenyonCell>() = {} B   size_of::<KcBlock>() = {} B\n",
        std::mem::size_of::<KenyonCell>(),
        std::mem::size_of::<KcBlock>()
    );

    let brain: FlyConnectome = BrainIO::create_default_pretrained_brain_seeded(0x00C0_FFEE_D1CE);
    let soa = ConnectomeSoA::from_connectome(&brain);
    let ctx = RootCtx::markovian();
    let mut sc = EvalScratch::new();
    let th = soa.thresholds().to_vec();

    let mut rows: Vec<Vec<(String, f64)>> = Vec::new();
    let mut heat_table = [[0f32; 64]; 64];

    for fen in FENS.iter() {
        let board = Board::from_fen(fen).expect("fen");
        let mut r: Vec<(String, f64)> = Vec::new();
        let add = |name: &str, us: f64, r: &mut Vec<(String, f64)>| {
            r.push((name.to_string(), us));
        };

        let total = bench(|| {
            std::hint::black_box(soa.evaluate_with(EvalKernel::Avx2, &board, &ctx, &mut sc, &brain, false));
        });
        add("TOTAL full Avx2 pass", total, &mut r);
        let spikes_snapshot: Vec<u32> = sc.spikes.clone();
        let n_spikes = spikes_snapshot.len();

        let feats = bench(|| {
            FlyConnectome::effective_features(&board, Color::White, &ctx, &mut sc.feats_white);
            FlyConnectome::effective_features(&board, Color::Black, &ctx, &mut sc.feats_black);
            std::hint::black_box(sc.feats_white[7]);
        });
        add("effective_features x2", feats, &mut r);

        let pack = bench(|| {
            let w = pack_features(&sc.feats_white);
            let b = pack_features(&sc.feats_black);
            std::hint::black_box(w.word(0) ^ b.word(0));
        });
        add("pack_features x2", pack, &mut r);

        let clear = bench(|| {
            sc.spikes.clear();
            sc.fired.fill(0);
        });
        add("spikes.clear+fired.fill", clear, &mut r);

        // Top-K exactly as `finish` writes it: AoS thresholds.
        let aos_w = bench(|| {
            sc.spikes.clear();
            std::hint::black_box(select_top_k(
                &mut sc.sel, &sc.potential, &brain.kenyon_cells,
                0, NUM_KC_PER_HEMISPHERE, ctx.top_k, &mut sc.spikes, &mut sc.fired,
            ));
        });
        add("Top-K AoS, white", aos_w, &mut r);

        let aos_b = bench(|| {
            sc.spikes.clear();
            std::hint::black_box(select_top_k(
                &mut sc.sel, &sc.potential, &brain.kenyon_cells,
                NUM_KC_PER_HEMISPHERE, TOTAL_KENYON_CELLS, ctx.top_k, &mut sc.spikes, &mut sc.fired,
            ));
        });
        add("Top-K AoS, black", aos_b, &mut r);

        // The same two scans against the SoA mirror.
        let soa_w = bench(|| {
            sc.spikes.clear();
            build_soa(&mut sc.sel, &sc.potential, &th, 0, NUM_KC_PER_HEMISPHERE);
            partition(&mut sc.sel, ctx.top_k);
            emit(&sc.sel, ctx.top_k, &mut sc.spikes, &mut sc.fired);
            std::hint::black_box(sc.spikes.len());
        });
        add("Top-K SoA, white", soa_w, &mut r);

        let soa_b = bench(|| {
            sc.spikes.clear();
            build_soa(&mut sc.sel, &sc.potential, &th, NUM_KC_PER_HEMISPHERE, TOTAL_KENYON_CELLS);
            partition(&mut sc.sel, ctx.top_k);
            emit(&sc.sel, ctx.top_k, &mut sc.spikes, &mut sc.fired);
            std::hint::black_box(sc.spikes.len());
        });
        add("Top-K SoA, black", soa_b, &mut r);

        // Inside one AoS scan: gather alone, then gather+partition.
        let gather_aos = bench(|| {
            build_aos(&mut sc.sel, &sc.potential, &brain.kenyon_cells, 0, NUM_KC_PER_HEMISPHERE);
            std::hint::black_box(sc.sel[3].1);
        });
        add("  gather AoS (white)", gather_aos, &mut r);

        let gather_soa = bench(|| {
            build_soa(&mut sc.sel, &sc.potential, &th, 0, NUM_KC_PER_HEMISPHERE);
            std::hint::black_box(sc.sel[3].1);
        });
        add("  gather SoA (white)", gather_soa, &mut r);

        let gq_aos = bench(|| {
            build_aos(&mut sc.sel, &sc.potential, &brain.kenyon_cells, 0, NUM_KC_PER_HEMISPHERE);
            partition(&mut sc.sel, ctx.top_k);
            std::hint::black_box(sc.sel[3].1);
        });
        add("  gather+part AoS", gq_aos, &mut r);

        let gq_soa = bench(|| {
            build_soa(&mut sc.sel, &sc.potential, &th, 0, NUM_KC_PER_HEMISPHERE);
            partition(&mut sc.sel, ctx.top_k);
            std::hint::black_box(sc.sel[3].1);
        });
        add("  gather+part SoA", gq_soa, &mut r);

        // assemble, piece by piece, over a real spike list.
        let heat = bench(|| {
            for row in heat_table.iter_mut() {
                row.fill(0.0);
            }
            for &idx in &spikes_snapshot {
                let cell = &brain.kenyon_cells[idx as usize];
                if cell.motor_weight.abs() > 0.001 {
                    heat_table[(cell.motor_source as usize) & 63][(cell.motor_target as usize) & 63] +=
                        cell.motor_weight;
                }
            }
            std::hint::black_box(heat_table[0][0]);
        });
        add("assemble motor heat", heat, &mut r);

        let mbon = bench(|| {
            let mut raw = brain.eval_mbon.bias;
            for &idx in &spikes_snapshot {
                raw += brain.eval_mbon.weights[idx as usize];
            }
            std::hint::black_box(raw);
        });
        add("assemble MBON sum", mbon, &mut r);

        let cx = bench(|| {
            std::hint::black_box(brain.central_complex.evaluate(&board, Color::White));
        });
        add("assemble CX evaluate", cx, &mut r);

        let mat = bench(|| {
            std::hint::black_box(material_balance(&board));
        });
        add("assemble material", mat, &mut r);

        // Everything the four timers above do not cover is the block sweep.
        let accounted = feats + pack + clear + aos_w + aos_b + heat + mbon + cx + mat;
        add("DERIVED block sweep", total - accounted, &mut r);
        add("DERIVED partition", gq_aos - gather_aos, &mut r);
        add("DERIVED emit+sort", aos_w - gq_aos, &mut r);
        add("spikes this position", n_spikes as f64, &mut r);

        rows.push(r);
    }

    let n = rows.len();
    println!(
        "{:<24} {:>8} {:>8} {:>8} {:>8} {:>9}",
        "phase (us)", "pos1", "pos2", "pos3", "pos4", "mean"
    );
    for i in 0..rows[0].len() {
        let label = rows[0][i].0.clone();
        let mut line = String::new();
        let mut mean = 0.0;
        for row in rows.iter() {
            line.push_str(&format!("{:>9.1}", row[i].1));
            mean += row[i].1 / n as f64;
        }
        println!("{:<24} {} {:>9.1}", label, line, mean);
    }

    let mean_of = |name: &str| -> f64 {
        let idx = rows[0].iter().position(|(l, _)| l == name).expect("label");
        rows.iter().map(|r| r[idx].1).sum::<f64>() / n as f64
    };

    let total = mean_of("TOTAL full Avx2 pass");
    let aos_tail = mean_of("Top-K AoS, white") + mean_of("Top-K AoS, black");
    let soa_tail = mean_of("Top-K SoA, white") + mean_of("Top-K SoA, black");

    println!("\nVerdict:");
    println!("  full Avx2 pass                    {:>8.1} us", total);
    println!("  dense Top-K tail, as written      {:>8.1} us  ({:.0}% of the pass)",
        aos_tail, 100.0 * aos_tail / total);
    println!("  the same tail on the SoA mirror   {:>8.1} us", soa_tail);
    println!("  AoS gather penalty, one hemisphere {:>7.1} us",
        mean_of("  gather AoS (white)") - mean_of("  gather SoA (white)"));
    println!("  => projected pass cost if the dense tail read thresholds(): {:>8.1} us  (-{:.1}%)",
        total - (aos_tail - soa_tail), 100.0 * (aos_tail - soa_tail) / total);
}
