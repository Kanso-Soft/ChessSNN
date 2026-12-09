use chess_snn_backend_lib::engine::arbiter::{TrainingArbiter, TrainingOwner};
use chess_snn_backend_lib::engine::distillation::DistillationTrainer;
use chess_snn_backend_lib::persistence::load_persistent_brain;
use chess_snn_backend_lib::snn::FlyConnectome;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn main() {
    let brain = load_persistent_brain().unwrap_or_else(FlyConnectome::new_random);
    let connectome = Arc::new(Mutex::new(brain));
    let arbiter = Arc::new(TrainingArbiter::new());
    let trainer = DistillationTrainer::new();

    println!("=== distill smoke test: 20k positions ===");
    let t0 = Instant::now();
    trainer.start_massive_distillation(
        connectome.clone(), None, arbiter.clone(), 20_000,
    ).expect("start");

    while trainer.get_progress().is_active {
        std::thread::sleep(std::time::Duration::from_millis(2000));
        let p = trainer.get_progress();
        println!("  pos {} | gen {} | acc {:.2}% | loss {:.4} | {:.0} pos/s",
            p.positions_completed, p.current_generation,
            p.accuracy_pct, p.current_loss,
            if p.elapsed_sec > 0.0 { p.positions_completed as f32 / p.elapsed_sec } else { 0.0 });
    }
    let p = trainer.get_progress();
    println!("\n=== DONE in {:.0}s ===", t0.elapsed().as_secs_f32());
    println!("final: pos {} | gen {} | acc {:.2}% | loss {:.4}",
        p.positions_completed, p.current_generation, p.accuracy_pct, p.current_loss);
}