use chess_snn_backend_lib::chess::Board;
use chess_snn_backend_lib::snn::{BrainIO, ConnectomeSoA, EvalKernel, EvalScratch, RootCtx, TOTAL_KENYON_CELLS};
use std::time::Instant;

fn t(soa:&ConnectomeSoA,k:EvalKernel,b:&Board,ctx:&RootCtx,sc:&mut EvalScratch,br:&chess_snn_backend_lib::snn::FlyConnectome)->f64{
    for _ in 0..20 { std::hint::black_box(soa.evaluate_with(k,b,ctx,sc,br,true)); }
    let s=Instant::now();
    for _ in 0..200 { std::hint::black_box(soa.evaluate_with(k,b,ctx,sc,br,true)); }
    s.elapsed().as_nanos() as f64/200.0/1000.0
}

fn main(){
    let brain=BrainIO::create_default_pretrained_brain_seeded(0x00C0_FFEE_D1CE);
    let soa=ConnectomeSoA::from_connectome(&brain);
    let mut sc=EvalScratch::new();
    let fens=[
        ("start","rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("opening","r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        ("kiwipete","r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
        ("rook endg","8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
        ("KPk","8/8/4k3/8/8/4K3/4P3/8 w - - 0 1"),
    ];
    println!("{:<11} {:>8} {:>9} {:>9} {:>9} {:>9} {:>8}","position","touched","AoS us","AVX2 us","sparse us","auto us","picked");
    for (name,f) in fens{
        let b=Board::from_fen(f).unwrap();
        let ctx=RootCtx::for_position(&b);
        soa.evaluate_with(EvalKernel::Sparse,&b,&ctx,&mut sc,&brain,true);
        let touched=sc.sparse_touched.len();
        let aos={for _ in 0..20{std::hint::black_box(brain.evaluate(&b,&ctx,&mut sc));}
                 let s=Instant::now();for _ in 0..200{std::hint::black_box(brain.evaluate(&b,&ctx,&mut sc));}
                 s.elapsed().as_nanos() as f64/200.0/1000.0};
        let avx=t(&soa,EvalKernel::Avx2,&b,&ctx,&mut sc,&brain);
        let spa=t(&soa,EvalKernel::Sparse,&b,&ctx,&mut sc,&brain);
        let aut=t(&soa,EvalKernel::Auto,&b,&ctx,&mut sc,&brain);
        println!("{:<11} {:>7.1}% {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>8}",
            name, 100.0*touched as f64/TOTAL_KENYON_CELLS as f64, aos, avx, spa, aut,
            if (aut-spa).abs() < (aut-avx).abs() {"sparse"} else {"avx2"});
    }
}
