fn main() {
    println!("cargo:rerun-if-changed=tauri.conf.json");
    println!("cargo:rerun-if-changed=bin/stockfish.exe");
    println!("cargo:rerun-if-changed=icons/icon.ico");
    println!("cargo:rerun-if-changed=../trained_brains/fly_brain_1m_80pct.snn");
    tauri_build::build()
}
