# Third-Party Notices

ChessSNN's own source code is licensed under the MIT License ([`LICENSE`](./LICENSE)).

## Stockfish
- **Optional external engine**: install Stockfish separately and set `CHESSSNN_STOCKFISH_PATH`. This repository contains no Stockfish binary.
- **License**: GNU General Public License v3.0 (GPL-3.0)
- **Full License Text**: [`THIRD_PARTY_LICENSES/GPL-3.0-Stockfish.txt`](./THIRD_PARTY_LICENSES/GPL-3.0-Stockfish.txt)
- **Upstream Source Code**: https://github.com/official-stockfish/Stockfish
- **Notes**: ChessSNN invokes Stockfish as a separate out-of-process UCI executable (`RealStockfishUci` / `StockfishSession`). You can point to any compatible UCI Stockfish binary via `CHESSSNN_STOCKFISH_PATH` or replace `stockfish.exe` next to the application executable.

## Rust & Frontend Dependencies
- Open-source crates and npm packages (`Tauri v2`, `React`, `Three.js`, `wgpu`, `rayon`, `tokio`, `serde`, `Lucide`) remain under their own respective licenses listed in `src-tauri/Cargo.lock` and `package-lock.json`.
