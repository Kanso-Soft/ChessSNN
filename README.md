# ChessSNN

ChessSNN is a chess engine experiment inspired by the fruit fly mushroom body. Play through a position and inspect network activity alongside the board. The app includes a trained snapshot and can evaluate positions using wgpu or AVX2.

Download [ChessSNN for Windows](https://github.com/Kanso-Soft/ChessSNN/releases/latest).

![ChessSNN showing a starting position and the Interactive Coach panel](docs/screenshots/overview.png)

*English frontend preview.*

## Run on Windows

With Rust, MSVC Build Tools, Node.js, and WebView2 installed:

```powershell
npm ci
npm run tauri dev
npm run tauri build
```

The built-in engine is available without external programs. Install Stockfish from [its official download page](https://stockfishchess.org/download/) for UCI analysis and training modes. Point `CHESSSNN_STOCKFISH_PATH` at the executable or put it on `PATH`.

```powershell
cargo test --manifest-path src-tauri/Cargo.toml --locked --lib
```

See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
