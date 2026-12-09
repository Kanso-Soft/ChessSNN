# ChessSNN

An experimental chess engine with a spiking neural network inspired by the fruit fly mushroom body. The Rust backend evaluates positions with wgpu or AVX2, and the Tauri interface shows games, position analysis, and network activity. A trained snapshot is included.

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
