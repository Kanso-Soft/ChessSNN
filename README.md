# ChessSNN

ChessSNN is a chess engine experiment. Its evaluation uses a spiking network modeled on the fruit fly mushroom body. The Windows app puts the engine, a chessboard and the network's activity in the same view.

[Download ChessSNN for Windows](https://github.com/Kanso-Soft/ChessSNN/releases/latest).

## Explore a position

Paste a FEN into the coach, inspect the candidate moves, then play one directly from the list to see how the evaluation changes. The built-in engine comes with a trained snapshot, so you can try the coach or play a game as soon as the app starts. If you install Stockfish, you can select it in the coach and compare what each engine proposes from the same position.

![ChessSNN showing a starting position and the Interactive Coach panel](docs/screenshots/overview.png)

## Run an experiment

Arena can play games against itself or Stockfish. You can set a run length, change search settings and watch results accumulate while the games run. There are CPU and wgpu paths for evaluating the network. The board, coach and arena give you three ways to work with the same engine and inspect how it behaves.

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
