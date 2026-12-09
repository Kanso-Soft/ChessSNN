pub mod arbiter;
pub mod arena;
pub mod classical_bot;
pub mod coach;
pub mod distillation;
pub mod mcts;
pub mod real_stockfish;
pub mod search;
pub mod selfplay;
pub mod syzygy;
pub mod tt;

pub use arbiter::{TrainingArbiter, TrainingGuard, TrainingOwner};
pub use arena::{ArenaMoveRecord, ArenaRunner, ArenaTelemetry, DistilledBlunder, PostMortemDistillReport, SpeedBudgets};
pub use classical_bot::{ClassicalBot, StockfishBot};
pub use coach::{CandidateMove, CoachAnalysis, CoachEngine};
pub use distillation::{DistillationProgress, DistillationTrainer};
pub use mcts::{MctsEngine, MctsStats};
pub use real_stockfish::RealStockfishUci;
pub use search::SearchEngine;
pub use selfplay::{
    GameResult, GameSummary, SelfPlayConfig, SelfPlayRunner, SelfPlayTelemetry, Termination,
};
pub use syzygy::{SyzygyEngine, SyzygyStatus, TablebaseOutcome};
pub use tt::{FlatTranspositionTable, TTEntry, TTFlag};

