//! Phase 2: pure self-play reinforcement learning.
//!
//! Actors play complete games against an immutable snapshot of the connectome
//! and accumulate credit; a single learner thread applies the batch and
//! publishes a new snapshot. See [`runner::SelfPlayRunner`] for the split.

pub mod actor;
pub mod ledger;
pub mod runner;
pub mod sampling;
pub mod types;

pub use actor::Actor;
pub use ledger::CreditLedger;
pub use runner::SelfPlayRunner;
pub use types::{
    GameResult, GameSummary, SelfPlayCommand, SelfPlayConfig, SelfPlayTelemetry, Termination,
};
