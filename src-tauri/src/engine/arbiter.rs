use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

/// Which subsystem currently holds the right to mutate the connectome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingOwner {
    Idle,
    Arena,
    Distillation,
    SelfPlay,
}

impl TrainingOwner {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => crate::i18n::tr("idle", "свободно", "вільно"),
            Self::Arena => crate::i18n::tr("Arena", "Арена", "Арена"),
            Self::Distillation => crate::i18n::tr("Distillation", "Дистилляция", "Дистиляція"),
            Self::SelfPlay => "Self-Play",
        }
    }
}

/// Single-writer arbiter for `FlyConnectome`.
///
/// Twenty-two call sites take `connectome.lock()`, and three independent
/// subsystems mutate the weights: the arena game loop, the massive distillation
/// trainer and (from Phase 2) the self-play worker. A `Mutex` serialises each
/// individual write but does nothing to stop two trainers from interleaving
/// their updates across a whole session — the result is a set of weights that
/// no single learning rule produced and that cannot be diagnosed after the
/// fact, because nothing in the data records which update came from where.
///
/// This is the same class of defect as running auto-sleep during distillation,
/// which was fixed in Phase 1 with a dedicated flag. The arbiter generalises
/// that fix: a training session must claim exclusive ownership up front and
/// hold it until it stops.
///
/// Ownership is *session*-scoped, not operation-scoped. Nested work performed by
/// the owner (e.g. post-mortem distillation running inside the arena loop) must
/// **not** try to acquire again — it is already covered by the owner's claim.
pub struct TrainingArbiter {
    owner: Mutex<TrainingOwner>,
}

impl Default for TrainingArbiter {
    fn default() -> Self {
        Self::new()
    }
}

impl TrainingArbiter {
    pub fn new() -> Self {
        Self {
            owner: Mutex::new(TrainingOwner::Idle),
        }
    }

    /// Current owner. `Idle` when no training session is running.
    pub fn current(&self) -> TrainingOwner {
        self.owner.lock().map(|g| *g).unwrap_or(TrainingOwner::Idle)
    }

    /// Claim exclusive write access.
    ///
    /// Returns `Err(current_owner)` if somebody else already holds it, so the
    /// caller can tell the user exactly which subsystem is busy. Re-acquiring
    /// for the same owner is an error too: it would mean two sessions of the
    /// same kind are running, and the second one releasing would strand the
    /// first without a claim.
    pub fn try_acquire(self: &Arc<Self>, who: TrainingOwner) -> Result<TrainingGuard, TrainingOwner> {
        if who == TrainingOwner::Idle {
            return Err(TrainingOwner::Idle);
        }
        let mut guard = match self.owner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if *guard != TrainingOwner::Idle {
            return Err(*guard);
        }
        *guard = who;
        Ok(TrainingGuard {
            arbiter: Arc::clone(self),
            owner: who,
        })
    }

    /// Release a claim held by `who`. A no-op if somebody else owns it, so a
    /// late release from a dying thread cannot steal the claim from whoever
    /// acquired it afterwards.
    pub fn release(&self, who: TrainingOwner) {
        if let Ok(mut guard) = self.owner.lock() {
            if *guard == who {
                *guard = TrainingOwner::Idle;
            }
        }
    }
}

/// RAII claim on the connectome. Released on drop, so a training thread that
/// returns early — including on an error path — cannot leave the arbiter stuck.
pub struct TrainingGuard {
    arbiter: Arc<TrainingArbiter>,
    owner: TrainingOwner,
}

impl std::fmt::Debug for TrainingGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrainingGuard").field("owner", &self.owner).finish()
    }
}

impl TrainingGuard {
    pub fn owner(&self) -> TrainingOwner {
        self.owner
    }
}

impl Drop for TrainingGuard {
    fn drop(&mut self) {
        self.arbiter.release(self.owner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_ownership() {
        let a = Arc::new(TrainingArbiter::new());
        assert_eq!(a.current(), TrainingOwner::Idle);

        let g = a.try_acquire(TrainingOwner::Arena).expect("first claim must succeed");
        assert_eq!(a.current(), TrainingOwner::Arena);

        assert_eq!(
            a.try_acquire(TrainingOwner::Distillation).unwrap_err(),
            TrainingOwner::Arena,
            "the refusal must name the blocking owner"
        );
        assert_eq!(
            a.try_acquire(TrainingOwner::Arena).unwrap_err(),
            TrainingOwner::Arena,
            "a second session of the same kind must also be refused"
        );

        drop(g);
        assert_eq!(a.current(), TrainingOwner::Idle);
        assert!(a.try_acquire(TrainingOwner::Distillation).is_ok());
    }

    #[test]
    fn stale_release_cannot_steal_a_claim() {
        let a = Arc::new(TrainingArbiter::new());
        let g = a.try_acquire(TrainingOwner::Arena).unwrap();
        drop(g);

        let _d = a.try_acquire(TrainingOwner::Distillation).unwrap();
        // A late release from the arena thread must not clear Distillation.
        a.release(TrainingOwner::Arena);
        assert_eq!(a.current(), TrainingOwner::Distillation);
    }

    #[test]
    fn idle_cannot_be_acquired() {
        let a = Arc::new(TrainingArbiter::new());
        assert!(a.try_acquire(TrainingOwner::Idle).is_err());
        assert_eq!(a.current(), TrainingOwner::Idle);
    }
}
