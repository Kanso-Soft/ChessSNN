use super::connectome::FlyConnectome;
use super::credit::{EligibilityTraces, TRACE_POST_REWARD_DECAY};
use super::types::*;
use crate::chess::Color;

pub const BASE_LEARNING_RATE: f32 = 0.005;
pub const MIN_LEARNING_RATE: f32 = 0.0008;
pub const WEIGHT_MIN: f32 = -2.0;
pub const WEIGHT_MAX: f32 = 2.0;

/// Number of distinct `(motor_source, motor_target)` pairs a Kenyon cell can be
/// assigned, i.e. `64 * 64`. Used to normalise [`StdpPlasticityEngine::reinforce_move`]
/// against the spike count.
pub const MOTOR_PAIR_SPACE: u32 = 64 * 64;

/// Gain on the motor step, relative to the claw learning rate.
pub const MOTOR_REINFORCE_GAIN: f32 = 1.5;

/// Re-exported for call sites that still refer to it by the old path.
pub use super::credit::TRACE_DECAY;

pub struct StdpPlasticityEngine;

impl StdpPlasticityEngine {
    /// Adaptive learning rate with Cosine Annealing & Warm Restarts (every 100 generations).
    /// Prevents permanent learning freezing while ensuring periodic memory crystallization.
    #[inline]
    pub fn effective_learning_rate(generation: u64) -> f32 {
        let gen = generation.max(1);
        let cycle_length = 100.0f32;
        let cycle_pos = ((gen - 1) as f32 % cycle_length) / cycle_length; // 0.0..1.0
        let eta_min = 0.0010f32;
        let eta_max = BASE_LEARNING_RATE; // 0.005
        let cosine = (std::f32::consts::PI * cycle_pos).cos();
        eta_min + 0.5 * (eta_max - eta_min) * (1.0 + cosine)
    }

    /// Tag the synapses that took part in one decision by `side`.
    ///
    /// Replaces the old `update_traces(connectome, spikes)`. Two changes:
    ///
    /// * traces are split by colour, because in self-play one connectome plays
    ///   both sides and a shared trace would credit winner and loser alike;
    /// * only claws whose receptor was active are tagged, instead of all eight
    ///   claws of a firing cell. The old rule made every claw of a cell carry an
    ///   identical trace, hence an identical weight delta, which froze the
    ///   differences between a cell's claw weights at their random
    ///   initialisation and reduced the KC layer's effective capacity 8-fold.
    #[inline]
    pub fn update_traces(
        traces: &mut EligibilityTraces,
        side: Color,
        active_kc_indices: &[u32],
        claw_mask: &[u8],
    ) {
        traces.tag(side, active_kc_indices, claw_mask);
    }

    /// BCM homeostatic sliding threshold.
    ///
    /// `theta_i <- theta_i + eta_theta * (y_bar_i - rho_target)`, where
    /// `y_bar_i` is an exponentially weighted firing rate and
    /// `rho_target = K/N = 0.0547`.
    ///
    /// This is the defence against **rank collapse**. Because `delta_w` does not
    /// depend on `w`, there is no exponential blow-up — but the Top-K selection
    /// forms a positive feedback loop (`w up -> V up -> wins Top-K -> fires ->
    /// trace up -> w up`) that drives a subpopulation to the clamp in a few
    /// dozen reward events. Once saturated those cells win Top-K regardless of
    /// the board and the KC layer stops being selective. A cell that fires too
    /// often now raises its own threshold and steps aside.
    ///
    /// # Complexity
    ///
    /// `O(K)` per ply, not `O(N)`: only spiking cells are touched, and their
    /// rate estimate is lazily decayed across the plies they stayed silent using
    /// `bcm_last_ply`. The symmetric downward push for permanently silent cells
    /// (which would need an `O(N)` sweep) is folded into
    /// [`FlyConnectome::sleep_consolidation`], which is already `O(N)` and runs
    /// every N games.
    pub fn apply_bcm_homeostasis(connectome: &mut FlyConnectome, active_kc_indices: &[u32]) {
        connectome.bcm_ply = connectome.bcm_ply.wrapping_add(1);
        let now = connectome.bcm_ply;

        for &idx in active_kc_indices {
            let cell = &mut connectome.kenyon_cells[idx as usize];

            // Lazily apply the decay for every ply this cell stayed silent.
            let elapsed = now.saturating_sub(cell.bcm_last_ply).min(512);
            if elapsed > 0 {
                cell.fire_rate *= BCM_RATE_DECAY.powi(elapsed as i32);
            }
            // This ply it fired: y_i = 1.
            cell.fire_rate += 1.0 - BCM_RATE_DECAY;
            cell.bcm_last_ply = now;

            let delta = BCM_THETA_LR * (cell.fire_rate - BCM_TARGET_RATE);
            cell.threshold = (cell.threshold + delta).clamp(THRESHOLD_MIN, THRESHOLD_MAX);
        }
    }

    /// Dual-Cluster Dopaminergic Plasticity (Janelia FlyWire DAN architecture):
    /// - PAM Cluster (Appetitive LTP): Reward for positional gains / material wins
    /// - PPL1 Cluster (Aversive LTD): Neuroshock punishment for blunders / tactical loss
    ///   with biological 1.6x asymmetry factor:
    ///   Net Reward = PAM - 1.6 * PPL1
    ///
    /// `side` selects which colour's eligibility track is cashed in. Only that
    /// track is consumed; the opponent's credit is untouched.
    pub fn apply_dual_dopamine(
        connectome: &mut FlyConnectome,
        traces: &mut EligibilityTraces,
        side: Color,
        pam: f32,
        ppl1: f32,
        active_kc_indices: &[u32],
    ) {
        let clean_pam = if pam.is_finite() && pam > 0.0 { pam } else { 0.0 };
        let clean_ppl1 = if ppl1.is_finite() && ppl1 > 0.0 { ppl1 } else { 0.0 };

        connectome.pam_dopamine = clean_pam;
        connectome.ppl1_dopamine = clean_ppl1;

        // Asymmetric reward integration: aversive conditioning is 1.6x more potent than reward
        let net_reward = clean_pam - 1.6 * clean_ppl1;
        connectome.dopamine = net_reward;

        let lr = Self::effective_learning_rate(connectome.generation);

        // 1. Kenyon Cell claw synapses, weighted by this colour's eligibility.
        {
            let track = traces.side_mut(side);
            let mut c = 0usize;
            for cell in connectome.kenyon_cells.iter_mut() {
                for claw in cell.claws.iter_mut() {
                    let e = track[c];
                    if e != 0.0 {
                        let delta = lr * net_reward * e;
                        claw.weight = (claw.weight + delta).clamp(WEIGHT_MIN, WEIGHT_MAX);
                        track[c] = e * TRACE_POST_REWARD_DECAY;
                    }
                    c += 1;
                }
            }
        }

        // 2. MBON output synapses, strictly over the spike list, O(K)
        let active_k = active_kc_indices.len().max(1) as f32;
        let color_sign = match side {
            Color::White => 1.0,
            Color::Black => -1.0,
        };
        for &idx in active_kc_indices {
            let i = idx as usize;

            // Normalized by ensemble size K so the collective MBON readout shift is bounded by lr * net_reward.
            // Signed by color_sign so positive reward for Black lowers White evaluation (and vice-versa).
            let delta = (lr * net_reward * color_sign) / active_k;
            let decayed = connectome.eval_mbon.weights[i] * 0.9995;
            connectome.eval_mbon.weights[i] = (decayed + delta).clamp(WEIGHT_MIN, WEIGHT_MAX);
        }

        connectome.bump_weights();
    }

    /// Apply Dopamine reward (3rd factor) routing to PAM (LTP) or PPL1 (aversive LTD)
    pub fn apply_dopamine_reward(
        connectome: &mut FlyConnectome,
        traces: &mut EligibilityTraces,
        side: Color,
        reward: f32,
        active_kc_indices: &[u32],
    ) {
        if !reward.is_finite() {
            return;
        }
        if reward >= 0.0 {
            Self::apply_dual_dopamine(connectome, traces, side, reward, 0.0, active_kc_indices);
        } else {
            Self::apply_dual_dopamine(connectome, traces, side, 0.0, -reward, active_kc_indices);
        }
    }

    /// Apply symmetric zero-sum reward (no 1.6x aversive PPL1 multiplier).
    /// Used for terminal outcomes in self-play where one side's win is mathematically
    /// balanced with the other side's loss, preventing systematic negative weight drift.
    pub fn apply_symmetric_reward(
        connectome: &mut FlyConnectome,
        traces: &mut EligibilityTraces,
        side: Color,
        reward: f32,
        active_kc_indices: &[u32],
    ) {
        if !reward.is_finite() {
            return;
        }
        connectome.pam_dopamine = if reward > 0.0 { reward } else { 0.0 };
        connectome.ppl1_dopamine = if reward < 0.0 { -reward } else { 0.0 };
        connectome.dopamine = reward;

        let net_reward = reward; // Strict 1.0 : 1.0 zero-sum without 1.6x multiplier
        let lr = Self::effective_learning_rate(connectome.generation);

        // 1. Kenyon Cell claw synapses, weighted by this colour's eligibility.
        {
            let track = traces.side_mut(side);
            let mut c = 0usize;
            for cell in connectome.kenyon_cells.iter_mut() {
                for claw in cell.claws.iter_mut() {
                    let e = track[c];
                    if e != 0.0 {
                        let delta = lr * net_reward * e;
                        claw.weight = (claw.weight + delta).clamp(WEIGHT_MIN, WEIGHT_MAX);
                        track[c] = e * TRACE_POST_REWARD_DECAY;
                    }
                    c += 1;
                }
            }
        }

        // 2. MBON output synapses, strictly over the spike list, O(K)
        let active_k = active_kc_indices.len().max(1) as f32;
        let color_sign = match side {
            Color::White => 1.0,
            Color::Black => -1.0,
        };
        for &idx in active_kc_indices {
            let i = idx as usize;
            let delta = (lr * net_reward * color_sign) / active_k;
            let decayed = connectome.eval_mbon.weights[i] * 0.9995;
            connectome.eval_mbon.weights[i] = (decayed + delta).clamp(WEIGHT_MIN, WEIGHT_MAX);
        }

        connectome.bump_weights();
    }

    /// Fast-path distillation plasticity: in distillation, positions are independent,
    /// so only active claws of spiking Kenyon cells have non-zero eligibility.
    /// Operates in strict O(K) time without scanning all 65,536 cells.
    pub fn apply_distillation_dopamine(
        connectome: &mut FlyConnectome,
        reward: f32,
        active_kc_indices: &[u32],
        active_claw_masks: &[u8],
    ) {
        if !reward.is_finite() {
            return;
        }
        let (clean_pam, clean_ppl1) = if reward >= 0.0 {
            (reward, 0.0)
        } else {
            (0.0, -reward)
        };
        connectome.pam_dopamine = clean_pam;
        connectome.ppl1_dopamine = clean_ppl1;

        let net_reward = clean_pam - 1.6 * clean_ppl1;
        connectome.dopamine = net_reward;

        let lr = Self::effective_learning_rate(connectome.generation);

        // 1. Kenyon Cell claw synapses: only the active claws of spiking cells!
        for (i, &idx) in active_kc_indices.iter().enumerate() {
            let mask = active_claw_masks[i];
            if mask == 0 {
                continue;
            }
            let cell = &mut connectome.kenyon_cells[idx as usize];
            for c in 0..CLAWS_PER_KC {
                if (mask >> c) & 1 == 1 {
                    let w = cell.claws[c].weight;
                    // Soft Oja regularization: prevents monotonic runaway to clamp boundary
                    let oja_drag = if w.abs() > 0.8 {
                        0.002 * w * w.abs()
                    } else {
                        w * 0.0002
                    };
                    let delta = lr * net_reward;
                    cell.claws[c].weight = (w + delta - oja_drag).clamp(WEIGHT_MIN, WEIGHT_MAX);
                }
            }
        }

        connectome.bump_weights();
    }

    /// Targeted motor reinforcement for a played move, restricted to the cells
    /// that actually spiked on the position the move was chosen in.
    /// Targeted motor reinforcement for a played move, restricted to the cells
    /// that actually spiked on the position the move was chosen in.
    ///
    /// Returns how many cells were actually touched. **Callers should not assume
    /// this is non-zero.** `motor_source` and `motor_target` are drawn
    /// independently and uniformly over 64 squares each, so only about
    /// `TOTAL_KENYON_CELLS / 4096 = 16` cells own any given `(from, to)` pair,
    /// and only the spiking ones are eligible:
    ///
    /// ```text
    /// E[hits] = K / 4096          = 3584 / 4096 = 0.875
    /// P(hits = 0) = (1 - 1/4096)^K = e^-0.875   = 0.417
    /// ```
    ///
    /// So roughly **42% of calls reinforce nothing at all**, and a paired
    /// punish/reward post-mortem lands both halves only `(1 - 0.417)^2 = 34%`
    /// of the time. That is structural in how the motor slots are assigned, not
    /// something this function can fix; the returned count exists so the misses
    /// are measurable instead of silent.
    ///
    /// # Density normalisation
    ///
    /// The per-cell step is scaled by `MOTOR_PAIR_SPACE / K` so that the
    /// *expected* change in `heat.moves[from][to]` is `lr * reward * gain`
    /// regardless of how many cells spiked. Without it the effective motor
    /// learning rate rode on `K`, which `RootCtx::top_k_for` varies with
    /// octopamine — the fly learned motor preferences faster whenever it was
    /// alarmed, for no reason connected to the move being reinforced.
    pub fn reinforce_move(
        connectome: &mut FlyConnectome,
        active_kc_indices: &[u32],
        from: u8,
        to: u8,
        reward: f32,
    ) -> u32 {
        if !reward.is_finite() || reward.abs() < 0.001 || active_kc_indices.is_empty() {
            return 0;
        }
        let lr = Self::effective_learning_rate(connectome.generation);
        let density = MOTOR_PAIR_SPACE as f32 / active_kc_indices.len() as f32;
        let delta = lr * reward * MOTOR_REINFORCE_GAIN * density;

        let mut hits = 0u32;
        for &idx in active_kc_indices {
            let cell = &mut connectome.kenyon_cells[idx as usize];
            if cell.motor_source == from && cell.motor_target == to {
                cell.motor_weight = (cell.motor_weight + delta).clamp(WEIGHT_MIN, WEIGHT_MAX);
                hits += 1;
            }
        }

        // Nothing moved, so nothing downstream needs rebuilding. `bump_weights`
        // invalidates the cached AoSoA mirror and the seven-member swarm; firing
        // it on the ~42% of calls that match no cell threw both away for free.
        if hits > 0 {
            connectome.bump_weights();
        }
        hits
    }

    /// Reinforce an existing motor projection matching `(from, to)`, or recruit
    /// an uncommitted spiking Kenyon cell if no existing cell owns this move.
    ///
    /// This closes the structural 42% miss rate in post-mortem counterfactual
    /// corrections: when Stockfish identifies a blunder and tells the fly the
    /// winning move, the fly now *always* recruits an active Kenyon cell to code
    /// for that move instead of letting the correction evaporate.
    pub fn reinforce_or_recruit_move(
        connectome: &mut FlyConnectome,
        active_kc_indices: &[u32],
        from: u8,
        to: u8,
        reward: f32,
    ) -> u32 {
        let hits = Self::reinforce_move(connectome, active_kc_indices, from, to, reward);
        if hits > 0 || active_kc_indices.is_empty() || !reward.is_finite() || reward.abs() < 0.001 {
            return hits;
        }

        // Active recruitment (synaptogenesis): find the spiking cell with the weakest
        // existing motor commitment and rewire it to the target move.
        let mut best_idx = None;
        let mut min_weight = f32::INFINITY;
        for &idx in active_kc_indices {
            let w = connectome.kenyon_cells[idx as usize].motor_weight.abs();
            if w < min_weight {
                min_weight = w;
                best_idx = Some(idx as usize);
                if w < 0.01 {
                    break;
                }
            }
        }

        if let Some(target_idx) = best_idx {
            let cell = &mut connectome.kenyon_cells[target_idx];
            cell.motor_source = from;
            cell.motor_target = to;
            let lr = Self::effective_learning_rate(connectome.generation);
            let density = MOTOR_PAIR_SPACE as f32 / active_kc_indices.len() as f32;
            let delta = lr * reward * MOTOR_REINFORCE_GAIN * density;
            cell.motor_weight = delta.clamp(WEIGHT_MIN, WEIGHT_MAX);
            connectome.bump_weights();
            return 1;
        }

        0
    }

    /// Reset traces and neuromodulators at the start of a new game.
    pub fn reset_traces(connectome: &mut FlyConnectome, traces: &mut EligibilityTraces) {
        traces.reset();
        connectome.dopamine = 0.0;
        connectome.pam_dopamine = 0.0;
        connectome.ppl1_dopamine = 0.0;
    }
}
