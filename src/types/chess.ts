export type Color = 'w' | 'b';

export type GameMode = 'coach' | 'play' | 'arena';

export type BoardTheme = 'emerald' | 'wood' | 'slate' | 'cyber';

export type EngineType = 'fly' | 'classic' | 'stockfish';

export interface BoardStateDto {
  fen: string;
  turn: 'w' | 'b';
  in_check: boolean;
  is_game_over: boolean;
  game_result: string | null;
  legal_moves: string[]; // e.g. ["e2e4", "g1f3"]
  halfmove_clock: number;
  fullmove_number: number;
}

export interface CandidateMove {
  uci: string;
  from: string;
  to: string;
  score_cp: number;
  win_prob: number;
  color_tag: 'green' | 'blue' | 'yellow';
  pv_line: string;
  is_best: boolean;
}

export interface CoachAnalysis {
  candidates: CandidateMove[];
  eval_centipawns: number;
  win_probability: number;
  depth: number;
  nodes: number;
  active_spikes: number;
  in_check: boolean;
  is_game_over: boolean;
  game_result: string | null;
}

export interface ArenaTelemetry {
  is_running: boolean;
  speed_level: number; // 1: 1 move/s, 2: 10 moves/s, 3: 50 moves/s, 4: Turbo Max
  arena_mode: 'self_play' | 'classic' | 'stockfish';
  fly_role: 'white' | 'black' | 'random';
  stockfish_elo?: number;
  total_games: number;
  white_wins: number;
  black_wins: number;
  draws: number;
  fly_wins: number;
  stockfish_wins: number;
  current_fen: string;
  last_move_uci: string | null;
  dopamine: number;
  octopamine?: number;
  active_spikes: number;
  generation: number;
  moves_per_sec: number;
  recent_dopamine_history: number[];
  active_kc_indices: number[];
  real_stockfish_available?: boolean;
  auto_distill_enabled?: boolean;
  target_runs_total?: number;
  target_runs_remaining?: number;
  latest_distill_report?: PostMortemDistillReport | null;
  auto_sleep_interval?: number;
  latest_sleep_report?: SleepReport | null;
  fly_search_mode?: FlySearchMode;
  is_nte_infused?: boolean;
  /** Algorithm actually used for the last fly move. Differs from
   *  `fly_search_mode` only when that is `'auto'`. */
  resolved_search_mode?: ResolvedSearchMode;
  snn_cp_clamp?: number;
  opening_book_enabled?: boolean;
  equal_conditions?: boolean;
  gpu_accel_enabled?: boolean;
  speed_budgets?: SpeedBudgets;
}

export interface SpeedBudgets {
  turbo_ms: number;
  turbo_depth: number;
  turbo_sims: number;
  speed_50x_ms: number;
  speed_50x_depth: number;
  speed_50x_sims: number;
  speed_10x_ms: number;
  speed_10x_depth: number;
  speed_10x_sims: number;
  speed_1x_ms: number;
  speed_1x_depth: number;
  speed_1x_sims: number;
}

export type TeacherMode = 'dual_head' | 'alphazero' | 'alphabeta' | 'stockfish';

/** Search engine selectable in the arena. `'auto'` lets the backend pick per
 *  ply: MCTS in <=5-piece endgames (Syzygy is exact), Hybrid under tactical
 *  panic, Alpha-Beta at blitz speed tiers, Hybrid otherwise. */
export type FlySearchMode = 'alphabeta' | 'hybrid' | 'mcts' | 'auto';

/** What the dispatcher resolved to. `'book'` means the move came straight from
 *  the Polyglot opening book and no search ran. */
export type ResolvedSearchMode = 'alphabeta' | 'hybrid' | 'mcts' | 'book';

/** Phase 2: pure self-play reinforcement learning. */
export interface SelfPlayConfig {
  num_workers: number;
  sims_per_move: number;
  time_per_move_ms: number;
  max_plies: number;
  batch_games: number;

  temperature: number;
  temperature_plies: number;
  dirichlet_alpha: number;
  dirichlet_epsilon: number;

  gamma: number;
  use_value_baseline: boolean;
  draw_penalty: number;
  blunder_cp_threshold: number;
  /** Aversive multiplier. Applies ONLY to intra-game blunders — never to the
   *  terminal outcome, which must stay zero-sum. */
  blunder_ppl1_scale: number;
  credit_scale: number;

  adjudicate_material_cp: number;
  adjudicate_material_plies: number;
  adjudicate_quiet_cp: number;
  adjudicate_quiet_plies: number;
}

export type SelfPlayGameResult = 'white_win' | 'black_win' | 'draw';

export type SelfPlayTermination =
  | 'mate'
  | 'stalemate'
  | 'repetition'
  | 'fifty_move'
  | 'ply_limit'
  | 'adjudicated_material'
  | 'adjudicated_quiet'
  | 'aborted';

export interface SelfPlayGameSummary {
  result: SelfPlayGameResult;
  termination: SelfPlayTermination;
  plies: number;
  /** Mean entropy of the root visit distribution, in nats. Collapse toward zero
   *  means the policy has stopped exploring. */
  mean_policy_entropy: number;
  blunder_events: number;
  opening_uci: string;
  final_fen: string;
}

export interface SelfPlayTelemetry {
  is_running: boolean;
  is_paused: boolean;
  games_completed: number;
  games_per_min: number;
  plies_total: number;
  white_wins: number;
  black_wins: number;
  draws: number;
  mean_game_length: number;
  mean_policy_entropy: number;
  blunder_events: number;
  batches_applied: number;
  last_update_norm: number;
  generation: number;
  num_workers: number;
  recent_games: SelfPlayGameSummary[];
  last_error: string | null;
}

/** Which subsystem currently owns the right to mutate the connectome. */
export type TrainingOwner = 'idle' | 'arena' | 'distillation' | 'self_play';

/** Raised when the saved connectome could not be read at startup and was
 *  moved aside instead of being overwritten. */
export interface BrainRecoveryNotice {
  archived_path: string;
  error: string;
  archived_bytes: number;
  /** Unix seconds; format on the client. */
  timestamp_secs: number;
  /** False means the file could not even be archived — nothing was written,
   *  and the original is still in place. */
  archived: boolean;
}

export interface StorageInfo {
  storage_dir: string;
  brain_path: string;
  brain_exists: boolean;
  stats_exists: boolean;
  generation: number;
  games_played: number;
}

export interface StockfishStatus {
  is_available: boolean;
  binary_path: string | null;
}

export interface NteTransferReport {
  success: boolean;
  source_path: string;
  total_runs_found: number;
  deadlocks_integrated: number;
  kenyon_cells_configured: number;
  total_synapses_recalibrated: number;
  spatial_clusters_formed: number;
  message: string;
}

export interface ArenaMoveRecord {
  fen_before: string;
  move_uci: string;
  is_fly_move: boolean;
  fly_eval_before: number;
}

export interface DistilledBlunder {
  move_number: number;
  fen: string;
  played_uci: string;
  stockfish_uci: string;
  played_eval_cp: number;
  stockfish_eval_cp: number;
  eval_loss_cp: number;
  explanation: string;
}

export interface PostMortemDistillReport {
  total_moves_analyzed: number;
  /** Kenyon cells the counterfactual motor corrections actually reached.
   *  A cell owns 1 of 4096 (from,to) pairs, so a correction reaches ~0.9 cells
   *  on average and misses entirely about 42% of the time. */
  motor_cells_reinforced?: number;
  /** Blunders where the punish or the reward half reached no cell at all. */
  motor_corrections_missed?: number;
  blunders_identified: number;
  avg_eval_loss_cp: number;
  blunders: DistilledBlunder[];
  new_generation: number;
  message: string;
}

export interface DistillationProgress {
  is_active: boolean;
  positions_completed: number;
  total_target: number;
  speed_pos_per_sec: number;
  current_loss: number;
  accuracy_pct: number;
  stdp_synapses_recalibrated: number;
  current_generation: number;
  elapsed_sec: number;
  current_dopamine?: number;
  recent_dopamine_history?: number[];
}

export interface SyzygyStatus {
  is_available: boolean;
  path: string | null;
  wdl_files_count: number;
  dtz_files_count: number;
  max_pieces_supported: number;
}

export interface MctsStats {
  simulations_completed: number;
  nodes_expanded: number;
  time_elapsed_ms: number;
  nps: number;
  root_q: number;
  best_move_uci: string;
  depth_reached: number;
  syzygy_hits: number;
}

export interface SleepReport {
  synapses_pruned: number;
  total_synapses_examined: number;
  weights_normalized: number;
  noise_cutoff: number;
  memory_retention_pct: number;
  duration_ms: number;
  message: string;
}

export type NodeKind = 'KenyonCell' | 'Receptor' | 'Mbon' | 'CentralComplex';

export interface GraphNodeDto {
  id: number;
  kind: NodeKind;
  cluster_id: number;
  centrality_score: number;
  betweenness: number;
  is_god_neuron: boolean;
  x: number;
  y: number;
  z: number;
}

export interface GraphEdgeDto {
  source: number;
  target: number;
  weight: number;
  same_cluster: boolean;
}

export interface ClusterSummary {
  id: number;
  kenyon_cells: number;
  receptors: number;
  total_weight: number;
  dominant_band: string;
  band_share: number;
  label: string;
}

export interface ConnectomeGraphSnapshot {
  generation: number;
  node_count: number;
  edge_count: number;
  communities: number;
  nodes: GraphNodeDto[];
  top_edges: GraphEdgeDto[];
  clusters_summary: ClusterSummary[];
}

export interface GodNeuron {
  cell_idx: number;
  influence: number;
  degree: number;
  betweenness: number;
  mbon_weight: number;
  community: number;
}

export interface StorageInfo {
  storage_dir: string;
  brain_path: string;
  brain_exists: boolean;
  stats_exists: boolean;
  generation: number;
  games_played: number;
}
