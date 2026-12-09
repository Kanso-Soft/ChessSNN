use super::classical_bot::ClassicalBot;
use super::real_stockfish::RealStockfishUci;
use super::search::SearchEngine;
use crate::chess::{generate_legal_moves, Board, Color, Move};
use crate::snn::{EvalScratch, FlyConnectome, RootCtx};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateMove {
    pub uci: String,
    pub from: String,
    pub to: String,
    pub score_cp: i32,
    pub win_prob: f32,
    pub color_tag: String, // "green", "blue", "yellow"
    pub pv_line: String,
    pub is_best: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoachAnalysis {
    pub candidates: Vec<CandidateMove>,
    pub eval_centipawns: i32,
    pub win_probability: f32,
    pub depth: u32,
    pub nodes: u64,
    pub active_spikes: u32,
    pub in_check: bool,
    pub is_game_over: bool,
    pub game_result: Option<String>,
}

pub struct CoachEngine;

impl CoachEngine {
    /// SNN-powered Fly Analysis
    pub fn analyze(
        board: &mut Board,
        connectome: &FlyConnectome,
        ctx: &RootCtx,
        sc: &mut EvalScratch,
        depth: u8,
        time_limit_ms: u64,
    ) -> CoachAnalysis {
        let legal_moves = generate_legal_moves(board);
        let in_check = board.in_check(board.side_to_move);

        if legal_moves.is_empty() {
            let (is_over, res) = if in_check {
                let winner = match board.side_to_move {
                    Color::White => crate::i18n::tr("Black wins (Checkmate)", "Победа Чёрных (Мат)", "Перемога Чорних (Мат)"),
                    Color::Black => crate::i18n::tr("White wins (Checkmate)", "Победа Белых (Мат)", "Перемога Білих (Мат)"),
                };
                (true, Some(winner.to_string()))
            } else {
                (true, Some(crate::i18n::tr("Draw (Stalemate)", "Ничья (Пат)", "Нічия (Пат)").to_string()))
            };

            connectome.evaluate(board, ctx, sc);
            let spikes = sc.spikes.len();
            return CoachAnalysis {
                candidates: Vec::new(),
                eval_centipawns: if in_check { -10000 } else { 0 },
                win_probability: if in_check { 0.0 } else { 0.5 },
                depth: 0,
                nodes: 0,
                active_spikes: spikes as u32,
                in_check,
                is_game_over: is_over,
                game_result: res,
            };
        }

        // Draw by repetition or 50 moves
        if board.is_repetition() || board.halfmove_clock >= 100 {
            connectome.evaluate(board, ctx, sc);
            let spikes = sc.spikes.len();
            return CoachAnalysis {
                candidates: Vec::new(),
                eval_centipawns: 0,
                win_probability: 0.5,
                depth: 0,
                nodes: 0,
                active_spikes: spikes as u32,
                in_check,
                is_game_over: true,
                game_result: Some(
                    crate::i18n::tr(
                        "Draw (Threefold repetition or 50-move rule)",
                        "Ничья (3-кратное повторение или правило 50 ходов)",
                        "Нічия (3-разове повторення або правило 50 ходів)",
                    )
                    .to_string(),
                ),
            };
        }

        let mut engine = SearchEngine::new();
        let mut scored_moves: Vec<(Move, i32)> = Vec::with_capacity(legal_moves.len());

        let per_move_time = (time_limit_ms / (legal_moves.len() as u64).max(1)).clamp(20, 200);

        for &m in &legal_moves {
            if !board.make_move(m) {
                continue;
            }
            let res = engine.search_best_move(
                board,
                connectome,
                ctx,
                sc,
                depth.saturating_sub(1).max(1),
                per_move_time,
            );
            board.unmake_move(m);

            let score = match res {
                Some((_, opp_score)) => -opp_score,
                None => 0,
            };
            scored_moves.push((m, score));
        }

        // Sort descending by score
        scored_moves.sort_by(|a, b| b.1.cmp(&a.1));

        let top_count = 3.min(scored_moves.len());
        let color_tags = ["green", "blue", "yellow"];

        let mut candidates = Vec::with_capacity(top_count);
        for i in 0..top_count {
            let (m, score) = scored_moves[i];
            let win_p = 1.0 / (1.0 + (-(score as f32) / 400.0).exp());
            candidates.push(CandidateMove {
                uci: m.to_uci(),
                from: m.from.to_algebraic(),
                to: m.to.to_algebraic(),
                score_cp: score,
                win_prob: win_p,
                color_tag: color_tags[i].to_string(),
                pv_line: format!("{}: {:+0.2}", m.to_uci(), score as f32 / 100.0),
                is_best: i == 0,
            });
        }

        let best_score = if !candidates.is_empty() { candidates[0].score_cp } else { 0 };
        let win_prob = if !candidates.is_empty() { candidates[0].win_prob } else { 0.5 };
        connectome.evaluate(board, ctx, sc);
        let spikes = sc.spikes.len();

        CoachAnalysis {
            candidates,
            eval_centipawns: best_score,
            win_probability: win_prob,
            depth: depth as u32,
            nodes: engine.nodes_visited,
            active_spikes: spikes as u32,
            in_check,
            is_game_over: false,
            game_result: None,
        }
    }

    /// Classical Minimax Analysis (Handcrafted PST engine)
    pub fn analyze_classical(
        board: &mut Board,
        depth: u8,
        time_limit_ms: u64,
    ) -> CoachAnalysis {
        let legal_moves = generate_legal_moves(board);
        let in_check = board.in_check(board.side_to_move);

        if legal_moves.is_empty() {
            let (is_over, res) = if in_check {
                let winner = match board.side_to_move {
                    Color::White => crate::i18n::tr("Black wins (Checkmate)", "Победа Чёрных (Мат)", "Перемога Чорних (Мат)"),
                    Color::Black => crate::i18n::tr("White wins (Checkmate)", "Победа Белых (Мат)", "Перемога Білих (Мат)"),
                };
                (true, Some(winner.to_string()))
            } else {
                (true, Some(crate::i18n::tr("Draw (Stalemate)", "Ничья (Пат)", "Нічия (Пат)").to_string()))
            };

            return CoachAnalysis {
                candidates: Vec::new(),
                eval_centipawns: if in_check { -10000 } else { 0 },
                win_probability: if in_check { 0.0 } else { 0.5 },
                depth: 0,
                nodes: 0,
                active_spikes: 0,
                in_check,
                is_game_over: is_over,
                game_result: res,
            };
        }

        if board.is_repetition() || board.halfmove_clock >= 100 {
            return CoachAnalysis {
                candidates: Vec::new(),
                eval_centipawns: 0,
                win_probability: 0.5,
                depth: 0,
                nodes: 0,
                active_spikes: 0,
                in_check,
                is_game_over: true,
                game_result: Some(
                    crate::i18n::tr(
                        "Draw (Threefold repetition or 50-move rule)",
                        "Ничья (3-кратное повторение или правило 50 ходов)",
                        "Нічия (3-разове повторення або правило 50 ходів)",
                    )
                    .to_string(),
                ),
            };
        }

        let mut bot = ClassicalBot::new();
        let mut scored_moves: Vec<(Move, i32)> = Vec::with_capacity(legal_moves.len());
        let per_move_time = (time_limit_ms / (legal_moves.len() as u64).max(1)).clamp(20, 200);

        for &m in &legal_moves {
            if !board.make_move(m) {
                continue;
            }
            let res = bot.search_best_move(board, depth.saturating_sub(1).max(1), per_move_time);
            board.unmake_move(m);

            let score = match res {
                Some((_, opp_score)) => -opp_score,
                None => 0,
            };
            scored_moves.push((m, score));
        }

        scored_moves.sort_by(|a, b| b.1.cmp(&a.1));

        let top_count = 3.min(scored_moves.len());
        let color_tags = ["green", "blue", "yellow"];

        let mut candidates = Vec::with_capacity(top_count);
        for i in 0..top_count {
            let (m, score) = scored_moves[i];
            let win_p = 1.0 / (1.0 + (-(score as f32) / 400.0).exp());
            candidates.push(CandidateMove {
                uci: m.to_uci(),
                from: m.from.to_algebraic(),
                to: m.to.to_algebraic(),
                score_cp: score,
                win_prob: win_p,
                color_tag: color_tags[i].to_string(),
                pv_line: format!("{}: {:+0.2}", m.to_uci(), score as f32 / 100.0),
                is_best: i == 0,
            });
        }

        let best_score = if !candidates.is_empty() { candidates[0].score_cp } else { 0 };
        let win_prob = if !candidates.is_empty() { candidates[0].win_prob } else { 0.5 };

        CoachAnalysis {
            candidates,
            eval_centipawns: best_score,
            win_probability: win_prob,
            depth: depth as u32,
            nodes: 0,
            active_spikes: 0,
            in_check,
            is_game_over: false,
            game_result: None,
        }
    }

    /// Real Stockfish 16.1 Official UCI Engine Analysis
    pub fn analyze_real_stockfish(
        board: &mut Board,
        depth: u8,
        time_limit_ms: u64,
        target_elo: Option<u32>,
    ) -> CoachAnalysis {
        let fen = board.to_fen();
        let in_check = board.in_check(board.side_to_move);

        if let Ok(analysis) = RealStockfishUci::analyze(&fen, depth, time_limit_ms, target_elo) {
            let color_tags = ["green", "blue", "yellow", "blue", "blue"];
            let mut candidates = Vec::new();

            for (i, c) in analysis.candidate_moves.into_iter().enumerate() {
                let from = if c.uci.len() >= 2 { c.uci[0..2].to_string() } else { "".to_string() };
                let to = if c.uci.len() >= 4 { c.uci[2..4].to_string() } else { "".to_string() };
                let tag = color_tags.get(i).unwrap_or(&"blue").to_string();

                candidates.push(CandidateMove {
                    uci: c.uci.clone(),
                    from,
                    to,
                    score_cp: c.centipawns,
                    win_prob: c.confidence,
                    color_tag: tag,
                    pv_line: format!("{}: {:+0.2}", c.uci, c.centipawns as f32 / 100.0),
                    is_best: c.is_best,
                });
            }

            CoachAnalysis {
                candidates,
                eval_centipawns: analysis.eval_centipawns,
                win_probability: analysis.win_probability,
                depth: analysis.depth_searched as u32,
                nodes: 0,
                active_spikes: 0,
                in_check,
                is_game_over: false,
                game_result: None,
            }
        } else {
            // Fallback to Classical Bot if binary execution is unavailable
            Self::analyze_classical(board, depth, time_limit_ms)
        }
    }

    /// Alias for Stockfish analysis
    pub fn analyze_stockfish(
        board: &mut Board,
        depth: u8,
        time_limit_ms: u64,
    ) -> CoachAnalysis {
        Self::analyze_real_stockfish(board, depth, time_limit_ms, None)
    }
}
