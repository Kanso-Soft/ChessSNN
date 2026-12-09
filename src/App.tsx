import React, { Suspense, lazy, useState, useEffect, useRef, useCallback } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { getVersion } from '@tauri-apps/api/app';
import { open as openFileDialog, save as saveFileDialog } from '@tauri-apps/plugin-dialog';
import {
  BoardStateDto,
  CoachAnalysis,
  ArenaTelemetry,
  GameMode,
  BoardTheme,
  EngineType,
  NteTransferReport,
  StorageInfo,
} from './types/chess';
import { Chessboard } from './components/Chessboard/Chessboard';
import { BoardToolbar } from './components/Chessboard/BoardToolbar';
import { PieceIcon } from './components/Chessboard/PieceIcon';
import { CoachPanel } from './components/CoachPanel/CoachPanel';
import { PlayPanel } from './components/PlayPanel/PlayPanel';
import { NeuroArena, ArenaViewTab } from './components/NeuroArena/NeuroArena';
import { SelfPlayPanel } from './components/SelfPlay/SelfPlayPanel';
import { BrainVisualizer } from './components/FlyTelemetry/BrainVisualizer';
import { ChessFlyLogo } from './components/Icons/ChessFlyLogo';
import { BrainRecoveryAlert } from './components/Icons/BrainRecoveryAlert';
import { ModalShell } from './components/ui/ModalShell';
import { ToastViewport, ToastItem } from './components/ui/ToastViewport';
import { APP_LANGUAGES, useI18n } from './i18n';
import { Brain, Swords, Zap, Palette, Crown, Languages } from 'lucide-react';

const Connectome3DViewer = lazy(() =>
  import('./components/Connectome3D/Connectome3DViewer').then((m) => ({
    default: m.Connectome3DViewer,
  }))
);

export const App: React.FC = () => {
  const { lang, setLang, t } = useI18n();
  const [appVersion, setAppVersion] = useState('');

  useEffect(() => {
    void getVersion().then(setAppVersion).catch(() => {});
  }, []);

  const [mode, setMode] = useState<GameMode>('coach');
  const [theme, setTheme] = useState<BoardTheme>('emerald');
  const [coachEngine, setCoachEngine] = useState<EngineType>('fly');
  const [playOpponent, setPlayOpponent] = useState<EngineType>('fly');
  const [isNteInfused, setIsNteInfused] = useState<boolean>(() => {
    try {
      return localStorage.getItem('chess_snn_is_nte_infused') === 'true';
    } catch {
      return false;
    }
  });
  const [boardState, setBoardState] = useState<BoardStateDto>({
    fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
    turn: 'w',
    in_check: false,
    is_game_over: false,
    game_result: null,
    legal_moves: [],
    halfmove_clock: 0,
    fullmove_number: 1,
  });

  const [coachAnalysis, setCoachAnalysis] = useState<CoachAnalysis | null>(null);
  const [arenaTelemetry, setArenaTelemetry] = useState<ArenaTelemetry | null>(null);
  const [isPausingArena, setIsPausingArena] = useState(false);
  const [isFlipped, setIsFlipped] = useState(false);
  const [arenaTab, setArenaTab] = useState<ArenaViewTab | 'selfplay'>('match');
  const [isDistillActive, setIsDistillActive] = useState(false);
  const [playerColor, setPlayerColor] = useState<'w' | 'b'>('w');
  const [isFlyThinking, setIsFlyThinking] = useState(false);
  const [playDepth, setPlayDepth] = useState(3);
  const [historyMoves, setHistoryMoves] = useState<string[]>([]);
  const [lastMove, setLastMove] = useState<{ from: string; to: string } | null>(null);
  const [show3dModal, setShow3dModal] = useState(false);
  const [brainGeneration, setBrainGeneration] = useState<number>(1);
  const [resignedOpponent, setResignedOpponent] = useState<EngineType | null>(null);
  const [pendingPromotion, setPendingPromotion] = useState<{ from: string; to: string } | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const toastSeqRef = useRef(0);
  const playEpochRef = useRef(0);
  const engineRequestedFenRef = useRef<string | null>(null);

  const pushToast = useCallback((tone: ToastItem['tone'], text: string) => {
    const id = ++toastSeqRef.current;
    setToasts((prev) => [...prev.slice(-3), { id, tone, text }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((item) => item.id !== id));
    }, 5200);
  }, []);

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const analysisEpochRef = useRef(0);

  const refreshStorageGeneration = useCallback(() => {
    invoke<StorageInfo>('get_storage_info')
      .then((info) => {
        if (info && typeof info.generation === 'number') {
          setBrainGeneration(info.generation);
        }
      })
      .catch(() => {});
  }, []);

  const refreshBoardState = async () => {
    try {
      const state = await invoke<BoardStateDto>('get_board_state');
      setBoardState(state);
      return state;
    } catch (err) {
      console.error('Failed to get board state:', err);
    }
  };

  const runCoachAnalysis = async (eng: EngineType = coachEngine) => {
    const epoch = ++analysisEpochRef.current;
    try {
      const analysis = await invoke<CoachAnalysis>('get_coach_analysis', {
        depth: 3,
        timeLimitMs: 250,
        engineType: eng,
      });
      if (epoch === analysisEpochRef.current) {
        setCoachAnalysis(analysis);
      }
    } catch (err) {
      console.error('Coach analysis failed:', err);
    }
  };

  const runEnginePlayMove = useCallback(async (depth: number, opponent: EngineType) => {
    const epoch = ++playEpochRef.current;
    setIsFlyThinking(true);
    try {
      const oppMoveUci = await invoke<string | null>('get_fly_move', {
        depth,
        timeLimitMs: 400,
        opponentType: opponent,
      });
      if (epoch !== playEpochRef.current) return;
      if (oppMoveUci && oppMoveUci.length >= 4) {
        const oppFrom = oppMoveUci.substring(0, 2);
        const oppTo = oppMoveUci.substring(2, 4);
        setLastMove({ from: oppFrom, to: oppTo });
        setHistoryMoves((prev) => [...prev, oppMoveUci]);

        const postState = await invoke<BoardStateDto>('get_board_state');
        if (epoch !== playEpochRef.current) return;
        setBoardState(postState);
      }
    } catch (err) {
      if (epoch === playEpochRef.current) {
        console.error('Engine move failed:', err);
        pushToast('error', `${t.toastEngineMoveError}: ${err}`);
      }
    } finally {
      if (epoch === playEpochRef.current) {
        setIsFlyThinking(false);
      }
    }
  }, [pushToast, t.toastEngineMoveError]);

  const prevLangRef = useRef(lang);
  const modeRef = useRef(mode);
  const coachEngineRef = useRef(coachEngine);
  modeRef.current = mode;
  coachEngineRef.current = coachEngine;

  useEffect(() => {
    invoke('set_app_language', { lang })
      .catch(() => {})
      .finally(() => {
        invoke('frontend_ready').catch(() => {});
        refreshBoardState().then(() => {
          runCoachAnalysis(coachEngineRef.current);
        });
      });
    refreshStorageGeneration();
    invoke<ArenaTelemetry>('get_arena_telemetry')
      .then((tel) => {
        if (tel && typeof tel.is_nte_infused === 'boolean') {
          setIsNteInfused(tel.is_nte_infused);
          try {
            localStorage.setItem('chess_snn_is_nte_infused', String(tel.is_nte_infused));
          } catch {}
        }
      })
      .catch(() => {});

    // Prevent accidental file drops outside targets from navigating the WebView.
    const preventFileNav = (e: DragEvent) => {
      if (e.dataTransfer?.types?.includes('Files')) {
        e.preventDefault();
      }
    };
    window.addEventListener('dragover', preventFileNav);
    window.addEventListener('drop', preventFileNav);
    return () => {
      window.removeEventListener('dragover', preventFileNav);
      window.removeEventListener('drop', preventFileNav);
    };
  }, []);

  useEffect(() => {
    if (prevLangRef.current === lang) return;
    prevLangRef.current = lang;
    invoke('set_app_language', { lang })
      .catch(() => {})
      .finally(() => {
        refreshBoardState().then(() => {
          if (modeRef.current === 'coach') {
            runCoachAnalysis(coachEngineRef.current);
          }
        });
      });
  }, [lang]);

  useEffect(() => {
    engineRequestedFenRef.current = null;
    if (mode === 'coach') {
      playEpochRef.current += 1;
      setIsFlyThinking(false);
      setResignedOpponent(null);
      refreshBoardState().then(() => {
        runCoachAnalysis(coachEngine);
      });
    } else if (mode === 'play') {
      setIsFlipped(playerColor === 'b');
    } else if (mode === 'arena') {
      playEpochRef.current += 1;
      setIsFlyThinking(false);
      setPendingPromotion(null);
    }
  }, [mode, playerColor, coachEngine]);

  // Trigger AI move automatically whenever it is engine's turn in Play mode (including playing Black on move 1).
  useEffect(() => {
    if (
      mode === 'play' &&
      !boardState.is_game_over &&
      !resignedOpponent &&
      boardState.turn !== playerColor &&
      !isFlyThinking &&
      engineRequestedFenRef.current !== boardState.fen
    ) {
      engineRequestedFenRef.current = boardState.fen;
      runEnginePlayMove(playDepth, playOpponent);
    }
  }, [
    mode,
    boardState.fen,
    boardState.turn,
    boardState.is_game_over,
    resignedOpponent,
    playerColor,
    isFlyThinking,
    playDepth,
    playOpponent,
    runEnginePlayMove,
  ]);

  // Arena Telemetry Polling
  useEffect(() => {
    let isActive = true;
    let isFetching = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const poll = async () => {
      if (!isActive) return;
      if (isFetching) {
        timer = setTimeout(poll, 45);
        return;
      }
      isFetching = true;
      try {
        const tel = await invoke<ArenaTelemetry>('get_arena_telemetry');
        if (!isActive) return;
        setArenaTelemetry(tel);
        if (typeof tel.is_nte_infused === 'boolean') {
          setIsNteInfused(tel.is_nte_infused);
          try {
            localStorage.setItem('chess_snn_is_nte_infused', String(tel.is_nte_infused));
          } catch {}
        }
        if (tel.current_fen) {
          setBoardState((prev) => ({
            ...prev,
            fen: tel.current_fen,
          }));
        }
        if (tel.last_move_uci && tel.last_move_uci.length >= 4) {
          setLastMove({
            from: tel.last_move_uci.substring(0, 2),
            to: tel.last_move_uci.substring(2, 4),
          });
        }
      } catch (err) {
        console.error('Telemetry polling error:', err);
      } finally {
        isFetching = false;
        if (isActive) {
          timer = setTimeout(poll, 45);
        }
      }
    };

    if (mode === 'arena') {
      poll();
    }

    return () => {
      isActive = false;
      if (timer) clearTimeout(timer);
    };
  }, [mode]);

  const handleMakeMove = async (from: string, to: string, promotion?: string) => {
    if (mode === 'arena' || isFlyThinking || resignedOpponent) return;

    const uciPrefix = `${from}${to}`;
    const isPromotion = boardState.legal_moves.some(
      (m) => m.length === 5 && m.startsWith(uciPrefix)
    );
    if (isPromotion && !promotion) {
      setPendingPromotion({ from, to });
      return;
    }

    try {
      const updatedState = await invoke<BoardStateDto>('make_player_move', {
        from,
        to,
        promotion: promotion ?? null,
      });
      const recordedUci = promotion ? `${uciPrefix}${promotion}` : uciPrefix;
      setBoardState(updatedState);
      setLastMove({ from, to });
      setHistoryMoves((prev) => [...prev, recordedUci]);

      if (mode === 'coach') {
        runCoachAnalysis(coachEngine);
      }
    } catch (err) {
      console.error('Make move failed:', err);
      pushToast('error', `${t.toastIllegalMove}: ${err}`);
    }
  };

  const handleUndoMove = useCallback(async () => {
    if (isFlyThinking) return;
    try {
      const steps = mode === 'play' ? Math.min(2, Math.max(1, historyMoves.length)) : 1;
      const updatedState = await invoke<BoardStateDto>('undo_player_move', { steps });
      setBoardState(updatedState);
      setHistoryMoves((prev) => {
        const next = prev.slice(0, -steps);
        if (next.length > 0) {
          const lastUci = next[next.length - 1];
          setLastMove({
            from: lastUci.substring(0, 2),
            to: lastUci.substring(2, 4),
          });
        } else {
          setLastMove(null);
        }
        return next;
      });

      if (mode === 'coach') {
        runCoachAnalysis(coachEngine);
      }
    } catch (err) {
      console.error('Undo failed:', err);
    }
  }, [mode, historyMoves, isFlyThinking, coachEngine]);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement ||
        (e.target instanceof HTMLElement && e.target.isContentEditable)
      ) {
        return;
      }

      if ((e.ctrlKey && e.key.toLowerCase() === 'z') || e.key === 'ArrowLeft' || e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleUndoMove();
      } else if (e.key.toLowerCase() === 'f') {
        e.preventDefault();
        setIsFlipped((prev) => !prev);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [handleUndoMove]);

  const handleResetBoard = async () => {
    try {
      playEpochRef.current += 1;
      engineRequestedFenRef.current = null;
      setIsFlyThinking(false);
      setPendingPromotion(null);
      setResignedOpponent(null);
      const state = await invoke<BoardStateDto>('reset_board');
      setBoardState(state);
      setHistoryMoves([]);
      setLastMove(null);
      if (mode === 'coach') {
        runCoachAnalysis(coachEngine);
      }
    } catch (err) {
      console.error('Reset board failed:', err);
    }
  };

  const handleResignGame = () => {
    if (mode !== 'play' || isFlyThinking || boardState.is_game_over || resignedOpponent) return;
    setResignedOpponent(playOpponent);
    pushToast('info', t.resignToast);
  };

  const handleLoadFen = async (fen: string) => {
    try {
      const state = await invoke<BoardStateDto>('load_fen', { fen });
      setBoardState(state);
      setHistoryMoves([]);
      setLastMove(null);
      if (mode === 'coach') {
        runCoachAnalysis(coachEngine);
      }
      pushToast('success', t.toastFenLoaded);
    } catch (err) {
      console.error('Load FEN failed:', err);
      pushToast('error', `${t.toastInvalidFen}: ${err}`);
    }
  };

  const handleStartArena = async (arenaMode = 'self_play', flyRole = 'white', targetRuns?: number) => {
    await invoke('start_arena_simulation', { mode: arenaMode, flyRole, targetRuns });
  };

  const handlePauseArena = async () => {
    if (isPausingArena) return;
    setIsPausingArena(true);
    setArenaTelemetry((prev) => (prev ? { ...prev, is_running: false } : null));
    try {
      await invoke('pause_arena_simulation');
    } catch (err) {
      console.error('Pause arena error:', err);
    } finally {
      setIsPausingArena(false);
    }
  };

  const handleSetArenaSpeed = async (speed: number) => {
    await invoke('set_arena_speed', { speed });
  };

  const handleSetStockfishElo = async (elo: number) => {
    try {
      await invoke('set_arena_stockfish_elo', { elo });
    } catch (err) {
      console.error('Set Stockfish Elo failed:', err);
    }
  };

  const generation =
    mode === 'arena'
      ? arenaTelemetry?.generation ?? brainGeneration
      : brainGeneration;

  const handleExportBrain = async () => {
    try {
      const defaultName = `fly_brain_gen_${generation || 1}.snn`;
      const selectedPath = await saveFileDialog({
        title: t.dialogExportTitle,
        defaultPath: defaultName,
        filters: [
          { name: t.filterSnnModel, extensions: ['snn'] },
          { name: t.filterAllFiles, extensions: ['*'] },
        ],
      });

      if (!selectedPath || typeof selectedPath !== 'string') return;

      const res = await invoke<string>('export_brain', { path: selectedPath });
      pushToast('success', res);
    } catch (err) {
      console.error('Export brain error:', err);
      pushToast('error', `${t.toastExportError}: ${err}`);
    }
  };

  const handleLoadBrain = async () => {
    try {
      const resDialog = await openFileDialog({
        title: t.dialogLoadTitle,
        multiple: false,
        directory: false,
        filters: [
          { name: t.filterSnnModels, extensions: ['snn'] },
          { name: t.filterAllFiles, extensions: ['*'] },
        ],
      });
      const selected = Array.isArray(resDialog) ? resDialog[0] ?? null : resDialog;

      if (!selected || typeof selected !== 'string') return;

      const res = await invoke<string>('load_brain', { path: selected });
      setIsNteInfused(true);
      try {
        localStorage.setItem('chess_snn_is_nte_infused', 'true');
      } catch {}
      refreshStorageGeneration();
      pushToast('success', res);
      if (mode === 'coach') runCoachAnalysis(coachEngine);
    } catch (err) {
      console.error('Load brain error:', err);
      pushToast('error', `${t.toastLoadError}: ${err}`);
    }
  };

  const handleResetBrain = async () => {
    try {
      const msg = await invoke<string>('reset_brain_weights');
      await handleResetBoard();
      setIsNteInfused(false);
      setBrainGeneration(1);
      try {
        localStorage.setItem('chess_snn_is_nte_infused', 'false');
      } catch {}
      setArenaTelemetry((prev) =>
        prev
          ? {
              ...prev,
              total_games: 0,
              white_wins: 0,
              black_wins: 0,
              draws: 0,
              fly_wins: 0,
              stockfish_wins: 0,
              generation: 1,
              dopamine: 0,
              octopamine: 0,
              recent_dopamine_history: new Array(50).fill(0),
              latest_distill_report: null,
              is_nte_infused: false,
            }
          : null
      );
      pushToast('info', msg);
      if (mode === 'coach') runCoachAnalysis(coachEngine);
    } catch (err) {
      pushToast('error', `${t.toastResetWeightsError}: ${err}`);
    }
  };

  const handleResetNteExperience = async () => {
    try {
      const msg = await invoke<string>('reset_nte_experience');
      setIsNteInfused(false);
      try {
        localStorage.setItem('chess_snn_is_nte_infused', 'false');
      } catch {}
      refreshStorageGeneration();
      pushToast('info', msg);
      if (mode === 'coach') runCoachAnalysis(coachEngine);
    } catch (err) {
      pushToast('error', `${t.toastResetNteError}: ${err}`);
    }
  };

  const handleResetArenaStats = async () => {
    try {
      await invoke<string>('reset_arena_stats');
      setArenaTelemetry((prev) =>
        prev
          ? {
              ...prev,
              total_games: 0,
              white_wins: 0,
              black_wins: 0,
              draws: 0,
              fly_wins: 0,
              stockfish_wins: 0,
              recent_dopamine_history: new Array(50).fill(0),
            }
          : null
      );
      pushToast('info', t.toastStatsReset);
    } catch (err) {
      console.error('Failed to reset arena stats:', err);
    }
  };

  const handleResetArenaSettings = async () => {
    try {
      const tel = await invoke<ArenaTelemetry>('reset_arena_settings');
      setArenaTelemetry(tel);
      pushToast('info', t.toastSettingsReset);
    } catch (err) {
      console.error('Failed to reset arena settings:', err);
    }
  };

  const handleImportNte = async () => {
    try {
      const resDialog = await openFileDialog({
        title: t.dialogImportNteTitle,
        multiple: false,
        directory: false,
        filters: [
          { name: t.filterNteAndSnn, extensions: ['json', 'snn'] },
          { name: t.filterNteHistory, extensions: ['json'] },
          { name: t.filterSnnModel, extensions: ['snn'] },
          { name: t.filterAllFiles, extensions: ['*'] },
        ],
      });
      const selected = Array.isArray(resDialog) ? resDialog[0] ?? null : resDialog;

      if (!selected || typeof selected !== 'string') return;

      if (selected.toLowerCase().endsWith('.snn')) {
        const msg = await invoke<string>('load_brain', { path: selected });
        setIsNteInfused(true);
        try {
          localStorage.setItem('chess_snn_is_nte_infused', 'true');
        } catch {}
        refreshStorageGeneration();
        pushToast('success', msg);
        if (mode === 'coach') runCoachAnalysis(coachEngine);
        return;
      }

      const rep = await invoke<NteTransferReport>('import_nte_brain', { path: selected });
      if (rep.success) {
        setIsNteInfused(true);
        try {
          localStorage.setItem('chess_snn_is_nte_infused', 'true');
        } catch {}
        refreshStorageGeneration();
        pushToast(
          'success',
          `${rep.message}\n${t.nteClustersSynapses(rep.spatial_clusters_formed, rep.total_synapses_recalibrated)}`
        );
        if (mode === 'coach') runCoachAnalysis(coachEngine);
      }
    } catch (err) {
      console.error('Import NTE error:', err);
      pushToast('error', `${t.toastImportNteError}: ${err}`);
    }
  };

  const activeSpikes =
    mode === 'arena'
      ? arenaTelemetry?.active_spikes ?? 0
      : coachAnalysis?.active_spikes ?? 128;

  const dopamine =
    mode === 'arena'
      ? arenaTelemetry?.dopamine ?? 0
      : isNteInfused
      ? 0.85
      : 0.0;

  const octopamine = mode === 'arena' ? arenaTelemetry?.octopamine ?? 0 : 0;
  const activeIndices = mode === 'arena' ? arenaTelemetry?.active_kc_indices ?? [] : [];

  const resignedBanner = resignedOpponent
    ? t.resignResult(resignedOpponent === 'stockfish' ? 'Stockfish 16.1' : t.flyOpponentLabel)
    : null;

  const themeOptions: { id: BoardTheme; label: string }[] = [
    { id: 'emerald', label: t.themeEmerald },
    { id: 'wood', label: t.themeWood },
    { id: 'slate', label: t.themeSlate },
    { id: 'cyber', label: t.themeCyber },
  ];

  return (
    <div className="flex flex-col h-full w-full bg-dark-950 text-[#f1f3f8] select-none overflow-hidden font-sans">
      {/* Clean 3-Zone Unified Modern Header */}
      <header className="h-14 bg-[#13161e] px-4 sm:px-6 flex items-center justify-between gap-4 shrink-0 z-30">
        {/* Left: Untouched Software Icon + Title */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-8 h-8 flex items-center justify-center shrink-0">
            <ChessFlyLogo className="w-full h-full" />
          </div>
          <div className="flex items-center gap-2 min-w-0">
            <h1 className="font-semibold text-[15px] leading-none tracking-tight text-[#f1f3f8] whitespace-nowrap">
              ChessSNN
            </h1>
            {appVersion && (
              <span className="shrink-0 font-mono text-[11px] text-[#bcc4d4]">v{appVersion}</span>
            )}
            <span className="hidden md:inline-flex items-center h-6 px-2.5 rounded-full bg-white/[0.06] text-xs leading-none font-mono font-medium text-[#bcc4d4] whitespace-nowrap">
              65 536 KC
            </span>
            {isNteInfused && (
              <span className="hidden lg:inline-flex items-center h-6 px-2.5 rounded-full bg-[rgba(56,189,248,0.14)] text-xs leading-none font-mono font-semibold text-[#7dd3fc] whitespace-nowrap">
                NTE
              </span>
            )}
          </div>
        </div>

        {/* Center: Primary Mode Switcher */}
        <nav
          role="tablist"
          aria-label={t.navModesAria}
          className="surface-well flex items-center gap-1 p-1 rounded-xl shrink-0"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'coach'}
            onClick={() => setMode('coach')}
            className={`ui-control h-9 px-3.5 rounded-lg flex items-center gap-2 text-[13px] font-semibold cursor-pointer ${
              mode === 'coach'
                ? 'bg-[rgba(52,211,153,0.18)] text-[#6ee7b7]'
                : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
            }`}
          >
            <Brain className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>{t.modeCoach}</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={mode === 'play'}
            onClick={() => setMode('play')}
            className={`ui-control h-9 px-3.5 rounded-lg flex items-center gap-2 text-[13px] font-semibold cursor-pointer ${
              mode === 'play'
                ? 'bg-[rgba(251,113,133,0.18)] text-[#fda4af]'
                : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
            }`}
          >
            <Swords className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>{t.modePlay}</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={mode === 'arena'}
            onClick={() => setMode('arena')}
            className={`ui-control h-9 px-3.5 rounded-lg flex items-center gap-2 text-[13px] font-semibold cursor-pointer ${
              mode === 'arena'
                ? 'bg-[rgba(167,139,250,0.2)] text-[#c4b5fd]'
                : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
            }`}
          >
            <Zap className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>{t.modeArena}</span>
          </button>
        </nav>

        {/* Right: Language Switcher + Board Theme Selector */}
        <div className="flex items-center gap-2 shrink-0">
          <div
            role="group"
            aria-label={t.langAriaLabel}
            className="surface-well flex items-center gap-0.5 p-1 rounded-xl shrink-0"
          >
            <Languages
              className="w-3.5 h-3.5 text-[#bcc4d4] ml-1.5 mr-1 hidden xl:block shrink-0"
              aria-hidden="true"
            />
            {APP_LANGUAGES.map((item) => (
              <button
                key={item.id}
                type="button"
                aria-pressed={lang === item.id}
                title={item.label}
                onClick={() => setLang(item.id)}
                className={`ui-control h-7 px-2.5 rounded-lg text-xs font-semibold tracking-wide cursor-pointer ${
                  lang === item.id
                    ? 'bg-[rgba(52,211,153,0.18)] text-[#6ee7b7]'
                    : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                }`}
              >
                {item.shortLabel}
              </button>
            ))}
          </div>

          <div className="relative flex items-center">
            <Palette
              className="w-4 h-4 text-[#bcc4d4] absolute left-3 pointer-events-none"
              aria-hidden="true"
            />
            <select
              aria-label={t.themeAriaLabel}
              value={theme}
              onChange={(e) => setTheme(e.target.value as BoardTheme)}
              className="ui-field h-9 rounded-xl pl-9 pr-3 text-[13px] font-medium cursor-pointer"
            >
              {themeOptions.map((opt) => (
                <option key={opt.id} value={opt.id} className="bg-[#13161e] text-[#f1f3f8]">
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </header>

      <BrainRecoveryAlert />

      {/* Main 2-Column Studio Workspace */}
      <main className="flex-1 min-h-0 w-full flex items-center justify-center px-4 sm:px-6 py-4 overflow-hidden">
        <div className="flex flex-row items-start justify-center gap-5 xl:gap-7 h-full w-full max-w-[1440px]">
          {/* Left Column: Chessboard + Toolbar Dock */}
          <div className="flex flex-col items-center justify-center h-full min-h-0 shrink-0">
            <Chessboard
              fen={boardState.fen}
              theme={theme}
              isFlipped={isFlipped}
              inCheck={boardState.in_check}
              legalMoves={boardState.legal_moves}
              coachCandidates={mode === 'coach' ? coachAnalysis?.candidates : []}
              onMakeMove={handleMakeMove}
              lastMove={lastMove}
              disabled={
                mode === 'arena' ||
                isFlyThinking ||
                Boolean(boardState.is_game_over || resignedOpponent)
              }
            />

            <BoardToolbar
              onUndo={handleUndoMove}
              onReset={handleResetBoard}
              onFlip={() => setIsFlipped((prev) => !prev)}
              canUndo={historyMoves.length > 0}
              isFlipped={isFlipped}
              turn={boardState.turn}
              disabled={mode === 'arena' || isFlyThinking}
            />
          </div>

          {/* Right Column: Dynamic Studio Dock + SNN Telemetry */}
          <div className="flex flex-col w-[390px] lg:w-[426px] xl:w-[470px] 2xl:w-[500px] shrink-0 h-full min-h-0 overflow-y-auto pr-1">
            <div className="flex flex-col gap-3 w-full my-auto py-0.5">
              {mode === 'coach' && (
                <CoachPanel
                  analysis={coachAnalysis}
                  engineType={coachEngine}
                  onSetEngineType={(t) => {
                    setCoachEngine(t);
                    runCoachAnalysis(t);
                  }}
                  onExecuteMove={handleMakeMove}
                  onResetBoard={handleResetBoard}
                  onFlipBoard={() => setIsFlipped((prev) => !prev)}
                  onLoadFen={handleLoadFen}
                  currentFen={boardState.fen}
                  isFlipped={isFlipped}
                />
              )}

              {mode === 'play' && (
                <PlayPanel
                  playerColor={playerColor}
                  onSetPlayerColor={(c) => {
                    engineRequestedFenRef.current = null;
                    setPlayerColor(c);
                    setIsFlipped(c === 'b');
                  }}
                  opponentType={playOpponent}
                  onSetOpponentType={(t) => {
                    engineRequestedFenRef.current = null;
                    setPlayOpponent(t);
                  }}
                  onResetGame={handleResetBoard}
                  onResign={handleResignGame}
                  isFlyThinking={isFlyThinking}
                  historyMoves={historyMoves}
                  gameResult={resignedBanner ?? boardState.game_result}
                  depth={playDepth}
                  onSetDepth={setPlayDepth}
                />
              )}

              {mode === 'arena' && (
                <>
                  {/* Unified 4-Tab Segmented Control inside Arena */}
                  <div
                    role="tablist"
                    aria-label={t.arenaTabsAria}
                    className="surface-panel p-1 grid grid-cols-4 gap-1 shrink-0"
                    style={{ border: 'none' }}
                  >
                    {([
                      { id: 'match', label: t.arenaTabMatch },
                      { id: 'engine', label: t.arenaTabEngine },
                      { id: 'training', label: t.arenaTabTraining, badge: isDistillActive },
                      { id: 'selfplay', label: t.arenaTabSelfPlay },
                    ] as const).map((tab) => (
                      <button
                        type="button"
                        role="tab"
                        aria-selected={arenaTab === tab.id}
                        key={tab.id}
                        onClick={() => setArenaTab(tab.id)}
                        className={`ui-control h-9 px-2 rounded-xl flex items-center justify-center gap-1.5 text-xs font-semibold cursor-pointer ${
                          arenaTab === tab.id
                            ? 'bg-[rgba(167,139,250,0.2)] text-[#c4b5fd]'
                            : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                        }`}
                      >
                        <span className="truncate">{tab.label}</span>
                        {'badge' in tab && tab.badge && (
                          <span
                            className="w-2 h-2 rounded-full bg-[#3dd69e] shrink-0"
                            aria-label={t.distillActiveAria}
                          />
                        )}
                      </button>
                    ))}
                  </div>

                  {arenaTab === 'selfplay' ? (
                    <SelfPlayPanel />
                  ) : (
                    <NeuroArena
                      activeTab={arenaTab}
                      telemetry={arenaTelemetry}
                      isNteInfused={isNteInfused}
                      onStart={handleStartArena}
                      onPause={handlePauseArena}
                      isPausing={isPausingArena}
                      onSetSpeed={handleSetArenaSpeed}
                      onExportBrain={handleExportBrain}
                      onLoadBrain={handleLoadBrain}
                      onResetBrain={handleResetBrain}
                      onResetNte={handleResetNteExperience}
                      onResetBoard={handleResetBoard}
                      onResetStats={handleResetArenaStats}
                      onImportNte={handleImportNte}
                      onSetStockfishElo={handleSetStockfishElo}
                      onResetSettings={handleResetArenaSettings}
                      onOpen3dMap={() => setShow3dModal(true)}
                      onNotify={pushToast}
                      onDistillActiveChange={setIsDistillActive}
                    />
                  )}
                </>
              )}

              {/* Live Connectome Telemetry */}
              <BrainVisualizer
                activeSpikes={activeSpikes}
                dopamine={dopamine}
                octopamine={octopamine}
                generation={generation}
                activeKcIndices={activeIndices}
                evalCentipawns={coachAnalysis?.eval_centipawns ?? 0}
                onOpen3dMap={() => setShow3dModal(true)}
              />
            </div>
          </div>
        </div>
      </main>

      {/* Pawn Promotion Picker Modal */}
      <ModalShell
        isOpen={Boolean(pendingPromotion)}
        onClose={() => setPendingPromotion(null)}
        title={t.promoTitle}
        subtitle={t.promoSubtitle}
        icon={<Crown className="w-5 h-5 text-[#6ee7b7]" aria-hidden="true" />}
        maxWidthClass="max-w-[90vw] sm:max-w-[440px]"
      >
        {pendingPromotion && (
          <div className="grid grid-cols-4 gap-2.5">
            {(
              [
                { code: 'q', label: t.pieceQueen, piece: boardState.turn === 'w' ? 'Q' : 'q' },
                { code: 'r', label: t.pieceRook, piece: boardState.turn === 'w' ? 'R' : 'r' },
                { code: 'b', label: t.pieceBishop, piece: boardState.turn === 'w' ? 'B' : 'b' },
                { code: 'n', label: t.pieceKnight, piece: boardState.turn === 'w' ? 'N' : 'n' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.code}
                type="button"
                onClick={() => {
                  const pending = pendingPromotion;
                  setPendingPromotion(null);
                  handleMakeMove(pending.from, pending.to, opt.code);
                }}
                className="ui-control surface-card hover:bg-[#222734] p-3 flex flex-col items-center gap-2 rounded-xl cursor-pointer"
              >
                <div className="w-12 h-12">
                  <PieceIcon piece={opt.piece} />
                </div>
                <span className="text-xs font-semibold text-[#f1f3f8]">{opt.label}</span>
              </button>
            ))}
          </div>
        )}
      </ModalShell>

      {/* Canonical Single ModalShell Hosting 3D Connectome Viewer */}
      <ModalShell
        isOpen={show3dModal}
        onClose={() => setShow3dModal(false)}
        title={t.modal3dTitle}
        hideHeader
        maxWidthClass="max-w-[90vw] xl:max-w-[1120px]"
        bodyClassName="p-0 flex flex-col h-[78vh] min-h-0"
      >
        <Suspense
          fallback={
            <div className="flex-1 min-h-[420px] flex items-center justify-center bg-[#090b12] text-xs font-mono text-[#c4b5fd]">
              {t.loading3dEngine}
            </div>
          }
        >
          <Connectome3DViewer
            onClose={() => setShow3dModal(false)}
            activeSpikeIndices={activeIndices}
            generation={generation}
          />
        </Suspense>
      </ModalShell>

      <ToastViewport toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
};
