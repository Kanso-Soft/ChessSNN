import React, { useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import {
  ArenaTelemetry,
  PostMortemDistillReport,
  DistillationProgress,
  SyzygyStatus,
  SleepReport,
  FlySearchMode,
  ResolvedSearchMode,
  SpeedBudgets,
  TeacherMode,
} from '../../types/chess';
import {
  Play,
  Pause,
  Zap,
  Download,
  Upload,
  RefreshCw,
  Trophy,
  Gauge,
  Dna,
  Box,
  RotateCcw,
  LayoutGrid,
  BarChart2,
  Crown,
  GraduationCap,
  X,
  AlertCircle,
  Flame,
  Moon,
  Settings2,
  HardDrive,
  BookOpen,
  Scale,
  Cpu,
  SlidersHorizontal,
} from 'lucide-react';
import { Switch } from '../ui/Switch';
import { ConfirmDialog } from '../ui/ConfirmDialog';
import { useI18n } from '../../i18n';

export type ArenaViewTab = 'match' | 'engine' | 'training';

const isRecommendedSearchMode = (mode: FlySearchMode, speed: number): boolean => {
  if (speed >= 3) return mode === 'alphabeta';
  return mode === 'auto' || mode === 'alphabeta';
};

interface NeuroArenaProps {
  activeTab: ArenaViewTab;
  telemetry: ArenaTelemetry | null;
  isNteInfused: boolean;
  onStart: (mode?: 'self_play' | 'stockfish', flyRole?: 'white' | 'black' | 'random', targetRuns?: number) => void;
  onPause: () => void;
  isPausing?: boolean;
  onSetSpeed: (speed: number) => void;
  onExportBrain: () => void;
  onLoadBrain?: () => void;
  onResetBrain: () => void;
  onResetNte?: () => void;
  onResetBoard: () => void;
  onResetStats: () => void;
  onImportNte?: () => void;
  onSetStockfishElo?: (elo: number) => void;
  onResetSettings?: () => void;
  onOpen3dMap?: () => void;
  onNotify?: (tone: 'success' | 'error' | 'info', text: string) => void;
  onDistillActiveChange?: (isActive: boolean) => void;
}

export const NeuroArena: React.FC<NeuroArenaProps> = ({
  activeTab,
  telemetry,
  isNteInfused,
  onStart,
  onPause,
  isPausing = false,
  onSetSpeed,
  onExportBrain,
  onLoadBrain,
  onResetBrain,
  onResetNte,
  onResetBoard,
  onResetStats,
  onImportNte,
  onSetStockfishElo,
  onResetSettings,
  onOpen3dMap,
  onNotify,
  onDistillActiveChange,
}) => {
  const { t, locale } = useI18n();
  const chartCanvasRef = useRef<HTMLCanvasElement>(null);

  const searchModes: { id: FlySearchMode; label: string; title: string }[] = [
    { id: 'alphabeta', label: t.searchAlphaBetaLabel, title: t.searchAlphaBetaTitle },
    { id: 'hybrid', label: t.searchHybridLabel, title: t.searchHybridTitle },
    { id: 'mcts', label: t.searchMctsLabel, title: t.searchMctsTitle },
    { id: 'auto', label: t.searchAutoLabel, title: t.searchAutoTitle },
  ];

  const teacherModes: { id: TeacherMode; label: string; title: string; badge?: string }[] = [
    { id: 'dual_head', label: 'Dual-Head', title: t.teacherDualHeadTitle, badge: t.teacherDualHeadBadge },
    { id: 'alphazero', label: 'AlphaZero', title: t.teacherAlphaZeroTitle },
    { id: 'alphabeta', label: 'Alpha-Beta', title: t.teacherAlphaBetaTitle },
    { id: 'stockfish', label: 'Stockfish', title: t.teacherStockfishTitle },
  ];

  const resolvedModeLabel: Record<ResolvedSearchMode, string> = {
    alphabeta: t.searchAlphaBetaLabel,
    hybrid: t.searchHybridLabel,
    mcts: t.searchMctsLabel,
    book: t.resolvedBook,
  };
  const dopamineHistRef = useRef<number[]>([]);

  const [selectedMode, setSelectedMode] = useState<'self_play' | 'stockfish'>('self_play');
  const [selectedFlyRole, setSelectedFlyRole] = useState<'white' | 'black' | 'random'>(
    telemetry?.fly_role ?? 'white'
  );
  const flyRole = selectedFlyRole;
  const setFlyRole = setSelectedFlyRole;

  const [stockfishElo, setStockfishElo] = useState<number>(telemetry?.stockfish_elo ?? 1800);
  const [targetRuns, setTargetRuns] = useState<number>(0);
  const [autoDistill, setAutoDistill] = useState<boolean>(telemetry?.auto_distill_enabled ?? true);

  const [isDistilling, setIsDistilling] = useState<boolean>(false);
  const [distillReport, setDistillReport] = useState<PostMortemDistillReport | null>(null);
  const [distillError, setDistillError] = useState<string | null>(null);
  const [dismissedDistillGen, setDismissedDistillGen] = useState<number | null>(null);

  const [isSleeping, setIsSleeping] = useState<boolean>(false);
  const [sleepReport, setSleepReport] = useState<SleepReport | null>(null);
  const [sleepError, setSleepError] = useState<string | null>(null);
  const [autoSleepInterval, setAutoSleepInterval] = useState<number>(telemetry?.auto_sleep_interval ?? 50);
  const [dismissedSleepMsg, setDismissedSleepMsg] = useState<string | null>(null);

  const [searchMode, setSearchMode] = useState<FlySearchMode>(telemetry?.fly_search_mode ?? 'auto');
  const [distillTargetPreset, setDistillTargetPreset] = useState<number>(500000);

  const [snnCpClamp, setSnnCpClamp] = useState<number>(telemetry?.snn_cp_clamp ?? 200);
  const [openingBookEnabled, setOpeningBookEnabled] = useState<boolean>(telemetry?.opening_book_enabled ?? true);
  const [equalConditions, setEqualConditions] = useState<boolean>(telemetry?.equal_conditions ?? true);
  const [gpuAccelEnabled, setGpuAccelEnabled] = useState<boolean>(telemetry?.gpu_accel_enabled ?? false);
  const [speedBudgets, setSpeedBudgetsState] = useState<SpeedBudgets>(
    telemetry?.speed_budgets ?? {
      turbo_ms: 1000,
      turbo_depth: 4,
      turbo_sims: 4300,
      speed_50x_ms: 2500,
      speed_50x_depth: 5,
      speed_50x_sims: 10800,
      speed_10x_ms: 6000,
      speed_10x_depth: 6,
      speed_10x_sims: 26000,
      speed_1x_ms: 15000,
      speed_1x_depth: 8,
      speed_1x_sims: 65000,
    }
  );
  const [showBudgetsEditor, setShowBudgetsEditor] = useState<boolean>(false);
  const [teacherMode, setTeacherMode] = useState<TeacherMode>('dual_head');
  const [distillProgress, setDistillProgress] = useState<DistillationProgress | null>(null);
  const [syzygyStatus, setSyzygyStatus] = useState<SyzygyStatus | null>(null);
  const [isStoppingDistillation, setIsStoppingDistillation] = useState<boolean>(false);

  const [confirmResetBrainOpen, setConfirmResetBrainOpen] = useState(false);
  const [confirmResetDistillOpen, setConfirmResetDistillOpen] = useState(false);

  useEffect(() => {
    if (telemetry?.fly_role !== undefined) setSelectedFlyRole(telemetry.fly_role);
  }, [telemetry?.fly_role]);

  useEffect(() => {
    if (telemetry?.stockfish_elo !== undefined) setStockfishElo(telemetry.stockfish_elo);
  }, [telemetry?.stockfish_elo]);

  useEffect(() => {
    if (telemetry?.fly_search_mode !== undefined) setSearchMode(telemetry.fly_search_mode);
  }, [telemetry?.fly_search_mode]);

  useEffect(() => {
    if (telemetry?.auto_sleep_interval !== undefined) setAutoSleepInterval(telemetry.auto_sleep_interval);
  }, [telemetry?.auto_sleep_interval]);

  useEffect(() => {
    if (telemetry?.snn_cp_clamp !== undefined) setSnnCpClamp(telemetry.snn_cp_clamp);
  }, [telemetry?.snn_cp_clamp]);

  useEffect(() => {
    if (telemetry?.opening_book_enabled !== undefined) setOpeningBookEnabled(telemetry.opening_book_enabled);
  }, [telemetry?.opening_book_enabled]);

  useEffect(() => {
    if (telemetry?.equal_conditions !== undefined) setEqualConditions(telemetry.equal_conditions);
  }, [telemetry?.equal_conditions]);

  useEffect(() => {
    if (telemetry?.gpu_accel_enabled !== undefined) setGpuAccelEnabled(telemetry.gpu_accel_enabled);
  }, [telemetry?.gpu_accel_enabled]);

  useEffect(() => {
    if (telemetry?.speed_budgets !== undefined) setSpeedBudgetsState(telemetry.speed_budgets);
  }, [telemetry?.speed_budgets]);

  useEffect(() => {
    invoke<string>('get_distillation_teacher_mode')
      .then((m) => {
        if (m) setTeacherMode(m as TeacherMode);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    let interval: ReturnType<typeof setInterval> | null = null;
    const poll = async () => {
      try {
        const p = await invoke<DistillationProgress>('get_distillation_progress');
        setDistillProgress(p);
        onDistillActiveChange?.(Boolean(p?.is_active));
      } catch {
        // ignore startup polling transient errors
      }
    };
    poll();
    interval = setInterval(poll, 400);
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [onDistillActiveChange]);

  useEffect(() => {
    invoke<SyzygyStatus>('get_syzygy_status')
      .then(setSyzygyStatus)
      .catch(() => {});
  }, []);

  const handleSetSearchMode = async (mode: FlySearchMode) => {
    setSearchMode(mode);
    try {
      await invoke('set_arena_fly_search_mode', { mode });
    } catch (e) {
      console.error('Failed to set arena search mode:', e);
    }
  };

  const handleSetAutoSleep = async (interval: number) => {
    setAutoSleepInterval(interval);
    try {
      await invoke('set_arena_auto_sleep', { interval });
    } catch (e) {
      console.error('Failed to set auto sleep interval:', e);
    }
  };

  const handleSetSnnCpClamp = async (val: number) => {
    setSnnCpClamp(val);
    try {
      await invoke('set_snn_cp_clamp', { clampCp: val });
    } catch (e) {
      console.error('Failed to set SNN CP clamp:', e);
    }
  };

  const handleResetSnnCpClamp = async () => {
    try {
      const val = await invoke<number>('reset_snn_cp_clamp');
      setSnnCpClamp(val);
    } catch (e) {
      console.error('Failed to reset SNN CP clamp:', e);
    }
  };

  const handleToggleOpeningBook = async (enabled: boolean) => {
    setOpeningBookEnabled(enabled);
    try {
      await invoke('set_opening_book_enabled', { enabled });
    } catch (e) {
      console.error('Failed to set opening book state:', e);
    }
  };

  const handleToggleEqualConditions = async (enabled: boolean) => {
    setEqualConditions(enabled);
    try {
      await invoke('set_equal_conditions', { enabled });
    } catch (e) {
      console.error('Failed to set equal conditions:', e);
    }
  };

  const handleToggleGpuAccel = async (enabled: boolean) => {
    setGpuAccelEnabled(enabled);
    try {
      await invoke('set_gpu_accel', { enabled });
    } catch (e) {
      console.error('Failed to set GPU acceleration:', e);
    }
  };

  const handleSetSpeedBudgets = async (newBudgets: SpeedBudgets) => {
    setSpeedBudgetsState(newBudgets);
    try {
      const saved = await invoke<SpeedBudgets>('set_speed_budgets', { budgets: newBudgets });
      setSpeedBudgetsState(saved);
    } catch (e) {
      console.error('Failed to set speed budgets:', e);
    }
  };

  const handleResetSpeedBudgets = async () => {
    try {
      const def = await invoke<SpeedBudgets>('reset_speed_budgets');
      setSpeedBudgetsState(def);
    } catch (e) {
      console.error('Failed to reset speed budgets:', e);
    }
  };

  const handleSetTeacherMode = async (mode: TeacherMode) => {
    setTeacherMode(mode);
    try {
      await invoke('set_distillation_teacher_mode', { mode });
    } catch (e) {
      console.error('Failed to set teacher mode:', e);
    }
  };

  const handleStartMassiveDistillation = async () => {
    try {
      setDistillProgress((prev) => (prev ? { ...prev, is_active: true } : null));
      await invoke('start_massive_distillation', {
        totalTarget: distillTargetPreset,
        teacherMode,
      });
    } catch (err) {
      onNotify?.('error', `${t.arenaErrStartDistill}: ${err}`);
    }
  };

  const handleStopMassiveDistillation = async () => {
    if (isStoppingDistillation) return;
    setIsStoppingDistillation(true);
    setDistillProgress((prev) => (prev ? { ...prev, is_active: false } : null));
    try {
      await invoke('stop_massive_distillation');
    } catch (err) {
      onNotify?.('error', `${t.arenaErrStopDistill}: ${err}`);
    } finally {
      setIsStoppingDistillation(false);
    }
  };

  const handleResetDistillation = async () => {
    try {
      await invoke('reset_distillation_progress');
      setDistillProgress({
        is_active: false,
        positions_completed: 0,
        total_target: distillTargetPreset,
        speed_pos_per_sec: 0,
        current_loss: 0,
        accuracy_pct: 0,
        stdp_synapses_recalibrated: 0,
        current_generation: 1,
        elapsed_sec: 0,
      });
      onNotify?.('info', t.arenaToastDistillReset);
    } catch (err) {
      console.error('Failed to reset distillation progress:', err);
    }
  };

  const handleDistillErrors = async () => {
    try {
      setIsDistilling(true);
      setDistillError(null);
      const report = await invoke<PostMortemDistillReport>('distill_last_game_with_stockfish');
      setDistillReport(report);
    } catch (err: any) {
      setDistillError(String(err));
    } finally {
      setIsDistilling(false);
    }
  };

  const handleSleepBrain = async () => {
    try {
      setIsSleeping(true);
      setSleepError(null);
      const rep = await invoke<SleepReport>('sleep_fly_brain');
      setSleepReport(rep);
    } catch (err: any) {
      setSleepError(String(err));
    } finally {
      setIsSleeping(false);
    }
  };

  const handleToggleAutoDistill = async (enabled: boolean) => {
    setAutoDistill(enabled);
    try {
      await invoke('set_arena_auto_distill', { enabled });
    } catch (e) {
      console.error('Failed to set auto distill:', e);
    }
  };

  const isRunning = telemetry?.is_running ?? false;
  const currentElo = telemetry?.stockfish_elo ?? stockfishElo;
  const speedLevel = telemetry?.speed_level ?? 2;
  const totalGames = telemetry?.total_games ?? 0;
  const whiteWins = telemetry?.white_wins ?? 0;
  const blackWins = telemetry?.black_wins ?? 0;
  const draws = telemetry?.draws ?? 0;
  const flyWins = telemetry?.fly_wins ?? 0;
  const stockfishWins = telemetry?.stockfish_wins ?? 0;
  const mps = telemetry?.moves_per_sec ?? 0;
  const activeMode = telemetry?.arena_mode ?? selectedMode;
  const activeRole = telemetry?.fly_role ?? flyRole;
  const currentDisplayRole = isRunning ? activeRole : flyRole;

  useEffect(() => {
    if (
      distillProgress?.is_active &&
      distillProgress.recent_dopamine_history &&
      distillProgress.recent_dopamine_history.length > 0
    ) {
      dopamineHistRef.current = distillProgress.recent_dopamine_history;
    } else if (telemetry?.recent_dopamine_history) {
      dopamineHistRef.current = telemetry.recent_dopamine_history;
    }
  }, [telemetry?.recent_dopamine_history, distillProgress?.recent_dopamine_history, distillProgress?.is_active]);

  // Re-attach live chart loop whenever Match tab is visible
  useEffect(() => {
    if (activeTab !== 'match') return;
    const canvas = chartCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId: number;
    const renderChart = () => {
      const width = canvas.width;
      const height = canvas.height;
      const data = dopamineHistRef.current;

      ctx.clearRect(0, 0, width, height);

      ctx.strokeStyle = 'rgba(146, 156, 176, 0.16)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();

      if (data.length > 1) {
        const stepX = width / (data.length - 1);
        ctx.strokeStyle = isNteInfused ? '#38bdf8' : '#a78bfa';
        ctx.lineWidth = 2;
        ctx.beginPath();

        data.forEach((val, i) => {
          const y = height / 2 - val * (height / 2 - 6);
          const x = i * stepX;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        ctx.lineTo(width, height / 2);
        ctx.lineTo(0, height / 2);
        ctx.closePath();
        ctx.fillStyle = isNteInfused ? 'rgba(56, 189, 248, 0.14)' : 'rgba(167, 139, 250, 0.14)';
        ctx.fill();
      }

      animId = requestAnimationFrame(renderChart);
    };

    animId = requestAnimationFrame(renderChart);
    return () => cancelAnimationFrame(animId);
  }, [isNteInfused, activeTab]);

  const total = totalGames || 1;
  const isOpponentMode = isRunning ? activeMode === 'stockfish' : selectedMode === 'stockfish';
  const isStockfishMode = isRunning ? activeMode === 'stockfish' : selectedMode === 'stockfish';

  const wPct = Math.round((whiteWins / total) * 100);
  const bPct = Math.round((blackWins / total) * 100);
  const dPct = Math.round((draws / total) * 100);
  const flyPct = Math.round((flyWins / total) * 100);
  const sfPct = Math.round((stockfishWins / total) * 100);

  const handleStartSimulation = () => {
    onStart(selectedMode, flyRole, targetRuns > 0 ? targetRuns : undefined);
  };

  const activeDistillReport =
    distillReport ??
    (telemetry?.latest_distill_report &&
    telemetry.latest_distill_report.new_generation !== dismissedDistillGen
      ? telemetry.latest_distill_report
      : null);

  const activeSleepReport =
    sleepReport ??
    (telemetry?.latest_sleep_report &&
    telemetry.latest_sleep_report.message !== dismissedSleepMsg
      ? telemetry.latest_sleep_report
      : null);

  const seriesTotal = telemetry?.target_runs_total ?? 0;
  const seriesRemaining = telemetry?.target_runs_remaining ?? 0;
  const seriesPlayed = seriesTotal > 0 ? seriesTotal - seriesRemaining + (isRunning ? 1 : 0) : 0;

  const liveDopamine = distillProgress?.is_active
    ? distillProgress.current_dopamine ?? 0
    : telemetry?.dopamine ?? 0;

  return (
    <div className="surface-panel p-3.5 flex flex-col gap-2 w-full" style={{ border: 'none' }}>
      {/* ================= TAB 1: LIVE ARENA MATCH ================= */}
      {activeTab === 'match' && (
        <>
          {/* Header */}
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5 min-w-0">
              <div
                className={`w-8 h-8 rounded-xl flex items-center justify-center shrink-0 ${
                  isStockfishMode
                    ? 'bg-[rgba(56,189,248,0.14)] text-[#7dd3fc]'
                    : 'bg-[rgba(167,139,250,0.15)] text-[#c4b5fd]'
                }`}
              >
                {isStockfishMode ? (
                  <Crown className="w-4 h-4" aria-hidden="true" />
                ) : (
                  <Zap className="w-4 h-4" aria-hidden="true" />
                )}
              </div>
              <h2 className="text-[15px] font-semibold text-[#f1f3f8] truncate">
                {isStockfishMode ? t.arenaTitleStockfish : t.arenaTitleSelfPlay}
              </h2>
            </div>

            <span
              className={`text-xs font-semibold px-2.5 py-1 rounded-full shrink-0 ${
                isRunning
                  ? isStockfishMode
                    ? 'bg-[rgba(56,189,248,0.18)] text-[#7dd3fc]'
                    : 'bg-[rgba(167,139,250,0.18)] text-[#c4b5fd]'
                  : 'bg-white/[0.06] text-[#bcc4d4]'
              }`}
            >
              {isRunning ? (isStockfishMode ? t.arenaStatusFighting : t.arenaStatusEvolving) : t.arenaStatusPaused}
            </span>
          </div>

          {/* Arena Mode Segmented Switcher */}
          <div
            role="tablist"
            aria-label={t.arenaModeAria}
            className="surface-well grid grid-cols-2 gap-1 p-1"
          >
            <button
              type="button"
              role="tab"
              aria-selected={selectedMode === 'self_play'}
              disabled={isRunning}
              onClick={() => !isRunning && setSelectedMode('self_play')}
              title={t.arenaFlyVsFlyTitle}
              className={`ui-control h-9 px-3 rounded-lg flex items-center justify-center gap-2 text-[13px] font-semibold cursor-pointer ${
                selectedMode === 'self_play'
                  ? 'bg-[rgba(167,139,250,0.2)] text-[#c4b5fd]'
                  : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
              }`}
            >
              <Dna className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span className="truncate">{t.arenaFlyVsFly}</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={selectedMode === 'stockfish'}
              disabled={isRunning}
              onClick={() => !isRunning && setSelectedMode('stockfish')}
              title={t.arenaVsSfTitle}
              className={`ui-control h-9 px-3 rounded-lg flex items-center justify-center gap-2 text-[13px] font-semibold cursor-pointer ${
                selectedMode === 'stockfish'
                  ? 'bg-[rgba(56,189,248,0.2)] text-[#7dd3fc]'
                  : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
              }`}
            >
              <Crown className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span className="truncate">{t.arenaVsSf}</span>
            </button>
          </div>

          {/* Opponent Options (Role & Elo) */}
          {isOpponentMode && (
            <div className="surface-card p-3 flex flex-col gap-3">
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-[#bcc4d4]">{t.arenaFlySide}</span>
                  <span className="font-mono font-semibold text-[#7dd3fc]">
                    {currentDisplayRole === 'white'
                      ? t.arenaSideWhite
                      : currentDisplayRole === 'black'
                      ? t.arenaSideBlack
                      : t.arenaSideRandom}
                  </span>
                </div>
                <div className="surface-well grid grid-cols-3 gap-1 p-1">
                  {[
                    { id: 'white', label: t.arenaSideWhite },
                    { id: 'black', label: t.arenaSideBlack },
                    { id: 'random', label: t.arenaSideRandomBtn },
                  ].map((r) => (
                    <button
                      type="button"
                      key={r.id}
                      onClick={() => setFlyRole(r.id as 'white' | 'black' | 'random')}
                      disabled={isRunning}
                      aria-pressed={flyRole === r.id}
                      className={`ui-control h-8 rounded-lg text-xs font-semibold cursor-pointer ${
                        flyRole === r.id
                          ? 'bg-[rgba(56,189,248,0.2)] text-[#7dd3fc]'
                          : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                      }`}
                    >
                      {r.label}
                    </button>
                  ))}
                </div>
              </div>

              {selectedMode === 'stockfish' && (
                <div className="flex flex-col gap-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <div className="flex items-center gap-2">
                      <span className="font-medium text-[#bcc4d4]">{t.arenaSfRating}</span>
                      {telemetry?.real_stockfish_available && (
                        <span className="text-xs px-2 py-0.5 rounded-full bg-[rgba(52,211,153,0.14)] text-[#6ee7b7] font-medium">
                          NNUE
                        </span>
                      )}
                    </div>
                    <span className="font-mono font-bold text-[#7dd3fc] tnum">
                      {currentElo >= 3600 ? '3600 Max' : `${currentElo} Elo`}
                    </span>
                  </div>
                  <div className="surface-well grid grid-cols-5 gap-1 p-1 font-mono">
                    {[
                      { id: 1000, label: '1000' },
                      { id: 1400, label: '1400' },
                      { id: 1800, label: '1800' },
                      { id: 2400, label: '2400' },
                      { id: 3600, label: '3600' },
                    ].map((el) => (
                      <button
                        type="button"
                        key={el.id}
                        onClick={() => {
                          setStockfishElo(el.id);
                          onSetStockfishElo?.(el.id);
                        }}
                        disabled={isRunning}
                        aria-pressed={currentElo === el.id}
                        title={
                          el.id >= 3600
                            ? t.arenaSfMaxTitle
                            : `${el.id} Elo`
                        }
                        className={`ui-control h-8 rounded-lg text-xs font-semibold tnum cursor-pointer ${
                          currentElo === el.id
                            ? el.id >= 3600
                              ? 'bg-[rgba(251,113,133,0.22)] text-[#fda4af]'
                              : 'bg-[rgba(56,189,248,0.22)] text-[#7dd3fc]'
                            : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                        }`}
                      >
                        {el.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Series Length & Speed Tier */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            <div className="surface-card p-2.5 flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[#bcc4d4]">{t.arenaSeries}</span>
                <span className="font-mono font-semibold text-[#f1f3f8] tnum">
                  {seriesTotal > 0 && isRunning
                    ? `${seriesPlayed} / ${seriesTotal}`
                    : targetRuns === 0
                    ? t.arenaSeriesUnlimited
                    : t.arenaSeriesGames(targetRuns)}
                </span>
              </div>
              <div className="surface-well grid grid-cols-5 gap-1 p-1 font-mono">
                {[
                  { id: 1, label: '1' },
                  { id: 5, label: '5' },
                  { id: 10, label: '10' },
                  { id: 50, label: '50' },
                  { id: 0, label: '∞' },
                ].map((item) => (
                  <button
                    type="button"
                    key={item.id}
                    onClick={() => setTargetRuns(item.id)}
                    disabled={isRunning}
                    aria-pressed={targetRuns === item.id}
                    className={`ui-control h-8 rounded-lg text-xs font-semibold tnum cursor-pointer ${
                      targetRuns === item.id
                        ? 'bg-[rgba(167,139,250,0.22)] text-[#c4b5fd]'
                        : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="surface-card p-2.5 flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[#bcc4d4]">{t.arenaSpeedTitle}</span>
                <span className="text-xs font-mono text-[#6ee7b7] font-semibold">
                  {speedLevel === 4 ? t.arenaTurbo : speedLevel === 3 ? '50x' : speedLevel === 2 ? '10x' : '1x'}
                </span>
              </div>
              <div className="surface-well grid grid-cols-4 gap-1 p-1 font-mono">
                {[
                  { id: 1, label: '1x' },
                  { id: 2, label: '10x' },
                  { id: 3, label: '50x' },
                  { id: 4, label: t.arenaTurbo },
                ].map((sp) => (
                  <button
                    type="button"
                    key={sp.id}
                    onClick={() => onSetSpeed(sp.id)}
                    aria-pressed={speedLevel === sp.id}
                    className={`ui-control h-8 rounded-lg text-xs font-semibold tnum cursor-pointer ${
                      speedLevel === sp.id
                        ? 'bg-[rgba(52,211,153,0.22)] text-[#6ee7b7]'
                        : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                    }`}
                  >
                    {sp.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Primary Play/Pause Action + Speed Badge */}
          <div className="grid grid-cols-[1fr_auto] gap-2">
            {isRunning ? (
              <button
                type="button"
                onClick={onPause}
                disabled={isPausing}
                className="ui-control h-9 px-4 rounded-xl flex items-center justify-center gap-2 bg-[#fbbf24] hover:bg-[#fcd34d] text-[#241602] font-semibold text-sm cursor-pointer"
              >
                <Pause className="w-4 h-4 fill-current" aria-hidden="true" />
                <span>{isPausing ? t.arenaPausing : t.arenaPause}</span>
              </button>
            ) : isStockfishMode ? (
              <button
                type="button"
                onClick={handleStartSimulation}
                className="ui-control h-9 px-4 rounded-xl flex items-center justify-center gap-2 bg-[#38bdf8] hover:bg-[#7dd3fc] text-[#041d2b] font-semibold text-sm cursor-pointer"
              >
                <Crown className="w-4 h-4" aria-hidden="true" />
                <span>{targetRuns > 0 ? t.arenaMatchN(targetRuns) : t.arenaMatchSf}</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStartSimulation}
                className="ui-control h-9 px-4 rounded-xl flex items-center justify-center gap-2 bg-[#a78bfa] hover:bg-[#c4b5fd] text-[#17092e] font-semibold text-sm cursor-pointer"
              >
                <Play className="w-4 h-4 fill-current" aria-hidden="true" />
                <span>{targetRuns > 0 ? t.arenaStartN(targetRuns) : t.arenaStartFly}</span>
              </button>
            )}

            <div className="surface-card h-9 px-3.5 flex items-center gap-2 text-xs font-mono font-semibold text-[#f1f3f8] tnum">
              <Gauge className="w-4 h-4 text-[#929cb0]" aria-hidden="true" />
              <span>{mps.toFixed(0)} {t.arenaMpsUnit}</span>
            </div>
          </div>

          {/* Match Winrate Scoreboard */}
          <div className="surface-card p-3 flex flex-col gap-2">
            <div className="flex items-center justify-between text-xs">
              <div className="flex items-center gap-1.5 text-[#f1f3f8] font-medium">
                <Trophy className="w-3.5 h-3.5 text-[#fcd34d]" aria-hidden="true" />
                <span>{isStockfishMode ? t.arenaGamesVsSf : t.arenaGamesPlayed}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="font-mono font-bold text-sm text-[#f1f3f8] tnum">
                  {totalGames.toLocaleString(locale)}
                </span>
                <button
                  type="button"
                  onClick={onResetStats}
                  title={t.arenaResetTitle}
                  className="ui-control h-8 px-2.5 rounded-lg flex items-center gap-1 bg-white/[0.06] hover:bg-[rgba(251,113,133,0.18)] text-[#bcc4d4] hover:text-[#fda4af] text-xs font-medium cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" aria-hidden="true" />
                  <span>{t.arenaResetBtn}</span>
                </button>
              </div>
            </div>

            {isOpponentMode ? (
              <div className="flex flex-col gap-1.5">
                <div className="flex h-2.5 w-full rounded-full overflow-hidden surface-well">
                  <div
                    className="bg-[#3dd69e] transition-[width] duration-300"
                    style={{ width: `${flyPct}%` }}
                    title={t.arenaBarFlyWins(flyWins, flyPct)}
                  />
                  <div
                    className="bg-[#929cb0] transition-[width] duration-300"
                    style={{ width: `${dPct}%` }}
                    title={t.arenaBarDraws(draws, dPct)}
                  />
                  <div
                    className="bg-[#38bdf8] transition-[width] duration-300"
                    style={{ width: `${sfPct}%` }}
                    title={t.arenaBarSfWins(stockfishWins, sfPct)}
                  />
                </div>
                <div className="flex justify-between text-xs font-mono font-semibold tnum">
                  <span className="text-[#6ee7b7]">{t.arenaLabelFly} {flyPct}%</span>
                  <span className="text-[#bcc4d4]">{t.arenaLabelDraws} {dPct}%</span>
                  <span className={isStockfishMode ? 'text-[#7dd3fc]' : 'text-[#fcd34d]'}>
                    {isStockfishMode ? `Stockfish: ${sfPct}%` : `${t.arenaLabelRetro} ${sfPct}%`}
                  </span>
                </div>
              </div>
            ) : (
              <div className="flex flex-col gap-1.5">
                <div className="flex h-2.5 w-full rounded-full overflow-hidden surface-well">
                  <div className="bg-[#3dd69e] transition-[width] duration-300" style={{ width: `${wPct}%` }} />
                  <div className="bg-[#929cb0] transition-[width] duration-300" style={{ width: `${dPct}%` }} />
                  <div className="bg-[#38bdf8] transition-[width] duration-300" style={{ width: `${bPct}%` }} />
                </div>
                <div className="flex justify-between text-xs font-mono font-semibold tnum">
                  <span className="text-[#6ee7b7]">{t.arenaLabelWhite} {wPct}%</span>
                  <span className="text-[#bcc4d4]">{t.arenaLabelDraws} {dPct}%</span>
                  <span className="text-[#7dd3fc]">{t.arenaLabelBlack} {bPct}%</span>
                </div>
              </div>
            )}
          </div>

          {/* Live Dopamine Chart & Quick Post-Game Triggers */}
          <div className="surface-card p-2.5 flex flex-col gap-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-[#bcc4d4]">{t.arenaDopamineTitle}</span>
              <span
                className={`font-mono font-bold tnum ${
                  liveDopamine >= 0 ? 'text-[#6ee7b7]' : 'text-[#fda4af]'
                }`}
              >
                {liveDopamine >= 0 ? '+' : ''}
                {liveDopamine.toFixed(2)}
              </span>
            </div>

            <div className="h-[38px] w-full surface-well overflow-hidden relative">
              <canvas ref={chartCanvasRef} width={380} height={38} className="w-full h-full block" />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={handleDistillErrors}
                disabled={isRunning || isDistilling}
                title={t.arenaAnalyzeTitle}
                className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-[rgba(52,211,153,0.14)] hover:bg-[rgba(52,211,153,0.22)] text-[#6ee7b7] text-xs font-semibold cursor-pointer"
              >
                <GraduationCap className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="truncate">{isDistilling ? t.arenaAnalyzing : t.arenaAnalyze}</span>
              </button>

              <button
                type="button"
                onClick={handleSleepBrain}
                disabled={isRunning || isSleeping}
                title={t.arenaSleepTitle}
                className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-[rgba(167,139,250,0.15)] hover:bg-[rgba(167,139,250,0.23)] text-[#c4b5fd] text-xs font-semibold cursor-pointer"
              >
                <Moon className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="truncate">{isSleeping ? t.arenaSleeping : t.arenaSleep}</span>
              </button>
            </div>
          </div>

          {/* Alerts & Reports */}
          {distillError && (
            <div className="flex items-center justify-between gap-2 p-3 bg-[rgba(251,113,133,0.14)] rounded-xl text-[#fda4af] text-xs">
              <div className="flex items-center gap-2 min-w-0">
                <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="break-words">{distillError}</span>
              </div>
              <button
                type="button"
                onClick={() => setDistillError(null)}
                aria-label={t.arenaDismissDistillErrAria}
                className="ui-control w-8 h-8 rounded-lg flex items-center justify-center bg-white/[0.06] hover:bg-white/[0.12] shrink-0 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          )}

          {sleepError && (
            <div className="flex items-center justify-between gap-2 p-3 bg-[rgba(251,113,133,0.14)] rounded-xl text-[#fda4af] text-xs">
              <div className="flex items-center gap-2 min-w-0">
                <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="break-words">{sleepError}</span>
              </div>
              <button
                type="button"
                onClick={() => setSleepError(null)}
                aria-label={t.arenaDismissSleepErrAria}
                className="ui-control w-8 h-8 rounded-lg flex items-center justify-center bg-white/[0.06] hover:bg-white/[0.12] shrink-0 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          )}

          {activeSleepReport && (
            <div className="surface-card p-3 flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-[#c4b5fd] font-semibold text-xs">
                  <Moon className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>{t.arenaSleepReportTitle}</span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setSleepReport(null);
                    setDismissedSleepMsg(activeSleepReport.message);
                  }}
                  aria-label={t.arenaDismissSleepReportAria}
                  className="ui-control w-8 h-8 rounded-lg flex items-center justify-center bg-white/[0.06] hover:bg-white/[0.12] text-[#bcc4d4] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>
              <p className="text-xs text-[#bcc4d4] leading-relaxed">{activeSleepReport.message}</p>
              <div className="grid grid-cols-3 gap-2 text-center font-mono">
                <div className="surface-well p-2 rounded-lg">
                  <div className="text-xs text-[#929cb0]">{t.arenaPruned}</div>
                  <div className="text-xs font-bold text-[#fda4af] tnum">{activeSleepReport.synapses_pruned}</div>
                </div>
                <div className="surface-well p-2 rounded-lg">
                  <div className="text-xs text-[#929cb0]">{t.arenaNormalized}</div>
                  <div className="text-xs font-bold text-[#c4b5fd] tnum">{activeSleepReport.weights_normalized}</div>
                </div>
                <div className="surface-well p-2 rounded-lg">
                  <div className="text-xs text-[#929cb0]">{t.arenaMemory}</div>
                  <div className="text-xs font-bold text-[#6ee7b7] tnum">
                    {activeSleepReport.memory_retention_pct.toFixed(1)}%
                  </div>
                </div>
              </div>
            </div>
          )}

          {activeDistillReport && (
            <div className="surface-card p-3 flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-[#6ee7b7] font-semibold text-xs">
                  <GraduationCap className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>{t.arenaDistillReportTitle}</span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setDistillReport(null);
                    setDismissedDistillGen(activeDistillReport.new_generation);
                  }}
                  aria-label={t.arenaDismissDistillReportAria}
                  className="ui-control w-8 h-8 rounded-lg flex items-center justify-center bg-white/[0.06] hover:bg-white/[0.12] text-[#bcc4d4] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>
              <p className="text-xs text-[#bcc4d4] leading-relaxed">{activeDistillReport.message}</p>
              <div className="grid grid-cols-3 gap-2 text-center font-mono">
                <div className="surface-well p-2 rounded-lg">
                  <div className="text-xs text-[#929cb0]">{t.arenaMoves}</div>
                  <div className="text-xs font-bold text-[#f1f3f8] tnum">{activeDistillReport.total_moves_analyzed}</div>
                </div>
                <div className="surface-well p-2 rounded-lg">
                  <div className="text-xs text-[#929cb0]">{t.arenaBlunders}</div>
                  <div className="text-xs font-bold text-[#fcd34d] tnum">{activeDistillReport.blunders_identified}</div>
                </div>
                <div className="surface-well p-2 rounded-lg">
                  <div className="text-xs text-[#929cb0]">{t.arenaBrain}</div>
                  <div className="text-xs font-bold text-[#6ee7b7] tnum">Gen {activeDistillReport.new_generation}</div>
                </div>
              </div>
              {activeDistillReport.blunders_identified > 0 && (
                <div
                  className="flex items-center justify-between text-xs font-mono surface-well rounded-lg px-2.5 py-1.5 tnum"
                  title={t.arenaMotorTitle}
                >
                  <span className="text-[#929cb0]">{t.arenaMotorCells}</span>
                  <span className="text-[#f1f3f8]">
                    {activeDistillReport.motor_cells_reinforced ?? 0}
                    {(activeDistillReport.motor_corrections_missed ?? 0) > 0 && (
                      <span className="text-[#fcd34d]">
                        {' '}· {t.arenaMotorMissed} {activeDistillReport.motor_corrections_missed}
                      </span>
                    )}
                  </span>
                </div>
              )}
              {activeDistillReport.blunders.length > 0 && (
                <div className="flex flex-col gap-1 max-h-36 overflow-y-auto">
                  {activeDistillReport.blunders.map((b, i) => (
                    <div key={i} className="surface-well rounded-lg px-2.5 py-1.5 text-xs flex items-center justify-between gap-2 font-mono tnum">
                      <span className="font-semibold text-[#f1f3f8]">#{b.move_number}</span>
                      <span className="text-[#929cb0] line-through">{b.played_uci}</span>
                      <span className="text-[#6ee7b7] font-semibold">→ {b.stockfish_uci}</span>
                      <span className="text-[#fda4af] font-semibold">-{b.eval_loss_cp} cp</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </>
      )}

      {/* ================= TAB 2: ENGINE, GPU & BUDGETS ================= */}
      {activeTab === 'engine' && (
        <>
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-xl bg-[rgba(56,189,248,0.14)] text-[#7dd3fc] flex items-center justify-center shrink-0">
                <SlidersHorizontal className="w-4 h-4" aria-hidden="true" />
              </div>
              <h2 className="text-[15px] font-semibold text-[#f1f3f8]">{t.arenaEngineHeader}</h2>
            </div>
            <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-[rgba(56,189,248,0.14)] text-[#7dd3fc]">
              {searchMode === 'auto'
                ? resolvedModeLabel[telemetry?.resolved_search_mode ?? 'alphabeta']
                : searchMode === 'hybrid'
                ? t.searchHybridLabel
                : searchMode === 'mcts'
                ? t.searchMctsLabel
                : t.searchAlphaBetaLabel}
            </span>
          </div>

          {/* Search Algorithm Picker (Clean 4-column grid, no dead 5th column) */}
          <div className="surface-card p-3 flex flex-col gap-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-[#f1f3f8]">{t.arenaSearchAlgo}</span>
              <span className="text-xs text-[#929cb0]">{t.arenaSearchRec}</span>
            </div>
            <div className="surface-well grid grid-cols-4 gap-1 p-1">
              {searchModes.map((m) => {
                const isRec = isRecommendedSearchMode(m.id, speedLevel);
                const selected = searchMode === m.id;
                return (
                  <button
                    type="button"
                    key={m.id}
                    onClick={() => handleSetSearchMode(m.id)}
                    aria-pressed={selected}
                    title={isRec ? `${m.title} ${t.arenaRecommendedSuffix}` : m.title}
                    className={`ui-control h-9 px-2 rounded-lg flex items-center justify-center gap-1 leading-none text-xs font-semibold cursor-pointer ${
                      selected
                        ? m.id === 'hybrid'
                          ? 'bg-[rgba(167,139,250,0.22)] text-[#c4b5fd]'
                          : m.id === 'alphabeta'
                          ? 'bg-[rgba(56,189,248,0.22)] text-[#7dd3fc]'
                          : m.id === 'mcts'
                          ? 'bg-[rgba(52,211,153,0.22)] text-[#6ee7b7]'
                          : 'bg-[rgba(251,191,36,0.22)] text-[#fcd34d]'
                        : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                    }`}
                  >
                    <span className="truncate">{m.label}</span>
                    {isRec && (
                      <span className="text-[#fcd34d] shrink-0" aria-hidden="true">
                        ★
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
            {searchMode === 'auto' && (
              <p className="text-xs leading-relaxed text-[#bcc4d4]">
                {t.arenaAutoExplain}
              </p>
            )}
          </div>

          {/* SNN Clamp & Feature Switches */}
          <div className="surface-card p-3.5 flex flex-col gap-3.5">
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="snn-cp-clamp-range" className="font-semibold text-[#f1f3f8]">
                  {t.arenaCpClamp}
                </label>
                <div className="flex items-center gap-2">
                  <span className="font-mono font-bold text-[#fcd34d] tnum">
                    ±{snnCpClamp} cp (±{(snnCpClamp / 100).toFixed(1)} {t.arenaPawnsUnit})
                  </span>
                  <button
                    type="button"
                    onClick={handleResetSnnCpClamp}
                    aria-label={t.arenaClampResetAria}
                    title={t.arenaClampResetTitle}
                    className="ui-control w-8 h-8 rounded-lg flex items-center justify-center bg-white/[0.06] hover:bg-white/[0.12] text-[#bcc4d4] hover:text-[#fcd34d] cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>
              <input
                id="snn-cp-clamp-range"
                type="range"
                min={50}
                max={1200}
                step={10}
                value={snnCpClamp}
                onChange={(e) => handleSetSnnCpClamp(Number(e.target.value))}
                className="ui-range w-full"
              />
              <div className="flex justify-between text-xs text-[#929cb0] font-mono tnum">
                <span>50 cp</span>
                <span className="text-[#fcd34d]">{t.arenaClampOpt}</span>
                <span>1200 cp</span>
              </div>
            </div>

            <div className="flex flex-col gap-2.5">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  <BookOpen className="w-4 h-4 text-[#6ee7b7] shrink-0" aria-hidden="true" />
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-[#f1f3f8] truncate">{t.arenaBookTitle}</div>
                    <div className="text-xs text-[#929cb0] truncate">{t.arenaBookDesc}</div>
                  </div>
                </div>
                <Switch
                  checked={openingBookEnabled}
                  onChange={handleToggleOpeningBook}
                  ariaLabel={t.arenaBookAria}
                  accent="emerald"
                />
              </div>

              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  <Scale className="w-4 h-4 text-[#7dd3fc] shrink-0" aria-hidden="true" />
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-[#f1f3f8] truncate">{t.arenaFairTitle}</div>
                    <div className="text-xs text-[#929cb0] truncate">{t.arenaFairDesc}</div>
                  </div>
                </div>
                <Switch
                  checked={equalConditions}
                  onChange={handleToggleEqualConditions}
                  ariaLabel={t.arenaFairAria}
                  accent="cyan"
                />
              </div>

              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  <Cpu className="w-4 h-4 text-[#c4b5fd] shrink-0" aria-hidden="true" />
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-[#f1f3f8] truncate">{t.arenaGpuTitle}</div>
                    <div className="text-xs text-[#929cb0] truncate">{t.arenaGpuDesc}</div>
                  </div>
                </div>
                <Switch
                  checked={gpuAccelEnabled}
                  onChange={handleToggleGpuAccel}
                  ariaLabel={t.arenaGpuAria}
                  accent="violet"
                />
              </div>
            </div>
          </div>

          {/* Custom Speed Budgets Matrix */}
          <div className="surface-card p-3 flex flex-col gap-2.5">
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setShowBudgetsEditor(!showBudgetsEditor)}
                aria-expanded={showBudgetsEditor}
                className="ui-control h-8 px-2.5 rounded-lg flex items-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-xs font-semibold text-[#f1f3f8] cursor-pointer"
              >
                <Settings2 className="w-3.5 h-3.5 text-[#c4b5fd]" aria-hidden="true" />
                <span>{showBudgetsEditor ? t.arenaBudgetsHide : t.arenaBudgetsShow}</span>
              </button>

              {showBudgetsEditor && (
                <button
                  type="button"
                  onClick={handleResetSpeedBudgets}
                  title={t.arenaBudgetsResetTitle}
                  className="ui-control h-8 px-2.5 rounded-lg flex items-center gap-1 bg-white/[0.06] hover:bg-[rgba(251,113,133,0.18)] text-[#bcc4d4] hover:text-[#fda4af] text-xs font-medium cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" aria-hidden="true" />
                  <span>{t.arenaResetBtn}</span>
                </button>
              )}
            </div>

            {showBudgetsEditor && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono">
                {[
                  { tier: t.arenaTurbo, key: 'turbo', ms: speedBudgets.turbo_ms, d: speedBudgets.turbo_depth, s: speedBudgets.turbo_sims },
                  { tier: '50x', key: '50x', ms: speedBudgets.speed_50x_ms, d: speedBudgets.speed_50x_depth, s: speedBudgets.speed_50x_sims },
                  { tier: '10x', key: '10x', ms: speedBudgets.speed_10x_ms, d: speedBudgets.speed_10x_depth, s: speedBudgets.speed_10x_sims },
                  { tier: '1x', key: '1x', ms: speedBudgets.speed_1x_ms, d: speedBudgets.speed_1x_depth, s: speedBudgets.speed_1x_sims },
                ].map((b) => (
                  <div key={b.key} className="surface-well p-2 rounded-xl flex flex-col gap-1.5">
                    <span className="text-xs font-bold text-[#c4b5fd] text-center">{b.tier}</span>
                    <label className="flex flex-col gap-0.5 text-xs text-[#929cb0]">
                      <span>{t.arenaBudgetsMs}</span>
                      <input
                        type="number"
                        value={b.ms}
                        onChange={(e) => {
                          const val = Math.max(1, Number(e.target.value));
                          if (b.key === 'turbo') handleSetSpeedBudgets({ ...speedBudgets, turbo_ms: val });
                          else if (b.key === '50x') handleSetSpeedBudgets({ ...speedBudgets, speed_50x_ms: val });
                          else if (b.key === '10x') handleSetSpeedBudgets({ ...speedBudgets, speed_10x_ms: val });
                          else handleSetSpeedBudgets({ ...speedBudgets, speed_1x_ms: val });
                        }}
                        className="ui-field w-full h-8 rounded-lg px-2 text-xs font-mono tnum"
                      />
                    </label>
                    <label className="flex flex-col gap-0.5 text-xs text-[#929cb0]">
                      <span>{t.arenaBudgetsDepth}</span>
                      <input
                        type="number"
                        value={b.d}
                        onChange={(e) => {
                          const val = Math.max(1, Number(e.target.value));
                          if (b.key === 'turbo') handleSetSpeedBudgets({ ...speedBudgets, turbo_depth: val });
                          else if (b.key === '50x') handleSetSpeedBudgets({ ...speedBudgets, speed_50x_depth: val });
                          else if (b.key === '10x') handleSetSpeedBudgets({ ...speedBudgets, speed_10x_depth: val });
                          else handleSetSpeedBudgets({ ...speedBudgets, speed_1x_depth: val });
                        }}
                        className="ui-field w-full h-8 rounded-lg px-2 text-xs font-mono tnum"
                      />
                    </label>
                    <label className="flex flex-col gap-0.5 text-xs text-[#929cb0]">
                      <span>{t.arenaBudgetsSims}</span>
                      <input
                        type="number"
                        value={b.s}
                        onChange={(e) => {
                          const val = Math.max(1, Number(e.target.value));
                          if (b.key === 'turbo') handleSetSpeedBudgets({ ...speedBudgets, turbo_sims: val });
                          else if (b.key === '50x') handleSetSpeedBudgets({ ...speedBudgets, speed_50x_sims: val });
                          else if (b.key === '10x') handleSetSpeedBudgets({ ...speedBudgets, speed_10x_sims: val });
                          else handleSetSpeedBudgets({ ...speedBudgets, speed_1x_sims: val });
                        }}
                        className="ui-field w-full h-8 rounded-lg px-2 text-xs font-mono tnum"
                      />
                    </label>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}

      {/* ================= TAB 3: 1M DISTILLATION, SLEEP & MODEL ================= */}
      {activeTab === 'training' && (
        <>
          {/* Massive 1M Distillation Card */}
          <div className="surface-card p-3.5 flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <Flame className="w-4 h-4 text-[#fcd34d] shrink-0" aria-hidden="true" />
                <h2 className="text-[15px] font-semibold text-[#f1f3f8] truncate">
                  {t.arenaDistillHeader}
                </h2>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                {distillProgress && distillProgress.positions_completed > 0 && !distillProgress.is_active && (
                  <button
                    type="button"
                    onClick={() => setConfirmResetDistillOpen(true)}
                    title={t.arenaDistillResetTitle}
                    className="ui-control h-8 px-2.5 rounded-lg flex items-center gap-1 bg-white/[0.06] hover:bg-[rgba(251,113,133,0.18)] text-[#bcc4d4] hover:text-[#fda4af] text-xs font-medium cursor-pointer"
                  >
                    <RotateCcw className="w-3 h-3" aria-hidden="true" />
                    <span>{t.arenaResetBtn}</span>
                  </button>
                )}
                <span
                  className="text-xs font-mono px-2.5 py-1 rounded-full bg-[rgba(56,189,248,0.14)] text-[#7dd3fc] tnum"
                  title={t.arenaSyzygyTitle}
                >
                  Syzygy {syzygyStatus?.max_pieces_supported ?? 5}p
                </span>
              </div>
            </div>

            {/* Teacher Mode Selector */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[#bcc4d4] font-medium">{t.arenaTeacher}</span>
                <span className="text-[#c4b5fd] font-medium truncate ml-2">
                  {teacherModes.find((tm) => tm.id === teacherMode)?.title}
                </span>
              </div>
              <div className="surface-well grid grid-cols-4 gap-1 p-1">
                {teacherModes.map((tm) => (
                  <button
                    type="button"
                    key={tm.id}
                    onClick={() => handleSetTeacherMode(tm.id)}
                    aria-pressed={teacherMode === tm.id}
                    title={tm.title}
                    className={`ui-control h-8 px-1 rounded-lg text-xs font-semibold truncate cursor-pointer ${
                      teacherMode === tm.id
                        ? 'bg-[rgba(167,139,250,0.22)] text-[#c4b5fd]'
                        : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                    }`}
                  >
                    {tm.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Progress Bar */}
            <div className="flex flex-col gap-1.5">
              <div className="flex justify-between text-xs font-mono tnum">
                <span className="text-[#bcc4d4]">
                  {t.arenaPositions}{' '}
                  <strong className="text-[#f1f3f8]">
                    {distillProgress?.positions_completed?.toLocaleString(locale) ?? 0}
                  </strong>{' '}
                  / {(distillProgress?.total_target ?? 1000000).toLocaleString(locale)}
                </span>
                <span className="text-[#c4b5fd] font-bold">
                  {distillProgress && distillProgress.total_target > 0
                    ? ((distillProgress.positions_completed / distillProgress.total_target) * 100).toFixed(1)
                    : '0.0'}
                  %
                </span>
              </div>
              <div className="h-2.5 w-full surface-well rounded-full overflow-hidden">
                <div
                  className="h-full bg-[#a78bfa] transition-[width] duration-300 rounded-full"
                  style={{
                    width: `${
                      distillProgress && distillProgress.total_target > 0
                        ? Math.min(100, (distillProgress.positions_completed / distillProgress.total_target) * 100)
                        : 0
                    }%`,
                  }}
                />
              </div>
            </div>

            {/* Distillation Metrics */}
            <div className="grid grid-cols-4 gap-1.5 text-center font-mono surface-well p-2 rounded-xl tnum">
              <div className="flex flex-col">
                <span className="text-xs text-[#929cb0]">{t.arenaSpeedMetric}</span>
                <span className="text-xs font-bold text-[#6ee7b7]">
                  {distillProgress?.speed_pos_per_sec?.toFixed(0) ?? 0} {t.arenaSpeedUnit}
                </span>
              </div>
              <div className="flex flex-col">
                <span className="text-xs text-[#929cb0]">{t.arenaAccuracy}</span>
                <span className="text-xs font-bold text-[#7dd3fc]">
                  {distillProgress?.accuracy_pct?.toFixed(1) ?? 0}%
                </span>
              </div>
              <div className="flex flex-col">
                <span className="text-xs text-[#929cb0]">{t.arenaLoss}</span>
                <span className="text-xs font-bold text-[#fcd34d]">
                  {distillProgress?.current_loss?.toFixed(3) ?? '0.000'}
                </span>
              </div>
              <div className="flex flex-col">
                <span className="text-xs text-[#929cb0]">{t.arenaBrain}</span>
                <span className="text-xs font-bold text-[#c4b5fd]">
                  Gen {distillProgress?.current_generation ?? 1}
                </span>
              </div>
            </div>

            {/* Preset Selector */}
            {!distillProgress?.is_active && (
              <div className="surface-well grid grid-cols-3 gap-1 p-1 font-mono">
                {[
                  { label: `100k · 3 ${t.arenaMinSuffix}`, val: 100000 },
                  { label: `500k · 15 ${t.arenaMinSuffix}`, val: 500000 },
                  { label: `1M · 30 ${t.arenaMinSuffix}`, val: 1000000 },
                ].map((p) => (
                  <button
                    type="button"
                    key={p.val}
                    onClick={() => setDistillTargetPreset(p.val)}
                    aria-pressed={distillTargetPreset === p.val}
                    className={`ui-control h-8 rounded-lg text-xs font-semibold tnum cursor-pointer ${
                      distillTargetPreset === p.val
                        ? 'bg-[rgba(167,139,250,0.22)] text-[#c4b5fd]'
                        : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            )}

            {/* Start / Stop Distillation */}
            {distillProgress?.is_active ? (
              <button
                type="button"
                onClick={handleStopMassiveDistillation}
                disabled={isStoppingDistillation}
                className="ui-control w-full h-10 px-4 rounded-xl flex items-center justify-center gap-2 bg-[#fb7185] hover:bg-[#fda4af] text-[#28050b] font-semibold text-sm cursor-pointer"
              >
                <Pause className="w-4 h-4" aria-hidden="true" />
                <span>{isStoppingDistillation ? t.arenaDistillStopping : t.arenaDistillStop}</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStartMassiveDistillation}
                className="ui-control w-full h-10 px-4 rounded-xl flex items-center justify-center gap-2 bg-[#a78bfa] hover:bg-[#c4b5fd] text-[#17092e] font-semibold text-sm cursor-pointer"
              >
                <Flame className="w-4 h-4" aria-hidden="true" />
                <span>{t.arenaDistillStart((distillTargetPreset / 1000).toFixed(0))}</span>
              </button>
            )}
          </div>

          {/* Auto-Learning & SHY Sleep Schedule */}
          <div className="surface-card p-3.5 flex flex-col gap-3">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 min-w-0">
                <GraduationCap className="w-4 h-4 text-[#6ee7b7] shrink-0" aria-hidden="true" />
                <div className="min-w-0">
                  <div className="text-[13px] font-medium text-[#f1f3f8] truncate">
                    {t.arenaAutoDistillTitle}
                  </div>
                  <div className="text-xs text-[#929cb0] truncate">
                    {t.arenaAutoDistillDesc}
                  </div>
                </div>
              </div>
              <Switch
                checked={autoDistill}
                onChange={handleToggleAutoDistill}
                ariaLabel={t.arenaAutoDistillAria}
                accent="emerald"
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs">
                <div className="flex items-center gap-2 text-[#f1f3f8] font-medium">
                  <Moon className="w-4 h-4 text-[#c4b5fd] shrink-0" aria-hidden="true" />
                  <span>{t.arenaAutoSleepTitle}</span>
                </div>
                <span className="font-mono font-semibold text-[#c4b5fd] tnum">
                  {autoSleepInterval === 0 ? t.arenaAutoSleepOff : t.arenaAutoSleepEvery(autoSleepInterval)}
                </span>
              </div>
              <p className="text-xs leading-relaxed text-[#929cb0]">
                {t.arenaAutoSleepDesc}
              </p>
              <div className="surface-well grid grid-cols-5 gap-1 p-1 font-mono">
                {[
                  { id: 0, label: t.arenaAutoSleepOff },
                  { id: 5, label: '5' },
                  { id: 10, label: '10' },
                  { id: 25, label: '25' },
                  { id: 50, label: '50' },
                ].map((item) => (
                  <button
                    type="button"
                    key={item.id}
                    onClick={() => handleSetAutoSleep(item.id)}
                    aria-pressed={autoSleepInterval === item.id}
                    className={`ui-control h-8 rounded-lg text-xs font-semibold tnum cursor-pointer ${
                      autoSleepInterval === item.id
                        ? 'bg-[rgba(167,139,250,0.22)] text-[#c4b5fd]'
                        : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Storage, Files & Model Maintenance */}
          <div className="surface-card p-3.5 flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2 min-w-0">
                <HardDrive className="w-4 h-4 text-[#6ee7b7] shrink-0" aria-hidden="true" />
                <span className="font-mono text-[#bcc4d4] truncate">
                  %APPDATA%\ChessSNN
                </span>
              </div>
              <span className="text-xs px-2 py-0.5 rounded-full bg-[rgba(52,211,153,0.14)] text-[#6ee7b7] font-medium shrink-0">
                {t.arenaAutoSave}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              {onOpen3dMap && (
                <button
                  type="button"
                  onClick={onOpen3dMap}
                  className="ui-control col-span-2 h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-[rgba(167,139,250,0.16)] hover:bg-[rgba(167,139,250,0.24)] text-[#c4b5fd] text-xs font-semibold cursor-pointer"
                >
                  <Box className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>{t.arenaOpen3dBtn}</span>
                </button>
              )}

              {onLoadBrain && (
                <button
                  type="button"
                  onClick={onLoadBrain}
                  className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-[rgba(56,189,248,0.15)] hover:bg-[rgba(56,189,248,0.23)] text-[#7dd3fc] text-xs font-semibold cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>{t.arenaImportSnn}</span>
                </button>
              )}

              <button
                type="button"
                onClick={onExportBrain}
                className={`ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-[rgba(52,211,153,0.15)] hover:bg-[rgba(52,211,153,0.23)] text-[#6ee7b7] text-xs font-semibold cursor-pointer ${
                  !onLoadBrain ? 'col-span-2' : ''
                }`}
              >
                <Download className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{t.arenaExportSnn}</span>
              </button>

              {onImportNte && (
                <button
                  type="button"
                  onClick={onImportNte}
                  className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-[#f1f3f8] text-xs font-medium cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5 text-[#7dd3fc] shrink-0" aria-hidden="true" />
                  <span>{t.arenaImportNte}</span>
                </button>
              )}

              {onResetNte && (
                <button
                  type="button"
                  onClick={onResetNte}
                  className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-[#bcc4d4] hover:text-[#f1f3f8] text-xs font-medium cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>{t.arenaResetNte}</span>
                </button>
              )}

              <button
                type="button"
                onClick={onResetBoard}
                className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-[#bcc4d4] hover:text-[#f1f3f8] text-xs font-medium cursor-pointer"
              >
                <LayoutGrid className="w-3.5 h-3.5 text-[#7dd3fc] shrink-0" aria-hidden="true" />
                <span>{t.arenaResetBoard}</span>
              </button>

              <button
                type="button"
                onClick={onResetStats}
                className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-[#bcc4d4] hover:text-[#f1f3f8] text-xs font-medium cursor-pointer"
              >
                <BarChart2 className="w-3.5 h-3.5 text-[#fcd34d] shrink-0" aria-hidden="true" />
                <span>{t.arenaResetStats}</span>
              </button>

              <button
                type="button"
                onClick={onResetSettings}
                className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-[#bcc4d4] hover:text-[#f1f3f8] text-xs font-medium cursor-pointer"
              >
                <Settings2 className="w-3.5 h-3.5 text-[#c4b5fd] shrink-0" aria-hidden="true" />
                <span>{t.arenaResetSettings}</span>
              </button>

              <button
                type="button"
                onClick={() => setConfirmResetBrainOpen(true)}
                className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-[rgba(251,113,133,0.14)] hover:bg-[rgba(251,113,133,0.23)] text-[#fda4af] text-xs font-semibold cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{t.arenaResetWeights}</span>
              </button>
            </div>
          </div>
        </>
      )}

      {/* Confirm Destructive Resets */}
      <ConfirmDialog
        isOpen={confirmResetBrainOpen}
        onClose={() => setConfirmResetBrainOpen(false)}
        onConfirm={onResetBrain}
        title={t.confirmResetBrainTitle}
        message={t.confirmResetBrainMsg}
        confirmLabel={t.confirmResetBrainBtn}
        tone="danger"
      />

      <ConfirmDialog
        isOpen={confirmResetDistillOpen}
        onClose={() => setConfirmResetDistillOpen(false)}
        onConfirm={handleResetDistillation}
        title={t.confirmResetDistillTitle}
        message={t.confirmResetDistillMsg}
        confirmLabel={t.confirmResetDistillBtn}
        tone="caution"
      />
    </div>
  );
};
