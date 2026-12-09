import React, { useCallback, useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Play, Pause, Square, Cpu, Activity, AlertCircle, Infinity as InfinityIcon } from 'lucide-react';
import {
  SelfPlayConfig,
  SelfPlayGameSummary,
  SelfPlayTelemetry,
  TrainingOwner,
} from '../../types/chess';
import { useI18n } from '../../i18n';

const POLL_MS = 600;

const RESULT_LABEL: Record<SelfPlayGameSummary['result'], string> = {
  white_win: '1–0',
  black_win: '0–1',
  draw: '½–½',
};

const ENTROPY_FLOOR = 0.35;

export const SelfPlayPanel: React.FC = () => {
  const { t, locale } = useI18n();
  const [telemetry, setTelemetry] = useState<SelfPlayTelemetry | null>(null);

  const terminationLabel: Record<SelfPlayGameSummary['termination'], string> = {
    mate: t.termMate,
    stalemate: t.termStalemate,
    repetition: t.termRepetition,
    fifty_move: t.termFiftyMove,
    ply_limit: t.termPlyLimit,
    adjudicated_material: t.termMaterial,
    adjudicated_quiet: t.termQuiet,
    aborted: t.termAborted,
  };

  const ownerLabel: Record<TrainingOwner, string> = {
    idle: t.spOwnerIdle,
    arena: t.spOwnerArena,
    distillation: t.spOwnerDistill,
    self_play: t.spOwnerSelfPlay,
  };
  const [config, setConfig] = useState<SelfPlayConfig | null>(null);
  const [owner, setOwner] = useState<TrainingOwner>('idle');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const pollRef = useRef<number | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [t, o] = await Promise.all([
        invoke<SelfPlayTelemetry>('get_self_play_telemetry'),
        invoke<TrainingOwner>('get_training_owner'),
      ]);
      setTelemetry(t);
      setOwner(o);
    } catch (e) {
      console.error('self-play telemetry poll failed:', e);
    }
  }, []);

  useEffect(() => {
    invoke<SelfPlayConfig>('get_self_play_config').then(setConfig).catch(() => undefined);
    refresh();
    pollRef.current = window.setInterval(refresh, POLL_MS);
    return () => {
      if (pollRef.current !== null) window.clearInterval(pollRef.current);
    };
  }, [refresh]);

  const patchConfig = useCallback(
    async (patch: Partial<SelfPlayConfig>) => {
      if (!config) return;
      const next = { ...config, ...patch };
      setConfig(next);
      try {
        const applied = await invoke<SelfPlayConfig>('set_self_play_config', { config: next });
        setConfig(applied);
      } catch (e) {
        setError(String(e));
      }
    },
    [config],
  );

  const handleStart = async () => {
    setBusy(true);
    setError(null);
    try {
      await invoke<string>('start_self_play', { config });
      await refresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    try {
      await invoke<string>('stop_self_play');
      await refresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handlePause = async (paused: boolean) => {
    try {
      await invoke('pause_self_play', { paused });
      await refresh();
    } catch (e) {
      setError(String(e));
    }
  };

  const running = telemetry?.is_running ?? false;
  const paused = telemetry?.is_paused ?? false;
  const blockedBy = owner !== 'idle' && owner !== 'self_play' ? owner : null;

  const decisive = (telemetry?.white_wins ?? 0) + (telemetry?.black_wins ?? 0);
  const total = telemetry?.games_completed ?? 0;
  const decisiveRate = total > 0 ? (decisive / total) * 100 : 0;
  const entropy = telemetry?.mean_policy_entropy ?? 0;
  const entropyCollapsed = running && total > 0 && entropy < ENTROPY_FLOOR;

  return (
    <div className="surface-panel p-4 flex flex-col gap-3.5 w-full" style={{ border: 'none' }}>
      {/* Header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <div className="w-8 h-8 rounded-xl bg-[rgba(167,139,250,0.15)] text-[#c4b5fd] flex items-center justify-center shrink-0">
            <InfinityIcon className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="flex items-center gap-2 min-w-0">
            <h2 className="text-[15px] font-semibold text-[#f1f3f8] truncate">Self-Play RL</h2>
            <span className="text-xs font-medium text-[#bcc4d4] px-2 py-0.5 rounded-full bg-white/[0.06] shrink-0">
              {t.spPhaseBadge}
            </span>
          </div>
        </div>

        <span
          className={`text-xs font-semibold px-2.5 py-1 rounded-full shrink-0 ${
            running
              ? paused
                ? 'bg-[rgba(251,191,36,0.16)] text-[#fcd34d]'
                : 'bg-[rgba(52,211,153,0.16)] text-[#6ee7b7]'
              : 'bg-white/[0.06] text-[#bcc4d4]'
          }`}
        >
          {running ? (paused ? t.spStatusPaused : t.spStatusRunning) : t.spStatusStopped}
        </span>
      </div>

      <p className="text-xs leading-relaxed text-[#bcc4d4]">
        {t.spDesc}
      </p>

      {blockedBy && (
        <div className="flex items-start gap-2 text-xs text-[#fcd34d] bg-[rgba(251,191,36,0.12)] rounded-xl p-3">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{t.spBlockedBy(ownerLabel[blockedBy])}</span>
        </div>
      )}

      {error && (
        <div className="flex items-start gap-2 text-xs text-[#fda4af] bg-[rgba(251,113,133,0.14)] rounded-xl p-3">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <span className="break-words">{error}</span>
        </div>
      )}

      {telemetry?.last_error && (
        <div className="text-xs text-[#fda4af] bg-[rgba(251,113,133,0.14)] rounded-xl p-3">
          {telemetry.last_error}
        </div>
      )}

      {/* Controls */}
      <div className="grid grid-cols-3 gap-2">
        <button
          type="button"
          onClick={handleStart}
          disabled={busy || running || !!blockedBy}
          title={t.spStartTitle}
          className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-1.5 bg-[#a78bfa] hover:bg-[#c4b5fd] text-[#17092e] text-[13px] font-semibold cursor-pointer"
        >
          <Play className="w-3.5 h-3.5 fill-current" aria-hidden="true" />
          <span>{t.spStart}</span>
        </button>

        <button
          type="button"
          onClick={() => handlePause(!paused)}
          disabled={busy || !running}
          title={t.spPauseTitle}
          className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-1.5 bg-white/[0.07] hover:bg-white/[0.13] text-[#f1f3f8] text-[13px] font-medium cursor-pointer"
        >
          <Pause className="w-3.5 h-3.5" aria-hidden="true" />
          <span>{paused ? t.spResume : t.spPause}</span>
        </button>

        <button
          type="button"
          onClick={handleStop}
          disabled={busy || !running}
          className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-1.5 bg-[rgba(251,113,133,0.16)] hover:bg-[rgba(251,113,133,0.24)] text-[#fda4af] text-[13px] font-semibold cursor-pointer"
        >
          <Square className="w-3.5 h-3.5 fill-current" aria-hidden="true" />
          <span>{t.spStop}</span>
        </button>
      </div>

      {/* Live Stats */}
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
        <Stat label={t.spStatGames} value={total.toLocaleString(locale)} />
        <Stat label={t.spStatGpm} value={(telemetry?.games_per_min ?? 0).toFixed(1)} />
        <Stat label={t.spStatGen} value={`#${telemetry?.generation ?? 0}`} tone="text-[#c4b5fd]" />
        <Stat label={t.spStatWins} value={`${telemetry?.white_wins ?? 0} / ${telemetry?.black_wins ?? 0}`} />
        <Stat label={t.spStatDraws} value={`${telemetry?.draws ?? 0} · ${decisiveRate.toFixed(0)}%`} tone="text-[#7dd3fc]" />
        <Stat
          label={t.spStatBlunders}
          value={
            total > 0
              ? `${telemetry?.blunder_events ?? 0} (${((telemetry?.blunder_events ?? 0) / total).toFixed(1)}${t.spPerGameUnit})`
              : String(telemetry?.blunder_events ?? 0)
          }
          tone="text-[#fda4af]"
        />
      </div>

      {/* Health Metrics */}
      <div className="surface-card p-3 flex flex-col gap-2">
        <div className="flex items-center justify-between text-xs">
          <span className="flex items-center gap-1.5 font-medium text-[#bcc4d4]">
            <Activity className="w-3.5 h-3.5 text-[#c4b5fd]" aria-hidden="true" />
            <span>{t.spPolicyEntropy}</span>
          </span>
          <span
            className={`font-mono font-bold tnum ${
              entropyCollapsed ? 'text-[#fda4af]' : 'text-[#6ee7b7]'
            }`}
          >
            {entropy.toFixed(3)} {t.spNatsUnit}
          </span>
        </div>

        <div className="h-2 surface-well rounded-full overflow-hidden">
          <div
            className={`h-full transition-[width] duration-300 rounded-full ${
              entropyCollapsed ? 'bg-[#fb7185]' : 'bg-[#3dd69e]'
            }`}
            style={{ width: `${Math.min(100, (entropy / 2.5) * 100)}%` }}
          />
        </div>

        {entropyCollapsed && (
          <p className="text-xs leading-snug text-[#fda4af]">
            {t.spEntropyWarning(ENTROPY_FLOOR)}
          </p>
        )}

        <div className="flex items-center justify-between text-xs text-[#929cb0]">
          <span>
            {t.spUpdateNorm} {telemetry?.batches_applied ?? 0}
          </span>
          <span className="font-mono text-[#bcc4d4] tnum">
            {(telemetry?.last_update_norm ?? 0).toExponential(2)}
          </span>
        </div>
      </div>

      {/* Config Parameters */}
      {config && (
        <div className="surface-card p-3 flex flex-col gap-2">
          <div className="flex items-center justify-between text-xs">
            <div className="flex items-center gap-1.5 text-[#f1f3f8] font-semibold">
              <Cpu className="w-3.5 h-3.5 text-[#c4b5fd]" aria-hidden="true" />
              <span>{t.spActorParams}</span>
            </div>
            {running && (
              <span className="text-xs text-[#bcc4d4]">{t.spNextBatch}</span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-x-3 gap-y-2">
            <NumberRow
              label={t.spWorkers}
              hint={t.spWorkersHint}
              value={config.num_workers}
              min={1}
              max={64}
              onChange={(v) => patchConfig({ num_workers: v })}
            />
            <NumberRow
              label={t.spSims}
              hint={t.spSimsHint}
              value={config.sims_per_move}
              min={8}
              max={20000}
              step={8}
              onChange={(v) => patchConfig({ sims_per_move: v })}
            />
            <NumberRow
              label={t.spBatch}
              hint={t.spBatchHint}
              value={config.batch_games}
              min={1}
              max={512}
              onChange={(v) => patchConfig({ batch_games: v })}
            />
            <NumberRow
              label={t.spTemp}
              hint={t.spTempHint}
              value={config.temperature}
              min={0.05}
              max={4}
              step={0.05}
              onChange={(v) => patchConfig({ temperature: v })}
            />
            <NumberRow
              label={t.spDirichlet}
              hint={t.spDirichletHint}
              value={config.dirichlet_epsilon}
              min={0}
              max={1}
              step={0.05}
              onChange={(v) => patchConfig({ dirichlet_epsilon: v })}
            />
            <NumberRow
              label={t.spMaxPlies}
              hint={t.spMaxPliesHint}
              value={config.max_plies}
              min={10}
              max={1000}
              step={10}
              onChange={(v) => patchConfig({ max_plies: v })}
            />
          </div>
        </div>
      )}

      {/* Recent Games */}
      {telemetry && telemetry.recent_games.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <span className="text-xs font-semibold text-[#bcc4d4]">{t.spRecentGames}</span>
          <div className="surface-well flex flex-col gap-1 p-2 max-h-36 overflow-y-auto">
            {[...telemetry.recent_games].reverse().map((g, i) => (
              <div
                key={`${g.final_fen}-${i}`}
                className="flex items-center justify-between text-xs font-mono px-2 py-1 rounded-lg bg-[#1a1e28] tnum"
              >
                <span className="text-[#f1f3f8] font-semibold w-10">{RESULT_LABEL[g.result]}</span>
                <span className="text-[#bcc4d4] w-14">
                  {g.plies} {t.spPlyUnit}
                </span>
                <span className="text-[#c4b5fd] w-14">{g.opening_uci}</span>
                <span className="text-[#929cb0] flex-1 text-right truncate">
                  {terminationLabel[g.termination]}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

const Stat: React.FC<{ label: string; value: string; tone?: string }> = ({
  label,
  value,
  tone = 'text-[#f1f3f8]',
}) => (
  <div className="surface-card px-2.5 py-2 flex flex-col gap-0.5">
    <span className="text-xs text-[#929cb0] truncate">{label}</span>
    <span className={`text-[13px] font-mono font-bold tnum truncate ${tone}`}>{value}</span>
  </div>
);

const NumberRow: React.FC<{
  label: string;
  hint: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
}> = ({ label, hint, value, min, max, step = 1, onChange }) => (
  <label className="flex items-center justify-between gap-2 text-xs" title={hint}>
    <span className="text-[#bcc4d4] truncate">{label}</span>
    <input
      type="number"
      value={value}
      min={min}
      max={max}
      step={step}
      onChange={(e) => {
        const v = Number(e.target.value);
        if (Number.isFinite(v)) onChange(v);
      }}
      className="ui-field w-16 h-8 rounded-lg px-2 text-right text-xs font-mono tnum"
    />
  </label>
);
