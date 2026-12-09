import React from 'react';
import { EngineType } from '../../types/chess';
import { RotateCcw, Flag, Brain, Crown } from 'lucide-react';
import { useI18n } from '../../i18n';

interface PlayPanelProps {
  playerColor: 'w' | 'b';
  onSetPlayerColor: (color: 'w' | 'b') => void;
  opponentType: EngineType;
  onSetOpponentType: (type: EngineType) => void;
  onResetGame: () => void;
  onResign: () => void;
  isFlyThinking: boolean;
  historyMoves: string[];
  gameResult: string | null;
  depth: number;
  onSetDepth: (d: number) => void;
}

export const PlayPanel: React.FC<PlayPanelProps> = ({
  playerColor,
  onSetPlayerColor,
  opponentType,
  onSetOpponentType,
  onResetGame,
  onResign,
  isFlyThinking,
  historyMoves,
  gameResult,
  depth,
  onSetDepth,
}) => {
  const { t } = useI18n();
  const isFly = opponentType === 'fly';

  return (
    <div className="surface-panel p-4 flex flex-col gap-3.5 w-full" style={{ border: 'none' }}>
      {/* Header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <div
            className={`w-8 h-8 rounded-xl flex items-center justify-center shrink-0 ${
              isFly ? 'bg-[rgba(251,113,133,0.15)] text-[#fda4af]' : 'bg-[rgba(56,189,248,0.14)] text-[#7dd3fc]'
            }`}
          >
            {isFly ? <Brain className="w-4 h-4" aria-hidden="true" /> : <Crown className="w-4 h-4" aria-hidden="true" />}
          </div>
          <h2 className="text-[15px] font-semibold text-[#f1f3f8] truncate">
            {isFly ? t.playMatchFly : t.playMatchSf}
          </h2>
        </div>

        <span
          className={`text-xs font-medium px-2.5 py-1 rounded-full shrink-0 ${
            isFly
              ? 'bg-[rgba(251,113,133,0.15)] text-[#fda4af]'
              : 'bg-[rgba(56,189,248,0.14)] text-[#7dd3fc]'
          }`}
        >
          {isFly ? '65k SNN' : 'NNUE Master'}
        </span>
      </div>

      {/* Opponent Switcher */}
      <div
        role="tablist"
        aria-label={t.playOpponentAria}
        className="surface-well grid grid-cols-2 gap-1 p-1"
      >
        <button
          type="button"
          role="tab"
          aria-selected={isFly}
          onClick={() => onSetOpponentType('fly')}
          title={t.coachFlyTitle}
          className={`ui-control h-9 px-3 rounded-lg flex items-center justify-center gap-2 text-[13px] font-semibold cursor-pointer ${
            isFly
              ? 'bg-[rgba(251,113,133,0.18)] text-[#fda4af]'
              : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
          }`}
        >
          <Brain className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span className="truncate">{t.flySnnShort}</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={!isFly}
          onClick={() => onSetOpponentType('stockfish')}
          title={t.coachStockfishTitle}
          className={`ui-control h-9 px-3 rounded-lg flex items-center justify-center gap-2 text-[13px] font-semibold cursor-pointer ${
            !isFly
              ? 'bg-[rgba(56,189,248,0.18)] text-[#7dd3fc]'
              : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
          }`}
        >
          <Crown className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span className="truncate">Stockfish 16.1</span>
        </button>
      </div>

      {/* Status Card */}
      <div className="surface-card px-3.5 py-2.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <span
            aria-hidden="true"
            className={`w-2.5 h-2.5 rounded-full shrink-0 ${
              isFlyThinking
                ? isFly
                  ? 'bg-[#fb7185] animate-ping'
                  : 'bg-[#38bdf8] animate-ping'
                : 'bg-[#3dd69e]'
            }`}
          />
          <div className="flex flex-col min-w-0">
            <span className="text-[13px] font-semibold text-[#f1f3f8] truncate">
              {isFlyThinking
                ? isFly
                  ? t.playThinkingFly
                  : t.playThinkingSf
                : t.playYourTurn}
            </span>
            <span className="text-xs text-[#929cb0] tnum truncate">
              {isFly ? t.playConnDepth(depth) : t.playSfDepth(depth)}
            </span>
          </div>
        </div>

        {isFlyThinking && (
          <span
            className={`text-xs font-medium shrink-0 ${
              isFly ? 'text-[#fda4af]' : 'text-[#7dd3fc]'
            }`}
          >
            {t.playThinkingBadge}
          </span>
        )}
      </div>

      {/* Color & Difficulty */}
      <div className="grid grid-cols-2 gap-2.5">
        <div className="flex flex-col gap-1.5">
          <span className="text-xs font-medium text-[#bcc4d4]">{t.playYourColor}</span>
          <div className="surface-well grid grid-cols-2 gap-1 p-1">
            <button
              type="button"
              onClick={() => onSetPlayerColor('w')}
              aria-pressed={playerColor === 'w'}
              className={`ui-control h-8 rounded-lg text-xs font-semibold cursor-pointer ${
                playerColor === 'w'
                  ? 'bg-[#f1f3f8] text-[#0c0e13]'
                  : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
              }`}
            >
              {t.playWhite}
            </button>
            <button
              type="button"
              onClick={() => onSetPlayerColor('b')}
              aria-pressed={playerColor === 'b'}
              className={`ui-control h-8 rounded-lg text-xs font-semibold cursor-pointer ${
                playerColor === 'b'
                  ? 'bg-[#2a3040] text-[#f1f3f8]'
                  : 'text-[#bcc4d4] hover:text-[#f1f3f8] hover:bg-white/[0.05]'
              }`}
            >
              {t.playBlack}
            </button>
          </div>
        </div>

        <div className="flex flex-col gap-1.5">
          <label htmlFor="play-depth-select" className="text-xs font-medium text-[#bcc4d4]">
            {t.playDifficulty}
          </label>
          <select
            id="play-depth-select"
            value={depth}
            onChange={(e) => onSetDepth(parseInt(e.target.value, 10))}
            className="ui-field h-10 w-full rounded-xl px-3 text-[13px] font-medium tnum cursor-pointer"
          >
            <option value={1}>{t.playDepth1}</option>
            <option value={2}>{t.playDepth2}</option>
            <option value={3}>{t.playDepth3}</option>
            <option value={4}>{t.playDepth4}</option>
            <option value={5}>{t.playDepth5}</option>
          </select>
        </div>
      </div>

      {/* Move History */}
      <div className="flex flex-col gap-1.5">
        <span className="text-xs font-semibold text-[#bcc4d4]">{t.playHistory}</span>
        <div className="surface-well h-[126px] overflow-y-auto p-2.5 font-mono text-[13px] text-[#f1f3f8] select-text">
          {historyMoves.length === 0 ? (
            <span className="font-sans text-xs text-[#929cb0]">
              {t.playHistoryEmpty}
            </span>
          ) : (
            <div className="grid grid-cols-2 gap-x-3 gap-y-1">
              {historyMoves.map((m, idx) => (
                <div
                  key={idx}
                  className="flex items-center gap-1.5 py-0.5 px-1.5 rounded-md hover:bg-white/[0.05] tnum"
                >
                  <span className="text-[#929cb0] font-medium">{Math.floor(idx / 2) + 1}.</span>
                  <span className="font-semibold text-[#f1f3f8]">{m}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Game Result Banner */}
      {gameResult && (
        <div className="px-3.5 py-2.5 rounded-xl bg-[rgba(52,211,153,0.16)] text-center text-[13px] font-semibold text-[#6ee7b7]">
          {gameResult}
        </div>
      )}

      {/* Actions */}
      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={onResetGame}
          className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-[13px] font-medium text-[#f1f3f8] cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5 text-[#bcc4d4]" aria-hidden="true" />
          <span>{t.playNewGame}</span>
        </button>

        <button
          type="button"
          onClick={onResign}
          disabled={Boolean(gameResult) || isFlyThinking}
          className={`ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 text-[13px] font-semibold ${
            gameResult || isFlyThinking
              ? 'bg-white/[0.04] text-[#929cb0] cursor-not-allowed opacity-60'
              : 'bg-[rgba(251,113,133,0.15)] hover:bg-[rgba(251,113,133,0.23)] text-[#fda4af] cursor-pointer'
          }`}
        >
          <Flag className="w-3.5 h-3.5" aria-hidden="true" />
          <span>{t.playResign}</span>
        </button>
      </div>
    </div>
  );
};
