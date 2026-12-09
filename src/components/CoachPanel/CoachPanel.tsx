import React, { useEffect, useState } from 'react';
import { CoachAnalysis, EngineType } from '../../types/chess';
import { ArrowRight, RotateCcw, FlipVertical, Brain, Copy, Check, Crown } from 'lucide-react';
import { useI18n } from '../../i18n';

interface CoachPanelProps {
  analysis: CoachAnalysis | null;
  engineType: EngineType;
  onSetEngineType: (type: EngineType) => void;
  onExecuteMove: (from: string, to: string) => void;
  onResetBoard: () => void;
  onFlipBoard: () => void;
  onLoadFen: (fen: string) => void;
  currentFen: string;
  isFlipped: boolean;
}

export const CoachPanel: React.FC<CoachPanelProps> = ({
  analysis,
  engineType,
  onSetEngineType,
  onExecuteMove,
  onResetBoard,
  onFlipBoard,
  onLoadFen,
  currentFen,
  isFlipped,
}) => {
  const { t, locale } = useI18n();
  const [fenDraft, setFenDraft] = useState(currentFen);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setFenDraft(currentFen);
  }, [currentFen]);

  const evalCp = analysis?.eval_centipawns ?? 0;
  const winProb = analysis?.win_probability ?? 0.5;
  const barPercent = Math.min(95, Math.max(5, (evalCp / 1000 + 0.5) * 100));
  const isFly = engineType === 'fly';
  const fenEdited = fenDraft.trim() !== currentFen.trim() && fenDraft.trim().length > 0;

  const handleCopyFen = () => {
    navigator.clipboard.writeText(currentFen);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="surface-panel p-3.5 flex flex-col gap-2.5 w-full" style={{ border: 'none' }}>
      {/* Header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <div
            className={`w-8 h-8 rounded-xl flex items-center justify-center shrink-0 ${
              isFly ? 'bg-[rgba(52,211,153,0.14)] text-[#6ee7b7]' : 'bg-[rgba(56,189,248,0.14)] text-[#7dd3fc]'
            }`}
          >
            {isFly ? <Brain className="w-4 h-4" aria-hidden="true" /> : <Crown className="w-4 h-4" aria-hidden="true" />}
          </div>
          <h2 className="text-[15px] font-semibold text-[#f1f3f8] truncate">
            {t.coachTitle}
          </h2>
        </div>

        <span
          className={`text-xs font-medium px-2.5 py-1 rounded-full shrink-0 ${
            isFly
              ? 'bg-[rgba(52,211,153,0.14)] text-[#6ee7b7]'
              : 'bg-[rgba(56,189,248,0.14)] text-[#7dd3fc]'
          }`}
        >
          {isFly ? t.flySnnShort : 'Stockfish 16.1'}
        </span>
      </div>

      {/* Engine Segmented Track */}
      <div
        role="tablist"
        aria-label={t.coachEngineAria}
        className="surface-well grid grid-cols-2 gap-1 p-1"
      >
        <button
          type="button"
          role="tab"
          aria-selected={isFly}
          onClick={() => onSetEngineType('fly')}
          title={t.coachFlyTitle}
          className={`ui-control h-9 px-3 rounded-lg flex items-center justify-center gap-2 text-[13px] font-semibold cursor-pointer ${
            isFly
              ? 'bg-[rgba(52,211,153,0.18)] text-[#6ee7b7]'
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
          onClick={() => onSetEngineType('stockfish')}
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

      {/* Eval Bar */}
      <div className="surface-card p-2.5 flex flex-col gap-1.5">
        <div className="flex justify-between items-center text-[13px]">
          <span className="text-[#bcc4d4]">
            {t.coachEval}{' '}
            <strong
              className={`font-mono font-bold text-sm tnum ${
                isFly ? 'text-[#6ee7b7]' : 'text-[#7dd3fc]'
              }`}
            >
              {evalCp >= 0 ? `+${(evalCp / 100).toFixed(2)}` : (evalCp / 100).toFixed(2)}
            </strong>
          </span>
          <span className="text-[#bcc4d4]">
            {t.coachWinChance}{' '}
            <strong className="font-mono font-bold text-[#f1f3f8] tnum">{(winProb * 100).toFixed(0)}%</strong>
          </span>
        </div>

        <div className="relative w-full h-2 surface-well rounded-full overflow-hidden">
          <div
            className={`h-full origin-left transition-transform duration-300 rounded-full ${
              isFly ? 'bg-[#3dd69e]' : 'bg-[#38bdf8]'
            }`}
            style={{ transform: `scaleX(${barPercent / 100})` }}
          />
        </div>
      </div>

      {/* Candidate Moves */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold text-[#bcc4d4]">
            {isFly ? t.coachFlyMoves : t.coachSfMoves}
          </span>
          {analysis && (
            <span className="text-xs font-mono text-[#929cb0] tnum">
              d{analysis.depth} · {analysis.nodes.toLocaleString(locale)} {t.coachNodesSuffix}
            </span>
          )}
        </div>

        <div className="flex flex-col gap-1.5 min-h-[112px]">
          {analysis && analysis.candidates.length > 0 ? (
            analysis.candidates.map((cand, idx) => {
              const badgeColors = {
                green: isFly
                  ? 'bg-[rgba(52,211,153,0.14)] hover:bg-[rgba(52,211,153,0.22)] text-[#f1f3f8]'
                  : 'bg-[rgba(56,189,248,0.14)] hover:bg-[rgba(56,189,248,0.22)] text-[#f1f3f8]',
                blue: 'bg-[rgba(129,140,248,0.13)] hover:bg-[rgba(129,140,248,0.21)] text-[#f1f3f8]',
                yellow: 'bg-[rgba(251,191,36,0.12)] hover:bg-[rgba(251,191,36,0.20)] text-[#f1f3f8]',
              };

              return (
                <button
                  type="button"
                  key={cand.uci}
                  onClick={() => onExecuteMove(cand.from, cand.to)}
                  className={`ui-control h-10 px-3 rounded-xl flex items-center justify-between text-[13px] cursor-pointer ${
                    badgeColors[cand.color_tag] || badgeColors.green
                  }`}
                >
                  <div className="flex items-center gap-2.5">
                    <span className="font-mono text-xs font-semibold text-[#929cb0] tnum">
                      #{idx + 1}
                    </span>
                    <span className="font-mono font-bold text-[15px] text-[#f1f3f8] tracking-wide">
                      {cand.uci}
                    </span>
                    {cand.is_best && (
                      <span
                        className={`text-xs px-2 py-0.5 rounded-full font-semibold ${
                          isFly
                            ? 'bg-[rgba(52,211,153,0.22)] text-[#6ee7b7]'
                            : 'bg-[rgba(56,189,248,0.22)] text-[#7dd3fc]'
                        }`}
                      >
                        {t.coachTopBadge}
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    <span className="font-mono font-bold text-[#f1f3f8] text-xs tnum">
                      {cand.score_cp >= 0
                        ? `+${(cand.score_cp / 100).toFixed(2)}`
                        : (cand.score_cp / 100).toFixed(2)}
                    </span>
                    <ArrowRight className="w-4 h-4 text-[#bcc4d4]" aria-hidden="true" />
                  </div>
                </button>
              );
            })
          ) : (
            <div className="surface-well flex items-center justify-center h-[112px] px-4 text-center text-xs text-[#929cb0]">
              {analysis?.is_game_over
                ? `${t.coachGameOver} ${analysis.game_result}`
                : isFly
                ? t.coachThinkingFly
                : t.coachThinkingSf}
            </div>
          )}
        </div>
      </div>

      {/* Action Buttons */}
      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={onResetBoard}
          className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-[13px] font-medium text-[#f1f3f8] cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5 text-[#bcc4d4]" aria-hidden="true" />
          <span>{t.coachResetBoard}</span>
        </button>

        <button
          type="button"
          onClick={onFlipBoard}
          className="ui-control h-9 px-3 rounded-xl flex items-center justify-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-[13px] font-medium text-[#f1f3f8] cursor-pointer"
        >
          <FlipVertical className="w-3.5 h-3.5 text-[#6ee7b7]" aria-hidden="true" />
          <span>{isFlipped ? t.coachViewBlack : t.coachViewWhite}</span>
        </button>
      </div>

      {/* FEN Field & Loader */}
      <div className="flex flex-col gap-1.5">
        <div className="flex justify-between items-center text-xs">
          <label htmlFor="coach-fen-input" className="font-medium text-[#bcc4d4]">
            {t.coachFenLabel}
          </label>
          <div className="flex items-center gap-1.5">
            {fenEdited && (
              <button
                type="button"
                onClick={() => onLoadFen(fenDraft.trim())}
                className="ui-control h-8 px-2.5 rounded-lg bg-[rgba(52,211,153,0.18)] hover:bg-[rgba(52,211,153,0.26)] text-[#6ee7b7] font-semibold text-xs cursor-pointer"
              >
                {t.coachApply}
              </button>
            )}
            <button
              type="button"
              onClick={handleCopyFen}
              className="ui-control h-8 px-2.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.11] text-[#bcc4d4] hover:text-[#f1f3f8] flex items-center gap-1 text-xs font-medium cursor-pointer"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-[#6ee7b7]" aria-hidden="true" />
                  <span>{t.coachCopied}</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{t.coachCopy}</span>
                </>
              )}
            </button>
          </div>
        </div>
        <input
          id="coach-fen-input"
          type="text"
          value={fenDraft}
          onChange={(e) => setFenDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && fenEdited) {
              onLoadFen(fenDraft.trim());
            }
          }}
          className="ui-field w-full h-9 rounded-xl px-3 text-xs font-mono text-[#f1f3f8] truncate"
        />
      </div>
    </div>
  );
};
