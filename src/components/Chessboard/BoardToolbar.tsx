import React from 'react';
import { Undo2, RotateCcw, FlipVertical } from 'lucide-react';
import { useI18n } from '../../i18n';

interface BoardToolbarProps {
  onUndo: () => void;
  onReset: () => void;
  onFlip: () => void;
  canUndo: boolean;
  isFlipped: boolean;
  turn?: 'w' | 'b';
  disabled?: boolean;
}

export const BoardToolbar: React.FC<BoardToolbarProps> = ({
  onUndo,
  onReset,
  onFlip,
  canUndo,
  isFlipped,
  turn = 'w',
  disabled = false,
}) => {
  const { t } = useI18n();
  const undoDisabled = disabled || !canUndo;
  return (
    <div
      className="surface-panel flex items-center justify-between w-full max-w-[min(calc(100vh-152px),calc(100vw-510px),680px)] xl:max-w-[min(calc(100vh-152px),720px)] 2xl:max-w-[min(calc(100vh-152px),760px)] px-2.5 py-2 mt-3 gap-2 select-none"
      style={{ border: 'none' }}
    >
      <div className="flex items-center gap-2 min-w-0">
        <button
          type="button"
          onClick={onUndo}
          disabled={undoDisabled}
          title={t.toolbarUndoTitle}
          className={`ui-control h-9 px-3.5 rounded-xl flex items-center gap-2 text-[13px] font-semibold ${
            !undoDisabled
              ? 'bg-[rgba(52,211,153,0.16)] hover:bg-[rgba(52,211,153,0.24)] text-[#6ee7b7] cursor-pointer'
              : 'bg-white/[0.04] text-[#929cb0] cursor-not-allowed opacity-60'
          }`}
        >
          <Undo2 className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>{t.toolbarUndo}</span>
        </button>

        <button
          type="button"
          onClick={onReset}
          disabled={disabled}
          title={t.toolbarResetTitle}
          className={`ui-control h-9 px-3.5 rounded-xl flex items-center gap-2 text-[13px] font-medium ${
            !disabled
              ? 'bg-white/[0.06] hover:bg-white/[0.11] text-[#f1f3f8] cursor-pointer'
              : 'bg-white/[0.04] text-[#929cb0] cursor-not-allowed opacity-60'
          }`}
        >
          <RotateCcw className="w-4 h-4 text-[#bcc4d4] shrink-0" aria-hidden="true" />
          <span>{t.toolbarReset}</span>
        </button>
      </div>

      <div className="flex items-center gap-2.5 shrink-0">
        <div className="hidden sm:flex items-center gap-2 px-2 text-xs font-medium text-[#bcc4d4]">
          <span
            aria-hidden="true"
            className={`w-2.5 h-2.5 rounded-full ${
              turn === 'w' ? 'bg-[#f1f3f8]' : 'bg-[#3f475f] ring-1 ring-[#929cb0]'
            }`}
          />
          <span>{turn === 'w' ? t.toolbarWhiteTurn : t.toolbarBlackTurn}</span>
        </div>

        <button
          type="button"
          onClick={onFlip}
          title={t.toolbarFlipTitle}
          className="ui-control h-9 px-3.5 rounded-xl flex items-center gap-2 bg-white/[0.06] hover:bg-white/[0.11] text-[13px] font-medium text-[#f1f3f8] cursor-pointer"
        >
          <FlipVertical className="w-4 h-4 text-[#6ee7b7] shrink-0" aria-hidden="true" />
          <span>{isFlipped ? t.toolbarBlackView : t.toolbarWhiteView}</span>
        </button>
      </div>
    </div>
  );
};
