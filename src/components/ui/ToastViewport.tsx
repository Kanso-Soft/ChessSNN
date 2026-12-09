import React from 'react';
import { CheckCircle2, AlertCircle, Info, X } from 'lucide-react';
import { useI18n } from '../../i18n';

export interface ToastItem {
  id: number;
  tone: 'success' | 'error' | 'info';
  text: string;
}

interface ToastViewportProps {
  toasts: ToastItem[];
  onDismiss: (id: number) => void;
}

export const ToastViewport: React.FC<ToastViewportProps> = ({ toasts, onDismiss }) => {
  const { t: tr } = useI18n();
  if (toasts.length === 0) return null;

  return (
    <div
      className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 w-[min(420px,90vw)] pointer-events-none"
      aria-live="polite"
    >
      {toasts.map((t) => {
        const styleMap = {
          success: {
            bg: 'bg-[#172822]',
            fg: 'text-[#6ee7b7]',
            icon: <CheckCircle2 className="w-4 h-4 text-[#3dd69e] shrink-0 mt-0.5" />,
          },
          error: {
            bg: 'bg-[#2a171c]',
            fg: 'text-[#fda4af]',
            icon: <AlertCircle className="w-4 h-4 text-[#fb7185] shrink-0 mt-0.5" />,
          },
          info: {
            bg: 'bg-[#172230]',
            fg: 'text-[#7dd3fc]',
            icon: <Info className="w-4 h-4 text-[#38bdf8] shrink-0 mt-0.5" />,
          },
        }[t.tone];

        return (
          <div
            key={t.id}
            className={`pointer-events-auto ${styleMap.bg} rounded-2xl px-4 py-3 shadow-[0_12px_32px_rgba(0,0,0,0.45)] flex items-start gap-3`}
            style={{ border: 'none' }}
          >
            {styleMap.icon}
            <p className="text-[13px] leading-snug text-[#f1f3f8] flex-1 min-w-0 whitespace-pre-line break-words">
              {t.text}
            </p>
            <button
              type="button"
              onClick={() => onDismiss(t.id)}
              aria-label={tr.toastDismissAria}
              className="ui-control w-8 h-8 rounded-lg flex items-center justify-center bg-white/[0.06] hover:bg-white/[0.12] text-[#bcc4d4] hover:text-white shrink-0 -my-1 -mr-1 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
};
