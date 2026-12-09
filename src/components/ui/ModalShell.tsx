import React, { useEffect, useRef } from 'react';
import { X } from 'lucide-react';
import { useI18n } from '../../i18n';

interface ModalShellProps {
  isOpen: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  icon?: React.ReactNode;
  children: React.ReactNode;
  footerActions?: React.ReactNode;
  maxWidthClass?: string;
  bodyClassName?: string;
  hideHeader?: boolean;
}

export const ModalShell: React.FC<ModalShellProps> = ({
  isOpen,
  onClose,
  title,
  subtitle,
  icon,
  children,
  footerActions,
  maxWidthClass = 'max-w-[90vw] sm:max-w-[780px]',
  bodyClassName = 'p-6 overflow-y-auto flex-1 min-h-0 space-y-4',
  hideHeader = false,
}) => {
  const { t } = useI18n();
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!isOpen) return;
    const previousFocus = document.activeElement as HTMLElement | null;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);

    // Move keyboard focus inside the modal cleanly
    const frame = requestAnimationFrame(() => {
      containerRef.current?.focus();
    });

    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('keydown', handleKeyDown);
      previousFocus?.focus?.();
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/65 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={title}
    >
      <div
        ref={containerRef}
        tabIndex={-1}
        className={`w-full ${maxWidthClass} rounded-2xl bg-[#13161e] flex flex-col overflow-hidden max-h-[85vh] text-[#f1f3f8] shadow-[0_24px_64px_rgba(0,0,0,0.6)] focus:outline-none`}
        style={{ border: 'none' }}
        onClick={(e) => e.stopPropagation()}
      >
        {!hideHeader && (
          <div className="px-6 py-4 flex items-center justify-between bg-[#1a1e28] flex-shrink-0 gap-4">
            <div className="flex items-center gap-3 min-w-0">
              {icon && (
                <div className="w-9 h-9 rounded-xl bg-white/[0.06] flex items-center justify-center shrink-0">
                  {icon}
                </div>
              )}
              <div className="min-w-0">
                <h2 className="text-base font-semibold text-[#f1f3f8] tracking-tight leading-snug truncate">
                  {title}
                </h2>
                {subtitle && (
                  <p className="text-xs text-[#bcc4d4] leading-snug mt-0.5 truncate">
                    {subtitle}
                  </p>
                )}
              </div>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="ui-control w-9 h-9 rounded-xl flex items-center justify-center bg-white/[0.06] hover:bg-white/[0.12] text-[#bcc4d4] hover:text-white shrink-0 cursor-pointer"
              aria-label={t.modalCloseAria}
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        <div className={bodyClassName}>{children}</div>

        {footerActions && (
          <div className="px-6 py-3.5 flex items-center justify-end gap-2.5 bg-[#1a1e28] flex-shrink-0">
            {footerActions}
          </div>
        )}
      </div>
    </div>
  );
};
