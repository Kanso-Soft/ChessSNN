import React from 'react';
import { AlertTriangle } from 'lucide-react';
import { ModalShell } from './ModalShell';
import { useI18n } from '../../i18n';

interface ConfirmDialogProps {
  isOpen: boolean;
  onClose: () => void;
  onConfirm: () => void;
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  tone?: 'danger' | 'caution';
}

export const ConfirmDialog: React.FC<ConfirmDialogProps> = ({
  isOpen,
  onClose,
  onConfirm,
  title,
  message,
  confirmLabel,
  cancelLabel,
  tone = 'danger',
}) => {
  const { t } = useI18n();
  const okText = confirmLabel ?? t.confirmDefaultOk;
  const cancelText = cancelLabel ?? t.confirmDefaultCancel;
  return (
    <ModalShell
      isOpen={isOpen}
      onClose={onClose}
      title={title}
      icon={
        <AlertTriangle
          className={`w-5 h-5 ${tone === 'danger' ? 'text-[#fda4af]' : 'text-[#fcd34d]'}`}
        />
      }
      maxWidthClass="max-w-[90vw] sm:max-w-[460px]"
      footerActions={
        <>
          <button
            type="button"
            onClick={onClose}
            className="ui-control h-9 px-4 rounded-xl bg-white/[0.07] hover:bg-white/[0.13] text-sm font-medium text-[#f1f3f8] cursor-pointer"
          >
            {cancelText}
          </button>
          <button
            type="button"
            onClick={() => {
              onConfirm();
              onClose();
            }}
            className={`ui-control h-9 px-4 rounded-xl text-sm font-semibold cursor-pointer ${
              tone === 'danger'
                ? 'bg-[#fb7185] hover:bg-[#fda4af] text-[#28050b]'
                : 'bg-[#fbbf24] hover:bg-[#fcd34d] text-[#241602]'
            }`}
          >
            {okText}
          </button>
        </>
      }
    >
      <p className="text-sm text-[#bcc4d4] leading-relaxed">{message}</p>
    </ModalShell>
  );
};
