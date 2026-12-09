import React, { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { AlertTriangle, X, FolderOpen } from 'lucide-react';
import { BrainRecoveryNotice } from '../../types/chess';
import { useI18n } from '../../i18n';

/// Startup alert shown when the saved brain could not be read.
export const BrainRecoveryAlert: React.FC = () => {
  const { t, locale } = useI18n();
  const [notice, setNotice] = useState<BrainRecoveryNotice | null>(null);

  useEffect(() => {
    invoke<BrainRecoveryNotice | null>('get_brain_recovery_notice')
      .then(setNotice)
      .catch(() => undefined);
  }, []);

  if (!notice) return null;

  const when = new Date(notice.timestamp_secs * 1000).toLocaleString(locale);
  const kb = (notice.archived_bytes / 1024).toFixed(0);

  const dismiss = async () => {
    try {
      await invoke('dismiss_brain_recovery_notice');
    } catch {
      /* dismissing is best-effort; hiding it locally is enough */
    }
    setNotice(null);
  };

  return (
    <div className="fixed top-16 left-1/2 -translate-x-1/2 z-50 w-[min(680px,92vw)]">
      <div
        role="alert"
        className={`flex items-start gap-3 rounded-2xl p-4 shadow-[0_16px_48px_rgba(0,0,0,0.55)] backdrop-blur-md ${
          notice.archived ? 'bg-[#261f12]/95' : 'bg-[#291519]/95'
        }`}
        style={{ border: 'none' }}
      >
        <div
          className={`w-8 h-8 rounded-xl flex items-center justify-center shrink-0 ${
            notice.archived ? 'bg-[rgba(251,191,36,0.16)] text-[#fcd34d]' : 'bg-[rgba(251,113,133,0.16)] text-[#fda4af]'
          }`}
        >
          <AlertTriangle className="w-4 h-4" aria-hidden="true" />
        </div>

        <div className="flex-1 min-w-0">
          <p className="text-sm font-semibold text-[#f1f3f8]">
            {notice.archived ? t.recoveryTitleArchived : t.recoveryTitleBlocked}
          </p>
          <p className="text-xs leading-relaxed text-[#bcc4d4] mt-1">
            {notice.archived ? (
              <>
                {t.recoveryBodyArchivedBefore}
                <strong>{t.recoveryBodyArchivedStrong}</strong>
                {t.recoveryBodyArchivedAfter}
              </>
            ) : (
              <>
                {t.recoveryBodyBlockedBefore}
                <strong>{t.recoveryBodyBlockedStrong}</strong>
                {t.recoveryBodyBlockedAfter}
              </>
            )}
          </p>
          <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs font-mono text-[#bcc4d4] tnum">
            <span className="flex items-center gap-1.5 min-w-0 truncate">
              <FolderOpen className="w-3.5 h-3.5 shrink-0 text-[#929cb0]" aria-hidden="true" />
              <span className="truncate">{notice.archived_path}</span>
            </span>
            <span>
              {kb} {t.recoveryUnitKb}
            </span>
            <span>{when}</span>
          </div>
          <p className="mt-1.5 text-xs font-mono text-[#fda4af] break-words">
            {notice.error}
          </p>
        </div>

        <button
          type="button"
          onClick={dismiss}
          aria-label={t.recoveryDismissAria}
          className="ui-control shrink-0 w-8 h-8 rounded-xl flex items-center justify-center bg-white/[0.06] hover:bg-white/[0.12] text-[#bcc4d4] hover:text-white cursor-pointer"
        >
          <X className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>
    </div>
  );
};
