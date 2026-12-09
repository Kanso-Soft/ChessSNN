import React from 'react';

interface SwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  ariaLabel: string;
  accent?: 'emerald' | 'cyan' | 'violet';
}

export const Switch: React.FC<SwitchProps> = ({
  checked,
  onChange,
  disabled = false,
  ariaLabel,
  accent = 'emerald',
}) => {
  const onBg =
    accent === 'cyan'
      ? 'bg-[#38bdf8]'
      : accent === 'violet'
      ? 'bg-[#a78bfa]'
      : 'bg-[#3dd69e]';

  const thumbOn =
    accent === 'cyan'
      ? 'bg-[#041d2b]'
      : accent === 'violet'
      ? 'bg-[#17092e]'
      : 'bg-[#041f15]';

  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={ariaLabel}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`ui-control relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full p-1 ${
        checked ? onBg : 'bg-[#2a3040]'
      }`}
    >
      <span
        aria-hidden="true"
        data-ui-ignore=""
        className={`pointer-events-none inline-block h-4 w-4 rounded-full shadow-sm transition-transform duration-200 ${
          checked ? `translate-x-5 ${thumbOn}` : 'translate-x-0 bg-[#bcc4d4]'
        }`}
      />
    </button>
  );
};
