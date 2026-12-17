// Yue2ScoreTransforms.tsx — transpose and lyric-align controls in the score preview.

import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';

export function Yue2ScoreTransforms({
  shiftText,
  shiftValid,
  message,
  requestedKey,
  onShiftTextChange,
  onTranspose,
  onToRequestedKey,
  onAlign,
}: {
  shiftText: string;
  shiftValid: boolean;
  message: string;
  requestedKey?: string;
  onShiftTextChange: (value: string) => void;
  onTranspose: () => void;
  onToRequestedKey: () => void;
  onAlign: () => void;
}) {
  const { t } = useTranslation();
  return (
    <>
      <div className="flex flex-wrap items-end gap-2 text-xs">
        <div>
          <ParamLabel
            label={t('createPanel.scoreTranspose', 'Transpose (semitones)')}
            info={t('createPanel.scoreTransposeInfo', 'Shift the score by -12 to +12 semitones.')}
          />
          <input
            aria-label={t('createPanel.scoreTranspose', 'Transpose (semitones)')}
            type="text"
            value={shiftText}
            onChange={(e) => onShiftTextChange(e.target.value)}
            onKeyDown={(e) => {
              const { selectionStart, selectionEnd } = e.currentTarget;
              if (
                (e.key === '-' || e.key === '+') &&
                !e.ctrlKey &&
                !e.metaKey &&
                !e.altKey &&
                shiftText &&
                selectionStart === selectionEnd
              ) {
                e.preventDefault();
                onShiftTextChange(
                  e.key + (shiftText === '0' ? '' : shiftText.replace(/^[+-]/, '')),
                );
              }
            }}
            className="w-16 rounded border border-zinc-300 dark:border-white/10 bg-transparent px-2 py-1"
          />
        </div>
        <button
          className="px-3 py-1 rounded border border-zinc-300 dark:border-white/10"
          disabled={!shiftValid}
          onClick={onTranspose}
        >
          {t('createPanel.scoreApplyTranspose', 'Transpose')}
        </button>
        {requestedKey && (
          <button
            className="px-3 py-1 rounded border border-zinc-300 dark:border-white/10"
            onClick={onToRequestedKey}
          >
            {t('createPanel.scoreToRequestedKey', 'To requested key')}: {requestedKey}
          </button>
        )}
        <button
          className="px-3 py-1 rounded border border-zinc-300 dark:border-white/10"
          onClick={onAlign}
        >
          {t('createPanel.scoreAlign', 'Align lyrics (estimate)')}
        </button>
      </div>
      {message && (
        <p role="status" className="text-xs text-amber-700 dark:text-amber-300">
          {message}
        </p>
      )}
    </>
  );
}
