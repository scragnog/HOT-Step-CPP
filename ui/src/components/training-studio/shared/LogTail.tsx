// LogTail.tsx — the "Show training log (last 100 lines)" disclosure.
//
// Copied into the Heartmula, AITK and MM3 cards; each was the same `<details>`
// over the same `<pre>`, down to the "last 100" slice. Only the lines differ,
// so the markup and the slice live here. The open state stays optional: a card
// that remembers whether the log was open passes `open` + `onToggle`, and a
// card that does not leaves it to the element (a reload then starts closed,
// which is the cheaper default for a log nobody is reading).

import React from 'react';
import { useTranslation } from 'react-i18next';

export const LogTail: React.FC<{
  /** The whole log; the tail shown is the last 100 lines. */
  lines: readonly string[];
  /** Controlled open state. Omit both to let `<details>` own it. */
  open?: boolean;
  onToggle?: (open: boolean) => void;
}> = ({ lines, open, onToggle }) => {
  const { t } = useTranslation();
  const tail = lines.slice(-100);
  if (tail.length === 0) return null;

  return (
    <details
      className="mt-2"
      open={open}
      onToggle={onToggle ? (event) => onToggle(event.currentTarget.open) : undefined}
    >
      <summary className="cursor-pointer text-[11px] text-zinc-600 dark:text-zinc-400">
        {t('trainingStudio.yue2.method.showLogs', 'Show training log (last 100 lines)')}
      </summary>
      <pre className="mt-2 max-h-40 overflow-auto rounded-lg bg-zinc-950 p-2 text-[10px] leading-4 text-zinc-300 whitespace-pre-wrap">
        {tail.join('\n')}
      </pre>
    </details>
  );
};
