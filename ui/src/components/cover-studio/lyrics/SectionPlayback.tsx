// A section's playback popup (Prepare's Fix structure strip and the Build
// page's source bar), and a player for pages without the lead-sheet panel:
// the score's bars through abcjs's synth, or the recording at the same bars
// by the score's own clock (approximate, one bar early).

import React from 'react';
import { Square } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Toggle } from '@/components/shared/controls/Toggle';
import { AnchoredPopover } from '@/components/shared/overlays/AnchoredPopover';

const btn =
  'rounded-md border border-zinc-300 dark:border-white/10 px-2 py-1 text-xs text-zinc-700 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-white/5 disabled:opacity-40';

interface PopupProps {
  /** The section element the popup follows. */
  anchorRef: React.RefObject<HTMLElement | null>;
  onClose: () => void;
  name: string;
  onHearScore: () => void;
  onHearRecording: () => void;
  recordingDisabled: boolean;
  recordingTitle: string;
  /** Something is sounding, so Stop is live. */
  playing: boolean;
  onStop: () => void;
  loop: boolean;
  onLoop: (loop: boolean) => void;
  onMouseEnter: () => void;
  onMouseLeave: () => void;
}

export const SectionPlayPopup: React.FC<PopupProps> = (p) => {
  const { t } = useTranslation();
  return (
    <AnchoredPopover
      anchorRef={p.anchorRef}
      open
      onClose={p.onClose}
      offset={4}
      onPanelMouseEnter={p.onMouseEnter}
      onPanelMouseLeave={p.onMouseLeave}
      className="w-64 p-2 text-xs text-zinc-700 dark:text-zinc-200"
    >
      <div role="dialog" aria-label={p.name} className="space-y-2">
        <p className="font-medium">{p.name}</p>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className={btn} onClick={p.onHearScore}>
            {t('cover.prepare.structure.hearScore')}
          </button>
          <button
            type="button"
            className={btn}
            disabled={p.recordingDisabled}
            onClick={p.onHearRecording}
            data-tooltip={p.recordingTitle}
          >
            {t('cover.prepare.structure.hearRecording')}
          </button>
          <button
            type="button"
            className={btn}
            disabled={!p.playing}
            onClick={p.onStop}
            data-tooltip={t('cover.prepare.structure.stop')}
            aria-label={t('cover.prepare.structure.stop')}
          >
            <Square className="h-3 w-3" />
          </button>
          <Toggle
            size="sm"
            accent="cyan"
            checked={p.loop}
            onChange={p.onLoop}
            label={t('cover.prepare.structure.loop')}
            info={t('cover.prepare.structure.loopInfo')}
          />
        </div>
        <p className="text-[11px] text-zinc-500">{t('cover.prepare.structure.approx')}</p>
      </div>
    </AnchoredPopover>
  );
};
