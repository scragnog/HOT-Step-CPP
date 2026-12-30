import React from 'react';
import { useTranslation } from 'react-i18next';
import { useQuery } from '@tanstack/react-query';
import { AudioLines, X } from 'lucide-react';
import { songOptions } from '@/queries/shell-queue/songs';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { flashCodeFrames } from '@/components/details/songFacts';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';

/** YuE2 renders a Flash song's music tokens (Render with YuE2: same music). */
export const FlashCodesChip: React.FC<{ songId: string; onClear: () => void }> = ({ songId, onClear }) => {
  const { t } = useTranslation();
  // Build by section hides the one-shot form without unmounting it.
  const chip = React.useRef<HTMLDivElement>(null);
  React.useLayoutEffect(() => {
    const element = chip.current!;
    const sync = () => useGlobalParamsStore.setState({ flashCodesActive: element.offsetParent !== null });
    sync();
    const observer = new ResizeObserver(sync);
    observer.observe(element);
    return () => {
      observer.disconnect();
      useGlobalParamsStore.setState({ flashCodesActive: false });
    };
  }, []);
  const { data, isError } = useQuery(songOptions(songId));
  const song = data?.song;
  const seconds = song ? Math.round(flashCodeFrames(song) / 25) : 0;
  const label = isError || (song && !seconds)
    ? t('createPanel.flashCodesMissing', 'Flash codes: the song is gone or has none')
    : t('createPanel.flashCodesFrom', 'Codes from {{title}}, {{seconds}} s', { title: song?.title ?? '…', seconds });
  return <div ref={chip} className="flex items-center gap-2 rounded-xl border border-sky-500/40 bg-sky-500/10 px-3 py-2">
    <AudioLines size={14} className="shrink-0 text-sky-500" />
    <ParamLabel label={label} className="text-xs font-medium truncate"
      info={t('createPanel.flashCodesInfo', 'YuE2 renders the music tokens of a Flash song: the same notes, structure and timing, with YuE2\'s sound. Style and lyrics still steer the sound. The composer samples nothing, so its controls are off. Clear this to compose as usual.')} />
    <button type="button" onClick={onClear} aria-label={t('createPanel.flashCodesClear', 'Clear Flash codes')}
      className="ml-auto rounded p-0.5 text-zinc-500 hover:bg-white/10 hover:text-zinc-200"><X size={14} /></button>
  </div>;
};
