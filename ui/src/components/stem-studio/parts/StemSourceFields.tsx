import React from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';

interface StemSourceFieldsProps {
  style: string;
  lyrics: string;
  onStyleChange: (value: string) => void;
  onLyricsChange: (value: string) => void;
}

export const StemSourceFields: React.FC<StemSourceFieldsProps> = ({
  style,
  lyrics,
  onStyleChange,
  onLyricsChange,
}) => {
  const { t } = useTranslation();
  return (
    <div className="border-t border-zinc-200 dark:border-white/5 pt-3">
      <details>
        <summary className="text-xs text-zinc-500 cursor-pointer font-medium">
          {t('stem.optionalStyleLyrics')}
        </summary>
        <div className="flex flex-col gap-2 mt-2.5">
          <ParamLabel
            label={t('stem.styleHint')}
            info={t(
              'stem.styleHintInfo',
              'Optional free-text caption that steers the Extract render, e.g. genre, instrumentation, mood. Only used in Extract mode; SuperSep ignores it. Leave blank to let the model infer the style from the mix alone.',
            )}
            className="text-[11px] font-semibold text-zinc-500 uppercase tracking-wider"
          />
          <input
            type="text"
            value={style}
            onChange={(e) => onStyleChange(e.target.value)}
            placeholder="e.g. indie rock, distorted guitar, raw vocals"
            className="px-2.5 py-2 rounded-md border border-white/[0.08] bg-white/[0.04] text-zinc-700 dark:text-zinc-300 text-xs outline-none focus:border-purple-500/40 transition-colors"
          />
          <ParamLabel
            label={t('stem.lyrics')}
            info={t(
              'stem.lyricsInfo',
              'Optional lyrics text pasted in to steer the Extract vocals track. Only applies when the vocals track is selected; feeding lyrics to other tracks pulls the lead vocal into that track instead. Leave blank if extracting without lyric guidance.',
            )}
            className="text-[11px] font-semibold text-zinc-500 uppercase tracking-wider"
          />
          <textarea
            value={lyrics}
            onChange={(e) => onLyricsChange(e.target.value)}
            placeholder="Paste lyrics here to improve vocal extraction..."
            className="px-2.5 py-2 rounded-md border border-white/[0.08] bg-white/[0.04] text-zinc-700 dark:text-zinc-300 text-xs outline-none resize-y font-[inherit] focus:border-purple-500/40 transition-colors"
            rows={4}
          />
        </div>
      </details>
    </div>
  );
};
