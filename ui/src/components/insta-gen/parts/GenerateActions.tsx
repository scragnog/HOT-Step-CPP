// GenerateActions.tsx — the one button at the bottom of the panel, in the three
// shapes the panel can be in: preparing the preview, asking for the preview, or
// submitting the render directly.
//
// Split out of `InstaGenPanel.tsx`.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { Bot, Music, Sparkles } from 'lucide-react';

import type { InstaPhase, LyricMode } from '../hooks/useInstaPreview';

export type GenerateActionsProps = {
  phase: InstaPhase;
  lyricMode: LyricMode;
  previewEnabled: boolean;
  canSubmit: boolean;
  inspireProgress: string;
  activePreviewJob: string | null;
  onInspire: () => void;
  onDirectGenerate: () => void;
  onCancelPreview: () => void;
};

export const GenerateActions: React.FC<GenerateActionsProps> = (p) => {
  const { t } = useTranslation();

  if (p.phase === 'inspiring') {
    return (
      <div className="space-y-2">
        <button
          disabled
          className="w-full py-3 rounded-xl text-sm font-semibold text-white bg-gradient-to-r from-pink-500 to-rose-500 opacity-80 flex items-center justify-center gap-2"
        >
          <div className="w-4 h-4 rounded-full border-2 border-white/30 border-t-white animate-spin" />
          {p.inspireProgress || t('instaGen.inspireLoading')}
        </button>
        {p.activePreviewJob && (
          <button
            onClick={p.onCancelPreview}
            className="w-full py-2 text-sm text-zinc-400 hover:text-white"
          >
            {t('common.cancel')}
          </button>
        )}
      </div>
    );
  }

  if (p.lyricMode !== 'instrumental' && p.previewEnabled) {
    return (
      <button
        onClick={p.onInspire}
        disabled={!p.canSubmit}
        className="w-full py-3 rounded-xl text-sm font-semibold text-white bg-gradient-to-r from-pink-500 to-rose-500 hover:from-pink-400 hover:to-rose-400 shadow-lg shadow-pink-500/20 hover:shadow-pink-500/30 transition-all duration-200 disabled:opacity-40 disabled:cursor-not-allowed flex items-center justify-center gap-2"
      >
        {p.lyricMode === 'lyrics-ai' ? <Bot size={16} /> : <Sparkles size={16} />}
        {p.lyricMode === 'lyrics-ai' ? 'Generate Lyrics' : t('instaGen.inspire')}
      </button>
    );
  }

  return (
    <button
      onClick={p.onDirectGenerate}
      disabled={!p.canSubmit}
      className="w-full py-3 rounded-xl text-sm font-semibold text-white bg-gradient-to-r from-pink-500 to-rose-500 hover:from-pink-400 hover:to-rose-400 shadow-lg shadow-pink-500/20 hover:shadow-pink-500/30 transition-all duration-200 disabled:opacity-40 disabled:cursor-not-allowed flex items-center justify-center gap-2"
    >
      <Music size={16} />
      {t('instaGen.generate')}
    </button>
  );
};
