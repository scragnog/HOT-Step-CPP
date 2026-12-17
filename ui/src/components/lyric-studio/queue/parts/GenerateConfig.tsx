/**
 * GenerateConfig.tsx — the "Generate Lyrics" mode's settings strip.
 *
 * Split out of `QueuePanel.tsx`. The count/fill-target pair,
 * the no-think switch and the "hide profiles with N generations" filter are the
 * whole mode; the panel keeps the profile list and the queue call.
 */

import React from 'react';
import { Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Toggle } from '@/components/shared/controls/Toggle';

export interface GenerateConfigProps {
  fillMode: boolean;
  onFillMode: (value: boolean) => void;
  fillTarget: number;
  onFillTarget: (value: number) => void;
  count: number;
  onCount: (value: number) => void;
  noThink: boolean;
  onNoThink: (value: boolean) => void;
  threshold: string;
  onThreshold: (value: string) => void;
  countsLoading: boolean;
}

export const GenerateConfig: React.FC<GenerateConfigProps> = ({
  fillMode,
  onFillMode,
  fillTarget,
  onFillTarget,
  count,
  onCount,
  noThink,
  onNoThink,
  threshold,
  onThreshold,
  countsLoading,
}) => {
  const { t } = useTranslation();
  return (
    <div className="px-6 py-2 space-y-2">
      <div className="flex items-center gap-3">
        <Toggle
          accent="pink"
          checked={fillMode}
          onChange={onFillMode}
          label={t('lyric.fillToTarget')}
          info={t('lyric.fillToTargetInfo')}
          className="cursor-pointer select-none"
        />
        {fillMode ? (
          <>
            <input
              type="number"
              min={1}
              max={100}
              value={fillTarget}
              onChange={(e) =>
                onFillTarget(Math.max(1, Math.min(100, parseInt(e.target.value) || 1)))
              }
              className="w-16 px-2 py-1 rounded-lg bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-white text-center focus:outline-none focus:border-green-500/50"
            />
          </>
        ) : (
          <>
            <span className="text-xs text-zinc-600 dark:text-zinc-400">{t('lyric.perProfile')}</span>
            <input
              type="number"
              min={1}
              max={20}
              value={count}
              onChange={(e) => onCount(Math.max(1, Math.min(20, parseInt(e.target.value) || 1)))}
              className="w-16 px-2 py-1 rounded-lg bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-white text-center focus:outline-none focus:border-green-500/50"
            />
          </>
        )}
      </div>
      <div className="flex items-center gap-3">
        <Toggle
          accent="pink"
          checked={noThink}
          onChange={onNoThink}
          label={t('lyric.noThinking')}
          info={t('lyric.generateNoThinkHint')}
          className="cursor-pointer select-none"
        />
      </div>
      <div className="flex items-center gap-3">
        <span className="text-xs text-zinc-600 dark:text-zinc-400">
          {t('lyric.hideProfilesWith')}
        </span>
        <input
          type="number"
          min={0}
          value={threshold}
          onChange={(e) => onThreshold(e.target.value)}
          placeholder="—"
          className="w-16 px-2 py-1 rounded-lg bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-white text-center focus:outline-none focus:border-green-500/50 placeholder-zinc-400 dark:placeholder-zinc-600"
        />
        <span className="text-xs text-zinc-600 dark:text-zinc-400">{t('lyric.existingGens')}</span>
        {threshold.trim() !== '' && (
          <button
            onClick={() => onThreshold('')}
            className="text-[10px] text-zinc-500 hover:text-zinc-700 dark:text-zinc-300 transition-colors"
          >
            {t('lyric.clear')}
          </button>
        )}
        {countsLoading && <Loader2 className="w-3 h-3 animate-spin text-zinc-500" />}
      </div>
    </div>
  );
};
