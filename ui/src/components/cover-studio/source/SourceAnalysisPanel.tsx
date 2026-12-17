import React from 'react';
import { useTranslation } from 'react-i18next';
import { X } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { ALL_KEYS, type AudioAnalysis } from './coverStudioUtils';
import { VOCAL_LANGUAGES } from '@/constants/languages';

interface SourceAnalysisPanelProps {
  yue2Mode: boolean;
  audioTransformMode: boolean;
  fromDataset: boolean;
  analysis: AudioAnalysis;
  scoreDetails?: {
    bpm: number;
    key: string;
    saving: boolean;
    onScale: (by: number) => void;
    onSave: () => void;
  } | null;
  bpmCorrection: number;
  onBpmCorrectionChange: (v: number) => void;
  bpmOverride: number | null;
  onBpmOverrideChange: (v: number | null) => void;
  keyOverride: string | null;
  onKeyOverrideChange: (v: string | null) => void;
  vocalLanguage: string;
  onVocalLanguageChange: (v: string) => void;
}

export function SourceAnalysisPanel({
  yue2Mode,
  audioTransformMode,
  fromDataset,
  analysis,
  scoreDetails,
  bpmCorrection,
  onBpmCorrectionChange,
  bpmOverride,
  onBpmOverrideChange,
  keyOverride,
  onKeyOverrideChange,
  vocalLanguage,
  onVocalLanguageChange,
}: SourceAnalysisPanelProps): React.ReactElement {
  const { t } = useTranslation();
  const correctedBpm =
    bpmOverride != null
      ? bpmOverride
      : analysis?.bpm
        ? Math.round(analysis.bpm * bpmCorrection)
        : null;
  const effectiveKey = keyOverride || analysis?.key || null;
  const bpmIsOverridden = bpmOverride != null;

  return (
    <div className="space-y-2">
      <span className="text-[10px] font-medium text-zinc-500 uppercase">
        {t('cover.analysis')}
      </span>
      <div className="grid grid-cols-2 gap-2">
        <div className="rounded-lg bg-gradient-to-br from-cyan-500/10 to-teal-500/10 border border-cyan-500/20 p-3 text-center">
          <span className="text-[10px] text-zinc-500 block">
            BPM{fromDataset && !bpmIsOverridden ? ' · from dataset' : ''}
          </span>
          <span
            className={`text-lg font-bold ${bpmIsOverridden ? 'text-amber-400' : 'text-cyan-400'}`}
          >
            {correctedBpm ?? analysis.bpm}
          </span>
          {!yue2Mode && !audioTransformMode && (bpmIsOverridden || bpmCorrection !== 1) && (
            <span className="text-[9px] text-zinc-500 block">(detected: {analysis.bpm})</span>
          )}
        </div>
        <div className="rounded-lg bg-gradient-to-br from-teal-500/10 to-emerald-500/10 border border-teal-500/20 p-3 text-center">
          <span className="text-[10px] text-zinc-500 block">
            Key{fromDataset && !keyOverride ? ' · from dataset' : ''}
          </span>
          <span className="text-lg font-bold text-teal-400">{effectiveKey || analysis.key}</span>
          {!yue2Mode && !audioTransformMode && keyOverride && (
            <span className="text-[9px] text-zinc-500 block">(detected: {analysis.key})</span>
          )}
        </div>
      </div>
      {yue2Mode && (
        <div className="space-y-2">
          {scoreDetails && (
            <div className="flex items-center justify-between gap-2 text-xs text-zinc-600 dark:text-zinc-400">
              <span className="flex items-center gap-1">
                Score: {scoreDetails.bpm} BPM
                {[
                  [0.5, '½×', 'Halve'],
                  [2, '2×', 'Double'],
                ].map(([by, label, verb]) => (
                  <button
                    key={label}
                    type="button"
                    onClick={() => scoreDetails.onScale(by as number)}
                    disabled={scoreDetails.saving}
                    data-tooltip={`${verb} the tempo that Save to dataset writes`}
                    className="rounded border border-zinc-300 dark:border-white/10 px-1 text-[10px] disabled:opacity-40"
                  >
                    {label}
                  </button>
                ))}
                · {scoreDetails.key}
              </span>
              <button
                type="button"
                onClick={scoreDetails.onSave}
                disabled={scoreDetails.saving}
                data-tooltip="Replace the dataset song's tempo and key with the score's. The current .txt is kept as a backup."
                className="text-cyan-700 dark:text-cyan-300 disabled:opacity-40"
              >
                {scoreDetails.saving ? 'Saving…' : 'Save to dataset'}
              </button>
            </div>
          )}
          <label className="flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400">
            BPM{' '}
            <input
              type="number"
              min={20}
              max={300}
              value={bpmOverride ?? analysis.bpm}
              onChange={(e) => onBpmOverrideChange(Number(e.target.value) || null)}
              className="w-20 rounded border border-zinc-300 dark:border-white/10 bg-white dark:bg-zinc-800 p-1 text-zinc-900 dark:text-white"
            />
          </label>
          <label className="flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400">
            Key{' '}
            <StyledSelect
              accent="cyan"
              value={keyOverride || analysis.key}
              onChange={(v) => onKeyOverrideChange(v || null)}
              options={ALL_KEYS.map((k) => ({ value: k, label: k }))}
              className="flex-1"
            />
          </label>
        </div>
      )}
      {!yue2Mode && !audioTransformMode && (
        <>
          {/* BPM correction — Essentia sometimes halves or doubles the tempo */}
          <div className="flex items-center gap-2">
            <ParamLabel
              label={t('cover.tempoFix')}
              info={t('cover.tempoFixInfo')}
              className="text-[10px] text-zinc-500 whitespace-nowrap"
            />
            <div className="flex gap-1 flex-1">
              {(
                [
                  { label: '÷2', value: 0.5 },
                  { label: 'Detected', value: 1 },
                  { label: '×2', value: 2 },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.value}
                  onClick={() => {
                    onBpmCorrectionChange(opt.value);
                    onBpmOverrideChange(null);
                  }}
                  className={`flex-1 px-2 py-1 rounded-md text-[10px] font-medium transition-all ${
                    bpmCorrection === opt.value && !bpmIsOverridden
                      ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40'
                      : 'bg-white/5 text-zinc-500 hover:bg-white/10 hover:text-zinc-700 dark:text-zinc-300'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
          {/* Free-text BPM override */}
          <div className="flex items-center gap-2">
            <ParamLabel
              label={t('cover.custom')}
              info={t('cover.customInfo')}
              meta={t('cover.customMeta')}
              className="text-[10px] text-zinc-500 whitespace-nowrap"
            />
            <input
              type="number"
              min={20}
              max={300}
              placeholder={String(
                analysis?.bpm ? Math.round(analysis.bpm * bpmCorrection) : 120,
              )}
              value={bpmOverride ?? ''}
              onChange={(e) => {
                const v = e.target.value.trim();
                onBpmOverrideChange(v ? parseInt(v, 10) || null : null);
              }}
              className={`flex-1 px-2 py-1 rounded-xl bg-zinc-100 dark:bg-zinc-800 border text-xs outline-none transition-colors tabular-nums ${
                bpmIsOverridden
                  ? 'border-amber-500/40 text-amber-300 focus:border-amber-500/60 focus:ring-1 focus:ring-amber-500/20'
                  : 'border-zinc-300 dark:border-white/10 text-zinc-700 dark:text-zinc-300 focus:border-cyan-500/50 focus:ring-1 focus:ring-cyan-500/20'
              }`}
            />
            {bpmIsOverridden && (
              <button
                onClick={() => onBpmOverrideChange(null)}
                className="text-zinc-500 hover:text-red-400 transition-colors"
                aria-label="Clear override" data-tooltip="Clear override"
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </div>
          {/* Key override — Essentia sometimes gets the wrong key */}
          <div className="flex items-center gap-2">
            <ParamLabel
              label={t('cover.keyFix')}
              info={t('cover.keyFixInfo')}
              meta={t('cover.keyFixMeta')}
              className="text-[10px] text-zinc-500 whitespace-nowrap"
            />
            <StyledSelect
              accent="cyan"
              value={keyOverride || ''}
              onChange={(v) => onKeyOverrideChange(v || null)}
              options={[
                { value: '', label: `Detected${analysis?.key ? ` (${analysis.key})` : ''}` },
                ...ALL_KEYS.map((k) => ({ value: k, label: k })),
              ]}
              className="flex-1"
            />
          </div>
          {/* Vocal language */}
          <div className="flex items-center gap-2">
            <ParamLabel
              label={t('cover.language')}
              info={t('cover.languageInfo')}
              className="text-[10px] text-zinc-500 whitespace-nowrap"
              onReset={vocalLanguage !== 'en' ? () => onVocalLanguageChange('en') : undefined}
            />
            <StyledSelect
              accent="cyan"
              value={vocalLanguage}
              onChange={onVocalLanguageChange}
              options={VOCAL_LANGUAGES.map((l) => ({ value: l.value, label: l.label }))}
              className="flex-1"
            />
          </div>
        </>
      )}
    </div>
  );
}
