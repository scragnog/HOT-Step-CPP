// SourceColumn.tsx — the left column of the stem builder: the backing track,
// the base model and the instrument to add.
//
// Split out of `StemBuilder.tsx`. Nothing here generates: the parent owns the
// source state because the layer stack and the render job read it too.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { AlertTriangle, Info, Loader2, Upload, X } from 'lucide-react';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { TrackPicker } from '../TrackPicker';
import type { TrackName } from '../trackNames';

export type SourceColumnProps = {
  sourceAudioUrl: string;
  sourceFileName: string;
  isUploading: boolean;
  onFile: (file: File) => void;
  onClearSource: () => void;
  modelsLoading: boolean;
  baseModels: string[];
  buildModel: string;
  onBuildModelChange: (value: string) => void;
  isGenerating: boolean;
  selectedTrack: TrackName | null;
  onTrackChange: (track: TrackName | null) => void;
  caption: string;
  onCaptionChange: (value: string) => void;
};

export const SourceColumn: React.FC<SourceColumnProps> = (p) => {
  const { t } = useTranslation();

  return (
    <>
      {/* Source Audio Upload */}
      <div>
        <div className="text-[11px] font-semibold text-zinc-500 uppercase tracking-wider mb-2">
          {t('stemBuilder.sourceAudio')}
        </div>
        {p.sourceAudioUrl ? (
          <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-amber-500/5 border border-amber-500/15">
            <div className="flex-1 min-w-0">
              <div className="text-xs text-zinc-300 truncate">{p.sourceFileName}</div>
              <div className="text-[10px] text-zinc-600">{t('stemBuilder.readyForLayering')}</div>
            </div>
            <button
              type="button"
              onClick={p.onClearSource}
              className="flex-shrink-0 w-6 h-6 rounded-full hover:bg-white/10 flex items-center justify-center transition-colors"
              aria-label={t('stemBuilder.clearSource')} data-tooltip={t('stemBuilder.clearSource')}
            >
              <X size={12} className="text-zinc-500" />
            </button>
          </div>
        ) : (
          <label
            // The zone said "Drop or click" but only click was wired, so a
            // dropped file opened as a browser tab (#128).
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              const file = e.dataTransfer?.files?.[0];
              if (file && !p.isUploading) p.onFile(file);
            }}
            className="flex flex-col items-center gap-2 px-4 py-6 rounded-xl border-2 border-dashed border-white/[0.08] hover:border-amber-500/30 cursor-pointer transition-colors group"
          >
            <input
              type="file"
              accept=".wav,.mp3,.flac,.ogg"
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = ''; // reset so the same file can be re-selected
                if (file) p.onFile(file);
              }}
              className="hidden"
              disabled={p.isUploading}
            />
            {p.isUploading ? (
              <Loader2 size={24} className="text-amber-400 animate-spin" />
            ) : (
              <Upload size={24} className="text-zinc-600 group-hover:text-amber-400 transition-colors" />
            )}
            <span className="text-xs text-zinc-500 group-hover:text-zinc-300 transition-colors">
              {p.isUploading ? 'Uploading...' : 'Drop or click to upload backing track'}
            </span>
          </label>
        )}
      </div>

      {/* Model selector */}
      {!p.modelsLoading && p.baseModels.length === 0 && (
        <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-red-500/10 border border-red-500/20 text-red-400 text-xs">
          <AlertTriangle size={14} />
          <span>{t('stemBuilder.noBaseModels')}</span>
        </div>
      )}
      {p.baseModels.length > 0 && (
        <div className="flex items-center gap-2 min-w-0 px-2.5 py-1.5 rounded-lg bg-amber-500/[0.04] border border-amber-500/10">
          <Info size={13} className="text-amber-400 flex-shrink-0" />
          <ParamLabel
            label={t('stemBuilder.model')}
            info={t('stemBuilder.modelInfo')}
            rootClassName="shrink-0"
            className="text-[11px] font-semibold text-amber-400 uppercase tracking-wider whitespace-nowrap"
          />
          <StyledSelect
            accent="amber"
            value={p.buildModel}
            onChange={p.onBuildModelChange}
            disabled={p.isGenerating}
            options={p.baseModels.map((m) => ({ value: m, label: m.replace(/\.gguf$/i, '') }))}
            className="flex-1"
          />
        </div>
      )}

      {/* Track Picker */}
      <TrackPicker
        selectedTrack={p.selectedTrack}
        onTrackChange={p.onTrackChange}
        disabled={p.isGenerating}
      />

      {/* Collapsible Style Hint */}
      <details>
        <summary className="text-xs text-zinc-500 cursor-pointer font-medium select-none">
          <ParamLabel
            label="Style Hint (optional)"
            info="Free-text description of the stem's character, sent to the engine as the generation caption. Leave it blank to let the engine infer style from the source audio alone; fill it in to steer tone and instrumentation, for example 'tight house drums, warm vintage tone'."
            className="text-xs text-zinc-500 font-medium"
          />
        </summary>
        <div className="mt-2">
          <input
            type="text"
            value={p.caption}
            onChange={(e) => p.onCaptionChange(e.target.value)}
            placeholder="e.g. tight house drums, warm vintage tone"
            disabled={p.isGenerating}
            className="w-full px-2.5 py-2 rounded-md border border-white/[0.08] bg-white/[0.04] text-zinc-300 text-xs outline-none placeholder-zinc-600 focus:border-amber-500/40 transition-colors"
          />
        </div>
      </details>
    </>
  );
};
