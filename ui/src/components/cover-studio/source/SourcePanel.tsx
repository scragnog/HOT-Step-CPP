// SourcePanel.tsx — Left panel: source audio upload + metadata + analysis

import React, { useCallback, useState } from 'react';
import { Upload, Music, Loader2, X, Layers } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { AudioMetadata, AudioAnalysis } from './coverStudioUtils';
import { SEPARATION_LEVELS } from '@/services/supersepApi';
import { LatentImport, type LatentMetadata } from '@/components/shared/songs/LatentImport';
import { ProviderSelector } from '@/components/lyric-studio/write/ProviderSelector';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { formatClock, formatPercent } from '@/utils/format/format';
import { SourceTimbreSection } from './SourceTimbreSection';
import { SourceAnalysisPanel } from './SourceAnalysisPanel';

interface SourcePanelProps {
  yue2Mode?: boolean;
  audioTransformMode?: boolean;
  sourceFileName: string;
  metadata: AudioMetadata | null;
  analysis: AudioAnalysis | null;
  fromDataset?: boolean;
  /** The score's tempo and key when they differ from the dataset song's. */
  scoreDetails?: {
    bpm: number;
    key: string;
    saving: boolean;
    onScale: (by: number) => void;
    onSave: () => void;
  } | null;
  isUploading: boolean;
  isAnalyzing: boolean;
  onFileSelected: (file: File) => void;
  onClear: () => void;
  bpmCorrection: number;
  onBpmCorrectionChange: (v: number) => void;
  bpmOverride: number | null;
  onBpmOverrideChange: (v: number | null) => void;
  keyOverride: string | null;
  onKeyOverrideChange: (v: string | null) => void;
  vocalLanguage: string;
  onVocalLanguageChange: (v: string) => void;
  advancedMode: boolean;
  onAdvancedModeChange: (v: boolean) => void;
  sepLevel: number;
  onSepLevelChange: (v: number) => void;
  isSeparating: boolean;
  sepProgress: number;
  sepMessage: string;
  sourceAudioUrl: string;
  onSeparate: () => void;
  hasStems: boolean;
  onConfigureStems: () => void;
  // Latent import
  sourceLatentUrl: string;
  onLatentLoaded: (url: string, meta: LatentMetadata) => void;
  onLatentClear: () => void;
  // Timbre reference override
  timbreOverridePath: string;
  onTimbreOverridePathChange: (v: string) => void;
  token: string | null;
  // Caption LLM selector
  coverCaptionProvider: string;
  coverCaptionModel: string;
  onCoverCaptionProviderChange: (provider: string) => void;
  onCoverCaptionModelChange: (model: string) => void;
}

export const SourcePanel: React.FC<SourcePanelProps> = ({
  yue2Mode = false,
  audioTransformMode = false,
  sourceFileName,
  metadata,
  analysis,
  fromDataset = false,
  scoreDetails,
  isUploading,
  isAnalyzing,
  onFileSelected,
  onClear,
  bpmCorrection,
  onBpmCorrectionChange,
  bpmOverride,
  onBpmOverrideChange,
  keyOverride,
  onKeyOverrideChange,
  vocalLanguage,
  onVocalLanguageChange,
  advancedMode,
  onAdvancedModeChange,
  sepLevel,
  onSepLevelChange,
  isSeparating,
  sepProgress,
  sepMessage,
  sourceAudioUrl,
  onSeparate,
  hasStems,
  onConfigureStems,
  sourceLatentUrl,
  onLatentLoaded,
  onLatentClear,
  timbreOverridePath,
  onTimbreOverridePathChange,
  token,
  coverCaptionProvider,
  coverCaptionModel,
  onCoverCaptionProviderChange,
  onCoverCaptionModelChange,
}) => {
  const { t } = useTranslation();
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = React.useRef<HTMLInputElement>(null);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      const file = e.dataTransfer.files[0];
      if (file && /\.(mp3|wav|flac|ogg|m4a|opus|aac)$/i.test(file.name)) {
        onFileSelected(file);
      }
    },
    [onFileSelected],
  );

  return (
    <div className="flex-1 min-h-0 w-full min-w-0 overflow-y-auto scrollbar-hide p-4 space-y-4">
      {/* Upload zone */}
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          <Upload className="w-4 h-4 text-cyan-400" />
          {t('cover.sourceAudio')}
        </div>
        <div
          onDrop={handleDrop}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onClick={() => fileInputRef.current?.click()}
          className={`
            relative border-2 border-dashed rounded-xl p-6 text-center cursor-pointer transition-all duration-300
            ${
              isDragging
                ? 'border-cyan-400 bg-cyan-500/10 scale-[1.02]'
                : sourceFileName
                  ? 'border-cyan-500/30 bg-cyan-500/5'
                  : 'border-zinc-300 dark:border-zinc-700 hover:border-cyan-400/50 hover:bg-cyan-500/5'
            }
          `}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".mp3,.wav,.flac,.ogg,.m4a,.opus,.aac"
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.[0]) onFileSelected(e.target.files[0]);
            }}
          />
          {isUploading ? (
            <div className="flex flex-col items-center gap-2">
              <Loader2 className="w-8 h-8 text-cyan-400 animate-spin" />
              <span className="text-xs text-cyan-400">{t('cover.uploading')}</span>
            </div>
          ) : isAnalyzing ? (
            <div className="flex flex-col items-center gap-2">
              <Loader2 className="w-8 h-8 text-teal-400 animate-spin" />
              <span className="text-xs text-teal-400">{t('cover.analyzingBpmKey')}</span>
            </div>
          ) : sourceFileName ? (
            <div className="flex flex-col items-center gap-2">
              <Music className="w-8 h-8 text-cyan-400" />
              <span className="text-xs text-zinc-600 dark:text-zinc-400 truncate max-w-full">
                {sourceFileName}
              </span>
              <span className="text-[10px] text-zinc-500">{t('cover.clickOrDropReplace')}</span>
            </div>
          ) : (
            <div className="flex flex-col items-center gap-2">
              <Upload className="w-8 h-8 text-zinc-600 dark:text-zinc-400" />
              <span className="text-xs text-zinc-500">{t('cover.dropAudioOrBrowse')}</span>
              <span className="text-[10px] text-zinc-600">MP3, WAV, FLAC, OGG, M4A</span>
            </div>
          )}
        </div>

        {/* Latent import (alternative to audio) */}
        {!yue2Mode && !audioTransformMode && (
          <LatentImport
            latentUrl={sourceLatentUrl}
            onLatentLoaded={onLatentLoaded}
            onClear={onLatentClear}
          />
        )}
      </div>

      {/* Timbre Reference Override */}
      {!yue2Mode && !audioTransformMode && (
        <SourceTimbreSection
          token={token}
          timbreOverridePath={timbreOverridePath}
          onTimbreOverridePathChange={onTimbreOverridePathChange}
        />
      )}

      {/* Metadata display */}
      {metadata && (
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-medium text-zinc-500 uppercase">
              {t('cover.metadata')}
            </span>
            <button
              onClick={onClear}
              className="text-zinc-500 hover:text-red-400 transition-colors"
              aria-label="Clear" data-tooltip="Clear"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
          <div className="rounded-lg bg-black/5 dark:bg-white/5 p-3 space-y-1">
            {metadata.artist && <MetaRow label="Artist" value={metadata.artist} />}
            {metadata.title && <MetaRow label="Title" value={metadata.title} />}
            {metadata.album && <MetaRow label="Album" value={metadata.album} />}
            {metadata.duration != null && (
              <MetaRow label="Duration" value={formatClock(metadata.duration)} />
            )}
          </div>
        </div>
      )}

      {/* Analysis display */}
      {analysis && (
        <SourceAnalysisPanel
          yue2Mode={yue2Mode}
          audioTransformMode={audioTransformMode}
          fromDataset={fromDataset}
          analysis={analysis}
          scoreDetails={scoreDetails}
          bpmCorrection={bpmCorrection}
          onBpmCorrectionChange={onBpmCorrectionChange}
          bpmOverride={bpmOverride}
          onBpmOverrideChange={onBpmOverrideChange}
          keyOverride={keyOverride}
          onKeyOverrideChange={onKeyOverrideChange}
          vocalLanguage={vocalLanguage}
          onVocalLanguageChange={onVocalLanguageChange}
        />
      )}

      {/* Advanced Mode */}
      {!yue2Mode && (
        <div className="border-t border-zinc-200 dark:border-white/5 pt-4 space-y-3">
          <button
            onClick={() => onAdvancedModeChange(!advancedMode)}
            className={`w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg text-xs font-medium transition-all ${
              advancedMode
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30'
                : 'bg-white/5 text-zinc-600 dark:text-zinc-400 border border-zinc-300 dark:border-white/10 hover:border-zinc-400 dark:hover:border-white/20'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            {t('cover.advancedMode')}
            {advancedMode ? ' (On)' : ''}
          </button>

          {advancedMode && (
            <div className="space-y-2">
              <ParamLabel
                label={t('cover.sepLevel')}
                info={t('cover.sepLevelInfo')}
                meta={t('cover.sepLevelMeta')}
                className="text-[10px] text-zinc-500 whitespace-nowrap"
                onReset={sepLevel !== 1 ? () => onSepLevelChange(1) : undefined}
              />
              <StyledSelect
                accent="cyan"
                value={sepLevel}
                onChange={onSepLevelChange}
                options={SEPARATION_LEVELS.map((l) => ({
                  value: l.value,
                  label: l.label,
                  hint: l.description,
                }))}
                className="w-full"
              />

              {hasStems ? (
                <>
                  <button
                    onClick={onConfigureStems}
                    className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-gradient-to-r from-cyan-500 to-teal-500 text-white text-xs font-semibold shadow-lg hover:shadow-cyan-500/25 transition-all"
                  >
                    🎛️ Configure Stems
                  </button>
                  {/* Splitting on its own changes nothing: the stems are
                    recombined at full volume at generation time, which is the
                    source audio again. The mixer is where the feature lives,
                    and the button silently becoming a different button did not
                    say so (issue #119). */}
                  <p className="text-[10px] text-zinc-500 leading-tight">
                    Stems are ready. Mute or lower one in the mixer to keep it out of the cover.
                    Left untouched they recombine at full volume, which is the original audio.
                  </p>
                </>
              ) : (
                <button
                  onClick={onSeparate}
                  disabled={isSeparating || !sourceAudioUrl}
                  className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-300 text-xs font-medium transition-colors disabled:opacity-50"
                >
                  {isSeparating ? (
                    <>
                      <Loader2 className="w-3 h-3 animate-spin" />
                      {formatPercent(sepProgress)} — {sepMessage}
                    </>
                  ) : (
                    '✂ Split Stems'
                  )}
                </button>
              )}
              {!hasStems && (
                <p className="text-[10px] text-zinc-500 leading-tight">
                  Step 1 of 2. Separates the source, then a mixer opens here for muting or
                  attenuating individual stems.
                </p>
              )}
            </div>
          )}
        </div>
      )}

      {/* Caption LLM */}
      {!yue2Mode && (
        <div className="border-t border-zinc-200 dark:border-white/5 pt-4 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
            <span className="text-base">✨</span>
            <ParamLabel
              label="Caption LLM"
              info="Used to auto-generate a style description when no caption is found for the selected artist. Picking a different provider or model here changes which one drafts that description; it has no effect once a caption already exists."
              className="text-sm font-semibold text-zinc-700 dark:text-zinc-300"
            />
          </div>
          <ProviderSelector
            selectedProvider={coverCaptionProvider}
            selectedModel={coverCaptionModel}
            onProviderChange={onCoverCaptionProviderChange}
            onModelChange={onCoverCaptionModelChange}
            label="Caption LLM"
            compact
          />
        </div>
      )}
    </div>
  );
};

const MetaRow: React.FC<{ label: string; value: string }> = ({ label, value }) => (
  <div className="flex items-center gap-2">
    <span className="text-[10px] text-zinc-500 w-14 flex-shrink-0">{label}</span>
    <span className="text-xs text-zinc-700 dark:text-zinc-300 truncate">{value}</span>
  </div>
);
