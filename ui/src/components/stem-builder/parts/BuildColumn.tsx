// BuildColumn.tsx — the centre column of the stem builder: the build button,
// the render stage, the readiness checklist, the dual-track preview and the
// layer stack.
//
// Split out of `StemBuilder.tsx`. Everything it shows comes from the stack and
// the job; it holds no state of its own.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { Layers, Loader2 } from 'lucide-react';

import { LayerStack, type LayerInfo } from '../LayerStack';
import { PreviewPlayer } from '../PreviewPlayer';
import type { TrackName } from '../trackNames';

export type BuildColumnProps = {
  isGenerating: boolean;
  genStage: string;
  canGenerate: boolean;
  sourceAudioUrl: string;
  selectedTrack: TrackName | null;
  buildModel: string;
  previewStemUrl: string;
  previewLabel: string;
  layers: LayerInfo[];
  sourceFileName: string;
  onGenerate: () => void;
  onCancel: () => void;
  onClosePreview: () => void;
  onPlayLayer: (layer: LayerInfo) => void;
  onUseAsSource: (layer: LayerInfo) => void;
};

export const BuildColumn: React.FC<BuildColumnProps> = (p) => {
  const { t } = useTranslation();

  return (
    <>
      {/* Generate / Cancel */}
      <div className="flex gap-2">
        <button
          type="button"
          onClick={p.onGenerate}
          disabled={!p.canGenerate}
          className={`
          flex-1 px-4 py-3 rounded-xl text-sm font-semibold transition-all duration-200
          ${
            p.canGenerate
              ? 'bg-gradient-to-r from-amber-500 to-orange-500 text-white hover:from-amber-400 hover:to-orange-400 shadow-lg shadow-amber-500/20'
              : 'bg-zinc-800 text-zinc-600 cursor-not-allowed'
          }
        `}
        >
          {p.isGenerating ? (
            <span className="flex items-center justify-center gap-2">
              <Loader2 size={16} className="animate-spin" />
              Building...
            </span>
          ) : (
            <span className="flex items-center justify-center gap-2">
              <Layers size={16} />
              Build {p.selectedTrack ? p.selectedTrack.replace('_', ' ') : 'Layer'}
            </span>
          )}
        </button>
        {p.isGenerating && (
          <button
            type="button"
            onClick={p.onCancel}
            className="px-4 py-3 rounded-xl text-sm font-medium bg-red-500/10 text-red-400 hover:bg-red-500/20 transition-colors"
          >
            Cancel
          </button>
        )}
      </div>

      {/* Render stage */}
      {p.isGenerating && (
        <div className="flex items-center gap-3">
          <Loader2 size={14} className="animate-spin text-amber-400" />
          <div className="text-xs text-amber-400 font-medium whitespace-nowrap">
            {p.genStage || 'Generating...'}
          </div>
        </div>
      )}

      {/* Info banner */}
      {!p.isGenerating && !p.sourceAudioUrl && (
        <div className="flex items-start gap-3 px-4 py-3 rounded-xl bg-amber-500/[0.04] border border-amber-500/10">
          <Layers size={18} className="text-amber-400 flex-shrink-0 mt-0.5" />
          <div>
            <div className="text-sm font-medium text-zinc-300 mb-1">
              {t('stemBuilder.buildLayerByLayer')}
            </div>
            <div className="text-xs text-zinc-500 leading-relaxed">
              Upload a backing track, select an instrument, and generate a new stem that harmonises
              with the existing audio. Use the output as a new source to build up a full arrangement
              one layer at a time.
            </div>
          </div>
        </div>
      )}

      {/* Readiness checklist */}
      {p.sourceAudioUrl && !p.isGenerating && (
        <div className="flex flex-wrap gap-2 text-xs">
          <span
            className={`px-2 py-0.5 rounded-full ${p.sourceAudioUrl ? 'bg-emerald-500/10 text-emerald-400' : 'bg-zinc-800 text-zinc-600'}`}
          >
            ✓ Source audio
          </span>
          <span
            className={`px-2 py-0.5 rounded-full ${p.selectedTrack ? 'bg-emerald-500/10 text-emerald-400' : 'bg-zinc-800 text-zinc-600'}`}
          >
            {p.selectedTrack ? `✓ ${p.selectedTrack}` : '○ Select track'}
          </span>
          <span
            className={`px-2 py-0.5 rounded-full ${p.buildModel ? 'bg-emerald-500/10 text-emerald-400' : 'bg-zinc-800 text-zinc-600'}`}
          >
            {p.buildModel ? '✓ Base model' : '○ Need base model'}
          </span>
        </div>
      )}

      {/* Preview Player — dual-track (source + stem) */}
      {p.previewStemUrl && p.sourceAudioUrl && (
        <PreviewPlayer
          sourceUrl={p.sourceAudioUrl}
          stemUrl={p.previewStemUrl}
          stemLabel={p.previewLabel}
          onClose={p.onClosePreview}
        />
      )}

      {/* Layer Stack */}
      <LayerStack
        layers={p.layers}
        sourceFileName={p.sourceFileName}
        onPlayLayer={p.onPlayLayer}
        onUseAsSource={p.onUseAsSource}
      />
    </>
  );
};
