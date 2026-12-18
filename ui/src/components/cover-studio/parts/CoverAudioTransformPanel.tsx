// CoverAudioTransformPanel.tsx — Cover Studio view part.

import type { CoverStudioState } from '../hooks/useCoverStudio';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';

export function CoverAudioTransformPanel({ sp }: { sp: CoverStudioState }) {
  const {
  t, sa3AdaptersQuery, sa3Transform, setSa3Transform, sa3Seed, setSa3Seed, sa3Adapter,
  setSa3Adapter, songTitle, setSongTitle, sourceAudioUrl, sourceAssetId, isAnalyzing, artists,
  selectedArtistId, setSelectedArtistId, artistCaption, setArtistCaption, isGenerating,
  isGeneratingCaption, handleRegenerateCaption, canGenerate, handleGenerate, handleCancel,
  draftsFold,
  } = sp;
  return (
    <div className="flex-1 min-w-[300px] overflow-y-auto p-4 space-y-4">
      <h2 className="text-sm font-semibold text-zinc-700 dark:text-zinc-300">
        {t('cover.sa3.title', 'Audio transform')}
      </h2>
      <p className="text-xs text-zinc-500">
        {t(
          'cover.sa3.description',
          "Instrumental only. Follows the source's feel, with no melody guarantee.",
        )}
      </p>
      {sourceAudioUrl && !sourceAssetId && (
        <p className="text-xs text-amber-600 dark:text-amber-400">
          {t('cover.sa3.uploadRequired', 'Upload the source audio to prepare an audio transform.')}
        </p>
      )}
      <label className="block space-y-2">
        <ParamLabel
          label={t('cover.sa3.songTitle', 'Title')}
          info={t('cover.sa3.songTitleInfo', 'Name the transformed track saved in the Library.')}
        />
        <input
          value={songTitle}
          onChange={(e) => setSongTitle(e.target.value)}
          className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/20 p-2 text-sm text-zinc-900 dark:text-white"
        />
      </label>
      <label className="block space-y-2">
        <ParamLabel
          label={t('cover.sa3.caption', 'Caption')}
          info={t(
            'cover.sa3.captionInfo',
            'Describe the instruments, genre, mood and production you want the transform to use.',
          )}
        />
        <textarea
          value={artistCaption}
          onChange={(e) => setArtistCaption(e.target.value)}
          rows={5}
          className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/20 p-3 text-sm text-zinc-900 dark:text-white"
        />
      </label>
      <ParamLabel
        label={t('cover.targetArtist')}
        info={t(
          'cover.sa3.artistInfo',
          'Choose an artist from Lyric Studio to draft a caption with the Caption LLM. This does not load an ACE adapter.',
        )}
      />
      <StyledSelect
        accent="cyan"
        value={selectedArtistId == null ? '' : String(selectedArtistId)}
        onChange={(value) => setSelectedArtistId(value ? Number(value) : null)}
        options={[
          { value: '', label: t('cover.sa3.customCaption', 'Custom caption') },
          ...artists.map((artist) => ({ value: String(artist.id), label: artist.name })),
        ]}
      />
      <button
        type="button"
        onClick={handleRegenerateCaption}
        disabled={!selectedArtistId || isGeneratingCaption || isAnalyzing}
        className="rounded-lg bg-cyan-500/10 px-3 py-2 text-xs text-cyan-600 dark:text-cyan-300 disabled:opacity-50"
      >
        {t('cover.sa3.draftCaption', 'Draft caption')}
      </button>
      <EditableSlider
        label={t('cover.sa3.transform', 'Transform')}
        value={sa3Transform}
        onChange={setSa3Transform}
        min={0.1}
        max={0.9}
        step={0.01}
        defaultValue={0.3}
        tooltip={t(
          'cover.sa3.transformInfo',
          'Lower values keep closer to the source. Higher values allow a looser transform guided by your caption. Default 0.3; range 0.1 to 0.9.',
        )}
        helpText={t('cover.sa3.transformRange', '0.1 close / 0.9 loose')}
      />
      <label className="block space-y-2">
        <ParamLabel
          label={t('cover.sa3.seed', 'Seed')}
          info={t(
            'cover.sa3.seedInfo',
            'Use -1 for a random seed, or a fixed whole number to repeat a transform with the same settings.',
          )}
        />
        <input
          type="number"
          min={-1}
          step={1}
          value={sa3Seed}
          onChange={(e) => setSa3Seed(Math.max(-1, Math.trunc(Number(e.target.value))))}
          className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/20 p-2 text-sm text-zinc-900 dark:text-white"
        />
      </label>
      <ParamLabel
        label={t('cover.sa3.adapter', 'Adapter')}
        info={t(
          'cover.sa3.adapterInfo',
          'Optional SA3 DoRA adapter from models/sa3-adapters, applied at strength 1. This selection is separate from StableStep.',
        )}
      />
      {sa3AdaptersQuery.isError ? (
        <QueryError
          error={sa3AdaptersQuery.error}
          onRetry={() => void sa3AdaptersQuery.refetch()}
          compact
        />
      ) : (
        <StyledSelect
          accent="cyan"
          value={sa3Adapter}
          onChange={setSa3Adapter}
          options={[
            { value: '', label: t('cover.sa3.noAdapter', 'No adapter') },
            ...(sa3AdaptersQuery.data?.adapters ?? []).map((a) => ({
              value: a.name,
              label: a.name,
            })),
          ]}
        />
      )}
      <p className="text-xs text-zinc-500">
        {t(
          'cover.sa3.fullSource',
          'Transforms the full uploaded source. Stem separation is available for inspection; mixer changes do not alter this transform.',
        )}
      </p>
      <button
        type="button"
        onClick={handleGenerate}
        disabled={!canGenerate}
        className="rounded-lg bg-cyan-500/20 px-4 py-2 text-sm font-medium text-cyan-700 dark:text-cyan-300 disabled:opacity-50"
      >
        {t('cover.sa3.generate', 'Transform audio')}
      </button>
      {isGenerating && (
        <button type="button" onClick={handleCancel} className="ml-3 text-xs text-zinc-500">
          {t('cover.sa3.cancel', 'Cancel')}
        </button>
      )}
      {draftsFold}
    </div>
  );
}
