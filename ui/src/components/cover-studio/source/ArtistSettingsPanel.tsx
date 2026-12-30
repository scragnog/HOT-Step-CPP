import { StylePresetSelect } from '@/components/create/StylePresetSelect';
// ArtistSettingsPanel.tsx — Right panel: artist selector + cover settings + generate
import React, { useState } from 'react';
import { Guitar, Disc3, Zap, Music, Loader2, Type, X, Mic, RefreshCw } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { EditableSlider } from '@/components/cover-studio/EditableSlider';
import { transposeKey, type AudioAnalysis } from './coverStudioUtils';
import type { Artist, AlbumPreset } from '@/services/lireekApi';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { CoverArtistGrid } from './CoverArtistGrid';
import { formatDecimal } from '@/utils/format/format';

interface ArtistSettingsPanelProps {
  artists: Artist[];
  isLoadingArtists: boolean;
  selectedArtistId: number | null;
  onSelectArtist: (a: Artist) => void;
  onClearArtist: () => void;
  artistPresets: { lsId: number; album: string; preset: AlbumPreset | null }[];
  selectedPreset: AlbumPreset | null;
  onSelectPreset: (p: AlbumPreset | null) => void;
  audioCoverStrength: number;
  onAudioCoverStrength: (v: number) => void;
  coverNoiseStrength: number;
  onCoverNoiseStrength: (v: number) => void;
  coverNoiseMethod: string;
  onCoverNoiseMethodChange: (v: string) => void;
  noFsq: boolean;
  onNoFsqChange: (v: boolean) => void;
  instrumental: boolean;
  onInstrumentalChange: (v: boolean) => void;
  tempoScale: number;
  onTempoScale: (v: number) => void;
  pitchShift: number;
  onPitchShift: (v: number) => void;
  analysis: AudioAnalysis | null;
  bpmCorrection: number;
  keyOverride: string | null;
  artistCaption: string;
  onArtistCaptionChange: (v: string) => void;
  stylePool?: React.ReactNode;
  canGenerate: boolean;
  isGenerating: boolean;
  genProgress: number;
  genStage: string;
  onGenerate: () => void;
  onQueuePresets: (presets: readonly AlbumPreset[]) => void;
  /** Under the Generate button (the Drafts fold). */
  footer?: React.ReactNode;
  onCancel: () => void;
  isGeneratingCaption: boolean;
  onRegenerateCaption: () => void;
}

export const ArtistSettingsPanel: React.FC<ArtistSettingsPanelProps> = (props) => {
  const {
    artists, isLoadingArtists, selectedArtistId, onSelectArtist, onClearArtist,
    artistPresets, selectedPreset, onSelectPreset,
    audioCoverStrength, onAudioCoverStrength, coverNoiseStrength, onCoverNoiseStrength,
    coverNoiseMethod, onCoverNoiseMethodChange,
    noFsq, onNoFsqChange, instrumental, onInstrumentalChange,
    tempoScale, onTempoScale, pitchShift, onPitchShift, analysis, bpmCorrection, keyOverride,
    artistCaption, onArtistCaptionChange,
    stylePool,
    canGenerate, isGenerating, genProgress, genStage, onGenerate, onQueuePresets, onCancel,
    isGeneratingCaption, onRegenerateCaption,
  } = props;

  const { t } = useTranslation();
  const presetsWithAdapters = artistPresets.filter(
    (entry): entry is typeof entry & { preset: AlbumPreset } => !!entry.preset?.adapter_path,
  );
  const [batch, setBatch] = useState<{ artistId: number | null; ids: number[] } | null>(null);
  const batchOpen = batch !== null && batch.artistId === selectedArtistId && presetsWithAdapters.length > 1;
  const selectedPresets = batchOpen ? presetsWithAdapters.filter(p => batch.ids.includes(p.lsId)) : [];
  const allSelected = selectedPresets.length === presetsWithAdapters.length;
  const setBatchIds = (ids: number[]) => setBatch({ artistId: selectedArtistId, ids });
  const canSubmit = canGenerate && (!batchOpen || selectedPresets.length > 0);
  const effectiveKey = keyOverride || analysis?.key || null;

  return (
    <div className="w-[540px] min-w-[320px] overflow-y-auto p-4 space-y-4">
      {/* Target Artist */}
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          <Guitar className="w-4 h-4 text-cyan-400" />
          {t('cover.targetArtist')}
          <span className="text-[10px] font-normal text-zinc-500">(optional)</span>
          {selectedArtistId && (
            <button
              onClick={() => { setBatch(null); onClearArtist(); }}
              className="ml-auto flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-medium text-zinc-400 hover:text-red-400 hover:bg-red-500/10 transition-colors"
            >
              <X className="w-3 h-3" />
              {t('cover.clearArtist')}
            </button>
          )}
        </div>
        {artists.length === 0 && !isLoadingArtists ? (
          <div className="text-center py-4">
            <p className="text-xs text-zinc-500">{t('cover.noArtistsAvailable')}</p>
            <p className="text-[10px] text-zinc-600 dark:text-zinc-400 mt-1">Describe the target style below, or add artists in Lyric Studio for adapter-powered covers.</p>
          </div>
        ) : (
          <CoverArtistGrid artists={artists} loading={isLoadingArtists} selectedArtistId={selectedArtistId}
            onSelectArtist={artist => { setBatch(null); onSelectArtist(artist); }} />
        )}

        {/* Album selector */}
        {presetsWithAdapters.length > 1 && (
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              {!batchOpen && <>
                <ParamLabel
                  label="Album"
                  className="text-[10px] font-medium text-zinc-500 uppercase whitespace-nowrap"
                  info="Which album preset to apply. Appears only when the selected artist has more than one album with an adapter; each preset can carry its own adapter and reference track for the render."
                />
                <StyledSelect
                  accent="cyan"
                  value={selectedPreset?.lyrics_set_id ?? -1}
                  onChange={(id) => {
                    const chosen = presetsWithAdapters.find(p => p.lsId === id);
                    if (chosen) onSelectPreset(chosen.preset);
                  }}
                  options={presetsWithAdapters.map(p => ({ value: p.lsId, label: p.album }))}
                  className="flex-1"
                />
              </>}
              <button type="button" aria-expanded={batchOpen}
                className="ml-auto rounded-md border border-zinc-400/30 px-2 py-1 text-xs hover:bg-zinc-400/10"
                onClick={() => {
                  if (batchOpen) setBatch(null);
                  else {
                    const first = presetsWithAdapters.find(p => p.lsId === selectedPreset?.lyrics_set_id) ?? presetsWithAdapters[0];
                    setBatchIds([first.lsId]);
                  }
                }}>
                {batchOpen ? t('common.cancel', 'Cancel') : t('cover.queueMultiplePresets', 'Queue multiple presets')}
              </button>
            </div>
            {batchOpen && (
              <div className="rounded-lg border border-cyan-500/20 p-2 space-y-2">
                <Toggle accent="cyan" size="sm" checked={allSelected}
                  onChange={checked => setBatchIds(checked ? presetsWithAdapters.map(p => p.lsId) : [])}
                  label={t('library.selectAll', 'Select all')}
                  aria-label={t('library.selectAll', 'Select all')}
                  info={t('cover.selectAllPresetsInfo', 'Select every listed album preset, or clear the selection. Add to Queue submits the selected presets in list order.')}
                />
                <div className="max-h-48 space-y-2 overflow-y-auto border-t border-cyan-500/20 pt-2">
                  {presetsWithAdapters.map(({ lsId, album }) => (
                    <Toggle key={lsId} accent="cyan" size="sm" label={album} aria-label={album}
                      checked={batch.ids.includes(lsId)}
                      onChange={checked => setBatchIds(checked ? [...batch.ids, lsId] : batch.ids.filter(id => id !== lsId))}
                    />
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Selected preset info */}
        {!batchOpen && selectedPreset && (
          <div className="rounded-lg bg-cyan-500/5 border border-cyan-500/20 px-3 py-2 space-y-1">
            {selectedPreset.adapter_path && (
              <div className="flex items-center gap-2">
                <Zap className="w-3 h-3 text-pink-400" />
                <span className="text-[10px] text-zinc-500 truncate flex-1">
                  {selectedPreset.adapter_path.split(/[\\/]/).pop()}
                </span>
                <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-pink-900/30 text-pink-400">ADAPTER</span>
              </div>
            )}
            {selectedPreset.reference_track_path && (
              <div className="flex items-center gap-2">
                <Music className="w-3 h-3 text-amber-400" />
                <span className="text-[10px] text-zinc-500 truncate flex-1">
                  {selectedPreset.reference_track_path.split(/[\\/]/).pop()}
                </span>
                <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-amber-900/30 text-amber-400">REF</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Style Description */}
      <div className="space-y-2">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          <Type className="w-4 h-4 text-purple-400" />
          <ParamLabel
            label="Style Description"
            className="text-sm font-semibold text-zinc-700 dark:text-zinc-300"
            info="Free-text caption for genre, instruments, vocal style, production and mood, sent as the generation caption. Picking a target artist above fills it in from that artist's profile; it stays editable, so you can tweak the auto-filled text or clear it and write your own for an artist-free cover."
          />
          {selectedArtistId && (
            <button
              onClick={onRegenerateCaption}
              disabled={isGeneratingCaption}
              className="ml-auto flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-medium text-purple-400 hover:text-purple-300 hover:bg-purple-500/10 transition-colors disabled:opacity-50"
              title="Regenerate style caption using LLM"
            >
              {isGeneratingCaption ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3" />}
              {isGeneratingCaption ? 'Generating...' : 'Generate'}
            </button>
          )}
        </div>
        <div className="relative z-10 flex flex-wrap items-center justify-end gap-1.5 [container-type:inline-size]"><StylePresetSelect caption={artistCaption} onCaptionChange={onArtistCaptionChange} /></div>
        <textarea
          value={artistCaption}
          onChange={e => onArtistCaptionChange(e.target.value)}
          placeholder="Describe the target style, e.g. 'indie rock, breathy female vocal, lo-fi production, dreamy reverb, 2010s alternative'"
          className="w-full h-24 resize-none rounded-xl bg-white dark:bg-black/20 border border-zinc-200 dark:border-white/10 px-3 py-2 text-xs text-zinc-900 dark:text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-purple-500 transition-colors leading-relaxed"
        />
        {stylePool}
      </div>

      <div className="border-t border-zinc-200 dark:border-white/5" />

      {/* Instrumental Toggle */}
      <div className="flex items-center justify-between px-1 py-1">
        <div className="flex items-center gap-2">
          <Mic className="w-4 h-4 text-amber-400" />
          <ParamLabel
            label={t('cover.instrumental')}
            className="text-xs font-medium text-zinc-700 dark:text-zinc-300"
            info={t('cover.instrumentalHelp')}
            onReset={instrumental ? () => onInstrumentalChange(false) : undefined}
          />
        </div>
        <Toggle accent="cyan" checked={instrumental} onChange={onInstrumentalChange} aria-label={t('cover.instrumental')} />
      </div>

      <div className="border-t border-zinc-200 dark:border-white/5" />

      {/* Cover Settings */}
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          <Disc3 className="w-4 h-4 text-teal-400" />
          {t('cover.coverSettings')}
        </div>
        <EditableSlider label="Structure Fidelity" value={audioCoverStrength} min={0} max={1} step={0.05}
          onChange={onAudioCoverStrength} formatDisplay={v => formatDecimal(v, 2)}
          defaultValue={0.5}
          helpText="How closely the output follows the source's arrangement" />
        <EditableSlider label={t('cover.sourcePreservation')} value={coverNoiseStrength} min={0} max={1} step={0.05}
          onChange={onCoverNoiseStrength} formatDisplay={v => formatDecimal(v, 2)}
          defaultValue={0}
          helpText={t('cover.sourcePreservationHelp')} />
        {coverNoiseStrength > 0 && (
          <div className="flex items-center justify-between px-1 py-1">
            <ParamLabel
              label="Noise Method"
              className="text-xs font-medium text-zinc-700 dark:text-zinc-300"
              info="How the denoising schedule is cut when the cover starts partway through it (Source Preservation above zero). Classic (Truncate) drops the early steps and runs only the remaining ones, so a strongly preserved cover gets fewer steps. Full Denoise (Rescale) runs the same number of steps as Classic but rebuilds the selected scheduler over the remaining range, so the steps are spaced by the scheduler's own shape instead of being its leftover tail. Same speed, same starting point; only the spacing differs."
              meta="default Classic"
              onReset={coverNoiseMethod !== '' ? () => onCoverNoiseMethodChange('') : undefined}
            />
            <StyledSelect
              accent="cyan"
              size="sm"
              value={coverNoiseMethod}
              onChange={onCoverNoiseMethodChange}
              options={[
                { value: '', label: 'Classic (Truncate)' },
                { value: 'rescale', label: 'Full Denoise (Rescale)' },
              ]}
              className="w-auto"
            />
          </div>
        )}
        {/* NoFSQ toggle */}
        <div className="flex items-center justify-between px-1 py-1">
          <ParamLabel
            label="NoFSQ Mode"
            className="text-xs font-medium text-zinc-700 dark:text-zinc-300"
            info="Skips FSQ quantization on the source audio, for a result closer to the source. On: more faithful reproduction of the source. Off: quantized, the default."
            onReset={noFsq ? () => onNoFsqChange(false) : undefined}
          />
          <Toggle accent="cyan" checked={noFsq} onChange={onNoFsqChange} aria-label="NoFSQ Mode" />
        </div>
        <EditableSlider label="Tempo Scale" value={tempoScale} min={0.5} max={2.0} step={0.05}
          onChange={onTempoScale}
          defaultValue={1.0}
          formatDisplay={v => {
            const bpm = analysis?.bpm ? Math.round(analysis.bpm * bpmCorrection) : null;
            return bpm ? `${formatDecimal(v, 2)}x (${Math.round(bpm * v)} BPM)` : `${formatDecimal(v, 2)}x`;
          }}
          helpText={`1.0 = original tempo${analysis?.bpm ? ` (${Math.round(analysis.bpm * bpmCorrection)} BPM)` : ''}`} />
        <EditableSlider label="Pitch Shift" value={pitchShift} min={-12} max={12} step={1}
          onChange={onPitchShift}
          defaultValue={0}
          formatDisplay={v => {
            const shifted = effectiveKey ? transposeKey(effectiveKey, v) : null;
            const sign = v > 0 ? '+' : '';
            return shifted && v !== 0 ? `${sign}${v} st → ${shifted}` : `${sign}${v} st`;
          }}
          helpText={`Semitones (-12 to +12)${effectiveKey ? `. Source: ${effectiveKey}` : ''}`} />
      </div>

      <div className="border-t border-zinc-200 dark:border-white/5" />

      {/* Generate — progress for the running cover (if any) + an always-available
          queue button so the user can stack several covers (#62). */}
      <div className="space-y-2">
        {isGenerating && (
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="text-cyan-400 font-medium">{genStage || 'Generating...'}</span>
              <span className="text-zinc-500 font-mono">{genProgress}%</span>
            </div>
            <div className="w-full h-2 bg-zinc-100 dark:bg-zinc-800 rounded-full overflow-hidden">
              <div className="h-full bg-gradient-to-r from-cyan-500 to-teal-500 transition-all duration-500 rounded-full"
                style={{ width: `${genProgress}%` }} />
            </div>
            <button onClick={onCancel}
              className="w-full py-1.5 rounded-xl text-xs font-medium text-red-400 hover:bg-red-500/10 transition-colors">
              {t('common.cancel')}
            </button>
          </div>
        )}
        <button type="button" onClick={() => {
          if (batchOpen) onQueuePresets(selectedPresets.map(p => p.preset));
          else onGenerate();
        }} disabled={!canSubmit}
          className={`w-full flex items-center justify-center gap-2 px-6 py-3.5 rounded-xl text-sm font-bold transition-all duration-300 shadow-lg
            ${canSubmit
              ? 'bg-gradient-to-r from-cyan-500 to-teal-500 hover:from-cyan-400 hover:to-teal-400 text-white shadow-cyan-500/20 hover:shadow-cyan-400/30 hover:scale-[1.02]'
              : 'bg-zinc-200 dark:bg-white/5 text-zinc-600 dark:text-zinc-400 cursor-not-allowed shadow-none'}`}>
          <Disc3 className="w-4 h-4" />
          {batchOpen
            ? t('cover.addPresetCountToQueue', 'Add to queue ({{count}})', { count: selectedPresets.length })
            : isGenerating ? t('cover.addToQueue', 'Add to Queue') : t('cover.generateCover')}
        </button>
        {props.footer}
      </div>
    </div>
  );
};
