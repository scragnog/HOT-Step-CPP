// CoverSettingsColumn.tsx — Cover Studio view part.

import type { CoverStudioState } from '../hooks/useCoverStudio';
import { CoverAudioTransformPanel } from './CoverAudioTransformPanel';
import { ArtistSettingsPanel } from '@/components/cover-studio/source/ArtistSettingsPanel';
import { HeartmulaCoverPanel } from '../mm3/HeartmulaCoverPanel';
import { Mm3CoverPanel } from '../mm3/Mm3CoverPanel';
import { Yue2CoverPanel } from '../build/Yue2CoverPanel';
import { clampCoverAr } from '../build/yue2CoverSettings';
import { coverScoreKeyLabel } from '../model/coverSettings';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';

export function CoverSettingsColumn({ sp }: { sp: CoverStudioState }) {
  const {
  t, audioTransformMode, yue2Mode, heartmulaMode, flashMode, mm3Mode, mm3Cover, setMm3Cover, heartmulaTags,
  setHeartmulaTags, heartmulaSeed, setHeartmulaSeed, sourceMode, settingsWidth, lyrics, setLyrics,
  setLyricsSource, sourceFileName, sourceAudioUrl, sourceAssetId, metadata, analysis, isAnalyzing,
  sourceChanging, instrumentalEditRef, audioCoverStrength, setAudioCoverStrength,
  coverNoiseStrength, setCoverNoiseStrength, coverNoiseMethod, setCoverNoiseMethod, tempoScale,
  setTempoScale, pitchShift, setPitchShift, bpmCorrection, keyOverride, noFsq, setNoFsq,
  instrumental, setInstrumental, renderMode, yue2Ar, setYue2Ar, yue2Nar, setYue2Nar,
  chooseRenderMode, pickerAr, pickerNar, artists, allSets, allPresets, isLoadingArtists,
  isLoadingYue2Artists, selectedArtistId, selectedPreset, setSelectedPreset, artistCaption,
  setArtistCaption, artistPresets, yue2Artists, selectedYue2ArtistId, setSelectedYue2ArtistId,
  selectedYue2LyricsSetId, setSelectedYue2LyricsSetId, setYue2AlbumsForArtistId, setYue2Albums,
  coveringBand, setCoveringBand, setBuildMode, coverVoices, setCoverVoices, keepChords,
  setKeepChords, instrumentalMode, setInstrumentalMode, coverTempoMode, setCoverTempoMode,
  coverBpm, setCoverBpm, coverKeyShift, setCoverKeyShift, vocalOctave, setVocalOctave, coverCfgScale, setCoverCfgScale,
  coverGuide, setCoverGuide, coverArStrength, setCoverArStrength, coverLyricSchedule,
  setCoverLyricSchedule, captionMode, setCaptionMode, sheetAbc, isGenerating, genProgress,
  genStage, heartmulaError, showToast, isGeneratingCaption, handleRegenerateCaption, captionTracks,
  prepareMm3Source, applyPresetToGlobal, handleSelectArtist, renderInstrumental,
  selectCaptionSource, selectYue2Album, availableYue2Albums, adapterOptions, canGenerate, build,
  buildSession, nextBuild, handleGenerate, handleCancel, handleClearArtist, draftsFold, flashCoverBlock,
  } = sp;
  return (
    <>
          {audioTransformMode ? (
            <CoverAudioTransformPanel sp={sp} />
          ) : mm3Mode ? (
            <Mm3CoverPanel
              settings={mm3Cover}
              onSettings={setMm3Cover}
              sourceAudioUrl={sourceAudioUrl || ''}
              sourceName={sourceFileName || ''}
              caption={artistCaption}
              onCaption={setArtistCaption}
              lyrics={lyrics}
              onLyrics={setLyrics}
              sourceReady={!sourceChanging && !isAnalyzing}
              prepareSource={prepareMm3Source}
              duration={metadata?.duration || 0}
              artists={artists}
              albums={allSets}
              presets={allPresets}
              canGenerate={canGenerate}
              generating={isGenerating}
              onGenerate={handleGenerate}
              onCancel={handleCancel}
              footer={draftsFold}
            />
          ) : heartmulaMode ? (
            <HeartmulaCoverPanel
              tags={heartmulaTags}
              onTags={setHeartmulaTags}
              seed={heartmulaSeed}
              onSeed={setHeartmulaSeed}
              canGenerate={canGenerate}
              generating={isGenerating}
              error={
                heartmulaError ||
                (sourceMode !== 'audio' || !sourceAssetId
                  ? t(
                      'cover.heartmula.uploadRequired',
                      'Upload a source recording before submitting a HeartMuLa cover.',
                    )
                  : '')
              }
              onGenerate={handleGenerate}
              onCancel={handleCancel}
              footer={draftsFold}
            />
          ) : flashMode ? (
            <div className="min-w-[300px] flex-1 overflow-y-auto p-4 space-y-4">
              <label className="block space-y-2">
                <ParamLabel
                  label={t('cover.sa3.caption', 'Caption')}
                  info={t(
                    'cover.sa3.captionInfo',
                    'Describe the instruments, genre, mood and production you want the cover to use.',
                  )}
                />
                <textarea
                  value={artistCaption}
                  onChange={(e) => setArtistCaption(e.target.value)}
                  rows={5}
                  className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/20 p-2 text-sm text-zinc-900 dark:text-white"
                />
              </label>
              <EditableSlider
                label={t('cover.flash.keyShift', 'Key shift')}
                min={-12}
                max={12}
                step={1}
                value={coverKeyShift}
                onChange={setCoverKeyShift}
                tooltip={t('cover.flash.keyShiftInfo', 'Move the whole score up or down by semitones.')}
              />
              <div className="space-y-2">
                <ParamLabel
                  label={t('cover.flash.vocalOctave', 'Vocal octave')}
                  info={t(
                    'cover.flash.vocalOctaveInfo',
                    'Move the vocal melody up or down by whole octaves.',
                  )}
                />
                <StyledSelect
                  value={String(vocalOctave)}
                  onChange={(value) => setVocalOctave(Number(value))}
                  aria-label={t('cover.flash.vocalOctave', 'Vocal octave')}
                  options={[-2, -1, 0, 1, 2].map((value) => ({
                    value: String(value),
                    label: value > 0 ? '+' + value : String(value),
                  }))}
                />
              </div>
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={handleGenerate}
                  disabled={!canGenerate}
                  className="rounded-lg bg-cyan-500/20 px-4 py-2 text-sm font-medium text-cyan-700 dark:text-cyan-300 disabled:opacity-50"
                >
                  {t('cover.generateCover')}
                </button>
                {isGenerating && (
                  <button type="button" onClick={handleCancel} className="text-xs text-zinc-500">
                    {t('cover.sa3.cancel')}
                  </button>
                )}
              </div>
              {!canGenerate && <p className="text-xs text-zinc-500">{flashCoverBlock()}</p>}
              {draftsFold}
            </div>
          ) : yue2Mode ? (
            <div
              className="min-w-[300px] flex-1 flex flex-col min-h-0"
              style={{ flexBasis: settingsWidth }}
            >
              {renderMode === 'base' && (pickerAr || pickerNar) && (
                <p className="px-4 pt-3 text-xs text-amber-600 dark:text-amber-400">
                  {t('cover.yue2BaseIgnoresLora')}
                </p>
              )}
              <Yue2CoverPanel
                caption={artistCaption}
                onCaptionChange={(value) => {
                  setArtistCaption(value);
                  setCaptionMode('custom');
                }}
                captionMode={captionMode}
                onCaptionMode={selectCaptionSource}
                captionTracks={captionTracks}
                artists={yue2Artists}
                loadingArtists={isLoadingArtists || isLoadingYue2Artists}
                selectedArtistId={selectedYue2ArtistId}
                onSelectArtist={(artist) => {
                  setYue2AlbumsForArtistId(null);
                  setYue2Albums([]);
                  setSelectedYue2ArtistId(artist.id);
                  setSelectedYue2LyricsSetId(null);
                }}
                albums={availableYue2Albums}
                selectedLyricsSetId={selectedYue2LyricsSetId}
                onSelectAlbum={selectYue2Album}
                coveringBand={coveringBand}
                onCoveringBand={setCoveringBand}
                onOpenBuild={() => setBuildMode(true)}
                buildStatus={
                  buildSession
                    ? `Build in progress: ${Math.min(nextBuild, buildSession.sections.length)} of ${buildSession.sections.length} sections`
                    : ''
                }
                onStartOverBuild={buildSession ? build.startOver : undefined}
                instrumental={renderInstrumental}
                onInstrumentalChange={() =>
                  showToast(
                    'Instrumental follows the lyrics: mark every section Instrumental in Assign lyrics, or give a section words.',
                  )
                }
                renderMode={renderMode}
                onRenderMode={chooseRenderMode}
                ar={yue2Ar}
                nar={yue2Nar}
                onAr={setYue2Ar}
                onNar={setYue2Nar}
                arOptions={adapterOptions('ar')}
                narOptions={adapterOptions('nar')}
                keepChords={keepChords}
                onKeepChords={setKeepChords}
                instrumentalMode={instrumentalMode}
                onInstrumentalMode={setInstrumentalMode}
                scoreAbc={sheetAbc}
                scoreKeyLabel={coverScoreKeyLabel(sheetAbc)}
                voices={coverVoices}
                onVoices={setCoverVoices}
                tempoMode={coverTempoMode}
                onTempoMode={setCoverTempoMode}
                bpm={coverBpm}
                onBpm={setCoverBpm}
                keyShift={coverKeyShift}
                onKeyShift={setCoverKeyShift}
                cfgScale={coverCfgScale}
                onCfgScale={setCoverCfgScale}
                arStrength={coverArStrength}
                onArStrength={(v) => setCoverArStrength(clampCoverAr(v))}
                lyricSchedule={coverLyricSchedule}
                onLyricSchedule={setCoverLyricSchedule}
                guide={coverGuide}
                onGuide={setCoverGuide}
                hasSourceAudio={sourceMode === 'audio'}
                canGenerate={canGenerate}
                isGenerating={isGenerating}
                onGenerate={handleGenerate}
                footer={draftsFold}
              />
            </div>
          ) : (
            <ArtistSettingsPanel
              artists={artists}
              isLoadingArtists={isLoadingArtists}
              selectedArtistId={selectedArtistId}
              onSelectArtist={handleSelectArtist}
              onClearArtist={handleClearArtist}
              artistPresets={artistPresets}
              selectedPreset={selectedPreset}
              onSelectPreset={(p) => {
                setSelectedPreset(p);
                applyPresetToGlobal(p);
              }}
              audioCoverStrength={audioCoverStrength}
              onAudioCoverStrength={setAudioCoverStrength}
              coverNoiseStrength={coverNoiseStrength}
              onCoverNoiseStrength={setCoverNoiseStrength}
              coverNoiseMethod={coverNoiseMethod}
              onCoverNoiseMethodChange={setCoverNoiseMethod}
              noFsq={noFsq}
              onNoFsqChange={setNoFsq}
              instrumental={instrumental}
              onInstrumentalChange={(value) => {
                instrumentalEditRef.current++;
                setInstrumental(value);
                setLyricsSource(null);
              }}
              tempoScale={tempoScale}
              onTempoScale={setTempoScale}
              pitchShift={pitchShift}
              onPitchShift={setPitchShift}
              analysis={analysis}
              bpmCorrection={bpmCorrection}
              keyOverride={keyOverride}
              artistCaption={artistCaption}
              onArtistCaptionChange={setArtistCaption}
              canGenerate={canGenerate}
              isGenerating={isGenerating}
              genProgress={genProgress}
              genStage={genStage}
              onGenerate={handleGenerate}
              onCancel={handleCancel}
              footer={draftsFold}
              isGeneratingCaption={isGeneratingCaption}
              onRegenerateCaption={handleRegenerateCaption}
            />
          )}
    </>
  );
}
