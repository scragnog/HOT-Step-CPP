// CoverSourceColumn.tsx — Cover Studio view part.

import type { CoverStudioState } from '../hooks/useCoverStudio';
import type { SeparationLevel } from '../../../services/supersepApi';
import { SourcePanel } from '@/components/cover-studio/source/SourcePanel';
import type { LatentMetadata } from '@/components/shared/songs/LatentImport';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { LeadSheetSourcePicker } from '../lyrics/LeadSheetSourcePicker';
import { MusicXmlImport } from '../lyrics/MusicXmlImport';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';

export function CoverSourceColumn({ sp }: { sp: CoverStudioState }) {
  const {
  t, token, heartmulaMode, flashMode, leadSheetMode, audioOnly, sourceMode, sourceWidth, songTitle,
  setSongTitle, lyrics, setLyrics, datasetAnalysis, dettatoRepair, setDettatoRepair,
  sourceFileName, sourceAudioUrl, coverDraftId, metadata, analysis, setAnalysis,
  useDetectedDetails, setUseDetectedDetails, isUploading, isAnalyzing, sourceChanging,
  bpmCorrection, setBpmCorrection, bpmOverride, setBpmOverride, keyOverride, setKeyOverride,
  setInstrumental, sourceLatentUrl, setSourceLatentUrl, vocalLanguage, setVocalLanguage,
  timbreOverridePath, setTimbreOverridePath, setArtistCaption, setKeepChords, readinessQuery,
  selectedSource, coverDocumentQuery, sheetPreparing, sheetAbc, setScoreDetailsConfirm,
  advancedMode, setAdvancedMode, sepLevel, setSepLevel, sepJobId, sepStems, isSeparating,
  sepProgress, sepMessage, setShowMixer, sourceKey, coverCaptionProvider, coverCaptionModel,
  handleCoverProviderChange, handleCoverModelChange, isGeneratingCaption, adoptScore,
  changeLeadSheetSource, handleFileSelected, scaledScoreBpm, scaleScoreTempo, scoreKey,
  scoreDetailsDiffer, scoreDetailsSaving, handleClearSource, selectSourceMode, handleSeparate,
  } = sp;
  return (
    <>
          <div
            className="min-w-[240px] flex-shrink-0 flex flex-col min-h-0 h-full border-r border-zinc-200 dark:border-white/5"
            style={{ width: sourceWidth }}
          >
            {leadSheetMode && (
              <div
                className={`w-full min-w-0 p-4 space-y-3 overflow-y-auto ${
                  sourceMode === 'musicxml' ? 'flex-1 min-h-0' : 'flex-shrink-0'
                }`}
              >
                <LeadSheetSourcePicker
                  value={selectedSource}
                  disabled={
                    sourceChanging ||
                    sheetPreparing ||
                    isUploading ||
                    isAnalyzing ||
                    isGeneratingCaption ||
                    (!!coverDraftId && coverDocumentQuery.isPending)
                  }
                  onChange={(value) => void changeLeadSheetSource(value)}
                />
                {selectedSource === 'dettato' && (
                  <Toggle
                    size="sm"
                    accent="cyan"
                    checked={dettatoRepair}
                    onChange={setDettatoRepair}
                    disabled={sheetPreparing || sourceChanging}
                    label={t('cover.dettatoRepair', 'Evidence repairer')}
                    info={t(
                      'cover.dettatoRepairInfo',
                      'The second dettato pass drops stray notes and tightens note times. On by default; applies to the next transcription. Turn it off to use the notes from the first pass as they are.',
                    )}
                  />
                )}
                {readinessQuery.isError && (
                  <QueryError
                    error={readinessQuery.error}
                    onRetry={() => void readinessQuery.refetch()}
                  />
                )}
                {(!flashMode || sourceMode === 'musicxml') && (
                  <div className="flex gap-2" role="group" aria-label={t('cover.sourceMode.label')}>
                    <button
                      type="button"
                      onClick={() => selectSourceMode('audio')}
                      aria-pressed={sourceMode === 'audio'}
                      className={`rounded-lg px-3 py-1.5 text-xs ${sourceMode === 'audio' ? 'bg-cyan-500/20 text-cyan-700 dark:text-cyan-300' : 'text-zinc-600 dark:text-zinc-400'}`}
                    >
                      {t('cover.sourceMode.audio')}
                    </button>
                    {!flashMode && (
                      <button
                        type="button"
                        onClick={() => selectSourceMode('musicxml')}
                        aria-pressed={sourceMode === 'musicxml'}
                        className={`rounded-lg px-3 py-1.5 text-xs ${sourceMode === 'musicxml' ? 'bg-cyan-500/20 text-cyan-700 dark:text-cyan-300' : 'text-zinc-600 dark:text-zinc-400'}`}
                      >
                        {t('cover.sourceMode.musicxml')}
                      </button>
                    )}
                  </div>
                )}
                {!flashMode && sourceMode === 'musicxml' && (
                  <MusicXmlImport
                    key={sourceKey}
                    abc={sheetAbc}
                    disabled={sheetPreparing}
                    onAbcChange={(value, imported) => {
                      adoptScore(value);
                      if (!songTitle.trim()) setSongTitle(imported?.title ?? '');
                      if (imported?.lyrics && !lyrics.trim()) setLyrics(imported.lyrics);
                      // A score with lyrics is a vocal cover: Instrumental left on from an earlier
                      // score would drop the lyrics and move the melody to Ins (gate render c2efb9a5).
                      if (imported?.lyrics.trim()) setInstrumental(false);
                      // A score with chord symbols renders with them (Chain of Thought full); one without, melody only.
                      if (imported) setKeepChords(!!imported.chords);
                    }}
                  >
                    <div className="rounded-lg border border-dashed border-zinc-300 dark:border-white/20 p-6 text-center text-xs text-zinc-500">
                      {t('cover.sourceMode.dropScore')}
                    </div>
                  </MusicXmlImport>
                )}
              </div>
            )}
            {(!leadSheetMode || sourceMode === 'audio') && (
              <>
                {!audioOnly && !flashMode && (
                  <div className="px-4 pt-4 space-y-2">
                    <Toggle
                      size="sm"
                      accent="cyan"
                      checked={useDetectedDetails}
                      disabled={isUploading || isAnalyzing}
                      onChange={(enabled) => {
                        if (!enabled && !analysis)
                          setAnalysis({ bpm: bpmOverride ?? 120, key: keyOverride || 'C major' });
                        setUseDetectedDetails(enabled);
                      }}
                      label={t('cover.useDetectedDetails', 'Use detected BPM/key')}
                      info={t(
                        'cover.useDetectedDetailsInfo',
                        'On: loading audio uses detected, cached or dataset BPM and key. Off: ignore those results; loading new audio resets BPM and key to the defaults. Source analysis may still run. This does not edit the ABC score. Default manual values are 120 BPM and C major.',
                      )}
                    />
                    <ParamLabel
                      label={t('cover.sourceKeyBehavior', 'Source key behavior')}
                      info={
                        heartmulaMode
                          ? t(
                              'cover.heartmula.sourceKeyInfo',
                              'The source key is metadata. HeartMuLa uses the notes and tempo in the approved ABC score. Edit the score in Prepare to change them.',
                            )
                          : leadSheetMode
                            ? t(
                                'cover.sourceKeyBehaviorYue2',
                                'The source Key field is metadata. It does not transpose the ABC notes or pitch-shift the recording. YuE2 composes from the reviewed ABC score; use Pitch Shift in the cover settings to transpose that score for generation.',
                              )
                            : t(
                                'cover.sourceKeyBehaviorAce',
                                'The source Key field corrects the key sent to generation as conditioning. Changing it does not apply a DSP pitch shift to the recording. Use Pitch Shift in the cover settings to change the audio pitch.',
                              )
                      }
                      className="text-xs text-zinc-600 dark:text-zinc-400"
                    />
                    {leadSheetMode && analysis && (
                      <div className="flex items-center gap-2">
                        <ParamLabel
                          label={t('cover.tempoFix')}
                          info={t(
                            'cover.sourceTempoFixInfo',
                            'Halve or double the current source BPM, including a manual override. This corrects source metadata; it does not change the ABC score tempo.',
                          )}
                          className="text-xs text-zinc-600 dark:text-zinc-400"
                        />
                        {([0.5, 2] as const).map((factor) => (
                          <button
                            key={factor}
                            type="button"
                            onClick={() =>
                              setBpmOverride(
                                Math.max(
                                  20,
                                  Math.min(300, Math.round((bpmOverride ?? analysis.bpm) * factor)),
                                ),
                              )
                            }
                            className="rounded border border-zinc-300 dark:border-white/10 px-2 py-1 text-xs text-zinc-700 dark:text-zinc-300"
                          >
                            {factor === 0.5 ? '÷2' : '×2'}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                <SourcePanel
                  yue2Mode={leadSheetMode}
                  audioTransformMode={audioOnly}
                  sourceFileName={sourceFileName}
                  metadata={metadata}
                  analysis={analysis}
                  fromDataset={datasetAnalysis}
                  scoreDetails={
                    !flashMode && scoreDetailsDiffer
                      ? {
                          bpm: scaledScoreBpm,
                          key: scoreKey,
                          saving: scoreDetailsSaving,
                          onScale: scaleScoreTempo,
                          onSave: () => setScoreDetailsConfirm(true),
                        }
                      : null
                  }
                  isUploading={isUploading}
                  isAnalyzing={isAnalyzing}
                  onFileSelected={handleFileSelected}
                  onClear={handleClearSource}
                  bpmCorrection={bpmCorrection}
                  onBpmCorrectionChange={setBpmCorrection}
                  bpmOverride={bpmOverride}
                  onBpmOverrideChange={setBpmOverride}
                  keyOverride={keyOverride}
                  onKeyOverrideChange={setKeyOverride}
                  vocalLanguage={vocalLanguage}
                  onVocalLanguageChange={setVocalLanguage}
                  advancedMode={advancedMode}
                  onAdvancedModeChange={setAdvancedMode}
                  sepLevel={sepLevel}
                  onSepLevelChange={(v) => setSepLevel(v as SeparationLevel)}
                  isSeparating={isSeparating}
                  sepProgress={sepProgress}
                  sepMessage={sepMessage}
                  sourceAudioUrl={sourceAudioUrl}
                  onSeparate={handleSeparate}
                  hasStems={!!(sepStems && sepStems.length > 0 && sepJobId)}
                  onConfigureStems={() => setShowMixer(true)}
                  sourceLatentUrl={sourceLatentUrl}
                  onLatentLoaded={(url: string, meta: LatentMetadata) => {
                    setSourceLatentUrl(url);
                    // Auto-populate fields from HSLAT metadata
                    if (meta.lyrics) setLyrics(meta.lyrics);
                    if (meta.caption) setArtistCaption(meta.caption);
                    if (meta.bpm && meta.bpm > 0) {
                      setAnalysis((prev) =>
                        prev
                          ? { ...prev, bpm: meta.bpm! }
                          : { bpm: meta.bpm!, key: meta.key || '', scale: undefined },
                      );
                    }
                    if (meta.key) {
                      setKeyOverride(meta.key);
                    }
                  }}
                  onLatentClear={() => setSourceLatentUrl('')}
                  timbreOverridePath={timbreOverridePath}
                  onTimbreOverridePathChange={setTimbreOverridePath}
                  token={token}
                  coverCaptionProvider={coverCaptionProvider}
                  coverCaptionModel={coverCaptionModel}
                  onCoverCaptionProviderChange={handleCoverProviderChange}
                  onCoverCaptionModelChange={handleCoverModelChange}
                />
              </>
            )}
          </div>
    </>
  );
}
