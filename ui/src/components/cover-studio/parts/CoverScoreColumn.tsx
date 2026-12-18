// CoverScoreColumn.tsx — Cover Studio view part.

import type { CoverStudioState } from '../hooks/useCoverStudio';
import { CoverRemeterPanel } from './CoverRemeterPanel';
import { CoverBarShiftPanel } from './CoverBarShiftPanel';
import { Search, Loader2 } from 'lucide-react';
import { StemMixer } from '../../shared/StemMixer';
import { structureHash } from '@/utils/lyrics/yue2Prepare';
import { LyricsSectionHighlight } from '../lyrics/LyricsSectionHighlight';
import { yue2CoverApi } from '@/services/yue2CoverApi';
import { Yue2CoverScore } from '../build/Yue2CoverScore';
import { CoverResizeHandle } from '../source/CoverResizeHandle';
import { PrepareStructure } from '../lyrics/PrepareStructure';
import { mainMeter } from '../build/prepareView';
import { PrepareLyrics } from '../lyrics/PrepareLyrics';
import { PREPARE_DRAFT_KEY } from '../build/useYue2Prepare';
import { ConfirmDialog } from '@/components/shared/overlays/ConfirmDialog';

export function CoverScoreColumn({ sp }: { sp: CoverStudioState }) {
  const {
  t, token, leadSheetMode, sourceMode, scoreWidth, setScoreWidth, scoreHeight, startResize,
  startScoreResize, songArtist, setSongArtist, songTitle, setSongTitle, lyrics, setLyrics,
  lyricsSource, setLyricsSource, sheetScoreSource, chordQuality, sourceAudioUrl, isUploading,
  lyricEditRef, readiness, sheetPreparing, sheetError, sheetAbc, setActiveSectionOf, activeSection,
  scoreHighlight, setScoreHighlight, scorePlay, scorePlaying, scoreStarts, onScorePlaying,
  playScore, scoreDetailsConfirm, setScoreDetailsConfirm, approvedSheet, sepJobId, sepStems,
  stemControls, showMixer, setShowMixer, setStemControls, sourceKey, changeSheetAbc, prep,
  replaced, setReplaced, isSearchingLyrics, handleSearchLyrics, handleTranscribe,
  handleCancelSheet, handleApproveSheet, remeterOpen, previewRemeter, barShiftOpen,
  previewBarShift, sectionSource, suggestAssignments, scaledScoreBpm, scoreKey, saveScoreDetails,
  confirmedPair,
  } = sp;
  return (
    <>
              <div
                className="min-w-[320px] flex-shrink-0 flex flex-col overflow-hidden border-r border-zinc-200 dark:border-white/5"
                style={{ width: scoreWidth }}
              >
                <div className="flex-shrink-0 px-4 py-3 border-b border-zinc-200 dark:border-white/5">
                  <div className="flex items-center justify-between gap-2">
                    {/* Artist + Title inputs */}
                    <div className="flex-1 flex gap-2">
                      <input
                        value={songArtist}
                        onChange={(e) => setSongArtist(e.target.value)}
                        placeholder={t('cover.artistPlaceholder')}
                        className="flex-1 px-3 py-1.5 text-xs rounded-lg bg-white dark:bg-black/20 border border-zinc-200 dark:border-white/10 text-zinc-900 dark:text-white placeholder-zinc-400 focus:outline-none focus:border-cyan-500"
                      />
                      <input
                        value={songTitle}
                        onChange={(e) => setSongTitle(e.target.value)}
                        placeholder={t('cover.songTitlePlaceholder')}
                        className="flex-1 px-3 py-1.5 text-xs rounded-lg bg-white dark:bg-black/20 border border-zinc-200 dark:border-white/10 text-zinc-900 dark:text-white placeholder-zinc-400 focus:outline-none focus:border-cyan-500"
                      />
                    </div>
                    <button
                      onClick={handleSearchLyrics}
                      disabled={
                        !!lyricsSource ||
                        isSearchingLyrics ||
                        !songArtist.trim() ||
                        !songTitle.trim()
                      }
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-700 dark:text-cyan-400 text-xs font-medium transition-colors disabled:opacity-50"
                    >
                      {isSearchingLyrics ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <Search className="w-3 h-3" />
                      )}
                      Genius
                    </button>
                  </div>
                </div>
                {!leadSheetMode && (
                  <div className="flex-1 min-h-0 p-4 flex flex-col gap-1">
                    {lyricsSource && (
                      <span className="text-[10px] text-cyan-600 dark:text-cyan-300">
                        Lyrics from dataset · editable
                      </span>
                    )}
                    <LyricsSectionHighlight
                      value={lyrics}
                      onChange={(value) => {
                        lyricEditRef.current++;
                        setLyrics(value);
                        setLyricsSource(null);
                      }}
                      placeholder={t('cover.lyricsPlaceholder')}
                      highlight={null}
                    />
                  </div>
                )}
                {leadSheetMode && (
                  <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-3">
                    {lyricsSource && (
                      <span className="text-[10px] text-cyan-600 dark:text-cyan-300">
                        Lyrics from dataset · editable
                      </span>
                    )}
                    <div
                      className="flex flex-wrap items-center gap-1"
                      role="group"
                      aria-label={t('cover.prepare.steps')}
                    >
                      {(
                        [
                          ['structure', t('cover.prepare.step.structure'), true],
                          [
                            'lyrics',
                            t('cover.prepare.step.lyrics'),
                            !prep.editingStructure &&
                              !!prep.doc.confirmed.structure &&
                              structureHash(prep.doc.abc) ===
                                prep.doc.confirmed.structure.structureHash,
                          ],
                          ['ready', t('cover.prepare.step.ready'), !!confirmedPair],
                        ] as const
                      ).map(([step, label, enabled]) => (
                        <button
                          key={step}
                          type="button"
                          aria-pressed={prep.step === step}
                          disabled={!enabled}
                          onClick={() => prep.showStep(step)}
                          className={`rounded-md px-3 py-1 text-xs font-semibold disabled:opacity-40 ${
                            prep.step === step
                              ? 'bg-cyan-500/20 text-cyan-700 dark:text-cyan-300'
                              : 'text-zinc-600 dark:text-zinc-400'
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                      {prep.doc.confirmed.structure &&
                        !prep.editingStructure &&
                        !(approvedSheet && approvedSheet.key === sourceKey) && (
                          <button
                            type="button"
                            onClick={() => void handleApproveSheet()}
                            disabled={sheetPreparing || !sheetAbc.trim()}
                            data-tooltip={t('cover.prepare.approveInfo')}
                            className="ml-2 text-xs text-cyan-700 dark:text-cyan-300 disabled:opacity-40"
                          >
                            {t('cover.prepare.approve')}
                          </button>
                        )}
                    </div>
                    {replaced && replaced.sourceKey === sourceKey && (
                      <p
                        role="status"
                        className="flex flex-wrap items-center gap-2 text-xs text-amber-700 dark:text-amber-300"
                      >
                        {t('cover.prepare.replaced')}
                        <button
                          type="button"
                          className="text-cyan-700 dark:text-cyan-300"
                          onClick={() => {
                            prep.restoreDraft(
                              {
                                [PREPARE_DRAFT_KEY]: replaced.doc,
                                'cover-studio-scoreCuts': replaced.cuts,
                                'cover-studio-sheetAbc': replaced.doc.abc,
                                'cover-studio-lyrics': lyrics,
                              },
                              { sourceKey, abc: replaced.doc.abc, lyrics },
                            );
                            changeSheetAbc(replaced.doc.abc);
                            setReplaced(null);
                          }}
                        >
                          {t('cover.prepare.restore')}
                        </button>
                        <button
                          type="button"
                          className="text-zinc-500"
                          onClick={() => setReplaced(null)}
                        >
                          {t('cover.prepare.dismiss')}
                        </button>
                      </p>
                    )}
                    {prep.step === 'structure' ? (
                      <PrepareStructure
                        prep={prep}
                        sourceAudioUrl={sourceMode === 'audio' ? sourceAudioUrl : ''}
                        scorePlaying={scorePlaying}
                        onPlayScore={playScore}
                        scoreStarts={scoreStarts}
                        onHighlight={setScoreHighlight}
                        planFromLyrics={
                          token && lyrics.trim() && sourceMode === 'audio' && sourceAudioUrl
                            ? () =>
                                yue2CoverApi.planScoreSections({
                                  ...sectionSource(),
                                  abc: prep.doc.abc,
                                  lyrics,
                                })
                            : undefined
                        }
                        onConfirmed={() => void handleApproveSheet()}
                      >
                        {mainMeter(sheetAbc) === '2/4' && !remeterOpen && (
                          <button
                            type="button"
                            onClick={() => void previewRemeter(false)}
                            disabled={sheetPreparing}
                            data-tooltip="Rewrite the score in 4/4 by pairing its 2/4 bars. Every note keeps its pitch and timing. Shows a preview before applying."
                            className="rounded-md border border-cyan-500/50 px-2 py-1 text-xs text-cyan-700 dark:text-cyan-300 hover:bg-cyan-500/10 disabled:opacity-40"
                          >
                            Convert 2/4 to 4/4
                          </button>
                        )}
                    {remeterOpen && <CoverRemeterPanel sp={sp} />}
                        {sheetAbc.trim() && !barShiftOpen && (
                          <div className="flex flex-wrap items-center gap-2 text-xs">
                            <span className="text-zinc-500">{t('cover.build.barLinesOff', 'Bar lines off?')}</span>
                            {(
                              [
                                [-1, 'A beat earlier', 'after'],
                                [1, 'A beat later', 'before'],
                              ] as const
                            ).map(([beats, label, when]) => (
                              <button
                                key={beats}
                                type="button"
                                onClick={() => void previewBarShift(beats)}
                                disabled={sheetPreparing}
                                data-tooltip={`Move every bar line ${label.toLowerCase()}, keeping each note where it sounds. Use it when the bar-1 click lands a beat ${when} the song's downbeat. Shows a preview before applying.`}
                                className="rounded-md border border-cyan-500/50 px-2 py-1 text-cyan-700 dark:text-cyan-300 hover:bg-cyan-500/10 disabled:opacity-40"
                              >
                                {label}
                              </button>
                            ))}
                          </div>
                        )}
                        {barShiftOpen && <CoverBarShiftPanel sp={sp} />}
                      </PrepareStructure>
                    ) : (
                      <PrepareLyrics
                        prep={prep}
                        lyrics={lyrics}
                        wide={scoreWidth > 560}
                        onLyricsText={(value) => {
                          lyricEditRef.current++;
                          setLyrics(value);
                          setLyricsSource(null);
                        }}
                        suggest={suggestAssignments}
                        scorePlaying={scorePlaying}
                        activeSection={activeSection}
                        onPlayScore={playScore}
                      />
                    )}
                  </div>
                )}
                {/* In-page, not window.confirm: a native dialog stalls browser automation. */}
                <ConfirmDialog
                  isOpen={scoreDetailsConfirm}
                  title="Save tempo and key to dataset"
                  message={`Replace the dataset song’s tempo and key with the score’s (${scaledScoreBpm} BPM, ${scoreKey})? The current .txt is kept as a backup.`}
                  confirmLabel="Save"
                  onCancel={() => setScoreDetailsConfirm(false)}
                  onConfirm={() => {
                    setScoreDetailsConfirm(false);
                    void saveScoreDetails();
                  }}
                />
                {leadSheetMode && (
                  <CoverResizeHandle
                    label="Resize lyrics and lead sheet"
                    direction="vertical"
                    onMouseDown={startScoreResize}
                  />
                )}
                {leadSheetMode && (
                  <Yue2CoverScore
                    height={scoreHeight}
                    wide={scoreWidth > 400}
                    sourceReady={
                      (sourceMode === 'musicxml' ? !!sheetAbc.trim() : !!sourceAudioUrl) &&
                      !isUploading
                    }
                    sourceMode={sourceMode}
                    readiness={readiness}
                    preparing={sheetPreparing}
                    error={sheetError}
                    abc={prep.doc.abc}
                    sourceKey={sourceKey}
                    approved={!!approvedSheet && approvedSheet.key === sourceKey}
                    onAbcChange={(value) => {
                      prep.applyStructuralOp({ kind: 'replace', abc: value });
                    }}
                    readOnly={!(prep.editingStructure && prep.step === 'structure')}
                    onMoveSection={(index, bar) => {
                      prep.applyStructuralOp({ kind: 'move', index, bar });
                    }}
                    highlightBars={prep.step === 'structure' ? scoreHighlight : null}
                    play={scorePlay}
                    onPlaying={onScorePlaying}
                    scoreSource={sheetScoreSource}
                    chordQuality={chordQuality}
                    onSection={(index) => setActiveSectionOf({ abc: sheetAbc, index })}
                    onTranscribe={handleTranscribe}
                    onCancel={handleCancelSheet}
                  />
                )}

                {showMixer && sepStems && sepJobId && (
                  <StemMixer
                    jobId={sepJobId}
                    stems={sepStems}
                    controls={stemControls}
                    onControlsChange={setStemControls}
                    onClose={() => setShowMixer(false)}
                  />
                )}
              </div>

              <CoverResizeHandle
                label="Resize lyrics and score column"
                direction="horizontal"
                onMouseDown={(e) => startResize(e, scoreWidth, setScoreWidth, 320, 1200)}
              />
    </>
  );
}
