// useCoverBuildFlow.tsx — Cover Studio: extracted from CoverStudio.tsx.

import { addManualQueueItem, updateManualQueueItem } from '@/stores/audioGenQueueStore';
import { yue2CoverContentMissing, sourceDraftPending } from '@/components/cover-studio/source/coverStudioUtils';
import { structureHash } from '@/utils/lyrics/yue2Prepare';
import { mm3CoverReady } from '../mm3/mm3CoverState';
import { clampCoverAr } from '../build/yue2CoverSettings';
import { Yue2BuildPage } from '../build/Yue2Build';
import { buildCaption, buildNext, draftText, finishSavedBuild, useYue2Build, type BuildSettings } from '../build/yue2BuildModel';
import { barRanges } from '@/utils/abc/abcSectionMove';
import { coverWorkflowApi } from '@/services/coverWorkflowApi';
import { buildSettingsOf, coverChoicesFor, coverScoreKeyLabel } from '../model/coverSettings';
import type { useCoverStudioState } from './useCoverStudioState';
import type { useCoverSheetPrep } from './useCoverSheetPrep';
import type { useCoverGenerationHelpers } from './useCoverGenerationHelpers';

/** Builds with a Save song queued or rendering: Delete build waits, because the render reads the build's files. */
const _savingBuilds = new Map<string, number>();

type Deps = Pick<
  ReturnType<typeof useCoverStudioState> &
  ReturnType<typeof useCoverSheetPrep> &
  ReturnType<typeof useCoverGenerationHelpers>,
  't' | 'token' | 'audioTransformMode' | 'yue2Mode' | 'heartmulaMode' | 'flashMode' | 'mm3Mode' | 'mm3Cover' | 'heartmulaTags' | 'sourceMode' | 'songArtist' | 'songTitle' | 'lyrics' | 'sourceAudioUrl' | 'sourceAssetId' | 'coverDraftId' | 'coverDraftRevision' | 'instrumental' | 'renderMode' | 'artistCaption' | 'setBuildMode' | 'buildSessionId' | 'setBuildSessionId' | 'buildLyricsDraft' | 'setBuildLyricsDraft' | 'coverVoices' | 'setCoverVoices' | 'coverTempoMode' | 'setCoverTempoMode' | 'coverBpm' | 'setCoverBpm' | 'coverKeyShift' | 'setCoverKeyShift' | 'coverCfgScale' | 'setCoverCfgScale' | 'coverArStrength' | 'setCoverArStrength' | 'sheetAbc' | 'scoreSections' | 'approvedSheet' | 'setIsGenerating' | 'sourceKey' | 'setHeartmulaError' | 'showToast' | 'prep' | 'confirmedPair' | 'prepareBlock' | 'renderInstrumental' | 'renderLyrics' | 'resolvedCaption' | 'activeYue2Ar' | 'activeYue2Nar' | 'targetYue2Artist' | 'coverDraftFor' | 'coverRenderInput' | 'trackCoverRender' | 'submitCoverWorkflow' | 'buildLyricsSource' | 'canGenerate' | 'flashCoverBlock'
>;

export function useCoverBuildFlow(st: Deps) {
  const {
  t, token, audioTransformMode, yue2Mode, heartmulaMode, flashMode, mm3Mode, mm3Cover, heartmulaTags,
  sourceMode, songArtist, songTitle, lyrics, sourceAudioUrl, sourceAssetId, coverDraftId,
  coverDraftRevision, instrumental, renderMode, artistCaption, setBuildMode, buildSessionId,
  setBuildSessionId, buildLyricsDraft, setBuildLyricsDraft, coverVoices, setCoverVoices,
  coverTempoMode, setCoverTempoMode, coverBpm, setCoverBpm, coverKeyShift, setCoverKeyShift,
  coverCfgScale, setCoverCfgScale, coverArStrength, setCoverArStrength, sheetAbc, scoreSections,
  approvedSheet, setIsGenerating, sourceKey, setHeartmulaError, showToast, prep, confirmedPair,
  prepareBlock, renderInstrumental, renderLyrics, resolvedCaption, activeYue2Ar, activeYue2Nar,
  targetYue2Artist, coverDraftFor, coverRenderInput, trackCoverRender, submitCoverWorkflow,
  buildLyricsSource, canGenerate, flashCoverBlock,
  } = st;
  // A build starts from the confirmed pair, so a lyrics draft written before its first session has nowhere to go
  // (the server refuses lyrics that differ from the confirmed ones); the session's own lyrics are edited after it starts.
  const buildLyrics =
    renderInstrumental || yue2Mode ? null : draftText(buildLyricsDraft, buildLyricsSource);
  const build = useYue2Build(token, buildSessionId, setBuildSessionId, {
    text: buildLyrics,
    set: (text) =>
      setBuildLyricsDraft(
        text === null || text === lyrics ? null : { source: buildLyricsSource, text },
      ),
  });
  const buildSession = build.session && build.session.id === buildSessionId ? build.session : null;
  const nextBuild = buildNext(buildSession);
  /** Build-page lyric edits go to the session; before one exists the build follows the confirmed pair. */
  const applyBuildLyrics = async (text: string) => {
    if (!buildSession && !build.loading) {
      showToast(
        'Start the build first, then edit its lyrics. Until then it uses the lyrics confirmed on the Prepare page.',
      );
      return false;
    }
    return build.applyLyrics(text);
  };
  /** What a Build starts from: the Prepare page's choices as a cover input (the server writes the params
   *  and checks them as a render would), or null with a toast when it cannot start yet. The session's own
   *  params stand in once there is a session (the hook only starts one when it has none). */
  const buildStart = async (): Promise<Record<string, unknown> | null> => {
    if (buildSession) return buildSession.params;
    const block = yue2CoverBlock();
    if (block) {
      showToast(block);
      return null;
    }
    try {
      return { cover: { ...coverRenderInput(), ...(await coverDraftFor()) } };
    } catch (err) {
      showToast((err as Error).message);
      return null;
    }
  };
  const generateBuildTakes = async (
    to: number,
    count: number,
    caption: string,
    lyrics: Record<string, string>,
    newChords: boolean,
  ) => {
    const start = await buildStart();
    return start
      ? build.generate(start, to, count, caption, lyrics, newChords).then(Boolean)
      : false;
  };
  const setPrepareSettings = (s: BuildSettings) => {
    setCoverVoices(s.voices);
    if (typeof s.tempo === 'number') {
      setCoverTempoMode('set');
      setCoverBpm(s.tempo);
    } else setCoverTempoMode(s.tempo);
    setCoverKeyShift(s.keyShift);
    setCoverCfgScale(s.cfgScale);
    setCoverArStrength(clampCoverAr(s.arStrength));
  };
  // The Build page's settings row: the Prepare page's settings until a build
  // exists, the build's until its first keep, then a fresh build. The Prepare
  // page follows every applied change, so it and a fresh build agree.
  const applyBuildSettings = async (s: BuildSettings) => {
    if (buildSession && !buildSession.kept.length) {
      const choices = coverChoicesFor(String(buildSession.params.yue2Abc ?? ''), s);
      if (!(await build.settings({ ...choices, arStrength: clampCoverAr(s.arStrength) }))) return;
    }
    setPrepareSettings(s);
    if (buildSession?.kept.length) build.startOver();
  };
  const planBuild = async (upcoming: string[], finished: boolean) => {
    const start = await buildStart();
    if (start) void build.plan(start, upcoming, finished);
  };
  // Save song: an ordinary render of the kept codec stream, so it gets the
  // usual post-processing and library save. The server renders it from the
  // session's own params; the studio only names the session.
  const saveBuild = () => {
    if (!token || !buildSession?.kept.length) return;
    const sessionId = buildSession.id;
    const title = String(buildSession.params.title || 'Cover');
    const qId = addManualQueueItem({
      title,
      artistName: String(buildSession.params.artistName || ''),
      caption: String(buildSession.params.caption || ''),
    });
    updateManualQueueItem(qId, { stage: 'Preparing…' });
    setIsGenerating(true);
    _savingBuilds.set(sessionId, (_savingBuilds.get(sessionId) ?? 0) + 1);
    void (async () => {
      // Only a saved song starts the next build, and only if this build is
      // still the open one; any other outcome keeps it for a retry.
      if ((await trackCoverRender(qId, () => coverWorkflowApi.buildSave(sessionId))) === null)
        finishSavedBuild(sessionId);
      const left = (_savingBuilds.get(sessionId) ?? 1) - 1;
      if (left > 0) _savingBuilds.set(sessionId, left);
      else _savingBuilds.delete(sessionId);
    })();
    showToast('Saving the build as a song: it is in the queue');
  };
  // The Build page's view of what is being built: the session's own settings
  // once it exists, the Prepare page's until then.
  const renderBuildPage = () => {
    const draftBlock = buildSession ? '' : yue2CoverBlock();
    const params = buildSession?.params ?? null;
    const abc = String(params?.yue2Abc ?? (approvedSheet?.abc || sheetAbc));
    const sections =
      buildSession?.sections ??
      scoreSections.map((x) => ({ label: x.label, startBar: x.startBar }));
    return (
      <Yue2BuildPage
        session={buildSession}
        sections={sections}
        totalBars={barRanges(abc).reduce((n, r) => Math.max(n, r.bar), 0)}
        lyrics={
          buildSession ? String(buildSession.params.lyrics ?? '') : (buildLyrics ?? renderLyrics)
        }
        prepareLyrics={renderLyrics}
        onApplyLyrics={applyBuildLyrics}
        loading={build.loading}
        settings={
          buildSession
            ? buildSettingsOf(buildSession.params)
            : {
                voices: coverVoices,
                tempo: coverTempoMode === 'set' ? coverBpm : coverTempoMode,
                keyShift: coverKeyShift,
                cfgScale: coverCfgScale,
                arStrength: coverArStrength,
              }
        }
        onSettings={(s) => void applyBuildSettings(s)}
        keyLabel={coverScoreKeyLabel(abc)}
        sourceBpm={Number(abc.match(/^Q:[^=\r\n]*=\s*(\d+(?:\.\d+)?)/m)?.[1] ?? 120)}
        title={[
          params ? params.artist : targetYue2Artist,
          params?.title ??
            (songArtist ? `${songTitle || 'Cover'} (${songArtist} Cover)` : songTitle || 'Cover'),
        ]
          .filter(Boolean)
          .join(' - ')}
        scoreAbc={abc}
        recordingUrl={sourceMode === 'audio' && prep.recordingSeekAvailable ? sourceAudioUrl : ''}
        blocked={
          buildSession
            ? ''
            : draftBlock
              ? `${draftBlock} on the Prepare page.`
              : !canGenerate
                ? 'Finish the Prepare page first.'
                : ''
        }
        busy={build.busy}
        error={build.error}
        caption={params ? buildCaption(params) : draftBlock ? '' : artistCaption}
        onOccurrenceLyrics={(edits) => void build.occurrenceLyrics(edits)}
        onOccurrenceOctave={(edits) => build.occurrenceOctave(edits)}
        onGenerate={generateBuildTakes}
        onPlan={(u, f) => void planBuild(u, f)}
        onCancel={() => void build.cancel()}
        onKeep={(take, crop, count) => void build.keep(take, crop, count)}
        onDelete={(take) => void build.remove(take)}
        onUndo={(section) => void build.undo(section)}
        onStartOver={build.startOver}
        onDeleteBuild={() =>
          buildSession && _savingBuilds.has(buildSession.id)
            ? showToast(
                'A Save song render is queued for this build; delete it once that finishes.',
              )
            : void build.deleteBuild()
        }
        onSave={saveBuild}
        onCrop={(take, frame, mode) => void build.crop(take, frame, mode)}
        onTrim={(take, seconds) => void build.trim(take, seconds)}
        onPreview={() => void build.preview()}
        onBack={() => setBuildMode(false)}
      />
    );
  };

  /** Why a YuE2 cover of the approved score cannot start yet, or '' when it can. */
  const yue2CoverBlock = (): string => {
    if (!confirmedPair) return prepareBlock || 'Confirm the score structure and lyrics first';
    if (
      !approvedSheet ||
      approvedSheet.key !== sourceKey ||
      structureHash(approvedSheet.abc) !== confirmedPair.structureHash
    )
      return 'Approve the confirmed score first';
    return (
      yue2CoverContentMissing({
        caption: resolvedCaption,
        lyrics: renderLyrics,
        instrumental: renderInstrumental,
      }) || ''
    );
  };

  const handleGenerate = () => {
    if (flashMode) {
      const block = flashCoverBlock();
      if (block) {
        showToast(block);
        return;
      }
      submitCoverWorkflow();
      return;
    }
    if (heartmulaMode) {
      setHeartmulaError('');
      if (
        !token ||
        !coverDraftId ||
        !coverDraftRevision ||
        !sourceAssetId ||
        sourceMode !== 'audio'
      ) {
        setHeartmulaError(
          t(
            'cover.heartmula.uploadRequired',
            'Upload a source recording before submitting a HeartMuLa cover.',
          ),
        );
        return;
      }
      if (!confirmedPair || !approvedSheet || approvedSheet.key !== sourceKey) {
        setHeartmulaError(
          prepareBlock ||
            t(
              'cover.heartmula.approveRequired',
              'Confirm the score and lyrics, then approve the score in Prepare.',
            ),
        );
        return;
      }
      if (
        Object.values(heartmulaTags).some((value) => value.length > 512 || /[[\];\r\n]/.test(value))
      ) {
        setHeartmulaError(
          t(
            'cover.heartmula.invalidTags',
            'Use up to 512 characters per tag field, without brackets, semicolons or line breaks.',
          ),
        );
        return;
      }
      submitCoverWorkflow();
      return;
    }
    if (mm3Mode) {
      if (
        !token ||
        !sourceAudioUrl ||
        !coverDraftId ||
        !coverDraftRevision ||
        !mm3CoverReady(mm3Cover, sourceAudioUrl)
      )
        return;
      submitCoverWorkflow();
      return;
    }
    if (audioTransformMode) {
      if (
        !token ||
        !sourceAudioUrl ||
        !coverDraftId ||
        !coverDraftRevision ||
        !artistCaption.trim()
      )
        return;
      submitCoverWorkflow();
      return;
    }
    if (!token || (sourceMode === 'audio' && !sourceAudioUrl)) {
      showToast(t('cover.missingSrcOrLyrics'));
      return;
    }
    if (sourceDraftPending({ sourceMode, sourceAssetId, coverDraftId, coverDraftRevision })) {
      showToast('Source is still being prepared');
      return;
    }
    if (yue2Mode && !confirmedPair) {
      showToast(prepareBlock || 'Confirm the score structure and lyrics first');
      return;
    }
    if (!yue2Mode && !instrumental && !lyrics.trim()) {
      showToast('Enter lyrics or enable Instrumental mode');
      return;
    }
    if (yue2Mode && renderMode !== 'base' && (!activeYue2Ar || !activeYue2Nar)) {
      showToast('Choose both YuE2 adapter halves');
      return;
    }
    if (yue2Mode) {
      const block = yue2CoverBlock();
      if (block) {
        showToast(block);
        return;
      }
    }
    submitCoverWorkflow();
  };


  return {
    build, buildSession, nextBuild, renderBuildPage, handleGenerate,
  };
}
