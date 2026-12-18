// useCoverSourceActions.ts — Cover Studio: extracted from CoverStudio.tsx.

import { useMutation } from '@tanstack/react-query';
import { useEffect } from 'react';
import { useLatest } from '@/hooks/useLatest';
import { apiClient, ApiError } from '../../../services/httpClient';
import { lireekApi } from '../../../services/lireekApi';
import { getTrackCache, saveTrackCacheEntry } from '@/components/cover-studio/source/coverStudioUtils';
import type { CoverLeadSheetSource } from '../../../../../server/src/contracts/studioWorkflows';
import { leadSheetScoreUpdate } from '../lyrics/leadSheetSource';
import { songParams } from '@/utils/songs/params';
import { coverWorkflowApi, waitForCoverJob, type CoverDraftResult } from '@/services/coverWorkflowApi';
import { coverLyricWorkflowApi as workflowApi } from '@/queries/cover-lyrics/workflows';
import { errorMessage } from '@/utils/format/errorMessage';
import { isCoverSourceConsumed, markCoverSourceConsumed } from '../coverSourceHandoff';
import type { useCoverStudioState } from './useCoverStudioState';
import type { useCoverSheetPrep } from './useCoverSheetPrep';
import type { useCoverMetadata } from './useCoverMetadata';

type Deps = Pick<
  ReturnType<typeof useCoverStudioState> &
  ReturnType<typeof useCoverSheetPrep> &
  ReturnType<typeof useCoverMetadata>,
  'coverSource' | 't' | 'token' | 'mm3Mode' | 'setSourceMode' | 'songArtist' | 'setSongArtist' | 'songTitle' | 'setSongTitle' | 'setLyrics' | 'setLyricsSource' | 'setDatasetAnalysis' | 'sheetScoreSource' | 'setSheetScoreSource' | 'setChordQuality' | 'leadSheetSource' | 'setLeadSheetSource' | 'sourceFileName' | 'setSourceFileName' | 'setSourceAudioUrl' | 'setSourceAssetId' | 'coverDraftId' | 'setCoverDraftId' | 'coverDraftRevision' | 'setCoverDraftRevision' | 'setSourceSongId' | 'setMetadata' | 'setAnalysis' | 'useDetectedDetails' | 'uploadMut' | 'setIsAnalyzing' | 'setSourceChanging' | 'sourceChangeRef' | 'sourceHydratedRef' | 'sourceLookupRef' | 'lyricEditRef' | 'instrumentalEditRef' | 'coverWorkflowJobRef' | 'openUploadedAsset' | 'setTempoScale' | 'setPitchShift' | 'setBpmCorrection' | 'setBpmOverride' | 'setKeyOverride' | 'setInstrumental' | 'setArtistCaption' | 'selectedSource' | 'sheetRequestRef' | 'sheetPreparing' | 'setSheetError' | 'setSheetAudioUrl' | 'setApprovedSheet' | 'clearStems' | 'showToast' | 'captionRequestRef' | 'captionJobRef' | 'acceptTranscript' | 'applyDatasetMetadata' | 'lookupDatasetMetadata'
>;

export function useCoverSourceActions(st: Deps) {
  const {
  coverSource, t, token, mm3Mode, setSourceMode, songArtist, setSongArtist, songTitle,
  setSongTitle, setLyrics, setLyricsSource, setDatasetAnalysis, sheetScoreSource,
  setSheetScoreSource, setChordQuality, leadSheetSource, setLeadSheetSource, sourceFileName,
  setSourceFileName, setSourceAudioUrl, setSourceAssetId, coverDraftId, setCoverDraftId,
  coverDraftRevision, setCoverDraftRevision, setSourceSongId, setMetadata, setAnalysis,
  useDetectedDetails, uploadMut, setIsAnalyzing, setSourceChanging, sourceChangeRef,
  sourceHydratedRef, sourceLookupRef, lyricEditRef, instrumentalEditRef, coverWorkflowJobRef,
  openUploadedAsset, setTempoScale, setPitchShift, setBpmCorrection, setBpmOverride,
  setKeyOverride, setInstrumental, setArtistCaption, selectedSource, sheetRequestRef,
  sheetPreparing, setSheetError, setSheetAudioUrl, setApprovedSheet, clearStems, showToast,
  captionRequestRef, captionJobRef, acceptTranscript, applyDatasetMetadata, lookupDatasetMetadata,
  } = st;
  // ── "Send to Cover Studio" — load a library track as the cover source (#61) ──
  const loadCoverSource = () => {
    if (!coverSource || isCoverSourceConsumed(coverSource.timestamp)) return;
    setSourceMode('audio');
    markCoverSourceConsumed(coverSource.timestamp);
    const s = coverSource.song;
    captionRequestRef.current++;
    if (captionJobRef.current && token)
      void workflowApi.cancel(captionJobRef.current).catch(() => {});
    if (coverWorkflowJobRef.current && token)
      void workflowApi.cancel(coverWorkflowJobRef.current).catch(() => {});
    const gpData = songParams(s);
    const audioUrl = s.audioUrl || s.audio_url || '';
    setSourceAssetId('');
    setCoverDraftId('');
    setCoverDraftRevision(0);
    setSourceSongId(String(s.id));
    const lookup = ++sourceLookupRef.current;
    const lyricEdit = lyricEditRef.current,
      instrumentalEdit = instrumentalEditRef.current;
    setLyricsSource(null);
    setDatasetAnalysis(false);
    setSheetScoreSource(null);
    clearStems();

    // Source audio — reuse the track's server URL directly (loadSourceAudio
    // resolves /audio/ paths server-side), so no re-upload is needed.
    setSourceAudioUrl(audioUrl);
    setSourceFileName(s.title || 'Library track');
    setMetadata({
      artist: s.artistName || '',
      title: s.title || '',
      album: '',
      duration: typeof s.duration === 'number' ? s.duration : null,
    });

    // Text + style descriptions
    setSongTitle(s.title || '');
    if (s.artistName) setSongArtist(s.artistName);
    setLyrics(s.lyrics || gpData.lyrics || '');
    setArtistCaption(mm3Mode ? '' : s.style || s.caption || gpData.caption || '');

    // Instrumental / vocal intent
    const lyr = (s.lyrics || gpData.lyrics || '').trim().toLowerCase();
    setInstrumental(gpData.instrumental === true || lyr === '' || lyr === '[instrumental]');

    // Reset transforms/overrides from any previous source
    // Detection off: the new source starts at the 120 / C major default, never the old song's values.
    setAnalysis(useDetectedDetails ? null : { bpm: 120, key: 'C major' });
    setBpmCorrection(1);
    setKeyOverride(null);
    setBpmOverride(null);
    setTempoScale(1.0);
    setPitchShift(0);

    // BPM/key — (A) use the track's stored metadata, else (B) analyze the source.
    const storedBpm = s.bpm ?? gpData.bpm;
    const storedKey = s.key_scale || gpData.keyScale;
    void (async () => {
      const dataset = await lookupDatasetMetadata({ songId: String(s.id) });
      if (
        sourceLookupRef.current !== lookup ||
        applyDatasetMetadata(dataset || { matched: false }, lyricEdit, instrumentalEdit)
      )
        return;
      if (!useDetectedDetails) return;
      if (storedBpm && storedKey) {
        setAnalysis({
          bpm: Number(storedBpm),
          key: String(storedKey),
          scale: String(storedKey).split(' ')[1],
        });
      } else if (audioUrl) {
        setIsAnalyzing(true);
        try {
          // Silent: a failed analysis just leaves the 120 / C major defaults.
          const d = await apiClient.post<{ bpm?: number; key?: string; scale?: string }>(
            '/analyze',
            { audioUrl },
            { silent: true },
          );
          if (sourceLookupRef.current === lookup)
            setAnalysis({
              bpm: d.bpm || 120,
              key: `${d.key || 'C'} ${d.scale || 'major'}`,
              scale: d.scale,
            });
        } catch {
          /* leave defaults; user can override */
        } finally {
          // Unconditional: a guarded reset stuck the spinner forever when the
          // source switched to one that needed no analysis (stored bpm/key).
          setIsAnalyzing(false);
        }
      }
    })();
    showToast(t('cover.loadedFromLibrary', 'Loaded source from library'));
  };
  const loadCoverSourceRef = useLatest(loadCoverSource);
  // Source identity owns this load; edits to the form must not re-apply it.
  useEffect(() => {
    loadCoverSourceRef.current();
  }, [coverSource?.timestamp, loadCoverSourceRef]);

  const changeLeadSheetSource = async (choice: CoverLeadSheetSource) => {
    if (sourceChangeRef.current || sheetPreparing || choice === selectedSource) return;
    if (!coverDraftId || !coverDraftRevision) {
      setLeadSheetSource(choice);
      return;
    }
    sourceChangeRef.current = true;
    setSourceChanging(true);
    const lookup = sourceLookupRef.current;
    const request = ++sheetRequestRef.current;
    setSheetError('');
    try {
      const { job } = await coverWorkflowApi.source(coverDraftId, coverDraftRevision, choice);
      const done = await waitForCoverJob(
        job.id,
        () => sourceLookupRef.current !== lookup || sheetRequestRef.current !== request,
      );
      if (sourceLookupRef.current !== lookup || sheetRequestRef.current !== request) return;
      const result = done.result as CoverDraftResult;
      sourceHydratedRef.current = result.documentId;
      setCoverDraftRevision(result.revision);
      setLeadSheetSource(result.leadSheetSource ?? choice);
      setApprovedSheet(null);
      setSheetAudioUrl('');
      // An imported score (dataset or MusicXML) is the user's own notation: only the transcriber label moves.
      if (sheetScoreSource === 'dataset' || sheetScoreSource === 'musicxml') return;
      const score = leadSheetScoreUpdate(result);
      acceptTranscript(score.abc, []);
      setSheetScoreSource(score.scoreSource);
      setChordQuality(score.chordQuality);
    } catch (err) {
      if (sourceLookupRef.current === lookup) setSheetError((err as Error).message);
    } finally {
      sourceChangeRef.current = false;
      setSourceChanging(false);
    }
  };

  const handleFileSelected = async (file: File) => {
    if (!token) {
      showToast(t('cover.signInFirst'));
      return;
    }
    if (sourceChangeRef.current || sheetPreparing) return;
    const existing =
      coverDraftId && coverDraftRevision
        ? { documentId: coverDraftId, revision: coverDraftRevision }
        : undefined;
    const choice = existing ? selectedSource : (leadSheetSource ?? undefined);
    sourceChangeRef.current = true;
    setSourceChanging(true);
    setSourceMode('audio');
    const lookup = ++sourceLookupRef.current;
    if (coverWorkflowJobRef.current)
      void workflowApi.cancel(coverWorkflowJobRef.current).catch(() => {});
    captionRequestRef.current++;
    if (captionJobRef.current) void workflowApi.cancel(captionJobRef.current).catch(() => {});
    setSourceAssetId('');
    setCoverDraftId('');
    setCoverDraftRevision(0);
    const lyricEdit = lyricEditRef.current,
      instrumentalEdit = instrumentalEditRef.current;
    // The last source's lyrics never carry over: the sidecar, cache or a search fills them.
    setLyrics('');
    setLyricsSource(null);
    setDatasetAnalysis(false);
    setSheetScoreSource(null);
    setSourceAudioUrl('');
    setSourceSongId('');
    clearStems();
    setSourceFileName(file.name);
    setAnalysis(useDetectedDetails ? null : { bpm: 120, key: 'C major' });
    setBpmCorrection(1);
    setBpmOverride(null);
    setKeyOverride(null);

    // Check track cache
    const cached = getTrackCache()[file.name];
    if (cached) {
      showToast(t('cover.loadedFromCache'));
      if (cached.artist) setSongArtist(cached.artist);
      if (cached.title) setSongTitle(cached.title);
      if (cached.lyrics) setLyrics(cached.lyrics);
      setMetadata({
        artist: cached.artist || '',
        title: cached.title || '',
        album: cached.album || '',
        duration: cached.duration,
      });
      if (useDetectedDetails && Number.isFinite(cached.bpm) && cached.key)
        setAnalysis({ bpm: cached.bpm, key: cached.key, scale: cached.scale });
      // Still upload the file
      try {
        const d = await uploadMut.mutateAsync({
          path: '/upload/audio',
          files: [{ field: 'audio', file }],
        });
        if (sourceLookupRef.current !== lookup) return;
        setSourceAudioUrl(d.audio_url || '');
        setSourceAssetId(d.asset_id || '');
        setIsAnalyzing(true);
        const opened = await openUploadedAsset(
          d.asset_id || '',
          lookup,
          Number.isFinite(cached.bpm) && cached.key
            ? {
                metadata: {
                  artist: cached.artist || '',
                  title: cached.title || '',
                  album: cached.album || '',
                  duration: cached.duration ?? null,
                },
                analysis: { bpm: cached.bpm, key: cached.key, scale: cached.scale },
              }
            : undefined,
          choice,
          existing,
        );
        if (useDetectedDetails && opened?.analysis) setAnalysis(opened.analysis);
        const dataset = await lookupDatasetMetadata({ sourceAudioUrl: d.audio_url });
        if (sourceLookupRef.current === lookup && dataset)
          applyDatasetMetadata(dataset, lyricEdit, instrumentalEdit);
      } catch (err) {
        // Transport failures already toast via the global handler; surface only
        // domain errors (a failed cover-draft job throws a plain Error).
        if (!(err instanceof ApiError)) showToast(errorMessage(err));
      } finally {
        sourceChangeRef.current = false;
        setSourceChanging(false);
        if (sourceLookupRef.current === lookup) {
          setIsAnalyzing(false);
        }
      }
      return;
    }

    // Full pipeline
    let extractedArtist = '',
      extractedTitle = '',
      extractedAlbum = '';
    let extractedDuration: number | null = null;
    try {
      // Upload once; the Node workflow reads metadata and analyses that asset.
      const upData = await uploadMut.mutateAsync({
        path: '/upload/audio',
        files: [{ field: 'audio', file }],
      });
      if (sourceLookupRef.current !== lookup) return;
      const audioUrl = upData.audio_url || '';
      setSourceAudioUrl(audioUrl);
      setSourceAssetId(upData.asset_id || '');
      setIsAnalyzing(true);

      const opened = await openUploadedAsset(
        upData.asset_id || '',
        lookup,
        undefined,
        choice,
        existing,
      );
      if (sourceLookupRef.current !== lookup) return;
      if (opened?.metadata) {
        setMetadata(opened.metadata);
        extractedArtist = opened.metadata.artist;
        extractedTitle = opened.metadata.title;
        extractedAlbum = opened.metadata.album;
        extractedDuration = opened.metadata.duration;
        if (extractedArtist) setSongArtist(extractedArtist);
        if (extractedTitle) setSongTitle(extractedTitle);
      }

      const dataset = await lookupDatasetMetadata({ sourceAudioUrl: audioUrl });
      if (sourceLookupRef.current !== lookup) return;
      if (dataset && applyDatasetMetadata(dataset, lyricEdit, instrumentalEdit)) return;

      // 3. Essentia analysis
      let bpm = 120,
        key = 'C major',
        scale: string | undefined;
      let analysed = false;
      if (opened?.analysis) {
        const d = opened.analysis;
        bpm = d.bpm;
        key = d.key;
        scale = d.scale;
        analysed = true;
        if (useDetectedDetails && sourceLookupRef.current === lookup)
          setAnalysis({ bpm, key, scale });
      }
      // 4. Cache. Only a real analysis goes in: with Essentia unavailable the
      // 120 / C major fallback was cached and came back labelled "detected" on
      // every later load of the same file (#131).
      saveTrackCacheEntry(file.name, {
        artist: extractedArtist,
        title: extractedTitle,
        album: extractedAlbum,
        duration: extractedDuration,
        ...(analysed ? { bpm, key, scale } : {}),
      });
    } catch (err) {
      // Transport failures already toast via the global handler; surface only
      // domain errors (a failed cover-draft job throws a plain Error).
      if (!(err instanceof ApiError)) showToast(`Error: ${errorMessage(err)}`);
    } finally {
      sourceChangeRef.current = false;
      setSourceChanging(false);
      if (sourceLookupRef.current === lookup) {
        setIsAnalyzing(false);
      }
    }
  };

  // ── Lyrics search ──
  const searchLyricsMut = useMutation({
    mutationFn: ({ artist, title }: { artist: string; title: string }) =>
      lireekApi.searchSongLyrics(artist, title),
    onSuccess: (result, vars) => {
      setLyrics(result.lyrics);
      setLyricsSource(null);
      if (result.title) setSongTitle(result.title);
      showToast(t('cover.lyricsFound'));
      if (sourceFileName)
        saveTrackCacheEntry(sourceFileName, {
          lyrics: result.lyrics,
          artist: vars.artist,
          title: result.title || vars.title,
        });
    },
    onError: (err) => {
      // Transport failures already toast via the global handler; surface only
      // domain errors (no lyrics found, etc.).
      if (!(err instanceof ApiError)) showToast(errorMessage(err) || t('cover.noLyricsFound'));
    },
  });
  const isSearchingLyrics = searchLyricsMut.isPending;
  const handleSearchLyrics = () => {
    if (!songArtist.trim() || !songTitle.trim()) {
      showToast(t('cover.enterArtistTitle'));
      return;
    }
    lyricEditRef.current++;
    searchLyricsMut.mutate({ artist: songArtist.trim(), title: songTitle.trim() });
  };


  return {
    changeLeadSheetSource, handleFileSelected, isSearchingLyrics, handleSearchLyrics,
  };
}
