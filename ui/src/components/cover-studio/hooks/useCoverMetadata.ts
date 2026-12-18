// useCoverMetadata.ts — Cover Studio: extracted from CoverStudio.tsx.

import { apiClient } from '../../../services/httpClient';
import { yue2CoverApi, type Yue2CoverDatasetMetadata } from '@/services/yue2CoverApi';
import { type Mm3SourceFacts } from '../mm3/Mm3CoverPanel';
import type { useCoverStudioState } from './useCoverStudioState';
import type { useCoverSheetPrep } from './useCoverSheetPrep';

type Deps = Pick<
  ReturnType<typeof useCoverStudioState> &
  ReturnType<typeof useCoverSheetPrep>,
  't' | 'token' | 'setLyrics' | 'setLyricsSource' | 'setDatasetAnalysis' | 'setSheetScoreSource' | 'setChordQuality' | 'sourceAudioUrl' | 'sourceAssetId' | 'setSourceAssetId' | 'coverDraftId' | 'coverDraftRevision' | 'sourceSongId' | 'metadata' | 'analysis' | 'setAnalysis' | 'useDetectedDetails' | 'uploadMut' | 'sourceLookupRef' | 'lyricEditRef' | 'instrumentalEditRef' | 'openUploadedAsset' | 'setInstrumental' | 'setScoreSections' | 'adoptScore'
>;

export function useCoverMetadata(st: Deps) {
  const {
  t, token, setLyrics, setLyricsSource, setDatasetAnalysis, setSheetScoreSource, setChordQuality,
  sourceAudioUrl, sourceAssetId, setSourceAssetId, coverDraftId, coverDraftRevision, sourceSongId,
  metadata, analysis, setAnalysis, useDetectedDetails, uploadMut, sourceLookupRef, lyricEditRef,
  instrumentalEditRef, openUploadedAsset, setInstrumental, setScoreSections, adoptScore,
  } = st;
  const applyDatasetMetadata = (
    data: Yue2CoverDatasetMetadata,
    lyricEdit: number,
    instrumentalEdit: number,
  ): boolean => {
    if (!data.matched) return false;
    if (data.abc) {
      adoptScore(data.abc);
      setScoreSections(data.sections || []);
      setSheetScoreSource('dataset');
      setChordQuality('provided');
    }
    if (!data.metadataAvailable || data.bpm == null || !data.key) return false;
    if (lyricEditRef.current === lyricEdit) {
      setLyrics(data.lyrics || '');
      setLyricsSource(instrumentalEditRef.current === instrumentalEdit ? 'dataset-sidecar' : null);
    }
    if (instrumentalEditRef.current === instrumentalEdit)
      setInstrumental(data.isInstrumental === true);
    if (useDetectedDetails) {
      setAnalysis({ bpm: data.bpm, key: data.key, scale: data.key.split(' ')[1] });
      setDatasetAnalysis(true);
    }
    return true;
  };

  const lookupDatasetMetadata = async (input: { songId?: string; sourceAudioUrl?: string }) => {
    if (!token) return null;
    try {
      return await yue2CoverApi.sourceMetadata(input);
    } catch {
      return null;
    }
  };

  const prepareMm3Source = async (signal: AbortSignal): Promise<Mm3SourceFacts> => {
    const lookup = sourceLookupRef.current;
    const data = await yue2CoverApi.sourceMetadata(
      sourceSongId ? { songId: sourceSongId } : { sourceAudioUrl },
    );
    signal.throwIfAborted();
    let facts =
      data.metadataAvailable && data.bpm && data.key
        ? { bpm: data.bpm, key: data.key, scale: data.key.split(' ')[1] }
        : analysis;
    if (!facts) {
      const found = await apiClient.post<{ bpm: number; key: string; scale?: string }>('/analyze', {
        audioUrl: sourceAudioUrl,
      });
      signal.throwIfAborted();
      facts = { bpm: found.bpm, key: `${found.key} ${found.scale || 'major'}`, scale: found.scale };
    }
    if (lookup !== sourceLookupRef.current) throw new DOMException('Source changed', 'AbortError');
    // Library sends and older drafts need the same asset-backed render document as uploads.
    if (!coverDraftId || !coverDraftRevision) {
      let assetId = sourceAssetId;
      if (!assetId) {
        const audio = await apiClient.get<Blob>(sourceAudioUrl, {
          baseURL: '',
          responseType: 'blob',
          signal,
        });
        const uploaded = await uploadMut.mutateAsync({
          path: '/upload/audio',
          files: [
            {
              field: 'audio',
              file: audio,
              name: sourceAudioUrl.split('/').pop() || 'cover-source.wav',
            },
          ],
        });
        signal.throwIfAborted();
        if (lookup !== sourceLookupRef.current)
          throw new DOMException('Source changed', 'AbortError');
        assetId = uploaded.asset_id || '';
        setSourceAssetId(assetId);
      }
      if (!assetId)
        throw new Error(
          t('cover.mm3.assetMissing', 'Source upload did not return an asset. Retry.'),
        );
      await openUploadedAsset(
        assetId,
        lookup,
        metadata ? { metadata, analysis: facts } : undefined,
      );
      signal.throwIfAborted();
    }
    setAnalysis(facts);
    setDatasetAnalysis(!!data.metadataAvailable);
    setLyrics(data.lyrics || '');
    return {
      ...facts,
      lyrics: data.lyrics || '',
      mm3Caption: data.mm3Caption || '',
      instrumental: data.isInstrumental === true,
      origin: data.metadataAvailable ? 'dataset' : 'analysis',
    };
  };


  return {
    applyDatasetMetadata, lookupDatasetMetadata, prepareMm3Source,
  };
}
