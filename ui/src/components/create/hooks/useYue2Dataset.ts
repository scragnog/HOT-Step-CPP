import { useCallback, useEffect, useRef, useState } from 'react';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';
import { useQuery } from '@tanstack/react-query';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import { writePersistedState } from '@/hooks/usePersistedState';
import { trainingQueries } from '@/queries/training-data/queries';
import type { TrainingDatasetSummary } from '@/services/trainingApi';
import { useBackendStore } from '@/stores/backendStore';
import { useTrainingStore } from '@/stores/trainingStore';
import {
  YUE2_BACKEND_ID,
  YUE2_CAPTION_DATASET_KEY,
  YUE2_CAPTION_SOURCES_KEY,
  ensureYue2CaptionSource,
  hasStoredYue2CaptionSelection,
  readYue2CaptionDataset,
  readYue2CaptionSelection,
  readYue2CaptionSources,
  writeYue2CaptionSelection,
  yue2CaptionAdapterPath,
  type Yue2CaptionSelection,
  type Yue2SourceTrack,
} from '@/utils/lyrics/yue2CaptionSource';

const NO_DATASETS: TrainingDatasetSummary[] = [];

/** YuE2 caption dataset: keyed by training DATASET id, not by adapter path: a
 *  run folder can be moved by hand and the cleanup job can sweep a run's
 *  prepared cache, and neither has anything to do with the dataset the
 *  captions actually belong to (see utils/lyrics/yue2CaptionSource.ts header).
 *  `hs-yue2CaptionDataset` is the dataset in force here — set by a
 *  Send-to-Create handoff or by the Dataset dropdown — and when it is empty
 *  this falls back to whatever dataset the engine's resident adapter was
 *  trained on, without writing that guess back. */
export function useYue2Dataset(opts: { yue2Mode: boolean; caption: string }) {
  const { yue2Mode, caption } = opts;
  const adapterPath = useBackendStore((s) =>
    yue2CaptionAdapterPath(
      s.models[YUE2_BACKEND_ID]?.defaults as Record<string, unknown> | undefined,
    ),
  );
  const hasCatalogue = useBackendStore((s) => !!s.models[YUE2_BACKEND_ID]);
  const fetchBackendModels = useBackendStore((s) => s.fetchModels);
  const [ds, setDs] = useState<{
    datasetId: string;
    datasetName: string;
    tracks: Yue2SourceTrack[];
  }>({ datasetId: '', datasetName: '', tracks: [] });
  const [sourcePending, setSourcePending] = useState(false);
  const [sourceError, setSourceError] = useState('');
  const [datasetChoice, setDatasetChoice] = useState<string>(() => readYue2CaptionDataset());
  const trainingWorker = useTrainingStore((s) => s.trainingWorker);
  const datasetsQuery = useQuery({
    ...trainingQueries.datasets(trainingWorker),
    enabled: yue2Mode,
  });
  const datasetOptions: TrainingDatasetSummary[] = datasetsQuery.data ?? NO_DATASETS;
  const [selection, setSelection] = useState<Yue2CaptionSelection>({ mode: 'custom' });
  const resolveSeq = useRef(0);
  const selectionKeyRef = useRef('');
  // The caption as it stands right now, for the effect below — which must not
  // re-run on every keystroke, and so cannot have it as a dependency. Synced in
  // its own effect rather than during render, and declared FIRST so it is
  // already current by the time the effect below reads it.
  const captionRef = useRef(caption);
  useEffect(() => {
    captionRef.current = caption;
  });

  // The Adapters cluster is what normally loads the catalogue, and it only
  // mounts while that dropdown is open — so ask for it here rather than have
  // this control depend on the user having opened an unrelated panel first.
  useEffect(() => {
    if (yue2Mode && !hasCatalogue) void fetchBackendModels(YUE2_BACKEND_ID);
  }, [yue2Mode, hasCatalogue, fetchBackendModels]);

  // The catalogue for the Dataset dropdown — every dataset, not just the ones
  // with a YuE2 adapter, since the block is meant to be reachable even for a
  // base-model render whose dataset just happens to carry captions too.
  const resolveDataset = useCallback(async () => {
    const seq = ++resolveSeq.current;
    if (!yue2Mode) {
      setSourcePending(false);
      setSourceError('');
      setDs({ datasetId: '', datasetName: '', tracks: [] });
      if (selectionKeyRef.current !== '') {
        selectionKeyRef.current = '';
        setSelection({ mode: 'custom' });
      }
      return;
    }
    setSourcePending(true);
    setSourceError('');
    const explicit = readYue2CaptionDataset();
    setDatasetChoice(explicit);
    const src = explicit
      ? await ensureYue2CaptionSource({ dataset: explicit })
      : adapterPath
        ? await ensureYue2CaptionSource({ adapter: adapterPath })
        : { datasetId: '', datasetName: '', tracks: [] };
    if (seq === resolveSeq.current) {
      setDs(src);
      setSourceError(src.error || '');
      setSourcePending(false);
      const datasetId = src.datasetId;
      if (!datasetId) {
        if (selectionKeyRef.current !== '') {
          selectionKeyRef.current = '';
          setSelection({ mode: 'custom' });
        }
      } else if (selectionKeyRef.current !== datasetId) {
        selectionKeyRef.current = datasetId;
        // Automatic is the default, so resolving a captioned dataset can take over
        // a caption box the user has already typed into. Stash what is in it the
        // first time that happens, so Custom hands their own words back instead of
        // the dataset track's. Only when nothing is stashed yet: a later visit must
        // not overwrite the stash with the dataset caption now sitting in the box.
        // ...but not over a prompt that is already written (#163).
        const sel = hasStoredYue2CaptionSelection(datasetId)
          ? readYue2CaptionSelection(datasetId)
          : (captionRef.current || '').trim()
            ? { mode: 'custom' as const }
            : readYue2CaptionSelection(datasetId);
        if (sel.mode !== 'custom' && sel.customCaption === undefined) {
          sel.customCaption = captionRef.current;
          writeYue2CaptionSelection(datasetId, sel);
        }
        setSelection(sel);
      }
    }
  }, [yue2Mode, adapterPath]);

  useAsyncEffect(resolveDataset);

  // A Send-to-Create handoff writes both keys with the same-tab StorageEvent
  // `write()` fires (useAudioGeneration.sendToCreate), so this fires in the
  // same tab too, not only cross-tab. The dataset itself is re-resolved either
  // way; the handoff additionally carries a mode/track/custom pick that has to
  // land on THAT dataset's stored selection before the resolve reads it.
  useGlobalEvent('storage', (e) => {
    if (e.key === YUE2_CAPTION_SOURCES_KEY) {
      const handoff = readYue2CaptionSources();
      if (handoff) {
        writeYue2CaptionSelection(handoff.datasetId, {
          mode: handoff.mode,
          selectedName: handoff.selectedName,
          customCaption: handoff.customCaption,
        });
      }
    }
    if (e.key === YUE2_CAPTION_SOURCES_KEY || e.key === YUE2_CAPTION_DATASET_KEY)
      void resolveDataset();
  });

  // The Dataset dropdown itself — writes the explicit choice ('' for None,
  // which then falls back to the adapter-resolved dataset above) and lets the
  // storage listener do the re-resolve, the same as every other write here.
  const setDatasetPick = useCallback((value: string) => {
    writePersistedState(YUE2_CAPTION_DATASET_KEY, value);
  }, []);

  // The Dataset dropdown is reachable whenever there is a dataset to name —
  // chosen, adapter-resolved, or simply available to pick — even before any
  // dataset has captioned tracks to offer.
  const blockVisible =
    yue2Mode && (!!ds.datasetId || !!adapterPath || datasetOptions.length > 0);

  return {
    adapterPath,
    ds,
    sourcePending,
    sourceError,
    datasetChoice,
    datasetOptions,
    selection,
    setSelection,
    blockVisible,
    setDatasetPick,
  };
}
