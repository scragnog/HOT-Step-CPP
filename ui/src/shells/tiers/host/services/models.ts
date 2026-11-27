import { useEffect, useEffectEvent, useMemo } from 'react';
import { params, useBackendModels, useParam, useVram, type SkinModelCatalogue } from '../../../../skin-api';
import { defineService } from '../../app/register/services.ts';
import type { ModelCatalogue } from '../../app/services/models.ts';
import { useDesk } from '../../app/store/desk.ts';
import type { EngineId } from '../../definitions/types.ts';
import { listKey, selectionKey, type VramFigures } from '../../derive.ts';

const catalogues: Partial<Record<EngineId, ModelCatalogue>> = {};
const heartmulaFields = {
  variant: 'heartmulaVariant', global: 'heartmulaGlobalModel', local: 'heartmulaLocalModel',
  flow: 'heartmulaFlowModel', scalar_decoder: 'heartmulaScalarDecoderModel', lmAdapter: 'heartmulaAdapter',
} as const;

/** Freeze all selections, including an empty adapter, before the durable queue accepts a job. */
export function heartmulaSnapshot(selection = catalogues.heartmula?.selection): Record<string, string> {
  if (!selection) throw new Error('HeartMuLa models are still loading. Try again once they are ready.');
  return Object.fromEntries(Object.entries(heartmulaFields).map(([bucket, field]) => [field, selection[bucket] ?? '']));
}
const ACE_MODEL_PARAMS = {
  dit: 'ditModel',
  lm: 'lmModel',
  vae: 'vaeModel',
  embedding: 'embeddingModel',
} as const;
let figures: VramFigures | undefined;

export function registerModels(): void {
  defineService('models', {
    catalogue: async engine => catalogues[engine] ?? { buckets: {}, selection: {} },
    vram: async () => {
      if (!figures) throw new Error('GPU memory is unavailable');
      return figures;
    },
  });
}

function useCatalogue(engine: EngineId, aceSelection?: ModelCatalogue['selection']): void {
  const models = useBackendModels(engine);
  const selectAceDefaults = useEffectEvent((buckets: SkinModelCatalogue['buckets']) => {
    if (!aceSelection) return;
    for (const [bucket, param] of Object.entries(ACE_MODEL_PARAMS)) {
      const first = buckets[bucket]?.[0];
      if (first && !aceSelection[bucket]) params.set(param, first);
    }
  });
  useEffect(() => {
    if (models) selectAceDefaults(models.buckets);
  }, [models]);

  useEffect(() => {
    if (!models) return;

    const previous = catalogues[engine];
    const buckets = Object.fromEntries(Object.entries(models.buckets).map(([bucket, files]) => [
      bucket,
      files.map(file => ({ value: file, label: file, gb: (models.sizes[bucket]?.[file] ?? 0) / 1024 ** 3 })),
    ]));
    const selection = Object.fromEntries(Object.entries(models.buckets).flatMap(([bucket, files]) => {
      let selected = models.selected[bucket];
      if (aceSelection) {
        const aceKey = bucket === 'dit' ? 'synth_model' : bucket === 'lm' ? 'lm_model' : bucket;
        // Prefer a valid Classic selection, then the server default. Classic also picks an installed file on first use.
        selected = [aceSelection[bucket], selected, models.selected[aceKey]].find(file => files.includes(file)) ?? files[0];
      }
      return selected ? [[bucket, selected]] : [];
    }));
    // Some selections (notably the adapter) have no model bucket. Empty selections are restored by heartmulaSnapshot.
    if (engine === 'heartmula') Object.assign(selection, models.selected);
    catalogues[engine] = { buckets, selection };

    // The desk merges updates by key. Publish empty entries for buckets or defaults the server removed.
    const bucketNames = new Set([...Object.keys(previous?.buckets ?? {}), ...Object.keys(buckets)]);
    const selectionNames = new Set([...Object.keys(previous?.selection ?? {}), ...Object.keys(selection)]);
    useDesk.getState().told({
      lists: Object.fromEntries([...bucketNames].map(bucket => [
        listKey({ from: 'models', bucket }, engine), buckets[bucket] ?? [],
      ])),
      selection: Object.fromEntries([...selectionNames].map(bucket => [
        selectionKey(engine, bucket), selection[bucket] ?? '',
      ])),
    });
  }, [engine, models, aceSelection]);
}

export function useModelsBridge(): void {
  const dit = useParam<string>('ditModel').value;
  const lm = useParam<string>('lmModel').value;
  const vae = useParam<string>('vaeModel').value;
  const embedding = useParam<string>('embeddingModel').value;
  const aceSelection = useMemo(() => ({ dit, lm, vae, embedding }), [dit, lm, vae, embedding]);
  useCatalogue('ace', aceSelection);
  useCatalogue('minimax-m3');
  useCatalogue('yue2');
  useCatalogue('sa3');
  useCatalogue('heartmula');

  const totalMb = useVram()?.totalMb;
  useEffect(() => {
    if (!totalMb || totalMb < 0) return;
    // The host reports card capacity. The per-engine estimates require their own source.
    figures = { card: totalMb / 1024, engines: {} };
    useDesk.getState().told({ vram: figures });
  }, [totalMb]);
}
