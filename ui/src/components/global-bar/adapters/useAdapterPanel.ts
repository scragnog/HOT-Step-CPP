// useAdapterPanel.ts — everything the adapter panel knows: the store slice, the
// folder scan, the planner-adapter list and the derived stack maths.
//
// The sections below are rendering only; they receive what this hook computes.
//
import React, { useCallback, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { aceModelsOptions, lmAdaptersOptions } from '@/queries/global-models/options';
import { queryManager } from '@/queries/invalidation';
import { adapterApi } from '@/services/api';
import { usePersistedState } from '@/hooks/usePersistedState';
import { errorMessage } from '@/utils/format/errorMessage';
import { baseName } from '@/utils/paths/baseName';
import { useGlobalParamsSlice } from '@/stores/globalParamsStore';
import type { AdapterFile } from '@/types';
import { isPresent } from '@/utils/guards';
import { ADAPTER_KEYS, GROUP_DEFAULTS, GROUP_INFO, deriveTriggerWord } from './adapterCatalog';
import {
  effectiveScale as effectiveScaleOf,
  stackHasWindows,
  windowEndPct,
  windowStartPct,
  windowStepsFromPct,
  type StackEntry,
} from './adapterMath';

export function useAdapterPanel() {
  const gp = useGlobalParamsSlice(ADAPTER_KEYS);
  const client = useQueryClient();
  const [showGroupScales, setShowGroupScales] = usePersistedState(
    'hs-adapterAccordion-groupScales',
    false,
  );
  const [fileBrowserOpen, setFileBrowserOpen] = useState(false);
  const [scanError, setScanError] = useState<string | null>(null);

  // The folder scan is a one-shot command, not an observed feed: it writes no
  // server state and its answer only seeds this panel, so it is a mutation.
  const scanMut = useMutation({
    mutationFn: (dir: string) => adapterApi.scan(dir),
    onMutate: () => setScanError(null),
    onSuccess: (result) => {
      if (result.files.length === 0) setScanError('No .safetensors files found in this folder');
    },
    onError: (err) => setScanError(errorMessage(err) || 'Failed to scan folder'),
  });
  const adapterFiles: AdapterFile[] = scanMut.data?.files ?? [];
  const scanning = scanMut.isPending;
  const { data: models } = useQuery(aceModelsOptions());
  const ditModels = models?.models?.dit ?? [];

  const folder = gp.lmAdapterFolder || '';
  const lmOptions = React.useMemo(() => lmAdaptersOptions(folder), [folder]);
  const lmQuery = useQuery(lmOptions);
  const lmAdapters = lmQuery.data?.adapters ?? [];
  const refreshLmAdapters = useCallback(() => {
    void queryManager.invalidate(client, lmOptions.queryKey);
  }, [client, lmOptions]);

  const fileBrowserMode = gp.advancedAdapters ? ('folder' as const) : ('file' as const);
  // In advanced mode the stack drives everything; in simple mode the single adapter does.
  const stack: StackEntry[] = gp.adapterStack || [];
  const hasWindows = stackHasWindows(stack);
  const primaryPath = gp.advancedAdapters ? stack[0]?.path || '' : gp.adapter;
  const hasAdapter = gp.advancedAdapters ? stack.length > 0 : !!gp.adapter;
  const triggerWord = deriveTriggerWord(primaryPath);
  // Every stacked adapter contributes its trigger word (matches what is injected
  // into the caption server-side).
  const stackTriggerWords = stack
    .map((e) => deriveTriggerWord(e.path))
    .filter(isPresent)
    .join(', ');
  const adapterFilename = baseName(gp.adapter);
  const fileLabel = (p: string) => baseName(p) || p;

  // Sum/Blend distinction only matters with 2+ adapters; a single adapter just
  // has a "Strength".
  const isBlend = gp.adapterStackMode === 'blend';
  const multiStack = stack.length >= 2;
  const stackWeightSum = stack.reduce((acc, e) => acc + (e.scale || 0), 0);
  const effectiveScale = (weight: number) =>
    effectiveScaleOf({
      weight,
      isBlend,
      multiStack,
      budget: gp.adapterStackBudget ?? 0.75,
      weightSum: stackWeightSum,
      count: stack.length,
    });

  const allDefault = GROUP_INFO.every(
    (g) => gp.adapterGroupScales[g.key] === (GROUP_DEFAULTS[g.key] ?? 1.0),
  );

  const handleGroupScaleChange = (key: keyof typeof gp.adapterGroupScales, value: number) => {
    gp.setAdapterGroupScales({ ...gp.adapterGroupScales, [key]: value });
  };

  const resetGroupScales = () =>
    gp.setAdapterGroupScales({
      self_attn: 1.0,
      cross_attn: 1.0,
      mlp: 1.0,
      cond_embed: 1.0,
      time_embed: 0.0,
      proj_in: 0.0,
    });

  const handleScan = useCallback(
    (dir?: string) => {
      const target = dir || gp.adapterFolder;
      if (!target) return;
      scanMut.mutate(target);
    },
    [gp.adapterFolder, scanMut],
  );

  const handleBrowseSelect = (path: string) => {
    setFileBrowserOpen(false);
    if (gp.advancedAdapters) {
      gp.setAdapterFolder(path);
      handleScan(path);
    } else {
      gp.setAdapter(path);
    }
  };

  const setWindowPct = (path: string, sPct: number, ePct: number) => {
    const { stepStart, stepEnd } = windowStepsFromPct(sPct, ePct);
    gp.setAdapterStackWindow(path, stepStart, stepEnd);
  };

  return {
    gp,
    // catalog data / panel state
    showGroupScales,
    setShowGroupScales,
    fileBrowserOpen,
    setFileBrowserOpen,
    fileBrowserMode,
    scanError,
    scanning,
    adapterFiles,
    ditModels,
    lmAdapters,
    lmQuery,
    refreshLmAdapters,
    handleScan,
    handleBrowseSelect,
    // derived
    stack,
    hasWindows,
    hasAdapter,
    primaryPath,
    adapterFilename,
    triggerWord,
    stackTriggerWords,
    fileLabel,
    isBlend,
    multiStack,
    effectiveScale,
    allDefault,
    handleGroupScaleChange,
    resetGroupScales,
    winStartPct: windowStartPct,
    winEndPct: windowEndPct,
    setWindowPct,
  };
}
