import React from 'react';
import { AlertTriangle, Cpu, Loader2, PauseCircle, XCircle } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';
import { DatasetPicker } from '@/components/training-studio/shared/DatasetPicker';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import type { TrainGate } from '@/components/training-studio/lib/trainGates';
import type { useTrainingCapabilities, useTrainingDatasets } from '@/queries/training-data/hooks';
import type { useTrainingStore } from '@/stores/trainingStore';

type Capabilities = ReturnType<typeof useTrainingCapabilities>['data'];
type Datasets = NonNullable<ReturnType<typeof useTrainingDatasets>['data']>;
type Detail = ReturnType<typeof useTrainingStore.getState>['detail'];

export function AceHeader(): React.ReactElement {
  const { t } = useTranslation();
  return (
    <div className="flex items-start gap-3">
      <Cpu size={18} className="text-amber-500 mt-0.5 flex-shrink-0" />
      <div className="min-w-0">
        <h2 className="text-sm font-bold text-zinc-900 dark:text-white">
          {t('trainingStudio.train.title')}
        </h2>
        <p className="text-xs text-zinc-600 dark:text-zinc-400 mt-0.5">
          {t('trainingStudio.train.subtitle')}
        </p>
      </div>
    </div>
  );
}

export function AceGates(props: {
  gate: TrainGate;
  detail: Detail;
  capabilities: Capabilities;
  datasets: Datasets;
  onOpenDataset: (id: string) => void;
  onPhase: (phase: 'dataset' | 'preprocess') => void;
}): React.ReactElement | null {
  const { gate, detail, capabilities, datasets, onOpenDataset, onPhase } = props;
  const { t } = useTranslation();

  const header = <AceHeader />;


  // ── Gate 1: no dataset selected ─────────────────────────────────────────
  if (gate === 'pick-dataset') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className={`${CARD} flex flex-col gap-3`}>
          <p className="text-sm text-zinc-600 dark:text-zinc-400">
            {t('trainingStudio.train.pickDataset')}
          </p>
          <DatasetPicker datasets={datasets} onPick={(id) => onOpenDataset(id)} />
        </div>
      </div>
    );
  }

  if (gate === 'loading' || !detail || !capabilities) {
    return (
      <div className="flex min-h-[320px] w-full flex-1 items-center justify-center text-zinc-500 text-sm">
        <Loader2 size={18} className="animate-spin mr-2" /> …
      </div>
    );
  }

  // ── Gate 2: no ace-train binary ─────────────────────────────────────────
  if (gate === 'no-binary') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className="rounded-xl border border-red-500/25 bg-red-500/10 p-5 flex items-start gap-2 text-sm text-red-500 dark:text-red-400">
          <XCircle size={16} className="mt-0.5 flex-shrink-0" />
          {t('trainingStudio.train.noBinary')}
        </div>
      </div>
    );
  }

  // ── Gate 3: not built ───────────────────────────────────────────────────
  if (gate === 'needs-build') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-5 flex flex-col items-start gap-3">
          <div className="flex items-start gap-2 text-sm text-amber-600 dark:text-amber-400">
            <AlertTriangle size={16} className="mt-0.5 flex-shrink-0" />
            {t('trainingStudio.train.needsBuild')}
          </div>
          <button
            onClick={() => onPhase('dataset')}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 transition-colors"
          >
            {t('trainingStudio.preprocess.goToDataset')}
          </button>
        </div>
      </div>
    );
  }

  // Status still in flight on first open — deciding gate 4 needs it. Covers the
  // debounce window too (statusPending), not just the request itself.
  if (gate === 'status-loading') {
    return (
      <div className="flex min-h-[320px] w-full flex-1 items-center justify-center text-zinc-500 text-sm">
        <Loader2 size={18} className="animate-spin mr-2" /> …
      </div>
    );
  }

  // ── Gate 4: no preprocessed tensors ─────────────────────────────────────
  // Only when the status actually loaded — a failed read must not masquerade
  // as "you never preprocessed".
  if (gate === 'needs-preprocess') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-5 flex flex-col items-start gap-3">
          <div className="flex items-start gap-2 text-sm text-amber-600 dark:text-amber-400">
            <AlertTriangle size={16} className="mt-0.5 flex-shrink-0" />
            {t('trainingStudio.train.needsPreprocess')}
          </div>
          <button
            onClick={() => onPhase('preprocess')}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 transition-colors"
          >
            {t('trainingStudio.train.goToPreprocess')}
          </button>
        </div>
      </div>
    );
  }

  // ── Gate 5: another kind of job owns this dataset ───────────────────────
  // train-dit is NOT "another kind" — it is the second card on this very panel.
  if (gate === 'other-job') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
          <PauseCircle size={13} className="mt-0.5 flex-shrink-0" />
          {t('trainingStudio.train.otherJobRunning')}
        </div>
        <JobProgress />
      </div>
    );
  }
  return null;
}
