// AitkPrepareAdvanced.tsx — the collapsed "dataset preparation and model paths"
// section of the joint training card.

import type { Dispatch, ReactElement, SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import type { TrainingJobSummary, Yue2JointTrainRequest } from '@/services/trainingApi';
import type { PrepareForm } from '../yue2AitkFormStorage';

export function AitkPrepareAdvanced({
  defaultsAvailable,
  missingDefaults,
  active,
  preparing,
  starting,
  yue2RunAllActive,
  refreshDefaults,
  field,
  prepare,
  setPrepare,
  form,
  prepareDataset,
  presetLoading,
  preparePending,
  prepareJob,
  cancelPending,
  stopPrepare,
}: {
  defaultsAvailable: boolean | null;
  missingDefaults: string[];
  active: boolean;
  preparing: boolean;
  starting: boolean;
  yue2RunAllActive: boolean;
  refreshDefaults: () => void;
  field: (
    label: string,
    key: string,
    type?: string,
    source?: unknown,
    update?: (value: string) => void,
    info?: string,
    meta?: string,
    onReset?: () => void,
  ) => ReactElement;
  prepare: PrepareForm;
  setPrepare: Dispatch<SetStateAction<PrepareForm>>;
  form: Yue2JointTrainRequest;
  prepareDataset: () => void;
  presetLoading: boolean;
  preparePending: boolean;
  prepareJob: TrainingJobSummary | null;
  cancelPending: boolean;
  stopPrepare: () => void;
}) {
  const { t } = useTranslation();
  return (
    <details className="mt-4 rounded-lg border border-zinc-300/70 dark:border-white/10 bg-white/50 dark:bg-black/10 p-3">
      <summary className="cursor-pointer text-xs font-semibold text-zinc-700 dark:text-zinc-300">
        {t(
          'trainingStudio.yue2.method.autoPrepareAdvanced',
          'Advanced: dataset preparation and model paths',
        )}
      </summary>
      <p className="text-[11px] text-zinc-500 mt-1">
        {t(
          'trainingStudio.yue2.method.autoPrepareHint',
          'Preparation runs automatically at the start of training. These controls are only needed for custom paths, manual preparation or resuming a run.',
        )}
      </p>
      {(defaultsAvailable === false || missingDefaults.length > 0) && (
        <p className="mt-2 text-[11px] text-amber-700 dark:text-amber-300">
          {t(
            'trainingStudio.yue2.method.defaultsMissing',
            'Model paths were not found automatically. Install the YuE2 training assets in Model Manager or enter their paths here.',
          )}{' '}
          {missingDefaults.join('; ')}
        </p>
      )}
      <details className="mt-3">
        <summary className="cursor-pointer text-[11px] font-medium text-zinc-600 dark:text-zinc-400">
          {t('trainingStudio.yue2.method.advancedPaths', 'Advanced paths and provenance')}
        </summary>
        <button
          type="button"
          disabled={active || preparing || starting || yue2RunAllActive}
          onClick={() => refreshDefaults()}
          className="mt-2 text-xs text-amber-700 dark:text-amber-300 hover:underline"
        >
          {t('trainingStudio.yue2.method.refreshPaths', 'Check installed assets again')}
        </button>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-3">
          {field(
            t('trainingStudio.yue2.method.legacyManifest', 'Existing YuE2 manifest'),
            'legacyManifest',
            'text',
            prepare,
            (value) => setPrepare((previous) => ({ ...previous, legacyManifest: value })),
            t(
              'trainingStudio.yue2.method.legacyManifestInfo',
              'On-disk path to the legacy YuE2 manifest that native preparation converts from. Usually filled in automatically from the dataset; set it by hand only to prepare from a different manifest.',
            ),
          )}
          {field(
            t('trainingStudio.yue2.method.tokenizer', 'Tokenizer path'),
            'tokenizer',
            'text',
            prepare,
            (value) => setPrepare((previous) => ({ ...previous, tokenizer: value })),
            t(
              'trainingStudio.yue2.method.tokenizerInfo',
              'On-disk path to the YuE2 text/audio tokenizer used to prepare the dataset. Usually filled in automatically once the YuE2 training assets are installed.',
            ),
          )}
          {field(
            t('trainingStudio.yue2.method.prepareOutput', 'New prepared output directory'),
            'output',
            'text',
            prepare,
            (value) => setPrepare((previous) => ({ ...previous, output: value })),
            t(
              'trainingStudio.yue2.method.prepareOutputInfo',
              'Where native preparation writes the converted dataset (latents, codes, lead sheets). Leave the default unless you want a second prepared copy of this dataset.',
            ),
          )}
          {field(
            t('trainingStudio.yue2.method.vae', 'VAE model'),
            'vae',
            'text',
            prepare.models,
            (value) =>
              setPrepare((previous) => ({
                ...previous,
                models: { ...previous.models, vae: value },
              })),
            t(
              'trainingStudio.yue2.method.vaeInfo',
              'On-disk path to the YuE2 VAE checkpoint used to encode audio during preparation. Usually filled in automatically once installed in Model Manager.',
            ),
          )}
          {field(
            t('trainingStudio.yue2.method.semantic', 'Semantic tokenizer'),
            'semantic',
            'text',
            prepare.models,
            (value) =>
              setPrepare((previous) => ({
                ...previous,
                models: { ...previous.models, semantic: value },
              })),
            t(
              'trainingStudio.yue2.method.semanticInfo',
              'On-disk path to the semantic tokenizer model used during preparation. Usually filled in automatically once installed in Model Manager.',
            ),
          )}
          {field(
            t('trainingStudio.yue2.method.sheetsage', 'SheetSage model'),
            'sheetsage',
            'text',
            prepare.models,
            (value) =>
              setPrepare((previous) => ({
                ...previous,
                models: { ...previous.models, sheetsage: value },
              })),
            t(
              'trainingStudio.yue2.method.sheetsageInfo',
              'On-disk path to the SheetSage lead-sheet model used during preparation. Usually filled in automatically once installed in Model Manager.',
            ),
          )}
        </div>
      </details>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-3">
        {form.resume?.trim() &&
          field(
            t('trainingStudio.yue2.method.resumeDataset', 'Prepared manifest for resume'),
            'dataset',
            'text',
            form,
            undefined,
            t(
              'trainingStudio.yue2.method.resumeDatasetInfo',
              'The prepared dataset manifest that matches the run being resumed by record below. Filled in automatically when a resume record is set; only needed if you are pointing at a different prepared copy.',
            ),
          )}
      </div>
      <button
        type="button"
        onClick={prepareDataset}
        disabled={
          presetLoading ||
          preparing ||
          active ||
          starting ||
          preparePending ||
          yue2RunAllActive ||
          !prepare.legacyManifest ||
          !prepare.checkpoint ||
          !prepare.tokenizer ||
          !prepare.output ||
          !prepare.models.vae ||
          !prepare.models.semantic ||
          !prepare.models.sheetsage
        }
        className="mt-3 px-3 py-1.5 rounded-lg text-xs font-semibold border border-amber-500/50 text-amber-700 dark:text-amber-300 hover:bg-amber-500/10 disabled:opacity-40"
      >
        {preparing
          ? t('trainingStudio.yue2.method.preparing', 'Preparing dataset…')
          : t('trainingStudio.yue2.method.prepare', 'Prepare native dataset')}
      </button>
      {prepareJob && (
        <span className="ml-3 text-[11px] text-zinc-600 dark:text-zinc-400">
          {prepareJob.status} · {prepareJob.phase || 'waiting'}
        </span>
      )}
      {preparing && (
        <button
          type="button"
          disabled={cancelPending}
          onClick={stopPrepare}
          className="ml-3 text-xs text-red-600 dark:text-red-400 hover:underline"
        >
          {t('trainingStudio.yue2.method.cancel', 'Stop')}
        </button>
      )}
      {prepareJob?.error && (
        <div className="mt-2 text-xs text-red-600 dark:text-red-400">{prepareJob.error}</div>
      )}
    </details>
  );
}
