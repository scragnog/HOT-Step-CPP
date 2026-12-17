// CodesCard.tsx — YuE2 stage 2: the discrete codes the AR half predicts.
//
// Cut from Yue2ArTrainCard.tsx (frontend-architecture.md §6, one part per
// commit), which retired once this was its last stage. `status` arrives as a
// PROP from the one useYue2ArStatus() call in Yue2TrainStages, which owns the
// loading gate and the status-fetch error banner; the card writes into the same
// yue2_preprocess.json stage 1 starts. The defaults are not duplicated here:
// every number is a view of `status.defaults`.
//
// NO LICENCE BANNER: Yue2TrainStages renders YUE2_LICENSE_NOTICE once.

import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Loader2,
  Waves,
} from 'lucide-react';
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  type Yue2ArStatus,
  type Yue2TokenizeRequest,
} from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import {
  useYue2Tokenizer,
  YUE2_TOKENIZER_LABELS,
  type Yue2TokenizerId,
} from '@/components/cover-studio/build/yue2Tokenizer';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import { Yue2StageCard } from '../Yue2StageCard';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { BTN_STAGE, LABEL, useStageEdits } from '@/components/training-studio/lib/yue2CardUi';
import { CheckField, NumField, TextField } from './stageForm';


// ── Stage 2: codes ──────────────────────────────────────────────────────────

interface TokenizeForm {
  decode: 'auto' | 'ffmpeg';
  only: string;
  limit: number;
  force: boolean;
}

export const Yue2TokenizeCard: React.FC<{
  datasetId: string;
  status: Yue2ArStatus;
  onDone: () => void;
}> = ({ datasetId, status, onDone }) => {
  const { t } = useTranslation();
  const activeJob = useActiveTrainingJob();
  const startYue2Tokenize = useTrainingStore((s) => s.startYue2Tokenize);
  const [busy, setBusy] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [edits, setEdits] = useStageEdits<TokenizeForm>('tokenize', datasetId);
  const tokenizerPick = useYue2Tokenizer();

  const stage = status.stages.tokenize;
  const tokenizer: Yue2TokenizerId = stage.tokenizer ?? tokenizerPick.choice.training;
  const choices =
    stage.tokenizers ??
    (Object.keys(YUE2_TOKENIZER_LABELS) as Yue2TokenizerId[]).map((id) => ({
      id,
      label: YUE2_TOKENIZER_LABELS[id],
      installed: true,
      registryId: '',
    }));
  const pickTokenizer = async (id: Yue2TokenizerId) => {
    await tokenizerPick.set({ training: id });
    onDone(); // the status names the chosen file and what is missing for it
  };
  const d = stage.defaults;
  const base: TokenizeForm = { decode: d.decode, only: d.only, limit: d.limit, force: d.force };
  const form: TokenizeForm = { ...base, ...edits };
  const set = <K extends keyof TokenizeForm>(k: K, v: TokenizeForm[K]) =>
    setEdits((e) => ({ ...e, [k]: v }));
  const reset = <K extends keyof TokenizeForm>(k: K) =>
    setEdits((e) => {
      const rest = { ...e };
      delete rest[k];
      return rest;
    });

  const jobRunning = activeJob?.status === 'queued' || activeJob?.status === 'running';
  const mine = activeJob?.kind === 'yue2-tokenize';
  const codes = stage.status;
  const needsLatents = !status.stages.preprocess.done;
  const blocked = stage.missing.length > 0;

  const run = async () => {
    setBusy(true);
    try {
      const body: Yue2TokenizeRequest = {
        decode: form.decode,
        ...(form.only.trim() ? { only: form.only.trim() } : {}),
        ...(form.limit > 0 ? { limit: form.limit } : {}),
        force: form.force,
        tokenizer,
      };
      await startYue2Tokenize(body);
    } finally {
      setBusy(false);
      onDone();
    }
  };

  const action = blocked ? (
    <div className="flex items-start gap-2 text-xs text-amber-600 dark:text-amber-400">
      <AlertTriangle size={14} className="mt-0.5 flex-shrink-0" />
      <span>
        {t(
          'trainingStudio.yue2ar.tokMissing',
          'Missing: {{files}}. Install it from the Model Manager, or pick a tokenizer you have — nothing ' +
            'in generation needs it, so a fresh install will not have it.',
          { files: stage.missing.join(', ') },
        )}
      </span>
    </div>
  ) : (
    <div className="flex items-center gap-3 flex-wrap">
      <button
        onClick={() => void run()}
        disabled={busy || jobRunning || needsLatents}
        className={BTN_STAGE}
      >
        {busy ? <Loader2 size={12} className="animate-spin" /> : null}
        {stage.done
          ? t('trainingStudio.yue2ar.tokReRun', 'Tokenize again')
          : t('trainingStudio.yue2ar.tokRun', 'Tokenize')}
      </button>
      {needsLatents && (
        <span className="text-[11px] text-zinc-500">
          {t(
            'trainingStudio.yue2ar.needsLatents',
            'Encode the latents first — this stage reads the manifest preprocess writes, not the ' +
              'source folder.',
          )}
        </span>
      )}
    </div>
  );

  return (
    <Yue2StageCard
      icon={<Waves size={15} className="text-amber-500" />}
      title={t('trainingStudio.yue2ar.tokTitle', 'Codes')}
      done={stage.done}
      action={action}
      footer={
        mine &&
        activeJob && (
          <div className="mt-3 pt-3 border-t border-zinc-200 dark:border-white/10">
            <JobProgress />
          </div>
        )
      }
    >
      <p className="text-[11px] text-zinc-500 leading-relaxed mb-3">
        {t(
          'trainingStudio.yue2ar.tokBlurb',
          'Runs the sources the latent cache already names back through the semantic tokenizer and caches ' +
            'the codec ids. These are the TARGETS the AR half learns to predict, so without them there is ' +
            'nothing for it to train on. Re-running is cheap: a source whose codes are already complete is ' +
            'skipped.',
        )}
      </p>

      <label className="flex flex-col gap-1 mb-3 max-w-xs">
        <ParamLabel
          label={t('trainingStudio.yue2ar.tokenizer', 'Tokenizer')}
          className={LABEL}
          info={t(
            'trainingStudio.yue2ar.tokenizerHint',
            'Which tokenizer turns the audio into codes. v9 is the default and renders with the companion ' +
              'decoder adapter. WannabeTokenizer (by ManyOtherFunctions) is an alternative; adapters trained on ' +
              'its codes train and render without the companion, automatically. Changing it re-encodes every ' +
              'source on the next run.',
          )}
        />
        <StyledSelect
          accent="amber"
          value={tokenizer}
          onChange={(v) => void pickTokenizer(v)}
          options={choices.map((c) => ({
            value: c.id,
            label: c.installed
              ? c.label
              : `${c.label} (${t('trainingStudio.yue2ar.notInstalled', 'not installed')})`,
          }))}
        />
      </label>

      {!blocked && (
        <>
          <div className="text-[11px] text-zinc-500 leading-relaxed mb-3">
            {codes && codes.sourcesWithCodes > 0 ? (
              <span
                className={
                  codes.sourcesWithCodes >= codes.sources ? 'text-emerald-500' : 'text-amber-500'
                }
              >
                {t(
                  'trainingStudio.yue2ar.tokHave',
                  '{{done}} of {{total}} source(s) have codes, {{clips}} of {{clipTotal}} clip(s).',
                  {
                    done: codes.sourcesWithCodes,
                    total: codes.sources,
                    clips: codes.clipsWithCodes,
                    clipTotal: codes.clips,
                  },
                )}
                {codes.tokenizer ? ` · ${codes.tokenizer}` : ''}
              </span>
            ) : (
              t('trainingStudio.yue2ar.tokNone', 'No codes cached yet.')
            )}
            {stage.tokenizerFile && !codes && ` · ${stage.tokenizerFile}`}
          </div>

          {codes &&
            codes.tokenizer &&
            stage.tokenizerFile &&
            codes.tokenizer !== stage.tokenizerFile && (
              <div className="flex items-start gap-2 text-[11px] text-amber-600 dark:text-amber-400 mb-3">
                <AlertTriangle size={13} className="mt-0.5 flex-shrink-0" />
                <span>
                  {t(
                    'trainingStudio.yue2ar.tokMixed',
                    'These codes came from {{had}} and the chosen tokenizer is {{have}}. The next run re-encodes ' +
                      'every source with it; training on these codes until then uses {{had}}.',
                    { had: codes.tokenizer, have: stage.tokenizerFile },
                  )}
                </span>
              </div>
            )}

          <button
            onClick={() => setAdvanced((v) => !v)}
            className="flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
          >
            {advanced ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            {t('trainingStudio.yue2ar.advanced', 'Advanced')}
          </button>

          {advanced && (
            <div className="mt-3 pl-3 border-l-2 border-zinc-200 dark:border-white/10 grid grid-cols-2 md:grid-cols-4 gap-3">
              <label className="flex flex-col gap-1">
                <ParamLabel
                  label={t('trainingStudio.yue2ar.decode', 'Decoder')}
                  className={LABEL}
                  info={t(
                    'trainingStudio.yue2ar.decodeHint',
                    'Which decoder reads the source audio before tokenizing it. Must match what the latent ' +
                      'cache used: the codes and the latents are only frame-aligned because both came from ' +
                      'identically decoded samples.',
                  )}
                  onReset={form.decode !== base.decode ? () => reset('decode') : undefined}
                />
                <StyledSelect
                  accent="amber"
                  value={form.decode}
                  onChange={(v) => set('decode', v)}
                  options={[
                    { value: 'auto', label: 'auto' },
                    { value: 'ffmpeg', label: 'ffmpeg', disabled: !status.ffmpeg },
                  ]}
                />
              </label>
              <TextField
                label={t('trainingStudio.yue2ar.only', 'Name filter')}
                value={form.only}
                onChange={(v) => set('only', v)}
                defaultValue={base.only}
                onReset={() => reset('only')}
                hint={
                  t(
                    'trainingStudio.yue2ar.onlyHint',
                    'Case-insensitive. Blank = every source.',
                  ) as string
                }
              />
              <NumField
                label={t('trainingStudio.yue2ar.limit', 'Source limit')}
                value={form.limit}
                onChange={(v) => set('limit', v)}
                defaultValue={base.limit}
                onReset={() => reset('limit')}
                hint={t('trainingStudio.yue2ar.limitHint', '0 = no limit') as string}
              />
              <CheckField
                className="col-span-2 md:col-span-1 self-end pb-1.5"
                label={t('trainingStudio.yue2ar.tokForce', 'Re-encode cached sources')}
                checked={form.force}
                onChange={(v) => set('force', v)}
                defaultValue={base.force}
                onReset={() => reset('force')}
                hint={
                  t(
                    'trainingStudio.yue2ar.tokForceHint',
                    'Off, an already complete source is skipped — which is what makes a resumed run ' +
                      'cheap.',
                  ) as string
                }
              />
            </div>
          )}
        </>
      )}
    </Yue2StageCard>
  );
};
