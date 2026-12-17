// SheetCard.tsx — YuE2 stage 3: the SheetSage2 lead sheet (`abc`/`abc_error`).
//
// Cut from Yue2ArTrainCard.tsx (frontend-architecture.md §6, one part per
// commit). Independent of codes/stems/align: SheetSage2 reads a source's own
// audio, not its codes or cursor spans. What it produces feeds --abc-dropout on
// the joint trainer (Yue2AitkTrainCard), not this card; the preview below it is
// SheetPreview.tsx.

import { AlertTriangle, ChevronDown, ChevronRight, FileText, Loader2 } from 'lucide-react';
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { Yue2ArStatus, Yue2SheetRequest } from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import { BTN_STAGE, useStageEdits } from '@/components/training-studio/lib/yue2CardUi';
import { Yue2StageCard } from '../Yue2StageCard';
import { CheckField, TextField } from './stageForm';
import { Yue2SheetPreview } from './SheetPreview';

// ── Stage: lead sheets ────────────────────────────────────────────────────
//
// Independent of codes/stems/align: SheetSage2 reads a source's own audio,
// not its codes or cursor spans. What it produces feeds --abc-dropout on the
// joint trainer (Yue2AitkTrainCard), not this card.

interface SheetForm {
  only: string;
  force: boolean;
  fast: boolean;
}

export const Yue2SheetCard: React.FC<{
  datasetId: string;
  status: Yue2ArStatus;
  onDone: () => void;
}> = ({ datasetId, status, onDone }) => {
  const { t } = useTranslation();
  const activeJob = useActiveTrainingJob();
  const startYue2Sheet = useTrainingStore((s) => s.startYue2Sheet);
  const [busy, setBusy] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [edits, setEdits] = useStageEdits<SheetForm>('sheet', datasetId);

  const stage = status.stages.sheet;
  const d = stage.defaults;
  const base: SheetForm = { only: d.only, force: d.force, fast: d.fast };
  const form: SheetForm = { ...base, ...edits };
  const set = <K extends keyof SheetForm>(k: K, v: SheetForm[K]) =>
    setEdits((e) => ({ ...e, [k]: v }));
  const reset = <K extends keyof SheetForm>(k: K) =>
    setEdits((e) => {
      const rest = { ...e };
      delete rest[k];
      return rest;
    });

  const jobRunning = activeJob?.status === 'queued' || activeJob?.status === 'running';
  const mine = activeJob?.kind === 'yue2-sheet';
  const abc = stage.status;
  const needsLatents = !status.stages.preprocess.done;
  const blocked = stage.missing.length > 0;

  const run = async () => {
    setBusy(true);
    try {
      const body: Yue2SheetRequest = {
        ...(form.only.trim() ? { only: form.only.trim() } : {}),
        force: form.force,
        fast: form.fast,
      };
      await startYue2Sheet(body);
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
          'trainingStudio.yue2ar.sheetMissing',
          'Missing: {{files}}. Install it from the Model Manager (yue2-sheetsage2-f16) — nothing in ' +
            'generation needs it, so a fresh install will not have it.',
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
          ? t('trainingStudio.yue2ar.sheetReRun', 'Transcribe again')
          : t('trainingStudio.yue2ar.sheetRun', 'Transcribe')}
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

  // The preview stays outside the fold: it is how you look at what the stage
  // produced, and it has its own open/close already.
  return (
    <Yue2StageCard
      icon={<FileText size={15} className="text-amber-500" />}
      title={t('trainingStudio.yue2ar.sheetTitle', 'Lead sheets')}
      done={stage.done}
      action={action}
      footer={
        <>
          {mine && activeJob && (
            <div className="mt-3 pt-3 border-t border-zinc-200 dark:border-white/10">
              <JobProgress />
            </div>
          )}
          {((mine && jobRunning) || (abc && abc.sourcesWithAbc + abc.sourcesWithError > 0)) && (
            <Yue2SheetPreview
              datasetId={datasetId}
              reloadKey={(abc?.sourcesWithAbc ?? 0) + (abc?.sourcesWithError ?? 0)}
              live={mine && jobRunning}
            />
          )}
        </>
      }
    >
      {mine && jobRunning && (
        <p className="text-[11px] text-amber-500 mb-2">
          {t(
            'trainingStudio.yue2ar.sheetLiveNote',
            'Lead sheets appear here as each source finishes.',
          )}
        </p>
      )}
      <p className="text-[11px] text-zinc-500 leading-relaxed mb-3">
        {t(
          'trainingStudio.yue2ar.sheetBlurb',
          "Transcribes each source's own audio into a SheetSage2 lead sheet (chords + melody), which " +
            '--abc-dropout on both trainers reads to draw the cot=full conditioning instead of cot=off. ' +
            'Optional: a source with no lead sheet simply always trains cot=off, same as before this ' +
            'stage existed. Roughly 4% of real tracks decode fine but fail to render — that shows up as ' +
            '"soft-failed", not an error, and those sources also always train cot=off.',
        )}
      </p>

      {!blocked && (
        <>
          <div className="text-[11px] text-zinc-500 leading-relaxed mb-3">
            {abc && abc.sourcesWithAbc + abc.sourcesWithError > 0 ? (
              <span className={stage.done ? 'text-emerald-500' : 'text-amber-500'}>
                {t(
                  'trainingStudio.yue2ar.sheetHave',
                  '{{done}} of {{total}} source(s) have a lead sheet, {{failed}} soft-failed (abc_error).',
                  { done: abc.sourcesWithAbc, total: abc.sources, failed: abc.sourcesWithError },
                )}
                {abc.sourcesWithRepair > 0 && (
                  <span className="text-amber-500">
                    {' '}
                    {t('trainingStudio.yue2ar.sheetRepaired', '{{count}} repaired.', {
                      count: abc.sourcesWithRepair,
                    })}
                  </span>
                )}
              </span>
            ) : (
              t('trainingStudio.yue2ar.sheetNone', 'No lead sheets cached yet.')
            )}
            {stage.sheetModelFile && ` · ${stage.sheetModelFile}`}
          </div>

          <button
            onClick={() => setAdvanced((v) => !v)}
            className="flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
          >
            {advanced ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            {t('trainingStudio.yue2ar.advanced', 'Advanced')}
          </button>

          {advanced && (
            <div className="mt-3 pl-3 border-l-2 border-zinc-200 dark:border-white/10 grid grid-cols-2 md:grid-cols-4 gap-3">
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
              <CheckField
                className="col-span-2 md:col-span-1 self-end pb-1.5"
                label={t('trainingStudio.yue2ar.sheetForce', 'Re-transcribe cached sources')}
                checked={form.force}
                onChange={(v) => set('force', v)}
                defaultValue={base.force}
                onReset={() => reset('force')}
                hint={
                  t(
                    'trainingStudio.yue2ar.sheetForceHint',
                    'Off, lead sheets already beside the audio (the .abc files the Label step saves) or ' +
                      'already in the cache are reused and only the missing ones are transcribed. On, every ' +
                      'source is transcribed again and its .abc is replaced.',
                  ) as string
                }
              />
              <CheckField
                className="col-span-2 md:col-span-1 self-end pb-1.5"
                label={t('trainingStudio.yue2ar.sheetFast', 'Fast (less precise)')}
                checked={form.fast}
                onChange={(v) => set('fast', v)}
                defaultValue={base.fast}
                onReset={() => reset('fast')}
                hint={
                  t(
                    'trainingStudio.yue2ar.sheetFastHint',
                    'Skips the exact-load precision fix. Leave off unless you have measured that the ' +
                      'default matters for your corpus.',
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
