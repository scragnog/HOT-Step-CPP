// AlignCard.tsx — YuE2 stage 5: lyric cursor spans (the `cursor/` cache).
//
// Cut from Yue2ArTrainCard.tsx (frontend-architecture.md §6, one part per
// commit). It reads `status` as a PROP from the one useYue2ArStatus() call in
// Yue2TrainStages, which owns the loading gate and the status-fetch error
// banner, and it writes into the same yue2_preprocess.json stage 1 starts.
//
// NO LICENCE BANNER: Yue2TrainStages renders YUE2_LICENSE_NOTICE once, above
// every stage.

import { AlertTriangle, ChevronDown, ChevronRight, Loader2, Mic2 } from 'lucide-react';
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { Yue2AlignRequest, Yue2ArStatus } from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import { BTN_STAGE, useStageEdits } from '@/components/training-studio/lib/yue2CardUi';
import { Yue2StageCard } from '../Yue2StageCard';
import { CheckField, NumField, TextField } from './stageForm';

// ── Stage 3: cursor spans ───────────────────────────────────────────────────

interface AlignForm {
  stemsDir: string;
  only: string;
  limit: number;
  cpu: boolean;
}

export const Yue2AlignCard: React.FC<{
  datasetId: string;
  status: Yue2ArStatus;
  onDone: () => void;
}> = ({ datasetId, status, onDone }) => {
  const { t } = useTranslation();
  const activeJob = useActiveTrainingJob();
  const startYue2Align = useTrainingStore((s) => s.startYue2Align);
  const [busy, setBusy] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [edits, setEdits] = useStageEdits<AlignForm>('align', datasetId);

  const stage = status.stages.align;
  const d = stage.defaults;
  // stemsDir blank means "wherever the server looks by default", which is what
  // the placeholder shows. Sending '' would look like an answer.
  const base: AlignForm = { stemsDir: '', only: d.only, limit: d.limit, cpu: d.cpu };
  const form: AlignForm = { ...base, ...edits };
  const set = <K extends keyof AlignForm>(k: K, v: AlignForm[K]) =>
    setEdits((e) => ({ ...e, [k]: v }));
  const reset = <K extends keyof AlignForm>(k: K) =>
    setEdits((e) => {
      const rest = { ...e };
      delete rest[k];
      return rest;
    });

  const jobRunning = activeJob?.status === 'queued' || activeJob?.status === 'running';
  const mine = activeJob?.kind === 'yue2-align';
  const cursor = stage.status;
  const needsLatents = !status.stages.preprocess.done;
  const blocked = stage.missing.length > 0;
  const noStems = stage.stemsReady === 0;
  // The other way this stage has nothing to do: the manifest carries no lyrics
  // at all because the latent cache was built with caption mode `none`. That
  // is the right build for a NAR-only run and unusable here, and the engine's
  // answer to it is twelve identical "no lyrics in the manifest" lines and a
  // failed job — true, and no help at all in working out that the fix is two
  // stages further up the page.
  const noLyrics = status.stages.preprocess.captionModeOk === false;

  const run = async () => {
    setBusy(true);
    try {
      const body: Yue2AlignRequest = {
        ...(form.stemsDir.trim() ? { stemsDir: form.stemsDir.trim() } : {}),
        ...(form.only.trim() ? { only: form.only.trim() } : {}),
        ...(form.limit > 0 ? { limit: form.limit } : {}),
        cpu: form.cpu,
      };
      await startYue2Align(body);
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
          'trainingStudio.yue2ar.alignMissing',
          'Missing: {{files}}. The aligner has no Model Manager entry yet, so it has to be placed in ' +
            '{{dir}} by hand.',
          // `minted.dir` is the YuE2 model folder, which is where the
          // aligner goes too — the status payload names it once.
          { files: stage.missing.join(', '), dir: status.minted.dir },
        )}
      </span>
    </div>
  ) : (
    <div className="flex flex-col gap-3">
      {noLyrics && (
        <div className="flex items-start gap-2 text-[11px] text-amber-600 dark:text-amber-400">
          <AlertTriangle size={13} className="mt-0.5 flex-shrink-0" />
          <span>
            {t(
              'trainingStudio.yue2ar.alignNoLyrics',
              'The latent cache was built with clip captions set to "{{mode}}", so it carries no lyrics ' +
                'and this stage has nothing to align: it would skip every source and fail. Re-encode the ' +
                'latents with clip captions set to the YuE2 mode (or "ace") — the sidecars beside the ' +
                'audio already hold the lyrics, and the AR half needs the captions anyway, since the ' +
                'caption is its prefix.',
              { mode: status.stages.preprocess.captionMode || 'none' },
            )}
          </span>
        </div>
      )}
      {noStems && (
        <div className="flex items-start gap-2 text-[11px] text-amber-600 dark:text-amber-400">
          <AlertTriangle size={13} className="mt-0.5 flex-shrink-0" />
          <span>
            {t(
              'trainingStudio.yue2ar.alignNoStems',
              'Separation happens outside this stage, so the stems are an input it cannot produce. It ' +
                'wants <source stem>/vocals.wav per song and skips by name, so with none of them it ' +
                'would align nothing and still report success — the run is refused instead. Run the ' +
                "Vocal stems stage just above, or point Advanced's stems folder at stems you already " +
                'have.',
            )}
          </span>
        </div>
      )}
      <div className="flex items-center gap-3 flex-wrap">
        <button
          onClick={() => void run()}
          disabled={
            busy || jobRunning || needsLatents || noLyrics || (noStems && !form.stemsDir.trim())
          }
          className={BTN_STAGE}
        >
          {busy ? <Loader2 size={12} className="animate-spin" /> : null}
          {stage.done
            ? t('trainingStudio.yue2ar.alignReRun', 'Align lyrics again')
            : t('trainingStudio.yue2ar.alignRun', 'Align lyrics')}
        </button>
        {needsLatents && (
          <span className="text-[11px] text-zinc-500">
            {t(
              'trainingStudio.yue2ar.alignNeedsLatents',
              'Encode the latents first — the lyrics the spans are measured against come out of that ' +
                'manifest.',
            )}
          </span>
        )}
      </div>
    </div>
  );

  return (
    <Yue2StageCard
      icon={<Mic2 size={15} className="text-amber-500" />}
      title={t('trainingStudio.yue2ar.alignTitle', 'Lyric cursor spans')}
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
          'trainingStudio.yue2ar.alignBlurb',
          "Force-aligns each song's lyrics against its vocal stem and caches where every word is sung. " +
            'That is what the cursor loss is measured against, and it is measured to matter — with it the ' +
            'frame-to-lyric alignment loss fell where without it it rose. Optional only if you turn the ' +
            'cursor weight down to 0.',
        )}
      </p>

      {!blocked && (
        <>
          <div className="text-[11px] text-zinc-500 leading-relaxed mb-3">
            {cursor && cursor.sourcesWithCursor > 0 ? (
              <span
                className={
                  cursor.sourcesWithCursor >= cursor.sources ? 'text-emerald-500' : 'text-amber-500'
                }
              >
                {t(
                  'trainingStudio.yue2ar.alignHave',
                  '{{done}} of {{total}} source(s) have cursor spans.',
                  { done: cursor.sourcesWithCursor, total: cursor.sources },
                )}
                {cursor.model ? ` · ${cursor.model}` : ''}
              </span>
            ) : (
              t('trainingStudio.yue2ar.alignNone', 'No cursor spans cached yet.')
            )}{' '}
            {t('trainingStudio.yue2ar.alignStems', '{{n}} vocal stem(s) in {{dir}}.', {
              n: stage.stemsReady,
              dir: stage.stemsDir,
            })}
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
              <div className="col-span-2">
                <TextField
                  label={t('trainingStudio.yue2ar.stemsDir', 'Stems folder')}
                  value={form.stemsDir}
                  onChange={(v) => set('stemsDir', v)}
                  placeholder={stage.stemsDir}
                  hint={
                    t(
                      'trainingStudio.yue2ar.stemsDirHint',
                      "Blank uses the dataset's own. A path you type has to exist — the engine's answer to " +
                        'a wrong one is to skip every source and exit cleanly.',
                    ) as string
                  }
                />
              </div>
              <TextField
                label={t('trainingStudio.yue2ar.only', 'Name filter')}
                value={form.only}
                onChange={(v) => set('only', v)}
                defaultValue={base.only}
                onReset={() => reset('only')}
                hint={
                  t(
                    'trainingStudio.yue2ar.alignOnlyHint',
                    'Also the re-run mechanism: this stage has no force flag, so name the source whose ' +
                      'lyrics you edited.',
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
                className="col-span-2"
                label={t('trainingStudio.yue2ar.alignCpu', 'Run the aligner on the CPU')}
                checked={form.cpu}
                onChange={(v) => set('cpu', v)}
                defaultValue={base.cpu}
                onReset={() => reset('cpu')}
                hint={
                  t(
                    'trainingStudio.yue2ar.alignCpuHint',
                    "Several times slower, and both backends pass the port's gates. It cannot be changed " +
                      'once the run starts.',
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
