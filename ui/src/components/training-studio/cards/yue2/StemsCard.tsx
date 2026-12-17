// StemsCard.tsx — YuE2 stage 2a: the vocal stems the aligner reads.
//
// Cut from Yue2ArTrainCard.tsx (frontend-architecture.md §6, one part per
// commit). `status` arrives as a PROP from the one useYue2ArStatus() call in
// Yue2TrainStages, which owns the loading gate and the status-fetch error
// banner; the card writes into the same yue2_preprocess.json stage 1 starts.
// It reads status.stages.align because the server reports these counts with the
// aligner's stage.
//
// NO LICENCE BANNER: Yue2TrainStages renders YUE2_LICENSE_NOTICE once.

import { Loader2, Scissors } from 'lucide-react';
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { Yue2ArStatus } from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import { BTN_SM, BTN_STAGE, LABEL, useStageEdits } from '@/components/training-studio/lib/yue2CardUi';
import { Yue2StageCard } from '../Yue2StageCard';
import { CheckField } from './stageForm';

// ── Stage 2a: vocal stems ────────────────────────────────────────
//
// Its own stage rather than a step inside align, for the reason the server
// gives (routes/training.ts, POST .../yue2-stems): separation costs minutes a
// track and alignment costs seconds, so a failed alignment should cost one
// retry and not a whole corpus of separations.
//
// It had no UI at all until now — the endpoint and the job kind existed, the
// align card told people to run it, and there was nothing anywhere to press.

interface StemsForm {
  level: number;
  force: boolean;
}

export const Yue2StemsCard: React.FC<{
  datasetId: string;
  status: Yue2ArStatus;
  onDone: () => void;
}> = ({ datasetId, status, onDone }) => {
  const { t } = useTranslation();
  const activeJob = useActiveTrainingJob();
  const startYue2Stems = useTrainingStore((s) => s.startYue2Stems);
  const [busy, setBusy] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [edits, setEdits] = useStageEdits<StemsForm>('stems', datasetId);

  const stage = status.stages.align;
  // 4 = SUPERSEP_VOCALS_ONLY. See the server's own note (yue2Stems.ts): level 0
  // is three model passes and five discarded stems for a stage that opens one
  // file.
  const base: StemsForm = { level: 4, force: false };
  const form: StemsForm = { ...base, ...edits };
  const set = <K extends keyof StemsForm>(k: K, v: StemsForm[K]) =>
    setEdits((e) => ({ ...e, [k]: v }));
  const reset = <K extends keyof StemsForm>(k: K) =>
    setEdits((e) => {
      const rest = { ...e };
      delete rest[k];
      return rest;
    });

  const jobRunning = activeJob?.status === 'queued' || activeJob?.status === 'running';
  const mine = activeJob?.kind === 'yue2-stems';
  const needsLatents = !status.stages.preprocess.done;
  const ready = stage.stemsReady;
  const needed = stage.stemsNeeded;
  const complete = ready > 0 && (needed === 0 || ready >= needed);

  const run = async () => {
    setBusy(true);
    try {
      await startYue2Stems({ level: form.level, force: form.force });
    } finally {
      setBusy(false);
      onDone();
    }
  };

  const action = (
    <div className="flex items-center gap-3">
      <button onClick={run} disabled={busy || jobRunning || needsLatents} className={BTN_STAGE}>
        {busy ? <Loader2 size={12} className="animate-spin" /> : null}
        {complete
          ? t('trainingStudio.yue2ar.stemsReRun', 'Separate vocals again')
          : t('trainingStudio.yue2ar.stemsRun', 'Separate vocals')}
      </button>
      {needsLatents && (
        <span className="text-[11px] text-zinc-500">
          {t(
            'trainingStudio.yue2ar.stemsNeedsLatents',
            'Encode the latents first \u2014 this stage separates the sources that manifest names.',
          )}
        </span>
      )}
    </div>
  );

  return (
    <Yue2StageCard
      icon={<Scissors size={15} className="text-amber-500" />}
      title={t('trainingStudio.yue2ar.stemsTitle', 'Vocal stems')}
      done={complete}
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
          'trainingStudio.yue2ar.stemsBlurb',
          "Separates each song's vocal and writes it as <source>/vocals.wav, which is the only thing the " +
            'aligner below reads. It is a separate stage because separation costs minutes a track while ' +
            'alignment costs seconds, and because it is worth doing once: a stem already on disk is skipped.',
        )}
      </p>

      {/* The count comes from the status fetch, which does not re-read while a
          job runs — so mid-separation it says "2 of 12" under a live bar
          reading 7/12. Two numbers for one thing, one of them stale. The bar
          wins while it is on screen. */}
      <div className="text-[11px] text-zinc-600 dark:text-zinc-300 mb-3">
        {mine && jobRunning ? (
          <span className="text-zinc-500">
            {t('trainingStudio.yue2ar.stemsLive', 'Separating now — the count below is live.')}
          </span>
        ) : ready > 0 ? (
          <span className={complete ? 'text-emerald-500' : 'text-amber-500'}>
            {t('trainingStudio.yue2ar.stemsHave', '{{ready}} of {{needed}} song(s) separated.', {
              ready,
              needed: needed || ready,
            })}
          </span>
        ) : (
          t('trainingStudio.yue2ar.stemsNone', 'No stems yet.')
        )}
        <span className="block text-[10px] text-zinc-500 font-mono break-all mt-1">
          {stage.stemsDir}
        </span>
      </div>

      <button onClick={() => setAdvanced((a) => !a)} className={`${BTN_SM} mb-3`}>
        {advanced
          ? t('trainingStudio.yue2ar.advancedHide', 'Hide advanced')
          : t('trainingStudio.yue2ar.advancedShow', 'Advanced')}
      </button>

      {advanced && (
        <div className="grid grid-cols-2 gap-3 mb-3">
          <label className="flex flex-col gap-1">
            <ParamLabel
              label={t('trainingStudio.yue2ar.stemsLevel', 'Separator')}
              className={LABEL}
              info={t(
                'trainingStudio.yue2ar.stemsLevelHint',
                'Which SuperSep pass separates the vocal. The aligner opens one file, vocals.wav, so the ' +
                  'default runs the separator with everything but the vocal stem masked off, in one pass. ' +
                  'The six-stem split produces a drum kit and a piano this stage then deletes, at roughly ' +
                  'three model passes instead of one — slower for no benefit to this stage.',
              )}
              onReset={form.level !== base.level ? () => reset('level') : undefined}
            />
            <StyledSelect
              accent="amber"
              value={form.level}
              onChange={(v) => set('level', Number(v))}
              options={[
                {
                  value: 4,
                  label: t(
                    'trainingStudio.yue2ar.stemsLevelVocals',
                    'Vocals only, one pass (recommended)',
                  ) as string,
                },
                {
                  value: 5,
                  label: t(
                    'trainingStudio.yue2ar.stemsLevelLeap',
                    'Leap Xe pair, two passes',
                  ) as string,
                },
                {
                  value: 0,
                  label: t(
                    'trainingStudio.yue2ar.stemsLevelFull',
                    'Full six-stem split (slowest)',
                  ) as string,
                },
              ]}
            />
          </label>
          <CheckField
            className="col-span-2 md:col-span-1 self-end pb-1.5"
            label={t('trainingStudio.yue2ar.stemsForce', 'Re-separate existing stems')}
            checked={form.force}
            onChange={(v) => set('force', v)}
            defaultValue={base.force}
            onReset={() => reset('force')}
            hint={
              t(
                'trainingStudio.yue2ar.stemsForceHint',
                'Off, a song whose stem is already on disk is skipped, which is what makes a resumed run ' +
                  'cheap. Turn it on only after changing the source audio or the level.',
              ) as string
            }
          />
        </div>
      )}
    </Yue2StageCard>
  );
};
