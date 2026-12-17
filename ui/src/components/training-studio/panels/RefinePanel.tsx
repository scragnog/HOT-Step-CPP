// RefinePanel.tsx — YuE2 "Refine" phase: push a finished adapter's planner up
// the KL rungs and listen.
//
// The safe presets stop the planner at KL 1.2 because some albums decay late
// in the song past ~1.7 while others are clean to 1.8. Nothing programmatic
// tells those apart (five judges tried, 2026-09-24), so refinement is a
// listening ladder: resume the finished run with the planner live (the
// decoder rides along; it never decays), save a checkpoint every 0.1 KL up to
// a ceiling, render a preview per rung, pick the last good one.
//
// This file is layout and the two notices. The form is `useRefineForm`, the
// server pipeline (selection, start, delete, use-rung, the decoder follow-up)
// is `useRefinePipeline`, and the cards are the `refine/` parts.
import { Sparkles } from 'lucide-react';
import React from 'react';
import { useTranslation } from 'react-i18next';
import { YUE2_JOINT_LADDER_PREVIEW } from '../../../../../server/src/contracts/trainingRecipes';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { Yue2SplitChart } from '@/components/training-studio/charts/Yue2SplitChart';
import { useRefineForm } from './useRefineForm';
import { useRefinePipeline } from './useRefinePipeline';
import { RefineSourcePick } from './refine/RefineSourcePick';
import { PlannerLadderCard } from './refine/PlannerLadderCard';
import { DecoderOptionsCard } from './refine/DecoderOptionsCard';
import { PreviewOptionsCard } from './refine/PreviewOptionsCard';
import { RefineStartRow } from './refine/RefineStartRow';
import { RefineLadderCard } from './refine/RefineLadderCard';

export const RefinePanel: React.FC = () => {
  const { t } = useTranslation();
  const detail = useTrainingStore((s) => s.detail);
  const form = useRefineForm();
  const {
    datasetId,
    datasetName,
    trainingWorker,
    runs,
    finished,
    ladder,
    ladderRun,
    setLadderRun,
    ladderRunRec,
    runLabel,
    previews,
    job,
    active,
    busy,
    error,
    setError,
    cleanupNote,
    start,
    stop,
    remove,
    deletingJobId,
    toggleReviewed,
    reviewedPending,
    onUse,
    ladderRef,
  } = useRefinePipeline(form);
  const { source, setSource, seconds, takes, draft } = form;
  // Every option field and its reset lock together while a rung run is in
  // flight or being submitted.
  const locked = active || busy;

  if (!datasetId)
    return (
      <p className="text-sm text-zinc-500">
        {t('trainingStudio.refine.noDataset', 'Pick a dataset first.')}
      </p>
    );
  // Once a run has stopped and none of its rungs is picked yet, say plainly
  // that the ladder isn't done until "Use this rung" is pressed.
  const ladderIsDecoderOnly =
    (ladderRunRec?.options as Record<string, unknown> | undefined)?.freezePlannerNow === true;
  const ladderIsRefinement =
    (ladderRunRec?.options as Record<string, unknown> | undefined)?.refinePlanner === true;
  // A primary run finishing is not itself a thing to "pick a rung" for — that
  // notice is only for a planner refinement or a decoder-only follow-up.
  const finishedUnpickedNotice =
    ladderRunRec &&
    !ladderRunRec.live &&
    ladderRunRec.status === 'done' &&
    !ladder.some((c) => c.dir === form.picked) &&
    (ladderIsRefinement || ladderIsDecoderOnly)
      ? ladderIsDecoderOnly
        ? t(
            'trainingStudio.refine.noticeDecoderDone',
            'Decoder training finished. Press Use this rung on its last checkpoint to link the adapter and clean up.',
          )
        : t(
            'trainingStudio.refine.noticePlannerDone',
            'Refinement finished. Listen to the rungs, then press Use this rung on the one you choose. With Further training for NAR on, the decoder then trains on from that rung and the adapter is linked when it stops; off, the rung is linked as it is and you can clean up.',
          )
      : '';

  return (
    <div className="flex flex-col gap-4">
      <div className="rounded-xl border border-zinc-300/70 dark:border-white/10 bg-white/50 dark:bg-black/10 p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-800 dark:text-zinc-100">
          <Sparkles size={16} className="text-amber-500" />
          {t('trainingStudio.refine.title', 'Refine the planner')}
          {detail?.name ? ` · ${detail.name}` : ''}
        </div>
        <p className="mt-1 text-[12px] text-zinc-600 dark:text-zinc-400">
          {t(
            'trainingStudio.refine.intro',
            'The safe presets stop the planner at a conservative KL. Some artists take more. This continues a finished run with the planner live and the decoder along for the ride, saves a checkpoint at every KL rung up to the ceiling, and renders a preview per rung so you can hear where it starts to fall apart late in the song. Pick the last good rung.',
          )}
        </p>
        <div className="mt-4 flex flex-col gap-4">
          <RefineSourcePick
            finished={finished}
            options={finished.map((r) => ({
              value: r.jobId,
              label: runLabel(r),
              hint: `${r.checkpoints.length} checkpoints · ${r.status}`,
            }))}
            source={source}
            onSource={setSource}
            onDelete={remove}
            busy={busy}
            active={active}
          />
          <PlannerLadderCard
            ceiling={form.ceiling}
            onCeiling={form.setCeiling}
            rung={form.rung}
            onRung={form.setRung}
            lrScale={form.lrScale}
            onLrScale={form.setLrScale}
            locked={locked}
          />
          <DecoderOptionsCard
            narFurther={form.narFurther}
            onNarFurther={form.setNarFurther}
            narTarget={form.narTarget}
            onNarTarget={form.setNarTarget}
            narBudget={form.narBudget}
            onNarBudget={form.setNarBudget}
            narLrScale={form.narLrScale}
            onNarLrScale={form.setNarLrScale}
            narKeepDelta={form.narKeepDelta}
            onNarKeepDelta={form.setNarKeepDelta}
            narKnee={form.narKnee}
            onNarKnee={form.setNarKnee}
            locked={locked}
          />
          <PreviewOptionsCard
            autoPreview={form.autoPreview}
            onAutoPreview={form.setAutoPreview}
            parallel={form.parallel}
            onParallel={form.setParallel}
            draft={form.draft}
            onDraft={form.setDraft}
            takes={form.takes}
            onTakes={form.setTakes}
            seconds={form.seconds}
            onSeconds={form.setSeconds}
            locked={locked}
          />
        </div>
        <RefineStartRow
          canStart={!!source}
          active={active}
          busy={busy}
          onStart={start}
          onStop={stop}
          job={job}
          error={error}
          trainingWorker={trainingWorker}
          runs={runs}
        />
        {job && (
          <div className="mt-3">
            <Yue2SplitChart
              job={job}
              totalSteps={job.total || 0}
              options={runs.find((r) => r.jobId === job.id)?.options}
            />
          </div>
        )}
      </div>

      <RefineLadderCard
        datasetId={datasetId}
        datasetName={datasetName}
        runs={runs}
        runLabel={runLabel}
        ladderRun={ladderRun}
        onLadderRun={setLadderRun}
        ladderRunRec={ladderRunRec}
        onDelete={remove}
        deleting={deletingJobId === ladderRun}
        reviewedPending={reviewedPending}
        onToggleReviewed={toggleReviewed}
        notice={finishedUnpickedNotice}
        cleanupNote={cleanupNote}
        previews={previews}
        renderOpts={{
          seconds,
          takes,
          draft,
          arScale:
            (ladderRunRec?.options.preview as Yue2JointTrainRequest['preview'])?.arScale ??
            YUE2_JOINT_LADDER_PREVIEW.arScale,
        }}
        onUse={onUse}
        onPicked={form.setPicked}
        onError={setError}
        reviewRef={ladderRef}
      />
    </div>
  );
};
