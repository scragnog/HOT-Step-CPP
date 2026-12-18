// RefineLadderCard.tsx — the ladder itself: run picker, export links and the
// rung cards that carry the KL, the reconstruction and the rendered takes.
import React from 'react';
import { Trash2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import {
  Yue2LadderReview,
  type Yue2LadderReviewHandle,
} from '@/components/training-studio/runs/Yue2LadderReview';
import { yue2RungScoresExportUrl, type Yue2AitkRunRecord } from '@/services/trainingApi';

type LadderProps = React.ComponentProps<typeof Yue2LadderReview>;

export interface RefineLadderCardProps {
  datasetId: string;
  datasetName: string | undefined;
  runs: Yue2AitkRunRecord[];
  runLabel: (r: Yue2AitkRunRecord) => string;
  ladderRun: string;
  onLadderRun: (id: string) => void;
  ladderRunRec: Yue2AitkRunRecord | undefined;
  onDelete: (id: string) => void;
  deleting: boolean;
  reviewedPending: boolean;
  onToggleReviewed: () => void;
  notice: string;
  cleanupNote: string;
  previews: LadderProps['previews'];
  renderOpts: LadderProps['renderOpts'];
  onUse: LadderProps['onUse'];
  onPicked: LadderProps['onPicked'];
  onError: LadderProps['onError'];
  reviewRef: React.RefObject<Yue2LadderReviewHandle | null>;
}

export const RefineLadderCard: React.FC<RefineLadderCardProps> = ({
  datasetId,
  datasetName,
  runs,
  runLabel,
  ladderRun,
  onLadderRun,
  ladderRunRec,
  onDelete,
  deleting,
  reviewedPending,
  onToggleReviewed,
  notice,
  cleanupNote,
  previews,
  renderOpts,
  onUse,
  onPicked,
  onError,
  reviewRef,
}) => {
  const { t } = useTranslation();
  return (
    <div className="rounded-xl border border-zinc-300/70 dark:border-white/10 bg-white/50 dark:bg-black/10 p-4">
      <div className="flex flex-wrap items-end gap-3">
        <div className="flex flex-col gap-1 min-w-[280px] flex-1">
          <ParamLabel
            label={t('trainingStudio.refine.ladderRun', 'Ladder')}
            info={t(
              'trainingStudio.refine.ladderInfo',
              "A refinement run and its rungs. Rung cards carry the planner's KL and the decoder's reconstruction at that checkpoint, the rendered tracks, and your scores.",
            )}
          />
          <div className="flex items-center gap-2">
            <div className="flex-1 min-w-0">
              <StyledSelect
                accent="amber"
                className="w-full"
                value={ladderRun}
                onChange={(v) => onLadderRun(String(v))}
                searchable={false}
                placeholder={t('trainingStudio.refine.pickLadder', 'Pick a refinement run')}
                options={runs
                  .filter((r) => r.checkpoints.some((c) => c.kl !== undefined))
                  .map((r) => ({
                    value: r.jobId,
                    label: runLabel(r),
                    hint: `${r.checkpoints.filter((c) => c.rung).length} rungs · ${r.checkpoints.length} checkpoints`,
                  }))}
              />
            </div>
            <button
              type="button"
              onClick={() => onDelete(ladderRun)}
              disabled={!ladderRun || !!ladderRunRec?.live || deleting}
              aria-label={
                ladderRunRec?.origin
                  ? t(
                      'trainingStudio.refine.discardOnWorker',
                      'Discard on {{worker}} — no rung from this ladder, free its checkpoints and previews there too',
                      { worker: ladderRunRec.origin.worker },
                    )
                  : t('trainingStudio.refine.deleteRun', 'Delete run')
              } data-tooltip={
                ladderRunRec?.origin
                  ? t(
                      'trainingStudio.refine.discardOnWorker',
                      'Discard on {{worker}} — no rung from this ladder, free its checkpoints and previews there too',
                      { worker: ladderRunRec.origin.worker },
                    )
                  : t('trainingStudio.refine.deleteRun', 'Delete run')
              }
              className="p-2 rounded-lg border border-zinc-300/70 dark:border-white/10 text-zinc-500 hover:text-red-500 hover:border-red-500/40 disabled:opacity-40"
            >
              <Trash2 size={14} />
            </button>
            {ladderRunRec?.origin && (
              <span
                className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-violet-500/15 text-violet-700 dark:text-violet-300"
                data-tooltip={
                  t(
                    'trainingStudio.review.originInfo',
                    'Trained on this worker and mirrored here; previews and scoring run here.',
                  ) as string
                }
              >
                {ladderRunRec.origin.worker}
              </span>
            )}
            {ladderRunRec && (
              <button
                type="button"
                disabled={reviewedPending}
                onClick={onToggleReviewed}
                data-tooltip={t(
                  'trainingStudio.refine.reviewCompleteInfo',
                  'You have found the winner and will not score the other rungs. The Review tab then counts this ladder as scored and offers it to Finish scored, which uses the best-scored rung.',
                )}
                className={`px-3 py-2 rounded-lg text-xs font-semibold border ${ladderRunRec.reviewComplete ? 'border-emerald-500 text-emerald-700 dark:text-emerald-300 bg-emerald-500/10' : 'border-zinc-300/70 dark:border-white/10 text-zinc-600 dark:text-zinc-300 hover:bg-zinc-500/10'}`}
              >
                {ladderRunRec.reviewComplete
                  ? t('trainingStudio.refine.reviewCompleteOn', 'Review complete ✓')
                  : t('trainingStudio.refine.reviewComplete', 'Reviewing complete')}
              </button>
            )}
          </div>
        </div>
      </div>
      <p className="mt-1 text-[11px] text-zinc-500">
        {t(
          'trainingStudio.refine.ladderHint',
          'A take marked preview_limit was cut at the length limit mid-song, so its abrupt end is the limit, not the planner. Renders are not deterministic: two tracks per rung is the minimum to trust a rung. Render adds more tracks to a rung with the count and length above.',
        )}{' '}
        <a
          className="underline hover:text-zinc-700 dark:hover:text-zinc-300"
          href={yue2RungScoresExportUrl('csv')}
        >
          {t('trainingStudio.refine.exportCsv', 'Export all scores (CSV)')}
        </a>
        {' · '}
        <a
          className="underline hover:text-zinc-700 dark:hover:text-zinc-300"
          href={yue2RungScoresExportUrl('json')}
          target="_blank"
          rel="noreferrer"
        >
          JSON
        </a>
      </p>
      {notice && (
        <div className="mt-3 rounded-lg border border-amber-500/60 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-200">
          {notice}
        </div>
      )}
      {cleanupNote && (
        <div className="mt-2 text-[12px] text-emerald-700 dark:text-emerald-300">
          {cleanupNote}
        </div>
      )}
      <Yue2LadderReview
        ref={reviewRef}
        datasetId={datasetId}
        datasetName={datasetName}
        run={ladderRunRec}
        previews={previews}
        renderOpts={renderOpts}
        onUse={onUse}
        onPicked={onPicked}
        onError={onError}
        idPrefix="refine-rung"
      />
    </div>
  );
};
