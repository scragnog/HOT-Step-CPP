import React from 'react';
import { AlertTriangle, Loader2, PauseCircle, Waves, XCircle, Copy, Check, Flag, Target, Layers } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useTrainingStore } from '@/stores/trainingStore';
import { TrainDitForm, type TrainDitFormState } from '@/components/training-studio/panels/TrainDitForm';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import { TrainingRunStats } from '@/components/training-studio/charts/TrainingRunStats';
import { TrainingChart } from '@/components/training-studio/charts/TrainingChart';
import { Yue2StageCard } from '@/components/training-studio/cards/Yue2StageCard';
import { AceDitPreviewPanel, AceDitPreviewSettings } from '@/components/training-studio/runs/AceDitPreviews';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';
import { copyTextThen } from '@/utils/storage/clipboard';
import { formatBytes, formatDecimal, formatLoss } from '@/utils/format/format';
import { formatDurationMs, totalEpochMs } from '@/utils/training/trainingEta';
import { useCopiedFlag } from '@/hooks/useCopyFeedback';
import type { TrainDitStatus, AceDitPreviewOptions } from '@/services/trainingApi';
import type { useTrainingCapabilities } from '@/queries/training-data/hooks';

type Capabilities = ReturnType<typeof useTrainingCapabilities>['data'];

export function AceDitStage(props: {
  capabilities: NonNullable<Capabilities>;
  ditStatus: TrainDitStatus | null;
  ditStatusLoading: boolean;
  ditForm: TrainDitFormState;
  ditPreview: AceDitPreviewOptions;
  selectedDatasetId: string | null;
  jobActive: boolean;
  jobKind: string | undefined;
  ditJobActive: boolean;
  ditEnginePaused: boolean;
  ditStarting: boolean;
  patchDitForm: (patch: Partial<TrainDitFormState>) => void;
  setDitPreview: (value: AceDitPreviewOptions | ((prev: AceDitPreviewOptions) => AceDitPreviewOptions)) => void;
  onStartDit: () => void;
  onPhase: (phase: 'dataset' | 'preprocess') => void;
  otherBackend?: string | null;
}): React.ReactElement {
  const { capabilities, ditStatus, ditStatusLoading, ditForm, ditPreview, selectedDatasetId, jobActive, jobKind, ditJobActive, ditEnginePaused, ditStarting, patchDitForm, setDitPreview, onStartDit, onPhase, otherBackend } = props;
  const { t } = useTranslation();
  const [ditCopied, markDitCopied] = useCopiedFlag();
  const trainDitEpochs = useTrainingStore((s) => s.trainDitEpochs);
  const trainDitLast = useTrainingStore((s) => s.trainDitLast);
  const trainStepSeries = useTrainingStore((s) => s.trainStepSeries);
  const trainMilestones = useTrainingStore((s) => s.trainMilestones);
  const trainMaxEpochs = useTrainingStore((s) => s.trainMaxEpochs);
  const trainingWorker = useTrainingStore((s) => s.trainingWorker);
  const copyDitAdapterDir = () => {
    const dir = ditStatus?.adapterDir;
    if (!dir) return;
    copyTextThen(dir, markDitCopied);
  };
  return (
    <section data-training-stage="dit" className="flex flex-col gap-3">
        {/* ── DiT card ─────────────────────────────────────────────────────── */}
        <div className="flex flex-col gap-3">
          {/* Gates, first failing one wins (§5.2). Gates 2 and 4 above already
            cover the common cases for the LM card; these keep the DiT card
            honest on its own capability block and its own variant read. */}
          {!capabilities.trainDit?.available ? (
            <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-red-500/25 bg-red-500/10 text-xs text-red-500 dark:text-red-400">
              <XCircle size={13} className="mt-0.5 flex-shrink-0" />
              {t('trainingStudio.train.dit.noBinary')}
            </div>
          ) : !ditStatus ? (
            <div className="flex items-center gap-2 px-3 py-2 text-xs text-zinc-500">
              <Loader2 size={13} className="animate-spin flex-shrink-0" />
              {ditStatusLoading ? '…' : t('trainingStudio.train.dit.statusUnavailable')}
            </div>
          ) : ditStatus.variantKey === '' ? (
            <div className="flex flex-col items-start gap-3">
              <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
                <AlertTriangle size={13} className="mt-0.5 flex-shrink-0" />
                {t('trainingStudio.train.dit.needsPreprocess')}
              </div>
              <button
                onClick={() => onPhase('preprocess')}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 transition-colors"
              >
                {t('trainingStudio.train.goToPreprocess')}
              </button>
            </div>
          ) : jobActive && jobKind !== 'train-dit' ? (
            <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
              <PauseCircle size={13} className="mt-0.5 flex-shrink-0" />
              {t('trainingStudio.train.dit.otherJobRunning')}
            </div>
          ) : null}

          {ditJobActive && ditEnginePaused && (
            <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
              <PauseCircle size={13} className="mt-0.5 flex-shrink-0" />
              {t('trainingStudio.preprocess.enginePaused')}
            </div>
          )}

          {/* Pre-flight provenance, the DiT twin of the LM card's codes strip:
            sampleCount says how many cached songs will actually train, and
            channelStats decides whether the default-ON Channel balance switch
            does anything at all (a missing channel_stats.json disables it
            silently, plan §3.1). Neither had a reader before. */}
          {ditStatus && ditStatus.variantKey !== '' && (
            <div className="flex flex-col gap-1">
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-zinc-500">
                <span className="tabular-nums font-semibold text-zinc-700 dark:text-zinc-300">
                  {ditStatus.sampleCount}
                </span>
                <span>{t('trainingStudio.train.dit.cachedSongs')}</span>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span>{t('trainingStudio.train.dit.minVram')}</span>
              </div>
              {!ditStatus.channelStats && (
                <div className="flex items-start gap-2 text-[11px] text-amber-600 dark:text-amber-400">
                  <AlertTriangle size={12} className="mt-0.5 flex-shrink-0" />
                  {t('trainingStudio.train.dit.channelStatsMissing')}
                </div>
              )}
            </div>
          )}

          <TrainDitForm
            renderLayout={(controls, action) => (
              <Yue2StageCard
                icon={<Waves size={15} className="text-amber-500" />}
                title={t('trainingStudio.train.dit.title')}
                done={!!ditStatus?.adapterExists}
                action={action}
              >
                <p className="text-xs text-zinc-500 mb-3">
                  {t('trainingStudio.train.dit.subtitle')}
                </p>
                {controls}
              </Yue2StageCard>
            )}
            value={ditForm}
            onChange={patchDitForm}
            ditModel={ditStatus?.ditModel ?? ''}
            sampleCount={ditStatus?.sampleCount ?? 0}
            disabled={
              jobActive ||
              ditStarting ||
              !capabilities.trainDit?.available ||
              !ditStatus ||
              ditStatus.variantKey === ''
            }
            starting={ditStarting}
            onStart={() => onStartDit()}
          />
          {selectedDatasetId && (
            <AceDitPreviewSettings
              datasetId={selectedDatasetId}
              value={ditPreview}
              onChange={setDitPreview}
              disabled={jobActive || ditStarting}
            />
          )}
        </div>

        {/* ── Job area (DiT) ───────────────────────────────────────────────── */}
        {jobKind === 'train-dit' && (
          <div className="flex flex-col gap-3">
            <JobProgress />

            <div className={`${CARD} flex flex-col gap-2`}>
              <TrainingRunStats />
              {(trainDitEpochs.length >= 2 || trainStepSeries.length >= 2) && (
                <TrainingChart
                  epochs={trainDitEpochs}
                  steps={trainStepSeries}
                  milestones={trainMilestones}
                  target={ditForm.targetLoss}
                  maxEpochs={trainMaxEpochs || ditForm.epochs}
                />
              )}
            </div>

            {trainDitLast && (
              <div className={`${CARD} grid grid-cols-2 sm:grid-cols-4 gap-3`}>
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                    {t('trainingStudio.train.dit.epochLoss')}
                  </span>
                  <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                    {formatLoss(trainDitLast.loss)}
                  </span>
                </div>
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                    {t('trainingStudio.train.dit.ma5')}
                  </span>
                  <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                    {trainDitLast.ma5 > 0 ? formatLoss(trainDitLast.ma5) : '—'}
                  </span>
                </div>
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                    {t('trainingStudio.train.learningRateShort')}
                  </span>
                  <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                    {trainDitLast.lr.toExponential(2)}
                  </span>
                </div>
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                    {t('trainingStudio.train.dit.gradNorm')}
                  </span>
                  <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                    {trainDitLast.gradNorm.toFixed(3)}
                  </span>
                </div>
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                    {t('trainingStudio.train.dit.cropFrames')}
                  </span>
                  <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                    {trainDitLast.crop > 0 ? trainDitLast.crop : '—'}
                  </span>
                </div>
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                    {t('trainingStudio.train.dit.trainedLayers')}
                  </span>
                  <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                    {trainDitLast.layers > 0 ? trainDitLast.layers : '—'}
                  </span>
                </div>
                {/* No ETA tile — TrainingRunStats above the chart owns it. */}
              </div>
            )}
          </div>
        )}

        {selectedDatasetId && (
          <AceDitPreviewPanel
            datasetId={selectedDatasetId}
            run={ditStatus?.adapterDir}
            worker={trainingWorker}
            jobActive={ditJobActive}
          />
        )}

        {/* ── DiT done state ───────────────────────────────────────────────── */}
        {ditStatus?.adapterExists && (
          <div className={`${CARD} flex flex-col gap-3 border-emerald-500/30`}>
            <div className="flex items-center gap-2 flex-wrap">
              <Check size={15} className="text-emerald-500 flex-shrink-0" />
              <h3 className="text-sm font-bold text-zinc-900 dark:text-white">
                {t('trainingStudio.train.dit.done')}
              </h3>
              {ditStatus.stoppedOnTarget && (
                <span className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-emerald-500 bg-emerald-500/10 border-emerald-500/20">
                  <Target size={10} /> {t('trainingStudio.train.dit.stoppedOnTarget')}
                </span>
              )}
              {ditStatus.partialDepth && (
                <span
                  className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-amber-600 dark:text-amber-400 bg-amber-500/10 border-amber-500/20"
                  data-tooltip={t('trainingStudio.train.dit.partialDepth')}
                >
                  <Layers size={10} /> {t('trainingStudio.train.dit.partialDepth')}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              <code
                className="flex-1 min-w-0 truncate font-mono text-[11px] text-zinc-600 dark:text-zinc-400"
                data-tooltip={ditStatus.adapterDir}
              >
                {ditStatus.adapterDir}
              </code>
              <button
                onClick={copyDitAdapterDir}
                className="p-1.5 rounded-lg text-zinc-500 hover:text-amber-500 hover:bg-amber-500/10 transition-colors flex-shrink-0"
                aria-label={ditStatus.adapterDir} data-tooltip={ditStatus.adapterDir}
              >
                {ditCopied ? <Check size={13} className="text-emerald-500" /> : <Copy size={13} />}
              </button>
            </div>

            <div className="flex items-center gap-3 flex-wrap text-[11px] text-zinc-600 dark:text-zinc-400">
              {ditStatus.finalLoss >= 0 && (
                <span className="tabular-nums">
                  {t('trainingStudio.train.dit.finalLoss')}:{' '}
                  <strong>{formatLoss(ditStatus.finalLoss)}</strong>
                </span>
              )}
              {ditStatus.bestLoss >= 0 && (
                <>
                  <span className="text-zinc-400 dark:text-zinc-600">·</span>
                  <span className="tabular-nums">
                    {t('trainingStudio.train.dit.bestLoss')}:{' '}
                    <strong>{formatLoss(ditStatus.bestLoss)}</strong>
                  </span>
                </>
              )}
              {ditStatus.epochsRun > 0 && (
                <>
                  <span className="text-zinc-400 dark:text-zinc-600">·</span>
                  <span className="tabular-nums">
                    {t('trainingStudio.train.dit.epochsRun')}:{' '}
                    <strong>{ditStatus.epochsRun}</strong>
                  </span>
                </>
              )}
              {totalEpochMs(ditStatus.epochs) > 0 && (
                <>
                  <span className="text-zinc-400 dark:text-zinc-600">·</span>
                  <span className="tabular-nums">
                    {t('trainingStudio.train.timeTaken')}:{' '}
                    <strong>{formatDurationMs(totalEpochMs(ditStatus.epochs))}</strong>
                  </span>
                </>
              )}
              {ditStatus.crop > 0 && (
                <>
                  <span className="text-zinc-400 dark:text-zinc-600">·</span>
                  <span className="tabular-nums">
                    {t('trainingStudio.train.dit.cropFrames')}: <strong>{ditStatus.crop}</strong>
                  </span>
                </>
              )}
              {ditStatus.layers > 0 && (
                <>
                  <span className="text-zinc-400 dark:text-zinc-600">·</span>
                  <span className="tabular-nums">
                    {t('trainingStudio.train.dit.trainedLayers')}:{' '}
                    <strong>{ditStatus.layers}</strong>
                  </span>
                </>
              )}
              {ditStatus.adapterBytes > 0 && (
                <>
                  <span className="text-zinc-400 dark:text-zinc-600">·</span>
                  <span className="tabular-nums">{formatBytes(ditStatus.adapterBytes)}</span>
                </>
              )}
            </div>

            {ditStatus.epochs.length >= 2 && (
              <TrainingChart
                epochs={ditStatus.epochs}
                milestones={ditStatus.milestones}
                target={ditStatus.targetLoss}
                maxEpochs={ditStatus.epochsRun}
              />
            )}

            {ditStatus.milestones.length > 0 && (
              <div className="flex flex-col gap-1">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                  {t('trainingStudio.train.dit.milestones')}
                </span>
                <div className="flex items-center gap-2 flex-wrap">
                  {ditStatus.milestones.map((m) => (
                    <span
                      key={m.path}
                      data-tooltip={m.path}
                      className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-sky-500 bg-sky-500/10 border-sky-500/20 tabular-nums"
                    >
                      <Flag size={10} /> {formatDecimal(m.loss, 1)} · #{m.epoch}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {otherBackend ? (
              <p className="text-xs text-amber-600 dark:text-amber-400">
                {t('trainingStudio.train.dit.otherBackend', { backend: otherBackend })}
              </p>
            ) : (
              <p className="text-xs text-emerald-600 dark:text-emerald-400">
                {t('trainingStudio.train.dit.visibleNow')}
              </p>
            )}
          </div>
        )}
      </section>
  );
}
