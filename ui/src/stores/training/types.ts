// types.ts — the Training Studio store's shape.
//
// Shared by every slice module. Kept out of the composition root so each slice
// module can type its own `set`/`get` without importing the root, which is
// what made the 2,200-line file impossible to cut in the first place.
//
// Nothing here is behaviour: the interface and the value unions the slices and
// their callers name.

import type * as trainingApi from '@/services/trainingApi';
import type {
  BulkSetInput,
  CaptionOptions,
  CreateDatasetInput,
  GeniusOptions,
  NormaliseLyricsOptions,
  LabelOptions,
  PatchDatasetInput,
  PatchSampleInput,
  PipelineSummary,
  PreprocessOptions,
  StartPipelineInput,
  TrainDitEpoch,
  TrainDitOptions,
  TrainLmEpoch,
  TrainLmOptions,
  TrainingDatasetDetail,
  TrainingPreview,
  TrainingSample,
  TrainingStreamEvent,
} from '@/services/trainingApi';
import type {
  FlashPrepareRequest,
  FlashTrainRequest,
} from '../../../../server/src/contracts/flashTraining';
import type {
  HeartmulaPrepareRequest,
  HeartmulaTrainRequest,
} from '../../../../server/src/contracts/heartmulaTraining';
import type { Yue2StageSet } from './yue2Stages';

/** A preview plus the run it belongs to — the run name is what the audio
 *  URL needs, and it lives on the event rather than on the preview. */
export type TrainingPreviewRow = TrainingPreview & { run: string };

// The YuE2 stage table is values, not shapes, so it lives in its own module;
// re-exported here because every caller already imports this file.
export { YUE2_ALL_STAGES, YUE2_STAGES } from './yue2Stages';
export type { Yue2StageKey, Yue2StageSet } from './yue2Stages';

/** One `metric:'step'` frame, reduced to what TrainingChart plots. */
export interface TrainStepPoint {
  step: number;
  loss: number;
  /** Fractional epoch position — the x-domain the epoch series also lives in. */
  ep: number;
  // Hover-tooltip detail (2026-09-03). All optional: older persisted series and
  // engines that omit a field still draw.
  lr?: number;
  gradNorm?: number;
  /** Wall time of THIS step. */
  stepMs?: number;
  /** The trainer's own running mean at this step. The per-step loss of a
   *  rectified-flow run is dominated by the random timestep draw — measured
   *  corr(t, loss) = -0.52 on a YuE2 NAR run — so the raw layer is a noise
   *  band with the trend invisible inside it. This is the line to read. */
  ma5?: number;
  /** Server-clock time since the first metric of this job, so the tooltip can
   *  say how long the run took to reach a point. */
  elapsedMs?: number;
  /** The AR KL term of a joint YuE2 run — a second loss component, on its own
   *  scale, which the chart gives its own axis. */
  arKl?: number;
}

/** One `metric:'milestone'` frame — a tick on the chart's x-axis. */
export interface TrainMilestonePoint {
  epoch: number;
  loss: number;
  path: string;
}

/** The four top-level phases of the studio (`PhaseStepper`). Exported so the
 *  URL-sync code in `TrainingStudio.tsx` can name it without repeating the
 *  union. */
export type TrainingPhase =
  'dataset' | 'preprocess' | 'optimise' | 'train' | 'refine' | 'review' | 'monitor';

export interface TrainingState {
  // navigation
  phase: TrainingPhase; // 'dataset' and 'preprocess' selectable
  step: 'label' | 'review' | 'build';
  selectedDatasetId: string | null;

  // data
  /** The open dataset. The LIST is an observed read (`useTrainingDatasets()`),
   *  not store state; everything that renders it shares that one entry. */
  detail: TrainingDatasetDetail | null;
  samplesById: Record<string, TrainingSample>; // authoritative row map, merged from SSE
  sampleOrder: string[]; // display order (relPath asc)

  // job
  /** The selected job's id. The job summary itself has one owner: the Query
   *  cache entry `trainingQueries.job(worker, id)`, fed by the one projection
   *  mounted in TrainingStudio. */
  activeJobId: string | null;
  jobLog: Array<{ level: string; message: string; ts: number }>; // capped at 200
  /** YuE2 "Perform all stages": true from the click until the chain stops,
   *  either because every stage is done/skipped or because one failed. Not
   *  persisted — a hard reload loses it, same as `activeJobId`. */
  /** Datasets ticked for a server-side YuE2 batch, waiting for the user to
   *  configure the recipe on the training card and press Start. */
  yue2BatchDraft: string[] | null;
  /** Open the dataset the running batch is on whenever it moves. */
  yue2BatchFollow: boolean;
  /** The training worker the studio is pointed at; null = this PC. */
  trainingWorker: string | null;
  yue2RunAllActive: boolean;
  /** Which of the five YuE2 stages (1-5) the chain is currently on or waiting
   *  to finish. Null when the chain isn't running. */
  yue2RunAllStage: number | null;

  // train (LM)
  trainLmEpochs: TrainLmEpoch[]; // live, from `metric` events
  trainLmLast: { loss: number; lr: number; gradNorm: number; etaMs: number } | null;
  /** MiniMax-Music3 live run stats. Its own field rather than reusing
   *  trainLmLast: MM3 reports STEPS (with a per-step wall time) and no epochs,
   *  so the two shapes genuinely differ, and sharing one would leave a field
   *  that means different things depending on which backend ran. */
  mm3Live: {
    step: number;
    totalSteps: number;
    loss: number;
    lr: number;
    gradNorm: number;
    stepMs: number;
    usedMb: number;
    totalMb: number;
  } | null;
  /** YuE2 NAR live run stats. Same shape as mm3Live and still its own field:
   *  the two trainers can never run at once, but one slice meaning "whichever
   *  of them last spoke" is exactly the kind of field that ends up showing a
   *  stale run's numbers. `runMean` is the trainer's own whole-run average,
   *  which it prints beside the step loss. */
  yue2Live: {
    step: number;
    totalSteps: number;
    loss: number;
    runMean: number;
    lr: number;
    gradNorm: number;
    stepMs: number;
    usedMb: number;
    totalMb: number;
  } | null;
  /** YuE2 AR live run stats. A third field for the same reason the second one
   *  exists, plus two the NAR half has no analogue for. `seqLen` is the token
   *  length of the song THIS step drew — an AR row is a whole song, so it moves
   *  every step and it is what the per-layer buffers are sized by. `mintedVal`
   *  is the held-out loss on the regulariser pack, and it is the number to
   *  watch: the artist loss falls whether the model is learning the style or
   *  memorising the songs, and this one does not. Null until the first eval,
   *  and it stays null for a run trained without the pack. */
  yue2ArLive: {
    step: number;
    totalSteps: number;
    loss: number;
    runMean: number;
    lr: number;
    gradNorm: number;
    stepMs: number;
    seqLen: number;
    usedMb: number;
    totalMb: number;
    mintedVal: number | null;
  } | null;
  /** minted_val over the run, as its own series: the AR trainer counts songs,
   *  not epochs, so these points are in a STEP domain and cannot be merged into
   *  trainEvalSeries, which is fractional-epoch. Empty for a run trained
   *  without the regulariser pack — there is no held-out set to score. */
  yue2ArEvalSeries: Array<{ step: number; loss: number }>;
  /** Held-out loss, in the same fractional-epoch x domain as the other series. */
  trainEvalSeries: Array<{ step: number; loss: number; ep: number }>;
  /** From the one `data` metric — songs skipped for exceeding max sequence
   *  length. Surfaced in the panel; without it the only trace is a warn line
   *  in the scrolling log tail (§5.6 mandates the string). */
  trainLmSkippedLong: number;
  /** From the one `vram` metric (4B plan §1.3/§2.2). Drives the per-size VRAM
   *  hint line in TrainLmForm; null until the engine has reported. */
  trainLmVram: {
    mode: string;
    maxLen: number;
    estMb: number;
    freeMb: number;
    baseMb: number;
    ckptMb: number;
    segPeakMb: number;
  } | null;

  // train (DiT)
  trainDitEpochs: TrainDitEpoch[]; // live, from `metric` events
  trainDitLast: {
    loss: number;
    ma5: number;
    lr: number;
    gradNorm: number;
    crop: number;
    layers: number;
    etaMs: number;
  } | null;

  // train (chart + ETA, shared by both kinds — only one job owns a dataset)
  /** Per-step loss for the chart's noise layer. Capped + decimated, replay-safe. */
  trainStepSeries: TrainStepPoint[];
  /** Milestone ticks, deduped by path (the SSE buffer is replayed on reconnect). */
  trainMilestones: TrainMilestonePoint[];
  /** Target loss of the RUNNING job, captured at start; 0 = auto-stop disabled.
   *  Not recoverable after a page reload mid-run — the ETA then falls back to
   *  the epoch cap, which is still true, just less useful. */
  trainTargetLoss: number;
  /** Epoch cap of the running job: from the start options, then confirmed by the
   *  `epochs` field the engine stamps on every epoch/step metric. */
  trainMaxEpochs: number;
  trainPriorEpochs: number;
  /** From the one `data` metric — turns a global step number into an epoch
   *  position so the step and epoch layers share one x-axis. */
  trainStepsPerEpoch: number;
  /** Mid-run audio previews of an MM3 LM run, oldest first. Deduped by id: the
   *  SSE buffer is replayed on every reconnect. */
  trainPreviews: TrainingPreviewRow[];

  // grid
  selectedSampleIds: Set<string>;
  openSampleId: string | null;
  pendingEdits: Record<string, PatchSampleInput>; // optimistic, keyed by sampleId
  savingSampleIds: Set<string>;
  saveError: { sampleId: string; message: string } | null;
  loading: boolean;
  error: string | null;

  // actions
  setPhase(phase: TrainingState['phase']): void;
  /** The ladder the Refine tab should show next (set by the review page), and
   *  the persistent Refine tab selection otherwise — survives navigating away
   *  and back, unlike a local useState would. */
  refineLadderRun: string;
  setRefineLadderRun(run: string): void;
  /** The Refine tab's in-flight decoder follow-up job, so returning to the tab
   *  after it finished elsewhere still triggers the cleanup handoff. */
  refineNarJob: { jobId: string; step: number } | null;
  setRefineNarJob(job: { jobId: string; step: number } | null): void;
  setStep(step: TrainingState['step']): void;
  closeDataset(): void;
  openDataset(id: string): Promise<void>;
  createDataset(input: CreateDatasetInput): Promise<string>;
  patchDataset(patch: PatchDatasetInput): Promise<void>;
  deleteDataset(id: string): Promise<void>;
  rescan(): Promise<void>;
  editSample(sampleId: string, patch: PatchSampleInput): Promise<void>; // debounced PATCH
  toggleExcluded(sampleId: string, excluded: boolean): Promise<void>; // works on missing files too
  flushSample(sampleId: string): Promise<void>; // blur / Enter
  revertSampleField(sampleId: string, field: keyof PatchSampleInput): void; // Escape
  clearSaveError(): void;
  bulkSet(set: BulkSetInput): Promise<void>;
  toggleSampleSelected(sampleId: string): void;
  setSelectedSampleIds(ids: string[]): void;
  clearSelection(): void;
  setOpenSampleId(sampleId: string | null): void;
  startLabel(opts: LabelOptions): Promise<void>;
  startGenius(opts: GeniusOptions): Promise<void>;
  startNormaliseLyrics(opts: NormaliseLyricsOptions): Promise<void>;
  startCaption(opts: CaptionOptions): Promise<void>;
  startYue2Caption(opts: {
    sampleIds?: string[];
    provider?: string;
    model?: string;
  }): Promise<void>;
  startBuild(outputPath?: string): Promise<void>;
  startPreprocess(opts: PreprocessOptions): Promise<void>;
  deletePreprocessVariant(variantKey: string): Promise<void>;
  startTrainLm(opts: TrainLmOptions): Promise<void>;
  startSa3Train(opts: trainingApi.StartSa3TrainingRequest): Promise<void>;
  /** Flash LM: labelled album -> music tokens (ace-train flash-prepare). */
  startFlashPrepare(opts?: FlashPrepareRequest): Promise<void>;
  /** Flash LM: a new adapter run, or `resumeRun` to continue a stopped one. */
  startFlashTrain(opts: FlashTrainRequest): Promise<void>;
  /** HeartMuLa: audio -> HeartCodec codes + prompt ids. */
  startHeartmulaPrepare(opts?: HeartmulaPrepareRequest): Promise<void>;
  /** HeartMuLa: a new backbone-LoRA run, or `resumeRun` to continue one. */
  startHeartmulaTrain(opts: HeartmulaTrainRequest): Promise<void>;
  /** HeartMuLa: checkpoint the running trainer and stop; the run stays resumable. */
  requestHeartmulaCheckpoint(run: string): Promise<void>;
  /** MiniMax-Music3: audio -> RVQ codes. */
  startMm3Codes(opts?: trainingApi.Mm3CodesRequest): Promise<void>;
  /** MiniMax-Music3: codes + captions -> an LM LoRA. */
  startMm3TrainLm(opts: trainingApi.Mm3TrainLmRequest): Promise<void>;
  /** MiniMax-Music3: carry on training into an existing run directory. Same
   *  adapter, same recipe, more steps — the optimizer state comes back off
   *  disk, so it continues rather than restarts. */
  resumeMm3TrainLm(opts: trainingApi.Mm3ResumeRequest): Promise<void>;
  /** YuE2: audio -> cached VAE latents. */
  startYue2Preprocess(opts?: trainingApi.Yue2PreprocessRequest): Promise<void>;
  /** YuE2: cached latents + a trigger word -> a NAR LoRA. */
  startYue2Train(opts: trainingApi.Yue2TrainRequest): Promise<void>;
  /** YuE2 cache stage 2: the manifest's sources -> codec_ids, which is what the
   *  AR half's next-token loss is scored on. */
  startYue2Tokenize(opts?: trainingApi.Yue2TokenizeRequest): Promise<void>;
  /** YuE2 cache stage — lead sheets: the manifest's sources -> abc/abc_error,
   *  which `abcDropout` on both trainers reads. Independent of codes/stems/
   *  align: reads a source's own audio, not its codes or cursor spans. */
  startYue2Sheet(opts?: trainingApi.Yue2SheetRequest): Promise<void>;
  /** YuE2 cache stage 3: lyrics forced-aligned against vocal stems ->
   *  cursor_words, which is what `cursorWeight` reads. */
  startYue2Stems(opts?: trainingApi.Yue2StemsRequest): Promise<void>;
  startYue2Align(opts?: trainingApi.Yue2AlignRequest): Promise<void>;
  /** YuE2: all three caches + a trigger word -> an AR LoRA. Returns the
   *  server's advisory warnings about a partial cache — the run has already
   *  started, so they are for the card to show, not to act on. */
  startYue2ArTrain(opts?: trainingApi.Yue2ArTrainRequest): Promise<string[]>;
  /** Start the durable Node-owned YuE2 stage chain and project its status. */
  runYue2AllStages(datasetId: string, trigger: string, stages?: Yue2StageSet): Promise<void>;
  /** Start durable joint preparation. With `jointOverrides` (the card's
   *  captured form) the server chain ends in joint training from that
   *  snapshot; without them it only prepares. */
  runYue2JointStages(
    datasetId: string,
    lyricTiming: boolean,
    jointOverrides?: Record<string, unknown>,
  ): Promise<void>;
  startTrainDit(opts: TrainDitOptions): Promise<void>;
  cancelJob(): Promise<void>;
  /** Post-job refresh, called once per terminal job by the projection
   *  (replayed terminal frames dedupe on the job id). */
  jobTerminal(jobId: string): void;
  /** Store-owned stream reducers: samples, log, previews and metrics. Job
   *  frames belong to the projection's cache entry, not here. */
  applyStreamEvent(ev: TrainingStreamEvent): void;
  setYue2BatchDraft(ids: string[] | null): void;
  setYue2BatchFollow(follow: boolean): void;
  /** Point the whole studio at a training worker (null = this PC) and reload. */
  setTrainingWorker(name: string | null): Promise<void>;
  startYue2Batch(input: {
    datasetIds: string[];
    lyricTiming: boolean;
    clearCache?: boolean;
    recipe: Partial<trainingApi.Yue2JointTrainRequest>;
  }): Promise<trainingApi.Yue2BatchSummary>;
  /** MM3: the same server-side queue, one recipe for every ticked dataset. */
  startMm3Batch(
    datasetIds: string[],
    recipe: trainingApi.Mm3TrainLmRequest,
    clearCache?: boolean,
  ): Promise<trainingApi.Yue2BatchSummary>;
  pauseYue2Batch(id: string): Promise<void>;
  resumeYue2Batch(id: string): Promise<void>;
  cancelYue2Batch(id: string): Promise<void>;
  addToYue2Batch(id: string, datasetIds: string[]): Promise<void>;
  startPipeline(input: StartPipelineInput): Promise<PipelineSummary>;
  cancelPipeline(id: string): Promise<void>;
  pausePipeline(id: string): Promise<void>;
  resumePipeline(id: string): Promise<void>;
  deletePipelineRecord(id: string, withDatasets: boolean): Promise<void>;
  clearFailedPipelines(ids: string[]): Promise<void>;
  clonePipeline(id: string): Promise<void>;
}

/** `set` as the store hands it to a slice: partials only, no replace. */
export type SetState = (partial: Partial<TrainingState>) => void;
/** `get` as the store hands it to a slice. */
export type GetState = () => TrainingState;
