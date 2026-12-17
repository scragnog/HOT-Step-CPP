// shared.ts — shapes used by more than one training domain: job kinds and
// status, the preview record and training defaults.
export type TrainingJobKind =
  | 'label'
  | 'enhance-genius'
  | 'enhance-caption'
  | 'enhance-yue2-caption'
  | 'normalise-lyrics'
  | 'build'
  | 'preprocess'
  | 'train-lm'
  | 'train-dit'
  | 'sa3-train'
  // HeartMuLa backbone LoRA; both GPU-lane and engine-stopping.
  | 'heartmula-prepare'
  | 'heartmula-train'
  // Flash LM LoRA (contracts/flashTraining.ts); GPU-lane.
  | 'flash-prepare'
  | 'flash-train'
  | 'lm-calibrate'
  | 'dit-calibrate'
  // MiniMax-Music3. Both GPU-lane and engine-stopping — an MM3 training step
  // peaks at 31.7 GB of a 32 GB card.
  | 'mm3-codes'
  | 'mm3-train-lm'
  // YuE2 NAR LoRA. Both GPU-lane and engine-stopping: preprocess holds a 3.7 GB
  // encode buffer on top of the VAE, training peaks at 19.6 GB at rank 256.
  | 'yue2-preprocess'
  | 'yue2-nar-train'
  // YuE2 AR LoRA — the composer half, the one that carries artist likeness. It
  // needs two more cache stages on top of `yue2-preprocess`, both of which
  // rewrite the same manifest: 'yue2-tokenize' (codec_ids, what the next-token
  // loss is scored on) and 'yue2-align' (cursor_words, what --cursor-weight
  // reads). Each spawns ace-train, so each owns the card.
  | 'yue2-tokenize'
  | 'yue2-stems'
  | 'yue2-align'
  | 'yue2-ar-train'
  | 'yue2-sheet'
  | 'yue2-joint-train'
  | 'yue2-prepare-aitk'
  // Optimise phase: the base model's loss on every prepared song.
  | 'yue2-base-loss';

export type TrainingJobStatus = 'queued' | 'running' | 'done' | 'failed' | 'cancelled';

// ─── MiniMax-Music3 training (mirrors server types.ts) ────────────────────

/** GET /api/training/datasets/:id/mm3 */

/** One rendered preview; the audio is at
 *  GET /api/training/mm3/preview?run=<run>&file=<file>. */
export interface TrainingPreview {
  id: string;
  step: number;
  totalSteps: number;
  kind: 'artist' | 'control';
  base: boolean;
  file: string;
  seconds: number;
  seed: number;
  caption: string;
  loss?: number;
  bytes: number;
  ms: number;
  /** Training pause around this take, ms; arrives in a second frame once training resumes. */
  pauseMs?: number;
  ts: number;
}

// ─── YuE2 NAR LoRA training (mirrors services/training/yue2Train.ts) ──────
//
// A second trainer pair, not a variant of the MM3 one: `yue2-preprocess` turns
// a FOLDER of audio into cached VAE latents, and `yue2-nar-train` trains a LoRA
// on the frozen NAR half from that cache's manifest. Neither reads dataset.json,
// so neither takes a dataset manifest, codes directory or tensor cache — which
// is why none of the Mm3* shapes above are reused.
//
// Every default and every coefficient below arrives from the server; nothing in
// the UI carries its own copy of a measurement.

// ── Jobs ─────────────────────────────────────────────────────────────────
export interface TrainingJobSummary {
  id: string;
  datasetId: string;
  kind: TrainingJobKind;
  status: TrainingJobStatus;
  total: number;
  done: number;
  failed: number;
  currentSampleId: string | null;
  phase: string; // free-form: 'essentia' | 'understand' | 'waiting-for-engine' | 'genius' | 'llm' | 'writing' | 'build'
  // kind==='preprocess' adds: 'engine-stop' | 'loading-models'
  //                          | 'preprocess' | 'stats' | 'engine-restart'
  // kind==='train-lm'   adds: 'engine-stop' | 'loading-models' | 'extract'
  //                          | 'train' | 'export' | 'engine-restart'
  // kind==='train-dit'  adds: 'engine-stop' | 'loading-models'
  //                          | 'train' | 'export' | 'engine-restart'
  engineQueueDepth: number; // # of ace-server jobs ahead of ours; 0 if unknown
  error: string | null;
  createdAt: number; // epoch ms
  startedAt: number | null;
  finishedAt: number | null;
}

/** Statuses that never change again: `done`, `failed`, `cancelled`. Pipelines
 *  add `interrupted` and keep their own rule. Everything job-like — training
 *  jobs, worker updates — shares this one: the server ends a terminal job's
 *  stream, so a subscriber left open only reconnects and replays the buffer. */
const TERMINAL_STATUSES: ReadonlySet<string> = new Set(['done', 'failed', 'cancelled']);

export const isTerminalStatus = (status: string | undefined): boolean =>
  status !== undefined && TERMINAL_STATUSES.has(status);

export interface TrainingDefaults {
  label: Record<string, unknown>;
  preprocess: Record<string, unknown>;
  trainLm: Record<string, unknown>;
  trainDit: Record<string, unknown>;
}
