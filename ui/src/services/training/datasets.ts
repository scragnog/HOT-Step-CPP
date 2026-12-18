// datasets.ts — dataset and sample shapes, scanning, dataset/sample CRUD and
// the caption text sidecars.
import type {
  CaptionReplaceRequest,
  CaptionReplacePreview,
} from '../../../../server/src/contracts/captionReplace';
import type { Sa3DatasetAssets } from '../../../../server/src/contracts/training';
import type { HeartmulaDatasetAssets } from '../../../../server/src/contracts/heartmulaTraining';
import type { FlashDatasetAssets } from '../../../../server/src/contracts/flashTraining';
import type { TagPosition } from './engines';
import type { AceDitPreviewList } from './train-dit-types';
import {
  jsonBody,
  request,
  trainingBase,
  type TrainingReadOptions,
  type TrainingTarget,
} from './client';

export type SampleLabelStatus =
  | 'unlabeled' // no sidecar caption
  | 'labeled' // sidecar caption present
  | 'pending' // queued in an active job
  | 'processing' // currently being labeled
  | 'error'; // last label attempt failed (see `error`)

type FieldSource =
  | 'sidecar'
  | 'understand'
  | 'essentia'
  | 'beat_this'
  | 'sheetsage'
  | 'genius'
  | 'hf-genius'
  | 'lrclib'
  | 'flamingo'
  | 'llm'
  | 'tags'
  | 'filename'
  | 'user';

// ── Dataset ──────────────────────────────────────────────────────────────
export interface TrainingDatasetSummary {
  id: string; // uuid v4
  slug: string; // filesystem-safe, unique
  name: string;
  sourceDir: string; // absolute path to the user's audio folder
  recursive: boolean;
  customTag: string; // trigger word; '' = none
  tagPosition: TagPosition;
  genreRatio: number; // 0-100
  defaultArtist: string;
  defaultAlbum: string;
  defaultGenre: string;
  defaultLanguage: string; // language the user KNOWS the corpus is in; overrides understand's guess
  sampleCount: number;
  labeledCount: number;
  excludedCount: number;
  status: 'draft' | 'labeling' | 'labeled' | 'built' | 'error';
  builtAt: string; // ISO or ''
  datasetJsonPath: string; // absolute path or ''
  /** Friendly album name from the tracks' embedded tags — '' when unknown. */
  albumName: string;
  createdAt: string; // ISO
  updatedAt: string; // ISO
  /** What the dataset has on DISK beyond its row — attached by the list and
   *  detail endpoints, absent on the bare row a PATCH echoes back. */
  assets?: DatasetAssets;
  /** Lyric Studio artist, list endpoint only. */
  artistName?: string;
}

/** One trained adapter directory found on disk. */
interface TrainingAdapterHit {
  path: string; // absolute adapter run dir
  kind: 'dit' | 'lm' | 'mm3-lm' | 'yue2-nar' | 'yue2-ar';
  detail: string; // dit-<base> shorthand / LM size — display only
  trainedAt: string; // ISO or ''
}

/** Per-dataset pipeline progress, read fresh off disk on every request. Both
 *  the ACE fields and the `mm3`/`yue2` blocks are always present on the wire —
 *  the server computes them unconditionally — so DatasetAssetChips.tsx picks
 *  which block to render off the active backend. */
export interface DatasetAssets {
  /** Verified SA3 preparation, cache, snapshots and publication. */
  sa3?: Sa3DatasetAssets;
  /** Verified HeartMuLa prepare cache and published adapter. */
  heartmula?: HeartmulaDatasetAssets;
  /** Flash LM: prepared tokens and trained runs. */
  flash?: FlashDatasetAssets;
  labeled: boolean; // at least one caption — shared across backends
  built: boolean; // dataset.json written — shared across backends
  tensorVariants: number; // preprocessed variant dirs
  tensorVariantKey: string; // newest variant, '' when none
  tensorSamples: number; // .safetensors files in that variant
  ditBase: string; // base the newest variant was preprocessed against
  lm: TrainingAdapterHit | null;
  dit: TrainingAdapterHit | null;
  /** MiniMax-Music3 pipeline stages. */
  mm3?: {
    codesReady: boolean;
    codesCount: number;
    lmAdapter: TrainingAdapterHit | null;
  };
  /** YuE2 pipeline stages. */
  yue2?: {
    latentsReady: boolean;
    clips: number;
    codesReady: boolean;
    cursorReady: boolean;
    narAdapter: TrainingAdapterHit | null;
    arAdapter: TrainingAdapterHit | null;
  };
}

export interface TrainingSample {
  sampleId: string; // sha1(relPath).slice(0,16) — stable
  relPath: string; // path relative to sourceDir, forward slashes
  audioPath: string; // absolute, OS-native separators
  filename: string; // basename with extension
  sidecarPath: string; // absolute path of <stem>.txt
  sidecarExists: boolean;
  fileMissing: boolean; // audio file no longer on disk

  // Sidecar-backed editable fields
  caption: string;
  genre: string;
  bpm: number | null;
  key: string; // e.g. "C minor"  (sidecar key `key`)
  signature: string; // e.g. "4/4"
  language: string; // ISO code or ''
  isInstrumental: boolean;
  lyrics: string;
  customTag: string; // per-sample override; '' inherits dataset tag
  repeat: number; // >= 1
  promptOverride: string | null;

  // Studio-private (labels/<sampleId>.json)
  excluded: boolean;
  labelStatus: SampleLabelStatus;
  error: string | null;
  hasAudioCodes: boolean;
  sources: Partial<
    Record<'caption' | 'lyrics' | 'genre' | 'bpm' | 'key' | 'signature' | 'language', FieldSource>
  >;

  // Derived / read-only
  duration: number; // seconds, 0 if unknown
  sizeBytes: number;
  tagArtist: string; // from embedded audio tags
  tagTitle: string;
  tagAlbum: string;
  labeledAt: string; // ISO or ''
}

export interface TrainingDatasetDetail extends TrainingDatasetSummary {
  samples: TrainingSample[];
  warnings: string[]; // e.g. "Only 6 samples — 10+ recommended"
  activeJobId: string | null;
  preprocessedVariants: number; // subdirs of data/training/tensors/<slug> with a preprocess_meta.json
}
/** YuE2 planner caption (`<stem>.yue2.txt`) — same on-demand pair as MM3. */
export async function getSampleYue2(
  id: string,
  sampleId: string,
  reqOpts?: TrainingReadOptions,
): Promise<{ text: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/yue2`,
    undefined,
    reqOpts,
  );
}

export async function saveSampleYue2(
  id: string,
  sampleId: string,
  text: string,
  reqOpts?: TrainingTarget,
): Promise<{ text: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/yue2`,
    { method: 'PUT', ...jsonBody({ text }) },
    reqOpts,
  );
}
// ── Request / response shapes ────────────────────────────────────────────

export interface ScanPreview {
  root: string;
  audioFiles: number;
  withSidecar: number;
  withCaption: number;
  hasDatasetJson: boolean;
  extensions: Record<string, number>; // { ".flac": 12, ".mp3": 3 }
  sampleNames: string[]; // first 10 basenames
}

export interface CreateDatasetInput {
  name: string;
  sourceDir: string;
  recursive?: boolean;
  customTag?: string;
  tagPosition?: TagPosition;
  genreRatio?: number;
  defaultArtist?: string;
  defaultAlbum?: string;
  defaultGenre?: string;
  defaultLanguage?: string; // default 'english'
}

export type PatchDatasetInput = Partial<{
  name: string;
  customTag: string;
  tagPosition: TagPosition;
  genreRatio: number;
  defaultArtist: string;
  defaultAlbum: string;
  defaultGenre: string;
  defaultLanguage: string;
  recursive: boolean;
}>;

export type PatchSampleInput = Partial<{
  caption: string;
  genre: string;
  bpm: number | null;
  key: string;
  signature: string;
  language: string;
  isInstrumental: boolean;
  lyrics: string;
  customTag: string;
  repeat: number;
  promptOverride: string | null;
  excluded: boolean;
}>;

export type BulkSetInput = Partial<{
  excluded: boolean;
  isInstrumental: boolean;
  genre: string;
  customTag: string;
  language: string;
  repeat: number;
}>;

export interface BulkResult {
  updated: number;
  failed: Array<{ sampleId: string; error: string }>;
}
// ── Scan preview ─────────────────────────────────────────────────────────

export async function scanPreview(
  path: string,
  recursive = true,
  reqOpts?: TrainingReadOptions,
): Promise<ScanPreview> {
  return request<ScanPreview>(
    `/scan-preview?path=${encodeURIComponent(path)}&recursive=${recursive ? 1 : 0}`,
    undefined,
    reqOpts,
  );
}

// ── Dataset CRUD ─────────────────────────────────────────────────────────

export async function listDatasets(
  reqOpts?: TrainingReadOptions,
): Promise<TrainingDatasetSummary[]> {
  const data = await request<{ datasets: TrainingDatasetSummary[] }>(
    '/datasets',
    undefined,
    reqOpts,
  );
  return data.datasets;
}

export async function createDataset(
  input: CreateDatasetInput,
  reqOpts?: TrainingTarget,
): Promise<TrainingDatasetDetail> {
  const data = await request<{ dataset: TrainingDatasetDetail }>(
    '/datasets',
    { method: 'POST', ...jsonBody(input) },
    reqOpts,
  );
  return data.dataset;
}

export async function getDataset(
  id: string,
  reqOpts?: TrainingReadOptions,
): Promise<TrainingDatasetDetail> {
  return request<TrainingDatasetDetail>(`/datasets/${encodeURIComponent(id)}`, undefined, reqOpts);
}

export async function patchDataset(
  id: string,
  patch: PatchDatasetInput,
  reqOpts?: TrainingTarget,
): Promise<TrainingDatasetSummary> {
  const data = await request<{ dataset: TrainingDatasetSummary }>(
    `/datasets/${encodeURIComponent(id)}`,
    { method: 'PATCH', ...jsonBody(patch) },
    reqOpts,
  );
  return data.dataset;
}

export async function rescanDataset(
  id: string,
  reqOpts?: TrainingTarget,
): Promise<TrainingDatasetDetail> {
  return request<TrainingDatasetDetail>(
    `/datasets/${encodeURIComponent(id)}/rescan`,
    { method: 'POST' },
    reqOpts,
  );
}

export async function deleteDataset(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(
    `/datasets/${encodeURIComponent(id)}`,
    { method: 'DELETE' },
    reqOpts,
  );
}

// ── Sample edits ─────────────────────────────────────────────────────────

export async function patchSample(
  id: string,
  sampleId: string,
  patch: PatchSampleInput,
  reqOpts?: TrainingTarget,
): Promise<TrainingSample> {
  const data = await request<{ sample: TrainingSample }>(
    `/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}`,
    { method: 'PATCH', ...jsonBody(patch) },
    reqOpts,
  );
  return data.sample;
}

export async function replaceCaptions(
  id: string,
  input: CaptionReplaceRequest,
  target: TrainingTarget,
): Promise<CaptionReplacePreview> {
  return request<CaptionReplacePreview>(
    `/datasets/${encodeURIComponent(id)}/samples/replace-captions`,
    { method: 'POST', ...jsonBody(input) },
    target,
  );
}

export async function bulkSetSamples(
  id: string,
  sampleIds: string[],
  set: BulkSetInput,
  reqOpts?: TrainingTarget,
): Promise<BulkResult> {
  return request<BulkResult>(
    `/datasets/${encodeURIComponent(id)}/samples/bulk`,
    { method: 'POST', ...jsonBody({ sampleIds, set }) },
    reqOpts,
  );
}

/** Direct audio URL for the preview player — never routed through the playback store. */
export function sampleAudioUrl(id: string, sampleId: string, target?: TrainingTarget): string {
  return `${trainingBase(target?.worker)}/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/audio`;
}

/** MM3 Structured Caption (`<stem>.mm3.txt`) — served on demand, not in the samples list. */
export async function getSampleMm3(
  id: string,
  sampleId: string,
  reqOpts?: TrainingReadOptions,
): Promise<{ text: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/mm3`,
    undefined,
    reqOpts,
  );
}

export async function saveSampleMm3(
  id: string,
  sampleId: string,
  text: string,
  reqOpts?: TrainingTarget,
): Promise<{ text: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/mm3`,
    { method: 'PUT', ...jsonBody({ text }) },
    reqOpts,
  );
}

/** A DiT run's preview takes; `run` omitted = the training job's, else the newest run. */
export function getDitPreviews(
  id: string,
  run?: string,
  opts?: TrainingReadOptions,
): Promise<AceDitPreviewList> {
  return request(
    `/datasets/${encodeURIComponent(id)}/dit-previews${run ? `?run=${encodeURIComponent(run)}` : ''}`,
    undefined,
    opts,
  );
}

/** One more take of a checkpoint (step 0 = base, final = the shipped adapter). */
export function renderDitPreview(
  id: string,
  body: {
    run: string;
    step: number;
    final?: boolean;
    previewSampleId?: string;
    seed?: number;
    randomSeed?: boolean;
  },
  target?: TrainingTarget,
): Promise<AceDitPreviewList> {
  return request(
    `/datasets/${encodeURIComponent(id)}/dit-previews/render`,
    { method: 'POST', ...jsonBody(body) },
    target,
  );
}

/** Change the preview interval of the DiT run training now. */
export function updateTrainDitPreviewEvery(
  id: string,
  jobId: string,
  previewEvery: number,
  target?: TrainingTarget,
): Promise<{ previewEvery: number }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/train-dit/${encodeURIComponent(jobId)}/params`,
    { method: 'PATCH', ...jsonBody({ previewEvery }) },
    target,
  );
}
