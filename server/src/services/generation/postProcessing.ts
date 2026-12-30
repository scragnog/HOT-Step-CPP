// generation/postProcessing.ts — Post-generation processing chain
//
// PP-VAE re-encode, Spectral Lifter, Vocal Naturalizer, VST chain, mastering,
// and optional Audio Quality Evaluation.
// Operates on a COPY of the raw WAV — raw generation is never modified.

import fs from 'fs';
import path from 'path';
import { performance } from 'perf_hooks';
import { config } from '../../config.js';
import { isFlac, readAudioAsWav } from '../audio/songFormat.js';
import { aceClient } from '../../services/aceClient.js';
import { runMastering } from '../../routes/mastering.js';
import { applyVstChain, vstChainActive } from '../../routes/vst.js';
import {
  applyGainToFile, applyGain, readWav, writeWav, parseWav, encodeWav,
  measureLevels, limitPeaks, linToDb, FLAT_TOP_RUN,
  type OverflowMode,
} from './audioLevel.js';
import { runVocalNaturalizer, type NaturalizerParams } from './vocalNaturalizer.js';
import { evaluateAudioQuality, formatQualityLog, type QualityResult } from './audioQualityEvaluator.js';
import { tokenizeForSa3, buildStableStepPrompt } from '../sa3Tokenizer.js';
import { wavDurationSec } from '../audioCrop.js';
import { trimWavFile } from '../autoTrim.js';
import { stemCacheKey, readStemCache, writeStemCache } from './stemCache.js';
import { runMm3Refiner, normalizeMm3RefinerParams, type Mm3RefinerParams } from './mm3Refiner.js';

type LogFn = (level: 'INFO' | 'DEBUG' | 'WARNING' | 'ERROR', msg: string) => void;
type StageFn = (stage: string) => void;
/** Fired once per track when Whisper stem-mode is active: stemPath is a temp
 *  WAV of the isolated vocal stem, or null when no stem could be produced
 *  (caller should fall back to full-mix transcription). The caller owns
 *  deleting the temp file. */
type VocalStemFn = (trackIdx: number, stemPath: string | null) => void;

// StableStep GGML backend files — 4 GGUFs at the models dir root.
// tokenizer.json still lives in onnx/sa3 (Node tokenizes).
// Keep in sync with SA3_GGUF_FILES in routes/models.ts.
const SA3_GGUF_FILES = [
  'sa3-dit-BF16.gguf',
  'sa3-same-enc-F16.gguf',
  'sa3-same-dec-F16.gguf',
  'sa3-text-enc-BF16.gguf',
];

/** True if the SA3 GGML backend appears installed (4 root GGUFs + tokenizer). */
function sa3GgufInstalled(): boolean {
  const modelsDir = config.aceServer.models;
  return fs.existsSync(path.join(modelsDir, 'onnx', 'sa3', 'tokenizer.json'))
      && SA3_GGUF_FILES.every(f => fs.existsSync(path.join(modelsDir, f)));
}

// BS-Roformer-Leap "Xe" pair (huggingface.co/pcunwa/BS-Roformer-Leap). Both are
// single-stem models differing only in target_instrument, and both run through
// the engine's native GGML BS-RoFormer (bs-roformer-ggml.h).
// Keep in sync with BS_MODEL_LEAP_XE_* in engine/src/supersep.cpp.
const LEAP_XE_FILES = ['bs_leap_xe_voc-F32.gguf', 'bs_leap_xe_inst-F32.gguf'];

/** True if both Leap Xe checkpoints are present, enabling SUPERSEP_STABLESTEP. */
function leapXeInstalled(): boolean {
  const modelsDir = config.aceServer.models;
  return LEAP_XE_FILES.every(f => fs.existsSync(path.join(modelsDir, 'supersep', f)));
}

// SuperSepLevel values from engine/src/supersep.h.
const SEP_LEVEL_VOCALS_ONLY = 4;  // single 6-stem pass, instrumental = mix − vocals
const SEP_LEVEL_STABLESTEP  = 5;  // dual Leap Xe pass, both stems neural

// SA3's native sample rate (engine/src/sa3-refine.h: SA3_SR 44100). A source
// already at this rate needs no resampling anywhere in the StableStep path.
const SA3_NATIVE_SR = 44100;

// Ceiling for the Gain Offset stage when it is the last thing to touch the
// audio and therefore has to own the ceiling itself. Deliberately close to
// full scale: the job here is to stop the flat-topping, not to quietly
// re-level a render. When anything runs after this stage, peaks pass through
// and this value is unused.
const GAIN_OFFSET_CEILING_DB = -0.3;

// Largest bed-level correction the StableStep recombine will apply to restore
// the source mix balance. A refine that moves the bed further than this has
// something wrong with it, and silently applying a huge gain would hide that.
const STABLESTEP_MAX_BALANCE_DB = 6;

// Peak ceiling for the Final Normalizer's limiter. -1 dBFS is the streaming
// convention and stays the default; the range allows a tighter ceiling when a
// VST maximizer upstream is already sitting near full scale. Anything outside
// the range is a typo or a stale preset, not an intent.
const LUFS_CEILING_DEFAULT_DB = -1.0;
const LUFS_CEILING_MIN_DB = -6.0;
const LUFS_CEILING_MAX_DB = 0.0;

/** Clamp a user/preset ceiling into the usable range, defaulting when absent. */
function clampCeilingDb(v: number | undefined): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return LUFS_CEILING_DEFAULT_DB;
  return Math.min(LUFS_CEILING_MAX_DB, Math.max(LUFS_CEILING_MIN_DB, v));
}

// Ceiling for the final peak guard — the backstop that runs when a stage that
// was supposed to own the ceiling failed. Only engages on a broken chain.
const FINAL_CEILING_DB = -0.3;

export interface PostProcessParams extends Mm3RefinerParams {
  postProcessingEnabled?: boolean;
  /** Hissyfilter: removes the decoder hiss the ACE Music v1 Flash decoder puts
   *  on high frequencies. Runs first, on the raw render, because the filter
   *  works on the decoder's 480-sample STFT grid. Strength 0..1.5, default 1. */
  hissyEnabled?: boolean;
  hissyStrength?: number;
  ppVaeReencode?: boolean;
  ppVaeBlend?: number;
  // StableStep — SA3 (Stable Audio 3) SDEdit refine of the instrumental
  stableStepOn?: boolean;
  stableStep?: boolean;          // preset/settings-file alias for stableStepOn
  stableStepStrength?: number;   // 0..1 init noise level (default 0.3)
  stableStepSteps?: number;      // sampler steps (engine default 8, clamped 1..64)
  /** Engine backend for the SA3 refine: 'gguf' (GGML — CUDA/Vulkan/CPU) or
   *  'auto' (default, also GGML). Old saved values normalize to 'auto'. */
  stableStepBackend?: 'auto' | 'gguf';
  /** Lua plugin routing for the SA3 sampler loop — same registry as the ACE
   *  Generation dropdowns. Absent = the original pingpong/euler path.
   *  Naming a solver replaces the pingpong renoise; SA3 has no CFG uncond, so
   *  APG-family guidance is a pass-through (engine/src/sa3-refine.h). */
  stableStepSolver?: string;
  stableStepScheduler?: string;
  stableStepGuidanceMode?: string;
  stableStepGuidanceScale?: number;
  stableStepPluginParams?: Record<string, string | number>;
  /** StableStep DoRA adapters (models/sa3-adapters/<name>.gguf) merged into
   *  the SA3 DiT at load with per-adapter strength. Forces the GGUF backend. */
  stableStepAdapters?: Array<{ name: string; scale: number }>;
  /** Re-encode the isolated vocal stem through the PP-VAE before recombining.
   *  Default OFF — the PP-VAE is a lossy 60:1 autoencoder round trip: measured
   *  against a resample-only control it costs ~2 dB across the midrange rising
   *  to ~6 dB above 16 kHz, halves the energy above 10 kHz, and drops
   *  input/output coherence below 0.1 above 4 kHz (i.e. the top octaves are
   *  resynthesised, not reproduced). It does smooth AS1.5 vocal fizz, so it
   *  stays available — but opt-in. Off = the original AS1.5 vocal stem is
   *  recombined with the SA3-refined instrumental untouched. */
  stableStepVocalPpVae?: boolean;
  /** Taste trim on the vocal stem when StableStep recombines it with the
   *  refined bed, in dB. Applied on top of the automatic balance restore,
   *  which already puts the bed back at the level the source mix had it.
   *  Default 0 — the restored ratio is the source's own. */
  stableStepVocalTrimDb?: number;
  /** Preserve source dynamics: engine-side windowed envelope match of the
   *  refined audio to the pre-refine source (counters mastered-density
   *  "loudness war" character from adapters trained on commercial masters). */
  stableStepPreserveDynamics?: boolean;
  /** Source blending: 'off' | 'crossover' (source lows + refined highs at a
   *  spectral crossover) | 'mix' (full-band wet/dry). */
  stableStepBlendMode?: 'off' | 'crossover' | 'mix';
  stableStepCrossoverHz?: number;      // crossover center (default 250)
  stableStepCrossoverWidthHz?: number; // transition width (default 200)
  stableStepMix?: number;              // 0 = pure source .. 1 = pure refined
  /** SA3 refine RNG seed. Undefined = engine picks a random seed per refine.
   *  Populated by the generate route: follows the resolved generation seed by
   *  default, or a fixed user override (stableStepSeedFollowsDit=false). */
  stableStepSeed?: number;
  /** Per-track captions (parallel to audioUrls) used to build the SA3 prompt.
   *  Populated by the generate route from the LM results. */
  stableStepCaptions?: string[];
  /** Whisper "Isolate vocals first" toggle — when set (and onVocalStem is
   *  provided), a SuperSep split runs even if StableStep won't consume it. */
  whisperIsolateVocals?: boolean;
  spectralLifterEnabled?: boolean;
  slDenoiseStrength?: number;
  slNoiseFloor?: number;
  slHfMix?: number;
  slTransientBoost?: number;
  slShimmerReduction?: number;
  masteringEnabled?: boolean;
  masteringReference?: string;
  /** Lyric Studio "Master to album track": the album's lyrics set id. The
   *  chain masters to a random track of that album's training dataset and
   *  skips the VST chain. */
  masterToAlbumLyricsSet?: number;
  // Vocal Naturalizer
  vocalNaturalizerEnabled?: boolean;
  naturalizeAmount?: number;
  natVibratoRate?: number;
  natVibratoDepth?: number;
  natFormantStrength?: number;
  natMetallicReduction?: number;
  natQuantizationMask?: number;
  natTransitionSmooth?: number;
  // Context — used to skip naturalizer on instrumentals
  instrumental?: boolean;
  // Pre-VST gain offset (dB)
  gainOffsetDb?: number;
  // Audio Quality Evaluator
  qualityEvalEnabled?: boolean;
  qualityEvalTarget?: 'unmastered' | 'mastered' | 'both';
  // Final Normalizer — LUFS normalization, the last audio-modifying stage.
  // Independent of the mastering stage: it runs after the VST chain and after
  // mastering, whichever of those are on, so every deliverable lands on the
  // same integrated loudness.
  lufsEnabled?: boolean;
  lufsTarget?: number;       // target integrated LUFS (e.g. -14)
  lufsCeilingDb?: number;    // peak ceiling for its limiter, dBFS (default -1)
  // Pipeline parallelism
  parallelQualityEval?: boolean;
}

/** Quality scores for a single track (unmastered, mastered, or both). */
export interface TrackQualityScores {
  unmastered?: QualityResult;
  mastered?: QualityResult;
}

/** Score raw generation output when the post-processing chain is disabled. */
export function scoreRawTracks(audioUrls: string[], log: (level: any, message: string) => void): TrackQualityScores[] {
  return audioUrls.map(url => {
    try {
      const result = evaluateAudioQuality(path.join(config.data.audioDir, path.basename(url)));
      log('INFO', formatQualityLog(result, `Unmastered ${path.basename(url)}`));
      return { unmastered: result };
    } catch (err: any) {
      log('WARNING', `[Quality] Unmastered eval failed (non-fatal): ${err.message}`);
      return {};
    }
  });
}

/** Result of the full post-processing chain. */
export interface PostProcessResult {
  masteredUrls: string[];
  qualityScores: TrackQualityScores[];
  timing: Array<{ name: string; ms: number }>;
  /** Declined optional stages. Re-processing can keep the raw track and
   *  report a warning rather than fail when no stage produced a master. */
  warnings?: string[];
  /** Stages that failed outright. Re-processing reports these as the error
   *  when no stage produced a master. */
  errors?: string[];
}

// ── Shared vocal separation ─────────────────────────────────────────────────

/** Result of a VOCALS_ONLY SuperSep split (stems are 44.1 kHz WAVs). */
interface VocalSeparation {
  sepId: string;
  stems: Array<{ index: number; category: string; hidden: boolean }>;
  vocalIndex: number;
  vocalBuf: Buffer;
  instBuf: Buffer;
  /** Which SuperSep strategy produced these stems — carried so a later stage
   *  can redo the split the same way without reaching back for the flags that
   *  chose it. */
  level: number;
}

/** Run a 2-stem (Vocals + Instrumental) split via the engine's SuperSep API and
 *  fetch both stems. Returns null when the split produced no usable
 *  vocal/instrumental pair (silent stems are dropped engine-side). Throws on
 *  separation failure/timeout.
 *
 *  `level` picks the separation strategy — see the SuperSepLevel constants. */
async function separateVocals(
  srcBuf: Buffer,
  level: number = SEP_LEVEL_VOCALS_ONLY,
): Promise<VocalSeparation | null> {
  const sepId = await aceClient.submitSuperSepSeparate(srcBuf, level);

  // Poll separation to completion (GPU-serialized with other engine work)
  const sepDeadline = Date.now() + 30 * 60_000;
  for (;;) {
    const prog = await aceClient.superSepProgress(sepId);
    if (prog.status === 'done') break;
    if (prog.status === 'failed' || prog.status === 'cancelled') {
      throw new Error(`SuperSep ${prog.status}: ${prog.error || prog.message || 'unknown'}`);
    }
    if (Date.now() > sepDeadline) throw new Error('SuperSep separation timed out');
    await new Promise(r => setTimeout(r, 500));
  }

  const sepResult = await aceClient.superSepResult(sepId);
  const stems = sepResult.stems;
  const vocalStem = stems.find(s => s.category === 'vocals' && !s.hidden);
  const instStem = stems.find(s => s.category === 'instruments' && !s.hidden);
  if (!vocalStem || !instStem) return null;

  // f32 stems: these feed the SA3 refine and the recombine, both mid-chain.
  const instBuf = await aceClient.superSepStem(sepId, instStem.index, 'f32');
  const vocalBuf = await aceClient.superSepStem(sepId, vocalStem.index, 'f32');
  return { sepId, stems, vocalIndex: vocalStem.index, vocalBuf, instBuf, level };
}

/**
 * separateVocals(), but served from disk when this exact audio has been split
 * this way before.
 *
 * The chain separates the raw render, before any stage has modified it, so the
 * separator sees identical bytes on every run over a track — and a
 * run-listen-tweak-run loop paid ~22 s of GPU per iteration to be told the
 * same thing again. A miss behaves exactly as before, including the caching of
 * a null result, which costs a full separation to discover.
 */
async function separateVocalsCached(
  srcBuf: Buffer,
  level: number,
  log: LogFn,
  /** Run only when the split really has to happen — the stage message and the
   *  VRAM the separator needs are both wasted on a hit, and the eviction in
   *  particular costs an SA3 reload for nothing. */
  onMiss?: () => Promise<void>,
): Promise<VocalSeparation | null> {
  const key = stemCacheKey(srcBuf, level);
  const hit = readStemCache(key);
  if (hit) {
    if ('empty' in hit) {
      log('INFO', '[SuperSep] Cached split for this audio: no vocal to separate');
      return null;
    }
    log('INFO', `[SuperSep] Reusing the cached split for this audio (${key.slice(-8)}) — no separation needed`);
    return { ...hit, level };
  }

  if (onMiss) await onMiss();
  const sep = await separateVocals(srcBuf, level);
  writeStemCache(key, sep, level);
  return sep;
}

/**
 * Normalize a raw params object (a generation job's params, or a browser's
 * live settings) into the shape runPostProcessingChain expects: flag aliases
 * resolved, defaults filled, adapter lists cleaned.
 *
 * Both entry points into the chain go through here. The generation path and
 * the after-the-fact re-run used to be free to disagree about what
 * "stableStepBackend: undefined" meant, which is exactly the kind of drift
 * that makes a knob look dead on one path and live on the other.
 *
 * `captions` is per-track and feeds StableStep prompt building — the LM
 * caption when there is one, otherwise the user's style text.
 */
export function normalizePpParams(raw: any, captions: string[]): PostProcessParams {
  return {
    ...raw,
    ...normalizeMm3RefinerParams(raw),
    parallelQualityEval: !!raw.parallelQualityEval,
    // StableStep (SA3 refine): normalize the flag (preset files may use the
    // "stableStep" alias) and default the strength.
    stableStepOn: !!(raw.stableStepOn ?? raw.stableStep),
    stableStepStrength: typeof raw.stableStepStrength === 'number' ? raw.stableStepStrength : 0.3,
    // Engine backend: only 'gguf' survives. Any other saved value normalizes
    // to 'auto', which the engine resolves to GGML.
    stableStepBackend: raw.stableStepBackend === 'gguf' ? 'gguf' as const : 'auto' as const,
    // StableStep DoRA adapters: [{name, scale}] — normalized, disabled/zero
    // entries dropped (engine forces GGUF backend when any are active).
    stableStepAdapters: Array.isArray(raw.stableStepAdapters)
      ? (raw.stableStepAdapters as Array<{ name?: string; scale?: number }>)
          .filter(a => a && typeof a.name === 'string' && a.name.length > 0)
          .map(a => ({ name: a.name as string, scale: typeof a.scale === 'number' ? a.scale : 1.0 }))
          .filter(a => a.scale !== 0)
      : [],
    // Preserve source dynamics (envelope match) — default ON
    stableStepPreserveDynamics: raw.stableStepPreserveDynamics !== false,
    // PP-VAE re-encode of the vocal stem — default OFF (lossy round trip;
    // omitted = the original AS1.5 vocals are recombined untouched)
    stableStepVocalPpVae: raw.stableStepVocalPpVae === true,
    // Taste trim on the recombined vocal, dB. 0 = the source mix's own
    // vocal-to-bed ratio, which the balance restore re-establishes.
    stableStepVocalTrimDb: typeof raw.stableStepVocalTrimDb === 'number' ? raw.stableStepVocalTrimDb : 0,
    // Source blending: 'off' | 'crossover' | 'mix'
    stableStepBlendMode: (raw.stableStepBlendMode === 'crossover' || raw.stableStepBlendMode === 'mix')
      ? raw.stableStepBlendMode as 'crossover' | 'mix' : 'off' as const,
    stableStepCrossoverHz: typeof raw.stableStepCrossoverHz === 'number' ? raw.stableStepCrossoverHz : 250,
    stableStepCrossoverWidthHz: typeof raw.stableStepCrossoverWidthHz === 'number' ? raw.stableStepCrossoverWidthHz : 200,
    stableStepMix: typeof raw.stableStepMix === 'number' ? raw.stableStepMix : 1,
    // SA3 refine seed: follow the RESOLVED generation seed by default
    // (raw.seed is back-filled from aceReq.seed, so this is deterministic per
    // song even with a randomized master seed), or a fixed override when
    // stableStepSeedFollowsDit === false.
    stableStepSeed: raw.stableStepSeedFollowsDit === false
      ? (typeof raw.stableStepSeed === 'number' ? raw.stableStepSeed : undefined)
      : (typeof raw.seed === 'number' && raw.seed >= 0 ? raw.seed : undefined),
    stableStepCaptions: captions,
    whisperIsolateVocals: !!raw.whisperIsolateVocals,
  };
}

/** Run the full post-processing chain on a list of audio files.
 *  onVocalStem (optional): requests the isolated vocal stem for Whisper
 *  transcription — see VocalStemFn. Fired per track as soon as the shared
 *  SuperSep split completes, so CPU transcription overlaps later GPU stages. */
export async function runPostProcessingChain(
  audioUrls: string[],
  params: PostProcessParams,
  totalTracks: number,
  jobId: string,
  log: LogFn,
  setStage: StageFn,
  onVocalStem?: VocalStemFn,
  /** Server-internal, never from a request: per track, the untrimmed render
   *  when auto-trim already cut the raw file. Hissyfilter filters this copy and
   *  repeats the same cut and fade. The caller owns and deletes the file. */
  internal?: { hissyPreTrim?: Array<{ source: string; trimSample: number; fadeSamples: number } | null> },
): Promise<PostProcessResult> {
  const ppMasterOn = params.postProcessingEnabled !== false;
  const stableStepOn = ppMasterOn && !!(params.stableStepOn ?? params.stableStep);
  const ppVaeOn = ppMasterOn && !!params.ppVaeReencode;
  const spectralLifterOn = ppMasterOn && !!params.spectralLifterEnabled;
  let masteringRef = params.masteringReference;
  const albumMaster = ppMasterOn && params.masterToAlbumLyricsSet !== undefined && params.masterToAlbumLyricsSet !== null;
  if (albumMaster) {
    const { albumDatasetAudio } = await import('../training/yue2DatasetCaptions.js');
    const tracks = await albumDatasetAudio(Number(params.masterToAlbumLyricsSet)).catch(() => [] as string[]);
    if (tracks.length) {
      masteringRef = tracks[Math.floor(Math.random() * tracks.length)];
      log('INFO', `[Mastering] Master to album track: ${path.basename(masteringRef)} (one of ${tracks.length}); VST chain skipped`);
    } else {
      log('WARNING', '[Mastering] Master to album track: this album has no training dataset with audio, so the mastering reference stays as set; VST chain skipped');
    }
  }
  const masteringOn = ppMasterOn && !!masteringRef && !!params.masteringEnabled;
  // Hoisted: earlier stages need to know whether anything runs after them
  // before they decide what to do with peaks that exceed full scale.
  // The Final Normalizer is independent of the mastering stage — it is the
  // last thing to touch the audio whatever ran before it, including a VST
  // chain doing the actual mastering (the common case here is Ozone).
  const lufsWillRun = ppMasterOn && !!params.lufsEnabled && params.lufsTarget !== undefined;
  const masteredUrls: string[] = [];
  const qualityScores: TrackQualityScores[] = [];
  const timing: Array<{ name: string; ms: number }> = [];
  const warnings: string[] = [];
  const errors: string[] = [];
  const qeOn = !!params.qualityEvalEnabled;
  const qeTarget = params.qualityEvalTarget || 'unmastered';

  for (let i = 0; i < audioUrls.length; i++) {
    const audioUrl = audioUrls[i];
    const audioFilename = path.basename(audioUrl);
    const rawWavPath = path.join(config.data.audioDir, audioFilename);

    const rawIsFlac = isFlac(rawWavPath);
    if (!rawIsFlac && !rawWavPath.endsWith('.wav')) { masteredUrls.push(''); continue; }

    // Every stage reads and writes WAV, so a song stored as FLAC is worked on as
    // a decoded copy and the caller stores the master the way Settings asks.
    const processedFilename = `${path.parse(audioFilename).name}_mastered.wav`;
    const processedPath = path.join(config.data.audioDir, processedFilename);

    if (rawIsFlac) fs.writeFileSync(processedPath, readAudioAsWav(rawWavPath));
    else fs.copyFileSync(rawWavPath, processedPath);
    let anyStageRan = false;
    const trackQuality: TrackQualityScores = {};

    // ── Quality Evaluation: Unmastered (before any PP) ──
    // When parallelQualityEval is enabled, fire QE concurrently with PP-VAE
    // (they operate on different files: QE reads rawWavPath, PP-VAE reads processedPath)
    let qePrePromise: Promise<void> | undefined;
    const runQePre = async () => {
      if (!(qeOn && (qeTarget === 'unmastered' || qeTarget === 'both'))) return;
      const qeStart = performance.now();
      try {
        if (!params.parallelQualityEval) {
          setStage(`Quality check (unmastered)${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);
        }
        // No stage has run yet, so the working copy still holds the raw audio.
        const result = evaluateAudioQuality(rawIsFlac ? processedPath : rawWavPath);
        trackQuality.unmastered = result;
        log('INFO', formatQualityLog(result, `Unmastered ${audioFilename}`));
      } catch (qeErr: any) {
        log('WARNING', `[Quality] Unmastered eval failed (non-fatal): ${qeErr.message}`);
      }
      const qeMs = Math.round(performance.now() - qeStart);
      if (qeMs > 50) timing.push({ name: 'Quality Eval (pre)', ms: qeMs });
    };

    if (params.parallelQualityEval) {
      // Fire and continue — will be awaited before mastered QE
      qePrePromise = runQePre();
    } else {
      await runQePre();
    }

    // ── Hissyfilter (first: it needs the raw render's 480-sample grid) ──
    const hissyStrength = Math.min(1.5, Math.max(0, params.hissyStrength ?? 1));
    if (ppMasterOn && params.hissyEnabled && hissyStrength > 0) {
      const started = performance.now();
      setStage(`Hissyfilter${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);
      try {
        const pre = internal?.hissyPreTrim?.[i];
        const untrimmed = !!pre && fs.existsSync(pre.source);
        const res = await aceClient.submitHissyfilter(fs.readFileSync(untrimmed ? pre!.source : processedPath),
          hissyStrength, 'f32');
        if (Buffer.isBuffer(res.body)) {
          // Trim a side file first, so a failed trim never leaves an overlength master.
          const staged = processedPath + '.hissy.tmp.wav';
          try {
            fs.writeFileSync(staged, res.body);
            if (untrimmed) trimWavFile(staged, pre!.trimSample, pre!.fadeSamples);
            fs.renameSync(staged, processedPath);
          } finally {
            fs.rmSync(staged, { force: true });
          }
          anyStageRan = true;
          log('INFO', `[Hissyfilter] Strength ${hissyStrength} applied to ${audioFilename}`);
        } else {
          // 501 is a declined stage (no weights); anything else is a failure.
          const message = res.status === 501
            ? `[Hissyfilter] Skipped: the weights are not installed (Model Manager, Flash)`
            : `[Hissyfilter] Failed (${res.status}): ${res.body}`;
          (res.status === 501 ? warnings : errors).push(message);
          log('WARNING', message);
        }
      } catch (err: any) {
        errors.push(`[Hissyfilter] Failed: ${err.message}`);
        log('WARNING', `[Hissyfilter] Failed: ${err.message}`);
      }
      timing.push({ name: 'Hissyfilter', ms: Math.round(performance.now() - started) });
    }

    if (ppMasterOn && params.mm3RefinerEnabled && params.mm3RefinerMix !== 0) {
      const started = performance.now();
      const refined = await runMm3Refiner(fs.readFileSync(processedPath), params, (level, message) => {
        if (level === 'WARNING') warnings.push(message);
        log(level, message);
      }, setStage);
      if (refined) {
        fs.writeFileSync(processedPath, refined);
        anyStageRan = true;
      }
      timing.push({ name: 'MM3 refiner', ms: Math.round(performance.now() - started) });
    }

    // ── Shared vocal separation (StableStep stem workflow + Whisper isolation) ──
    // 2-stem vocal/instrumental split, run at most ONCE per track. Consumers:
    //   - StableStep (vocal gens): SA3-refines the instrumental stem and
    //     recombines it with the vocal stem.
    //   - Whisper isolation (onVocalStem): the vocal stem is written to a temp
    //     WAV and handed to the caller BEFORE the SA3 refine so CPU
    //     transcription overlaps the GPU work.
    // Deliberately NOT gated on ppMasterOn: the split is a service for
    // Whisper, not an audio-modifying PP stage (anyStageRan untouched).
    const sa3Available = sa3GgufInstalled();
    // The split is NOT optional for a vocal track: SA3 refines instrumental
    // only, so handing it a full mix makes it hallucinate replacement vocals.
    // It is a correctness requirement, not a quality nicety.
    const stableStepWantsStems = stableStepOn && sa3Available && !params.instrumental;
    const whisperWantsStems = !!onVocalStem && !!params.whisperIsolateVocals && !params.instrumental;
    let vocalSep: VocalSeparation | null = null;

    if (stableStepWantsStems || whisperWantsStems) {
      const sepStart = performance.now();
      // StableStep gets the dual Leap Xe pass when both checkpoints are
      // installed: the vocal that is re-applied after the refine comes from the
      // vocal-target model and the instrumental fed to SA3 comes from the
      // instrumental-target model, so neither stem is a mix-minus residual.
      // Whisper-only splits stay on the single 6-stem pass — one model load
      // instead of two, and transcription does not need that precision.
      const useLeap = stableStepWantsStems && leapXeInstalled();
      const sepLevel = useLeap ? SEP_LEVEL_STABLESTEP : SEP_LEVEL_VOCALS_ONLY;
      if (stableStepWantsStems && !useLeap) {
        log('INFO', '[SuperSep] Leap Xe models not installed — using the 6-stem '
          + 'BS-RoFormer pass (instrumental derived as mix − vocals)');
      }
      // Only when the split is actually going to run — on a cache hit there is
      // no separator to make room for, and evicting SA3 would just buy it a
      // cold reload for the refine two steps later.
      const prepareForSeparation = async (): Promise<void> => {
        setStage(`Separating vocals${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);

        // A previous track's refine can leave the SA3 DiT resident (~2.8 GB),
        // while BS-RoFormer wants ~2.6 GB CONTIGUOUS for its attention matrix.
        // Fragmentation, not total free VRAM, is what fails there — so evict SA3
        // before the split rather than after an allocation failure. It reloads
        // on demand when the refine runs a few lines below. Best-effort by
        // design: in_use modules are skipped and any error here is non-fatal,
        // because the separation may well succeed without the eviction.
        if (!stableStepWantsStems) return;
        try {
          const loaded = await aceClient.listLoadedModels();
          for (const m of loaded.filter(x => x.label.toLowerCase().includes('sa3') && !x.in_use)) {
            if (await aceClient.unloadLabel(m.label)) {
              log('INFO', `[StableStep] Evicted ${m.label} (${m.mb.toFixed(0)} MB) before vocal separation`);
            }
          }
        } catch (evErr: any) {
          log('DEBUG', `[StableStep] SA3 eviction before separation failed (non-fatal): ${evErr?.message ?? evErr}`);
        }
      };

      try {
        log('INFO', `[SuperSep] Vocal split via level ${sepLevel}`
          + `${useLeap ? ' (dual BS-Roformer-Leap Xe)' : ' (BS-RoFormer 6-stem)'}`);
        vocalSep = await separateVocalsCached(
          fs.readFileSync(processedPath), sepLevel, log, prepareForSeparation,
        );
        if (!vocalSep) {
          log('INFO', '[SuperSep] No vocal/instrumental split (no vocal energy detected)');
        }
      } catch (sepErr: any) {
        log('WARNING', `[SuperSep] Vocal separation failed (non-fatal): ${sepErr.message}`);
      }
      timing.push({ name: 'Vocal Separation', ms: Math.round(performance.now() - sepStart) });
    }

    // Hand the vocal stem to the Whisper callback (null = fall back to full mix)
    if (onVocalStem) {
      let stemPath: string | null = null;
      if (vocalSep) {
        try {
          stemPath = processedPath + '.vocalstem.tmp.wav';
          fs.writeFileSync(stemPath, vocalSep.vocalBuf);
        } catch (stemErr: any) {
          log('WARNING', `[SuperSep] Failed to write vocal stem for Whisper: ${stemErr.message}`);
          stemPath = null;
        }
      }
      onVocalStem(i, stemPath);
    }

    // ── StableStep: SA3 SDEdit refine (before PP-VAE) ──
    // Instrumental gens: refine the whole mix through the SA3 model.
    // Vocal gens: consume the shared split above — SA3-refine the
    // instrumental, optionally PP-VAE the vocals (off by default, see
    // stableStepVocalPpVae), then recombine sample-wise in Node.
    if (stableStepOn) {
      const ssStart = performance.now();
      try {
        if (!sa3Available) {
          log('WARNING', '[StableStep] SA3 models not installed (root sa3-*.gguf + onnx/sa3/tokenizer.json) — skipping');
        } else {
          // Engine backend: 'gguf' or undefined (engine auto, also GGML).
          const backend = params.stableStepBackend === 'gguf' ? 'gguf' as const : undefined;
          const adapters = (params.stableStepAdapters ?? []).filter(a => a && a.name && a.scale !== 0);
          const envMatch = params.stableStepPreserveDynamics !== false;
          const blendMode = params.stableStepBlendMode ?? 'off';
          const blendOpts = blendMode === 'mix'
            ? { mix: Math.min(1, Math.max(0, params.stableStepMix ?? 1)) }
            : blendMode === 'crossover'
              ? { bandBlend: true, bandFreq: params.stableStepCrossoverHz ?? 250,
                  bandWidth: params.stableStepCrossoverWidthHz ?? 200 }
              : {};
          if (blendMode !== 'off') {
            log('INFO', `[StableStep] Source blend: ${JSON.stringify(blendOpts)}`);
          }
          if (adapters.length > 0) {
            log('INFO', `[StableStep] Adapters: ${adapters.map(a => `${a.name}@${a.scale}`).join(', ')}`);
          }
          const strength = params.stableStepStrength ?? 0.3;
          // Lua plugin routing + step count. Spread into every submitSa3Refine
          // call below so the three refine branches (whole-mix, no-split,
          // stem-split) cannot drift apart. Each field is omitted unless set,
          // which is what keeps the engine on its bit-identical default path.
          const sa3PluginOpts = {
            ...(params.stableStepSteps !== undefined ? { steps: params.stableStepSteps } : {}),
            ...(params.stableStepSolver ? { solver: params.stableStepSolver } : {}),
            ...(params.stableStepScheduler ? { scheduler: params.stableStepScheduler } : {}),
            ...(params.stableStepGuidanceMode ? { guidanceMode: params.stableStepGuidanceMode } : {}),
            ...(params.stableStepGuidanceScale && params.stableStepGuidanceScale > 1
              ? { guidanceScale: params.stableStepGuidanceScale } : {}),
            ...(params.stableStepPluginParams && Object.keys(params.stableStepPluginParams).length > 0
              ? { pluginParams: params.stableStepPluginParams } : {}),
          };
          if (sa3PluginOpts.solver || sa3PluginOpts.scheduler || sa3PluginOpts.guidanceMode) {
            log('INFO', `[StableStep] Plugins: solver=${sa3PluginOpts.solver ?? '(pingpong)'} `
              + `scheduler=${sa3PluginOpts.scheduler ?? '(sa3 logsnr)'} `
              + `guidance=${sa3PluginOpts.guidanceMode ?? '(none)'}`);
          }
          const ssSeed = params.stableStepSeed;
          if (ssSeed !== undefined) log('INFO', `[StableStep] Seed: ${ssSeed}`);
          const caption = params.stableStepCaptions?.[i] || '';
          const durationSec = wavDurationSec(processedPath);
          const prompt = buildStableStepPrompt(caption, durationSec);
          const { ids, nTokens } = await tokenizeForSa3(prompt);
          log('INFO', `[StableStep] Prompt (${nTokens} tokens): ${prompt}`);
          const suffix = totalTracks > 1 ? ` (${i + 1}/${totalTracks})` : '';

          if (params.instrumental) {
            // Whole-mix refine — no stems needed
            setStage(`StableStep: refining instrumental${suffix}...`);
            const wavBuf = fs.readFileSync(processedPath);
            const refined = await aceClient.submitSa3Refine(wavBuf, {
              tokens: ids, nTokens, strength, backend, adapters, envMatch, seed: ssSeed,
              outFmt: 'f32', ...blendOpts, ...sa3PluginOpts,
            });
            fs.writeFileSync(processedPath, refined);
          } else if (!vocalSep) {
            // No vocal/instrumental split available (no vocal energy detected,
            // or the separation failed) — refine the whole mix directly.
            log('INFO', '[StableStep] No vocal/instrumental split — refining full mix');
            setStage(`StableStep: refining instrumental${suffix}...`);
            const srcBuf = fs.readFileSync(processedPath);
            const refined = await aceClient.submitSa3Refine(srcBuf, {
              tokens: ids, nTokens, strength, backend, adapters, envMatch, seed: ssSeed,
              outFmt: 'f32', ...blendOpts, ...sa3PluginOpts,
            });
            fs.writeFileSync(processedPath, refined);
          } else {
            // Stems from the shared split above come back at 44.1 kHz, which is
            // also SA3's native rate (sa3-refine.h SA3_SR 44100).
            //
            // The 48 kHz round-trip below exists only because ACE's own output
            // is 48 kHz and the final mix has to match it. When the SOURCE is
            // already 44.1 kHz (MiniMax-Music3), every rate in this branch
            // agrees natively: SA3 in and out, both stems, and the mix. That
            // path needs no out_sr override and no vocal resample at all —
            // which also means it never touches PP-VAE, an ACE-only model.
            const vs = vocalSep;
            const srcRate = parseWav(fs.readFileSync(processedPath)).sampleRate;
            const nativeRate = srcRate === SA3_NATIVE_SR;
            if (nativeRate) {
              log('INFO', `[StableStep] Source is ${srcRate} Hz — SA3 native; `
                + 'stems, refine and mix all stay at that rate (no resample)');
            }

            setStage(`StableStep: refining instrumental${suffix}...`);
            const refinedInst = await aceClient.submitSa3Refine(vs.instBuf, {
              tokens: ids, nTokens, strength, backend, adapters, envMatch, seed: ssSeed,
              outFmt: 'f32',
              // Omitted on the native path: the engine defaults out_sr to the
              // input rate, so asking for anything would force a resample.
              ...(nativeRate ? {} : { outSr: 48000 }),
              ...blendOpts, ...sa3PluginOpts,
            });

            setStage(`StableStep: processing vocals${suffix}...`);

            // The raw stem is 44.1 kHz and has to reach 48 kHz to mix with the
            // refined instrumental. /pp-vae-reencode?blend=1.0 returns straight
            // after the engine's 48 kHz decode, before any VAE work (see
            // hot-step-server.cpp), so it is a pure resample that preserves
            // level to within 0.01 dB — measured, not assumed.
            const rawVocalsAt48k = async (): Promise<Buffer> => {
              try {
                return await aceClient.submitPpVaeReencode(vs.vocalBuf, 1.0, 'f32');
              } catch (rErr: any) {
                // That endpoint 501s when no PP-VAE model is installed, even at
                // blend=1.0. Fall back to a solo-stem recombine — it resamples,
                // but ALSO peak-normalises to -1 dBFS (supersep_recombine in
                // supersep.cpp), which would push the vocal several dB above
                // the instrumental. Undo that by matching the source RMS.
                log('WARNING', `[StableStep] 48 kHz resample via PP-VAE passthrough failed `
                  + `(${rErr.message}) — falling back to stem recombine`);

                // The recombine is the one consumer that needs the engine-side
                // separation job rather than the stems themselves, so a split
                // that came out of the cache cannot serve it: the job it names
                // belongs to an engine run that has since moved on. Redo the
                // split for real — the slow path, but only ever reached when
                // PP-VAE is missing AND the stems were cached.
                let live = vs;
                try {
                  await aceClient.superSepProgress(vs.sepId);
                } catch {
                  log('WARNING', '[StableStep] Cached split has no live separation to recombine '
                    + '— separating again for the vocal resample');
                  const fresh = await separateVocals(fs.readFileSync(processedPath), vs.level);
                  if (!fresh) throw new Error('Re-separation for the vocal resample found no vocal stem');
                  live = fresh;
                }

                const recombined = await aceClient.superSepRecombine(live.sepId,
                  live.stems.map(s => ({ index: s.index, volume: 1.0, muted: s.index !== live.vocalIndex })),
                  'f32');
                return matchRms(recombined, live.vocalBuf);
              }
            };

            let cleanVocals: Buffer;
            if (nativeRate) {
              // Both stems and the refined instrumental are already at the
              // source rate — the vocal stem goes back in untouched. PP-VAE
              // vocal cleanup is deliberately skipped here even when asked for:
              // it is an ACE VAE round-trip that would also force 48 kHz.
              if (params.stableStepVocalPpVae) {
                log('INFO', '[StableStep] Vocal PP-VAE skipped — ACE-only model, and the '
                  + 'native-rate path needs no resample');
              }
              cleanVocals = vs.vocalBuf;
            } else if (params.stableStepVocalPpVae) {
              try {
                cleanVocals = await aceClient.submitPpVaeReencode(vs.vocalBuf, 0.0, 'f32'); // 48 kHz out
              } catch (vErr: any) {
                log('WARNING', `[StableStep] Vocal PP-VAE failed, using raw vocal stem: ${vErr.message}`);
                cleanVocals = await rawVocalsAt48k();
              }
            } else {
              log('INFO', '[StableStep] Vocal PP-VAE off — remixing the original AS1.5 vocal stem (48 kHz resample only)');
              cleanVocals = await rawVocalsAt48k();
            }

            setStage(`StableStep: recombining${suffix}...`);

            // ── Balance restore ──
            //
            // The refine is meant to change the instrumental's timbre, not its
            // level. The engine's env_match/rms_match should already hold the
            // level, but not on every path: the envelope match caps its gain
            // at 8x, and the mix/band-blend modes splice source content back
            // in after it has run. When the bed comes back louder than it went
            // in, summing at unity buries the vocal by exactly that much.
            //
            // So measure both stems as the separation produced them, measure
            // the bed after the refine, and put the bed back where the source
            // mix had it. Where the engine already preserved the level this is
            // a no-op and logs as one. RMS is sample-rate independent, so the
            // 44.1-vs-48 kHz difference on the resampled path does not matter.
            const srcInst  = measureLevels(parseWav(vs.instBuf),  { skipTruePeak: true });
            const srcVocal = measureLevels(parseWav(vs.vocalBuf), { skipTruePeak: true });
            const refWav   = parseWav(refinedInst);
            const refInst  = measureLevels(refWav, { skipTruePeak: true });

            let balanceDb = 0;
            if (srcInst.rms > 1e-8 && refInst.rms > 1e-8) {
              balanceDb = linToDb(srcInst.rms) - linToDb(refInst.rms);
            }
            if (Math.abs(balanceDb) > STABLESTEP_MAX_BALANCE_DB) {
              log('WARNING', `[StableStep] Bed level moved ${balanceDb.toFixed(1)} dB through the `
                + `refine — clamping the correction to ${STABLESTEP_MAX_BALANCE_DB} dB. `
                + `Something upstream is off; the mix balance will not be exact.`);
              balanceDb = Math.sign(balanceDb) * STABLESTEP_MAX_BALANCE_DB;
            }

            // Correct the BED, not the vocal: this restores the ratio while
            // leaving the vocal's absolute level exactly as the separation
            // produced it.
            let instForMix = refinedInst;
            if (Math.abs(balanceDb) >= 0.05) {
              applyGain(refWav, balanceDb, 'passthrough');
              instForMix = encodeWav(refWav, 'f32');
            }

            // Optional taste trim on the vocal, on top of the restored ratio.
            let vocalsForMix = cleanVocals;
            const vocalTrimDb = params.stableStepVocalTrimDb ?? 0;
            if (vocalTrimDb !== 0) {
              const vw = parseWav(cleanVocals);
              applyGain(vw, vocalTrimDb, 'passthrough');
              vocalsForMix = encodeWav(vw, 'f32');
            }

            const srcRatioDb = linToDb(srcVocal.rms) - linToDb(srcInst.rms);
            log('INFO', `[StableStep] Stem balance | vocal ${srcVocal.rmsDb.toFixed(1)} dB RMS, `
              + `bed ${srcInst.rmsDb.toFixed(1)} → ${refInst.rmsDb.toFixed(1)} dB RMS through the refine `
              + `| vocal-to-bed ${srcRatioDb.toFixed(1)} dB`);
            log('INFO', `[StableStep] Balance restore ${balanceDb >= 0 ? '+' : ''}${balanceDb.toFixed(2)} dB on the bed`
              + `${Math.abs(balanceDb) < 0.05 ? ' (engine already held it — no change)' : ''}`
              + `${vocalTrimDb !== 0 ? `, vocal trim ${vocalTrimDb > 0 ? '+' : ''}${vocalTrimDb} dB` : ''}`);

            const mixed = mixWavBuffers(instForMix, vocalsForMix);
            const mixM = measureLevels(parseWav(mixed), { skipTruePeak: true });
            log('INFO', `[StableStep] Recombined | peak ${mixM.samplePeakDb.toFixed(1)} dBFS, `
              + `${mixM.rmsDb.toFixed(1)} dB RMS`
              + `${mixM.samplePeak > 1 ? ' (over full scale — passed on for a later stage to limit)' : ''}`);
            fs.writeFileSync(processedPath, mixed);
          }

          anyStageRan = true;
          log('INFO', `[StableStep] Refined ${audioFilename} (strength=${strength}, backend=${backend ?? 'auto'})`);
        }
      } catch (ssErr: any) {
        log('WARNING', `[StableStep] Failed (non-fatal): ${ssErr.message}`);
      }
      timing.push({ name: 'StableStep', ms: Math.round(performance.now() - ssStart) });
    }

    if (ppVaeOn) {
      const ppVaeStart = performance.now();
      setStage(`PP-VAE Re-encode${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);
      try {
        const wavBuf = fs.readFileSync(processedPath);
        const blend = params.ppVaeBlend ?? 0;
        const processed = await aceClient.submitPpVaeReencode(wavBuf, blend, 'f32');
        fs.writeFileSync(processedPath, processed);
        anyStageRan = true;
        log('INFO', `[PP-VAE] Re-encoded ${audioFilename}`);
      } catch (ppErr: any) {
        log('WARNING', `[PP-VAE] Failed (non-fatal): ${ppErr.message}`);
      }
      timing.push({ name: 'PP-VAE Re-encode', ms: Math.round(performance.now() - ppVaeStart) });
    }

    if (spectralLifterOn) {
      const slStart = performance.now();
      setStage(`Spectral Lifter${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);
      try {
        const wavBuf = fs.readFileSync(processedPath);
        const slParams = {
          denoise_strength: params.slDenoiseStrength ?? 0.3,
          noise_floor: params.slNoiseFloor ?? 0.1,
          hf_mix: params.slHfMix ?? 0.0,
          transient_boost: params.slTransientBoost ?? 0.0,
          shimmer_reduction: params.slShimmerReduction ?? 6.0,
          outFmt: 'f32' as const,
        };
        const processed = await aceClient.submitSpectralLifter(wavBuf, slParams);
        fs.writeFileSync(processedPath, processed);
        anyStageRan = true;
        log('INFO', `[Spectral Lifter] Applied to ${audioFilename}`);
      } catch (slErr: any) {
        log('WARNING', `[Spectral Lifter] Failed (non-fatal): ${slErr.message}`);
      }
      timing.push({ name: 'Spectral Lifter', ms: Math.round(performance.now() - slStart) });
    }

    // ── Vocal Naturalizer (between Spectral Lifter and VST Chain) ──
    const natOn = ppMasterOn && !!params.vocalNaturalizerEnabled && !params.instrumental;
    if (natOn) {
      const natStart = performance.now();
      try {
        const natParams: NaturalizerParams = {
          amount: params.naturalizeAmount ?? 0.5,
          vibratoRate: params.natVibratoRate ?? 4.5,
          vibratoDepth: params.natVibratoDepth ?? 1.0,
          formantStrength: params.natFormantStrength ?? 1.0,
          metallicReduction: params.natMetallicReduction ?? 1.0,
          quantizationMask: params.natQuantizationMask ?? 0.0,
          transitionSmooth: params.natTransitionSmooth ?? 1.0,
        };
        const applied = await runVocalNaturalizer(
          processedPath, natParams, log, setStage, i, audioUrls.length
        );
        if (applied) {
          anyStageRan = true;
          log('INFO', `[Vocal Naturalizer] Applied to ${processedFilename}`);
        }
      } catch (natErr: any) {
        log('WARNING', `[Vocal Naturalizer] Failed (non-fatal): ${natErr.message}`);
      }
      timing.push({ name: 'Vocal Naturalizer', ms: Math.round(performance.now() - natStart) });
    }

    // ── Pre-VST Gain Offset ──
    //
    // This stage used to multiply 16-bit samples and hard-clamp the result to
    // int16 range. Any positive offset that pushed past full scale was
    // destructively squared off here, in 16 bits, before the VST chain — so a
    // limiter or clipper in that chain received already-clipped audio and
    // could not undo it. That is the whole "mastered sounds more clipped than
    // the raw" complaint.
    //
    // Overflow is now decided by chain position, not by this stage. If
    // anything audio-modifying runs afterwards, peaks pass through untouched
    // in float and that stage owns the ceiling — which is the correct and only
    // correct behaviour when the downstream stage is the user's own mastering
    // chain in Ozone. Only when nothing follows does this stage limit.
    const gainDb = params.gainOffsetDb ?? 0;
    if (ppMasterOn && gainDb !== 0) {
      const gainStart = performance.now();
      setStage(`Gain offset ${gainDb > 0 ? '+' : ''}${gainDb} dB${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);
      try {
        // Everything downstream of this point that touches audio.
        const downstream: string[] = [];
        if (!albumMaster && vstChainActive()) downstream.push('VST chain');
        if (masteringOn && masteringRef) downstream.push('mastering');
        if (lufsWillRun) downstream.push('LUFS');

        const mode: OverflowMode = downstream.length > 0 ? 'passthrough' : 'limit';

        const res = applyGainToFile(processedPath, gainDb, mode, {
          // f32 when handing on, so above-full-scale peaks actually survive
          // the file. vst-host reads f32 (engine/src/wav.h) and already writes
          // it, so this format is nothing new to the chain. When this stage is
          // last, keep the source format — omitting outFormat does that.
          ...(mode === 'passthrough' ? { outFormat: 'f32' as const } : {}),
          limit: { ceilingDb: GAIN_OFFSET_CEILING_DB },
        });

        anyStageRan = true;
        log('INFO', `[Gain] ${gainDb > 0 ? '+' : ''}${gainDb} dB to ${processedFilename} `
          + `| peak ${res.before.samplePeakDb.toFixed(1)} → ${res.after.samplePeakDb.toFixed(1)} dBFS, `
          + `true peak ${res.after.truePeakDb.toFixed(1)} dBTP`);
        if (mode === 'passthrough') {
          log('DEBUG', `[Gain] Peaks passed through in f32 — ${downstream.join(' + ')} `
            + `${downstream.length > 1 ? 'run' : 'runs'} after this and own${downstream.length > 1 ? '' : 's'} the ceiling`);
          if (res.after.samplePeakDb > 0) {
            log('INFO', `[Gain] Output is ${res.after.samplePeakDb.toFixed(1)} dB over full scale. `
              + `This is intentional: ${downstream[0]} receives the headroom instead of a clipped file.`);
          }
        } else if (res.limit?.engaged) {
          log('INFO', `[Gain] Nothing downstream — limited to ${GAIN_OFFSET_CEILING_DB} dBFS `
            + `(${res.limit.maxReductionDb.toFixed(1)} dB reduction)`);
        }
        if (res.before.longestClipRun >= FLAT_TOP_RUN) {
          log('WARNING', `[Gain] Input arrived flat-topped: ${res.before.clippedSamples} samples `
            + `pinned at the peak, longest run ${res.before.longestClipRun}. Something upstream `
            + `hard-clipped it.`);
        }
      } catch (gainErr: any) {
        log('WARNING', `[Gain] Offset failed (non-fatal): ${gainErr.message}`);
      }
      const gainMs = Math.round(performance.now() - gainStart);
      if (gainMs > 10) timing.push({ name: 'Gain Offset', ms: gainMs });
    }

    if (ppMasterOn && !albumMaster) {
      const vstStart = performance.now();
      setStage(`Applying VST chain${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);
      try {
        const applied = await applyVstChain(processedPath);
        if (applied) {
          anyStageRan = true;
          log('INFO', `[VST] Chain applied to ${processedFilename}`);
        }
      } catch (vstErr: any) {
        log('WARNING', `[VST] Chain failed (non-fatal): ${vstErr.message}`);
      }
      const vstMs = Math.round(performance.now() - vstStart);
      if (vstMs > 50) timing.push({ name: 'VST Chain', ms: vstMs });
    }

    if (masteringOn && masteringRef) {
      const masterStart = performance.now();
      setStage(`Mastering${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);
      try {
        const refPath = masteringRef.startsWith('/references/')
          ? path.join(config.data.dir, 'references', masteringRef.replace('/references/', ''))
          : path.isAbsolute(masteringRef)
            ? masteringRef
            : path.join(config.data.dir, 'references', masteringRef);
        const tempMastered = processedPath + '.mastered.wav';
        await runMastering(processedPath, refPath, tempMastered);
        fs.renameSync(tempMastered, processedPath);
        anyStageRan = true;
        log('INFO', `[Mastering] Applied to ${processedFilename}`);
      } catch (masterErr: any) {
        log('WARNING', `[Mastering] Failed (non-fatal): ${masterErr.message}`);
      }
      timing.push({ name: 'Mastering', ms: Math.round(performance.now() - masterStart) });
    }

    // ── Final Normalizer (last audio-modifying stage) ──
    if (lufsWillRun && params.lufsTarget !== undefined) {
      const lufsStart = performance.now();
      setStage(`Final normalizer${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);
      try {
        const { normalizeLufs, formatLufsLog } = await import('./lufsNormalize.js');
        const ceilingDb = clampCeilingDb(params.lufsCeilingDb);
        const result = normalizeLufs(processedPath, params.lufsTarget, ceilingDb);
        anyStageRan = true;
        log('INFO', formatLufsLog(result, processedFilename));
      } catch (lufsErr: any) {
        log('WARNING', `[LUFS] Normalization failed (non-fatal): ${lufsErr.message}`);
      }
      timing.push({ name: 'LUFS Normalize', ms: Math.round(performance.now() - lufsStart) });
    }

    // ── Final peak guard ──
    //
    // Earlier stages are allowed to hand on peaks above full scale when
    // something downstream owns the ceiling. If that stage then did not run —
    // a missing vst-host, a plugin that errored, mastering.exe failing, all of
    // which are non-fatal and only logged — nothing limited and the
    // deliverable would clip on playback.
    //
    // This does nothing on a healthy chain. A VST chain or mastering pass that
    // ran properly leaves the file at or below full scale, and the guard
    // measures, finds nothing, and moves on.
    if (anyStageRan) {
      try {
        const wav = readWav(processedPath);
        const m = measureLevels(wav, { skipTruePeak: true });
        if (m.samplePeak > 1.0) {
          const res = limitPeaks(wav, { ceilingDb: FINAL_CEILING_DB });
          writeWav(processedPath, wav, wav.sourceFormat);
          log('WARNING', `[Peak guard] ${processedFilename} was ${m.samplePeakDb.toFixed(1)} dB `
            + `over full scale with nothing left to limit it — a downstream stage must have `
            + `failed. Limited to ${FINAL_CEILING_DB} dBFS (${res.maxReductionDb.toFixed(1)} dB reduction).`);
        }
      } catch (guardErr: any) {
        log('WARNING', `[Peak guard] Check failed (non-fatal): ${guardErr.message}`);
      }
    }

    // ── Quality Evaluation: Mastered (after all PP stages) ──
    // Ensure pre-QE (if deferred) has completed before we proceed
    if (qePrePromise) await qePrePromise;
    if (qeOn && (qeTarget === 'mastered' || qeTarget === 'both') && anyStageRan) {
      const qePostStart = performance.now();
      try {
        setStage(`Quality check (mastered)${totalTracks > 1 ? ` (${i+1}/${totalTracks})` : ''}...`);
        const result = evaluateAudioQuality(processedPath);
        trackQuality.mastered = result;
        log('INFO', formatQualityLog(result, `Mastered ${processedFilename}`));
      } catch (qeErr: any) {
        log('WARNING', `[Quality] Mastered eval failed (non-fatal): ${qeErr.message}`);
      }
      const qePostMs = Math.round(performance.now() - qePostStart);
      if (qePostMs > 50) timing.push({ name: 'Quality Eval (post)', ms: qePostMs });
    }

    qualityScores.push(trackQuality);

    if (anyStageRan) {
      masteredUrls.push(`/audio/${processedFilename}`);
    } else {
      try { fs.unlinkSync(processedPath); } catch {}
      masteredUrls.push('');
    }
  }

  return { masteredUrls, qualityScores, timing, ...(warnings.length ? { warnings } : {}), ...(errors.length ? { errors } : {}) };
}

// ── WAV mix helpers (StableStep recombine) ─────────────────────────
// These used to carry their own WAV parser and a 16-bit encoder. Both now come
// from audioLevel.ts, so the recombine keeps full float precision and stops
// re-quantising the mix on its way to the next stage.

/** Rescale `wav` so its RMS matches `reference`'s, capped so the result never
 *  exceeds the reference peak. Used to undo the -1 dBFS peak normalisation that
 *  supersep_recombine applies, which would otherwise change the vocal level
 *  relative to the instrumental. Sample rates may differ.
 *
 *  Sample rates may differ; RMS does not care. */
function matchRms(wav: Buffer, reference: Buffer): Buffer {
  const w = parseWav(wav);
  const r = parseWav(reference);

  const rmsOf = (chans: Float32Array[]) => {
    let acc = 0, n = 0;
    for (const ch of chans) {
      for (let i = 0; i < ch.length; i++) { acc += ch[i] * ch[i]; n++; }
    }
    return n ? Math.sqrt(acc / n) : 0;
  };
  const peakOf = (chans: Float32Array[]) => {
    let p = 0;
    for (const ch of chans) {
      for (let i = 0; i < ch.length; i++) p = Math.max(p, Math.abs(ch[i]));
    }
    return p;
  };

  const wRms = rmsOf(w.channels);
  const rRms = rmsOf(r.channels);
  if (wRms < 1e-8 || rRms < 1e-8) return wav;

  // The gain is applied as measured. This used to be capped so the result
  // could not exceed the reference peak, which could only ever REDUCE it —
  // a vocal that came back quiet stayed quiet, and there was no path back up.
  // That cap existed to avoid clipping a 16-bit file; the chain is float now
  // and the ceiling belongs to the last stage, so it is gone.
  const gain = rRms / wRms;

  for (const ch of w.channels) {
    for (let i = 0; i < ch.length; i++) ch[i] *= gain;
  }
  return encodeWav(w, 'f32');
}

/** Sum two WAV buffers sample-wise (missing tail treated as silence). Both
 *  inputs must share sample rate and channel count. Returns f32.
 *
 *  There is deliberately no peak guard. The old one scaled the WHOLE mix down
 *  whenever the sum passed 0.999, so a hot bed cost the vocal absolute level
 *  rather than being tamed itself. In float the sum can stay hot and the last
 *  stage that can limit owns the ceiling — the Gain Offset stage, the VST
 *  chain, or the final peak guard. */
function mixWavBuffers(a: Buffer, b: Buffer): Buffer {
  const wa = parseWav(a);
  const wb = parseWav(b);
  if (wa.sampleRate !== wb.sampleRate) {
    throw new Error(`Sample rate mismatch (${wa.sampleRate} vs ${wb.sampleRate})`);
  }
  if (wa.numChannels !== wb.numChannels) {
    throw new Error(`Channel count mismatch (${wa.numChannels} vs ${wb.numChannels})`);
  }

  const frames = Math.max(wa.channels[0]?.length ?? 0, wb.channels[0]?.length ?? 0);
  const mixed: Float32Array[] = [];
  for (let c = 0; c < wa.numChannels; c++) {
    const out = new Float32Array(frames);
    const ca = wa.channels[c], cb = wb.channels[c];
    for (let i = 0; i < frames; i++) {
      out[i] = (i < ca.length ? ca[i] : 0) + (i < cb.length ? cb[i] : 0);
    }
    mixed.push(out);
  }

  return encodeWav(
    { channels: mixed, sampleRate: wa.sampleRate, numChannels: wa.numChannels, sourceFormat: 'f32' },
    'f32',
  );
}
