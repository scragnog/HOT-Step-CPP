// backends/minimax/generate.ts — the MiniMax-Music3 generation path
//
// Runs a dequeued generation job against the /mm3/* engine family. Called from
// routes/generate.ts's runGeneration() when the active backend is
// 'minimax-m3'; everything MM3-specific lives here so that diff stays four
// lines (plan §2: shared code must not grow backend branches).
//
// WHAT IS SHARED WITH THE ACE PATH (deliberately, not by accident):
//   • the serial job queue + retry wrapper (routes/generate.ts:enqueueGeneration)
//   • the in-memory job map, /status/:id, /cancel/:id and the SSE progress shape
//   • pollUntilDone's watchdog (injected — MM3 jobs ride the SAME /job endpoints)
//   • the audio dir + /audio/<uuid>.wav URL convention, and the songs INSERT
//   • cover art (a text→image service with no engine coupling)
//
// WHAT IS NOT REUSED (and why — see the post-processing note further down):
//   • the LM phase, LM cache, LM-echo rebuild — MM3's planner is internal to
//     the engine pipeline; there is no two-request seam to cache or rebuild.
//   • translateParams / AceRequest — MM3's wire contract is 8 fields.
//   • adapters, latents, source audio, task modes, streaming, no-adapter render.
//   • the post-processing chain (see AUDIT below).
//
// POST-PROCESSING AUDIT (v1 decision: SKIP the whole chain, store the raw WAV).
// MM3 renders 44.1 kHz stereo; the shared chain is 48 kHz-minded and
// ACE-model-coupled at several stages:
//   • StableStep / SA3 refine — hardcodes `outSr: 48000`
//     (services/generation/postProcessing.ts:386) and needs ACE's SA3 GGUFs.
//   • PP-VAE re-encode — round-trips audio through the ACE VAE (wrong model,
//     wrong rate).
//   • Spectral Lifter / SuperSep / mastering-with-reference — engine endpoints
//     built and tuned for the ACE 48 kHz output.
// A resample or per-stage rate audit is real work with audible consequences,
// so v1 does none of it: correctness over polish. The unprocessed WAV is what
// the model produced, which is also the honest baseline for judging the port.
// Auto-trim is skipped for the same reason it doesn't apply: MM3's duration is
// exact frames, there is no ACE-style duration buffer to trim back off.
// Whisper transcription and LRC are skipped for v1 (no engine-side alignment,
// and the stem-mode path is entangled with the PP chain above).

import fs from 'fs';
import path from 'path';
import { performance } from 'perf_hooks';
import { v4 as uuidv4 } from 'uuid';

import { config, PORTABLE_MODE, PROJECT_ROOT } from '../../../config.js';
import { captionTitle, libraryAudioFilename } from '../../library/audioFilename.js';
import { getDb } from '../../../db/database.js';
import { aceClient } from '../../aceClient.js';
import { wavDurationSec } from '../../audioCrop.js';
import { storeRenders } from '../../audio/songFormat.js';
import { engineFormatPath } from '../../audioConvert.js';
import { resolveSourceAudioPath } from '../../generation/sourceAudio.js';
import { MM3_PLANK_EXT, mm3PlankDir, readMm3Plank, resolveMm3PlankPath } from './plank.js';
import { applyMm3ForcePattern, parseMm3ForcePattern, trimMm3Codes } from './coverPattern.js';
import {
  MM3_HIDDENS_EXT, ensureMm3HiddensDir, resolveMm3HiddensPath, sanitiseMm3HiddensName,
} from './hiddens.js';
import { MM3_LM_ADAPTER_DEFAULT_SCALES, resolveMm3LmAdapterPath } from './lmAdapter.js';
import { applyMm3Trigger, readMm3AdapterTrigger } from './trigger.js';
import { classifyHeader } from '../../training/lyricTags.js';
import { runPostProcessingChain, scoreRawTracks } from '../../generation/postProcessing.js';
import type { PostProcessParams } from '../../generation/postProcessing.js';
import {
  startGenerationLog, logGeneration, logGenerationParams,
  finishGenerationLog, failGenerationLog,
} from '../../logger.js';
import {
  mm3Synth, mm3JobDetail, mm3TokenizeCheck, mm3Unload, mm3Props,
  type Mm3SynthRequest, type Mm3JobDetail,
} from './client.js';
import type { GenerationJob, StageTiming } from '../../generation/jobTypes.js';
import type { GenerationAttempt } from '../types.js';

/** Injected so this module never imports back into routes/generate.ts at
 *  runtime (type-only import above is erased). pollUntilDone owns the stall
 *  watchdog, the wall-clock timeout and cancel checks — MM3 jobs use the same
 *  engine /job endpoints, so it applies unchanged. */
export interface MinimaxGenerationDeps {
  attempt: GenerationAttempt;
  signal: AbortSignal;
  pollUntilDone(
    aceJobId: string, job: GenerationJob, signal: AbortSignal, timeoutMinutes?: number,
  ): Promise<void>;
}

/** MM3's own duration ceiling (mirrors the capability manifest). */
const MM3_MAX_DURATION_SEC = 300;

// ── Natural endings ──────────────────────────────────────────────────────────
//
// An MM3 plan either reaches EOS or runs into the frame cap, and the second one
// is audible: the track simply stops. The planner is also the cheap half of an
// ensemble (the 8B LM weight read is shared across the batch), so asking for
// three candidates and rendering only the ones that ended costs far less than
// the odds of a truncated song do.
//
// 3 candidates because that is where the shared-weight-read amortisation still
// pays and the flow stage (which is NOT shared) stays affordable; 4 rounds
// because each round is one more batched AR pass and a prompt that cannot end
// in twelve attempts is a prompt problem, not a luck problem.
const MM3_ENDING_TAKES  = 3;
const MM3_ENDING_ROUNDS = 4;

// ── Minimum length (mm3MinLength) ────────────────────────────────────────────
//
// A plan that reaches EOS after two seconds has ended, correctly, on a song the
// planner decided was over — and never sang the lyrics. Downstream that is
// indistinguishable from success, so it is saved and queued as a track.
//
// The floor is the shortest length in which the supplied lyrics COULD have been
// sung, which is the only claim that is safe to make automatically. Measured
// per-artist vocal pacing across this project's catalogue runs 0.51-3.29
// words/sec, so 4.0 sits clear of the fastest real delivery: anything under the
// resulting floor did not sing the words, it is not merely a fast performance.
const MM3_MAX_WORDS_PER_SEC = 4.0;
/** Frames per second of the MM3 planner — 1 semantic frame = 40 ms. */
const MM3_FPS = 25;
/** The engine's hard frame ceiling (MM3_MAX_AUDIO_FRAMES in mm3-request.h):
 *  360s. Duration is a CAP, not a target — the planner must reach EOS before
 *  it, so no adapter whose songs run past 6 minutes can ever end naturally. */
const MM3_MAX_FRAMES = 9000;
/** Floor for a render with no lyrics to measure. A sub-15s "song" is broken
 *  whatever the prompt said, and an instrumental still has no other yardstick. */
const MM3_MIN_FLOOR_SEC = 15;
/** The floor may never eat more than this share of the ceiling, or a long
 *  lyric sheet could demand a length the model cannot reach and fail every
 *  round on arithmetic rather than on quality. */
const MM3_MIN_CEILING_SHARE = 0.5;

/** Words that get sung: section markers ([Verse], [Chorus]) are not. */
function mm3SungWords(lyrics: string): number {
  return (lyrics || '')
    .replace(/\[[^\]]*\]/g, ' ')
    .split(/\s+/)
    .filter(w => /[\p{L}\p{N}]/u.test(w))
    .length;
}

/**
 * "[Chorus - High Energy]" -> "[Chorus]". MM3 sings a descriptor inside a
 * section tag as a lyric line ("High Energy!"), so it steers nothing. Only a
 * tag whose head (before " - ", ":", "(", "," or "|") is a section is cut, and
 * the head is kept verbatim ("[Verse 1: soft]" -> "[Verse 1]"). The descriptor
 * still reaches the music through the caption: Lyric Studio's Arrangement
 * timeline is built from the full tags (lireek/prompts.ts extractSectionTags).
 */
export function mm3StripTagDescriptors(lyrics: string): { lyrics: string; stripped: string[] } {
  const stripped: string[] = [];
  const out = lyrics.replace(/\[([^\]\n]+)\]/g, (tag, body: string) => {
    const head = body.split(/\s+[-–—]\s+|\s*[:(,|]/)[0].trim();
    if (head === body.trim() || !head || !classifyHeader(head)) return tag;
    stripped.push(tag);
    return `[${head}]`;
  });
  return { lyrics: out, stripped };
}

/** Shortest plausible length for these lyrics, in seconds. */
function mm3MinDurationSec(lyrics: string): number {
  const words = mm3SungWords(lyrics);
  const sung = words > 0 ? words / MM3_MAX_WORDS_PER_SEC : 0;
  return Math.min(
    Math.max(MM3_MIN_FLOOR_SEC, Math.ceil(sung)),
    Math.floor(MM3_MAX_DURATION_SEC * MM3_MIN_CEILING_SHARE),
  );
}
/** Engine ceiling on `takes` (ggml amortises a quantised weight read across at
 *  most 8 mat-vec columns, and a CFG pair costs two). */
const MM3_MAX_TAKES = 8;

// ── Low-step schedule compensation ───────────────────────────────────────────
//
// MM3's native schedule is UNIFORM with shift=1 (engine mm3-dit-graph.h:744),
// faithfully reproducing upstream — and upstream's checkpoint declares
// `mm3.flow.steps = 30`. There is no low-step-count compensation anywhere in
// the reference, so dropping `steps` alone degrades in a specific, measurable
// way rather than gracefully.
//
// Why it degrades: the vocoder decodes latent channels 0..63 as LEFT and
// 64..127 as RIGHT in two INDEPENDENT passes (mm3-vocoder-graph.h:596), and the
// initial noise is i.i.d. across all 128 channels (mm3-pipeline.h:462). So the
// two halves start completely uncorrelated and every bit of stereo coherence
// has to be manufactured by the DiT along the trajectory. Coarse Euler steps
// leave that work unfinished. Measured on a matched 10-vs-30-step pair:
//
//   L/R correlation   -0.07  vs  +0.77      (anti-phase mids, 160 Hz - 2.6 kHz)
//   side/mid ratio    +0.5 dB vs -9.5 dB
//   mid spectrum      -8 dB @ 60 Hz, tapering to 0 dB above 2 kHz
//
// i.e. thin and phasey ("tinny"), NOT dull — the HF is already at the correct
// absolute level. That is the tell that the LATE trajectory is converged and
// only the EARLY (high-noise) part is starved, which is exactly what a shifted
// schedule buys back.
//
// The law: the shift warp t' = shift*t/(1+(shift-1)*t) turns the uniform grid
// u = i/steps into sigma(u) = u / (shift - (shift-1)*u), whose FIRST step is
// 1/(shift*(steps-1)+1). Setting that equal to the 30-step native first step of
// 1/30 and solving gives shift = 29/(steps-1) — which returns exactly 1.0 at
// 30 steps, so the curve is continuous at the boundary and this can never
// perturb a default render.
//
// VALIDATED BY EAR at 10 steps (shift 3.2). 8..29 is interpolation on a curve
// anchored at both ends. Below 8 it is EXTRAPOLATION: the first-step match is
// bought with an ever-larger final leap to clean (0.54 at 6 steps, 0.86 at 2),
// and there is a point where that must break down. If a very-low-step render
// comes out muddy/smeared rather than thin, the shift is too high for that
// budget — that is the signature to tune against.
const MM3_REFERENCE_STEPS = 30;
const MM3_MIN_STEPS = 2;
const MM3_MAX_STEPS = 60;
/** App defaults for an untouched control (ear-tested 2026-11-06, no audible
 *  loss against 30 steps / hop 100 / BF16). Exported so index.ts declares the
 *  same numbers in the manifest. */
export const MM3_DEFAULT_STEPS = 20;
export const MM3_DEFAULT_FLOW_HOP = 150;
const MM3_FLOW_SHIFT_MAX = 20;  // engine-side ceiling, mm3-request.h:986

/** Schedule shift that gives `steps` the same high-noise resolution as 30 steps. */
export function mm3LowStepShift(steps: number): number {
  if (!Number.isFinite(steps) || steps <= 1) return MM3_FLOW_SHIFT_MAX;
  const raw = (MM3_REFERENCE_STEPS - 1) / (steps - 1);
  return Math.min(MM3_FLOW_SHIFT_MAX, Math.max(1, Math.round(raw * 100) / 100));
}
/** Progress ticker interval — /mm3/job never takes the engine's MM3 mutex. */
const DETAIL_POLL_MS = 1_500;

// ── Structured Caption repair ────────────────────────────────────────────────

/**
 * The three heading lines of an MM3 Structured Caption, each paired with the
 * first labelled field that belongs under it.
 *
 * All 1,000 of MiniMax's reference captions carry all three headings as bare
 * lines, and Lyric Studio writes them (every one of the 506 captions in the DB
 * starts "Global Metadata"). A caption can still reach here with one missing —
 * measured 2026-08-21: three MM3 renders went out byte-identical to their
 * stored caption MINUS its first line, so the model saw an unlabelled Global
 * Metadata block sitting above two labelled ones. Nothing in this repo strips
 * it, which leaves the caption box itself — a paste that began on line 2 looks
 * exactly like this — so the fix belongs on the way OUT, where every path is
 * covered regardless of how the text got into the box.
 */
const MM3_HEADINGS: ReadonlyArray<{ heading: string; firstLabel: RegExp }> = [
  { heading: 'Global Metadata', firstLabel: /^Basic Attributes\s*:/i },
  { heading: 'Vocal Details', firstLabel: /^Vocal Gender & Timbre\s*:/i },
  { heading: 'Arrangement', firstLabel: /^Instrument Lifecycle Description/i },
];

/**
 * Re-insert any heading line missing from an otherwise well-formed Structured
 * Caption. Returns the caption unchanged, and reports nothing, when the text is
 * not a Structured Caption at all — a bare "Energetic synthwave, 120 BPM" is a
 * legal MM3 caption (it is what the reference pipeline's own fixture sends) and
 * must never grow headings it did not ask for.
 */
export function repairMm3CaptionHeadings(caption: string): { caption: string; restored: string[] } {
  const lines = caption.split('\n');
  // Anchor on the labels, not the headings: a caption with no labels at all is
  // a plain description and is left alone.
  if (!MM3_HEADINGS.some(h => lines.some(l => h.firstLabel.test(l)))) {
    return { caption, restored: [] };
  }

  const restored: string[] = [];
  // Back to front, so an insertion never shifts an index still to be used.
  for (let i = MM3_HEADINGS.length - 1; i >= 0; i--) {
    const { heading, firstLabel } = MM3_HEADINGS[i];
    if (lines.some(l => l.trim().toLowerCase() === heading.toLowerCase())) continue;
    const at = lines.findIndex(l => firstLabel.test(l));
    if (at < 0) continue;   // that whole section is absent — not ours to invent
    lines.splice(at, 0, heading);
    restored.unshift(heading);
  }

  return { caption: restored.length ? lines.join('\n') : caption, restored };
}

/** Labels whose VALUES describe the sound rather than the performance or the
 *  timeline. SA3 gets 256 tokens and refines an instrumental — the Arrangement
 *  and Vocal Details sections are neither affordable nor relevant. */
const MM3_STYLE_LABELS: ReadonlyArray<RegExp> = [
  /^Basic Attributes\s*:\s*/i,
  /^Sonics & Production Profile\s*:\s*/i,
];

/** Roughly 150 tokens of style text, leaving SA3's 256-token window room for
 *  the "Instrumental only… Length: N seconds" suffix buildStableStepPrompt
 *  appends — the tokenizer truncates from the END, so an overlong style would
 *  eat the duration hint. */
const SA3_STYLE_MAX_CHARS = 600;

/**
 * MM3 Structured Caption → a StableStep/SA3 style prompt.
 *
 * The two backends disagree about what a "caption" is: ACE's is already a
 * comma-separated style line, so it goes to SA3 verbatim, while MM3's is a
 * three-section document whose bulk (Arrangement, Vocal Details) is useless to
 * an instrumental refiner and would blow the 256-token window on its own. So
 * pull the style-bearing lines out of Global Metadata and send only those.
 *
 * A plain non-structured caption ("energetic synthwave, 120 BPM" — legal MM3
 * input) is passed straight through.
 */
export function mm3CaptionToSa3Style(caption: string): string {
  const lines = (caption || '').split(/\r?\n/).map(l => l.trim()).filter(Boolean);
  const picked = lines
    .map(l => {
      const re = MM3_STYLE_LABELS.find(r => r.test(l));
      return re ? l.replace(re, '').trim() : null;
    })
    .filter((v): v is string => !!v && v.length > 0);

  let text = picked.length > 0 ? picked.join(' ') : (caption || '').trim();
  if (text.length > SA3_STYLE_MAX_CHARS) {
    // Cut on a comma or sentence boundary so the tail is not a half word.
    const head = text.slice(0, SA3_STYLE_MAX_CHARS);
    const cut = Math.max(head.lastIndexOf('. '), head.lastIndexOf(', '));
    text = (cut > SA3_STYLE_MAX_CHARS / 2 ? head.slice(0, cut) : head).trim();
  }
  return text;
}

// ── Param mapping ────────────────────────────────────────────────────────────

export interface MinimaxParamMapping {
  req: Mm3SynthRequest;
  /** Non-fatal notes (clamps, ignored knobs) surfaced to the generation log. */
  notes: string[];
  /** `req.duration` carries the CEILING and the planner LM decides where the
   *  song ends. Everything downstream that would otherwise report the requested
   *  length as the render's length has to know the difference — the ceiling is
   *  not a prediction.
   *
   *  Always true since MM3 stopped honouring a requested length at all; kept as
   *  a field so every "is this number a prediction?" site still reads as the
   *  question it is answering. */
  autoDuration: boolean;
}

/**
 * UI params → /mm3/synth request.
 *
 * The caption field list is IDENTICAL to translateParams.ts:49 on purpose: the
 * UI has one "what to generate" text field and both backends must read the
 * same one, or switching backends would silently change which box matters.
 * Everything ACE-specific (adapters, LM knobs, task modes, latents,
 * bpm/keyscale/timesignature, negative prompt) is ignored — MM3 has no wire
 * slot for any of it.
 *
 * The solver/scheduler/guidance picks are the exception, and only since the
 * sampler-plugin bridge landed: the SAME Lua plugins now drive both DiTs, so
 * those three fields DO travel — but only on explicit opt-in. See
 * mapMinimaxSamplerPlugins below for why that gate exists.
 */
/** FP8 activation calibration for the TensorRT FP8 MLP engine, shipped with the
 *  app (release.yml copies server/src/data to server/data). Sent as
 *  dit_fp8_calib with dit_precision 'fp8'; see mm3-dit-trt.h. */
export const MM3_FP8_CALIB_PATH = path.join(
  PROJECT_ROOT, 'server', PORTABLE_MODE ? 'data' : path.join('src', 'data'), 'mm3-dit-trt.fp8.json');

export function mapMinimaxParams(params: any): MinimaxParamMapping {
  const notes: string[] = [];
  // Unset means "TensorRT when this machine can, else GGML": resolved in
  // runMinimaxGeneration against live /mm3/props, because availability is
  // engine state (DLLs, downloaded graph, CUDA), not a UI preference.
  const requestedDitBackend = params.mm3DitBackend ?? 'auto';
  if (requestedDitBackend !== 'ggml' && requestedDitBackend !== 'tensorrt' && requestedDitBackend !== 'auto') {
    throw new Error(`Invalid MM3 renderer: ${String(requestedDitBackend)}`);
  }
  // TensorRT precision: 'fp8' (default since 2026-11-06, ear-tested) or 'bf16'
  // (omitted from the wire). The engine ignores it on the GGML renderer.
  const ditPrecision = params.mm3DitPrecision ?? 'fp8';
  if (ditPrecision !== 'bf16' && ditPrecision !== 'fp8') {
    throw new Error(`Invalid MM3 DiT precision: ${String(ditPrecision)}`);
  }

  // Resolved up here rather than where the request's adapter fields are built,
  // because the trigger has to go into the caption and the caption is finished
  // first. `null` covers both "no adapter selected" and "the reference escaped
  // the adapter directory"; the fuller not-found handling stays below, where
  // the wire fields are assembled.
  const lmAdapterPath = params.mm3LmAdapter
    ? resolveMm3LmAdapterPath(String(params.mm3LmAdapter))
    : null;

  const rawCaption: string = params.prompt || params.songDescription || params.caption || params.style || '';
  const repaired = repairMm3CaptionHeadings(rawCaption);
  let caption = repaired.caption;
  if (repaired.restored.length) {
    notes.push(
      `Structured Caption was missing its ${repaired.restored.map(h => `"${h}"`).join(' and ')} `
      + `heading line — restored before sending. All 1,000 of MiniMax's reference captions carry all three.`,
    );
  }

  // ── Trigger word ───────────────────────────────────────────────────────────
  //
  // An MM3 LM adapter binds its identity to the trigger it was trained with, so
  // a caption without it renders most of the base model and a little of the
  // adapter. We know the trigger (the sidecar records it) and we know the exact
  // shape the trainer used (`<trigger>, ` at the front of the first line), so
  // making the user retype it every render was a chore with no decision in it.
  //
  // AFTER heading repair, deliberately: repairMm3CaptionHeadings looks for a
  // line that starts with `Global Metadata`, and the trigger lands on the front
  // of that line. Trigger first and the repair would not recognise the heading,
  // then insert a second one.
  //
  // applyMm3Trigger is idempotent, so a caption that already carries the
  // trigger (typed by hand, or written by Lyric Studio) is left alone.
  const triggerAuto = params.mm3LmAdapterTrigger !== false;
  if (lmAdapterPath && triggerAuto) {
    const tg = readMm3AdapterTrigger(lmAdapterPath);
    if (tg.trigger && !tg.prepend) {
      notes.push(
        `LM adapter trigger "${tg.trigger}" NOT added: its sidecar says the trigger was never `
        + `injected into the training captions (triggerPrepend: false), so the model has never seen it. `
        + `Adding it would be an unseen token sequence.`,
      );
    } else if (tg.trigger) {
      const tagged = applyMm3Trigger(caption, tg.trigger);
      if (tagged !== caption) {
        caption = tagged;
        notes.push(`LM adapter trigger "${tg.trigger}" added to the front of the caption.`);
      }
    }
  }

  // Instrumental: MM3's contract is blank lyrics → the engine substitutes its
  // own instrumental token. Do NOT send ACE's '[Instrumental]' sentinel; that
  // would be tokenized as literal lyric text.
  const tagged = mm3StripTagDescriptors(params.instrumental ? '' : String(params.lyrics || ''));
  const lyrics = tagged.lyrics;
  if (tagged.stripped.length) {
    notes.push(`section-tag descriptors removed from the lyrics (MM3 sings them): ${tagged.stripped.join(', ')}`);
  }

  // ── Duration: ALWAYS auto on this backend ──────────────────────────────────
  //
  // The wire's `duration` becomes max_frames = min(round(duration x 25), 9000)
  // in the engine (mm3-request.h) and does nothing else. It is NOT part of the
  // assembled prompt (mm3_assemble_prompt takes caption + lyrics only), so the
  // LM cannot aim for it: it plans until it samples EOS, and the render stops
  // there or at max_frames, whichever comes first (mm3-ar-loop.h).
  //
  // Which makes a requested length a HARD CAP, not a target — and a cap that
  // lands before the LM's own ending truncates the song mid-phrase. That is
  // exactly the failure a natural ending is supposed to prevent, so MM3 no
  // longer honours a length from anywhere: not the Create panel, not Lyric
  // Studio's estimate, not a reproduce/A-B replay of an older row that still
  // carries a number. The ceiling goes over and the stop token ends the song.
  //
  // The UI hides its duration control in MM3 mode (MetadataSection.tsx), but
  // this is the guarantee: every path into this backend arrives here, and a
  // stale persisted value or a direct API caller must not be able to reinstate
  // the cap.
  const requestedDuration = Number(params.duration);
  const duration = MM3_MAX_DURATION_SEC;
  const autoDuration = true;
  notes.push(
    `duration: auto — the planner LM ends the song where it wants (ceiling ${MM3_MAX_DURATION_SEC}s)`
    + (requestedDuration > 0
        ? `. The requested ${Math.round(requestedDuration)}s was IGNORED: on this backend a length is a hard `
          + `frame cap rather than a target, so it can only cut the ending off — MiniMax-Music3 renders are always auto.`
        : '.'),
  );
  // The ACE duration buffer (autoTrimEnabled + durationBuffer) is deliberately
  // NOT added: nothing trims it back off on this path.

  // -1 tells the engine to draw one; it echoes the resolved value back so the
  // take stays reproducible.
  const seed: number = params.randomSeed
    ? -1
    : (typeof params.seed === 'number' && params.seed >= 0 ? params.seed : -1);

  // AR-stage seed. -1 (the default) ties it to `seed`, which is MM3's native
  // behaviour. Setting it explicitly pins the PLAN while the flow noise still
  // follows `seed` — the only way to reroll the noise and still hit the AR
  // cache. Range-checked here so a junk value never reaches the engine.
  // Blank/absent means "tied". Number('') is 0, not NaN, so the blank check
  // has to come first or an untouched text field would silently pin the
  // planner to seed 0.
  const arSeedRaw = String(params.mm3ArSeed ?? '').trim();
  const arSeedNum = arSeedRaw === '' ? NaN : Number(arSeedRaw);
  // Above 2^53 a JS number no longer holds the integer, and the engine reads
  // ar_seed through a double into int64 (1e21 came back as seed 0), so such a
  // value is dropped with a note rather than sent.
  const arSeedOk = Number.isFinite(arSeedNum) && arSeedNum >= 0 && Number.isSafeInteger(Math.round(arSeedNum));
  const arSeed: number = arSeedOk ? Math.round(arSeedNum) : -1;
  if (arSeedRaw !== '' && !arSeedOk) {
    notes.push(`AR seed "${arSeedRaw}" is not a whole number from 0 to ${Number.MAX_SAFE_INTEGER}; the planner follows the seed instead.`);
  }

  // The one combination that cannot work, called out rather than left to look
  // like a dead toggle: a fresh random seed each render means a fresh plan each
  // render, so there is nothing for the cache to match.
  if (params.mm3ReuseAr !== false && seed < 0 && arSeed < 0) {
    notes.push(
      'AR cache is on but the seed is random — every render plans afresh, so it cannot hit. '
      + 'Fix the seed, or set an explicit AR seed to keep the plan while the flow noise rerolls.',
    );
  }

  const requestedBatch = Number(params.batchSize) || 1;
  if (requestedBatch > 1) {
    notes.push(`batchSize ${requestedBatch} requested — MiniMax-Music3 v1 generates 1 track per job (capability manifest: batch.max = 1)`);
  }

  // Hoisted above the sampler-plugin mapping: low-step compensation has to know
  // the step count before it can decide whether to engage.
  const rawSteps = Number(params.mm3Steps);
  const resolvedSteps =
    Number.isFinite(rawSteps) && rawSteps >= MM3_MIN_STEPS && rawSteps <= MM3_MAX_STEPS
      ? Math.round(rawSteps)
      : MM3_DEFAULT_STEPS;

  const samplerPlugins = mapMinimaxSamplerPlugins(params, resolvedSteps, notes);

  // ── Natural endings ────────────────────────────────────────────────────────
  //
  // `!== false`, not `=== true`: the declared default is ON, and the UI sends
  // nothing for a control the user has never touched (see the mm3ReuseAr note
  // below). An absent value therefore has to resolve to the declared default or
  // the toggle would lie about its own state.
  // A plank replay is a single-take path in the engine (mm3-ar-loop.h), and
  // EOS is masked across the forced span, so endings, takes and the length
  // floor all stand down while one is loaded. Read once, here, so the plank
  // block below and these switches agree on whether it loaded.
  const plankCodes = params.mm3PlankPath ? readMm3Plank(String(params.mm3PlankPath)) : null;
  // Audio to audio (engine Route B): the source's DAV latents steer the flow.
  // On when a strength above 0 arrives with a source. Without a plank the
  // engine caps the length to the source, so endings and the length floor
  // stand down here as they do for a plank.
  const a2aStrength = Math.min(1, Number(params.mm3A2aStrength));
  let a2aSource = '';
  if (a2aStrength > 0 && params.sourceAudioUrl) {
    const src = resolveSourceAudioPath(String(params.sourceAudioUrl));
    if (!fs.existsSync(src)) throw new Error(`Source audio file is missing (${path.basename(src)}); re-upload the track.`);
    a2aSource = engineFormatPath(src);
  }
  const a2aHold = Math.min(1, Math.max(0, Number(params.mm3A2aHold) || 0));
  const a2aSeconds = Number(params.mm3A2aSourceSeconds) > 0 ? Number(params.mm3A2aSourceSeconds) : 0;
  if (a2aSource) {
    notes.push(`audio to audio: source sound at strength ${a2aStrength}${a2aHold > 0 ? `, hold ${a2aHold}` : ''}`
      + (a2aSeconds ? `, first ${a2aSeconds} s` : '') + (plankCodes ? '' : ' (length follows the source)'));
  }
  // Source guide (engine lm_guide_file, API only): the LM picks among the
  // encoder's top-K codes per frame. Files live in the plank folder, and the
  // song is as long as the guide, so endings, takes and the length floor stand
  // down as they do for a plank. A plank wins: the engine takes one or the other.
  const guidePath = params.mm3GuidePath && !plankCodes ? resolveMm3PlankPath(String(params.mm3GuidePath)) : null;
  if (params.mm3GuidePath && !guidePath) {
    notes.push(plankCodes ? 'Source guide ignored: a plank is loaded and the engine takes one or the other'
      : `Source guide ignored: ${params.mm3GuidePath} is not inside the plank folder`);
  }
  const requireEnding = !plankCodes && !guidePath && !a2aSource && params.mm3RequireEnding !== false;
  const askedTakes = !plankCodes && !guidePath && Number(params.mm3Takes) > 1
    ? Math.min(MM3_MAX_TAKES, Math.max(1, Math.round(Number(params.mm3Takes))))
    : 1;
  // Variations and natural endings want the same batched AR pass, so they share
  // it rather than fighting: asking for more variations than the ending check
  // needs simply raises the candidate count.
  //
  // The plan dial below 1 doubles the planner's rows. Compact Planner Cache
  // (mm3KvQ8, default on) uses q8_0 for every such render to leave VRAM headroom.
  // One or two requested songs still use at most two candidates, even at q8;
  // more variations can use the 16-row LM budget only while compact is on.
  const planRaw = Number(params.mm3LmAdapterScalePlan);
  const planRows = !!lmAdapterPath && fs.existsSync(lmAdapterPath)
    && Number.isFinite(planRaw) && planRaw >= 0 && planRaw < 1;
  const kvQ8 = planRows && params.mm3KvQ8 !== false;
  const wantTakes = requireEnding ? Math.max(MM3_ENDING_TAKES, askedTakes) : askedTakes;
  const takes = planRows && (askedTakes <= 2 || !kvQ8) ? Math.min(2, wantTakes) : wantTakes;
  if (planRows && wantTakes > takes) {
    notes.push(`LM adapter plan dial below 1: ${takes} takes per planning round`
      + (askedTakes > 2 ? ' (Compact Planner Cache is off)' : ''));
  }
  if (kvQ8) notes.push(`planner KV cache at q8_0 for ${takes} takes with the plan dial's base rows`);
  if (requireEnding) {
    notes.push(
      `natural ending required: ${takes} candidate plans per round, up to ${MM3_ENDING_ROUNDS} rounds. `
      + `Candidates that reach the ${MM3_MAX_DURATION_SEC}s cap without an ending are dropped before the flow `
      + `stage. `
      + (askedTakes === 1
        ? 'The batch stops at the first natural ending and renders that one song. '
        : 'The first round that has an ending wins: the candidates that ended in it are rendered and the rest '
          + 'are dropped, not re-planned. '
          + (lmAdapterPath && fs.existsSync(lmAdapterPath) && params.mm3BaseHandoff !== false
            ? 'With Base Model Ending, a round where none ended rescues its capped candidates in order until '
              + 'the first one ends, and renders that one. '
            : ''))
      + `Turn "Require Natural Ending" off to render whatever the planner produced.`,
    );
  }

  // ── Minimum length ───────────────────────────────────────────────────────
  //
  // Rides the ending machinery: a plan under the floor is dropped and re-planned
  // exactly like one that never ended, because the remedy is the same. Works
  // with endings off too — the engine then accepts any plan that is long enough.
  const minLengthOn = !plankCodes && !guidePath && !a2aSource && params.mm3MinLength !== false;
  const minDurationSec = minLengthOn ? mm3MinDurationSec(lyrics) : 0;
  const minFrames = minDurationSec > 0 ? Math.round(minDurationSec * MM3_FPS) : 0;
  if (minFrames > 0) {
    notes.push(
      `minimum length ${minDurationSec}s (${minFrames} frames): a candidate shorter than this is dropped `
      + `and re-planned, like one that never ends. Derived from the lyrics at ${MM3_MAX_WORDS_PER_SEC} words/sec, `
      + `floor ${MM3_MIN_FLOOR_SEC}s. Turn "Reject Short Renders" off to keep very short renders.`,
    );
  }

  return {
    req: {
      dit_backend: requestedDitBackend,
      ...(ditPrecision === 'fp8' ? { dit_precision: 'fp8' as const, dit_fp8_calib: MM3_FP8_CALIB_PATH } : {}),
      depth_fused: params.mm3DepthFused === undefined ? true : Boolean(params.mm3DepthFused),
      caption,
      lyrics,
      duration: Math.round(duration * 1000) / 1000,
      seed,
      // Surfaced as capability `extensions` (backends/minimax/index.ts) rather
      // than left checkpoint-fixed: the flow stage is the majority of wall time
      // on a full-length render and `steps` is a linear dial on it. Steps
      // always travel (the app default 20 is not the checkpoint's 30); cfg is
      // omitted when unset so the engine keeps the checkpoint's 1.7. An
      // out-of-range value falls back here rather than being sent for the
      // engine to reject mid-job.
      steps: resolvedSteps,
      ...(Number.isFinite(Number(params.mm3CfgFlow)) && Number(params.mm3CfgFlow) >= 1.0 &&
          Number(params.mm3CfgFlow) <= 5.0
            ? { cfg_flow: Number(params.mm3CfgFlow) }
            : {}),
      // CFG guidance-delta cache. Omitted at 1 so the default request is
      // byte-for-byte the request we send today.
      ...(Number.isFinite(Number(params.mm3FlowUncondInterval)) &&
          Number(params.mm3FlowUncondInterval) >= 2 && Number(params.mm3FlowUncondInterval) <= 16
            ? { flow_uncond_interval: Math.round(Number(params.mm3FlowUncondInterval)) }
            : {}),
      // Flow window hop, always sent: the app default (150) is not the
      // checkpoint's 100, and an explicit 100 takes the same reference path.
      // 100..160 is the engine's accepted range; anything else is the default.
      flow_hop_frames: Number.isFinite(Number(params.mm3FlowHop)) &&
          Math.round(Number(params.mm3FlowHop)) >= 100 && Math.round(Number(params.mm3FlowHop)) <= 160
            ? Math.round(Number(params.mm3FlowHop))
            : MM3_DEFAULT_FLOW_HOP,
      // ── LM sampling knobs. Omitted from the wire at their defaults so the
      // engine's reference recipe stays authoritative (and bit-identical). ──
      ...(Number.isFinite(Number(params.mm3LmTemperature)) && Number(params.mm3LmTemperature) !== 1.0
            ? { lm_temperature: Number(params.mm3LmTemperature) } : {}),
      ...(Number.isFinite(Number(params.mm3LmTopK)) && Number(params.mm3LmTopK) > 0
            ? { lm_top_k: Number(params.mm3LmTopK) } : {}),
      ...(Number.isFinite(Number(params.mm3LmTopP)) && Number(params.mm3LmTopP) > 0
            ? { lm_top_p: Number(params.mm3LmTopP) } : {}),
      ...(Number.isFinite(Number(params.mm3LmRepPenalty)) && Number(params.mm3LmRepPenalty) > 1.0
            ? {
                lm_rep_penalty: Number(params.mm3LmRepPenalty),
                lm_rep_mode: typeof params.mm3LmRepMode === 'string' ? params.mm3LmRepMode : 'dry',
                ...(Number.isFinite(Number(params.mm3LmRepWindow)) && Number(params.mm3LmRepWindow) > 0
                      ? { lm_rep_window: Number(params.mm3LmRepWindow) } : {}),
              }
            : {}),
      get_wav_bits: 16,
      ...(params.adapterRuntimeDora === true ? { adapter_runtime_dora: true } : {}),
      // LRC timestamps ride the same toggle ACE uses (skipLrc inverted).
      // Instrumentals are filtered engine-side, so no check is needed here.
      get_lrc: params.skipLrc !== true,
      // MM3 Plank capture — opt-in, zero cost when off.
      ...(params.mm3SaveArCodes === true ? { get_ar_codes: true } : {}),
      // ── AR cache ──
      //
      // `!== false`, not `=== true`, and that is not a typo: the UI only writes
      // a backend-declared param into the request once the user TOUCHES it
      // (BackendGenerationDropdown reads `backendParams[key] ?? p.default`).
      // For a manifest default of true, an untouched control shows ON while
      // sending nothing — so an absent value has to mean the declared default
      // or the toggle would lie. Same idiom as get_lrc/skipLrc above.
      //
      // The engine owns the "did anything upstream change?" decision; the
      // server never has to model it. See engine/src/minimax/mm3-ar-cache.h.
      ...(params.mm3ReuseAr !== false ? { reuse_ar: true } : {}),
      ...(arSeed >= 0 ? { ar_seed: arSeed } : {}),
      // ── Streaming ──
      // `=== true`, not `!== false`: the manifest default is OFF, so an
      // untouched control must resolve to off. (The mirror-image of the
      // mm3ReuseAr comment above — the idiom follows the declared default,
      // it is not a house style.)
      ...(params.mm3Stream === true ? { stream: true } : {}),
      // Ensemble takes: N different songs from this one prompt in a single
      // batched AR pass. Omitted at 1 so an ordinary render's wire request is
      // byte-for-byte what it always was.
      ...(takes > 1 ? { takes } : {}),
      ...(kvQ8 ? { lm_kv_q8: true } : {}),
      // Natural endings. Omitted entirely when off, so turning the toggle off
      // gives back exactly the request this backend sent before the feature
      // existed.
      ...(requireEnding ? {
        require_eos: true,
        eos_rounds: MM3_ENDING_ROUNDS,
        ...(askedTakes === 1 ? { stop_after_first_eos: true } : {}),
        // Base handoff: the engine rescues capped adapter takes of a round where
        // none ended, until the first rescue ends (base renders are untouched).
        // Omitted when off or without an
        // adapter, so those requests are what they were.
        ...(params.mm3BaseHandoff !== false && lmAdapterPath && fs.existsSync(lmAdapterPath)
          ? { eos_handoff: true } : {}),
      } : {}),
      // Minimum length. Omitted at 0 so turning the toggle off gives back
      // exactly the request this backend sent before the check existed. With
      // endings off it still engages the candidate machinery on its own —
      // eos_rounds has to travel with it or the engine falls back to 4 anyway.
      ...(minFrames > 0 ? {
        min_frames: minFrames,
        ...(requireEnding ? {} : { eos_rounds: MM3_ENDING_ROUNDS }),
      } : {}),
      ...(a2aSource ? {
        a2a_source: a2aSource,
        a2a_strength: a2aStrength,
        ...(a2aHold > 0 ? { a2a_hold: a2aHold } : {}),
        ...(a2aSeconds ? { a2a_source_seconds: a2aSeconds } : {}),
      } : {}),
      // MM3 Plank replay. A plank that will not load is a note, not a failure:
      // the render proceeds with a normal AR pass.
      ...(params.mm3PlankPath ? (() => {
        if (!plankCodes) {
          notes.push(`AR plank not found or unreadable (${params.mm3PlankPath}) — running a normal AR pass`);
          return {};
        }
        // Cover Studio levers (coverPattern.ts). Trim first, then the pattern,
        // so pattern seconds count from the start of what is kept.
        let sem = plankCodes.forced_semantic, ac = plankCodes.forced_acoustic;
        const trim = Number(params.mm3PlankTrimSeconds);
        if (Number.isFinite(trim) && trim > 0) ({ sem, ac } = trimMm3Codes(sem, ac, trim));
        const semanticOnly = params.mm3PlankSemanticOnly === true;
        const pattern = parseMm3ForcePattern(params.mm3ForcePattern);
        const biasRaw = String(params.mm3ForceBias ?? '').trim();
        const bias = biasRaw === '' ? NaN : Number(biasRaw);
        const biasSet = Number.isFinite(bias) && bias >= 0;
        // The engine 400s on either with forced_acoustic; drop them with a note
        // rather than fail the render.
        if (!semanticOnly && (pattern || biasSet)) {
          notes.push('Force bias and free-frame patterns need semantic-only forcing — ignored for this full replay');
        }
        if (semanticOnly && pattern) sem = applyMm3ForcePattern(sem, pattern);
        // Continue mode (engine forced_continue): past the last pinned code the
        // planner writes on and may end the song, up to the usual ceiling.
        const cont = params.mm3ForceContinue === true;
        // Entry 0 is the un-emitted iteration, so I codes render I-1 frames.
        // The engine derives max_frames/duration from the array itself
        // (mm3-request.h), so nothing needs overriding here.
        notes.push(
          `AR replay from ${path.basename(String(params.mm3PlankPath))} `
          + `(${sem.length - 1} frames — codes pinned, AR compute still runs`
          + (semanticOnly ? `; semantic only${biasSet ? `, force bias ${bias}` : ', hard pin'}`
              + (pattern ? `, ${sem.filter(c => c === -1).length} free frames` : '') : '')
          + (cont ? '; then the planner continues and ends the song' : '')
          + ')',
        );
        return {
          ...(semanticOnly
            ? { forced_semantic: sem, ...(biasSet ? { lm_force_bias: bias } : {}) }
            : { forced_semantic: sem, forced_acoustic: ac }),
          ...(cont ? { forced_continue: true } : {}),
        };
      })() : {}),
      ...(guidePath ? (() => {
        const num = (v: unknown) => (String(v ?? '').trim() === '' ? NaN : Number(v));
        const scale = num(params.mm3GuideScale), k = num(params.mm3GuideK), outside = num(params.mm3GuideOutside);
        const gate = params.mm3GuideGatePath ? resolveMm3PlankPath(String(params.mm3GuideGatePath)) : null;
        const fix = num(params.mm3GuideStateFix), product = num(params.mm3GuideProduct), seconds = num(params.mm3GuideSeconds);
        notes.push(`source guide ${path.basename(guidePath)}`
          + (Number.isFinite(scale) ? `, scale ${scale}` : '') + (Number.isFinite(k) ? `, ${k} candidates` : '')
          + (gate ? ', vocal gate' : '') + (fix > 0 ? `, state fix ${fix}` : '')
          + (product >= 0 ? `, product rule ${product}` : '') + (seconds > 0 ? `, first ${seconds} s` : '')
          + (params.mm3HiddensPath ? '; saved plan ignored' : ''));
        return {
          lm_guide_file: guidePath,
          ...(Number.isFinite(scale) ? { lm_guide_scale: scale } : {}),
          ...(Number.isFinite(k) ? { lm_guide_k: k } : {}),
          ...(Number.isFinite(outside) ? { lm_guide_outside: outside } : {}),
          ...(gate ? { lm_guide_gate_file: gate } : {}),
          ...([1, 2, 3].includes(fix) ? { lm_state_fix: fix } : {}),
          ...(product >= 0 ? { lm_guide_product: Math.min(4, product) } : {}),
          ...(seconds > 0 ? { lm_guide_seconds: seconds } : {}),
        };
      })() : {}),
      // State blend (engine lm_blend_*): the planner's hiddens move toward a
      // saved block, for a cover its launder's, before the flow. Plank folder only.
      ...(() => {
        const amount = Number(params.mm3BlendAmount);
        const blend = params.mm3BlendPath && amount > 0 ? resolveMm3PlankPath(String(params.mm3BlendPath)) : null;
        if (!blend) return {};
        notes.push(`state blend ${Math.round(Math.min(1, amount) * 100)}% toward ${path.basename(blend)}`);
        return { lm_blend_file: blend, lm_blend_amount: Math.min(1, amount) };
      })(),
      // ── Saved plans (engine mm3-hiddens-file.h) ──
      //
      // Replay. Unlike the plank above this IS a speedup — the hiddens are what
      // the condition encoder eats, so stage 1 is skipped outright rather than
      // re-run with its output pinned. A plan that will not load is a note and a
      // normal AR pass, same as a plank; a plan saved under a different LM or
      // adapter is refused ENGINE-side for the same reason, which is why nothing
      // here tries to validate it beyond containment.
      //
      // A plank and a plan together is a 400 from the engine, so the plank wins
      // here and says so — the two pin the same thing and the engine would
      // otherwise reject the whole render over a UI state the user can reach.
      ...(params.mm3HiddensPath && !params.mm3PlankPath && !guidePath ? (() => {
        const resolved = resolveMm3HiddensPath(String(params.mm3HiddensPath));
        if (!resolved || !fs.existsSync(resolved)) {
          notes.push(`Saved plan not found (${params.mm3HiddensPath}) — planning fresh`);
          return {};
        }
        const mb = fs.statSync(resolved).size / (1024 * 1024);
        notes.push(
          `Replaying the saved plan ${path.basename(resolved)} (${mb.toFixed(0)} MB) — `
          + `the planner is skipped, so its caption and length win over the controls above`,
        );
        return { forced_frame_hiddens_file: resolved };
      })() : {}),
      ...(params.mm3HiddensPath && params.mm3PlankPath
            ? (notes.push('A plank and a saved plan were both selected — using the plank, since it '
                          + 'pins the same plan and the engine will not take both'), {})
            : {}),
      // Capture. The engine writes the blob itself; the sidecar is written here
      // after the job finishes (there is no useful metadata engine-side).
      ...(params.mm3SaveHiddens === true ? (() => {
        const dir = ensureMm3HiddensDir();
        const id = sanitiseMm3HiddensName(String(params.mm3HiddensName ?? '')) ?? uuidv4();
        const savePath = path.join(dir, `${id}${MM3_HIDDENS_EXT}`);
        // Stashed on params so the sidecar write after pollUntilDone knows what
        // the engine was told, without re-deriving a name that may have been a
        // uuid. Underscored: internal, never a user-facing knob.
        (params as Record<string, unknown>)._mm3HiddensId = id;
        (params as Record<string, unknown>)._mm3HiddensPath = savePath;
        return { save_frame_hiddens: true, frame_hiddens_save_path: savePath };
      })() : {}),
      ...samplerPlugins,
      // Runtime LM LoRA (engine mm3-lm-adapter.h). A reference that fails
      // containment is a NOTE + base-model render, never a silent partial —
      // but once the path is sent, a load failure fails the JOB engine-side
      // (an adapter that silently didn't load is indistinguishable from "the
      // adapter does nothing").
      ...(params.mm3LmAdapter ? (() => {
        const resolved = lmAdapterPath;
        if (!resolved || !fs.existsSync(resolved)) {
          notes.push(`LM adapter not found (${params.mm3LmAdapter}) — rendering with the base model`);
          return {};
        }
        const dial = (key: string, fallback: number): number => {
          const v = Number((params as Record<string, unknown>)[key]);
          return Number.isFinite(v) && v >= -4 && v <= 4 ? v : fallback;
        };
        const d = MM3_LM_ADAPTER_DEFAULT_SCALES;
        // Application mode: "runtime" (default; low-rank deltas in-graph, live
        // dials, ~+28%/step at r256) or "merge" (folded into the resident
        // weights once — zero per-step cost; scale changes re-merge).
        // The engine's lm_adapter_fade_* fields stay a diagnostic with no user
        // path: the Adapter Tail Fade ran the base on the adapter's cache and
        // turned capped takes to static (HOTSTEP-1179). Saved presets that
        // still carry mm3AdapterTailFade or mm3LmAdapterFade* are ignored.
        // Plan dial (engine lm_adapter_plan): below 1 the engine adds base rows
        // with the adapter delta masked off, which a merged LM has no base
        // weights for. Sent only when it does something.
        const planRaw = Number((params as Record<string, unknown>).mm3LmAdapterScalePlan);
        const plan = Number.isFinite(planRaw) && planRaw >= 0 && planRaw < 1 ? planRaw : undefined;
        if (plan !== undefined && params.mm3LmAdapterMode === 'merge') {
          notes.push('LM adapter plan dial below 1: rendering in runtime mode, since a merged adapter has no base weights to plan with');
        }
        // The base rows double the planner's batch; the take count is settled
        // with the q8 cache above (planRows).
        if (plan !== undefined) notes.push(`LM adapter plan dial: ${plan}`);
        const mode = params.mm3LmAdapterMode === 'merge' && plan === undefined ? 'merge' : 'runtime';
        notes.push(`LM adapter: ${path.basename(resolved)} (${mode})`);
        const mergeGpu = params.mm3LmMergeGpu !== false;
        if (mode === 'merge') notes.push(`LM adapter merging: ${mergeGpu ? 'GPU preferred' : 'CPU-assisted'}`);
        return {
          lm_adapter: resolved,
          lm_adapter_mode: mode,
          lm_adapter_merge_gpu: mergeGpu,
          lm_adapter_scale: dial('mm3LmAdapterScale', d.scale),
          lm_adapter_scale_attn: dial('mm3LmAdapterScaleAttn', d.scaleAttn),
          lm_adapter_scale_mlp: dial('mm3LmAdapterScaleMlp', d.scaleMlp),
          lm_adapter_scale_early: dial('mm3LmAdapterScaleEarly', d.scaleEarly),
          lm_adapter_scale_mid: dial('mm3LmAdapterScaleMid', d.scaleMid),
          lm_adapter_scale_late: dial('mm3LmAdapterScaleLate', d.scaleLate),
          ...(plan !== undefined ? { lm_adapter_plan: plan } : {}),
        };
      })() : {}),
    },
    notes,
    autoDuration,
  };
}

/**
 * Sampler-plugin fields for the /mm3/synth request, or {} when the user has
 * not opted in.
 *
 * OPT-IN IS DELIBERATE, and it is the whole reason this is a separate function
 * rather than three lines in the mapping above. The solver/guidance/scheduler
 * pickers are shared global state: the UI always holds a value for them (ACE
 * defaults to euler + apg), so forwarding them unconditionally would move EVERY
 * MiniMax-Music3 render off the native flow loop the moment this shipped —
 * silently, and for users who never asked for it. `guidance_mode: "apg"` in
 * particular is not MM3's plain CFG; it is a different algorithm.
 *
 * So the picks only travel when `samplerPluginsEnabled` is on. Off (the default)
 * is byte-for-byte today's behaviour. The key is backend-neutral on purpose:
 * it is a declared extension knob, and BackendGenerationDropdown reads it to
 * decide whether to show the pickers at all — that component must not learn any
 * MM3-specific names.
 *
 * Names are ACE's throughout — see translateParams.ts:128-130, 273, 300. The
 * engine takes the same spellings, so this is a pass-through, not a mapping.
 */
function mapMinimaxSamplerPlugins(
  params: any,
  steps: number | undefined,
  notes: string[],
): Partial<Mm3SynthRequest> {
  const autoOn  = params.mm3AutoLowStep !== false;   // opt-OUT, see index.ts
  const lowStep = steps !== undefined && steps < MM3_REFERENCE_STEPS;
  const autoShift = lowStep ? mm3LowStepShift(steps as number) : 1;

  // The user's own shift wins, but only if they actually moved the slider —
  // 1.0 IS the default, so it cannot be distinguished from "untouched". Anyone
  // who genuinely wants the raw native schedule at a low step count turns
  // Low-Step Compensation off, which is unambiguous.
  const rawShift = Number(params.mm3FlowShift);
  const userShift = Number.isFinite(rawShift) && rawShift > 0
      && rawShift <= MM3_FLOW_SHIFT_MAX && rawShift !== 1
    ? rawShift
    : undefined;

  if (!params.samplerPluginsEnabled) {
    if (!autoOn || !lowStep) return {};
    // AUTOMATIC PATH. Deliberately narrow: scheduler + shift and nothing else.
    // `inferMethod` / `guidanceMode` / `apgNormThreshold` / `pluginParams` are
    // shared global pickers that hold ACE's defaults (euler + APG) whether or
    // not this backend was ever considered — forwarding them here would swap
    // MM3 onto a different guidance ALGORITHM as a side effect of lowering a
    // step count. That is precisely the failure the gate below exists to
    // prevent, and engaging automatically makes it worse, not better.
    const shift = userShift ?? autoShift;
    notes.push(
      `low-step compensation: ${steps} steps is under the checkpoint's ${MM3_REFERENCE_STEPS}, so the flow ran `
      + `scheduler=linear at flow_shift=${shift}`
      + (userShift !== undefined
          ? ' (your Schedule Shift)'
          : autoShift >= MM3_FLOW_SHIFT_MAX
            ? ` (29/(steps-1) wanted ${Math.round(((MM3_REFERENCE_STEPS - 1) / ((steps as number) - 1)) * 100) / 100}, clamped to the engine ceiling — under ~8 steps this law is extrapolating)`
            : ' (29/(steps-1), matching 30-step first-step resolution)')
      + '. Solver and guidance stay native. Turn off "Low-Step Compensation" for the raw native schedule.',
    );
    return { scheduler: 'linear', flow_shift: shift };
  }

  const out: Partial<Mm3SynthRequest> = {};
  if (params.inferMethod) out.infer_method = params.inferMethod;
  if (params.scheduler) out.scheduler = params.scheduler;
  if (params.guidanceMode) out.guidance_mode = params.guidanceMode;

  if (userShift !== undefined) {
    out.flow_shift = userShift;
  } else if (autoOn && lowStep) {
    // Plugins on, shift left at default, steps under 30: still compensate.
    // Their scheduler pick stands if they made one — shift warps whichever
    // curve is selected, so this stays additive rather than overriding.
    out.flow_shift = autoShift;
    if (!out.scheduler) out.scheduler = 'linear';
    notes.push(
      `low-step compensation: flow_shift=${autoShift} applied for ${steps} steps `
      + `(29/(steps-1)) on scheduler=${out.scheduler}`,
    );
  }
  if (Number.isFinite(Number(params.apgNormThreshold))
      && Number(params.apgNormThreshold) >= 0 && Number(params.apgNormThreshold) <= 100) {
    out.apg_norm_threshold = Number(params.apgNormThreshold);
  }
  if (params.pluginParams && Object.keys(params.pluginParams).length > 0) {
    out.plugin_params = params.pluginParams;
  }

  if (Object.keys(out).length === 0) {
    notes.push('sampler plugins enabled but nothing selected — running the native MiniMax-Music3 flow loop');
    return {};
  }
  notes.push(
    `sampler plugins: solver=${out.infer_method ?? '(native euler)'}, `
    + `scheduler=${out.scheduler ?? '(native)'}, guidance=${out.guidance_mode ?? '(native cfg)'}`
    + ' — this leaves the parity-proven default path',
  );
  return out;
}

// ── Progress ─────────────────────────────────────────────────────────────────

/** The engine's VRAM fit may plan with a Q8_0 cache, or fewer ending candidates
 *  for one song, than the request asked for. Write what ran back onto the
 *  request before it is stored, so a reproduce does not depend on how much
 *  VRAM happened to be free. */
export function applyMm3VramFit(req: Mm3SynthRequest, d: Mm3JobDetail | null | undefined): void {
  if (d?.lm_kv_type === 'q8_0') req.lm_kv_q8 = true;
  const fit = Number(d?.fit_takes ?? 0);
  if (fit > 0 && fit < (req.takes ?? 1)) req.takes = fit;
}

/** MM3 stage → user-facing text + progress %.
 *
 *  `elapsedSec` is appended ONLY for stages the engine cannot report progress
 *  inside (weights load, arbitration, stitch/encode). That keeps the shared
 *  stall watchdog fed through a legitimately long, silent phase — a 24 GB cold
 *  load can exceed its 120 s limit — while leaving the stepped stages (ar /
 *  cond / flow / vocode) genuinely stall-detectable. */
export function minimaxStageText(d: Mm3JobDetail, elapsedSec: number): { stage: string; progress: number } {
  const frac = (a: number, b: number) => (b > 0 ? Math.max(0, Math.min(1, a / b)) : 0);
  const silent = (text: string, progress: number) => ({ stage: `${text} (${elapsedSec}s)`, progress });

  switch (d.stage) {
    case 'queued':
      return silent('MiniMax-Music3: queued', 2);
    case 'arbitrating':
      return silent('MiniMax-Music3: making room in VRAM', 4);
    case 'warming':
      return silent('MiniMax-Music3: loading weights', 6);
    case 'warm':
      return silent('MiniMax-Music3: weights resident', 8);
    case 'ar': {
      // The autoregressive planner — MM3's analogue of the ACE LM phase.
      //
      // Under the ending arbitration this one pass is planning SEVERAL
      // candidates at once and may discard the lot and start again, so "planning
      // (frame n/N)" would be quietly misleading: the bar can reach the end of
      // its range and go back to the start. Say what it is doing instead.
      const takes = Math.max(1, Number(d.takes ?? 1));
      const round = Math.max(1, Number(d.eos_rounds_used ?? 1));
      const what = d.require_eos
        ? `planning ${takes} candidate${takes === 1 ? '' : 's'}${round > 1 ? `, round ${round}` : ''}`
        : 'planning';
      return {
        stage: `MiniMax-Music3: ${what} (frame ${d.step}/${d.n_steps})`,
        progress: 10 + Math.round(frac(d.step, d.n_steps) * 25),
      };
    }
    case 'handoff':
      // Base Model Ending: the base plays out capped take `window` of `n_windows`.
      // Not a new planning round, so it does not reuse the 'ar' wording.
      return {
        stage: `MiniMax-Music3: base model ending take ${d.window + 1} of ${d.n_windows} (frame ${d.step}/${d.n_steps})`,
        progress: 35,
      };
    case 'cond':
      return { stage: `MiniMax-Music3: conditioning (window ${d.window + 1}/${d.n_windows})`, progress: 36 + Math.round(frac(d.window + 1, d.n_windows) * 4) };
    case 'flow': {
      // Fraction across ALL windows, not within one. Per-window it sawtoothed
      // 40->85 once per window; that was survivable when vocoding came after
      // every window, and stops being so with streaming on, where the vocoder
      // reports in BETWEEN flow passes.
      const overall = d.n_windows > 0 ? (d.window + frac(d.step, d.n_steps)) / d.n_windows : frac(d.step, d.n_steps);
      return {
        stage: `MiniMax-Music3: flow step ${d.step}/${d.n_steps}${d.n_windows > 1 ? ` (window ${d.window + 1}/${d.n_windows})` : ''}`,
        progress: 40 + Math.round(Math.max(0, Math.min(1, overall)) * 45),
      };
    }
    case 'stream': {
      // Interleaved streaming: the planner and the flow stage take turns many
      // times a second, so their own bands (10-35 and 40-85) would make the bar
      // oscillate for the whole render. One axis instead — audio actually
      // produced — with partial credit for the window currently being planned
      // so it does not sit at zero through the first window.
      //   window/n_windows = windows emitted, step/n_steps = frames planned.
      const framesPerWindow = d.n_windows > 0 ? d.n_steps / d.n_windows : d.n_steps;
      const nextFrac = framesPerWindow > 0
        ? Math.max(0, Math.min(1, d.step / framesPerWindow - d.window))
        : 0;
      const overall = d.n_windows > 0 ? (d.window + nextFrac) / d.n_windows : 0;
      return {
        stage: `MiniMax-Music3: planning + rendering (${d.window}/${d.n_windows} windows, frame ${d.step}/${d.n_steps})`,
        progress: 10 + Math.round(Math.max(0, Math.min(1, overall)) * 80),
      };
    }
    case 'vocode': {
      // Two shapes, because the vocoder runs at two different points. Serial:
      // one pass after every window is denoised, in its own 85-91 band.
      // Streaming: inline after each window's flow, so it belongs at exactly
      // the position that window occupies in the 40-85 band — reporting it at
      // 85 would run the bar forward and then snap it back, once per window.
      const stage = `MiniMax-Music3: vocoding (window ${d.window + 1}/${d.n_windows})`;
      return d.streaming
        ? { stage, progress: 40 + Math.round(frac(d.window + 1, d.n_windows) * 45) }
        : { stage, progress: 85 + Math.round(frac(d.window + 1, d.n_windows) * 6) };
    }
    case 'stitch':
      return silent('MiniMax-Music3: stitching windows', 92);
    case 'encoding':
      return silent('MiniMax-Music3: encoding WAV', 93);
    case 'done':
      return { stage: 'MiniMax-Music3: fetching audio', progress: 94 };
    default:
      return silent(`MiniMax-Music3: ${d.stage}`, 5);
  }
}

// ── The run ──────────────────────────────────────────────────────────────────

/** Why an adapter render must not run on this LM, or null when it is safe.
 *
 *  The MM3 adapter-apply path is defective on an f16 base (it renders
 *  garbled audio). `selected` is the quant the engine resolved, so an empty
 *  one means the loaded file matched no known variant: unknown, not f16, so
 *  it is let through, as is bf16, which has no garble on record. Refuse the
 *  render with an actionable message instead of silently changing the user's
 *  global model selection or producing a bad song. Exported for the unit test. */
export function mm3AdapterLmProblem(lmSelected: string | null | undefined, hasAdapter: boolean): string | null {
  if (!hasAdapter) return null;
  const lm = (lmSelected ?? '').trim();
  if (lm.toLowerCase() !== 'f16') return null;
  return `MiniMax-Music3 adapters need the q8_0 LM base; the engine is set to ${lm}, `
    + 'and an adapter on f16 renders garbled. Set the LM quant to q8_0 and try again.';
}

/** The guard on a /mm3/props read from the job's own worker. A stale read is
 *  `mm3Props()`'s process-wide last-known-good copy, which can belong to
 *  another worker or an older selection, so it proves nothing either way: the
 *  render is refused rather than risk a garbled song. A fresh read without
 *  `variants` is an older engine and is let through. Exported for the unit test. */
export function mm3AdapterPropsProblem(r: {
  props: { variants?: { lm?: { selected?: string } } } | null;
  stale: boolean;
  error?: string;
}): string | null {
  if (r.stale) {
    return `Could not read the MiniMax-Music3 LM quant from the engine (${r.error || 'no answer'}). `
      + 'An LM adapter needs the q8_0 LM, so the render was not started. Try again.';
  }
  const selected = r.props?.variants?.lm?.selected;
  return selected === undefined ? null : mm3AdapterLmProblem(selected, true);
}

/** The planner seed for one take's log line. Never throws: it runs after the
 *  audio is saved and before the song row is written. Order: the engine's
 *  per-take seed, the engine's resolved ar_seed_str plus the take index, the
 *  request's ar_seed when it is a safe integer, else the render seed (ar_seed
 *  not split). Anything else (a non-integer request, an older engine) logs
 *  "unknown" rather than a guess. Exported for the unit test. */
export function mm3PlannerSeed(takeSeedStr: unknown, arSeedStr: string | undefined, reqArSeed: number | undefined,
                               seedStr: string | undefined, takeIdx: number): string {
  if (typeof takeSeedStr === 'string' && /^\d+$/.test(takeSeedStr)) return takeSeedStr;
  const plus = (s: string | undefined) => (s && /^\d+$/.test(s) ? (BigInt(s) + BigInt(takeIdx)).toString() : null);
  return plus(arSeedStr)
    ?? (reqArSeed === undefined ? plus(seedStr)
      : Number.isSafeInteger(reqArSeed) && reqArSeed >= 0 ? plus(String(reqArSeed)) : null)
    ?? 'unknown';
}

/** One structured line per rendered take: enough to see why a take ended or
 *  capped and what it ran under, without re-reading the engine log (T10).
 *  Exported for the unit test. */
export function mm3TakeLogLine(o: {
  take: number;
  takes: number;
  /** The seed saved with the song. */
  seed: string;
  /** The seed the AR planner ran with (differs when ar_seed is split off). */
  plannerSeed: string;
  frames: number;
  durationS: number;
  eos: boolean;
  capped: boolean;
  round: number;
  rescued: boolean;
  handoffCueS?: number;
  handoffEosS?: number;
  adapterPath?: string;
  adapterMode?: string;
  adapterScale?: number;
  adapterPlan?: number;
}): string {
  const stop = o.eos ? 'ended=eos' : o.capped ? 'ended=capped' : 'ended=no-eos';
  const rescued = o.rescued
    ? ` rescued=yes cue=${Number(o.handoffCueS ?? 0).toFixed(1)}s handoff_eos=${Number(o.handoffEosS ?? 0).toFixed(1)}s`
    : ' rescued=no';
  const adapter = o.adapterPath
    ? `adapter=${o.adapterPath} mode=${o.adapterMode ?? 'runtime'} scale=${Number(o.adapterScale ?? 1).toFixed(2)}`
      + ` plan=${Number(o.adapterPlan ?? 1).toFixed(2)}`
    : 'adapter=base';
  return `[MM3] Take ${o.take}/${o.takes}: seed=${o.seed} planner_seed=${o.plannerSeed} frames=${o.frames} duration=${o.durationS}s`
    + ` ${stop} round=${o.round}${rescued} ${adapter}`;
}

export async function runMinimaxGeneration(job: GenerationJob, deps: MinimaxGenerationDeps): Promise<void> {
  const pipelineStart = performance.now();
  const timing: StageTiming[] = [];
  const log = (level: 'INFO' | 'DEBUG' | 'WARNING' | 'ERROR', msg: string) => logGeneration(job.id, level, msg);

  if (job.status === 'cancelled') return;

  const { req, notes, autoDuration } = mapMinimaxParams(job.params);

  // Adapter renders are refused on f16 before any GPU work. This runs in the
  // job's worker scope, so mm3Props() asks that worker; only a fresh answer
  // counts (see mm3AdapterPropsProblem). The job holds the lane, so the engine
  // is not mid-render and the longer timeout is only for a slow answer.
  if (req.lm_adapter) {
    const problem = mm3AdapterPropsProblem(await mm3Props(15_000));
    if (problem) throw new Error(problem);
  }

  startGenerationLog(job.id, 'mm3-text2music');
  logGenerationParams(job.id, req as unknown as Record<string, unknown>);
  for (const n of notes) log('WARNING', `[MM3] ${n}`);

  // caption length is the SEND-side half of the caption echo: the engine prints
  // the cleaned caption itself ([MM3-Job] <id> caption ...), so a mismatch
  // between these two lines localises a drop to the wire rather than the UI.
  console.log(`[Generate] Job ${job.id} — backend=minimax-m3, duration=${req.duration}s, seed=${req.seed}, caption=${req.caption.length} chars, lyrics=${req.lyrics ? `${req.lyrics.length} chars` : '(instrumental)'}`);

  let detailTimer: NodeJS.Timeout | undefined;

  try {
    if (!req.caption.trim()) {
      throw new Error('MiniMax-Music3 needs a caption — the Style Description field is empty');
    }

    if (req.dit_backend === 'auto') {
      const runtime = (await mm3Props()).props?.dit_runtime;
      req.dit_backend = runtime?.available === true ? 'tensorrt' : 'ggml';
    } else if (req.dit_backend === 'tensorrt') {
      const runtime = (await mm3Props()).props?.dit_runtime;
      if (runtime?.available !== true) {
        throw new Error(
          `TensorRT renderer is unavailable${runtime?.reason ? `: ${runtime.reason}` : ''}. `
          + 'Choose GGML or prepare the native TensorRT engine.',
        );
      }
    }
    log('INFO', `[MM3] Renderer: ${req.dit_backend ?? 'ggml'}`);

    // ── Defensive arbitration is NOT needed here ──
    // The MM3 job evicts the ACE side itself, on the GPU worker thread, only
    // when the weights would not otherwise fit (mm3-job.h:183 mm3_arbitrate_vram).
    // Unloading ACE from Node would fight that logic and slow down the common
    // case where both fit. The reverse direction (ACE defensively unloading
    // MM3) IS done in routes/generate.ts, because the ACE path has no
    // equivalent engine-side arbitration.

    // ── Pre-flight: prompt token budget ──
    // Cold-capable, so this catches an over-long caption+lyrics before any GPU
    // work. POST /mm3/synth re-checks and would 400 anyway; doing it here buys
    // a clear, actionable job error instead of a raw HTTP failure.
    job.status = 'synth_running';
    job.stage = 'MiniMax-Music3: checking prompt length...';
    job.progress = 1;
    const tokStart = performance.now();
    try {
      const tok = await mm3TokenizeCheck(req.caption, req.lyrics || '');
      log('INFO', `[MM3] Prompt: ${tok.tokens}/${tok.limit} tokens${tok.instrumental ? ' (instrumental)' : ''}`);
      if (!tok.ok) {
        throw new Error(
          `Prompt is too long for MiniMax-Music3: ${tok.tokens} tokens vs a ${tok.limit}-token limit. `
          + 'Shorten the caption (the Arrangement section is usually the longest part) or the lyrics.',
        );
      }
    } catch (tokErr: any) {
      // Only a genuine over-limit answer is fatal; a failed probe (engine cold,
      // busy, tokenizer unavailable) must not block the run — /mm3/synth
      // enforces the same limit synchronously.
      if (tokErr?.message?.startsWith('Prompt is too long')) throw tokErr;
      log('WARNING', `[MM3] Token pre-flight unavailable (continuing — /mm3/synth re-checks): ${tokErr.message}`);
    }
    const tokMs = Math.round(performance.now() - tokStart);
    if (tokMs > 50) timing.push({ name: 'Token pre-flight', ms: tokMs });

    // ── Submit ──
    job.stage = 'MiniMax-Music3: submitting...';
    job.progress = 2;
    const submitStart = performance.now();
    const sub = await mm3Synth(req);
    // Preserve the exact seed even for a single take or a later engine failure.
    deps.attempt.effective.seed = sub.seed_str ?? sub.seed;
    job.aceJobId = sub.job_id;   // standard /job id — /cancel/:id reaches it unchanged
    // Published on the job so GET /api/generate/status/:id can tell the browser
    // whether there is anything to listen to. The ENGINE's answer, not the
    // request's: it is allowed to decline, and when it does the UI must behave
    // exactly as it does today rather than opening a stream that never fills.
    job.mm3Streaming = req.stream === true && sub.streaming !== false;
    // The render's resolved length, known the instant the job is accepted. The
    // browser needs it BEFORE any audio arrives, so a streaming card can show
    // how much of the track is finished instead of an indeterminate spinner.
    //
    // On an auto render there is no such number: sub.duration echoes the
    // CEILING, and painting a 5-minute scrub bar for a 2-minute song is a
    // worse answer than admitting the length is unknown. 0 is the store's
    // existing "unknown" (mm3StreamStore's `expected` defaults to it and is
    // replaced by the true length the moment the engine finishes).
    job.mm3Duration = autoDuration ? 0 : sub.duration;
    // How many songs this render will produce, published the instant the engine
    // accepts the job. The browser stands up one queue entry and one card per
    // take off this — waiting until the takes finish would put them all on
    // screen at the end, which is the one thing streaming exists to avoid.
    //
    // Seeds go over as DECIMAL STRINGS: they are uint64, and
    // 18226392072674864222 with its two successors all collapse onto the same
    // float64 — which is exactly what made three distinct takes report one
    // seed and become individually unreproducible.
    if (req.require_eos) {
      // The candidate count is published NOW so the browser can stand up one
      // card per candidate and stream each one; the engine compacts the list
      // the moment planning is done (mm3-job.h on_candidates), the poll below
      // sees the smaller `takes` and the browser marks the dropped cards. The
      // seeds are provisional until then (a later round moves them on).
      job.mm3Takes = Math.max(1, Number(sub.takes ?? req.takes ?? 1));
      if (job.mm3Takes > 1) {
        const base = BigInt(sub.seed_str ?? String(sub.seed ?? 0));
        job.mm3TakeSeeds = Array.from({ length: job.mm3Takes }, (_, t) => (base + BigInt(t)).toString());
      }
      log('INFO', `[MM3] Natural ending required — planning ${req.takes ?? 1} candidate(s) per round, `
        + `up to ${req.eos_rounds ?? 1} round(s). Only plans that reach EOS are rendered.`);
    } else {
      job.mm3Takes = Math.max(1, Number(sub.takes ?? req.takes ?? 1));
      if (job.mm3Takes > 1) {
        // seed_str, never seed: the number has already lost the low digits by the
        // time it reaches JS, so basing the takes on it would give three seeds
        // that are all wrong and all identical.
        const base = BigInt(sub.seed_str ?? String(sub.seed ?? 0));
        job.mm3TakeSeeds = Array.from({ length: job.mm3Takes }, (_, t) => (base + BigInt(t)).toString());
        log('INFO', `[MM3] Ensemble: ${job.mm3Takes} takes from one prompt, seeds `
          + `${job.mm3TakeSeeds[0]}..${job.mm3TakeSeeds[job.mm3Takes - 1]}`);
      }
    }
    if (req.stream && !job.mm3Streaming) {
      log('WARNING', '[MM3] Streaming was requested but the engine declined it — this render is not streamable');
    } else if (job.mm3Streaming) {
      log('INFO', '[MM3] Streaming on — windows play as they finish; the complete WAV is still saved as usual');
    }

    // Persist the RESOLVED seed so a randomized take is reproducible.
    job.params.seed = sub.seed;
    job.params.randomSeed = false;
    log('INFO',
      `[MM3] Job ${sub.job_id} submitted — ${sub.prompt_tokens} prompt tokens, ${sub.max_frames} frames `
      + `(${autoDuration ? `auto, ceiling ${sub.duration.toFixed(1)}s` : `${sub.duration.toFixed(1)}s`}), `
      + `seed ${sub.seed}, ${sub.steps} steps, cfg ${sub.cfg_flow}`
      + `${sub.instrumental ? ', instrumental' : ''}`);
    // Echoed by the engine only when a plugin was actually selected — the
    // difference between "I picked a solver" and "a solver ran".
    if (sub.sampler_plugins) {
      const sp = sub.sampler_plugins;
      log('INFO',
        `[MM3] Sampler plugins in force — solver=${sp.solver || '(native euler)'}, `
        + `scheduler=${sp.scheduler || '(native)'}, guidance=${sp.guidance || '(native cfg)'}, `
        + `shift=${sp.shift}, ${sp.n_params} declared param(s)`);
    }

    // ── Progress ticker ──
    // GET /job (polled by pollUntilDone) gives the ACE-phase mapping; this adds
    // MM3's own vocabulary and keeps the stall watchdog fed.
    const runStart = Date.now();
    // The engine's VRAM fit note joins the job notes once, as soon as it shows.
    let vramNoted = false;
    const noteVramFit = (d: Mm3JobDetail | null | undefined) => {
      if (vramNoted || !d?.vram_note) return;
      vramNoted = true;
      log('WARNING', `[MM3] ${d.vram_note}`);
    };
    detailTimer = setInterval(() => {
      void (async () => {
        const d = await mm3JobDetail(sub.job_id);
        if (!d || job.status === 'cancelled') return;
        noteVramFit(d);
        const elapsed = Math.round((Date.now() - runStart) / 1000);
        const { stage, progress } = minimaxStageText(d, elapsed);
        job.stage = stage;
        job.progress = progress;
        // MM3's stage is finer-grained than GET /job's phase mapping; surface
        // it through the existing ace_phase_progress channel.
        if (d.n_steps > 0) job.acePhaseProgress = `step ${d.step}/${d.n_steps}`;
        // Whether the engine is dispatching windows DURING planning. Only
        // knowable once the worker has run its VRAM check, and it is the
        // difference between "audio in seconds" and "audio after the plan", so
        // it is logged once and published for the player to be honest about.
        // Natural-ending candidates: once the planner has dropped the capped
        // takes the engine's `takes` shrinks and its per-take list carries the
        // surviving seeds. Publish both mid-run so the cards update before the
        // flow stage streams into them.
        if (req.require_eos && d.require_eos && Number(d.takes_planned ?? 0) > 0) {
          const survived = Math.max(1, Number(d.takes ?? job.mm3Takes ?? 1));
          const seeds = (d.take_detail ?? []).map((t: any) => String(t?.seed_str ?? t?.seed ?? '')).filter((s: string) => s.length > 0);
          if (survived !== job.mm3Takes) {
            log('INFO', `[MM3] Natural ending: ${survived} of ${d.takes_planned} candidate(s) ended and will render; `
              + `${Number(d.takes_dropped ?? 0)} candidates dropped (round ${Number(d.eos_rounds_used ?? 1)})`);
          }
          job.mm3Takes = survived;
          if (seeds.length) job.mm3TakeSeeds = seeds;
        }
        if (d.streaming && d.stream_interleaved !== undefined && job.mm3Interleaved === undefined) {
          job.mm3Interleaved = d.stream_interleaved === true;
          log('INFO', d.stream_interleaved
            ? '[MM3] Streaming is INTERLEAVED — windows render while the planner runs, so audio starts in seconds'
            : '[MM3] Streaming is SERIAL — the two model stacks would not co-reside, so audio starts once planning finishes');
        }
      })();
    }, DETAIL_POLL_MS);
    detailTimer.unref?.();

    try {
      await deps.pollUntilDone(sub.job_id, job, deps.signal);
    } catch (err) {
      if (!deps.signal.aborted) {
        const detail = await mm3JobDetail(sub.job_id).catch(() => undefined);
        if (detail?.status === 'failed' && detail.error) throw new Error(detail.error);
      }
      throw err;
    }
    clearInterval(detailTimer);
    detailTimer = undefined;
    timing.push({ name: 'MM3 Generate', ms: Math.round(performance.now() - submitStart) });

    // ── Result ──
    job.stage = 'MiniMax-Music3: saving audio...';
    job.progress = 95;
    const saveStart = performance.now();
    // Final MM3 detail: shape + per-stage timings, straight from the engine.
    const finalDetail = await mm3JobDetail(sub.job_id);
    noteVramFit(finalDetail);
    applyMm3VramFit(req, finalDetail);
    if (finalDetail?.result) {
      const r = finalDetail.result;
      log('INFO',
        `[MM3] Rendered ${r.frames} frames → ${r.duration_sec.toFixed(1)}s @ ${r.sample_rate} Hz, `
        + `rms ${r.rms.toFixed(4)}, peak ${r.peak.toFixed(3)}${r.eos ? ', EOS hit' : ''}${r.has_nan ? ' — WARNING: NaNs present' : ''}`);
      // AR cache outcome. Worth a line of its own: a hit changes the shape of
      // the run (no LM load, no stage 1) and "why was that render so fast?" /
      // "why did it re-plan?" are the two questions this feature raises.
      if (finalDetail.ar_from_file) {
        log('INFO', '[MM3] Saved plan replayed — planner skipped, this render was flow-stage only');
      } else if (finalDetail.ar_cached) {
        log('INFO', '[MM3] AR cache HIT — planner skipped, this render was flow-stage only');
      } else if (req.forced_frame_hiddens_file) {
        // The engine refused it or could not read it, and said why in
        // ace_engine.log. Saying nothing here would leave the picker looking
        // dead on the one path where it deliberately did nothing.
        log('WARNING',
          '[MM3] The saved plan was not used — most likely saved under a different LM, depth model '
          + 'or LM adapter than the one loaded now. See ace_engine.log for the exact reason. '
          + 'This render planned fresh.');
      } else if (req.reuse_ar) {
        log('INFO', '[MM3] AR cache miss — planned fresh; the result is held for the next render');
      }
      if (r.ms) {
        timing.push({ name: finalDetail.ar_cached ? '  AR planner (cached)' : '  AR planner', ms: Math.round(r.ms.ar) });
        timing.push({ name: '  Condition encoder', ms: Math.round(r.ms.cond) });
        timing.push({ name: '  Flow (DiT)', ms: Math.round(r.ms.flow) });
        timing.push({ name: '  Vocoder', ms: Math.round(r.ms.voc) });
      }
      if (finalDetail.evicted_modules) {
        log('INFO', `[MM3] VRAM arbitration evicted ${finalDetail.evicted_modules} ACE module(s) (${(finalDetail.evicted_mb ?? 0).toFixed(0)} MB)`);
      }

      // MM3 Plank capture. Entirely non-fatal: the audio is already rendered
      // and saved by this point, so a failure here costs the plank, not the
      // song. /mm3/job?ar=1 is an ENGINE endpoint — it must go to
      // config.aceServer.url, not back into this Node server.
      if (req.get_ar_codes && r.ar_codes_available) {
        try {
          const arRes = await fetch(
            `${config.aceServer.url}/mm3/job?id=${encodeURIComponent(sub.job_id)}&ar=1`,
            { signal: AbortSignal.timeout(60_000) },
          );
          if (!arRes.ok) {
            log('WARNING', `[MM3 Plank] AR code fetch failed (HTTP ${arRes.status}) — nothing saved`);
          } else {
            const blob = Buffer.from(await arRes.arrayBuffer());
            const dir = mm3PlankDir();
            fs.mkdirSync(dir, { recursive: true });
            const plankId = uuidv4();
            fs.writeFileSync(path.join(dir, `${plankId}${MM3_PLANK_EXT}`), blob);
            fs.writeFileSync(path.join(dir, `${plankId}${MM3_PLANK_EXT}.json`), JSON.stringify({
              id: plankId,
              jobId: sub.job_id,
              created: new Date().toISOString(),
              caption: req.caption,
              lyrics: req.lyrics || '',
              duration: sub.duration,
              seed: sub.seed,
              frames: r.frames,
              sizeBytes: blob.length,
            }, null, 2));
            job.params.mm3LastPlankPath = `${plankId}${MM3_PLANK_EXT}`;
            log('INFO', `[MM3 Plank] Saved ${plankId}${MM3_PLANK_EXT} `
              + `(${(blob.length / 1024).toFixed(0)} KB, ${r.frames} frames)`);
          }
        } catch (plankErr: any) {
          log('WARNING', `[MM3 Plank] AR code save failed (non-fatal): ${plankErr?.message ?? plankErr}`);
        }
      }

      // Saved-plan sidecar. The engine already wrote the blob itself — this is
      // only the picker's metadata, so it is written from what the request and
      // the result know. Non-fatal for the same reason the plank capture is.
      const hiddensPath = (job.params as Record<string, unknown>)._mm3HiddensPath as string | undefined;
      const hiddensId = (job.params as Record<string, unknown>)._mm3HiddensId as string | undefined;
      if (req.save_frame_hiddens && hiddensPath) {
        try {
          // Absent means the engine declined to write one — an ensemble keeps
          // no single plan — and it logged why. Not an error here.
          if (!fs.existsSync(hiddensPath)) {
            log('WARNING', '[MM3 Plan] The engine wrote no plan for this render (see ace_engine.log)');
          } else {
            const sizeBytes = fs.statSync(hiddensPath).size;
            fs.writeFileSync(`${hiddensPath}.json`, JSON.stringify({
              id: hiddensId,
              jobId: sub.job_id,
              created: new Date().toISOString(),
              caption: req.caption,
              lyrics: req.lyrics || '',
              duration: sub.duration,
              seed: sub.seed,
              frames: r.frames,
              sizeBytes,
            }, null, 2));
            job.params.mm3LastHiddensPath = path.basename(hiddensPath);
            log('INFO', `[MM3 Plan] Saved ${path.basename(hiddensPath)} `
              + `(${(sizeBytes / (1024 * 1024)).toFixed(0)} MB, ${r.frames} frames)`);
          }
        } catch (hErr: any) {
          log('WARNING', `[MM3 Plan] Sidecar write failed (non-fatal): ${hErr?.message ?? hErr}`);
        }
      }
    }

    // ── One song per take ──────────────────────────────────────────────────
    //
    // An ensemble render produced N different songs from this one prompt, and
    // each becomes its own library track: its own file, its own LRC, its own
    // post-processing, its own row. `takes` is what the ENGINE actually
    // rendered (it clamps to the checkpoint's row budget), never what was
    // asked for — a UI that requested 8 on a 4-take checkpoint must save 4
    // songs, not iterate over four missing ones.
    const nTakes = Math.max(1, Number(finalDetail?.takes ?? 1));
    const takeDetail: any[] = Array.isArray((finalDetail as any)?.take_detail)
      ? (finalDetail as any).take_detail : [];
    if (nTakes > 1) {
      log('INFO', `[MM3] Ensemble render: ${nTakes} takes -> ${nTakes} songs`);
    }

    // ── Natural endings: the count and the seeds, finally knowable ──────────
    //
    // Submit-time arithmetic (base seed + t for `sub.takes` takes) is WRONG on
    // this path: candidates that hit the cap were dropped, and a re-plan moved
    // the seeds on by a whole round. The engine's own per-take list is the only
    // record of which plans survived and what drew them, so it wins outright —
    // for the song rows below and for the take count the browser reads.
    // Either gate can drop candidates, so either one makes the engine's list
    // the authority on what survived.
    if (req.require_eos || (req.min_frames ?? 0) > 0) {
      const planned = Math.max(nTakes, Number(finalDetail?.takes_planned ?? req.takes ?? nTakes));
      const dropped = Number(finalDetail?.takes_dropped ?? Math.max(0, planned - nTakes));
      const capped = Number(finalDetail?.takes_capped ?? dropped);
      const tooShort = Number(finalDetail?.takes_short ?? 0);
      const rounds  = Math.max(1, Number(finalDetail?.eos_rounds_used ?? 1));
      const seeds   = takeDetail
        .map(d => String(d?.seed_str ?? d?.seed ?? ''))
        .filter(s => s.length > 0);
      job.mm3Takes = nTakes;
      if (seeds.length) job.mm3TakeSeeds = seeds;
      const rescued = takeDetail.flatMap((d, i) => (d?.rescued === true ? [i] : []));
      job.mm3Ending = { planned, rendered: nTakes, dropped, rounds, ...(rescued.length ? { rescued } : {}) };
      const plural = (n: number, one: string, many: string) => (n === 1 ? one : many);
      log('INFO',
        `[MM3] Candidates: ${planned} ${plural(planned, 'plan', 'plans')} in `
        + `${rounds} ${plural(rounds, 'round', 'rounds')}, ${nTakes} kept and `
        + `${plural(nTakes, 'was', 'were')} rendered, ${capped} capped, `
        + `${tooShort} too short, `
        + `${Math.max(0, dropped - capped - tooShort)} other candidates not selected`
        + (seeds.length ? ` (seeds ${seeds.join(', ')})` : ''));
      // The first round with an ending wins, so a render can come back with
      // fewer songs than were planned per round.
      const wanted = req.stop_after_first_eos ? 1 : Number(req.takes ?? 1);
      if (req.require_eos && !finalDetail?.eos_fallback && nTakes < wanted) {
        log('INFO', `[MM3] ${wanted - nTakes} of ${wanted} ${plural(wanted, 'song', 'songs')} dropped for want of an `
          + `ending: rendering the ${nTakes} that ended in round ${rounds}, the first round with an ending`);
      }
      if (rescued.length) {
        log('INFO', `[MM3] Base handoff: ${rescued.length} capped ${plural(rescued.length, 'take', 'takes')} ended by `
          + 'the base model ('
          + rescued.map(i => `take ${i + 1}: switched at ${Number(takeDetail[i].handoff_cue_s).toFixed(1)}s, `
            + `ended ${Number(takeDetail[i].handoff_eos_s).toFixed(1)}s later`).join('; ')
          + ')');
      }
      if (finalDetail?.eos_fallback) {
        // Every plan hit the cap. The engine rendered the longest one instead
        // of failing, so the user gets audio — but it does not end, and the two
        // things that actually fix that are a longer duration or the toggle.
        const askedSec = Math.round((req.duration ?? 0));
        log('WARNING',
          `[MM3] None of the ${planned} plans ended within ${askedSec}s, so the longest was rendered anyway `
          + `— this song stops at the duration cap rather than ending. `
          + `Raise Duration (the engine ceiling is ${Math.round(MM3_MAX_FRAMES / MM3_FPS)}s) or turn `
          + `"Require Natural Ending" off to skip the extra rounds.`);
      }
      if (tooShort > 0) {
        const floorSec = Math.round((req.min_frames ?? 0) / MM3_FPS);
        log('INFO',
          `[MM3] ${tooShort} ${plural(tooShort, 'plan', 'plans')} ended before the ${floorSec}s minimum and `
          + `${plural(tooShort, 'was', 'were')} re-planned. Turn "Reject Short Renders" off to keep them.`);
      }
    }
    const audioUrls: string[] = [];
    const songIds: string[] = [];
    // Parallel to audioUrls. Until 2026-09-13 the mastered take was pushed INTO
    // audioUrls and the mastered field was never filled, so a queue card had no
    // way to offer the unmastered/mastered switch — and "original" was secretly
    // the master. The song rows always stored the two apart; this makes the job
    // result agree with them.
    const masteredUrls: string[] = [];
    // Each take ends at its own EOS, so they genuinely differ. The scalar
    // `duration` below is the longest, which is the render — not the take.
    const takeDurationsOut: number[] = [];

    for (let takeIdx = 0; takeIdx < nTakes; takeIdx++) {
      // Decimal string throughout — a uint64 seed does not survive float64, and
      // a song row that cannot reproduce itself is worse than no seed at all.
      const takeSeed = String(
        takeDetail[takeIdx]?.seed_str
        ?? (job.mm3TakeSeeds?.[takeIdx])
        ?? (sub.seed_str ? (BigInt(sub.seed_str) + BigInt(takeIdx)).toString() : String(sub.seed)),
      );
      // Take 0's bytes are ALSO on the shared /job?id=&result=1, but
      // /mm3/take serves every take through one uniform URL — so there is no
      // "first one is special" branch to get wrong.
      const takeRes = await fetch(
        `${config.aceServer.url}/mm3/take?id=${encodeURIComponent(sub.job_id)}&take=${takeIdx}`,
        { signal: AbortSignal.timeout(120_000) },
      );
      if (!takeRes.ok) {
        throw new Error(`Failed to fetch MiniMax-Music3 take ${takeIdx} (HTTP ${takeRes.status})`);
      }
      const audioBuffer = Buffer.from(await takeRes.arrayBuffer());
      if (audioBuffer.length === 0) {
        throw new Error(`MiniMax-Music3 returned an empty audio body for take ${takeIdx}`);
      }
      const contentType = takeRes.headers.get('content-type') || 'audio/wav';
      const ext = contentType.includes('wav') ? 'wav' : 'bin';
      const baseTitle = captionTitle(job.params.title, req.caption);
      // Takes are siblings, not versions, so they are numbered rather than
      // left silently identical — four rows with the same name in the library
      // is indistinguishable from a bug. The file carries the same title.
      const title: string = nTakes > 1 ? `${baseTitle} (take ${takeIdx + 1})` : baseTitle;
      const filename = libraryAudioFilename(title, ext);
      const filepath = path.join(config.data.audioDir, filename);
      fs.writeFileSync(filepath, audioBuffer);
      let audioUrl = `/audio/${filename}`;

      // LRC lyric timestamps, if the engine produced them for THIS take — the
      // takes sing the same words at different moments, so a shared LRC would
      // be wrong for every take but one.
      try {
        const lrcRes = await fetch(
          `${config.aceServer.url}/mm3/take?id=${encodeURIComponent(sub.job_id)}&take=${takeIdx}&lrc=1`,
          { signal: AbortSignal.timeout(30_000) },
        );
        if (lrcRes.ok) {
          const lrcText = await lrcRes.text();
          if (lrcText.trim()) {
            const lrcPath = path.join(config.data.audioDir, filename.replace(/\.[^.]+$/, '.lrc'));
            fs.writeFileSync(lrcPath, lrcText);
            log('INFO', `[LRC] saved ${path.basename(lrcPath)} (${lrcText.length} bytes)`);
          }
        }
      } catch (lErr: any) {
        log('WARNING', `[LRC] failed to save: ${lErr?.message || lErr}`);
      }
      // Duration from the actual WAV header (MM3 renders 44.1 kHz — the parser
      // reads the real rate, so no 48 kHz assumption leaks in here).
      const measured = wavDurationSec(filepath);
      // The last-resort fallback is the REQUESTED length, which on an auto
      // render is the ceiling — a number the song almost certainly isn't. Drop
      // it there and let the row say 0 rather than claim five minutes.
      const duration = measured > 0
        ? Math.round(measured)
        : Math.round(finalDetail?.result?.duration_sec || (autoDuration ? 0 : sub.duration) || 0);
      const td: any = takeDetail[takeIdx] ?? {};
      const takeFrames = Number(td.frames ?? finalDetail?.result?.frames ?? 0);
      const takeEos = td.eos === true || (td.eos === undefined && finalDetail?.result?.eos === true);
      const wire = req as typeof req & {
        lm_adapter_mode?: string; lm_adapter_scale?: number; lm_adapter_scale_attn?: number;
        lm_adapter_scale_mlp?: number; lm_adapter_plan?: number;
      };
      // The planner seed: take_detail carries the engine's own (mm3-job.h);
      // without it, ar_seed when it was split off, else the render seed.
      const plannerSeed = mm3PlannerSeed(td.seed_str, sub.ar_seed_str, req.ar_seed, sub.seed_str, takeIdx);
      log('INFO', mm3TakeLogLine({
        take: takeIdx + 1,
        takes: nTakes,
        seed: takeSeed,
        plannerSeed,
        frames: takeFrames,
        durationS: duration,
        eos: takeEos,
        capped: !takeEos && takeFrames > 0 && takeFrames >= sub.max_frames,
        round: Number(td.round ?? 0),
        rescued: td.rescued === true,
        handoffCueS: td.handoff_cue_s,
        handoffEosS: td.handoff_eos_s,
        adapterPath: req.lm_adapter ? path.basename(req.lm_adapter) : undefined,
        adapterMode: wire.lm_adapter_mode,
        adapterScale: wire.lm_adapter_scale,
        adapterPlan: wire.lm_adapter_plan,
      }));

      log('INFO', `[MM3] Saved ${filename} (${(audioBuffer.length / 1024).toFixed(0)} KB, ${duration}s)`);
      timing.push({ name: 'Save', ms: Math.round(performance.now() - saveStart) });

      // ── Persist ──
      const captionLine = req.caption.split('\n').map(s => s.trim()).find(s => s.length > 0) || '';
      const style: string = job.params.caption || job.params.style || '';
      const trackParams = {
        ...job.params,
        backend: 'minimax-m3',
        // THIS take's seed, not the base one. Take t was drawn from seed + t,
        // and stamping the base on every row would leave all but the first
        // song unreproducible.
        seed: takeSeed,
        ...(nTakes > 1 ? { mm3Take: takeIdx, mm3Takes: nTakes, mm3BaseSeed: sub.seed } : {}),
        // -1 rather than the ceiling on an auto render: these params are what a
        // reproduce/A-B re-submits, and stamping 300 would silently convert
        // "let it end" into "300s, hard", which is a different render.
        duration: autoDuration ? -1 : sub.duration,
        // The exact wire request, so a reproduce/A-B flow has the real inputs
        // rather than an ACE-shaped approximation of them.
        mm3Request: req,
        mm3: {
          max_frames: sub.max_frames,
          steps: sub.steps,
          cfg_flow: sub.cfg_flow,
          prompt_tokens: sub.prompt_tokens,
          instrumental: sub.instrumental,
          sample_rate: finalDetail?.result?.sample_rate ?? 44100,
        },
      };

      // ── Post-processing (the model-agnostic subset) ──────────────────────
      //
      // v1 skipped the whole chain because it is 48 kHz-minded and ACE-coupled.
      // Re-auditing it stage by stage, that is only true of some of it:
      //
      //   VST chain     — rate-agnostic. vst-host reads the rate from the WAV and
      //                   calls setupProcessing with it; the hardcoded 48000 is
      //                   in the GUI command, not the processing path.
      //   StableStep    — SA3 is NATIVELY 44.1 kHz (sa3-refine.h SA3_SR 44100)
      //                   and out_sr defaults to the input rate, so a 44.1 kHz
      //                   mix is a better match here than ACE's 48 kHz. The
      //                   48000 the old audit cited belongs to the vocal-split
      //                   branch only — disableStemSplit keeps us off it.
      //   Mastering     — reads and writes the file's own sample rate.
      //
      // Still excluded, deliberately: PP-VAE re-encode (round-trips through the
      // ACE VAE — wrong model and rate) and Spectral Lifter (tuned for the ACE
      // 48 kHz output). Those are model-coupled, not merely rate-coupled.
      let masteredUrl = '';
      let ppQuality: { unmastered?: unknown; mastered?: unknown } | undefined;
      try {
        const ppParams: PostProcessParams = {
          ...job.params,
          // Model-coupled stages: off regardless of what the UI persisted.
          ppVaeReencode: false,
          spectralLifterEnabled: false,
          // The vocal split MUST run for a vocal track: SA3 refines instrumental
          // only, and handing it a full mix makes it hallucinate replacement
          // vocals. SuperSep is a plain audio separator with no ACE coupling, and
          // at 44.1 kHz the whole StableStep path is resample-free (see the
          // native-rate branch in postProcessing.ts), so nothing here needs the
          // 48 kHz plumbing.
          instrumental: sub.instrumental,
          // StableStep's prompt. Without this the SA3 refine gets an empty
          // caption and falls back to a bare "Instrumental track", i.e. it
          // refines with no idea what the music is — the ACE path fills this in
          // from the LM caption and MM3 was simply never wired to it.
          stableStepCaptions: [mm3CaptionToSa3Style(req.caption)],
        };
        // No "is anything actually on?" pre-check needed: the chain copies the
        // WAV, runs whatever is enabled, and if NOTHING ran it deletes the copy
        // and returns '' — so an all-off pass is a cheap no-op that also covers
        // the VST case (applyVstChain returns false when the chain is empty).
        if (ppParams.postProcessingEnabled !== false) {
          const ppStart = performance.now();
          const ppResult = await runPostProcessingChain(
            [audioUrl], ppParams, 1, job.id,
            log, (stage) => { job.stage = stage; },
          );
          masteredUrl = ppResult.masteredUrls?.[0] || '';
          ppQuality = ppResult.qualityScores?.[0];
          const ppMs = Math.round(performance.now() - ppStart);
          if (masteredUrl) {
            log('INFO', `[MM3] Post-processing produced ${masteredUrl} in ${ppMs} ms`);
          }
        } else {
          ppQuality = scoreRawTracks([audioUrl], log)[0];
        }
      } catch (ppErr: any) {
        // Non-fatal, exactly as on the ACE side: a failed post stage must never
        // lose the render that already succeeded.
        log('WARNING', `[MM3] Post-processing chain failed (non-fatal): ${ppErr?.message || ppErr}`);
      }

      // ── Whisper transcription ────────────────────────────────────────────
      //
      // Backend-agnostic: whisper-cli takes a file path and resamples internally,
      // so it needs nothing from ACE. Runs on the RAW render rather than the
      // post-processed copy — VST/mastering colour the mix without adding any
      // information, and StableStep remixes the original vocal stem untouched, so
      // the raw file is the cleanest input for ASR.
      //
      // This is also, for now, MM3's only route to word timings: the LRC path
      // reads ACE's DiT lyric cross-attention, which MM3's DiT does not have.
      if (job.params.whisperLyricsEnabled && !sub.instrumental) {
        const wStart = performance.now();
        try {
          const { ensureWhisperCli, findWhisperModel, transcribeWithWhisper } =
            await import('../../whisperTranscribe.js');
          const { reconcileLyrics } = await import('../../lyricsReconcile.js');

          const whisperCli = await ensureWhisperCli();
          if (!whisperCli.ok) {
            log('WARNING', `[Whisper] whisper-cli unavailable — skipping: ${whisperCli.reason}`);
          } else if (!findWhisperModel(job.params.whisperModel)) {
            log('WARNING', '[Whisper] no Whisper model installed — skipping');
          } else {
            log('INFO', '[Whisper] transcribing MiniMax-Music3 render...');
            const wr = await transcribeWithWhisper(filepath, req.lyrics || '', {
              model: job.params.whisperModel,
              language: job.params.whisperLanguage || 'auto',
              beamSize: job.params.whisperBeamSize || 5,
            });
            if (wr && wr.segments?.length > 0) {
              const lyricsJson = reconcileLyrics(wr, req.lyrics || '', job.params.whisperModel || 'auto', false);
              const lyricsPath = path.join(config.data.audioDir,
                                           filename.replace(/\.[^.]+$/, '.lyrics.json'));
              fs.writeFileSync(lyricsPath, JSON.stringify(lyricsJson, null, 2));
              const words = lyricsJson.lines.reduce((n: number, l: any) => n + l.words.length, 0);
              log('INFO', `[Whisper] saved ${path.basename(lyricsPath)} `
                + `(${lyricsJson.lines.length} lines, ${words} words, ${Math.round(performance.now() - wStart)} ms)`);
            } else {
              log('WARNING', '[Whisper] no segments returned');
            }
          }
        } catch (wErr: any) {
          // Non-fatal, like every other post stage: a failed transcription must
          // not cost the render.
          log('WARNING', `[Whisper] failed (non-fatal): ${wErr?.message || wErr}`);
        }
        timing.push({ name: 'Whisper', ms: Math.round(performance.now() - wStart) });
      }

      // Last: nothing reads or writes these files after this, and no row or client has the URLs yet.
      [audioUrl, masteredUrl] = await storeRenders([audioUrl, masteredUrl], log);

      const songId = uuidv4();
      getDb().prepare(`
        INSERT INTO songs (id, user_id, title, lyrics, style, caption, audio_url,
                           duration, bpm, key_scale, time_signature, tags, dit_model,
                           generation_params, mastered_audio_url, latent_url, quality_scores,
                           noadapter_audio_url, backend)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `).run(
        songId, job.userId, title, req.lyrics || '', style, req.caption,
        audioUrl, duration, 0, '', '',
        JSON.stringify([]), 'mm3', JSON.stringify(trackParams),
        masteredUrl, '', (q => (q?.unmastered || q?.mastered) ? JSON.stringify(q) : '')(ppQuality),
        '', 'minimax-m3',
      );

      // ── Cover art (backend-agnostic: a text→image service, no engine coupling) ──
      if (job.params.coverArtEnabled) {
        const coverStart = performance.now();
        try {
          const { generateCoverArt, getCoverArtReadiness } = await import('../../coverArt/coverArtService.js');
          const readiness = getCoverArtReadiness();
          if (readiness.installed) {
            job.stage = 'Generating cover art...';
            job.progress = 97;
            await generateCoverArt({
              songId,
              title,
              style: style || captionLine,
              lyrics: req.lyrics || '',
              subject: job.params.coverArtSubject || job.params.subject || '',
            });
            log('INFO', `[CoverArt] Generated cover for song ${songId}`);
            if (job.params.coverArtSubject) {
              getDb().prepare('UPDATE songs SET cover_art_subject = ? WHERE id = ?')
                .run(job.params.coverArtSubject, songId);
            }
          } else {
            log('DEBUG', `[CoverArt] Skipped — not installed (missing: ${readiness.missingFiles.join(', ')})`);
          }
        } catch (coverErr: any) {
          log('WARNING', `[CoverArt] Failed (non-fatal): ${coverErr.message}`);
        }
        const coverMs = Math.round(performance.now() - coverStart);
        if (coverMs > 50) timing.push({ name: 'Cover Art', ms: coverMs });
      }


      // RAW here, master alongside — the same split the song row uses, so the
      // player's "unmastered" really is the unmastered render.
      audioUrls.push(audioUrl);
      masteredUrls.push(masteredUrl || '');
      takeDurationsOut.push(duration);
      songIds.push(songId);
    }
    // Every MM3 take now stops at its own EOS, so report the longest — that is
    // the render as a whole.
    //
    // `duration_s` is filtered rather than trusted: the require_eos take list is
    // emitted for candidates the engine KEPT and carries only what it knows
    // about them, so a missing length there must fall back to the result block
    // instead of collapsing the whole render to Math.max(1, 0) = 1 second.
    const takeDurations = takeDetail
      .map((d: any) => Math.round(Number(d?.duration_s) || 0))
      .filter((n: number) => n > 0);
    const duration = Math.max(
      1,
      ...(takeDurations.length
        ? takeDurations
        : [Math.round(finalDetail?.result?.duration_sec || 0)]),
    );

    const totalMs = Math.round(performance.now() - pipelineStart);
    timing.push({ name: 'TOTAL', ms: totalMs });

    job.status = 'succeeded';
    job.progress = 100;
    job.stage = 'Complete!';
    job.result = {
      audioUrls,
      songIds,
      duration,
      masteredAudioUrl: masteredUrls.find(u => !!u) || undefined,
      masteredAudioUrls: masteredUrls,
      durations: takeDurationsOut,
      timing,
      totalMs,
    };

    log('INFO', `[Result] ${audioUrls.length} audio file(s) saved, ${songIds.length} song(s) created `
      + `(backend=minimax-m3${songIds.length > 1 ? `, ${songIds.length} takes` : ''})`);
    console.log(`[Generate] Job ${job.id} (minimax-m3) completed in ${(totalMs / 1000).toFixed(1)}s`);
    finishGenerationLog(job.id, 'mm3-text2music');

  } catch (err: any) {
    if (detailTimer) clearInterval(detailTimer);
    // `as string`: POST /api/generate/cancel/:id mutates job.status from
    // outside this function, which TS's control-flow narrowing can't see.
    if (err.message === 'Cancelled' || (job.status as string) === 'cancelled') {
      job.status = 'cancelled';
      job.stage = 'Cancelled';
      failGenerationLog(job.id, 'Cancelled by user', 'mm3-text2music');
    } else {
      job.status = 'failed';
      job.error = err.message || 'Unknown error';
      job.stage = 'Failed';
      console.error(`[Generate] Job ${job.id} (minimax-m3) failed:`, err.message);
      failGenerationLog(job.id, err.message || 'Unknown error', 'mm3-text2music');
    }
  } finally {
    if (detailTimer) clearInterval(detailTimer);
  }
}

/** Best-effort MM3 eviction for the ACE path (plan §4.4). Cheap when cold,
 *  short-fused so a hung engine can never stall an ACE generation.
 *
 *  Keeps the engine's AR slot: this is eviction the USER did not ask for, and
 *  a trip to ACE and back should not cost a cached plan (~130 s of replan on a
 *  155 s song). Safe because the AR key pins the LM + depth model identity and
 *  a real model change drops the slot on its own path — see the note on
 *  mm3_handle_unload (mm3-server.h). */
export async function releaseMinimaxVramForAce(): Promise<void> {
  try {
    const r = await mm3Unload(3_000, /*keepArCache=*/true);
    if (r?.unloaded) {
      console.log(`[Generate] Freed MiniMax-Music3 VRAM before ACE work (${(r.freed_mb ?? 0).toFixed(0)} MB)`
        + `${r.ar_cache_kept ? ' — AR plan cache kept' : ''}`);
    }
  } catch { /* never blocks ACE */ }
}
