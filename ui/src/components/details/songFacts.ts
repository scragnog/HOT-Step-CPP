// songFacts.ts — what a song's stored parameters actually mean, per backend.
//
// THE TRAP: generation_params is a copy of the whole global params blob at
// submit time, not the subset the backend used. A YuE2 row carries ditModel,
// inferMethod, guidanceScale, mm3Steps — every one of them a leftover from a
// panel the render never touched. Reading those generically showed AS1.5
// numbers on MM3 and YuE2 songs.
//
// So: pick the backend first, then read only that backend's own keys.

import type { Song, SongParams } from '@/types';
import { formatDitModel, formatLmModel } from '@/utils/format/modelLabels';
import { songParams } from '@/utils/songs/params';
import type { Backend, Fact, FactGroup } from './songFacts/facts';
import {
  add,
  adapterName,
  basename,
  formatDuration,
  num,
  pretty,
  songBackend,
} from './songFacts/facts';
import { flashFacts } from './songFacts/flash';
import { mm3Facts } from './songFacts/mm3';
import { yue2Facts } from './songFacts/yue2';

// The shapes, the labels and the two helpers on them stay exported from here,
// so every caller and songFacts.test.ts keep their one import path.
export type { Fact, FactGroup } from './songFacts/facts';
export { BACKEND_LABELS, flashScore, formatDuration, songBackend } from './songFacts/facts';

// ── per-backend builders ─────────────────────────────────────────────────────

function aceFacts(gp: SongParams): FactGroup[] {
  const groups: FactGroup[] = [];

  const models: Fact[] = [];
  if (gp.ditModel) add(models, 'DiT', formatDitModel(gp.ditModel), { title: gp.ditModel });
  if (gp.lmModel) add(models, 'Planner LM', formatLmModel(gp.lmModel), { title: gp.lmModel });
  if (gp.vaeModel) add(models, 'VAE', basename(gp.vaeModel), { title: gp.vaeModel });
  if (models.length) groups.push({ title: 'Models', facts: models });

  const sampling: Fact[] = [];
  add(sampling, 'Steps', num(gp.inferenceSteps));
  add(sampling, 'CFG scale', num(gp.guidanceScale));
  if (gp.inferMethod) add(sampling, 'Solver', pretty(gp.inferMethod));
  if (gp.scheduler) add(sampling, 'Schedule', pretty(gp.scheduler));
  if (gp.guidanceMode) add(sampling, 'Guidance', pretty(gp.guidanceMode));
  if (gp.shift !== undefined) add(sampling, 'Shift', gp.shift < 0 ? 'Auto' : String(gp.shift));
  if (sampling.length) groups.push({ title: 'Sampling', facts: sampling });

  const lm: Fact[] = [];
  if (gp.skipLm) add(lm, 'Planner', 'Skipped');
  add(lm, 'LM CFG', num(gp.lmCfgScale));
  add(lm, 'Temperature', num(gp.lmTemperature));
  add(lm, 'Top P', num(gp.lmTopP));
  if (gp.lmTopK) add(lm, 'Top K', num(gp.lmTopK));
  if (gp.useCotCaption !== undefined) add(lm, 'Thinking', gp.useCotCaption ? 'On' : 'Off');
  if (lm.length) groups.push({ title: 'Planner', facts: lm });

  const adapters = adapterFacts(gp);
  if (adapters.length) groups.push({ title: 'Adapters', facts: adapters });

  const seeds: Fact[] = [];
  add(seeds, 'Seed', num(gp.seed), { mono: true });
  add(seeds, 'LM seed', num(gp.lmSeed), { mono: true });
  if ((gp.batchSize ?? 0) > 1) add(seeds, 'Batch', num(gp.batchSize));
  if (seeds.length) groups.push({ title: 'Reproduction', facts: seeds });

  return groups;
}

/** DiT and planner adapters — ACE-Step only; the other backends key them
 *  separately and a shared reader is how stale names leaked in. */
function adapterFacts(gp: SongParams): Fact[] {
  const facts: Fact[] = [];
  const stack = Array.isArray(gp.loraStack) ? gp.loraStack : [];

  if (stack.length > 1) {
    add(facts, 'DiT stack', `${stack.length} adapters`, {
      title: stack.map((a) => a?.path || '').join('\n'),
    });
    if (gp.adapterStackMode) add(facts, 'Stack mode', pretty(gp.adapterStackMode));
    if (gp.adapterStackBudget !== undefined) add(facts, 'Stack budget', num(gp.adapterStackBudget));
  } else {
    const dit = gp.loraPath || gp.adapter || stack[0]?.path || '';
    if (dit) {
      add(facts, 'DiT adapter', adapterName(dit), { title: dit });
      if (gp.loraScale !== undefined && gp.loraScale !== 1) add(facts, 'Scale', num(gp.loraScale));
    }
  }

  if (gp.lmAdapter) {
    add(facts, 'LM adapter', adapterName(gp.lmAdapter), { title: gp.lmAdapter });
    if (gp.lmAdapterScale !== undefined && gp.lmAdapterScale !== 1) {
      add(facts, 'LM scale', num(gp.lmAdapterScale));
    }
  }
  if (facts.length && gp.adapterMode) add(facts, 'Apply', pretty(gp.adapterMode));
  return facts;
}

/** Stable Audio 3. gp is the whole global blob, so ditModel, lmModel,
 *  inferenceSteps and friends are ACE leftovers. Only sa3Request (the wire as
 *  sent) and sa3 (render stamp) are truth. The solver/scheduler/guidance
 *  pickers only reach the wire when plugins were enabled; when absent the
 *  render ran the native sampler, and on rows that predate sa3Request we say
 *  "Unknown" rather than guess from the ACE keys. */
function sa3Facts(gp: SongParams): FactGroup[] {
  const req = gp.sa3Request;
  const s = gp.sa3 || {};
  const groups: FactGroup[] = [];

  const models: Fact[] = [];
  add(models, 'Model', 'Stable Audio 3');
  const adapters = Array.isArray(req?.adapters) ? req.adapters : [];
  for (const a of adapters) {
    if (!a?.name) continue;
    add(
      models,
      'Adapter',
      `${basename(String(a.name))}${a.scale !== undefined && a.scale !== 1 ? ` @ ${a.scale}` : ''}`,
      { title: String(a.name) },
    );
  }
  groups.push({ title: 'Models', facts: models });

  const sampling: Fact[] = [];
  if (!req) {
    add(sampling, 'Parameters', 'Unknown (older render)');
  } else {
    add(sampling, 'Steps', num(req.steps ?? s.steps));
    const native = !req.solver && !req.scheduler && !req.guidanceMode;
    add(
      sampling,
      'Sampler',
      native ? pretty(String(req.sampler ?? s.sampler ?? 'pingpong')) : 'Plugins',
    );
    if (req.solver) add(sampling, 'Solver', pretty(String(req.solver)));
    if (req.scheduler) add(sampling, 'Schedule', pretty(String(req.scheduler)));
    if (req.guidanceMode) add(sampling, 'Guidance', pretty(String(req.guidanceMode)));
    if (req.guidanceScale !== undefined) add(sampling, 'CFG scale', num(req.guidanceScale));
    if (req.postprocessPlugin) add(sampling, 'Decode', pretty(String(req.postprocessPlugin)));
    if (req.nTokens ?? s.prompt_tokens)
      add(sampling, 'Prompt tokens', num(req.nTokens ?? s.prompt_tokens), { mono: true });
  }
  if (s.sample_rate)
    add(sampling, 'Sample rate', `${(Number(s.sample_rate) / 1000).toFixed(1)} kHz`);
  if (sampling.length) groups.push({ title: 'Sampling', facts: sampling });

  const seeds: Fact[] = [];
  add(seeds, 'Seed', num(req?.seed ?? gp.seed), { mono: true });
  if (seeds.length) groups.push({ title: 'Reproduction', facts: seeds });
  return groups;
}

function heartmulaFacts(gp: SongParams): FactGroup[] {
  const pick = gp.heartmulaResult?.pick || {};
  const req = gp.heartmulaRequest || {};
  const models: Fact[] = [];
  add(
    models,
    'Model',
    `HeartMuLa${pick.variant || req.variant ? ` ${pick.variant || req.variant}` : ''}`,
  );
  for (const [label, key, requestKey] of [
    ['Global model', 'global', 'global_type'],
    ['Local model', 'local', 'local_type'],
    ['Flow model', 'flow', 'flow_type'],
    ['Scalar decoder', 'scalar_decoder', 'scalar_decoder_type'],
  ] as const) {
    const value = pick[key] || req[requestKey];
    if (value) add(models, label, String(value));
  }
  const adapter = pick.adapter || req.adapter;
  if (adapter) add(models, 'Adapter', adapterName(String(adapter)), { title: String(adapter) });
  const seeds: Fact[] = [];
  add(seeds, 'Seed', num(gp.heartmulaResult?.seed ?? gp.seed ?? req.seed), { mono: true });
  const noise = gp.heartmulaResult?.noise_seed ?? req.noise_seed;
  if (noise !== undefined && num(noise) !== num(gp.heartmulaResult?.seed ?? gp.seed ?? req.seed)) {
    add(seeds, 'Noise seed', num(noise), { mono: true });
  }
  return [
    { title: 'Models', facts: models },
    ...(seeds.length ? [{ title: 'Reproduction', facts: seeds }] : []),
  ];
}

/** Everything the panel shows under "How it was made", for this song's backend. */
export function buildFactGroups(song: Song): FactGroup[] {
  const gp = songParams(song);
  if (!gp) return [];
  const backend = songBackend(song);
  const cover = coverFacts(gp, backend);
  let groups: FactGroup[];
  switch (backend) {
    case 'minimax-m3':
      groups = mm3Facts(gp);
      break;
    case 'yue2':
      groups = yue2Facts(gp);
      break;
    case 'sa3':
      groups = sa3Facts(gp);
      break;
    case 'heartmula':
      groups = heartmulaFacts(gp);
      break;
    case 'flash':
      groups = flashFacts(gp);
      break;
    default:
      groups = aceFacts(gp);
  }
  return cover.length ? [{ title: 'Cover Studio', facts: cover }, ...groups] : groups;
}

function coverFacts(gp: SongParams, backend: Backend): Fact[] {
  const cover = backend === 'yue2' ? gp.yue2Cover : undefined;
  if (!cover && gp.source !== 'cover-studio') return [];
  const facts: Fact[] = [];
  add(facts, 'Workflow', 'Cover Studio');
  if (gp.artistName) add(facts, 'Covering band', String(gp.artistName));
  if (gp.sourceArtist) add(facts, 'Source artist', String(gp.sourceArtist));
  if (cover) {
    add(facts, 'Source type', cover.sourceKind === 'musicxml' ? 'MusicXML' : 'Audio');
    if (cover.sourceLabel) add(facts, 'Source', String(cover.sourceLabel));
    if (cover.sourceId) add(facts, 'Source ID', String(cover.sourceId), { mono: true });
    if (cover.voices)
      add(facts, 'Score voices', cover.voices === 'both' ? 'Vocal and accompaniment' : 'Vocal');
    if (cover.keepChords !== undefined) add(facts, 'Keep chords', cover.keepChords ? 'On' : 'Off');
    if (cover.tempo !== undefined)
      add(
        facts,
        'Tempo',
        typeof cover.tempo === 'number' ? `${cover.tempo} bpm` : pretty(String(cover.tempo)),
      );
    if (cover.key) add(facts, 'Key', String(cover.key));
    if (cover.keyShift !== undefined) add(facts, 'Key shift', `${cover.keyShift} semitones`);
    add(facts, 'Cover CFG', num(cover.cfgScale));
  } else {
    if (gp.sourceAudioUrl) add(facts, 'Source ID', String(gp.sourceAudioUrl), { mono: true });
    add(facts, 'Structure fidelity', num(gp.audioCoverStrength));
    add(facts, 'Source preservation', num(gp.coverNoiseStrength));
  }
  return facts;
}

/** Saved musical metadata for list rows, tables and details. Request values
 *  are a fallback only for ACE-Step; other backends may ignore those inputs. */
export function trackMetadata(song: Song): {
  bpm: number;
  keyScale: string;
  timeSignature: string;
} {
  const gp = songParams(song) || {};
  const ace = songBackend(song) === 'ace';
  const bpm = Number(song.bpm || (ace ? gp.bpm : 0) || 0);
  return {
    bpm: bpm > 0 ? bpm : 0,
    keyScale: String(song.key_scale || (ace ? gp.keyScale : '') || '').trim(),
    timeSignature: String(song.time_signature || (ace ? gp.timeSignature : '') || '').trim(),
  };
}

/** Musical facts above the parameters, omitting empty saved fields. */
export function buildTrackChips(song: Song): Fact[] {
  const chips: Fact[] = [];
  add(chips, 'Length', formatDuration(song.duration));
  const { bpm, keyScale, timeSignature } = trackMetadata(song);
  if (bpm) add(chips, 'Tempo', `${bpm} bpm`);
  if (keyScale) add(chips, 'Key', keyScale);
  if (timeSignature) add(chips, 'Time', timeSignature);
  return chips;
}
