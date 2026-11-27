// The named transforms a wire may use with `via`, for what a wire's fields cannot say. Each one is a pair: `send`
// turns the desk's value (or, for a packing transform, the values of every parameter it packs) into the real field,
// and `read` turns a real field back into desk values, for loading a saved profile or a song's settings. Adding a
// transform is adding an entry here; the validator refuses a `via` that names none, and checks that every
// parameter a packing transform lists names it.

import type { Json, Value } from './types.ts';
import { recordingSpan } from './modules/cont.ts';

export interface Transform {
  doc: string;
  /** A packing transform: the parameters (or state) whose values make the one field. */
  packs?: readonly string[];
  /** The real value, or undefined to send nothing. */
  send(value: Value | Json | { [key: string]: Value | Json | undefined }, sessions: Readonly<Record<string, Json>>): Json | undefined;
  /** The desk value (or, packing, the values) a real value stands for. */
  read(real: Json): Value | Json | { [key: string]: Value | Json } | undefined;
}

const num = (v: unknown, d: number) => (typeof v === 'number' && Number.isFinite(v) ? v : d);
const f2 = (v: unknown, d: number) => num(v, d).toFixed(2);

export const TRANSFORMS = {
  int: {
    doc: 'A whole number, typed as text or kept as decimal text, sent as a number: the retake seed, StableStep\'s fixed seed, and the seed on engines that take a number (past 2^53 that is the nearest number, as the existing page sends it).',
    send: v => (typeof v === 'number' && Number.isInteger(v) ? v : typeof v === 'string' && /^-?\d+$/.test(v.trim()) ? Number(v.trim()) : undefined),
    read: real => (typeof real === 'number' ? String(real) : undefined),
  },
  text: {
    doc: 'A number sent as its decimal text: YuE2\'s composer CFG is a text knob.',
    send: v => String(v),
    read: real => (typeof real === 'string' && real.trim() !== '' && Number.isFinite(Number(real)) ? Number(real) : undefined),
  },
  scheduler: {
    doc: 'The schedule and its shape packed into the scheduler string the engine reads: "beta:<alpha>:<beta>", "power:<exponent>", "composite:<A>+<B>:<crossover>:<split>", or the schedule\'s id.',
    packs: ['samp.sched', 'sch.alpha', 'sch.beta', 'sch.exp', 'sch.a', 'sch.b', 'sch.x', 'sch.split'],
    send: v => {
      /* the schedule applies whenever a shape does, so it is always given */
      const o = v as { [key: string]: Value | undefined }, s = o['samp.sched'] as string;
      if (s === 'beta') return `beta:${f2(o['sch.alpha'], 0.5)}:${f2(o['sch.beta'], 0.7)}`;
      if (s === 'power') return `power:${f2(o['sch.exp'], 2)}`;
      if (s === 'composite') return `composite:${o['sch.a'] ?? 'bong_tangent'}+${o['sch.b'] ?? 'linear'}:${f2(o['sch.x'], 0.5)}:${f2(o['sch.split'], 0.5)}`;
      return s;
    },
    read: (real): Json | undefined => {
      if (typeof real !== 'string') return undefined;
      let m = /^beta:([\d.]+):([\d.]+)$/.exec(real);
      if (m) return { 'samp.sched': 'beta', 'sch.alpha': +m[1]!, 'sch.beta': +m[2]! };
      m = /^power:([\d.]+)$/.exec(real);
      if (m) return { 'samp.sched': 'power', 'sch.exp': +m[1]! };
      m = /^composite:([^+]+)\+([^:]+):([\d.]+):([\d.]+)$/.exec(real);
      if (m) return { 'samp.sched': 'composite', 'sch.a': m[1]!, 'sch.b': m[2]!, 'sch.x': +m[3]!, 'sch.split': +m[4]! };
      return { 'samp.sched': real };
    },
  },
  firstPath: {
    doc: 'The first loaded adapter\'s file, or "" with none: the single adapter of Simple mode.',
    send: v => (Array.isArray(v) && v.length && v[0] && typeof v[0] === 'object' && 'file' in v[0] ? (v[0] as { file: Json }).file : ''),
    read: real => (typeof real === 'string' && real ? [{ file: real }] : undefined),
  },
  stackPaths: {
    doc: 'The loaded adapters as the stack\'s entries, each with its file as `path` and its active phase as its timestep window (a slot\'s `ph`, from % to % of the run, is stepStart 1 - to and stepEnd 1 - from; the whole run is none); their strengths are the slots\' own parameters.',
    send: v => (Array.isArray(v) && v.length ? v.map(x => {
      const s = x as { file: Json; ph?: number[] }, ph = s.ph;
      return { path: s.file, scale: 1, ...(ph && (ph[0]! > 0 || ph[1]! < 100) ? { stepStart: +(1 - ph[1]! / 100).toFixed(4), stepEnd: +(1 - ph[0]! / 100).toFixed(4) } : {}) };
    }) : undefined),
    read: real => (Array.isArray(real) ? real.map(x => {
      const r = x as { path: Json; stepStart?: number; stepEnd?: number };
      return { file: r.path, ...(r.stepStart !== undefined || r.stepEnd !== undefined ? { ph: [Math.round((1 - (r.stepEnd ?? 1)) * 100), Math.round((1 - (r.stepStart ?? 0)) * 100)] } : {}) };
    }) : undefined),
  },
  mm3CaptionSource: {
    doc: 'MiniMax-Music3' + "'" + 's caption source, while tracks were handed over: { engine, customCaption, selection: { mode, selectedTitle }, tracks } (server/src/contracts/resolution.ts).',
    packs: ['cap.src', 'prompt.text', 'capTracks'],
    send: (v): Json | undefined => {
      /* the source and the caption apply wherever tracks were handed over; a track has a title and a caption */
      const o = v as { [key: string]: Json | undefined }, tracks = (o.capTracks ?? []) as { title: string; bpm?: number; caption: string }[];
      if (!tracks.length) return undefined;
      const src = o['cap.src'] as string, track = src !== 'custom' && src !== 'auto';
      return { engine: 'minimax-m3', customCaption: o['prompt.text'] as string, selection: track ? { mode: 'track', selectedTitle: src } : { mode: src },
        tracks: tracks.map(t => ({ title: t.title, ...(typeof t.bpm === 'number' ? { bpm: t.bpm } : {}), caption: t.caption })) };
    },
    read: real => {
      const r = real as { selection?: { mode?: string; selectedTitle?: string }; customCaption?: string } | null;
      return r ? { 'cap.src': r.selection?.mode === 'track' ? r.selection.selectedTitle ?? 'custom' : r.selection?.mode ?? 'custom', 'prompt.text': r.customCaption ?? '' } : undefined;
    },
  },
  yue2CaptionSource: {
    doc: 'YuE2' + "'" + 's caption source, while its dataset has tracks: { engine, datasetId, adapterInForce, selection: { mode, selectedName } } (server/src/contracts/resolution.ts).',
    packs: ['cap.src', 'cap.ds', 'capTracks', 'slots'],
    send: (v): Json | undefined => {
      /* the source and the dataset apply wherever the dataset has tracks */
      const o = v as { [key: string]: Json | undefined }, tracks = (o.capTracks ?? []) as Json[];
      if (!tracks.length) return undefined;
      const src = o['cap.src'] as string, track = src !== 'custom' && src !== 'auto';
      return { engine: 'yue2', datasetId: o['cap.ds'] as string, adapterInForce: ((o.slots ?? []) as Json[]).length > 0, selection: track ? { mode: 'track', selectedName: src } : { mode: src } };
    },
    read: real => {
      const r = real as { datasetId?: string; selection?: { mode?: string; selectedName?: string } } | null;
      return r ? { 'cap.src': r.selection?.mode === 'track' ? r.selection.selectedName ?? 'custom' : r.selection?.mode ?? 'custom', 'cap.ds': r.datasetId ?? '' } : undefined;
    },
  },
  continuation: {
    doc: 'The recording and the part of it to continue from, as YuE2\'s yue2Continuation: { sourceAudioUrl, start, end }.',
    packs: ['contFile', 'contSel'],
    send: (v, sessions) => {
      const { contFile, contSel } = v as { [key: string]: Json | undefined };
      if (typeof contFile !== 'string' || !contFile) return undefined;
      const { start, end } = recordingSpan(contFile, contSel, sessions.recording);
      return { sourceAudioUrl: contFile, start, end };
    },
    read: real => {
      const r = real as { sourceAudioUrl?: string; start?: number; end?: number } | null;
      if (!r?.sourceAudioUrl) return undefined;
      // Leave an unspecified end implicit so the desk can resolve it once it knows the recording's length.
      return { contFile: r.sourceAudioUrl, ...(r.end === undefined ? {} : { contSel: { start: r.start ?? 0, end: r.end } }) };
    },
  },
} as const satisfies Record<string, Transform>;

export type TransformName = keyof typeof TRANSFORMS;
