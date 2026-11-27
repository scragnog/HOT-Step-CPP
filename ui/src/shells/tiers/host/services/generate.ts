// The real generation service (S3), for ACE-Step: the Create request is the core's createIntent finished with the app's
// own resolver (skin-api intentKit), sent as built by generateIntent. The queue and the songs are the host's, read
// through skin-api hooks that host/bridge.tsx calls and feeds here (feedGenerate). Songs and runs are the server's:
// this keeps only the map from the page's ids to the queue item that renders them.

import { backend, cancel, generateIntent, intentKit } from '../../../../skin-api';
import type { SkinQueueItem, SkinSong } from '../../../../skin-api';
import { createIntent } from '../../derive.ts';
import type { RealApp } from '../../derive.ts';
import { ix } from '../../app/model/index.ts';
import type { EngineId } from '../../definitions/types.ts';
import type { GenerateService, Job, Song } from '../../app/services/generate.ts';
import { WIRED_ENGINES } from '../wired.ts';
import { service } from '../../app/register/services.ts';
import { pendingModelChanges } from '../../app/store/desk.ts';
import { heartmulaSnapshot } from './models.ts';

interface Tracked { ids: string[]; engine: EngineId; alive: Set<string>; failed?: string; result?: Song[] }

let queue: readonly SkinQueueItem[] = [];
let recent: readonly SkinSong[] = [];
let recentLoaded = false;
const loaded: (() => void)[] = [];
const tracked = new Map<string, Tracked>();
const watchers = new Set<(jobs: Job[]) => void>();
const urls = new Map<string, string>();
let errors = 0;
let activeId = '';

/** The audio of a song the page shows, by the id the page knows it under. */
export const audioUrlOf = (id: string): string | undefined => urls.get(id);

/** Makes `engine` the server's active backend, as Classic does before it sends anything for it. */
export async function switchTo(engine: string): Promise<void> {
  if (activeId !== engine) { await backend.switch(engine); activeId = engine; }
}

/* queue items another service enqueued (the build's render), waited on until their song is in the library */
const awaited = new Map<string, { seen: boolean; done: (s: SkinSong) => void; fail: (e: Error) => void }>();
/** The song a queue item renders, once it is in the library; fails when the render does. Its audio plays in the page. */
export function rendered(queueId: string): Promise<SkinSong> {
  return new Promise((done, fail) => { awaited.set(queueId, { seen: false, done, fail }); settle(); });
}
function settle(): void {
  for (const [id, w] of awaited) {
    const item = queue.find(i => i.id === id);
    if (!item) { if (w.seen) { awaited.delete(id); w.fail(new Error('The render was cancelled.')); } continue; }
    w.seen = true;
    if (item.state === 'failed') { awaited.delete(id); w.fail(new Error(item.error || 'The server stopped the render.')); continue; }
    const song = item.state === 'done' && item.songId ? recent.find(s => s.id === item.songId) : undefined;
    if (song) { awaited.delete(id); toSong(song); w.done(song); }
  }
}

/** A hue from the song's id: the page draws its art from it. */
const hueOf = (id: string): number => { let h = 0; for (const c of id) h = (h * 31 + c.charCodeAt(0)) >>> 0; return h % 360; };
const titleFrom = (p: string): string => { const w = p.split(/[,.\n]/)[0]!.replace(/Global Metadata:\s*/, '').trim().split(/\s+/).slice(0, 3).join(' '); return w ? w[0]!.toUpperCase() + w.slice(1) : 'Untitled'; };

function toSong(s: SkinSong, id = s.id, take?: { take: number; of: number }): Song {
  urls.set(id, s.audioUrl);
  return {
    id, title: s.title || 'Untitled', ...(take ?? {}), style: s.caption, text: s.caption, dur: s.duration, hue: hueOf(s.id),
    engine: (s.backend || 'ace') as EngineId, createdAt: Date.parse(s.createdAt) || 0,
    ...(s.seed !== '' && Number.isFinite(+s.seed) ? { seed: +s.seed } : {}),
  };
}

function view(): Job[] {
  const waiting = queue.filter(i => i.state === 'waiting' && tracked.has(i.id));
  const jobs: Job[] = [];
  for (const [id, t] of tracked) {
    const item = queue.find(i => i.id === id);
    const base = { id, engine: t.engine, attempts: 0 };
    const songs = (f: number, stage: string) => [...t.alive].map(sid => ({ id: sid, f, stage, ready: 0 }));
    if (t.failed !== undefined) { jobs.push({ ...base, status: 'failed', ahead: 0, f: 0, songs: [], failed: { why: t.failed } }); continue; }
    if (!item) { jobs.push({ ...base, status: t.result ? 'done' : 'cancelled', ahead: 0, f: 1, songs: [], ...(t.result ? { result: t.result } : {}) }); continue; }
    if (item.state === 'failed') { jobs.push({ ...base, status: 'failed', ahead: 0, f: 0, songs: [], failed: { why: item.error || 'The server stopped the render.' } }); continue; }
    if (item.state === 'done') {
      /* a batch is the queue item (take 1) and its sibling rows `<id>:take<n>` (audioGenQueueStore projectTakeSiblings), which
         appear with the item's songs; each row's song is read from the library, and the run waits until all are in it */
      if (!t.result) {
        const rows = [item, ...queue.filter(i => i.id.startsWith(`${id}:take`)).sort((x, y) => Number(x.id.slice(id.length + 5)) - Number(y.id.slice(id.length + 5)))];
        const found = rows.map(r => recent.find(s => s.id === r.songId));
        if (!rows[0]!.songId || found.some((s, i) => rows[i]!.state === 'done' && !s)) { jobs.push({ ...base, status: 'running', ahead: 0, f: 0.99, songs: songs(0.99, item.stage) }); continue; }
        t.result = t.ids.filter(sid => t.alive.has(sid)).flatMap(sid => {
          const i = t.ids.indexOf(sid), s = found[i];
          return s ? [toSong(s, sid, t.ids.length > 1 ? { take: i + 1, of: t.ids.length } : undefined)] : [];
        });
      }
      jobs.push({ ...base, status: 'done', ahead: 0, f: 1, songs: [], result: t.result });
      continue;
    }
    const f = Math.min(0.99, (item.progress || 0) / 100);
    jobs.push({ ...base, status: item.state === 'running' ? 'running' : 'queued', ahead: Math.max(0, waiting.indexOf(item)), f, songs: songs(f, item.stage) });
  }
  return jobs;
}

function emit(): void {
  const v = view();
  for (const w of watchers) w(v);
  /* a finished run is told once, then forgotten */
  for (const j of v) if (j.status !== 'queued' && j.status !== 'running') tracked.delete(j.id);
}

/** The bridge calls this whenever the queue or the library moves. */
export function feedGenerate(q: readonly SkinQueueItem[], songs: readonly SkinSong[], songsLoading: boolean, active: string): void {
  queue = q; activeId = active; recent = songs;
  if (!songsLoading && !recentLoaded) { recentLoaded = true; for (const f of loaded.splice(0)) f(); }
  if (tracked.size) emit();
  if (awaited.size) settle();
}

export function realGenerate(): GenerateService {
  service('models').select = (engine, picks) => backend.selectModels(engine, picks);
  return {
    songs: async () => {
      if (!recentLoaded) await new Promise<void>(r => loaded.push(r));
      return recent.map(s => toSong(s));
    },
    draft: ask => ({
      ...ask,
      songs: ask.songs.map(x => ({
        ...x,
        title: x.title ?? (x.repaints ? `${x.repaints.title} (repainted)` : titleFrom(x.text)),
        dur: x.dur ?? Math.min(x.most ?? Infinity, 120),
        hue: x.hue ?? (x.repaints ? (x.repaints.hue + 25) % 360 : Math.round(Math.random() * 360)),
      })),
    }),
    submit: async (spec, ids) => {
      const t: Tracked = { ids, engine: spec.engine, alive: new Set(ids) };
      let id: string;
      try {
        if (!WIRED_ENGINES.includes(spec.engine)) throw new Error(`${spec.engine} is not wired to the server in this theme yet.`);
        if (spec.engine === 'minimax-m3' || spec.engine === 'sa3' || spec.engine === 'heartmula') await pendingModelChanges();
        /* Match Classic: select the active backend, including for HeartMuLa's per-job override. */
        await switchTo(spec.engine);
        const intent = createIntent(ix, spec.desk, intentKit() as unknown as RealApp);
        const params = spec.engine === 'heartmula' ? { ...intent.params, ...heartmulaSnapshot() } : intent.params;
        /* classic's compose always names the beat intro; Tiers has no control for it */
        id = await generateIntent({ ...intent, params, compose: { beatIntro: false, ...intent.compose } } as never);
      } catch (e) {
        id = `refused-${++errors}`; t.failed = e instanceof Error ? e.message : String(e);
      }
      tracked.set(id, t);
      /* the page records the job id after this resolves: tell it on the next turn, so it finds the run */
      setTimeout(emit, 0);
      return { jobId: id };
    },
    cancel: async (jobId, songIds) => {
      const t = tracked.get(jobId); if (!t) return;
      for (const s of songIds) t.alive.delete(s);
      if (!t.alive.size) { cancel(jobId); tracked.delete(jobId); }
    },
    live: async () => [...tracked.keys()],
    watch: fn => { watchers.add(fn); return () => { watchers.delete(fn); }; },
  };
}
