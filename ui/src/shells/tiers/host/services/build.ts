// The real build session (S12): Build by section on the server's YuE2 build (yue2CoverApi build*, through skin-api
// yue2), started as Classic's Create Build tab starts one (CreateBuildTab.tsx): the desk's Create request, plus the
// planner's score and its seed. The server keeps the takes; the page keeps the decisions (keeps, discards, renders are
// desk steps, derive/build.ts), so the server's own keeps are brought in line with the desk's only when a take or a
// render needs them. The server builds a song in order, each take resuming from the take kept before it, so a section
// is built only once every section before it is kept, and a render is of the keeps from the first section on.
// Saving the song is Classic's Save song: an ordinary render with `yue2Build: { session }`, in the queue and the Library.
//
// What the build tab of Classic offers beyond this (crops, trims, the arrangement editor, occurrence lyrics, the
// build preview) has no place on the board. Takes are sung to the lyrics the build was planned with.

import { generateIntent, skinStorage, yue2 } from '../../../../skin-api';
import type { Yue2BuildSession } from '../../../../skin-api';
import { cleanBuild, roleKey } from '../../derive.ts';
import { ix } from '../../app/model/index.ts';
import { defineService } from '../../app/register/services.ts';
import type { BuildService, BuildState, BuiltSong, Take } from '../../app/services/build.ts';
import { useDesk } from '../../app/store/desk.ts';
import { rendered } from './generate.ts';
import { yue2Params } from './score.ts';

const FPS = 25, KEY = 'build', KNOWN = 8, POLL_MS = 1500;
/** What the page planned a session for: its sections in order, the words each had then, the score's seed, and for
 *  each section the place in the server's arrangement of the occurrence that sings it. A section's takes run from the
 *  occurrence after the one before it to its own, so the score's unsung parts between them (an intro, an interlude)
 *  are built with the section they lead into. */
interface Known { sections: string[]; words: { [section: string]: string }; seed: number; ends: number[] }
interface Saved { known: { [session: string]: Known }; songs: BuiltSong[] }

const saved = skinStorage.get<Saved>(KEY, { known: {}, songs: [] });
const store = () => skinStorage.set(KEY, saved);
const live = new Map<string, Yue2BuildSession>();
const looks = new Map<string, string>();
/** Takes asked for and not yet listed by the server as pending. */
const asking = new Map<string, { to: number; count: number }>();
const subs = new Set<() => void>();
let state: BuildState = { planning: false, sessions: {}, songs: saved.songs ?? [] };
let planRun = 0;

const say = (text: string) => useDesk.getState().showToast({ text });
const why = (e: unknown) => (e instanceof Error ? e.message : String(e));
const hash = (id: string) => { let h = 0; for (const c of id) h = (h * 31 + c.charCodeAt(0)) >>> 0; return h; };
const labelOf = (section: string) => section.replace(/#1$/, '').replace('#', ' ');
/** The section whose takes end at occurrence `to`. */
const sectionAt = (k: Known, to: number): string | undefined => k.sections[k.ends.findIndex(e => e >= to)];

function tell(): void {
  const sessions: BuildState['sessions'] = {};
  for (const [id, k] of Object.entries(saved.known)) {
    if (!Array.isArray(k.ends)) continue;
    const s = live.get(id), takes: { [section: string]: Take[] } = {};
    const add = (sec: string | undefined, t: Take) => { if (sec) (takes[sec] ??= []).push(t); };
    for (const t of s?.takes ?? []) {
      if (t.cropOf) continue;
      const start = t.prefix ?? t.starts[t.from] ?? 0;
      add(sectionAt(k, t.to), { id: t.id, ready: true, hue: hash(t.id) % 360, dur: Math.max(1, Math.round((t.frames - start) / FPS)), w: hash(t.id), words: k.words[sectionAt(k, t.to) ?? ''] ?? '', note: t.planNote ? 'followed the score' : '' });
    }
    const busy = [...(s?.pending ?? []), ...(asking.has(id) ? [asking.get(id)!] : [])];
    for (const p of busy) for (let i = 0; i < p.count; i++) add(sectionAt(k, p.to), { id: `${id}:busy:${p.to}:${i}`, ready: false, hue: 200, dur: 20, w: i + 1, words: '', note: '' });
    const cur = looks.get(id);
    sessions[id] = { seed: k.seed, takes, ...(cur ? { cur } : {}) };
  }
  state = { ...state, sessions };
  subs.forEach(f => f());
}
function put(s: Yue2BuildSession): Yue2BuildSession { live.set(s.id, s); asking.delete(s.id); tell(); return s; }

const polling = new Set<string>();
/** Reads the session again while it renders takes, so each lands on the board when the server has it. */
function poll(id: string): void {
  if (polling.has(id)) return;
  polling.add(id);
  const tick = async () => {
    try { if ((put(await yue2.buildGet(id))).pending.length) { setTimeout(tick, POLL_MS); return; } } catch { /* gone or offline: stop */ }
    polling.delete(id);
  };
  setTimeout(tick, POLL_MS);
}

/** The desk's record of the build (the keeps), by the record's role. */
const BUILD = roleKey(ix, 'build') ?? '';
const keptOnDesk = () => cleanBuild(useDesk.getState().desk.state[BUILD]).kept;

/** Brings the server's keeps in line with `want`, the takes kept for the first sections in order. */
async function chain(id: string, want: string[]): Promise<Yue2BuildSession> {
  let s = live.get(id) ?? await yue2.buildGet(id);
  let p = 0;
  while (p < s.kept.length && p < want.length && s.kept[p] === want[p]) p++;
  if (p < s.kept.length) s = await yue2.buildUndo(id, s.revision, s.takes.find(t => t.id === s.kept[p])?.from ?? p);
  for (const take of want.slice(p)) s = await yue2.buildKeep(id, s.revision, take);
  return put(s);
}
/** The takes kept on the desk for the sections before `at`, or the first section with none. */
function keepsBefore(k: Known, at: number): string[] | { missing: string } {
  const kept = keptOnDesk(), want: string[] = [];
  for (const sec of k.sections.slice(0, at)) { const t = kept[sec]; if (!t) return { missing: sec }; want.push(t); }
  return want;
}

const build: BuildService = {
  state: () => state,
  subscribe(f) { subs.add(f); return () => { subs.delete(f); }; },
  plan(sections) {
    const run = ++planRun;
    state = { ...state, planning: true }; tell();
    return new Promise(done => void (async () => {
      try {
        const params = await yue2Params();
        /* a lead sheet pasted on the desk is the score, as in Classic; else the planner writes one */
        const pasted = typeof params.yue2Abc === 'string' && params.yue2Abc.trim() ? params.yue2Abc : '';
        const p = pasted ? { abc: pasted, seed: Number(params.seed) } : await yue2.generateScore({ ...params, randomSeed: true, seed: -1 } as never);
        if (run !== planRun) return;
        const desk = useDesk.getState().desk.vals as { [k: string]: unknown };
        let s = await yue2.buildStart({
          ...params, yue2Abc: p.abc, ...(pasted ? {} : { seed: p.seed }), randomSeed: false, yue2BatchSize: 1, yue2Variations: 1, batchSize: 1,
          /* Follow score and Plan strength, when set on the board (Classic's Condition strength and AR strength) */
          ...(typeof desk['yue.bcond'] === 'number' ? { yue2CfgScale: desk['yue.bcond'] } : {}),
          ...(typeof desk['yue.bar'] === 'number' ? { yue2Pick: { lmAdapterArScale: desk['yue.bar'] } } : {}),
        });
        if (run !== planRun) return;
        /* each lyric section is sung by one occurrence of the score, in order; the score's parts after the last sung one
           (its repeats with no words of their own, an outro) are left out, so the build ends where the lyrics do */
        const sung = s.arrangement.plan.map(o => s.arrangement.sections.find(x => x.id === o.section)?.lyricBlock ?? null);
        const ends = sections.map((_, i) => sung.indexOf(i));
        if (ends.some((e, i) => e < 0 || (i > 0 && e <= ends[i - 1]!))) {
          void yue2.buildDeleteAll(s.id).catch(() => undefined);
          throw new Error(`the score does not sing the ${sections.length} lyric sections in order. Plan again for a new score`);
        }
        const last = ends.at(-1)!;
        if (last < s.arrangement.plan.length - 1) {
          s = await yue2.buildPlan(s.id, s.revision, s.arrangement.plan.slice(0, last + 1).map(o => o.id), true);
          say(`The score ran on for ${sung.length - 1 - last} more sections after the lyrics; the build ends with the last one sung.`);
        }
        if (run !== planRun) return;
        const seed = Number.isFinite(p.seed) && p.seed >= 0 ? p.seed : 1;
        saved.known = Object.fromEntries([...Object.entries(saved.known).slice(-(KNOWN - 1)),
          [s.id, { sections: sections.map(x => x.id), words: Object.fromEntries(sections.map(x => [x.id, x.words])), seed, ends }]]);
        store();
        state = { ...state, planning: false };
        put(s);
        done({ session: s.id, seed });
      } catch (e) {
        if (run !== planRun) return;
        state = { ...state, planning: false }; tell();
        say(`Could not plan the build: ${why(e)}`);
      }
    })());
  },
  takes(session, section, words, n, ownChords) {
    void (async () => {
      const k = saved.known[session], at = k?.ends ? k.sections.indexOf(section) : -1;
      if (!k || at < 0) { say('This section came after the plan. Re-plan to build it.'); return; }
      const want = keepsBefore(k, at);
      if ('missing' in want) { say(`Keep a take of ${labelOf(want.missing)} first: YuE2 builds each section on the one before it.`); return; }
      if (words !== k.words[section]) say('These takes sing the words the build was planned with. Re-plan to sing the new ones.');
      asking.set(session, { to: k.ends[at]!, count: n }); tell();
      try {
        const s = await chain(session, want);
        put(await yue2.buildGenerate(session, s.revision, k.ends[at]!, n, undefined, ownChords));
        poll(session);
      } catch (e) { asking.delete(session); tell(); say(`No takes: ${why(e)}`); }
    })();
  },
  look(session, section) { if (looks.get(session) !== section) { looks.set(session, section); tell(); } },
  render(session, song) {
    return new Promise(done => void (async () => {
      try {
        const k = saved.known[session], s0 = live.get(session) ?? await yue2.buildGet(session);
        const at = song.takes.map(t => s0.takes.find(x => x.id === t)?.to);
        if (!k?.ends || at.some((x, i) => x !== k.ends[i])) { say('YuE2 renders a build from its first section on: keep a take of every section up to the last one kept.'); return; }
        const s = await chain(session, song.takes);
        const queued = await generateIntent({
          kind: 'create', compose: {},
          params: { ...s.params, ...(s.params.title ? {} : { title: song.title }), yue2Build: { session }, yue2BatchSize: 1, yue2Variations: 1, batchSize: 1, randomSeed: true },
        });
        const made = await rendered(queued);
        const built: BuiltSong = { id: made.id, title: made.title || song.title, style: song.style, dur: Math.round(made.duration) || song.dur, hue: hash(made.id) % 360, sections: song.takes.length, withdrawn: false, engine: song.engine };
        saved.songs = [built, ...(saved.songs ?? []).filter(x => x.id !== made.id)].slice(0, 64); store();
        state = { ...state, songs: saved.songs }; tell();
        done({ song: made.id });
      } catch (e) { say(`The build did not render: ${why(e)}`); }
    })());
  },
  withdraw(song, out) {
    if (!state.songs.some(s => s.id === song && s.withdrawn !== out)) return;
    saved.songs = state.songs.map(s => (s.id === song ? { ...s, withdrawn: out } : s)); store();
    state = { ...state, songs: saved.songs }; tell();
  },
};

export function registerBuild(): void {
  defineService('build', build);
  /* the sessions this page planned, as the server holds them now (takes that landed while the page was closed) */
  for (const id of Object.keys(saved.known)) void yue2.buildGet(id).then(s => { put(s); if (s.pending.length) poll(id); }, () => undefined);
}
