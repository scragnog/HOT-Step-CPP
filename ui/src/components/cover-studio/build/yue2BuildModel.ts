// yue2BuildModel.ts - the Build-by-section model: session state, plan/crop/
// lyric helpers and the server-command hook. Split out of Yue2Build.tsx so that
// file exports components only (react-refresh/only-export-components).

import { useMutation, useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { queryClient } from '@/queries/client';
import { snapshotOptions } from '@/queries/cover-lyrics/reads';
import { withKeyId } from '@/queries/keys';
import { pollWhile } from '@/queries/contract';
import { yue2CoverApi, type Yue2BuildSession, type Yue2BuildTake } from '@/services/yue2CoverApi';
import { lyricBlockRanges } from '@/utils/abc/abcSections';
import { persist, restore, transposeKey } from '@/components/cover-studio/source/coverStudioUtils';
import { errorMessage } from '@/utils/format/errorMessage';

/** Codec frames per second: takes, crops and seeds are all in frames. */
export const FPS = 25;
// A take plays from this long before its first section, so the join is heard.
export const LEAD_IN = 4;

const savedBuildListeners = new Set<(id: string) => void>();
/** Mounted Cover Studios subscribe here so a Save that finishes after they
 *  were rebuilt (the user left and came back) still clears the build. */
export function onBuildSaved(listener: (id: string) => void) {
  savedBuildListeners.add(listener);
  return () => { savedBuildListeners.delete(listener); };
}
/** A Save song finished: forget build `id`, unless a newer build has replaced it.
 *  Lives outside the component because the Save outlives it. */
export function finishSavedBuild(id: string): boolean {
  if (restore<string>('buildSessionId', '') !== id) return false;
  persist('buildSessionId', '');
  savedBuildListeners.forEach(l => l(id));
  return true;
}

/** The build's own caption, read from its params the way a render reads it (yue2/generate.ts). */
export const buildCaption = (params: Record<string, unknown> | undefined) =>
  String(params?.prompt || params?.songDescription || params?.caption || params?.style || '');
/** The caption a Generate sends: none while the field still shows the build's, so the takes inherit it. */
export const submittedCaption = (shown: string, original: string) => (shown.trim() === original.trim() ? '' : shown.trim());

/** The cover settings the Build page's row edits: params.yue2Cover's voices,
 *  tempo, keyShift and cfgScale, and the Cover AR strength. */
export interface BuildSettings { voices: 'vocal' | 'both'; tempo: 'free' | 'source' | number; keyShift: number; cfgScale: number; arStrength: number }

/** The first section not yet built. */
export function buildNext(session: Yue2BuildSession | null): number {
  const spine = session?.takes.find(t => t.id === session.kept.at(-1));
  return spine ? spine.to + 1 : 0;
}

/** One occurrence of the output: a score section placed in the song. Kept ones are built and locked.
 *  `lyrics` is its own sung lines, when it has been given some. An improv has section -1 and
 *  `improv` bars: rests in the score, composed without it. */
export interface PlanItem { id: string; section: number; kept: boolean; lyrics?: string; improv?: number; octave?: number }

/** The vocal octave choices for an unbuilt section. */
export const VOCAL_OCTAVES = [{ value: -1, label: 'Vocal 8ve down' }, { value: 0, label: 'Vocal as written' }, { value: 1, label: 'Vocal 8ve up' }];
export const octaveTag = (octave?: number) => (octave ? ` · 8ve ${octave > 0 ? 'up' : 'down'}` : '');

/** The bar counts the Improv button offers. */
export const IMPROV_BARS = [2, 4, 8, 16];
export const IMPROV_COLOUR = '#a855f7';

/** The output in order. Before a session exists it is empty: the song is built up from the source bar. */
export function planItems(session: Yue2BuildSession | null): PlanItem[] {
  const built = buildNext(session);
  if (!session) return [];
  const { sections, plan } = session.arrangement;
  return plan.map((o, i) => ({ id: o.id, section: sections.findIndex(s => s.id === o.section), kept: i < built,
    ...(o.lyrics === undefined ? {} : { lyrics: o.lyrics }), ...(o.section === 'improv' ? { improv: o.bars } : {}), ...(o.octave ? { octave: o.octave } : {}) }));
}

/** The ids `POST /build/:id/plan` takes for the unbuilt part of the output after `edit`. */
export function editedPlan(items: PlanItem[], next: number,
  edit: { add: number } | { improv: number } | { remove: string } | { move: string; by: -1 | 1 }): string[] {
  const upcoming = items.slice(next).map(i => i.id);
  if ('add' in edit) return [...upcoming, `s${edit.add}`];
  if ('improv' in edit) return [...upcoming, `improv:${edit.improv}`];
  if ('remove' in edit) return upcoming.filter(id => id !== edit.remove);
  const at = upcoming.indexOf(edit.move), to = at + edit.by;
  if (at < 0 || to < 0 || to >= upcoming.length) return upcoming;
  [upcoming[at], upcoming[to]] = [upcoming[to], upcoming[at]];
  return upcoming;
}

/** The lyric block an occurrence sings, as text. A session pairs sections with the sung (non-empty) blocks. */
export function occurrenceLyrics(lyrics: string, session: Yue2BuildSession | null, item: PlanItem): string {
  const ranges = lyricBlockRanges(lyrics);
  if (!session) { const r = ranges[item.section]; return r ? lyrics.slice(r.start, r.end).trim() : ''; }
  const sung = ranges.filter(r => lyrics.slice(r.start, r.end).replace(/^[^\n]*/, '').trim());
  const r = sung[session.arrangement.sections[item.section]?.lyricBlock ?? -1];
  return r ? lyrics.slice(r.start, r.end).trim() : '';
}

/** The lines an occurrence sings, without its tag: its own, else its block's. Null for an unsung section. */
export function occurrenceLines(lyrics: string, session: Yue2BuildSession | null, item: PlanItem): string | null {
  const block = occurrenceLyrics(lyrics, session, item);
  if (!block) return null;
  return item.lyrics ?? (/^\[[^\]\n]*\]/.test(block) ? block.replace(/^[^\n]*\n?/, '') : block).trim();
}

/** The lyric edits a Generate applies first: the drafts that differ from what their occurrence sings now. */
export function pendingLyrics(drafts: Record<string, string>, current: Record<string, string | null>): Record<string, string> {
  return Object.fromEntries(Object.entries(drafts).filter(([id, text]) => id in current && current[id] !== null && text.trim() !== current[id]!.trim()));
}

/** Whether a take can be kept now: it resumed the kept build, at the current revision, and composed the planned occurrences. */
export function keepable(session: Yue2BuildSession, take: Yue2BuildTake): boolean {
  const next = buildNext(session);
  const want = session.arrangement.plan.slice(next, take.to + 1).map(o => o.id);
  return take.revision === session.revision && take.parent === (session.kept.at(-1) ?? null) && take.from === next
    && want.length === take.occurrences.length && want.every((id, i) => id === take.occurrences[i]);
}

/** Codec frames a take resumed: its new part starts here. */
export const takePrefix = (take: Yue2BuildTake) => take.prefix ?? take.starts[take.from] ?? 0;

/** Where a cut at `frame` falls in `take` (as the server's cropPlan reads it): the occurrence,
 *  and whether it is inside it, so the user must say whether the next take composes it again.
 *  Past `to` it is the section the take ran on into. */
export function cropPoint(take: Yue2BuildTake, frame: number): { occurrence: number; inside: boolean } {
  let k = take.from;
  for (let i = take.from + 1; i <= Math.min(take.to + 1, take.starts.length - 1); i++) {
    const at = take.starts[i];
    if (at != null && at <= frame) k = i;
  }
  return { occurrence: k, inside: take.starts[k] !== frame };
}

/** A crop set on a take before it is kept, in seconds on the song's clock. `in` (first-section takes only)
 *  is where the saved song starts, faded in; `out` cuts the take there; null leaves that end alone.
 *  `mode` answers cropPoint's question when `out` falls inside a section. */
export interface TakeCrop { in: number | null; out: number | null; mode: 'regenerate' | 'advance' | null }

/** The seconds a take's crop handles may reach: `in` from the top to a second before the end,
 *  `out` inside the part the take composed. */
export function cropLimits(take: Yue2BuildTake): { inMax: number; outMin: number; end: number } {
  const end = take.frames / FPS;
  return { inMax: take.from === 0 ? end - 1 : 0, outMin: (takePrefix(take) + 1) / FPS, end };
}

/** `crop` with one edge moved to `at` seconds, kept in its limits and a second clear of the other edge.
 *  An edge dragged back to its end of the take is no crop (null). */
export function moveCropEdge(take: Yue2BuildTake, crop: TakeCrop, edge: 'in' | 'out', at: number): TakeCrop {
  const { inMax, outMin, end } = cropLimits(take);
  const snap = (t: number) => Math.round(t * FPS) / FPS;
  if (edge === 'in') {
    if (inMax <= 0) return crop;
    const t = snap(Math.min(inMax, (crop.out ?? end) - 1, Math.max(0, at)));
    return { ...crop, in: t <= 0 ? null : t };
  }
  const t = snap(Math.max(outMin, (crop.in ?? 0) + 1, Math.min(end, at)));
  return { ...crop, out: t >= end ? null : t, mode: null };
}

/** Whether a crop's out point falls inside a section the take composed, or inside the one it ran on into,
 *  so it needs a mode before it can be kept. */
export function cropNeedsMode(take: Yue2BuildTake, crop: TakeCrop): boolean {
  return crop.out !== null && cropPoint(take, Math.round(crop.out * FPS)).inside;
}

/** What 'advance' does for a cut inside `name`: move on to `following`, or, with nothing after it,
 *  end the song only when the plan ends there; an open plan carries on from the cut. */
export const advanceLabel = (name: string, following: string | null, finished: boolean) =>
  following ? `moves on to ${following}` : finished ? `keeps ${name} cut short and ends the song` : `keeps ${name} cut short; the next section you add starts at the cut`;

/** Where an Apply goes: the loaded session, a draft when there is no session at all, or
 *  nowhere while a saved session is still loading (or failed to), so it cannot be lost to a draft. */
export const lyricsTarget = (sessionId: string, live: unknown): 'session' | 'draft' | 'loading' =>
  live ? 'session' : sessionId ? 'loading' : 'draft';

/** A saved draft's text if it was written for `source`, else null (follow Prepare). */
export const draftText = (draft: { source: string; text: string } | null, source: string): string | null =>
  draft?.source === source ? draft.text : null;

/** The build's own lyrics before a session exists: null follows Prepare. */
export interface BuildLyricsDraft { text: string | null; set: (text: string | null) => void }

/** A Build-by-section session kept on the server, polled while takes render.
 *  Every change names the revision the page saw, so a stale page is refused. */
export function useYue2Build(token: string | null, sessionId: string, setSessionId: (id: string) => void, draft: BuildLyricsDraft) {
  const options = snapshotOptions<Yue2BuildSession>('cover', `/yue2-cover/build/${sessionId}`);
  const snapshot = useQuery({ ...options, enabled: !!token && !!sessionId, refetchInterval: pollWhile<Yue2BuildSession>(s => !s || s.pending.length > 0 || s.preview?.status === 'rendering') });
  const session = sessionId ? snapshot.data ?? null : null;
  const [error, setError] = useState('');
  const live = session && session.id === sessionId ? session : null;

  /** Every command ends with the session's new snapshot: seed it under the new session's pathname id (not the bare id),
   *  keeping this query's scope, and clear the error line. */
  const commit = (next: Yue2BuildSession) => {
    const key = withKeyId(options.queryKey, `/yue2-cover/build/${next.id}`);
    queryClient.setQueryData<Yue2BuildSession>(key, previous =>
      previous && previous.revision > next.revision ? previous : next);
    setError('');
  };
  /** The error line is the sole notifier (the commands are silent): show it, and re-read what the server still holds. */
  const fail = (err: unknown) => { setError(errorMessage(err)); void snapshot.refetch(); };

  // One mutation per command; they share commit/fail because every one returns the session's new snapshot.
  const generateMut = useMutation({
    mutationFn: async (v: { params: Record<string, unknown>; to: number; count: number; caption: string; lyrics: Record<string, string>; newChords: boolean }) => {
      let started = live;
      if (!started) { started = await yue2CoverApi.buildStart(v.params, draft.text ?? undefined); setSessionId(started.id); }
      if (Object.keys(v.lyrics).length) started = await yue2CoverApi.buildOccurrenceLyrics(started.id, started.revision, v.lyrics);
      return yue2CoverApi.buildGenerate(started.id, started.revision, v.to, v.count, v.caption || undefined, v.newChords);
    },
    onSuccess: commit, onError: fail,
  });
  const occurrenceLyricsMut = useMutation({
    mutationFn: (v: { edits: Record<string, string | null> }) => yue2CoverApi.buildOccurrenceLyrics(live!.id, live!.revision, v.edits),
    onSuccess: commit, onError: fail,
  });
  const occurrenceOctaveMut = useMutation({
    mutationFn: (v: { edits: Record<string, number> }) => yue2CoverApi.buildOccurrenceOctave(live!.id, live!.revision, v.edits),
    onSuccess: commit, onError: fail,
  });
  const settingsMut = useMutation({
    mutationFn: (v: { settings: Record<string, unknown> }) => yue2CoverApi.buildSettings(live!.id, live!.revision, v.settings),
    onSuccess: commit, onError: fail,
  });
  const planMut = useMutation({
    mutationFn: async (v: { params: Record<string, unknown>; upcoming: string[]; finished: boolean }) => {
      let started = live;
      if (!started) { started = await yue2CoverApi.buildStart(v.params, draft.text ?? undefined); setSessionId(started.id); }
      return yue2CoverApi.buildPlan(started.id, started.revision, v.upcoming, v.finished);
    },
    onSuccess: commit, onError: fail,
  });
  const keepMut = useMutation({
    mutationFn: async (v: { take: string; crop?: TakeCrop; count?: number }) => {
      const kept = live!.takes.find(t => t.id === v.take);
      let next = await yue2CoverApi.buildKeep(live!.id, live!.revision, v.take);
      if (v.crop?.out != null) next = await yue2CoverApi.buildCrop(next.id, next.revision, v.take, Math.round(v.crop.out * FPS), v.crop.mode ?? undefined);
      if (v.crop?.in != null) next = await yue2CoverApi.buildTrim(next.id, next.revision, v.take, v.crop.in);
      // Not for a cut in the section the take ran on into: that section may not be planned yet.
      if (v.count && kept && v.crop?.out != null && v.crop.mode === 'regenerate' && cropPoint(kept, Math.round(v.crop.out * FPS)).occurrence <= kept.to) next = await yue2CoverApi.buildGenerate(next.id, next.revision, kept.to, v.count, kept.caption || undefined);
      return next;
    },
    onSuccess: commit, onError: fail,
  });
  const previewMut = useMutation({ mutationFn: () => yue2CoverApi.buildPreview(live!.id), onSuccess: commit, onError: fail });
  const trimMut = useMutation({
    mutationFn: (v: { take: string; seconds: number | null }) => yue2CoverApi.buildTrim(live!.id, live!.revision, v.take, v.seconds),
    onSuccess: commit, onError: fail,
  });
  const undoMut = useMutation({
    mutationFn: (v: { section?: number }) => yue2CoverApi.buildUndo(live!.id, live!.revision, v.section),
    onSuccess: commit, onError: fail,
  });
  const removeMut = useMutation({
    mutationFn: (take: string) => yue2CoverApi.buildDelete(live!.id, live!.revision, take),
    onSuccess: commit, onError: fail,
  });
  const cancelMut = useMutation({ mutationFn: () => yue2CoverApi.buildCancel(live!.id), onSuccess: commit, onError: fail });
  const cropMut = useMutation({
    mutationFn: (v: { take: string; frame: number | null; mode?: 'regenerate' | 'advance' }) => yue2CoverApi.buildCrop(live!.id, live!.revision, v.take, v.frame, v.mode),
    onSuccess: commit, onError: fail,
  });
  const applyLyricsMut = useMutation({
    mutationFn: async (text: string): Promise<{ session?: Yue2BuildSession }> => {
      if (live) return { session: await yue2CoverApi.buildLyrics(live.id, live.revision, text) };
      await yue2CoverApi.buildLyricsCheck(text); draft.set(text); return {};
    },
    onSuccess: r => { if (r.session) commit(r.session); else setError(''); },
    onError: fail,
  });

  const deleteBuildMut = useMutation({
    mutationFn: () => yue2CoverApi.buildDeleteAll(live!.id),
    onSuccess: () => { setSessionId(''); setError(''); },
    onError: fail,
  });

  const busy = [generateMut, occurrenceLyricsMut, occurrenceOctaveMut, settingsMut, planMut, keepMut, previewMut, trimMut, undoMut, removeMut, cancelMut, cropMut, applyLyricsMut, deleteBuildMut]
    .some(m => m.isPending);
  return {
    session: live, loading: lyricsTarget(sessionId, live) === 'loading', error: error || snapshot.error?.message || '', busy,
    /** Generates takes, starting the session from `params` if there is none. A non-empty
     *  `caption` is these takes' own; `lyrics` (occurrence id to lines) is applied first. */
    generate: (params: Record<string, unknown>, to: number, count: number, caption: string, lyrics: Record<string, string> = {}, newChords = false) =>
      generateMut.mutateAsync({ params, to, count, caption, lyrics, newChords }).catch(() => null),
    /** Gives unbuilt occurrences their own lines, or (null) the build's again. */
    occurrenceLyrics: (edits: Record<string, string | null>) => { void occurrenceLyricsMut.mutateAsync({ edits }).catch(() => null); },
    /** Moves unbuilt occurrences' vocal line an octave (-1, 1) or back to the score's (0). */
    occurrenceOctave: (edits: Record<string, number>) => { void occurrenceOctaveMut.mutateAsync({ edits }).catch(() => null); },
    /** Applies new cover settings to the session (before its first keep). */
    settings: (settings: Record<string, unknown>) => settingsMut.mutateAsync({ settings }).catch(() => null),
    /** Replaces the unbuilt part of the output, starting the session from `params` if there is none. */
    plan: (params: Record<string, unknown>, upcoming: string[], finished: boolean) => { void planMut.mutateAsync({ params, upcoming, finished }).catch(() => null); },
    /** Keeps a take, then applies the crop set on it: the out point cuts the kept take, the in point starts the saved song later.
     *  With `count`, a 'regenerate' cut then queues that many takes composing from the cut to the take's end, with its caption. */
    keep: (take: string, crop?: TakeCrop, count?: number) => { void keepMut.mutateAsync({ take, ...(crop ? { crop } : {}), ...(count ? { count } : {}) }).catch(() => null); },
    /** Renders everything kept so far once, for Play build. */
    preview: () => { void previewMut.mutateAsync().catch(() => null); },
    /** Where Save song starts the song: seconds into a first-section take, or null for the top. */
    trim: (take: string, seconds: number | null) => { void trimMut.mutateAsync({ take, seconds }).catch(() => null); },
    undo: (section?: number) => { void undoMut.mutateAsync({ ...(section === undefined ? {} : { section }) }).catch(() => null); },
    remove: (take: string) => { void removeMut.mutateAsync(take).catch(() => null); },
    cancel: () => { void cancelMut.mutateAsync().catch(() => null); },
    /** Cuts the last kept take at codec frame `frame`, or restores it (null). The take rows' crop goes through keep. */
    crop: (take: string, frame: number | null, mode?: 'regenerate' | 'advance') => { void cropMut.mutateAsync({ take, frame, ...(mode ? { mode } : {}) }).catch(() => null); },
    /** Applies the build's lyrics: to the session, or to the draft the first session starts from.
     *  True once the server (or, before a session, its validation) accepted them. */
    applyLyrics: async (text: string) => {
      const target = lyricsTarget(sessionId, live);
      if (target === 'loading') { setError('This build is still loading; try again once it has.'); return false; }
      return !!(await applyLyricsMut.mutateAsync(text).catch(() => null));
    },
    startOver: () => { setSessionId(''); setError(''); },
    /** Deletes the build on the server (refused while takes render), then returns to the empty state. */
    deleteBuild: async () => { await deleteBuildMut.mutateAsync().catch(() => null); },
  };
}

/** "vocal melody only, free tempo, source key, condition strength 1, AR strength 0.6" */
export function settingsSummary(s: BuildSettings, keyLabel: string, cover = true): string {
  if (!cover) return `condition strength ${s.cfgScale}, AR strength ${s.arStrength}`;
  const tempo = typeof s.tempo === 'number' ? `${s.tempo} BPM` : s.tempo === 'free' ? 'free tempo' : 'source tempo';
  const key = s.keyShift === 0 ? 'source key' : `${s.keyShift > 0 ? '+' : ''}${s.keyShift} st${keyLabel ? ` (${transposeKey(keyLabel, s.keyShift)})` : ''}`;
  return [s.voices === 'vocal' ? 'vocal melody only' : 'vocal + instrumental line', tempo, key,
    `condition strength ${s.cfgScale}`, `AR strength ${s.arStrength}`].join(', ');
}

