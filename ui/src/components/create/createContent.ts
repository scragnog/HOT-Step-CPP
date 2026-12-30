// createContent.ts — Create's per-song content as request fields. Shared by
// CreatePanel's Generate and by resuming a saved draft, so a resumed draft
// produces the same request the form would.
import type { GenerationParams } from '@/types';
import type { Yue2Continuation } from '../../../../server/src/contracts/yue2Continuation';

export interface CreateContent {
  caption: string; lyrics: string; negativePrompt: string; instrumental: boolean;
  loraTrigger: string; beatIntro: boolean; introBars: number;
  title: string; artist: string; subject: string;
  bpm: number; keyScale: string; timeSignature: string; duration: number; vocalLanguage: string;
  sourceLatentUrl: string;
  yue2Continuation?: Yue2Continuation;
}

/** Edit restores per-song source state separately from shared YuE2 controls. */
export function createYue2Replay(saved: Record<string, unknown>): {
  continuation: Yue2Continuation | undefined; shared: Record<string, unknown>;
} {
  return {
    continuation: saved.yue2Continuation as Yue2Continuation | undefined,
    shared: Object.fromEntries(Object.entries(saved).filter(([key]) => key.startsWith('yue2')
      && !['yue2', 'yue2Request', 'yue2Adapters', 'yue2Continuation', 'yue2Build', 'yue2Cover', 'yue2Renderer', 'yue2Flash'].includes(key))),
  };
}

/** The adapter picks and strengths a saved YuE2 song was rendered with, as the
 *  selection `selectModels` takes (the keys the adapter dropdown commits).
 *  Reuse restored every other control but dropped `yue2Adapters`, so a reused
 *  song rendered with whatever adapter and Planner/Composer strength happened
 *  to be loaded. Only halves the song actually used are returned; an omitted
 *  slot is left alone server-side. null = nothing to restore. */
export function createYue2AdapterSelection(saved: Record<string, unknown>): Record<string, string> | null {
  const halves = saved.yue2Adapters as Record<string, { path?: unknown; scales?: Record<string, unknown> } | undefined> | undefined;
  if (!halves || typeof halves !== 'object') return null;
  const dials: Array<[string, string]> = [['global', 'Scale'], ['attn', 'ScaleAttn'], ['mlp', 'ScaleMlp'],
    ['early', 'ScaleEarly'], ['mid', 'ScaleMid'], ['late', 'ScaleLate'], ['plan', 'ScalePlan'], ['rebase', 'Rebase']];
  const out: Record<string, string> = {};
  for (const [slot, Slot] of [['ar', 'Ar'], ['nar', 'Nar']] as const) {
    const half = halves[slot];
    if (!half || typeof half.path !== 'string' || !half.path) continue;
    out[`lmAdapter${Slot}`] = half.path;
    for (const [key, suffix] of dials) {
      const v = half.scales?.[key];
      // '' = follow the master (Planner strength unset).
      if (typeof v === 'number' && Number.isFinite(v)) out[`lmAdapter${Slot}${suffix}`] = String(v);
      else if (key === 'plan') out[`lmAdapter${Slot}${suffix}`] = '';
    }
  }
  return Object.keys(out).length ? out : null;
}

/** The folder to scan so a restored adapter shows up in the picker: the common
 *  parent of every picked adapter file that is missing from `known` (the
 *  catalogue's adapter list). null when all picks are already listed. */
export function missingYue2AdapterFolder(selection: Record<string, string>, known: readonly string[]): string | null {
  const missing = [selection.lmAdapterAr, selection.lmAdapterNar]
    .filter((p): p is string => typeof p === 'string' && p.length > 0 && !known.includes(p));
  if (!missing.length) return null;
  const sep = missing[0].includes('/') ? '/' : '\\';
  const dirs = missing.map(p => p.split(sep).slice(0, -1));
  let common = dirs[0];
  for (const d of dirs.slice(1)) {
    let i = 0;
    while (i < common.length && i < d.length && common[i] === d[i]) i++;
    common = common.slice(0, i);
  }
  const folder = common.join(sep);
  return folder.length > 0 ? folder : null;
}

/** LoRA trigger word prepended (unless already typed), beat intro/outro request appended. */
export function composeCaption(base: string, loraTrigger: string, beatIntro: boolean, introBars: number): string {
  const trigger = loraTrigger.trim();
  const start = base.trimStart();
  const hasTrigger = trigger.length > 0
    && start.slice(0, trigger.length).toLowerCase() === trigger.toLowerCase()
    && (start.length === trigger.length || /[,\s]/.test(start[trigger.length]));
  const loraText = trigger && !hasTrigger ? `${trigger}, ` : '';
  const beat = `with a clean ${introBars}-bar percussive intro and outro for DJ mixing`;
  const beatText = beatIntro && !base.toLowerCase().includes(beat.toLowerCase()) ? `, ${beat}` : '';
  return `${loraText}${base}${beatText}`;
}

/** The content part of a Create request. `resolvedCaption`/`resolvedLyrics`
 *  are the wildcard-expanded texts when auto-expand ran. */
export function createContentParams(c: CreateContent, opts: { mm3Mode: boolean; yue2Active?: boolean; durationMax?: number; resolvedCaption?: string; resolvedLyrics?: string }): Partial<GenerationParams> {
  const params: Partial<GenerationParams> = {
    caption: composeCaption(opts.resolvedCaption ?? c.caption, opts.yue2Active ? '' : c.loraTrigger, c.beatIntro, c.introBars),
    lyrics: c.instrumental ? '[Instrumental]' : (opts.resolvedLyrics ?? c.lyrics),
    ...(c.negativePrompt.trim() ? { negative_prompt: c.negativePrompt.trim() } : {}),
    instrumental: c.instrumental,
    bpm: c.bpm, keyScale: c.keyScale, timeSignature: c.timeSignature, vocalLanguage: c.vocalLanguage,
    // MM3 has no length input — a duration there is a frame cap that can only
    // truncate the planner's own ending, so every MM3 render is auto. The
    // control is hidden in MM3 mode (MetadataSection), and this stops the
    // persisted ACE value riding along behind it. The backend enforces the
    // same thing, so a stale row or a direct API call cannot reinstate a cap.
    // YuE2 hides the control too (duration.editable: false) and its backend
    // trims to any duration it is sent, so it gets -1 for the same reason.
    duration: opts.mm3Mode || opts.yue2Active ? -1 : c.duration > 0
      ? Math.min(c.duration, opts.durationMax ?? Infinity) : c.duration,
    // vocalGender is deliberately NOT sent: neither backend has a wire field
    // for it. It reaches the model only by being written into the caption's
    // Vocal Details section by Mm3ComposeButton, and the caption is what
    // travels. Adding it to the request would create another dead knob.
    taskType: 'text2music',
  };
  // Optional song info fields — only include if populated
  if (c.title.trim()) params.title = c.title.trim();
  if (c.artist.trim()) params.artist = c.artist.trim();
  if (c.subject.trim()) params.subject = c.subject.trim();
  if (c.sourceLatentUrl) params.sourceLatentUrl = c.sourceLatentUrl;
  if (opts.yue2Active && c.yue2Continuation) Object.assign(params, { yue2Continuation: c.yue2Continuation });
  return params;
}

/** A saved Create draft's fields, read with the form's own defaults. */
export function createContentFromDraft(fields: Record<string, unknown>): CreateContent {
  const get = <T>(key: string, fallback: T): T => (Object.hasOwn(fields, key) ? fields[key] : fallback) as T;
  return {
    caption: get('hs-caption', ''), lyrics: get('hs-lyrics', ''), negativePrompt: get('hs-negative-prompt', ''),
    instrumental: get('hs-instrumental', false), loraTrigger: get('hs-lora-trigger', ''),
    beatIntro: get('hs-beat-intro', false), introBars: get('hs-intro-bars', 2),
    title: get('hs-title', ''), artist: get('hs-artist', ''), subject: get('hs-subject', ''),
    bpm: get('hs-bpm', 0), keyScale: get('hs-keyScale', ''), timeSignature: get('hs-timeSignature', ''),
    duration: get('hs-duration', -1), vocalLanguage: get('hs-vocalLanguage', 'en'),
    sourceLatentUrl: get('hs-sourceLatentUrl', ''),
  };
}

/** A Create draft resumes only on the backend it was saved with: its duration,
 *  caption and request rules depend on it, and switching the active backend is
 *  an app-wide setting a draft load must not change. '' accepts the draft. */
export function createDraftBackendRefusal(body: { backendId?: string }, activeBackendId: string | null | undefined,
  nameOf: (backendId: string) => string): string {
  if (!body.backendId || body.backendId === activeBackendId) return '';
  const name = nameOf(body.backendId);
  return `This draft was saved for ${name}. Switch the backend to ${name} to load it.`;
}

/** Apply an accepted Create draft through the same persisted keys the form reads. */
export function applyCreateDraft(body: { fields: Record<string, unknown> }, write: (key: string, value: unknown) => void): void {
  for (const [key, value] of Object.entries(body.fields)) if (key.startsWith('hs-')) write(key, value);
}

/** A refusal check that reads the active backend when it runs, which is after
 *  a draft's fetch finishes, so a backend switched mid-load is the one checked. */
export function liveBackendRefusal(activeBackendId: () => string | null | undefined, nameOf: (backendId: string) => string) {
  return (body: { backendId?: string }) => createDraftBackendRefusal(body, activeBackendId(), nameOf);
}

/** The engine settings a saved song was rendered with, put back on the global
 *  bar: Create's Reuse and Cover Studio's reopen. Batch size and the backend's
 *  own knobs are the caller's. */
export function applySongEngineParams(saved: Record<string, any>, gp: any, yue2: boolean): void {
  // Engine params — full reproducibility
  if (saved.inferenceSteps) gp.setInferenceSteps(saved.inferenceSteps);
  if (saved.guidanceScale !== undefined) gp.setGuidanceScale(saved.guidanceScale);
  if (saved.cfgIntervalStart !== undefined) gp.setCfgIntervalStart(saved.cfgIntervalStart);
  if (saved.cfgIntervalEnd !== undefined) gp.setCfgIntervalEnd(saved.cfgIntervalEnd);
  if (saved.retakeSeed !== undefined) gp.setRetakeSeed(saved.retakeSeed);
  if (saved.retakeVariance !== undefined) gp.setRetakeVariance(saved.retakeVariance);
  if (saved.cfgCutoffRatio !== undefined) gp.setCfgCutoffRatio(saved.cfgCutoffRatio);
  if (saved.lmCfgCutoffRatio !== undefined) gp.setLmCfgCutoffRatio(saved.lmCfgCutoffRatio);
  if (saved.cacheRatio !== undefined) gp.setCacheRatio(saved.cacheRatio);
  // baseSeed (the typed seed) over the rendered one, so reusing variation
  // 2.1 does not shift the base by one and re-roll the wildcard expansion.
  if (yue2 && saved.seed !== undefined) gp.setSeed(saved.seed);
  else if (saved.baseSeed !== undefined) gp.setSeed(saved.baseSeed);
  else if (saved.seed !== undefined) gp.setSeed(saved.seed);
  if (yue2 && saved.seed !== undefined) gp.setRandomSeed(false);
  else if (saved.randomSeed !== undefined) gp.setRandomSeed(saved.randomSeed);
  if (saved.lmSeed !== undefined) gp.setLmSeed(saved.lmSeed);
  if (saved.lmSeedFollowsDit !== undefined) gp.setLmSeedFollowsDit(saved.lmSeedFollowsDit);
  if (saved.shift !== undefined) gp.setShift(saved.shift);
  if (saved.inferMethod) gp.setInferMethod(saved.inferMethod);
  if (saved.scheduler) gp.setScheduler(saved.scheduler);
  if (saved.guidanceMode) gp.setGuidanceMode(saved.guidanceMode);
  if (saved.useCotCaption !== undefined) gp.setUseCotCaption(saved.useCotCaption);
  if (saved.skipLm !== undefined) gp.setSkipLm(saved.skipLm);
  // Adapter
  if (saved.adapter || saved.loraPath) gp.setAdapter(saved.adapter || saved.loraPath);
  if (saved.adapterScale ?? saved.loraScale) gp.setAdapterScale(saved.adapterScale ?? saved.loraScale);
  if (saved.adapterGroupScales) gp.setAdapterGroupScales(saved.adapterGroupScales);
  if (saved.adapterMode) gp.setAdapterMode(saved.adapterMode);
  // Model selection
  if (saved.ditModel) gp.setDitModel(saved.ditModel);
  if (saved.lmModel) gp.setLmModel(saved.lmModel);
  if (saved.vaeModel) gp.setVaeModel(saved.vaeModel);
  // DCW
  if (saved.dcwEnabled !== undefined) gp.setDcwEnabled(saved.dcwEnabled);
  if (saved.dcwMode) gp.setDcwMode(saved.dcwMode);
  if (saved.dcwLowScaler !== undefined) gp.setDcwLowScaler(saved.dcwLowScaler);
  if (saved.dcwHighScaler !== undefined) gp.setDcwHighScaler(saved.dcwHighScaler);
  // Post-processing
  if (saved.postProcessingEnabled !== undefined) gp.setPostProcessingEnabled(saved.postProcessingEnabled);
  if (saved.masteringEnabled !== undefined) gp.setMasteringEnabled(saved.masteringEnabled);
  if (saved.masteringReference !== undefined) gp.setMasteringReference(saved.masteringReference);
  // Songs from before the dial, or rendered without a reference, carry no value: 1 is the old behaviour.
  gp.setTimbreReferenceStrength(typeof saved.timbreReferenceStrength === 'number' ? saved.timbreReferenceStrength : 1);
}
