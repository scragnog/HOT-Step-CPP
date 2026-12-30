import type { ReadOptions } from './httpClient';
// studioDraftMirror.ts — mirror a studio's autosaved fields into its own
// revisioned server draft (/api/studio-drafts), and load a saved draft back.
//
// Local storage stays the editing copy, saved on the same schedule as before;
// the server draft follows it after a short debounce. Each editor (one studio
// in one tab) keeps its own draft id and expected revision, so a second tab or
// another client can never be overwritten silently: a stale write gets 409 and
// the local edit is saved as a new draft instead. A saved (named) cover is the
// exception: it changes only on Save, so nothing autosaves beside it and its
// edits stay in this browser until then. The per-browser pointer only
// says which draft a newly opened editor starts from. A failed save keeps the
// edit local and retries on the next change. Loading a draft never starts a job.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { StudioDraftBody } from '../../../server/src/contracts/studioDrafts';
import { DRAFT_SOURCE_FIELDS, DRAFT_SOURCE_RESULT_FIELDS } from '../../../server/src/contracts/studioDraftFields';
import { studioDraftsApi, type StudioDraftDocument } from './studioDraftsApi';
import { HttpStatus } from './apiError';
import { readJson, writeJson } from '@/utils/storage/storageJson';
import { errorMessage } from '@/utils/format/errorMessage';

export interface DraftPointer { id: string; revision: number; saved: string }

interface NamedDraft extends DraftPointer {
  name: string;
  sourceFields: StudioDraftBody['fields'];
}
type StoredDraftPointer = DraftPointer & { named?: NamedDraft };

export interface DraftMirrorDeps {
  api: Pick<typeof studioDraftsApi, 'create' | 'update' | 'remove'>;
  pointer: { read(): StoredDraftPointer | null; write(value: StoredDraftPointer | null): void };
  onError(message: string): void;
  onNamedError?(message: string): void;
  onNamedChange?(draft: NamedDraft | null): void;
}

const statusOf = (err: unknown) => (err as { status?: number } | null)?.status;
const messageOf = (err: unknown) => errorMessage(err);

/** The field a named save writes the draft's name into, per studio. */
export function draftNameKey(studio: StudioDraftBody['studio']): string {
  return studio === 'cover' ? 'cover-studio-draftName' : 'hs-draftName';
}

export function studioDraftName(body: StudioDraftBody): string {
  const name = body.fields[draftNameKey(body.studio)];
  return typeof name === 'string' ? name.trim() : '';
}

function withoutName(body: StudioDraftBody): StudioDraftBody {
  const key = draftNameKey(body.studio);
  if (!Object.hasOwn(body.fields, key)) return body;
  const fields = { ...body.fields };
  delete fields[key];
  return { ...body, fields };
}

/** Cover fields that follow what is on screen (the open page and Prepare step)
 *  or are re-read from the score. Looking at a cover is not editing it. */
const VIEW_FIELDS = ['cover-studio-buildMode', 'cover-studio-prepareStep', 'cover-studio-scoreSections'];

function editsOf(serialized: string): string {
  const body = JSON.parse(serialized) as StudioDraftBody;
  const fields = { ...body.fields };
  for (const key of VIEW_FIELDS) delete fields[key];
  return JSON.stringify({ ...body, fields });
}

/** Whether the serialized form holds no edit against the saved one. */
function sameEdits(saved: string | undefined, next: string): boolean {
  return saved !== undefined && (saved === next || editsOf(saved) === editsOf(next));
}

/** Results of the old source that the server left out of a save. */
function omittedResults(sent: StudioDraftBody, stored: StudioDraftBody): string[] {
  return (DRAFT_SOURCE_RESULT_FIELDS[sent.studio] ?? [])
    .filter(key => Object.hasOwn(sent.fields, key) && !Object.hasOwn(stored.fields, key));
}

function draftSourceFields(body: StudioDraftBody): StudioDraftBody['fields'] {
  return Object.fromEntries((DRAFT_SOURCE_FIELDS[body.studio] ?? [])
    .filter(key => Object.hasOwn(body.fields, key)).map(key => [key, body.fields[key]]));
}

function withSavedEmptySource(body: StudioDraftBody, target: NamedDraft): StudioDraftBody {
  // Older drafts can omit a source field that the form defaults to an empty value.
  // Preserve its saved representation so the server sees the same source.
  const fields = { ...body.fields };
  for (const key of DRAFT_SOURCE_FIELDS[body.studio] ?? []) {
    if ((fields[key] ?? '') !== '' || (target.sourceFields[key] ?? '') !== '') continue;
    if (Object.hasOwn(target.sourceFields, key)) fields[key] = target.sourceFields[key];
    else delete fields[key];
  }
  return { ...body, fields };
}

function legacyNamedDraft(pointer: DraftPointer | null): NamedDraft | null {
  if (!pointer) return null;
  try {
    const body = JSON.parse(pointer.saved) as StudioDraftBody;
    const name = studioDraftName(body);
    return name ? { ...pointer, name, saved: JSON.stringify(withoutName(body)), sourceFields: draftSourceFields(body) } : null;
  } catch {
    return null;
  }
}

export function createDraftMirror(deps: DraftMirrorDeps) {
  const onNamedError = deps.onNamedError ?? deps.onError;
  // This editor's draft. Read once: another editor's later writes to the
  // shared pointer must not lend this one their revision.
  const stored = deps.pointer.read();
  let named = stored?.named ?? legacyNamedDraft(stored);
  let current: DraftPointer | null = stored && { id: stored.id, revision: stored.revision,
    saved: named?.id === stored.id ? named.saved : stored.saved };
  let pending: { body: StudioDraftBody } | null = null;
  let running: Promise<void> | null = null;
  let epoch = 0;
  let loadSeq = 0;
  let loadController: AbortController | null = null;
  let paused = false;
  let detachedForm: string | undefined;

  function cancelLoad() {
    loadSeq++;
    loadController?.abort();
    loadController = null;
  }

  function detach(body?: StudioDraftBody) {
    cancelLoad();
    epoch++;
    pending = null;
    if (current && deps.pointer.read()?.id === current.id) deps.pointer.write(null);
    current = null;
    detachedForm = body && JSON.stringify(withoutName(body));
    setNamed(null);
    deps.onError('');
    onNamedError('');
  }

  function persist() {
    if (current) deps.pointer.write(named ? { ...current, named } : current);
  }

  function setNamed(value: NamedDraft | null) {
    named = value;
    persist();
    deps.onNamedChange?.(value);
  }

  /** What the form is compared with to tell whether it holds edits. */
  const savedForm = (body: StudioDraftBody) =>
    body.studio === 'cover' && named ? named.saved : current?.saved ?? detachedForm;

  async function drain(): Promise<void> {
    while (pending && !paused) {
      const { body } = pending;
      pending = null;
      const saved = JSON.stringify(body);
      if (body.studio === 'cover' && named) continue;
      if (sameEdits(current?.saved, saved)) continue;
      const started = epoch;
      try {
        let document;
        let notice = '';
        if (!current || current.id === named?.id) document = (await deps.api.create(body)).document;
        else {
          try { document = (await deps.api.update(current.id, current.revision, body)).document; }
          catch (err) {
            if (started !== epoch) continue;
            if (statusOf(err) !== HttpStatus.conflict && statusOf(err) !== HttpStatus.notFound) throw err;
            document = (await deps.api.create(body)).document;
            if (statusOf(err) === HttpStatus.conflict) notice = 'The saved draft changed elsewhere; your edits were saved as a new draft.';
          }
        }
        if (started !== epoch) continue; // a draft was loaded meanwhile; it now owns this editor
        current = { id: document.id, revision: document.revision, saved };
        persist();
        deps.onError(notice);
      } catch (err) {
        if (started !== epoch) continue;
        pending ??= { body };
        deps.onError(`Draft not saved: ${messageOf(err)}. Your edits stay in this browser.`);
        return;
      }
    }
  }

  function startDrain() {
    if (!paused && pending) running ??= drain().finally(() => { running = null; });
    return running ?? Promise.resolve();
  }

  async function withAutosavePaused(action: () => Promise<void>) {
    paused = true;
    try {
      await running;
      await action();
    } finally {
      paused = false;
      void startDrain();
    }
  }

  return {
    cancelLoad,
    detach,
    /** Queue the latest body; resolves when everything queued so far is written or has failed. */
    save(body: StudioDraftBody): Promise<void> {
      const snapshot = withoutName(body);
      if (!running && sameEdits(savedForm(snapshot), JSON.stringify(snapshot))) {
        pending = null;
        return Promise.resolve();
      }
      pending = { body: snapshot };
      return startDrain();
    },
    /** Whether `body` differs from what this editor last saved (or nothing was saved yet). */
    unsaved(body: StudioDraftBody): boolean { return !sameEdits(savedForm(body), JSON.stringify(withoutName(body))); },
    namedDraft(): NamedDraft | null { return named; },
    /** Make a loaded draft this editor's draft. Queued and in-flight saves of the old form are dropped. */
    adopt(document: StudioDraftDocument, snapshot = withoutName(document.body)): void {
      epoch++;
      pending = null;
      detachedForm = undefined;
      current = { id: document.id, revision: document.revision, saved: JSON.stringify(snapshot) };
      const name = studioDraftName(document.body);
      setNamed(name ? { ...current, name, sourceFields: draftSourceFields(document.body) } : null);
      deps.onError('');
      onNamedError('');
    },
    async rename(document: StudioDraftDocument, name: string): Promise<void> {
      const fields = { ...document.body.fields, [draftNameKey(document.body.studio)]: name };
      await withAutosavePaused(async () => {
        const result = await deps.api.update(document.id, document.revision, { ...document.body, fields });
        const revision = result.document.revision;
        if (named?.id === document.id) {
          if (current?.id === document.id) current = { ...current, revision };
          setNamed({ ...named, name, revision });
        } else if (current?.id === document.id) {
          // A working autosave that gets a name must no longer receive autosaves.
          if (named) {
            current = { ...named };
            persist();
          } else {
            current = { ...current, revision };
            setNamed({ ...current, name, sourceFields: draftSourceFields(result.document.body) });
          }
        }
      });
    },
    async remove(document: StudioDraftDocument, form: () => StudioDraftBody): Promise<void> {
      await withAutosavePaused(async () => {
        await deps.api.remove(document.id, document.revision);
        if (current?.id === document.id || named?.id === document.id) detach(form());
      });
    },
    /** A loaded form can supply defaults and normalize fields from older drafts. */
    captureLoadedForm(saved: string): void {
      if (!current) return;
      if (!named) {
        current = { ...current, saved };
        persist();
      } else if (current.id === named.id && named.saved !== saved) {
        current = { ...current, saved };
        setNamed({ ...named, saved });
      }
    },
    /** A name creates a new snapshot. Without one, update the loaded named revision. */
    async saveNamed(body: StudioDraftBody, newName?: string): Promise<boolean> {
      const target = newName === undefined ? named : null;
      const name = newName === undefined ? target?.name : newName.trim();
      const snapshot = withoutName(body);
      const saved = JSON.stringify(snapshot);
      if (!name || sameEdits(target?.saved, saved)) return false;
      const namedBody = { ...snapshot, fields: { ...snapshot.fields, [draftNameKey(body.studio)]: name } };
      const started = epoch;
      const seq = loadSeq;
      try {
        // A new cover's autosaved record is that cover: its first Save as names
        // it, rather than leaving a nameless twin behind.
        if (newName !== undefined && body.studio === 'cover' && !named) {
          await withAutosavePaused(async () => {
            let result: { document: StudioDraftDocument } | undefined;
            if (current) {
              try {
                result = await deps.api.update(current.id, current.revision, namedBody);
                // The source changed since the autosave; written again on the new source, its results stay.
                if (omittedResults(namedBody, result.document.body).length)
                  result = await deps.api.update(result.document.id, result.document.revision, namedBody);
              } catch (err) {
                if (statusOf(err) !== HttpStatus.conflict && statusOf(err) !== HttpStatus.notFound) throw err;
              }
            }
            result ??= await deps.api.create(namedBody);
            if (started === epoch && seq === loadSeq) this.adopt(result.document, snapshot);
          });
          return true;
        }
        const { document } = target
          ? await deps.api.update(target.id, target.revision, withSavedEmptySource(namedBody, target))
          : await deps.api.create(namedBody);
        if (started !== epoch || seq !== loadSeq) return true;
        if (!target) this.adopt(document, snapshot);
        else {
          const omitted = omittedResults(snapshot, document.body);
          const fields = { ...snapshot.fields };
          for (const key of omitted) delete fields[key];
          const namedSaved = omitted.length ? JSON.stringify({ ...snapshot, fields }) : saved;
          if (current?.id === document.id) current = { ...current, revision: document.revision, saved: namedSaved };
          setNamed({ id: document.id, revision: document.revision, saved: namedSaved, name,
            sourceFields: draftSourceFields(document.body) });
          if (omitted.length) {
            onNamedError('The source changed. Press Save again to include the current source results.');
            return false;
          }
          onNamedError('');
        }
        return true;
      } catch (err) {
        if (started === epoch && seq === loadSeq) onNamedError(`Draft not saved: ${messageOf(err)}`);
        return false;
      }
    },
    /** Load a draft into this editor. Everything is decided after the fetch:
     *  a later load wins, a refusal (e.g. another backend) changes nothing, and
     *  the live form (not the form at selection time) decides whether to ask
     *  before replacing unsaved edits. Resolves true when the draft was applied. */
    async load(id: string, h: LoadHooks): Promise<boolean> {
      const seq = ++loadSeq;
      loadController?.abort();
      loadController = new AbortController();
      try {
        const { document, sourceError } = await h.get(id, { signal: loadController.signal });
        if (seq !== loadSeq) return false;
        const refusal = h.refuse?.(document.body);
        if (refusal) { deps.onError(refusal); return false; }
        if (this.unsaved(h.current()) && !h.confirm(REPLACE_PROMPT)) return false;
        this.adopt(document);
        h.apply(document.body);
        if (sourceError) deps.onError(sourceError);
        return true;
      } catch (err) {
        if (seq === loadSeq) deps.onError(`Draft not loaded: ${messageOf(err)}`);
        return false;
      }
    },
  };
}

const REPLACE_PROMPT = 'Replace the current form with the saved draft? Edits not yet saved to a draft will be lost.';

export interface LoadHooks {
  get(id: string, options?: ReadOptions): Promise<{ document: StudioDraftDocument; sourceError: string | null }>;
  /** The form as it is now. */
  current(): StudioDraftBody;
  confirm(message: string): boolean;
  /** A reason this editor cannot take the draft, or '' to accept it. */
  refuse?(body: StudioDraftBody): string;
  apply(body: StudioDraftBody): void;
}

const pointerKey = (studio: string) => `hs-studioDraft:${studio}`;

function localPointer(studio: StudioDraftBody['studio']): DraftMirrorDeps['pointer'] {
  return {
    read() {
      const value = readJson<StoredDraftPointer | null>(pointerKey(studio), null);
      return value && typeof value.id === 'string' && Number.isInteger(value.revision) ? value : null;
    },
    write(value) { writeJson(pointerKey(studio), value); },
  };
}

export interface StudioDraftControl {
  /** The last save or load problem, '' when none. */
  error: string;
  named: { name: string; dirty: boolean } | null;
  list(): Promise<StudioDraftDocument[]>;
  save(): Promise<boolean>;
  saveAs(name: string): Promise<boolean>;
  /** Fetch a draft and hand its fields to `apply`, unless `refuse` names a
   *  reason or the user keeps unsaved edits. Resolves false when nothing was applied. */
  load(id: string, apply: (body: StudioDraftBody) => void, refuse?: (body: StudioDraftBody) => string): Promise<boolean>;
}

export interface CoverDraftControl extends StudioDraftControl {
  reset(apply: () => void, prompt: string): boolean;
  rename(document: StudioDraftDocument, name: string): Promise<void>;
  remove(document: StudioDraftDocument): Promise<void>;
}

/** Mirror `fields` into this editor's draft for `studio`. */
export function useStudioDraftMirror(studio: StudioDraftBody['studio'], token: string | null | undefined,
  fields: Record<string, unknown>, identity: Omit<StudioDraftBody, 'studio' | 'fields'> = {}, hasContent = true): CoverDraftControl {
  const [error, setError] = useState('');
  const [namedError, setNamedError] = useState('');
  const [, setNamed] = useState<NamedDraft | null>(null);
  const mirror = useMemo(() => createDraftMirror({
    api: studioDraftsApi, pointer: localPointer(studio),
    onError: setError, onNamedError: setNamedError, onNamedChange: setNamed,
  }), [studio]);
  useEffect(() => () => mirror.cancelLoad(), [mirror, token]);
  const body = JSON.stringify({ studio, fields, ...identity });
  const named = mirror.namedDraft();
  const timer = useRef<number | undefined>(undefined);
  const restoringForm = useRef(false);
  // Bumped per load, so the capture below runs even when the draft matches the form.
  const [loads, setLoads] = useState(0);
  useEffect(() => {
    if (restoringForm.current) {
      restoringForm.current = false;
      mirror.captureLoadedForm(body);
    }
    if (!token || !hasContent) return;
    timer.current = window.setTimeout(() => { void mirror.save(JSON.parse(body)); }, 1000);
    return () => window.clearTimeout(timer.current);
  }, [mirror, token, body, named, hasContent, loads]);
  const list = useCallback(async () => token ? (await studioDraftsApi.list(studio)).documents : [], [token, studio]);
  const bodyRef = useRef(body);
  bodyRef.current = body;
  const load = useCallback(async (id: string, apply: (draft: StudioDraftBody) => void, refuse?: (draft: StudioDraftBody) => string) => {
    if (!token) return false;
    return mirror.load(id, {
      get: studioDraftsApi.get, current: () => JSON.parse(bodyRef.current), refuse,
      confirm: message => window.confirm(message),
      apply: draft => {
        window.clearTimeout(timer.current);
        restoringForm.current = true;
        setLoads(n => n + 1);
        apply(draft);
      },
    });
  }, [token, mirror]);
  const save = useCallback(() => token ? mirror.saveNamed(JSON.parse(bodyRef.current)) : Promise.resolve(false), [token, mirror]);
  const saveAs = useCallback((name: string) => token ? mirror.saveNamed(JSON.parse(bodyRef.current), name) : Promise.resolve(false), [token, mirror]);
  return {
    error: namedError || error, list, load, save, saveAs, named: named && { name: named.name, dirty: !sameEdits(named.saved, body) },
    reset(apply, prompt) {
      if ((named && !sameEdits(named.saved, body) || hasContent && mirror.unsaved(JSON.parse(body))) && !window.confirm(prompt)) return false;
      window.clearTimeout(timer.current);
      restoringForm.current = false;
      mirror.detach();
      apply();
      return true;
    },
    rename: mirror.rename,
    remove: document => mirror.remove(document, () => JSON.parse(bodyRef.current)),
  };
}
