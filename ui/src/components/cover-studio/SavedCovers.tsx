import { useId, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { FolderOpen, Plus } from 'lucide-react';
import type { StudioDraftBody } from '../../../../server/src/contracts/studioDrafts';
import { prepareV2Problem } from '../../../../server/src/contracts/yue2Prepare';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { coverDraftListOptions, studioDraftsApi } from '@/services/studioDraftsApi';
import { draftNameKey, studioDraftName, type CoverDraftControl } from '@/services/studioDraftMirror';
import { formatDateTime } from '@/utils/format/dateUtils';
import { errorMessage } from '@/utils/format/errorMessage';
import { exportPrepare, structureConfirmed, type PrepareV2 } from '@/utils/lyrics/yue2Prepare';
import { useBackendStore } from '@/stores/backendStore';
import { PREPARE_DRAFT_KEY, PREPARE_STEP_KEY } from './build/useYue2Prepare';

const button = 'inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-zinc-300 px-2.5 py-1.5 text-xs font-medium hover:bg-zinc-100 focus-visible:ring-2 focus-visible:ring-pink-500 disabled:opacity-50 dark:border-white/10 dark:hover:bg-white/10';

function lastStep(body: StudioDraftBody) {
  const fields = body.fields;
  if (fields['cover-studio-buildMode'] === true) return 'build';
  const saved = fields[PREPARE_DRAFT_KEY];
  if (!fields['cover-studio-sheetAbc'] && !saved) return 'prepare';
  const doc = prepareV2Problem(saved) ? null : saved as PrepareV2;
  const confirmed = !!doc && structureConfirmed(doc);
  // What is confirmed outranks whichever step happened to be on screen.
  if (doc && confirmed && !('error' in exportPrepare(doc))) return 'ready';
  const step = fields[PREPARE_STEP_KEY];
  if (step === 'structure' || step === 'lyrics' || step === 'ready') return step;
  return confirmed ? 'lyrics' : 'prepare';
}

export function SavedCovers({ control, signedIn, locked, saveLocked, complete, onNew, apply, refuse }: {
  control: CoverDraftControl;
  signedIn: boolean;
  locked: boolean;
  saveLocked: boolean;
  complete: boolean;
  onNew: () => boolean;
  apply: (body: StudioDraftBody) => void;
  refuse: (body: StudioDraftBody) => string;
}) {
  const { t } = useTranslation();
  const backends = useBackendStore(s => s.backends);
  const listId = useId();
  const [expanded, setExpanded] = useState(false);
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const covers = useQuery({ ...coverDraftListOptions(), enabled: signedIn && expanded });
  const run = async (action: () => Promise<void>) => {
    setBusy(true);
    setError('');
    try {
      await action();
    } catch (err) {
      setError(t('cover.projects.actionFailed', 'Could not update the saved cover. {{message}}', { message: errorMessage(err) }));
      if (expanded) void covers.refetch();
    } finally {
      setBusy(false);
    }
  };
  const canSave = signedIn && !busy && !locked && !saveLocked;
  const nameLabel = t('cover.projects.name', 'Cover name');
  const steps = {
    prepare: t('cover.projects.prepare', 'Prepare'),
    structure: t('cover.prepare.step.structure'),
    lyrics: t('cover.prepare.step.lyrics'),
    ready: t('cover.prepare.step.ready'),
    build: t('cover.projects.build', 'Build'),
  };

  return (
    <>
      <div className="flex min-w-0 flex-wrap items-center gap-2 px-4 py-2 text-zinc-700 dark:text-zinc-200">
        <button type="button" className={`${button} border-pink-500/40 text-pink-700 dark:border-pink-500/40 dark:text-pink-300`}
          disabled={busy || locked} onClick={() => {
            if (onNew()) {
              setError('');
              setName('');
              setExpanded(false);
            }
          }}>
          <Plus size={14} aria-hidden />{t('cover.projects.new', 'New cover')}
        </button>
        <button type="button" className={button} aria-expanded={expanded} aria-controls={listId}
          disabled={!signedIn || busy} onClick={() => setExpanded(open => !open)}>
          <FolderOpen size={14} aria-hidden />{t('cover.projects.savedCovers', 'Saved covers')}
        </button>
        <button type="button" className={button} disabled={!canSave || !control.named?.dirty}
          onClick={() => void run(async () => { await control.save(); })}>
          {t('common.save', 'Save')}
        </button>
        <form className="flex min-w-0 items-center gap-2" onSubmit={event => {
          event.preventDefault();
          if (canSave && name.trim()) void run(async () => {
            if (await control.saveAs(name)) setName('');
          });
        }}>
          <input value={name} onChange={event => setName(event.target.value)} disabled={!canSave}
            aria-label={nameLabel} placeholder={nameLabel}
            className="w-36 min-w-0 rounded-lg border border-zinc-300 bg-transparent px-2.5 py-1.5 text-xs dark:border-white/10" />
          <button className={button} disabled={!canSave || !name.trim()}>{t('studioDrafts.saveAs', 'Save as')}</button>
        </form>
        {control.named && <span role="status" className="flex min-w-0 items-center gap-1.5 text-xs">
          <span className="truncate font-medium" title={control.named.name}>{control.named.name}</span>
          <span className={control.named.dirty ? 'shrink-0 text-amber-700 dark:text-amber-300' : 'shrink-0'}>
            {control.named.dirty ? t('studioDrafts.unsaved', 'Unsaved changes') : t('studioDrafts.saved', 'Saved')}
          </span>
        </span>}
        {complete && <p role="status" className="text-xs font-medium text-emerald-800 dark:text-emerald-300">
          {t('cover.projects.complete', 'Cover complete. Find it in Library or choose New cover to start again.')}
        </p>}
        {(error || control.error) && <p role="status" className="basis-full text-xs text-amber-700 dark:text-amber-300">{error || control.error}</p>}
      </div>
      {expanded && <section id={listId} aria-label={t('cover.projects.savedCovers', 'Saved covers')}
        className="max-h-[40vh] overflow-auto border-t border-zinc-200 px-4 dark:border-white/10">
        {covers.isError ? <QueryError error={covers.error} onRetry={() => void covers.refetch()} compact />
          : covers.isPending ? <p role="status" className="py-3 text-xs text-zinc-500">{t('cover.projects.loading', 'Loading saved covers…')}</p>
          : !covers.data?.documents.length ? <p className="py-3 text-xs text-zinc-500">{t('cover.projects.none', 'No saved covers')}</p>
          : <ul className="divide-y divide-zinc-200 dark:divide-white/10">
            {covers.data.documents.map(document => {
              const fields = document.body.fields;
              const fileName = fields['cover-studio-sourceFileName'] as string | undefined;
              const title = fields['cover-studio-songTitle'] as string | undefined;
              const source = fileName || (fields['cover-studio-sourceMode'] === 'musicxml'
                ? title || 'MusicXML' : fields['cover-studio-sourceAudioUrl'] || fields['cover-studio-sourceLatentUrl']
                  ? title || t('cover.projects.recording', 'Recording') : t('cover.projects.noSource', 'No source'));
              const label = studioDraftName(document.body) || title || fileName || t('cover.projects.untitled', 'Untitled cover');
              return <li key={document.id} className="flex flex-wrap items-center justify-between gap-2 py-2">
                <div className="min-w-0 text-xs">
                  <div className="truncate font-semibold" title={label}>{label}</div>
                  <div className="mt-0.5 flex flex-wrap gap-x-2 text-zinc-600 dark:text-zinc-400">
                    <span className="break-all">{source}</span>
                    {document.body.backendId && <span>{t('cover.projects.savedEngine', 'Saved from {{engine}}', { engine: backends.find(item => item.id === document.body.backendId)?.displayName ?? document.body.backendId })}</span>}
                    <span>{formatDateTime(document.updatedAt)}</span>
                    <span>{steps[lastStep(document.body)]}</span>
                  </div>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  <button type="button" className={button} disabled={busy || locked} onClick={() => void run(async () => {
                    if (await control.load(document.id, apply, refuse)) {
                      setExpanded(false);
                      setName('');
                    }
                  })}>{t('cover.projects.open', 'Open')}</button>
                  <button type="button" className={button} disabled={busy} onClick={() => {
                    const value = window.prompt(t('cover.projects.renamePrompt', 'Rename cover'), label)?.trim();
                    if (value && value !== studioDraftName(document.body)) void run(() => control.rename(document, value));
                  }}>{t('cover.projects.rename', 'Rename')}</button>
                  <button type="button" className={button} disabled={busy} onClick={() => void run(async () => {
                    // Build sessions own mutable takes. A copy keeps the preparation and starts its own build.
                    const copy = { ...fields, [draftNameKey(document.body.studio)]: t('cover.projects.copy', '{{name}} copy', { name: label }) };
                    delete copy['cover-studio-buildSessionId'];
                    await studioDraftsApi.create({ ...document.body, fields: copy });
                  })}>{t('cover.projects.duplicate', 'Duplicate')}</button>
                  <button type="button" className={`${button} text-red-700 dark:text-red-300`} disabled={busy} onClick={() => {
                    if (window.confirm(t('cover.projects.deletePrompt', "Delete '{{name}}' from saved covers?", { name: label }))) {
                      void run(() => control.remove(document));
                    }
                  }}>{t('common.delete', 'Delete')}</button>
                </div>
              </li>;
            })}
          </ul>}
      </section>}
    </>
  );
}
