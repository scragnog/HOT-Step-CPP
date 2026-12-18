import { useMutation, useQueryClient } from '@tanstack/react-query';
import { backendModelsOptions } from '@/queries/global-models/options';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { queryManager } from '@/queries/invalidation';
import { apiClient } from '@/services/httpClient';
// Yue2LmAdapterDropdown.tsx — Adapters cluster for a backend whose LM adapters
// are ENGINE STATE rather than per-request parameters.
//
// The sibling of Mm3LmAdapterDropdown, and the difference between them is the
// whole reason there are two: MM3 applies its LoRA per generation, so its
// picker writes to the request bag and nothing happens until Generate. YuE2
// MERGES the delta into the resident LM at load (engine/src/yue2/yue2-adapter.h)
// — there is no way to change it in place, and merging again on top of an
// already-merged model would double it — so committing a pick is a POST that
// tears the model down and the next generation pays a reload.
//
// TWO SLOTS, NOT ONE. YuE2's LM is a Mixture of Transformers: the AR half
// composes (it writes the plan and the semantic tokens) and the NAR half
// renders, and they share no weights at all. An adapter trained on one is
// REFUSED at load on the other, gated on the file's own __metadata__.format.
// So they are two independent picks with their own strengths, stacked into one
// merge — not one list with both halves jumbled into it, which is a choice
// nobody can get right by reading it.
//
// Composition only since item 74: the slot panel (picker, information card,
// dials), the dial model and the catalogue hook live under `adapters/yue2/`,
// and the picker itself is the shared `adapters/AdapterPicker`. What is left
// here is the folder, the ComfyUI import and the two slots.
//
// LICENCE: YuE2 weights are CC BY-NC 4.0 — with the authors' carve-out for
// individual creators — and a trained adapter carries the same terms. The
// text is YUE2_LICENSE_NOTICE in the server's backends/yue2/index.ts and
// arrives here as `capabilities.license` — rendered verbatim, never retyped.

import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Loader2 } from 'lucide-react';
import { useBackendStore } from '@/stores/backendStore';
import { useCapabilities } from '@/hooks/useCapabilities';
import { errorMessage } from '@/utils/format/errorMessage';
import { keysFor, SLOTS, type Dials, type SlotKind } from './adapters/yue2/model';
import { useYue2Adapters } from './adapters/yue2/useYue2Adapters';
import { SlotPanel } from './adapters/yue2/SlotPanel';
import { AdapterSource } from './adapters/yue2/AdapterSource';

export { Yue2LmAdapterBadge } from './adapters/yue2/Yue2LmAdapterBadge';

export const Yue2LmAdapterDropdown: React.FC = () => {
  const { t } = useTranslation();
  const { capabilities } = useCapabilities();
  const selectModels = useBackendStore((s) => s.selectModels);
  const {
    activeBackendId,
    catalogue,
    isError,
    error,
    refetch,
    meta,
    pathsFor,
    dialsFor,
    selectedFor,
    inForceFor,
    loadedVariant,
  } = useYue2Adapters();
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const savedFolder = String(
    (catalogue?.defaults as Record<string, unknown> | undefined)?.lmAdapterFolder ?? '',
  );
  const [folder, setFolder] = useState(savedFolder);
  // The catalogue's default folder can arrive after mount; take it during render.
  const [folderSyncedFrom, setFolderSyncedFrom] = useState(savedFolder);
  if (savedFolder !== folderSyncedFrom) {
    setFolderSyncedFrom(savedFolder);
    setFolder(savedFolder);
  }
  const queryClient = useQueryClient();

  // Silent: a failure gets the localized note below, not the global toast.
  const importMut = useMutation({
    mutationFn: (file: string) =>
      apiClient.post<{ arPath: string; narPath: string; name?: string }>(
        '/yue2/import-adapter',
        { path: file },
        { silent: true },
      ),
    // The imported adapter must appear in the lists below even when the
    // selectModels leg fails — the "pick it by hand" note promises it is there,
    // and only a successful selection refetches the catalogue.
    onSuccess: () => {
      void queryManager.invalidate(queryClient, backendModelsOptions(activeBackendId).queryKey);
    },
  });

  /** A ComfyUI / ai-toolkit YuE2 adapter is one file holding both halves in
   *  the upstream naming. The server splits it into our AR + NAR pair; both
   *  slots are then pointed at the result, since they are one training run. */
  const importComfy = async (file: string) => {
    setBusy(true);
    setNote(null);
    try {
      const body = await importMut.mutateAsync(file);
      const ok = await selectModels(
        { lmAdapterAr: body.arPath, lmAdapterNar: body.narPath },
        activeBackendId,
      );
      setNote(
        ok
          ? t(
              'globalBar.yue2AdapterImported',
              'Imported "{{name}}" and loaded it into both halves. The next generation reloads the model and merges it.',
              { name: body.name },
            )
          : t(
              'globalBar.yue2AdapterImportedNotSet',
              'Imported "{{name}}" — it is in both lists below, but selecting it failed; pick it by hand.',
              { name: body.name },
            ),
      );
    } catch (err) {
      setNote(
        t('globalBar.yue2AdapterImportFailed', 'Import failed: {{error}}', {
          error: errorMessage(err),
        }),
      );
    } finally {
      setBusy(false);
    }
  };

  /** Adapters copied from another machine are not in this one's training
   *  index; the server scans this folder for them as well. */
  const scanFolder = async (dir: string) => {
    setFolder(dir);
    setBusy(true);
    setNote(null);
    const ok = await selectModels({ lmAdapterFolder: dir.trim() }, activeBackendId);
    setBusy(false);
    if (!ok) {
      setNote(
        t(
          'globalBar.yue2AdapterFolderFailed',
          'That folder could not be used. It needs to be a full path to a folder that exists.',
        ),
      );
    }
  };

  const license = typeof capabilities?.license === 'string' ? capabilities.license : undefined;

  const onTrigger = async (adapterPath: string, trigger: string) => {
    setBusy(true);
    const ok = await selectModels(
      { lmAdapterTriggerPath: adapterPath, lmAdapterTrigger: trigger },
      activeBackendId,
    );
    setBusy(false);
    setNote(
      ok
        ? trigger
          ? t('globalBar.yue2AdapterTriggerSaved', 'Trigger word saved for this adapter.')
          : t('globalBar.yue2AdapterTriggerCleared', 'Trigger word cleared for this adapter.')
        : t('globalBar.yue2AdapterTriggerFailed', 'Could not save that trigger word.'),
    );
  };

  const onCommit = async (kind: SlotKind, pick: string | null, dials: Dials) => {
    setBusy(true);
    setNote(null);
    const k = keysFor(kind);
    // Only this slot's keys travel. An omitted key means "leave it alone"
    // server-side, so committing the AR half cannot disturb the NAR one.
    const ok = await selectModels(
      {
        [k.path]: pick ?? '',
        [k.scale]: String(dials.scale),
        [k.attn]: String(dials.attn),
        [k.mlp]: String(dials.mlp),
        [k.early]: String(dials.early),
        [k.mid]: String(dials.mid),
        [k.late]: String(dials.late),
        // '' = follow the master strength.
        [k.plan]: dials.plan === null ? '' : String(dials.plan),
        [k.rebase]: String(dials.rebase),
      },
      activeBackendId,
    );
    setBusy(false);
    const half = kind.toUpperCase();
    setNote(
      ok
        ? pick
          ? t(
              'globalBar.yue2AdapterSwitched',
              '{{half}} set — the next generation reloads the model and merges it (adds a warm-up).',
              { half },
            )
          : t(
              'globalBar.yue2AdapterCleared',
              '{{half}} cleared — the next generation reloads without it.',
              { half },
            )
        : t(
            'globalBar.yue2AdapterFailed',
            'Could not apply that {{half}} pick; the previous one is still in force.',
            { half },
          ),
    );
  };

  if (isError && !catalogue) {
    return <QueryError error={error} onRetry={() => void refetch()} />;
  }

  if (!catalogue) {
    return (
      <p className="text-[11px] text-zinc-500">
        {t('globalBar.yue2AdapterLoading', 'Loading adapters…')}
      </p>
    );
  }

  const nothingTrained = SLOTS.every((k) => pathsFor(k).length === 0 && !selectedFor(k));
  const locked = busy || catalogue.selectable === false;

  return (
    <div className="space-y-4">
      {isError && <QueryError error={error} onRetry={() => void refetch()} compact />}
      {nothingTrained && (
        <p className="text-[11px] text-zinc-500 leading-relaxed">
          {t(
            'globalBar.yue2AdapterNone',
            'No YuE2 adapters trained yet. Train one in the Training Studio (NAR or AR LoRA) and it appears here — no restart needed.',
          )}
        </p>
      )}

      <AdapterSource
        folder={folder}
        onFolder={setFolder}
        onScan={(dir) => void scanFolder(dir)}
        onImport={(file) => void importComfy(file)}
        disabled={locked}
      />

      <SlotPanel
        kind="nar"
        title={t('globalBar.yue2AdapterNar', 'NAR adapter (renderer)')}
        blurb={t(
          'globalBar.yue2AdapterNarHint',
          'A LoRA on the NAR half, which renders the audio — this is where timbre and production live. Merged into the model weights when it loads, so switching evicts the resident model and the next generation pays a reload.',
        )}
        paths={pathsFor('nar')}
        meta={meta}
        selected={selectedFor('nar')}
        dials={dialsFor('nar')}
        inForce={inForceFor('nar')}
        loadedVariant={loadedVariant}
        disabled={locked}
        onCommit={onCommit}
        onTrigger={onTrigger}
      />

      <div className="border-t border-zinc-200 dark:border-white/5" />

      <SlotPanel
        kind="ar"
        title={t('globalBar.yue2AdapterAr', 'AR adapter (composer)')}
        blurb={t(
          'globalBar.yue2AdapterArHint',
          'A LoRA on the AR half, which writes the plan and the semantic tokens — this is where structure and phrasing live. AR and NAR share no weights, so both can be loaded at once and each is merged separately.',
        )}
        paths={pathsFor('ar')}
        meta={meta}
        selected={selectedFor('ar')}
        dials={dialsFor('ar')}
        inForce={inForceFor('ar')}
        loadedVariant={loadedVariant}
        disabled={locked}
        onCommit={onCommit}
        onTrigger={onTrigger}
      />

      {selectedFor('ar') && selectedFor('nar') && (
        <p className="text-[10px] text-zinc-600 dark:text-zinc-500 leading-relaxed">
          {t(
            'globalBar.yue2AdapterBothNote',
            'Both halves are loaded. The style prompt can only carry one trigger word, and the NAR pick gets it — put the AR trigger in the caption yourself if the two were trained apart.',
          )}
        </p>
      )}

      {busy && (
        <p className="text-[10px] text-zinc-500 flex items-center gap-1.5">
          <Loader2 size={11} className="animate-spin" />
          {t('globalBar.yue2AdapterBusy', 'Switching…')}
        </p>
      )}
      {note && <p className="text-[10px] text-zinc-500 leading-relaxed">{note}</p>}

      {license && (
        <p className="text-[10px] text-amber-600 dark:text-amber-500/80 leading-relaxed border-t border-zinc-200 dark:border-white/5 pt-2">
          {license}{' '}
          {t(
            'globalBar.yue2AdapterLicenseDerivative',
            'An adapter trained on these weights is a derivative and carries the same terms.',
          )}
        </p>
      )}
    </div>
  );
};
