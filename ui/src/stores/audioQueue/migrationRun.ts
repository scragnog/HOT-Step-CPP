/**
 * audioQueueMigrationRun.ts — the one-shot import of a v1.3.x browser queue,
 * and its recovery path.
 *
 * The backup is saved and read back before anything is sent; once the import
 * starts the queue stays fenced (`'migrating'`) until a retry lands it, because
 * the POST may already have reached the server. Extracted from
 * `audioGenQueueStore.ts` so the store keeps no
 * migration state machine: it supplies the ownership read, the token and the
 * projection start, and this module owns the run.
 */
import { generateApi } from '../../services/api';
import { audioQueueApi } from '@/services/audioQueueApi';
import { exportQueueBackup, type QueueBackup, type QueueBackupStore } from './migration';
import { IDB_KEY, LEGACY_LS_KEY, idbGetQueue, idbSetQueue } from './db';
import { readAudioQueue } from '../../queries/shell-queue/queue';
import { saveJson } from '@/utils/storage/saveFile';
import { readJsonString, readStringOrNull, removeKey, writeString, writeStringOrThrow } from '@/utils/storage/storageJson';
import { readAppSettings } from '@/app/appSettings';
import { parseJson } from '@/utils/json';
import { useBackendStore } from '../backendStore';
import { MM3_BACKEND_ID } from '@/utils/lyrics/captionForBackend';
import {
  yue2CaptionAdapterPath,
  yue2PickAtEnqueue,
  YUE2_BACKEND_ID,
} from '@/utils/lyrics/yue2CaptionSource';
import {
  readYue2SongSelection,
  readYue2DatasetForLyricsSet,
} from '@/utils/lyrics/yue2CaptionSource';
import { lmAdapterEnabled } from '@/utils/training/lmAdapterPref';
import { masterToAlbumEnabled } from '@/utils/training/masterToAlbumPref';
import { getUseLlmDuration } from '@/utils/format/estimateDuration';
import { readMm3CaptionSelection } from '@/utils/lyrics/mm3CaptionSource';
import type { AudioQueueItem } from '@/types/audioQueue';
import type { ImportAudioQueue } from '../../../../server/src/contracts/audioQueue';
import type { WrittenSongIntent } from '../../../../server/src/contracts/resolution';

export const OWNER_KEY = 'lireek-audio-queue-owner-v1';
export const BACKUP_KEY = 'server-migration-backup-v1';
export const PENDING_IMPORT_KEY = `${BACKUP_KEY}:pending-import`;

/** What the store owns that a run needs: the owner read, the live token and the
 *  projection it starts once ownership moves to the server. */
export interface MigrationHost {
  /** Resolves when IndexedDB restore is complete. */
  idbReady(): Promise<void>;
  owner(): 'browser' | 'migrating' | 'server';
  setToken(token: string): void;
  startProjection(token: string): void;
}

export interface MigrationRun {
  migrateAudioQueue(
    token: string,
    choice?: 'hold' | 'resume' | 'discard',
    download?: boolean,
  ): Promise<{
    backup: QueueBackup;
    receipt: Awaited<ReturnType<typeof audioQueueApi.importLegacy>>;
  }>;
  retryQueueMigration(token: string): Promise<void>;
}

function migrationStore(): QueueBackupStore {
  return {
    readLegacy: () => readStringOrNull(LEGACY_LS_KEY),
    writeLegacy: (raw) => {
      if (raw === null) removeKey(LEGACY_LS_KEY);
      else writeString(LEGACY_LS_KEY, raw);
    },
    readIndexedDb: async () => (await idbGetQueue(IDB_KEY)) ?? null,
    writeIndexedDb: (value) => idbSetQueue(IDB_KEY, value),
    saveBackup: (backup) => idbSetQueue(`${BACKUP_KEY}:${backup.id}`, backup),
    readBackup: async (id) => (await idbGetQueue<QueueBackup>(`${BACKUP_KEY}:${id}`)) ?? null,
  };
}

function downloadQueueExport(name: string, value: unknown): void {
  saveJson(value, name);
}

function backupItems(backup: QueueBackup): AudioQueueItem[] {
  const parse = (value: unknown): AudioQueueItem[] =>
    value && typeof value === 'object' && Array.isArray((value as { items?: unknown }).items)
      ? (value as { items: AudioQueueItem[] }).items
      : [];
  const legacy = backup.legacyRaw ? parseJson<unknown>(backup.legacyRaw, null) : null;
  const byId = new Map<string, AudioQueueItem>();
  for (const item of parse(legacy)) if (typeof item.id === 'string') byId.set(item.id, item);
  for (const item of parse(backup.indexedDb))
    if (typeof item.id === 'string') byId.set(item.id, item);
  return [...byId.values()];
}

/** The written-song intent for a queue item: everything the server resolver
 *  cannot read itself (browser settings, the backend pick and dials, caption
 *  selections) captured now. */
export function writtenSongIntentFor(item: AudioQueueItem): WrittenSongIntent {
  const backendId =
    typeof item.globalParams.backend === 'string'
      ? item.globalParams.backend
      : useBackendStore.getState().activeBackendId;
  const appSettings = readAppSettings();
  const readSetting = (key: string, fallback: string) => readJsonString(key, fallback);
  const datasetId =
    backendId === YUE2_BACKEND_ID ? readYue2DatasetForLyricsSet(item.lyricsSetId) : '';
  return {
    kind: 'written-song',
    engine: backendId,
    generationId: item.generation.id,
    lyricsSetId: item.lyricsSetId,
    sourceLyricsSetId: item.sourceLyricsSetId,
    artistName: item.artistName,
    params: item.globalParams,
    settings: {
      useLlmDuration: getUseLlmDuration(),
      useLmAdapter: lmAdapterEnabled(),
      triggerUseFilename: appSettings.triggerUseFilename === true,
      triggerPlacement:
        appSettings.triggerPlacement === 'append' || appSettings.triggerPlacement === 'replace'
          ? appSettings.triggerPlacement
          : 'prepend',
      randomizeTimbreRef: readStringOrNull('lireek-randomizeTimbreRef') === 'true',
      masterToAlbumTrack: masterToAlbumEnabled(),
      timeSignature: readSetting('hs-timeSignature', ''),
      vocalLanguage: readSetting('hs-vocalLanguage', 'en'),
      app: { ...appSettings },
    },
    ...(backendId === MM3_BACKEND_ID
      ? { mm3Selection: readMm3CaptionSelection(item.generation.id) }
      : {}),
    ...(datasetId
      ? {
          yue2Selection: readYue2SongSelection(
            datasetId,
            item.generation.id,
            !!yue2CaptionAdapterPath(item.yue2Pick ?? yue2PickAtEnqueue(item.preset)),
          ),
        }
      : {}),
    ...(backendId === YUE2_BACKEND_ID
      ? {
          yue2Pick: item.yue2Pick ?? yue2PickAtEnqueue(item.preset),
          yue2Defaults: useBackendStore.getState().models[YUE2_BACKEND_ID]?.defaults ?? {},
        }
      : {}),
  };
}

async function resolvedRequestForImport(
  item: AudioQueueItem,
): Promise<Record<string, unknown> | undefined> {
  if (item.mm3TakeOf) return undefined;
  if (item.jobId || item.status === 'succeeded' || item.status === 'failed') return undefined;
  if (item.generation.provider === 'create') return item.globalParams as Record<string, unknown>;
  if (item.generation.id && item.lyricsSetId) {
    return (await generateApi.previewIntent(writtenSongIntentFor(item))).request;
  }
  throw new Error(`Queue item ${item.id} has no render request; review it before migration`);
}

/** Finished items are already reflected in the library; nothing needs to
 *  re-run them, so skip importing them into the live server queue. Items an
 *  earlier import already landed (a profile rolled back to the browser in
 *  v1.4.x) and whose server row still exists are left there, where Retry
 *  reaches them; sending them again would fail the whole import if a written
 *  song now resolves differently. A receipt is history, not proof: a row the
 *  user has since dismissed is gone, so that item is imported again. */
async function resolveImportItems(backup: QueueBackup): Promise<ImportAudioQueue['items']> {
  const prior = await idbGetQueue<{ items?: { legacyId: string; itemId: string }[] }>(
    `${BACKUP_KEY}:receipt`,
  );
  const live = prior?.items?.length
    ? new Set((await readAudioQueue()).items.map((i) => i.id))
    : new Set<string>();
  const landed = new Set(prior?.items?.filter((i) => live.has(i.itemId)).map((i) => i.legacyId));
  const items: ImportAudioQueue['items'] = [];
  for (const item of backupItems(backup).filter(
    (i) => i.status !== 'succeeded' && i.status !== 'failed' && !landed.has(i.id),
  )) {
    items.push({
      legacyId: item.id,
      request: await resolvedRequestForImport(item),
      meta: {
        view: item,
        ...(item.generation.provider !== 'create' && item.generation.id && item.lyricsSetId
          ? { lyricLink: { generationId: item.generation.id, lyricsSetId: item.lyricsSetId } }
          : {}),
      },
      status: item.status,
      jobId: item.jobId,
      error: item.error,
    });
  }
  return items;
}

/** POSTs an already-resolved, already-persisted import payload. Only called
 *  once OWNER_KEY is `'migrating'` and `PENDING_IMPORT_KEY` holds this exact
 *  payload — on failure this deliberately does NOT revert OWNER_KEY. Once an
 *  import has started it may already have reached the server, so the queue
 *  stays fenced until a retry lands it. */
async function submitImport(
  host: MigrationHost,
  token: string,
  payload: ImportAudioQueue,
): Promise<Awaited<ReturnType<typeof audioQueueApi.importLegacy>>> {
  const receipt = await audioQueueApi.importLegacy(payload);
  await idbSetQueue(`${BACKUP_KEY}:receipt`, receipt);
  writeStringOrThrow(OWNER_KEY, 'server');
  host.setToken(token);
  host.startProjection(token);
  return receipt;
}

export function createMigrationRun(host: MigrationHost): MigrationRun {
  /** One-shot import of a v1.3.x browser queue. The browser originals are kept;
   *  the backup is saved and read back before anything is sent. */
  async function migrateAudioQueue(
    token: string,
    choice: 'hold' | 'resume' | 'discard' = 'hold',
    download = true,
  ): Promise<{
    backup: QueueBackup;
    receipt: Awaited<ReturnType<typeof audioQueueApi.importLegacy>>;
  }> {
    await host.idbReady();
    if (host.owner() !== 'browser') throw new Error('The queue is already migrating or server-owned');
    const backup = await exportQueueBackup(migrationStore());
    if (download) downloadQueueExport(`audio-queue-backup-${backup.id}.json`, backup);
    writeStringOrThrow(OWNER_KEY, 'migrating');
    const items = await resolveImportItems(backup);
    const payload: ImportAudioQueue = { backupId: backup.id, choice, items };
    await idbSetQueue(PENDING_IMPORT_KEY, payload);
    const receipt = await submitImport(host, token, payload);
    return { backup, receipt };
  }

  /** Recovers an interrupted migration (OWNER_KEY stuck at `'migrating'` —
   *  a reload or crash during `migrateAudioQueue`). Replays the exact payload
   *  persisted before the original POST, so it is idempotent even if that
   *  POST already reached the server: `intentQueue.importLegacy` caches by
   *  `backupId` (returns the same receipt instantly) and, failing that, by
   *  each item's `legacyId` (already-imported items come back as `existing`,
   *  never duplicated). If the payload was never persisted — the original
   *  attempt died before its first network call — nothing could have reached
   *  the server, so it is safe to rebuild fresh from the still-intact backup.
   *  On failure this also does NOT revert OWNER_KEY away from `'migrating'`;
   *  the caller (the banner's Retry button, or the silent first attempt on
   *  load) decides what to show. */
  async function retryQueueMigration(token: string): Promise<void> {
    await host.idbReady();
    if (host.owner() !== 'migrating') throw new Error('No interrupted migration to retry');
    let payload = await idbGetQueue<ImportAudioQueue>(PENDING_IMPORT_KEY);
    if (!payload) {
      const backup = await exportQueueBackup(migrationStore());
      payload = { backupId: backup.id, choice: 'resume', items: await resolveImportItems(backup) };
      await idbSetQueue(PENDING_IMPORT_KEY, payload);
    }
    await submitImport(host, token, payload);
  }

  return { migrateAudioQueue, retryQueueMigration };
}
