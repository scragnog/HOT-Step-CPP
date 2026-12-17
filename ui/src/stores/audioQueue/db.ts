// audioQueueDb.ts — the read-only v1.3.x browser queue database.
//
// The queue store keeps the state machine; this module owns the IndexedDB
// plumbing it reads once at boot. The database is never written
// by this store today beyond the one-time localStorage import, and is never
// deleted: it and its backups are the user's only copy of the old queue.

import type { AudioQueueItem, AudioQueueStatus } from '@/types/audioQueue';

const IDB_NAME = 'lireek-queue-store';
const IDB_STORE = 'queue';

/** The one key the v1.3.x queue was persisted under. */
export const IDB_KEY = 'state';

/** The legacy localStorage key the v1.3.x queue migrated from. */
export const LEGACY_LS_KEY = 'lireek-audio-gen-queue';

export interface StoredQueue {
  items: AudioQueueItem[];
  completionCounter: number;
}

function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(IDB_STORE)) {
        req.result.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function idbGetQueue<T>(key: string): Promise<T | undefined> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(IDB_STORE, 'readonly');
    const req = tx.objectStore(IDB_STORE).get(key);
    req.onsuccess = () => resolve(req.result as T | undefined);
    req.onerror = () => reject(req.error);
  });
}

export async function idbSetQueue(key: string, value: unknown): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(IDB_STORE, 'readwrite');
    tx.objectStore(IDB_STORE).put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

/** Sanitize restored items — reset in-flight items to pending. */
export function sanitizeRestoredItems(items: AudioQueueItem[]): AudioQueueItem[] {
  return items.map((item) => {
    if (item.status === 'loading-adapter' || item.status === 'generating') {
      return {
        ...item,
        status: 'pending' as AudioQueueStatus,
        stage: 'Reconnecting…',
        progress: undefined,
        elapsed: undefined,
      };
    }
    return item;
  });
}
