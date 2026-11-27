import { useEffect, useRef, useState } from 'react';
import { ui, useSay } from '../i18n/index.ts';
import { service } from '../register/services.ts';
import { savedRecordsChanged } from '../services/changes.ts';
import type { SeedRecord } from '../services/seeds.ts';
export { sharedSeedNumber } from '../services/seeds.ts';

export function useServerSeeds() {
  const seeds = service('seeds');
  const say = useSay();
  const [rows, setRows] = useState<SeedRecord[]>([]);
  const [error, setError] = useState('');
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const lastRead = useRef(0);

  useEffect(() => {
    if (seeds.kind !== 'server') return;
    let active = true;
    const refresh = () => {
      const id = ++lastRead.current;
      void seeds.list().then(list => {
        if (!active || id !== lastRead.current) return;
        setRows(list);
        setReady(true);
      }, () => {
        if (active && id === lastRead.current) setError(say(ui('records.readError')));
      });
    };
    refresh();
    window.addEventListener('focus', refresh);
    savedRecordsChanged.addEventListener('seeds', refresh);
    return () => {
      active = false;
      window.removeEventListener('focus', refresh);
      savedRecordsChanged.removeEventListener('seeds', refresh);
    };
  }, [seeds, say]);

  async function mutate(write: () => Promise<void>) {
    if (!ready || busy) return false;
    setBusy(true);
    setError('');
    try {
      await write();
      return true;
    } catch (err) {
      setError(err instanceof Error ? err.message : say(ui('records.writeError')));
      return false;
    } finally {
      savedRecordsChanged.dispatchEvent(new Event('seeds'));
      setBusy(false);
    }
  }

  return { seeds, rows, error, setError, ready, busy, mutate };
}
