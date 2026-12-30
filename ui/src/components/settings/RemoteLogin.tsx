import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { RemoteAccessError, RemoteLoginResponse } from '../../../../server/src/contracts/remoteAccess';

export function RemoteLogin({ onComplete }: { onComplete: () => void }) {
  const { t } = useTranslation();
  const [secret, setSecret] = useState('');
  const [name, setName] = useState('');
  const [waiting, setWaiting] = useState<Extract<RemoteLoginResponse, { status: 'waiting' }> | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!waiting) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const response = await fetch('/api/remote-access/login/poll', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ requestId: waiting.requestId, pollSecret: waiting.pollSecret }),
        });
        const body = await response.json();
        if (!active) return;
        if (response.ok && body.status === 'ok') { onComplete(); return; }
        if ((response.status === 403 && body.code === 'denied') || (response.status === 410 && body.code === 'request_expired')) {
          setWaiting(null);
          setError(body.code === 'denied' ? t('remote.denied', 'This request was denied.') : t('remote.expired', 'The request expired. Get a new code.'));
          return;
        }
      } catch { /* Keep waiting through temporary network or server failures. */ }
      if (active) timer = setTimeout(poll, 2000);
    };
    void poll();
    return () => { active = false; clearTimeout(timer); };
  }, [waiting, onComplete, t]);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault(); setBusy(true); setError('');
    try {
      const response = await fetch('/api/remote-access/login', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ secret, name }) });
      const body = await response.json() as RemoteLoginResponse & RemoteAccessError;
      setSecret('');
      if (!response.ok) { setError(body.error || t('remote.failed', 'Login failed. Please try again.')); return; }
      if (body.status === 'ok') onComplete();
      else if (body.status === 'waiting') setWaiting(body);
    } catch { setError(t('remote.network', 'Could not reach HOT-Step. Please try again.')); }
    finally { setBusy(false); }
  };

  return <main className="min-h-screen bg-zinc-950 text-zinc-100 flex items-center justify-center p-5">
    <div className="w-full max-w-md rounded-xl border border-zinc-700 bg-zinc-900 p-6 shadow-xl">
      <h1 className="text-2xl font-semibold">{t('remote.loginTitle', 'Log in to HOT-Step')}</h1>
      {waiting ? <div className="mt-5 space-y-4"><p>{t('remote.waiting', 'On the PC running HOT-Step, open Settings and click Allow for this device.')}</p><button className="underline" onClick={() => setWaiting(null)}>{t('remote.cancel', 'Cancel')}</button></div> :
        <form onSubmit={submit} className="mt-5 space-y-4">
          <label className="block">{t('remote.codeOrKey', '8-digit code or setup key')}<input required autoComplete="off" className="mt-1 block w-full rounded border border-zinc-600 bg-zinc-950 p-3" value={secret} onChange={e => setSecret(e.target.value)} /></label>
          <label className="block">{t('remote.deviceName', 'Device name')}<input required maxLength={100} className="mt-1 block w-full rounded border border-zinc-600 bg-zinc-950 p-3" value={name} onChange={e => setName(e.target.value)} /></label>
          <button disabled={busy} className="rounded bg-emerald-600 px-4 py-2 font-medium disabled:opacity-50">{t('remote.login', 'Log in')}</button>
        </form>}
      {error && <p role="alert" className="mt-4 text-red-300">{error}</p>}
    </div>
  </main>;
}
