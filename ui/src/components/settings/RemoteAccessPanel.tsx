import { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import type { RemoteAccessResponse, RemoteTokenResponse } from '../../../../server/src/contracts/remoteAccess';
import { useAuth } from '@/context/AuthContext';
import { serverKey } from '@/queries/keys';

const base = '/api/remote-access';
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(base + path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || 'Request failed');
  return body as T;
}

export function RemoteAccessPanel() {
  const { t } = useTranslation();
  const { sessionEpoch } = useAuth();
  const client = useQueryClient();
  const key = serverKey('shell-queue/remote-access', { auth: true });
  const snapshot = useQuery({ queryKey: key, queryFn: ({ signal }) => request<RemoteAccessResponse>('/', { signal }), refetchInterval: 2000 });
  const [name, setName] = useState('');
  const [token, setToken] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  void sessionEpoch;
  const command = async (path: string, method = 'POST', body?: unknown) => {
    setBusy(true); setError('');
    try {
      const result = await request<RemoteTokenResponse>(path, { method, headers: { 'Content-Type': 'application/json' }, ...(body ? { body: JSON.stringify(body) } : {}) });
      if (result.token) { setToken(result.token); setCopied(false); setName(''); }
      await client.invalidateQueries({ queryKey: key });
    } catch (err) { setError(err instanceof Error ? err.message : t('remote.failed', 'Request failed.')); }
    finally { setBusy(false); }
  };
  const data = snapshot.data;
  const button = 'rounded bg-zinc-700 px-3 py-2 text-sm disabled:opacity-50';
  return <section className="settings-section">
    <div className="settings-section-header"><h2 className="settings-section-title">{t('remote.settingsTitle', 'Remote access')}</h2></div>
    {snapshot.isError && <p role="alert">{t('remote.loadFailed', 'Could not load remote access settings.')}</p>}
    {!data ? null : !data.enabled ? <p>{t('remote.off', 'Remote login is off. Change HOTSTEP_REMOTE_LOGIN in .env and restart to turn it on.')}</p> : <div className="space-y-4">
      <div><h3 className="font-semibold">{t('remote.addDevice', 'Add a device')}</h3>
        {data.code && <p className="my-2"><strong className="select-all text-xl tracking-widest">{data.code.code}</strong> · {t('remote.timeLeft', 'Time left')}: {Math.max(0, Math.ceil((data.code.expiresAt - Date.now()) / 1000))}s</p>}
        <button className={button} disabled={busy} onClick={() => void command('/code')}>{t('remote.newCode', 'Get a code')}</button>
      </div>
      {data.requests.map(item => <div key={item.id} className="rounded border border-zinc-600 p-3"><p>{item.name} · {item.address}</p><div className="mt-2 flex gap-2"><button className={button} disabled={busy} onClick={() => void command(`/requests/${encodeURIComponent(item.id)}/allow`)}>{t('remote.allow', 'Allow')}</button><button className={button} disabled={busy} onClick={() => void command(`/requests/${encodeURIComponent(item.id)}/deny`)}>{t('remote.deny', 'Deny')}</button></div></div>)}
      <div><h3 className="font-semibold">{t('remote.devices', 'Devices and tool tokens')}</h3>
        {data.devices.length === 0 && <p>{t('remote.noDevices', 'No devices or tool tokens yet.')}</p>}
        {data.devices.map(device => <div key={device.id} className="my-2 rounded border border-zinc-700 p-3"><p>{device.name} · {device.kind === 'tool' ? t('remote.tool', 'Tool') : t('remote.device', 'Device')}{device.current ? ` · ${t('remote.current', 'This device')}` : ''}</p><p className="text-sm">{t('remote.lastUsed', 'Last used')}: {new Date(device.lastUsedAt).toLocaleString()} · {t('remote.expires', 'Expires')}: {new Date(device.expiresAt).toLocaleString()}</p><button className={`${button} mt-2`} disabled={busy} onClick={() => void command(`/devices/${encodeURIComponent(device.id)}`, 'DELETE')}>{device.kind === 'tool' ? t('remote.revoke', 'Revoke') : t('remote.logOut', 'Log out')}</button></div>)}
      </div>
      <form className="space-y-2" onSubmit={event => { event.preventDefault(); void command('/tokens', 'POST', { name }); }}><label className="block">{t('remote.tokenName', 'Tool token name')}<input required maxLength={100} className="env-input ml-2" value={name} onChange={e => setName(e.target.value)} /></label><button className={button} disabled={busy}>{t('remote.createToken', 'Create tool token')}</button></form>
      {token && <div className="space-y-2"><p>{t('remote.tokenOnce', 'Copy this token now. It will not be shown again.')}</p><textarea readOnly aria-label={t('remote.tokenLabel', 'Tool token')} value={token} className="w-full select-all rounded border border-zinc-600 bg-zinc-900 p-2" /><button className={button} onClick={() => { void navigator.clipboard?.writeText(token).then(() => setCopied(true)).catch(() => setCopied(false)); }}>{copied ? t('remote.copied', 'Copied') : t('remote.copy', 'Copy')}</button></div>}
    </div>}
    {error && <p role="alert">{error}</p>}
  </section>;
}
