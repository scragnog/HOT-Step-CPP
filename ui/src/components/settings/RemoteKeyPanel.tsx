import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Eye, EyeOff } from 'lucide-react';
import { ParamLabel } from '../shared/ParamLabel';
import { getRemoteKey, setRemoteKey } from '../../services/remoteKey';

/** The key a server opened beyond this machine requires (HOTSTEP_REMOTE_KEY). Stored in this browser only. */
export function RemoteKeyPanel() {
  const { t } = useTranslation();
  const [value, setValue] = useState(getRemoteKey());
  const [visible, setVisible] = useState(false);
  // The key is read once at startup (auto-login, queries), so a change takes effect on reload.
  const apply = (key: string) => { setRemoteKey(key); window.location.reload(); };
  return <section className="settings-section">
    <div className="settings-section-header"><span className="settings-section-title">{t('settings.remoteKey.title')}</span></div>
    <div className="space-y-3 text-sm text-zinc-700 dark:text-zinc-300">
      <ParamLabel label={t('settings.remoteKey.label')} info={t('settings.remoteKey.info')} />
      <div className="env-password-wrapper">
        <input
          id="remote-key"
          type={visible ? 'text' : 'password'}
          className="env-input"
          value={value}
          autoComplete="off"
          onChange={e => setValue(e.target.value)}
          placeholder={t('settings.remoteKey.placeholder')}
        />
        <button type="button" className="env-password-toggle" onClick={() => setVisible(!visible)}
          title={visible ? t('settings.remoteKey.hide') : t('settings.remoteKey.show')}>
          {visible ? <EyeOff size={14} /> : <Eye size={14} />}
        </button>
      </div>
      <div className="flex gap-2">
        <button className="settings-save-btn" disabled={value.trim() === getRemoteKey()} onClick={() => apply(value)}>{t('settings.remoteKey.save')}</button>
        <button className="settings-save-btn" disabled={!getRemoteKey() && !value} onClick={() => apply('')}>{t('settings.remoteKey.clear')}</button>
      </div>
    </div>
  </section>;
}
