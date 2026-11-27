import { useEffect, useRef, useState, type FormEvent } from 'react';
import { layoutOf, loadRevision, normName, onOf } from '../../derive.ts';
import { engineName } from '../../definitions/engines.ts';
import type { EngineId } from '../../definitions/types.ts';
import { ui, useSay } from '../i18n/index.ts';
import { ix } from '../model/index.ts';
import { savedRecordsChanged } from '../services/changes.ts';
import type { ProfileRecord, ProfilesService } from '../services/profiles.ts';
import { recordName, sameRecordName } from '../services/record-names.ts';
import { useDesk } from '../store/desk.ts';
import { profileData, readProfile } from './profile-data.ts';
import { closeSave } from './save.ts';
import { useWfView } from './state.ts';

type Service = Extract<ProfilesService, { kind: 'server' }>;

function applyProfile(engine: EngineId, profile: ProfileRecord): void {
  const current = useDesk.getState();
  if (current.desk.engine !== engine) return;
  const loaded = readProfile(ix, engine, profile.data);
  const { mods, board } = loaded.layout ? layoutOf(ix, loaded.layout) : current;
  let desk = { ...current.desk, on: onOf(ix, mods, board), tier: loaded.layout?.tier ?? current.desk.tier };
  if (loaded.revision) desk = loadRevision(ix, desk, loaded.revision).desk;
  if (loaded.values && loaded.states) {
    desk = {
      ...desk,
      vals: { ...desk.vals, ...loaded.values.vals },
      auto: { ...desk.auto, ...loaded.values.auto },
      state: { ...desk.state, ...loaded.states },
    };
  }
  const words = ui('records.load', { name: profile.name });
  current.deskStep({ label: words, put: words }, () => current.applyDesk({ desk, mods, board }));
}

export function ServerProfiles({ service }: { service: Service }) {
  const engine = useDesk(s => s.desk.engine);
  return <Profiles key={engine} engine={engine} service={service} />;
}

function Profiles({ engine, service }: { engine: EngineId; service: Service }) {
  const say = useSay();
  const form = useWfView(s => s.saveOpen ? s.prefill : null);
  const open = useWfView(s => s.saveOpen);
  const [profiles, setProfiles] = useState<ProfileRecord[]>([]);
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [rename, setRename] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [content, setContent] = useState(false);
  const [replace, setReplace] = useState<string | null>(null);
  const lastRead = useRef(0);

  useEffect(() => {
    let active = true;
    const refresh = () => {
      const id = ++lastRead.current;
      void service.list(engine).then(rows => {
        if (!active || id !== lastRead.current) return;
        setProfiles(rows);
        setReady(true);
      }, () => {
        if (active && id === lastRead.current) setError(say(ui('records.readError')));
      });
    };
    refresh();
    window.addEventListener('focus', refresh);
    savedRecordsChanged.addEventListener('profiles', refresh);
    return () => {
      active = false;
      window.removeEventListener('focus', refresh);
      savedRecordsChanged.removeEventListener('profiles', refresh);
    };
  }, [engine, say, service]);

  const mutate = async (write: () => Promise<void>, done: () => void) => {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      await write();
      done();
      savedRecordsChanged.dispatchEvent(new Event('profiles'));
    } catch (err) {
      setError(err instanceof Error ? err.message : say(ui('records.writeError')));
      savedRecordsChanged.dispatchEvent(new Event('profiles'));
    } finally {
      setBusy(false);
    }
  };

  const save = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = recordName(normName(new FormData(event.currentTarget).get('name')), 100);
    if (!name || !ready) return;
    const existing = profiles.find(p => sameRecordName(p.name, name));
    if (existing && replace !== existing.name) {
      setReplace(existing.name);
      return;
    }
    const target = existing?.name ?? name;
    const desk = useDesk.getState().desk;
    if (desk.engine !== engine) return;
    const data = profileData(ix, desk, target, content);
    void mutate(() => service.save(engine, { name: target, data }, !!existing), () => {
      closeSave(true);
      setReplace(null);
    });
  };

  const renamed = (event: FormEvent<HTMLFormElement>, name: string) => {
    event.preventDefault();
    const next = normName(new FormData(event.currentTarget).get('name'));
    if (next && name !== next) void mutate(() => service.rename(engine, name, next), () => setRename(null));
  };

  return <>
    <div className="pre-group">{say(ui('records.profiles', { engine: engineName(engine) }))}</div>
    {open && <form key={form?.n} className="server-record-form" onSubmit={save}>
      <label>{say(ui('wf.name'))}<input id="saveName" name="name" required maxLength={100} defaultValue={form?.text ? say(JSON.parse(form.text)) : ''} onChange={() => setReplace(null)} /></label>
      <button type="button" className="small-btn" aria-pressed={content} onClick={() => setContent(!content)}>{say(ui('records.content'))}</button>
      <button className="small-btn primary" disabled={busy || !ready}>{say(ui(replace ? 'records.replace' : 'panel.save'))}</button>
      <button type="button" className="small-btn" onClick={() => { closeSave(true); setReplace(null); }}>{say(ui('stars.cancel'))}</button>
    </form>}
    {error && <p className="empty-note" role="alert">{error}</p>}
    {ready && !profiles.length && <p className="empty-note">{say(ui('records.empty'))}</p>}
    {profiles.map(p => <div className="server-record" key={p.name}>
      {rename === p.name ? <form className="server-record-form" onSubmit={event => renamed(event, p.name)}>
        <input name="name" aria-label={say(ui('wf.newName'))} required maxLength={100} defaultValue={p.name} />
        <button className="small-btn" disabled={busy}>{say(ui('wf.rename'))}</button>
        <button type="button" className="small-btn" onClick={() => setRename(null)}>{say(ui('stars.cancel'))}</button>
      </form> : <>
        <button type="button" className="small-btn server-record-name" aria-label={say(ui('records.load', { name: p.name }))} onClick={() => applyProfile(engine, p)}>{p.name}</button>
        <button type="button" className="small-btn" disabled={busy} aria-label={say(ui('wf.rename.label', { name: p.name }))} onClick={() => { setRename(p.name); setDeleting(null); }}>{say(ui('wf.rename'))}</button>
        <button type="button" className="small-btn" disabled={busy} aria-label={say(ui('wf.delete.label', { name: p.name }))} onBlur={() => setDeleting(null)} onClick={() => {
          if (deleting === p.name) void mutate(() => service.remove(engine, p.name), () => setDeleting(null));
          else setDeleting(p.name);
        }}>{say(ui(deleting === p.name ? 'wf.delete.armed' : 'wf.delete'))}</button>
      </>}
    </div>)}
  </>;
}

export function ServerProfileSave() {
  const say = useSay();
  const open = useWfView(s => s.saveOpen);
  return <button type="button" className="small-btn" id="saveBtn" aria-expanded={open} onClick={() => {
    if (open) closeSave(false);
    else useWfView.setState({ saveOpen: true, prefill: null });
  }}>{say(ui('panel.save'))}</button>;
}
