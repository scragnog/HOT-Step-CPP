// index.tsx — the starter shell. It uses every skin-api 0 export once, so it doubles as the
// reference and as the canary: `npx tsc -b` fails if the API drifts under it.
//
// Rules for a shell (docs/dev/skins.md#shell-skins):
//   - The default export is the root component. It takes no props. ShellHost has already
//     mounted the app runtime, the providers and the offline/restart/update overlays: never
//     call them yourself.
//   - Import only from this folder, '../../skin-api', 'react', 'lucide-react' and the kit
//     (components/shared/kit). `npm run lint` and `npm run check:skins` enforce it.
//   - No fetch, no localStorage: the API has hooks for data and useSkinStorage for preferences.

import React, { useState } from 'react';
import { Moon } from 'lucide-react';
import {
  ClassicPage,
  SKIN_API_VERSION,
  backend,
  cancel,
  generate,
  generateIntent,
  intentKit,
  openClassic,
  openInStudio,
  params,
  skinStorage,
  useActiveBackend,
  useAdapterFiles,
  useBackendModels,
  useBackends,
  useCapabilities,
  useEngineLog,
  useLanguage,
  useParam,
  useParamHistory,
  usePlugins,
  useQueue,
  useRecentSongs,
  useSkinStorage,
  useSongs,
  useTheme,
  useThemeSkin,
  useVram,
  useVstChain,
  useVstPlugins,
  vocalLanguages,
  useReferenceTracks,
  uploadRecording,
  yue2,
  type SkinIntent,
} from '../../skin-api';
import Select from '../../components/shared/kit/Select';
import { ParamControl } from './ParamControl';
import './starter.css';

const TABS = ['create', 'songs', 'engine', 'training', 'midi'] as const;
type Tab = (typeof TABS)[number];
const TUNING = ['inferenceSteps', 'guidanceScale', 'shift'];

// Compile-time examples: commands run only in response to a shell's own user actions.
const workflowExamples = [
  backend.selectModels,
  uploadRecording,
  yue2.generateScore,
  yue2.planScore,
  yue2.buildStart,
  yue2.buildGet,
  yue2.buildPlan,
  yue2.buildGenerate,
  yue2.buildCancel,
  yue2.buildKeep,
  yue2.buildUndo,
  yue2.buildDelete,
  yue2.buildPreview,
  yue2.buildDeleteAll,
];

const Create: React.FC = () => {
  const [caption, setCaption] = useSkinStorage('caption', '');
  const [lyrics, setLyrics] = useState('');
  const [seconds, setSeconds] = useState(20);
  const { items, active } = useQueue();
  const models = useBackendModels();
  const caps = useCapabilities();
  const history = useParamHistory();
  const ext = caps?.extensionIds[0]; // a knob this backend declares, if any
  const active0 = useActiveBackend();
  const references = useReferenceTracks();

  return (
    <>
      <section className="st-panel">
        <span className="st-title">Prompt</span>
        <textarea
          className="st-input"
          rows={2}
          placeholder="Style, mood, instruments"
          value={caption}
          onChange={(e) => setCaption(e.target.value)}
        />
        <textarea
          className="st-input"
          rows={4}
          placeholder="Lyrics (empty for an instrumental)"
          value={lyrics}
          onChange={(e) => setLyrics(e.target.value)}
        />
        <div className="st-row">
          {/* generate() returns at once; progress is in the queue below. Call it from a click. */}
          <button
            className="st-btn st-btn-on"
            disabled={!caption.trim()}
            onClick={() =>
              generate({ caption, lyrics, instrumental: !lyrics.trim(), duration: seconds })
            }
          >
            Generate
          </button>
          <input
            className="st-input"
            style={{ width: '5rem' }}
            type="number"
            min={5}
            aria-label="Seconds"
            value={seconds}
            onChange={(e) => setSeconds(Number(e.target.value))}
          />
          <span className="st-muted">{active} in the queue</span>
        </div>
        <div className="st-row">
          {/* A shell that builds its own request: intentKit() carries the app's resolver and defaults,
              generateIntent() sends the intent as built and resolves to the queue item id. */}
          <button
            className="st-btn"
            disabled={!caption.trim()}
            onClick={() => {
              const kit = intentKit();
              const id = active0?.id ?? 'ace';
              const intent: SkinIntent = {
                kind: 'create',
                compose: {},
                params: {
                  ...kit.resolveGenerationParams(
                    { ...kit.generationDefaults },
                    { backendId: id, settings: kit.settings.trigger },
                  ),
                  ...kit.settings.request,
                  caption,
                  lyrics,
                },
              };
              void generateIntent(intent).then((qid) => skinStorage.set('last-intent', qid));
            }}
          >
            Generate (own intent)
          </button>
          <span className="st-muted">last: {skinStorage.get('last-intent', 'none')}</span>
        </div>
      </section>

      <section className="st-panel">
        <div className="st-row">
          <span className="st-title st-bar-grow">Controls</span>
          <button className="st-btn" disabled={!history.canUndo} onClick={history.undo}>
            Undo
          </button>
          <button className="st-btn" disabled={!history.canRedo} onClick={history.redo}>
            Redo
          </button>
          {/* A transaction is one undo step, however many controls it touches. */}
          <button
            className="st-btn"
            onClick={() =>
              params.transaction('Reset tuning', () => TUNING.forEach((id) => params.reset(id)))
            }
          >
            Reset tuning
          </button>
        </div>
        {/* Model selects ship without options: fill them from the catalogue. */}
        <ParamControl id="ditModel" options={models?.buckets.dit} />
        {TUNING.map((id) => (
          <ParamControl key={id} id={id} />
        ))}
        {ext && <ParamControl id={ext} />}
        <span className="st-muted">
          Last: {history.cursor > 0 ? history.steps[history.cursor - 1].label : 'nothing yet'}
        </span>
        <span className="st-muted">
          {references.references.length} references · {workflowExamples.length} workflow commands
          available
        </span>
      </section>

      <section className="st-panel">
        <span className="st-title">Queue</span>
        {items.length === 0 && <span className="st-muted">Nothing queued.</span>}
        {items.map((i) => (
          <div key={i.id} className="st-row">
            <span className="st-bar-grow">
              {i.title}{' '}
              <span className="st-muted">
                {i.state}
                {i.stage ? ` · ${i.stage}` : ''}
              </span>
            </span>
            <span className="st-meter">
              <span className="st-meter-fill" style={{ width: `${i.progress}%` }} />
            </span>
            {i.error && <span className="st-error">{i.error}</span>}
            {(i.state === 'waiting' || i.state === 'running') && (
              <button className="st-btn" onClick={() => cancel(i.id)}>
                Cancel
              </button>
            )}
          </div>
        ))}
      </section>
    </>
  );
};

const Songs: React.FC = () => {
  const { songs } = useSongs();
  const recent = useRecentSongs('create');
  return (
    <>
      <section className="st-panel">
        <span className="st-title">Library ({songs.length})</span>
        {songs.slice(0, 8).map((s) => (
          <div key={s.id} className="st-row">
            <span className="st-bar-grow">
              {s.title}{' '}
              <span className="st-muted">
                {Math.round(s.duration)} s · {s.backend || '?'} · seed {s.seed || '?'}
              </span>
            </span>
            {/* Cover, stems, MIDI and repaint are not in api 0: hand off to classic. */}
            <button className="st-btn" onClick={() => openInStudio('cover', s.id)}>
              Cover studio
            </button>
          </div>
        ))}
      </section>
      <section className="st-panel">
        <span className="st-title">Latest from Create</span>
        {recent.songs.slice(0, 3).map((s) => (
          <div key={s.id}>
            <span className="st-muted">
              {s.title} · {s.backend || '?'} · {Object.keys(s.generationParams).length} saved params
            </span>
            <audio controls src={s.audioUrl} />
          </div>
        ))}
      </section>
    </>
  );
};

const Engine: React.FC = () => {
  const { backends } = useBackends();
  const vram = useVram();
  const { lines } = useEngineLog();
  const [showLog, setShowLog] = useSkinStorage('show-log', true);
  const models = useBackendModels();
  const plugins = usePlugins();
  const vstPlugins = useVstPlugins();
  const vstChain = useVstChain();
  const lmAdapters = useAdapterFiles('lm');
  const folder = useParam('adapterFolder').value;
  const ditAdapters = useAdapterFiles('dit', typeof folder === 'string' ? folder : '');
  const lang = useLanguage();
  const sizeGb = (bucket: string, file: string) => {
    const b = models?.sizes[bucket]?.[file];
    return b ? ` (${(b / 1e9).toFixed(1)} GB)` : '';
  };
  return (
    <>
      <section className="st-panel">
        <span className="st-title">Backend</span>
        <div className="st-row">
          {backends.map((b) => (
            <button
              key={b.id}
              className={`st-btn${b.active ? ' st-btn-on' : ''}`}
              onClick={() => void backend.switch(b.id)}
            >
              {b.name}
            </button>
          ))}
        </div>
        {vram && (
          <span className="st-muted">
            VRAM {vram.usedMb} / {vram.totalMb} MB
          </span>
        )}
        {models &&
          Object.entries(models.selected).map(([bucket, file]) => (
            <span key={bucket} className="st-muted">
              {bucket}: {file}
              {sizeGb(bucket, file)}
            </span>
          ))}
      </section>
      <section className="st-panel">
        <span className="st-title">Lists</span>
        <span className="st-muted">
          {plugins
            ? `${plugins.solvers.length} solvers, ${plugins.schedulers.length} schedulers, ${plugins.guidance.length} guidance`
            : 'plugins loading'}
          {' · '}
          {vstPlugins.length} VST plugins, {vstChain.length} in the chain
          {' · '}
          {ditAdapters.files.length} DiT adapters, {lmAdapters.files.length} LM adapters (
          {lmAdapters.files[0]?.kind ?? 'none'}) · {vocalLanguages().length} vocal languages
        </span>
        <div className="st-row">
          <span className="st-muted">App language:</span>
          {lang.available.map((l) => (
            <button
              key={l.code}
              className={`st-btn${l.code === lang.code ? ' st-btn-on' : ''}`}
              onClick={() => lang.setCode(l.code)}
            >
              {l.name}
            </button>
          ))}
        </div>
      </section>
      <section className="st-panel">
        <div className="st-row">
          <span className="st-title st-bar-grow">Engine log</span>
          <button className="st-btn" onClick={() => setShowLog(!showLog)}>
            {showLog ? 'Hide' : 'Show'}
          </button>
        </div>
        {showLog && (
          <div className="st-log">
            {lines
              .slice(-60)
              .map((l) => l.text)
              .join('\n')}
          </div>
        )}
      </section>
    </>
  );
};

const StarterApp: React.FC = () => {
  const [tab, setTab] = useSkinStorage<Tab>('tab', 'create');
  const theme = useTheme();
  const active = useActiveBackend();
  const { skin, setSkin, available } = useThemeSkin(); // optional: only if you wear the kit's colour skins

  return (
    <div className="st-page">
      <div className="st-bar">
        <span className="st-title">Starter shell</span>
        <span className="st-muted">
          api {SKIN_API_VERSION} · {active?.name ?? '…'}
        </span>
        <span className="st-bar-grow" />
        {TABS.map((t) => (
          <button
            key={t}
            className={`st-btn${tab === t ? ' st-btn-on' : ''}`}
            onClick={() => setTab(t)}
          >
            {t}
          </button>
        ))}
        <button className="st-btn" data-tooltip="Cycles system, light, dark" onClick={theme.cycle}>
          <Moon size={14} /> {theme.mode}
        </button>
        {available.length > 0 && (
          <Select<string>
            size="sm"
            className="w-36"
            value={skin ?? ''}
            onChange={(v) => setSkin(v || null)}
            aria-label="Colour skin"
            options={[
              { value: '', label: 'No skin' },
              ...available.map((a) => ({ value: a.id, label: a.name })),
            ]}
          />
        )}
        <button className="st-btn" onClick={openClassic}>
          Classic
        </button>
      </div>
      {tab === 'create' && <Create />}
      {tab === 'songs' && <Songs />}
      {tab === 'engine' && <Engine />}
      {/* A classic page, lazy-loaded inside this frame, for what the shell has not built. */}
      {tab === 'training' && <ClassicPage view="training-studio" className="st-panel" />}
      {tab === 'midi' && <ClassicPage view="midi-studio" className="st-panel" />}
    </div>
  );
};

export default StarterApp;
