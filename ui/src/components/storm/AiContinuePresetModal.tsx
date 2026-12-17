// AiContinuePresetModal.tsx — Preset manager for AI lyric/style continuation
// MDMAchine / A&E Concepts 2026 — STORM Streaming

import React from 'react';
import { useTranslation } from 'react-i18next';
import { X, Plus, Trash2 } from 'lucide-react';
import { PresetSyncNotices } from '@/components/shared/feedback/PresetSyncNotices';
import {
  BUILTIN_LYRIC_PRESETS,
  BUILTIN_STYLE_PRESETS,
  DEFAULT_TEMPLATE,
  aiContinueState,
  type AiPreset,
  type PresetCategory,
} from './aiContinuePresetModel';

const PresetPill: React.FC<{
  preset: AiPreset;
  category: PresetCategory;
  isUser?: boolean;
  firedId: string | null;
  onFire: (preset: AiPreset, category: PresetCategory) => void;
  onDelete: (category: PresetCategory, id: string) => void;
}> = ({ preset, category, isUser, firedId, onFire, onDelete }) => {
  const { t } = useTranslation();
  return (
    <div className="flex items-center gap-0.5 group">
      <button
        onClick={() => onFire(preset, category)}
        className={`text-[10px] px-2 py-0.5 rounded-l-md font-medium transition-all ${
          firedId === preset.id
            ? 'bg-green-600 text-white scale-95'
            : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-300 hover:bg-violet-600 hover:text-white'
        }`}
      >
        {firedId === preset.id ? t('storm.aiContinue.fired', '✓ fired') : preset.label}
      </button>
      {isUser ? (
        <button
          onClick={() => onDelete(category, preset.id)}
          aria-label={t('storm.aiContinue.deletePreset', 'Delete preset')}
          className="text-[9px] px-1 py-0.5 rounded-r-md bg-zinc-100 dark:bg-zinc-800 text-zinc-500 dark:text-zinc-400 hover:bg-red-500/15 hover:text-red-600 dark:hover:text-red-400 transition-colors opacity-0 group-hover:opacity-100"
        >
          <Trash2 size={8} />
        </button>
      ) : (
        <span className="w-0 rounded-r-md bg-zinc-100 dark:bg-zinc-800" />
      )}
    </div>
  );
};

const PresetSection: React.FC<{
  category: PresetCategory;
  builtins: AiPreset[];
  user: AiPreset[];
  firedId: string | null;
  onFire: (preset: AiPreset, category: PresetCategory) => void;
  onDelete: (category: PresetCategory, id: string) => void;
  newLabel: string;
  newValue: string;
  onLabelChange: (value: string) => void;
  onValueChange: (value: string) => void;
  onAdd: () => void;
}> = ({
  category,
  builtins,
  user,
  firedId,
  onFire,
  onDelete,
  newLabel,
  newValue,
  onLabelChange,
  onValueChange,
  onAdd,
}) => {
  const { t } = useTranslation();
  return (
    <div className="space-y-3">
      <div>
        <div className="text-[9px] text-zinc-500 dark:text-zinc-400 uppercase tracking-wider mb-1.5">
          {t('storm.aiContinue.builtIn', 'Built-in')}
        </div>
        <div className="flex flex-wrap gap-1">
          {builtins.map((p) => (
            <PresetPill
              key={p.id}
              preset={p}
              category={category}
              firedId={firedId}
              onFire={onFire}
              onDelete={onDelete}
            />
          ))}
        </div>
      </div>
      <div>
        <div className="text-[9px] text-zinc-500 dark:text-zinc-400 uppercase tracking-wider mb-1.5">
          {t('storm.aiContinue.myPresets', 'My Presets')}
        </div>
        {user.length > 0 && (
          <div className="flex flex-wrap gap-1 mb-2">
            {user.map((p) => (
              <PresetPill
                key={p.id}
                preset={p}
                category={category}
                isUser
                firedId={firedId}
                onFire={onFire}
                onDelete={onDelete}
              />
            ))}
          </div>
        )}
        <div className="space-y-1.5 p-2 rounded-lg bg-zinc-50 dark:bg-zinc-900/50 border border-zinc-200 dark:border-zinc-800">
          <input
            type="text"
            value={newLabel}
            onChange={(e) => onLabelChange(e.target.value)}
            placeholder={t(
              'storm.aiContinue.labelPlaceholder',
              'Button label (e.g. My vibe shift)',
            )}
            className="w-full px-2 py-1 rounded bg-white dark:bg-zinc-800 border border-zinc-300 dark:border-zinc-700 text-[10px] text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-violet-500/40 transition-colors"
          />
          <input
            type="text"
            value={newValue}
            onChange={(e) => onValueChange(e.target.value)}
            placeholder={t(
              'storm.aiContinue.valuePlaceholder',
              'Direction sent to AI (e.g. shift toward jazz influences)',
            )}
            onKeyDown={(e) => {
              if (e.key === 'Enter') onAdd();
            }}
            className="w-full px-2 py-1 rounded bg-white dark:bg-zinc-800 border border-zinc-300 dark:border-zinc-700 text-[10px] text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-violet-500/40 transition-colors"
          />
          <button
            onClick={onAdd}
            disabled={!newLabel.trim() || !newValue.trim()}
            className="flex items-center gap-1 text-[9px] px-2 py-0.5 rounded bg-violet-600 hover:bg-violet-500 text-white font-medium transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <Plus size={9} /> {t('storm.aiContinue.add', 'Add preset')}
          </button>
        </div>
      </div>
    </div>
  );
};

// ── Props ────────────────────────────────────────────────────────────────────
interface AiContinuePresetModalProps {
  isOpen: boolean;
  onClose: () => void;
  /** called when user clicks a preset — fires immediately as one-shot direction */
  onPresetFire: (preset: AiPreset, category: PresetCategory) => void;
  /** called when template changes */
  onTemplateChange: (template: string) => void;
}

// ── Component ─────────────────────────────────────────────────────────────────
export const AiContinuePresetModal: React.FC<AiContinuePresetModalProps> = ({
  isOpen,
  onClose,
  onPresetFire,
  onTemplateChange,
}) => {
  const server = aiContinueState();
  const { t } = useTranslation();
  const styleSnap = React.useSyncExternalStore(server.style.subscribe, server.style.getSnapshot);
  const lyricSnap = React.useSyncExternalStore(server.lyric.subscribe, server.lyric.getSnapshot);
  const templateSnap = React.useSyncExternalStore(
    server.template.subscribe,
    server.template.getSnapshot,
  );
  const [tab, setTab] = React.useState<'style' | 'lyric' | 'template'>('style');
  const template = templateSnap.value;
  const [newLabel, setNewLabel] = React.useState('');
  const [newValue, setNewValue] = React.useState('');
  const [firedId, setFiredId] = React.useState<string | null>(null);

  // Closing clears the half-typed preset. Render-time, keyed on the close, so
  // reopening starts blank without an effect pass.
  const [wasOpen, setWasOpen] = React.useState(isOpen);
  if (isOpen !== wasOpen) {
    setWasOpen(isOpen);
    if (!isOpen) {
      setNewLabel('');
      setNewValue('');
    }
  }

  React.useEffect(() => {
    void server.style.load();
    void server.lyric.load();
    void server.template.hydrate();
  }, [server]);

  // Keep StormLiveControls' own loadTemplate()-seeded copy in step with the
  // hydrated or edited value. The callback lives in a ref so an inline parent
  // callback cannot re-fire the effect for an unchanged template.
  const onTemplateChangeRef = React.useRef(onTemplateChange);
  React.useEffect(() => {
    onTemplateChangeRef.current = onTemplateChange;
  });
  React.useEffect(() => {
    onTemplateChangeRef.current(template);
  }, [template]);

  const userPresets = (snap: typeof styleSnap): AiPreset[] =>
    snap.entries.map((e) => ({ id: e.key, label: e.body.label, value: e.body.value }));
  const userStylePresets = userPresets(styleSnap);
  const userLyricPresets = userPresets(lyricSnap);

  const addPreset = (category: PresetCategory) => {
    const label = newLabel.trim(),
      value = newValue.trim();
    if (!label || !value) return;
    // A failed create stays in the list with its content, to reapply or discard.
    void server[category].create({ label, value });
    setNewLabel('');
    setNewValue('');
  };

  const deletePreset = (category: PresetCategory, key: string) => {
    void server[category].remove(key);
  };

  const firePreset = (preset: AiPreset, category: PresetCategory) => {
    setFiredId(preset.id);
    setTimeout(() => setFiredId(null), 1200);
    onPresetFire(preset, category);
  };

  const handleTemplateChange = (val: string) => {
    server.template.edit(val);
  };

  if (!isOpen) return null;

  const tabBtn = (id: typeof tab, label: string) => (
    <button
      onClick={() => setTab(id)}
      className={`flex-1 py-1.5 text-xs font-medium rounded-lg transition-colors ${
        tab === id
          ? 'bg-violet-600 text-white'
          : 'text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-800'
      }`}
    >
      {label}
    </button>
  );

  return (
    <>
      <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm" onClick={onClose} />
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 pointer-events-none">
        <div
          className="w-full max-w-lg bg-white dark:bg-zinc-900/98 rounded-2xl border border-zinc-200 dark:border-zinc-700 shadow-2xl pointer-events-auto overflow-hidden"
          onClick={(e) => e.stopPropagation()}
        >
          {/* Header */}
          <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-200 dark:border-zinc-800">
            <div className="flex items-center gap-2">
              <span className="text-sm font-bold text-zinc-900 dark:text-white">
                {t('storm.aiContinue.title', '🤖 AI Continue Presets')}
              </span>
            </div>
            <button
              onClick={onClose}
              aria-label={t('common.close', 'Close')}
              className="p-1 rounded text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-800 transition-colors"
            >
              <X size={15} />
            </button>
          </div>

          {/* Tabs */}
          <div className="flex gap-1 px-4 pt-3">
            {tabBtn('style', t('storm.aiContinue.styleTab', '🎨 Style Presets'))}
            {tabBtn('lyric', t('storm.aiContinue.lyricTab', '🎤 Lyric Presets'))}
            {tabBtn('template', t('storm.aiContinue.templateTab', '⚙ Template'))}
          </div>

          {/* Body */}
          <div className="px-4 py-3 max-h-[60vh] overflow-y-auto">
            {tab !== 'template' && (
              <div className="mb-2">
                <PresetSyncNotices
                  collection={server[tab]}
                  snapshot={tab === 'style' ? styleSnap : lyricSnap}
                  labelOf={(b) => b.label}
                />
              </div>
            )}
            {tab === 'style' && (
              <PresetSection
                category="style"
                builtins={BUILTIN_STYLE_PRESETS}
                user={userStylePresets}
                firedId={firedId}
                onFire={firePreset}
                onDelete={deletePreset}
                newLabel={newLabel}
                newValue={newValue}
                onLabelChange={setNewLabel}
                onValueChange={setNewValue}
                onAdd={() => addPreset('style')}
              />
            )}
            {tab === 'lyric' && (
              <PresetSection
                category="lyric"
                builtins={BUILTIN_LYRIC_PRESETS}
                user={userLyricPresets}
                firedId={firedId}
                onFire={firePreset}
                onDelete={deletePreset}
                newLabel={newLabel}
                newValue={newValue}
                onLabelChange={setNewLabel}
                onValueChange={setNewValue}
                onAdd={() => addPreset('lyric')}
              />
            )}
            {tab === 'template' && (
              <div className="space-y-2">
                {templateSnap.error && (
                  <div
                    className="flex items-center justify-between gap-2 px-2 py-1.5 rounded-lg bg-red-500/10 border border-red-500/40 text-[10px] text-red-700 dark:text-red-300"
                    role="alert"
                  >
                    <span className="flex-1">
                      {templateSnap.status === 'conflict'
                        ? t(
                            'storm.aiContinue.staleConflict',
                            '{{error}} Your edit is still shown below and is not being saved.',
                            { error: templateSnap.error },
                          )
                        : t('storm.aiContinue.stale', '{{error}} Your edit is still shown below.', {
                            error: templateSnap.error,
                          })}
                    </span>
                    {templateSnap.status === 'conflict' && templateSnap.serverValue !== null && (
                      <button
                        onClick={() => server.template.useServer()}
                        className="underline flex-shrink-0"
                      >
                        {t('storm.aiContinue.useTheirs', 'Use theirs')}
                      </button>
                    )}
                    <button
                      onClick={() => void server.template.reapply()}
                      className="underline flex-shrink-0"
                    >
                      {templateSnap.status === 'conflict'
                        ? t('storm.aiContinue.reapplyMine', 'Reapply mine')
                        : t('storm.aiContinue.retry', 'Retry')}
                    </button>
                  </div>
                )}
                <p className="text-[10px] text-zinc-500 leading-relaxed">
                  {t('storm.aiContinue.templateIntro', 'Raw prompt sent to the LLM. Tokens:')}{' '}
                  <code className="text-violet-400">{'\\{direction\\}'}</code>{' '}
                  {t('storm.aiContinue.directionHint', '(replaced with direction hint if set)')},{' '}
                  <code className="text-violet-400">{'\\{lyrics\\}'}</code>{' '}
                  {t('storm.aiContinue.currentLyrics', '(current lyrics)')},{' '}
                  <code className="text-violet-400">{'\\{style\\}'}</code>{' '}
                  {t('storm.aiContinue.currentCaption', '(current caption)')}.
                </p>
                <textarea
                  value={template}
                  onChange={(e) => handleTemplateChange(e.target.value)}
                  rows={10}
                  className="w-full px-2.5 py-2 rounded-lg bg-zinc-50 dark:bg-zinc-800 border border-zinc-300 dark:border-zinc-700 text-[10px] text-zinc-900 dark:text-zinc-200 font-mono outline-none resize-none focus:border-violet-500/50 transition-colors"
                />
                <button
                  onClick={() => handleTemplateChange(DEFAULT_TEMPLATE)}
                  className="text-[9px] px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-300 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                >
                  {t('storm.aiContinue.resetDefault', 'Reset to default')}
                </button>
              </div>
            )}
          </div>

          {/* Footer note */}
          <div className="px-4 py-2 border-t border-zinc-200 dark:border-zinc-800">
            <p className="text-[9px] text-zinc-500 dark:text-zinc-400">
              {t(
                'storm.aiContinue.footer',
                "Clicking a preset fires immediately — doesn't wait for the interval. Direction field sets the persistent hint picked up each interval.",
              )}
            </p>
          </div>
        </div>
      </div>
    </>
  );
};
