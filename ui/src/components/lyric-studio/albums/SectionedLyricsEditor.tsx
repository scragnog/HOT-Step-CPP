import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Loader2, RefreshCw } from 'lucide-react';
import { lireekApi } from '@/services/lireekApi';
import { replaceSection, splitSections } from '@/utils/lyrics/lyricSections';
import { errorMessage } from '@/utils/format/errorMessage';

/** One card per `[Tag]` section: edit the lines, change the tag, or have the LLM rewrite just that section. */
export const SectionedLyricsEditor: React.FC<{
  genId: number; lyrics: string; provider: string; model?: string;
  onSave: (lyrics: string) => void; showToast: (msg: string) => void;
}> = ({ genId, lyrics, provider, model, onSave, showToast }) => {
  const { t } = useTranslation();
  const [busy, setBusy] = useState<number | null>(null);
  const sections = splitSections(lyrics);
  // Controls are uncontrolled and remount when `lyrics` changes (key below), so a saved edit re-splits cleanly.
  const commit = (i: number, next: { tag?: string; body?: string }) => {
    const cur = sections[i];
    const out = replaceSection(lyrics, i, { tag: next.tag ?? cur.tag, body: next.body ?? cur.body });
    if (out !== lyrics) onSave(out);
  };
  const regenerate = async (i: number) => {
    if (!provider) { showToast('Select a refinement model first'); return; }
    setBusy(i);
    try {
      const { body } = await lireekApi.regenerateSection(genId, { provider_name: provider, model, tag: sections[i].tag, body: sections[i].body, lyrics });
      commit(i, { body });
    } catch (err) { showToast(`Regenerate failed: ${errorMessage(err)}`); }
    finally { setBusy(null); }
  };
  return (
    <div className="space-y-3">
      {sections.map((s, i) => (
        <div key={`${i}:${s.tag}:${s.body}`} className="rounded-xl bg-black/20 dark:bg-black/40 border border-zinc-200 dark:border-white/5 p-3 space-y-2">
          <div className="flex items-center gap-2">
            <input defaultValue={s.tag} placeholder={t('lyric.section.tagPlaceholder', '[Chorus]')}
              aria-label={t('lyric.section.tag', 'Section tag')}
              onBlur={e => { const v = e.target.value.trim(); if (v !== s.tag) commit(i, { tag: v }); }}
              className="flex-1 px-2 py-1 rounded-lg bg-transparent border border-zinc-300 dark:border-white/10 text-sm font-mono text-pink-400 focus:outline-none focus:border-pink-500/30" />
            <button onClick={() => void regenerate(i)} disabled={busy !== null}
              data-tooltip={t('lyric.section.regenerateHint', 'Ask the lyric LLM to rewrite only this section')}
              className="flex items-center gap-1.5 px-3 py-1 rounded-lg bg-purple-500/20 text-purple-300 hover:bg-purple-500/30 text-xs font-medium disabled:opacity-50">
              {busy === i ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3" />}
              {t('lyric.section.regenerate', 'Regenerate')}
            </button>
          </div>
          <textarea defaultValue={s.body.replace(/\n+$/, '')} rows={Math.max(3, s.body.trim().split('\n').length + 1)}
            aria-label={t('lyric.section.lines', 'Section lines')}
            onBlur={e => { if (e.target.value !== s.body.replace(/\n+$/, '')) commit(i, { body: e.target.value }); }}
            className="w-full p-2 rounded-lg bg-transparent text-sm text-zinc-800 dark:text-zinc-200 font-mono leading-relaxed focus:outline-none resize-y" />
        </div>
      ))}
    </div>
  );
};
