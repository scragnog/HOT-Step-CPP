import { RotateCcw } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { VOCAL_OCTAVES, pendingLyrics } from '../yue2BuildModel';
import type { PageProps } from '../buildPageTypes';
import type { useBuildState } from '../hooks/useBuildState';

export function BuildLyricsColumn({
  p,
  b,
}: {
  p: PageProps;
  b: ReturnType<typeof useBuildState>;
}) {
  const { t } = useTranslation();
  const {
    done,
    items,
    rangeLabel,
    nameOf,
    next,
    editable,
    shown,
    drafts,
    setDrafts,
    candidates,
    current,
    caption,
    setCaption,
  } = b;
  return (
    <div className="min-h-0 flex flex-col border-r border-zinc-200 dark:border-white/10">
      <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-3">
        <div className="flex items-center gap-2">
          <p className="flex-1 text-xs font-semibold uppercase tracking-wide text-zinc-500">
            {done
              ? 'Done'
              : items.length
                ? `Building: ${rangeLabel || nameOf(items[next])}`
                : 'Nothing to build yet'}
          </p>
          {p.lyrics !== p.prepareLyrics && (
            <button
              type="button"
              onClick={() => void p.onApplyLyrics(p.prepareLyrics)}
              disabled={!editable}
              data-tooltip="Replace this build's lyrics with the Prepare page's, for every section not yet built"
              className="text-xs text-zinc-500 hover:text-cyan-600 disabled:opacity-40"
            >
              Use Prepare lyrics
            </button>
          )}
        </div>
        {shown.map(({ item, lines }) => (
          <div key={item.id} className="space-y-1">
            <div className="flex items-center gap-2">
              <p className="flex-1 text-xs font-semibold text-zinc-700 dark:text-zinc-200">
                {nameOf(item)}
              </p>
              {p.onOccurrenceOctave && !item.improv && (
                <div
                  className="w-32"
                  data-tooltip="Sings this section's vocal line an octave up or down from the score. Other copies of the section keep theirs."
                >
                  <StyledSelect
                    size="sm"
                    aria-label={`Vocal octave for ${nameOf(item)}`}
                    value={item.octave ?? 0}
                    disabled={!editable}
                    onChange={(v) => p.onOccurrenceOctave?.({ [item.id]: Number(v) })}
                    options={VOCAL_OCTAVES}
                  />
                </div>
              )}
              {lines !== null && (item.lyrics !== undefined || item.id in drafts) && (
                <button
                  type="button"
                  disabled={!editable}
                  onClick={() => {
                    setDrafts((d) =>
                      Object.fromEntries(Object.entries(d).filter(([id]) => id !== item.id)),
                    );
                    if (item.lyrics !== undefined) p.onOccurrenceLyrics({ [item.id]: null });
                  }}
                  data-tooltip="Sing this build's lyrics for this section again"
                  className="flex items-center gap-1 text-xs text-zinc-500 hover:text-cyan-600 disabled:opacity-40"
                >
                  <RotateCcw className="w-3 h-3" />
                  Reset
                </button>
              )}
            </div>
            {lines === null ? (
              <p className="text-xs text-zinc-500">{t('cover.build.instrumentalNoLyrics', 'Instrumental: no lyrics for this section.')}</p>
            ) : (
              <textarea
                value={drafts[item.id] ?? lines}
                disabled={!editable}
                maxLength={20000}
                spellCheck={false}
                rows={Math.min(14, Math.max(3, (drafts[item.id] ?? lines).split('\n').length + 1))}
                aria-label={`Lyrics for ${nameOf(item)}`}
                onChange={(e) => {
                  const text = e.target.value;
                  setDrafts((d) => ({ ...d, [item.id]: text }));
                }}
                className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/30 p-2 font-mono text-sm leading-relaxed text-zinc-800 dark:text-zinc-200"
              />
            )}
          </div>
        ))}
        {shown.length > 0 && (
          <p className="text-xs text-zinc-500">
            Edits apply to this section only, when you generate. The Prepare page, the dataset and
            other copies of the section keep theirs.
            {candidates.length && Object.keys(pendingLyrics(drafts, current)).length
              ? ' Takes made with the old lyrics can no longer be kept.'
              : ''}
          </p>
        )}
      </div>
      {/* This section's caption, under its lyrics at the foot of the column. */}
      {!done && (
        <div className="space-y-1 border-t border-zinc-200 dark:border-white/10 p-4">
          <div className="flex items-center gap-2">
            <ParamLabel
              label="Caption"
              className="flex-1 text-xs text-zinc-500"
              info="The caption for this section's takes, starting from the build's. Edit it to steer this section only; the next section starts from the build's again. It changes what is composed (the AR), and the adapter trigger is still added. The sound of the whole song is rendered (the NAR) with one caption: a take's preview uses its own for everything it plays, and Render Final Song uses the build's for the whole song. Hover a take's name to see the prompt it was sent; ✎ marks a take with its own caption."
            />
            {caption !== p.caption && (
              <button
                type="button"
                onClick={() => setCaption(p.caption)}
                data-tooltip="Back to the build's caption"
                aria-label="Back to the build's caption"
                className="rounded p-1 text-zinc-500 hover:text-cyan-600"
              >
                <RotateCcw className="w-3 h-3" />
              </button>
            )}
          </div>
          <textarea
            value={caption}
            maxLength={4000}
            rows={4}
            placeholder="The build's caption"
            aria-label="Caption for this section's takes"
            onChange={(e) => setCaption(e.target.value)}
            className="block w-full min-h-[5.5rem] resize-y rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/30 p-2 text-xs text-zinc-800 dark:text-zinc-200"
          />
        </div>
      )}
    </div>
  );
}
