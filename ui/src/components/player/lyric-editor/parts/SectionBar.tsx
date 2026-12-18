// SectionBar.tsx — one line's section label, committed on blur or Enter.
//
// The draft lives here and the component is keyed by the line and its label, so
// moving the playhead (or an undo) remounts it with the right value. That is
// the whole reason it is a component rather than an effect syncing state: a
// half-typed label must never be written by an autosave timer, and must not
// survive into another line's box.
import React, { useState } from 'react';
import { Plus, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { BTN } from '../editorStyles';
import type { SectionRun } from '../timingModel';

export interface SectionBarProps {
  line: number;
  section: string;
  onChange: (section: string) => void;
  onAdd: (name: string) => void;
  onDelete: (lineIndex: number) => void;
  onJump: (lineIndex: number) => void;
  /** The track's sections in order: one entry per place a label starts. */
  sections: SectionRun[];
}

export const SectionBar: React.FC<SectionBarProps> = ({
  line,
  section,
  onChange,
  onAdd,
  onDelete,
  onJump,
  sections,
}) => {
  const { t } = useTranslation();
  const [draft, setDraft] = useState(section);
  /** While the box has focus, its own text is what matters, not the card. */
  const [editing, setEditing] = useState(false);

  const commit = (value: string) => {
    const label = value.trim();
    setDraft(label);
    if (label !== section.trim()) onChange(label);
  };

  return (
    // On its own line within this row's controls: section chips grow with the
    // song, and sharing a line with the text box squeezed that box into wrapping
    // mid-word.
    <span className="flex basis-full flex-wrap items-center gap-1">
      {/* The card belongs to the box alone: hovering a chip or Add section
          should not explain the Section field, and while the box has focus the
          card would cover the text being edited. */}
      <ParamLabel
        label={t('lyrics.editor.section', 'Section')}
        info={t(
          'lyrics.editor.sectionInfo',
          'The label the player shows above this line, such as Verse 2 or Chorus. A section is a label on the line where it starts, not a row of its own: Add section starts one at the playhead — splitting the line there first when the playhead is inside it — and each chip below deletes a section from wherever you are. A line with no label belongs to the section above it.',
        )}
        openOnFocus={false}
        suppress={editing}
      >
        <input
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onFocus={() => setEditing(true)}
          onBlur={() => {
            setEditing(false);
            commit(draft);
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur();
            if (e.key === 'Escape') {
              setDraft(section);
              e.currentTarget.blur();
            }
          }}
          disabled={line < 0}
          placeholder={t('lyrics.editor.sectionNone', 'No section')}
          className="w-24 rounded border border-zinc-300 bg-transparent px-1 py-0.5 dark:border-white/10"
          aria-label={t('lyrics.editor.section', 'Section label for this line')}
        />
      </ParamLabel>
      <HintButton
        label={t('lyrics.editor.addSection', 'Add section')}
        info={t(
          'lyrics.editor.addSectionInfo',
          'Starts a section at the playhead with the name in the box. If the playhead is inside the line rather than before its first word, the line is split there first, so the new section gets its own line; no word changes its time either way.',
        )}
        className={BTN}
        onClick={() => onAdd(draft || section)}
      >
        <Plus size={11} /> {t('lyrics.editor.addSection', 'Add section')}
      </HintButton>
      {sections.map((run) => (
        <span
          key={`${run.section}-${run.from}`}
          className="flex items-center gap-0.5 rounded-full border border-violet-400/40 bg-violet-500/10 px-1.5 py-0.5 text-[10px] text-violet-300"
        >
          <button
            type="button"
            onClick={() => onJump(run.from)}
            aria-label={t(
              'lyrics.editor.jumpToSectionAria',
              'Jump to the {{section}} section on line {{line}}',
              { section: run.section, line: run.from + 1 },
            )}
            className="rounded-full px-0.5 hover:text-violet-100"
          >
            {run.section}
          </button>
          <HintButton
            label={t('lyrics.editor.deleteSection', 'Delete section')}
            info={t(
              'lyrics.editor.deleteSectionInfo',
              'Takes the {{section}} label off line {{line}}, where it starts. No lyric and no word time changes: the lines join the section above, and the words stay exactly where they are.',
              { section: run.section, line: run.from + 1 },
            )}
            className="flex h-3.5 w-3.5 items-center justify-center rounded-full text-violet-300 hover:bg-violet-500/30 hover:text-violet-100"
            onClick={() => onDelete(run.from)}
            ariaLabel={t('lyrics.editor.deleteSectionAria', 'Delete the {{section}} section', {
              section: run.section,
            })}
          >
            <X size={9} />
          </HintButton>
        </span>
      ))}
    </span>
  );
};

