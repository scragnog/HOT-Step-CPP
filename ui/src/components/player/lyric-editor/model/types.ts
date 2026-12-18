// model/types.ts — the shapes the lyric editor edits.
//
// Only types live here, so every other module in `model/` can name `EditLine`
// without importing the rules that change it. `timingModel.ts` re-exports all
// of this, so importers did not have to move.

/** Which vocal stream a word or line belongs to. Absent means the lead. */
export type VocalLayer = 'lead' | 'backing' | 'adlib';

export interface EditWord {
  word: string;
  start: number;
  end: number;
  confidence?: number;
  source?: string;
  layer?: VocalLayer;
}

export interface EditLine {
  start: number;
  end: number;
  text: string;
  section?: string;
  /** The person listened to this line and placed it by ear. A fixture holds
   *  only checked lines, so this flag is what makes a fixture ground truth. */
  checked?: boolean;
  /** Untagged is the lead; a backing line may overlap the lead in time. */
  layer?: VocalLayer;
  words: EditWord[];
}

/** A word by position in the editor's line array. */
export interface WordRef {
  line: number;
  word: number;
}

/** One selected word. Kept as its own name because the word actions act on it. */
export type Selection = WordRef;

/**
 * A multi-word selection. `anchor` is where it started, `focus` is the end last
 * touched: a plain click resets both, a shift-click only moves `focus`. The
 * word actions always act on `focus`, so extending a selection never changes
 * which word a nudge would move.
 */
export interface SelectionSpan {
  anchor: WordRef;
  focus: WordRef;
}

export interface ResizeResult {
  lines: EditLine[];
  start: number;
  end: number;
  /** A lengthened word had nowhere to go before the audio ended. */
  noRoom: boolean;
}

export interface MergeResult {
  lines: EditLine[];
  at: number;
}

/**
 * A section as the sheet has it: a label, and the line where it starts.
 *
 * A section is not a row of its own. It is a label on the line where the singing
 * of it begins, and an unlabelled line belongs to the section above it, which is
 * what both the LRC writer and the aligner's cohort logic assume.
 */
export interface SectionRun {
  section: string;
  /** The line index the label sits on, i.e. where this run starts. */
  from: number;
}

/** The visible window, in the units the paging buttons work in. */
export interface PageView {
  scrollLeft: number;
  viewportPx: number;
  pxPerSec: number;
}

export interface ResizeOptions {
  autoShift: boolean;
  /** Audio duration, so a resize cannot push words past the end. */
  total: number;
}

/** One line of the sheet a run produced, as the review receives it. */
export interface ProposedLine {
  start: number;
  end: number;
  text: string;
  section?: string;
  words: Array<{
    word: string;
    start: number;
    end: number;
    confidence?: number;
    layer?: 'lead' | 'backing';
  }>;
}

/** One slot of a rewritten line, as the diff shows it. */
export interface LineTextChange {
  kind: 'same' | 'renamed' | 'added' | 'removed';
  from?: string;
  to?: string;
  start?: number;
  end?: number;
}

/** What rewriting a line's text would do, before any of it is written. */
export interface LineEditPlan {
  /** The row the plan belongs to: a split or merge between planning and
   *  applying must not write the plan onto the neighbour. */
  line: number;
  /** The line as it would be written. */
  edited: EditLine;
  renamed: number;
  added: number;
  removed: number;
  changes: LineTextChange[];
}
