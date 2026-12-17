// layers.ts — the timeline's pure drawing maths: row heights and tops, which
// row carries the proposal lane, how a row's layer is read, and how a
// proposal's words pair with the words on screen.
//
// These are functions of the data, not of the scroll, so they live outside the
// component and can be reasoned about (and tested) without a DOM.
import {
  ROW_H,
  sameProposedLine,
  type EditLine,
  type ProposedLine,
  type SelectionSpan,
} from '../timingModel';

/** A chip never shrinks below this, so a very short word stays clickable. */
export const MIN_CHIP_PX = 10;
/** A row with the proposal lane above it: two 22px chips and the gaps. */
const DIFF_ROW_H = ROW_H + 24;
/** How far the current-line lane drops in an expanded row, clearing the run's. */
const DIFF_LANE = 24;

/** A signed seconds value at the preview's two-decimal resolution. Rounding
 *  first keeps a value like -0.001 from printing as `-0.00`. */
export const signed = (value: number): string => {
  const rounded = Math.round(value * 100) / 100;
  return `${rounded < 0 ? '-' : '+'}${Math.abs(rounded).toFixed(2)}`;
};

/** The layer a row is drawn as: its own tag, else its first tagged word. */
export function lineLayerOf(line: EditLine): 'lead' | 'backing' | 'adlib' {
  if (line.layer === 'backing' || line.layer === 'adlib') return line.layer;
  const tagged = line.words.find((w) => w.layer === 'backing' || w.layer === 'adlib');
  return tagged?.layer === 'backing' ? 'backing' : tagged?.layer === 'adlib' ? 'adlib' : 'lead';
}

/**
 * The row whose proposal is on show: the selected line, and only while the run
 * actually changes it. The comparison follows the selection rather than drawing
 * every changed row, which reads as noise at timeline widths.
 */
export function diffLineFor(
  lines: EditLine[],
  selection: SelectionSpan | null,
  proposed: ProposedLine[] | null | undefined,
): number | null {
  if (!selection) return null;
  const selected = lines[selection.focus.line];
  const proposedLine = proposed?.[selection.focus.line];
  return proposedLine &&
    proposedLine.words.length > 0 &&
    (!selected || !sameProposedLine(selected, proposedLine))
    ? selection.focus.line
    : null;
}

/**
 * Row heights and tops. The expanded row carries a second lane, so every row
 * below it moves down by the extra height: tops are a prefix sum, not
 * `index * ROW_H`.
 */
export function buildRowLayout(
  count: number,
  diffLine: number | null,
): { heights: number[]; tops: number[]; total: number } {
  const heights: number[] = [];
  const tops: number[] = [];
  let y = 0;
  for (let index = 0; index < count; index += 1) {
    const height = index === diffLine ? DIFF_ROW_H : ROW_H;
    heights.push(height);
    tops.push(y);
    y += height;
  }
  return { heights, tops, total: y };
}

/** The current-line lane drops in the expanded row; every other row is flat. */
export const laneTopFor = (index: number, diffLine: number | null): number =>
  index === diffLine ? DIFF_LANE : 0;

/**
 * The run and the file can disagree on word count — an insertion or a drop —
 * so pairing by index would report a delta against a different word. Pair by
 * text, nth occurrence; an unmatched word is new on this line.
 */
export function pairProposedWords(
  selected: EditLine | undefined,
  proposedLine: ProposedLine | undefined,
): Array<EditLine['words'][number] | undefined> {
  const out: Array<EditLine['words'][number] | undefined> = [];
  if (!selected || !proposedLine) return out;
  const used = new Set<number>();
  for (const fresh of proposedLine.words) {
    let match: EditLine['words'][number] | undefined;
    for (let i = 0; i < selected.words.length; i += 1) {
      const word = selected.words[i];
      if (!used.has(i) && word.word === fresh.word) {
        match = word;
        used.add(i);
        break;
      }
    }
    out.push(match);
  }
  return out;
}
