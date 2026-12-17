// WordChip.tsx — one word on the timeline: the chip itself, its dotted
// underline when the aligner doubted it, and the two resize handles it grows
// while it is the focused word.
//
// Chips keep a plain `title` instead of the house hover card: they are hundreds
// of drag targets inside a scrolling pane, and a portalled card per chip would
// cost more than it explains. The name and times are on the chip and in its
// aria-label. A chip is also where a word gets retyped: a double-click (or F2
// on a focused chip) opens a text box over it.
import React, { memo, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { fmt, type EditWord } from '../timingModel';
import { MIN_CHIP_PX } from '../model/layers';
import { useWordGesturesRef } from './wordGesturesContext';

export interface WordChipProps {
  line: number;
  index: number;
  word: EditWord;
  /** Vertical offset of the current-word lane inside the row. */
  laneTop: number;
  pxPerSec: number;
  focused: boolean;
  selected: boolean;
  /** The written harmony: tinted apart from the lead. */
  backing: boolean;
  /** A just-applied repair moved this word; its reason is the ring's tooltip. */
  repaired?: string;
  /** The aligner was unsure of this word: dotted underline. */
  doubtful: boolean;
  /** The doubtful queue is currently pointing at this word: amber ring. */
  doubtfulCurrent?: boolean;
  /** Heard, not scripted: dashed underline and its own tooltip note. */
  adlib: boolean;
  /** Retype in place; absent when the row is read-only. The chip passes its
   *  own line and index, so the strip hands down one stable function instead
   *  of a closure per chip. */
  onRenameAtIndex?: (line: number, index: number) => void;
}

const WordChipView: React.FC<WordChipProps> = ({
  line,
  index,
  word,
  laneTop,
  pxPerSec,
  focused,
  selected,
  backing,
  repaired,
  doubtful,
  doubtfulCurrent,
  adlib,
  onRenameAtIndex,
}) => {
  const { t } = useTranslation();
  // The handlers live in a ref the timeline refreshes after every commit, so a
  // playhead tick leaves this chip alone: nothing in its props changes.
  const gestures = useWordGesturesRef().current;
  // A double-press is detected here rather than through `dblclick`: the chip's
  // pointerdown is cancelled by the drag gesture, and a cancelled pointerdown
  // may stop the browser's own double-click from arriving at all.
  const press = useRef<{ at: number } | null>(null);

  return (
    <button
      type="button"
      onPointerDown={(e) => {
        const now = performance.now();
        const last = press.current;
        press.current = { at: now };
        if (onRenameAtIndex && e.button === 0 && last && now - last.at < 450) {
          // The second press opens the text box instead of a drag: two presses
          // on one syllable is "retype", never "move it twice".
          press.current = null;
          e.preventDefault();
          e.stopPropagation();
          onRenameAtIndex(line, index);
          return;
        }
        gestures.startDrag(e, line, index);
      }}
      onPointerMove={gestures.dragMove}
      onPointerUp={gestures.endDrag}
      onPointerCancel={gestures.endDrag}
      // An option of the timeline listbox: "selected" is the same fact as the
      // dashed outline, in the form a screen reader reads.
      role="option"
      aria-selected={selected || focused}
      aria-current={doubtfulCurrent ? 'true' : undefined}
      aria-label={`${word.word}, ${fmt(word.start)} to ${fmt(word.end)}`}
      onKeyDown={(e) => {
        if (e.key === 'F2' && onRenameAtIndex) {
          e.preventDefault();
          onRenameAtIndex(line, index);
        }
      }}
      className={`pointer-events-auto absolute h-[22px] cursor-grab overflow-hidden rounded px-1 text-left text-[10px] leading-[22px] transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-300 ${
        focused
          ? 'z-20 bg-pink-500 text-white ring-2 ring-pink-300'
          : selected
            ? 'z-10 border border-dashed border-pink-400 bg-pink-500/10 text-white'
            : backing
              ? 'bg-sky-500/15 text-sky-300 hover:bg-sky-500/30'
              : 'bg-pink-500/15 text-pink-300 hover:bg-pink-500/30'
      }${doubtfulCurrent && !focused ? ' ring-2 ring-amber-400' : ''}${repaired ? ' ring-1 ring-amber-400' : ''}`}
      style={{
        top: 3 + laneTop,
        left: word.start * pxPerSec,
        width: Math.max(MIN_CHIP_PX, (word.end - word.start) * pxPerSec),
      }}
      data-tooltip={`${word.word} · ${fmt(word.start)} → ${fmt(word.end)}${doubtfulCurrent ? ' · current doubtful word' : ''}${repaired ? ` · repaired: ${repaired}` : ''}${adlib ? ' · heard, not in the lyrics' : ''}${backing ? ' · backing vocal' : ''}${onRenameAtIndex ? ' · double-click to retype' : ''}`}
    >
      <span
        className={`pointer-events-none block truncate${
          doubtful
            ? ' underline decoration-dotted decoration-amber-400 underline-offset-2'
            : adlib
              ? ' underline decoration-dashed decoration-violet-400 underline-offset-2'
              : ''
        }`}
      >
        {word.word}
      </span>
      {focused && (
        <>
          <span
            onPointerDown={(e) => gestures.startResize(e, line, index, 'left')}
            onPointerMove={gestures.resizeMove}
            onPointerUp={gestures.endResize}
            onPointerCancel={gestures.endResize}
            // 12 px, not the 6 px the line is drawn at: a thumb cannot land on
            // a 6 px edge, and the chip clips the extra width to its own box.
            className="pointer-events-auto absolute left-0 top-0 z-30 h-full w-3 cursor-ew-resize rounded-l bg-white/70"
            data-tooltip={t('lyrics.editor.resizeLeft', 'Drag to move the start of this word')}
          />
          <span
            onPointerDown={(e) => gestures.startResize(e, line, index, 'right')}
            onPointerMove={gestures.resizeMove}
            onPointerUp={gestures.endResize}
            onPointerCancel={gestures.endResize}
            className="pointer-events-auto absolute right-0 top-0 z-30 h-full w-3 cursor-ew-resize rounded-r bg-white/70"
            data-tooltip={t('lyrics.editor.resizeRight', 'Drag to change how long this word lasts')}
          />
        </>
      )}
    </button>
  );
};

/** The amber pointer above the doubtful word the queue is currently on. */
export const DoubtfulPointer: React.FC<{
  word: EditWord;
  laneTop: number;
  pxPerSec: number;
}> = ({ word, laneTop, pxPerSec }) => {
  const width = Math.max(MIN_CHIP_PX, (word.end - word.start) * pxPerSec);
  return (
    <span
      aria-hidden
      className="pointer-events-none absolute z-30 h-0 w-0 -translate-x-1/2 border-x-[5px] border-t-[7px] border-x-transparent border-t-amber-400 drop-shadow"
      style={{ left: word.start * pxPerSec + width / 2, top: laneTop }}
    />
  );
};

// Memoised: a tick, a scroll or a selection change elsewhere in the modal
// rebuilds the tree around it, and hundreds of chips reconciling for a playhead
// line that already moved itself is the cost this removes.
export const WordChip = memo(WordChipView);
