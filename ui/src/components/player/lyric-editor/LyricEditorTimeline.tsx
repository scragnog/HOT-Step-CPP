// LyricEditorTimeline.tsx — the scrolling map: ruler, one row per line, a chip
// per word, the drag readout, the playhead, and the paging arrows.
//
// It draws. What a gesture may do to a word is `timingModel`'s rule and where
// the pointer is relative to the window is `useWordGestures`' problem; this
// component only turns the two into elements.
//
// The pieces that are not wiring live beside it: a word's chip and its resize
// handles are `parts/WordChip.tsx`, the retype box is `parts/ChipEditor.tsx`,
// and the row layout, layer reading and proposal pairing are `model/layers.ts`.
//
// While an alignment preview is open, the selected line grows a second lane
// above its words, carrying the run's placements as dashed amber chips on the
// same time scale. The run is on top and the line on screen below, the same
// way the review strip reads. Two lanes rather than two chips on top of each
// other: a moved word overlaps what it replaces, and an overlap shows neither
// shape. Only the selected line is expanded — every changed row is stripes.

import React, { useCallback, useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import { PAN_BTN } from './editorStyles';
import {
  BOTTOM_PAD,
  PAN_END_PAD_PX,
  ROW_H,
  RULER_H,
  fmt,
  refKey,
  rulerTicks,
  selectedKeys,
  type EditLine,
  type ProposedLine,
  type SelectionSpan,
  type WordRef,
} from './timingModel';
import {
  MIN_CHIP_PX,
  buildRowLayout,
  diffLineFor,
  laneTopFor,
  lineLayerOf,
  pairProposedWords,
  signed,
} from './model/layers';
import type { DragLabel, WordGestures } from './useWordGestures';
import { useLatest } from '@/hooks/useLatest';
import { ChipEditor } from './parts/ChipEditor';
import { LineTools } from './parts/LineTools';
import { TimelineMinimap } from './parts/TimelineMinimap';
import { DoubtfulPointer, WordChip } from './parts/WordChip';
import { WordGesturesContext } from './parts/wordGesturesContext';

/** The word the playhead is inside, in reading order; null between two words. */
function wordUnderPlayhead(
  lines: EditLine[],
  time: number,
): { li: number; word: EditLine['words'][number] } | null {
  for (let li = 0; li < lines.length; li++) {
    for (const word of lines[li].words) {
      if (time >= word.start && time < word.end) return { li, word };
    }
  }
  return null;
}

export interface LyricEditorTimelineProps {
  lines: EditLine[];
  /** The selected span, not one word: a range is what re-alignment works on. */
  selection: SelectionSpan | null;
  /** Select every word on a line; `extend` is a shift-click. */
  onLineSelect: (lineIndex: number, extend: boolean) => void;
  /** Tick a line as placed by ear. The fixture store keeps only those lines. */
  onLineCheck: (lineIndex: number) => void;
  /** Retype a word where it is. Opened by a double-click or F2 on its chip. */
  onRenameWord?: (ref: WordRef, text: string) => void;
  /** Words the aligner was unsure of, keyed `line:word`, underlined here. */
  doubtful?: ReadonlySet<string>;
  /** The doubtful word the queue currently points at, keyed `line:word`. */
  doubtfulCurrent?: string | null;
  /** Words the recogniser heard but the sheet never asked for, marked apart. */
  adlib?: ReadonlySet<string>;
  /** Words a just-applied repair moved, keyed `line:word`, with its reason. */
  repaired?: ReadonlyMap<string, string>;
  /** A run's sheet while its preview is open: each row draws these words over
   *  the current ones at their proposed times, so the change is read in place. */
  proposed?: ProposedLine[] | null;
  currentTime: number;
  total: number;
  pxPerSec: number;
  /** The scroller's measured width, for the minimap's window box. */
  viewportPx: number;
  /** The scroller's current left offset, for the same box. */
  scrollLeft: number;
  scrollerRef: React.RefObject<HTMLDivElement | null>;
  onScrollLeft: (left: number) => void;
  /** Centre the window on a time chosen on the minimap. */
  onJumpToTime: (time: number) => void;
  /** The readout for the gesture in flight, from `useWordGestures().data`. */
  dragLabel: DragLabel | null;
  /** The gesture handlers: drag, resize, pan. This row cannot reach the state. */
  gestures: WordGestures;
  canPageLeft: boolean;
  canPageRight: boolean;
  onPage: (dir: -1 | 1) => void;
}

export const LyricEditorTimeline: React.FC<LyricEditorTimelineProps> = ({
  lines,
  selection,
  onLineSelect,
  onLineCheck,
  onRenameWord,
  doubtful,
  doubtfulCurrent,
  adlib,
  repaired,
  proposed,
  currentTime,
  total,
  pxPerSec,
  viewportPx,
  scrollLeft,
  scrollerRef,
  onScrollLeft,
  onJumpToTime,
  dragLabel,
  gestures,
  canPageLeft,
  canPageRight,
  onPage,
}) => {
  const { t } = useTranslation();
  /** The chip whose text box is open, if any. */
  const [editing, setEditing] = useState<{ line: number; word: number } | null>(null);
  // The ruler is this row's own concern: it is thinned to the current zoom, so
  // the labels exist only where they are drawn.
  const ticks = useMemo(() => rulerTicks(total, pxPerSec), [total, pxPerSec]);
  // One Set for the whole row strip: selected state is read per chip and a
  // linear search of the selection inside a render would be quadratic.
  const active = useMemo(() => selectedKeys(lines, selection), [lines, selection]);
  const focusKey = selection ? refKey(selection.focus) : '';
  const selected = selection ? lines[selection.focus.line] : undefined;
  const proposedLine = selection ? proposed?.[selection.focus.line] : undefined;
  const diffLine = useMemo(
    () => diffLineFor(lines, selection, proposed),
    [lines, selection, proposed],
  );
  const paired = useMemo(() => pairProposedWords(selected, proposedLine), [selected, proposedLine]);
  // `proposedToLine` recomputes a line's bounds rather than trusting the
  // server's `start`, so the offset is measured from the earliest word too.
  const proposalStart =
    proposedLine && proposedLine.words.length > 0
      ? Math.min(...proposedLine.words.map((word) => word.start))
      : 0;
  const rows = useMemo(() => buildRowLayout(lines.length, diffLine), [lines.length, diffLine]);
  // The chips read the handlers through this ref, so their props do not change
  // when a playhead tick rebuilds this strip. `useLatest` writes it after the
  // commit, because a ref write during render is a lint error.
  const gesturesRef = useLatest(gestures);
  // One callback for the whole strip: a closure per chip would defeat the memo.
  const beginRename = useCallback((line: number, word: number) => setEditing({ line, word }), []);

  // What a screen reader should hear as the playhead crosses a word. The text
  // only changes when the word does, which is what makes a polite live region
  // useful here instead of a stream of ticks. A plain walk, not a memo: the
  // playhead is one of the inputs, so the answer changes on almost every render
  // and a memo could only add a cache that never hits.
  const underPlayhead = wordUnderPlayhead(lines, currentTime);
  const spokenWord = underPlayhead
    ? t('lyrics.editor.playheadWord', 'Line {{line}}: {{word}}, {{start}} to {{end}}', {
        line: underPlayhead.li + 1,
        word: underPlayhead.word.word,
        start: fmt(underPlayhead.word.start),
        end: fmt(underPlayhead.word.end),
      })
    : '';

  return (
    <WordGesturesContext.Provider value={gesturesRef}>
      {/* The strip is a row of the editor, not an overlay: the timeline keeps a
          usable height on a short screen and the minimap never covers a chip.
          160 px is one lane per line plus the ruler — a placing surface, not the
          old 240 px promise that the toolbars above had already spent. */}
      <div className="flex min-h-[160px] flex-1 flex-col">
        <div className="relative flex min-h-0 flex-1">
        <div
          ref={scrollerRef}
          onScroll={(e) => onScrollLeft(e.currentTarget.scrollLeft)}
          // The pan's capture lives on this pane, so the move and release
          // handlers have to be here too: captured events are retargeted to the
          // pane, not to the content the pointer went down on.
          onPointerMove={gestures.movePan}
          onPointerUp={gestures.endPan}
          onPointerCancel={gestures.cancelPan}
          onLostPointerCapture={gestures.cancelPan}
          className="relative flex-1 touch-pan-y overflow-auto"
          data-tooltip={t('lyrics.editor.panHint', 'Drag the timeline to pan, click to seek')}
          // A list of words, in reading order, that more than one of can be
          // selected. The chips are the options; the rows are their groups.
          role="listbox"
          aria-multiselectable="true"
          aria-label={t('lyrics.editor.timelineLabel', 'Word timings')}
        >
          {lines.length === 0 ? (
            <div className="p-6 text-center text-xs text-zinc-500">
              {t(
                'lyrics.editor.noWords',
                'This track has no word timings to edit. Run Retranscribe Lyrics first.',
              )}
            </div>
          ) : (
            <div
              role="presentation"
              className="relative cursor-grab active:cursor-grabbing"
              style={{
                width: Math.max(1, total * pxPerSec + PAN_END_PAD_PX),
                height: RULER_H + rows.total + BOTTOM_PAD,
              }}
              onPointerDown={gestures.startPan}
            >
              {ticks.map((time) => (
                <div
                  key={time}
                  aria-hidden
                  className="pointer-events-none absolute top-0 border-l border-zinc-300 text-[9px] tabular-nums text-zinc-500 dark:border-white/15"
                  style={{ left: time * pxPerSec, height: RULER_H }}
                >
                  <span className="absolute left-1 top-1 whitespace-nowrap">{fmt(time)}</span>
                </div>
              ))}

              {lines.map((line, li) => {
                const laneTop = laneTopFor(li, diffLine);
                const layer = lineLayerOf(line);
                return (
                  <div
                    key={li}
                    data-line-index={li}
                    role="group"
                    aria-label={
                      line.text.trim() ||
                      t('lyrics.editor.untimedLineLabel', 'Line {{line}} without words', {
                        line: li + 1,
                      })
                    }
                    className="pointer-events-none absolute left-0 right-0 border-b border-zinc-100 dark:border-white/5"
                    style={{ top: RULER_H + rows.tops[li], height: rows.heights[li] }}
                  >
                    {line.checked === true && line.words.length > 0 && (
                      // The locked zone: everything inside this strip was placed by
                      // ear, and a re-align moves the words around it, never it.
                      <div
                        aria-hidden
                        className="pointer-events-none absolute h-[26px] rounded border border-emerald-400/50 bg-emerald-400/10"
                        style={{
                          top: 1 + laneTop,
                          left: line.start * pxPerSec,
                          width: Math.max(2, (line.end - line.start) * pxPerSec),
                        }}
                      />
                    )}
                    {line.words.length === 0 && (
                      <span
                        className="absolute whitespace-nowrap text-[10px] italic text-zinc-500"
                        style={{ top: 7 + laneTop, left: line.start * pxPerSec }}
                        data-tooltip={t(
                          'lyrics.editor.untimedLine',
                          'This line has no word timings, so it can only be kept as it is',
                        )}
                      >
                        {line.text}
                      </span>
                    )}
                    <LineTools
                      lineIndex={li}
                      line={line}
                      laneTop={laneTop}
                      pxPerSec={pxPerSec}
                      layer={layer}
                      onLineCheck={onLineCheck}
                      onLineSelect={onLineSelect}
                    />
                    {line.words.map((w, wi) => {
                      const key = `${li}:${wi}`;
                      // Ad-libs already have their own (heard, not scripted) mark;
                      // backing is the written harmony, so it gets its own tint.
                      const isAdlib = adlib?.has(key) ?? false;
                      const isCurrentDoubt = doubtfulCurrent === key;
                      return (
                        <React.Fragment key={wi}>
                          <WordChip
                            line={li}
                            index={wi}
                            word={w}
                            laneTop={laneTop}
                            pxPerSec={pxPerSec}
                            focused={focusKey === key}
                            selected={active.has(key)}
                            backing={!isAdlib && (w.layer === 'backing' || layer === 'backing')}
                            repaired={repaired?.get(key)}
                            doubtful={doubtful?.has(key) ?? false}
                            doubtfulCurrent={isCurrentDoubt}
                            adlib={isAdlib}
                            onRenameAtIndex={onRenameWord ? beginRename : undefined}
                          />
                          {isCurrentDoubt && (
                            <DoubtfulPointer word={w} laneTop={laneTop} pxPerSec={pxPerSec} />
                          )}
                        </React.Fragment>
                      );
                    })}
                    {/* The selected row's proposal, one lane above the current
                      words on the same time scale: start is position, duration
                      is width, so the two shapes compare directly. */}
                    {li === diffLine &&
                      proposedLine &&
                      proposedLine.words.map((w, wi) => {
                        const current = paired[wi];
                        const duration = Math.max(0, w.end - w.start);
                        const backing = (w.layer ?? 'lead') === 'backing';
                        return (
                          <span
                            key={`proposed-${wi}`}
                            data-tooltip={[
                              `${t('lyrics.editor.reviewProposedWord', 'Proposed')} “${w.word}”`,
                              `start ${fmt(w.start)}`,
                              `duration ${duration.toFixed(2)}s`,
                              `offset ${signed(w.start - proposalStart)}s from the line`,
                              backing ? t('lyrics.editor.reviewBacking', 'backing vocal') : '',
                              current
                                ? `current “${current.word}” at ${fmt(current.start)} · move ${signed(w.start - current.start)}s`
                                : t('lyrics.editor.reviewNoCounterpart', 'not on this line now'),
                            ]
                              .filter(Boolean)
                              .join(' · ')}
                            className={`pointer-events-auto absolute top-[2px] z-10 h-[22px] cursor-default select-none overflow-hidden rounded border border-dashed px-1 text-[10px] leading-[22px] ${
                              backing
                                ? 'border-sky-400 bg-sky-400/15 text-sky-700 dark:text-sky-300'
                                : 'border-amber-400 bg-amber-400/15 text-amber-700 dark:text-amber-200'
                            }`}
                            style={{
                              left: w.start * pxPerSec,
                              width: Math.max(MIN_CHIP_PX, duration * pxPerSec),
                            }}
                          >
                            <span className="pointer-events-none block truncate">{w.word}</span>
                          </span>
                        );
                      })}
                    {editing?.line === li &&
                      onRenameWord &&
                      (() => {
                        const w = line.words[editing.word];
                        if (!w) return null;
                        return (
                          <ChipEditor
                            key={`${li}:${editing.word}`}
                            text={w.word}
                            left={w.start * pxPerSec}
                            top={3 + laneTop}
                            width={Math.max(90, Math.min(180, (w.end - w.start) * pxPerSec + 40))}
                            label={t('lyrics.editor.renameWord', 'Word text')}
                            onCommit={(text) => {
                              onRenameWord({ line: li, word: editing.word }, text);
                              setEditing(null);
                            }}
                            onCancel={() => setEditing(null)}
                          />
                        );
                      })()}
                  </div>
                );
              })}

              {dragLabel && (
                <>
                  <div
                    className="pointer-events-none absolute z-20 w-px bg-pink-300/80"
                    style={{
                      left: dragLabel.start * pxPerSec,
                      top: RULER_H + (rows.tops[dragLabel.line] ?? 0),
                      height: rows.heights[dragLabel.line] ?? ROW_H,
                    }}
                  />
                  <div
                    className="pointer-events-none absolute z-20 w-px bg-pink-300/40"
                    style={{
                      left: dragLabel.end * pxPerSec,
                      top: RULER_H + (rows.tops[dragLabel.line] ?? 0),
                      height: rows.heights[dragLabel.line] ?? ROW_H,
                    }}
                  />
                  <div
                    className="pointer-events-none absolute z-30 -translate-x-1/2 whitespace-nowrap rounded bg-pink-600 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-white shadow"
                    style={{
                      left: dragLabel.start * pxPerSec,
                      top: RULER_H + (rows.tops[dragLabel.line] ?? 0) - 17,
                    }}
                  >
                    {fmt(dragLabel.start)} → {fmt(dragLabel.end)}
                  </div>
                </>
              )}

              {/* The playhead is a line with a cap, not another pink chip: the
                selected words are an outline and the focused one is filled, so
                the three never read as the same square. It is the one element
                a tick has to move; the chips are memoised and sit still. */}
              <div
                className="pointer-events-none absolute top-0 bottom-0 w-px bg-pink-400"
                style={{ left: currentTime * pxPerSec }}
              >
                <span className="absolute -left-1 top-0 h-1.5 w-[9px] rounded-b-sm bg-pink-400" />
              </div>
            </div>
          )}
        </div>

        <HintButton
          label={t('lyrics.editor.pageBack', 'Page back')}
          info={t(
            'lyrics.editor.pageBackInfo',
            'Scrolls left so the last word on screen becomes the first one, about one window at a time. Drag the timeline for smaller moves.',
          )}
          className={PAN_BTN}
          rootClassName="absolute left-1 top-1/2 z-30 -translate-y-1/2"
          onClick={() => onPage(-1)}
          disabled={!canPageLeft}
          ariaLabel={t('lyrics.editor.pageBack', 'Page back')}
        >
          <ChevronLeft size={18} />
        </HintButton>
        <HintButton
          label={t('lyrics.editor.pageForward', 'Page forward')}
          info={t(
            'lyrics.editor.pageForwardInfo',
            'Scrolls right so the first word past the right edge becomes the first one on screen. Jumps to the next window of words instead of a fixed number of seconds.',
          )}
          className={PAN_BTN}
          rootClassName="absolute right-1 top-1/2 z-30 -translate-y-1/2"
          onClick={() => onPage(1)}
          disabled={!canPageRight}
          ariaLabel={t('lyrics.editor.pageForward', 'Page forward')}
        >
          <ChevronRight size={18} />
        </HintButton>
        </div>
        <TimelineMinimap
          lines={lines}
          total={total}
          pxPerSec={pxPerSec}
          scrollLeft={scrollLeft}
          viewportPx={viewportPx}
          currentTime={currentTime}
          onJump={onJumpToTime}
        />
        {/* The word under the playhead, announced politely. Nothing else says
            which chip the audio is on, and a chip cannot hold focus while the
            track plays and the pointer is elsewhere. */}
        <div className="sr-only" role="status" aria-live="polite">
          {spokenWord}
        </div>
      </div>
    </WordGesturesContext.Provider>
  );
};
