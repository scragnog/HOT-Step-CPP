import { useEffect, useRef, useState } from 'react';
import abcjs from 'abcjs';
import 'abcjs/abcjs-audio.css';
import { followNoteInBox } from '@/utils/abc/abcFollow';
import { abcSectionMarks, sectionAtChar, sectionColours, withBarNumbers } from '@/utils/abc/abcSections';
import { reportScorePlaybackError, scoreSynthOptions } from '@/utils/abc/abcScorePlayback';
import { createLeadSheetController } from './leadSheetSoundFont';
import { withChoirVocal } from '@/utils/abc/abcChoirVocal';
import type { LyricMove } from '@/components/create/scoreTransforms';
import { barAtChar, barRanges } from '@/utils/abc/abcSectionMove';
import { isSounding, startPlayer, stopPlayer, type AbcPlayer, type ScoreRange } from './prepareView';

const DARK_SECTION_INK: Record<string, string> = {
  '#2563eb': '#93c5fd', '#db2777': '#f9a8d4', '#16a34a': '#86efac', '#ea580c': '#fdba74',
  '#7c3aed': '#c4b5fd', '#0891b2': '#67e8f9', '#ca8a04': '#fde047', '#dc2626': '#fca5a5',
};

interface Options {
  abc: string;
  height?: number;
  maxHeight?: string;
  resetKey?: string;
  cover?: boolean;
  click?: boolean;
  delay?: number;
  onMoveSection?: (index: number, bar: number) => void;
  highlightBars?: [number, number] | null;
  play?: { range: ScoreRange | null } | null;
  onPlaying?: (playing: boolean) => void;
  onSection?: (index: number) => void;
  lyricEdit?: { attachments: Array<{ char: number; verse: number; text: string; domain: number[] }>; showLines: boolean; instruction: string; focus?: { char: number; verse: number }; onMove: (char: number, verse: number, delta: number, mode: LyricMove) => void };
}

type Tune = ReturnType<typeof abcjs.renderAbc>[number];
/** abcjs's drum track: one wood-block hit at the start of every full bar, so a bar line off the song's downbeat is heard. */
const BAR_CLICK = { drum: 'd 76 110', drumBars: 1, drumIntro: 0 };
type TimingEvent = InstanceType<typeof abcjs.TimingCallbacks>['noteTimings'][number];
/** The playback line: where the playing note sits (SVG units) and its ABC offset. */
type Playhead = { x: number; top: number; height: number; char: number };
/** A dropped marker within this many SVG units of the playback line lands on its note. */
const PLAYHEAD_SNAP = 14;

/** Colours each rendered note and bar by its score section and draws a
 *  labelled line where each section starts; clicking a label plays from it.
 *  Sections come from the ABC's `%Label` lines by character offset, the same
 *  offsets abcjs records on each element, so multi-bar rests (Z4) and the
 *  interleaved Vocal/Ins voices need no bar counting. Returns each section's
 *  first timed event, the seek target, or null for a section with no notes.
 *  Without `onMove` (a locked score) a label only plays. */
function markSections(tune: Tune, abc: string, host: HTMLElement, onPick: (index: number) => void,
  onMove: ((index: number, bar: number) => void) | null, playhead: { current: Playhead | null }): Array<TimingEvent | null> {
  const marks = abcSectionMarks(abc);
  if (!marks.length) return [];
  const colours = sectionColours(marks.map(mark => mark.label))
    .map(colour => `light-dark(${colour}, ${DARK_SECTION_INK[colour] ?? '#e4e4e7'})`);
  type Item = { startChar?: number; abselem?: { elemset?: Array<SVGElement | null> } };
  for (const line of tune.lines ?? [])
    for (const staff of line.staff ?? [])
      for (const voice of (staff.voices ?? []) as unknown as Item[][])
        for (const item of voice) {
          if (typeof item.startChar !== 'number') continue;
          const index = sectionAtChar(marks, item.startChar);
          // An attribute, not a style: the playing note's highlight class must still win.
          if (index >= 0) item.abselem?.elemset?.forEach(node => node?.setAttribute('fill', colours[index]));
        }
  // Timings are sorted by time, so the first event to touch a section is its start.
  const starts: Array<TimingEvent | null> = marks.map(() => null);
  const events: TimingEvent[] = [];
  for (const event of new abcjs.TimingCallbacks(tune, {}).noteTimings) {
    if (event.type !== 'event' || event.left == null) continue;
    events.push(event);
    for (const char of event.startCharArray ?? []) {
      const index = sectionAtChar(marks, char);
      if (index >= 0 && !starts[index]) starts[index] = event;
    }
  }
  const svg = host.querySelector('svg');
  const ns = 'http://www.w3.org/2000/svg';
  starts.forEach((start, index) => {
    if (!svg || !start || start.left == null || start.top == null || start.height == null) return;
    const x = start.left - 3;
    const g = document.createElementNS(ns, 'g');
    g.setAttribute('class', onMove ? 'cursor-grab' : 'cursor-pointer');
    // Click plays from the section; a drag drops its start on another bar.
    g.addEventListener('pointerdown', down => {
      const ctm = svg.getScreenCTM()?.inverse();
      if (!ctm || down.button !== 0) return;
      down.preventDefault();
      const toSvg = (e: PointerEvent) => new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm);
      const origin = toSvg(down);
      let dragging = false;
      const move = (e: PointerEvent) => {
        if (!onMove) return;
        if (!dragging && Math.hypot(e.clientX - down.clientX, e.clientY - down.clientY) < 4) return;
        dragging = true;
        const at = toSvg(e);
        g.setAttribute('transform', `translate(${at.x - origin.x} ${at.y - origin.y})`);
      };
      const up = (e: PointerEvent) => {
        window.removeEventListener('pointermove', move);
        window.removeEventListener('pointerup', up);
        g.removeAttribute('transform');
        if (!dragging || !onMove) { onPick(index); return; }
        const at = toSvg(e);
        const dropX = x + at.x - origin.x, dropY = start.top! + start.height! / 2 + at.y - origin.y;
        const head = playhead.current;
        const snapped = head && Math.abs(dropX - head.x) <= PLAYHEAD_SNAP && dropY >= head.top - 10 && dropY <= head.top + head.height + 10;
        const char = snapped ? head.char : dropChar(events, dropX, dropY);
        const bar = char === null ? null : barAtChar(abc, char);
        if (bar !== null) onMove(index, bar);
      };
      window.addEventListener('pointermove', move);
      window.addEventListener('pointerup', up);
    });
    const rule = document.createElementNS(ns, 'line');
    Object.entries({ x1: x, x2: x, y1: start.top, y2: start.top + start.height, stroke: colours[index], 'stroke-width': 2 })
      .forEach(([key, value]) => rule.setAttribute(key, String(value)));
    const text = document.createElementNS(ns, 'text');
    Object.entries({ x: x + 3, y: Math.max(10, start.top - 2), fill: colours[index], 'font-size': 11, 'font-weight': 700 })
      .forEach(([key, value]) => text.setAttribute(key, String(value)));
    text.textContent = `▶ ${marks[index].label}`;
    const title = document.createElementNS(ns, 'title');
    title.textContent = onMove ? `Click to play from ${marks[index].label}; drag onto a bar to move where it starts`
      : `Click to play from ${marks[index].label}`;
    // A wide invisible stroke so the 2px rule is easy to grab.
    const grip = rule.cloneNode() as SVGLineElement;
    grip.setAttribute('stroke', 'transparent');
    grip.setAttribute('stroke-width', '10');
    g.append(title, grip, rule, text);
    svg.appendChild(g);
  });
  return starts;
}

/** The ABC offset of the first note at or right of `x` on the system nearest
 *  `y` (SVG units), or of the next system's first note past its end. */
function dropChar(events: TimingEvent[], x: number, y: number): number | null {
  const systems = [...new Set(events.map(event => event.line ?? 0))].sort((a, b) => a - b);
  const centre = (line: number) => {
    const first = events.find(event => (event.line ?? 0) === line)!;
    return (first.top ?? 0) + (first.height ?? 0) / 2;
  };
  const nearest = systems.reduce((best, line) => Math.abs(centre(line) - y) < Math.abs(centre(best) - y) ? line : best, systems[0]);
  const pick = (line: number, fromX: number) => events
    .filter(event => (event.line ?? 0) === line && (event.left ?? 0) >= fromX)
    .sort((a, b) => (a.left ?? 0) - (b.left ?? 0))[0];
  const after = systems[systems.indexOf(nearest) + 1];
  const hit = pick(nearest, x - 4) ?? (after === undefined ? undefined : pick(after, -Infinity));
  return hit?.startCharArray?.find(char => typeof char === 'number') ?? null;
}

export function useYue2LeadSheet({
  abc: sourceAbc, height, maxHeight, resetKey, cover = false, click = false, delay = 0,
  onMoveSection, highlightBars, play, onPlaying, onSection, lyricEdit,
}: Options) {
  const scoreRef = useRef<HTMLDivElement>(null);
  const audioRef = useRef<HTMLDivElement>(null);
  const [previewValid, setPreviewValid] = useState(false);
  const [playingBar, setPlayingBar] = useState<number | null>(null);
  const playFromRef = useRef<(index: number) => Promise<void>>(async () => {});
  const playBarRef = useRef<(bar: number) => Promise<void>>(async () => {});
  const playRangeRef = useRef<(range: ScoreRange) => Promise<void>>(async () => {});
  const stopRangeRef = useRef<() => void>(() => {});
  const onSectionRef = useRef(onSection);
  const onMoveRef = useRef(onMoveSection);
  const onPlayingRef = useRef(onPlaying);
  const movable = !!onMoveSection;
  useEffect(() => {
    onSectionRef.current = onSection;
    onMoveRef.current = onMoveSection;
    onPlayingRef.current = onPlaying;
  });
  useEffect(() => {
    if (play?.range) void playRangeRef.current(play.range);
    else if (play) stopRangeRef.current();
  }, [play]);
  const applyHighlightRef = useRef<() => void>(() => {});
  const highlightRef = useRef(highlightBars);
  const firstBar = highlightBars?.[0], lastBar = highlightBars?.[1];
  useEffect(() => {
    highlightRef.current = firstBar === undefined || lastBar === undefined ? null : [firstBar, lastBar];
    applyHighlightRef.current();
  }, [firstBar, lastBar]);

  useEffect(() => {
    if (!delay) return draw();
    let stop: (() => void) | undefined;
    const timer = window.setTimeout(() => { stop = draw(); }, delay);
    return () => { window.clearTimeout(timer); stop?.(); };

    function draw() {
      if (!scoreRef.current) return;
      scoreRef.current.innerHTML = '';
      if (audioRef.current) audioRef.current.innerHTML = '';
      setPreviewValid(false);
      setPlayingBar(null);
      applyHighlightRef.current = () => {};
      if (!sourceAbc.trim()) return;
      let tunes: ReturnType<typeof abcjs.renderAbc>;
      // Every bar numbered, so a section can be moved to a bar read off the sheet. Only the
      // rendered copy carries the directive; offsets below all index this copy.
      const abc = withBarNumbers(cover ? withChoirVocal(sourceAbc) : sourceAbc);
      try { tunes = abcjs.renderAbc(scoreRef.current, abc, { responsive: 'resize', add_classes: true }); }
      catch { return; }
      if (!tunes[0]) return;
      setPreviewValid(true);
      const box = scoreRef.current.parentElement;
      let control: InstanceType<typeof abcjs.synth.SynthController> | null = null;
      // Bars by character offset in the preview copy, which abcjs's events index.
      const ranges = barRanges(abc);
      const barOf = (char: number | undefined) => char === undefined ? null
        : ranges.find(range => char >= range.start && char <= range.end)?.bar ?? null;
      const charOf = (event: { startCharArray?: number[] }) => event.startCharArray?.find(value => typeof value === 'number');
      // A locked score cannot move a section marker (the click still plays from it).
      const playhead: { current: Playhead | null } = { current: null };
      const starts = markSections(tunes[0], abc, scoreRef.current, index => void playFromRef.current(index),
        onMoveRef.current ? (index, bar) => onMoveRef.current?.(index, bar) : null, playhead);
      if (lyricEdit) {
        type Note = { startChar?: number; abselem?: { elemset?: SVGElement[] } };
        const rendered = new Map<number, { head: SVGGraphicsElement; group: SVGElement }>();
        for (const line of tunes[0].lines ?? []) for (const staff of line.staff ?? [])
          for (const voice of (staff.voices ?? []) as unknown as Note[][]) for (const note of voice) {
            const group = note.abselem?.elemset?.[0];
            const head = group?.querySelector<SVGGraphicsElement>('.abcjs-notehead');
            if (head && note.startChar !== undefined) rendered.set(note.startChar, { head, group: group! });
          }
        const normalized = sourceAbc.replace(/\r\n?/g, '\n');
        const inserted = withBarNumbers(normalized).length - normalized.length;
        const headerLines = normalized.split('\n');
        const headerIndex = headerLines.findIndex(line => /^X:/.test(line.trim()));
        const afterHeader = headerLines.slice(0, headerIndex + 1).reduce((sum, line) => sum + line.length + 1, 0);
        const previewChar = (char: number) => char >= afterHeader ? char + inserted : char;
        for (const attachment of lyricEdit.attachments) {
          const item = rendered.get(previewChar(attachment.char));
          const svg = item?.group.ownerSVGElement;
          const text = item?.group.querySelector<SVGTextElement>('.abcjs-lyric');
          if (!item || !svg || !text) continue;
          const spans = text.querySelectorAll<SVGTSpanElement>('tspan');
          const syllable: SVGGraphicsElement | undefined = spans.length ? spans[attachment.verse] : attachment.verse === 0 ? text : undefined;
          if (!syllable) continue;
          const headBox = item.head.getBBox(), lyricBox = syllable.getBBox();
          if (lyricEdit.showLines) {
            const rule = document.createElementNS('http://www.w3.org/2000/svg', 'line');
            Object.entries({ x1: headBox.x + headBox.width / 2, y1: headBox.y + headBox.height, x2: lyricBox.x + lyricBox.width / 2, y2: lyricBox.y, stroke: '#a855f7', 'stroke-width': 0.7, 'pointer-events': 'none' })
              .forEach(([key, value]) => rule.setAttribute(key, String(value)));
            svg.appendChild(rule);
          }
          syllable.setAttribute('tabindex', '0');
          syllable.setAttribute('role', 'button');
          syllable.setAttribute('aria-label', `${attachment.text}: ${lyricEdit.instruction}`);
          syllable.style.cursor = 'grab';
          if (lyricEdit.focus?.char === attachment.char && lyricEdit.focus.verse === attachment.verse) syllable.focus();
          syllable.addEventListener('keydown', event => {
            if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
            event.preventDefault();
            lyricEdit.onMove(attachment.char, attachment.verse, event.key === 'ArrowLeft' ? -1 : 1, event.altKey ? (event.shiftKey ? 'extend' : 'single') : 'ripple');
          });
          syllable.addEventListener('pointerdown', down => {
            if (down.button !== 0) return;
            down.preventDefault(); syllable.focus();
            const up = (event: PointerEvent) => {
              window.removeEventListener('pointerup', up);
              if (Math.hypot(event.clientX - down.clientX, event.clientY - down.clientY) < 4) return;
              const candidates = attachment.domain.map((char, index) => ({ index, head: rendered.get(previewChar(char))?.head })).filter(candidate => !!candidate.head);
              const closest = candidates.reduce<typeof candidates[number] | undefined>((best, candidate) => {
                const rect = candidate.head!.getBoundingClientRect();
                const distance = Math.hypot(event.clientX - (rect.left + rect.width / 2), event.clientY - (rect.top + rect.height / 2));
                if (!best) return candidate;
                const other = best.head!.getBoundingClientRect();
                return distance < Math.hypot(event.clientX - (other.left + other.width / 2), event.clientY - (other.top + other.height / 2)) ? candidate : best;
              }, undefined);
              if (closest) lyricEdit.onMove(attachment.char, attachment.verse, closest.index - attachment.domain.indexOf(attachment.char), event.altKey ? (event.shiftKey ? 'join' : 'single') : 'ripple');
            };
            window.addEventListener('pointerup', up, { once: true });
          });
        }
      }
      // The playback line: a thin rule at the playing note, moved on every event.
      const headLine = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      headLine.setAttribute('stroke', '#f59e0b');
      headLine.setAttribute('stroke-width', '2');
      headLine.setAttribute('pointer-events', 'none');
      headLine.style.display = 'none';
      scoreRef.current.querySelector('svg')?.appendChild(headLine);
      const moveHead = (ev: { left?: number | null; top?: number | null; height?: number | null; startCharArray?: number[] } | null) => {
        const char = ev?.startCharArray?.find(value => typeof value === 'number');
        if (!ev || ev.left == null || ev.top == null || ev.height == null || char === undefined) {
          playhead.current = null; headLine.style.display = 'none'; return;
        }
        playhead.current = { x: ev.left - 3, top: ev.top, height: ev.height, char };
        const at = { x1: ev.left - 3, x2: ev.left - 3, y1: ev.top, y2: ev.top + ev.height };
        Object.entries(at).forEach(([key, value]) => headLine.setAttribute(key, String(value)));
        headLine.style.display = '';
      };
      // The nodes of each bar, for the Prepare strip's selection.
      type RenderedItem = { startChar?: number; abselem?: { elemset?: Array<SVGElement | null> } };
      const barNodes: Array<{ bar: number; nodes: SVGElement[] }> = [];
      for (const line of tunes[0].lines ?? [])
        for (const staff of line.staff ?? [])
          for (const voice of (staff.voices ?? []) as unknown as RenderedItem[][])
            for (const item of voice) {
              const bar = barOf(item.startChar);
              const nodes = (item.abselem?.elemset ?? []).filter((n): n is SVGElement => !!n);
              if (bar !== null && nodes.length) barNodes.push({ bar, nodes });
            }
      let lit: Element[] = [];
      let selected: SVGElement[] = [];
      applyHighlightRef.current = () => {
        selected.forEach(node => node.classList.remove('prep-selected'));
        const bars = highlightRef.current;
        selected = bars ? barNodes.filter(entry => entry.bar >= bars[0] && entry.bar <= bars[1]).flatMap(entry => entry.nodes) : [];
        selected.forEach(node => node.classList.add('prep-selected'));
        if (selected[0]) followNoteInBox(selected[0], box);
      };
      applyHighlightRef.current();
      const audioHost = audioRef.current;
      const audio = audioHost && abcjs.synth.supportsAudio() ? createLeadSheetController() : null;
      const events = new abcjs.TimingCallbacks(tunes[0], {}).noteTimings.filter(event => event.type === 'event');
      playBarRef.current = async bar => {
        // The first event, in time, in this bar or the nearest one after it.
        const start = events.find(event => barOf(charOf(event)) === bar)
          ?? events.find(event => (barOf(charOf(event)) ?? 0) > bar);
        if (!start) return;
        setPlayingBar(bar);
        const index = sectionAtChar(abcSectionMarks(abc), charOf(start) ?? -1);
        await seekTo(start, index);
      };
      playFromRef.current = async index => {
        const start = starts[index];
        if (start) await seekTo(start, index);
      };
      // Hear score: play from the range's first bar and stop (or loop) when a note past its last bar begins.
      let range: ScoreRange | null = null;
      let starting: Promise<void> | null = null;
      let requestedSeek: { cancelled: boolean } | null = null;
      const player = () => control as unknown as AbcPlayer | null;
      // Stops whatever the player is doing, a range or the embedded player's own play.
      const endRange = () => {
        range = null;
        if (requestedSeek) requestedSeek.cancelled = true;
        audio?.setRangeEnd(Infinity);
        const current = player();
        if (current) void stopPlayer(current);
        onPlayingRef.current?.(false);
      };
      playRangeRef.current = async next => {
        const start = events.find(event => barOf(charOf(event)) === next.from)
          ?? events.find(event => (barOf(charOf(event)) ?? 0) > next.from);
        if (!start) return;
        const end = events.slice(events.indexOf(start) + 1).find(event => (barOf(charOf(event)) ?? 0) > next.to);
        audio?.setRangeEnd(end ? end.milliseconds / 1000 : Infinity);
        range = next;
        onPlayingRef.current?.(true);
        await seekTo(start, -1);
      };
      stopRangeRef.current = endRange;
      const seekTo = async (start: TimingEvent, index: number) => {
        if (index >= 0) onSectionRef.current?.(index);
        followNoteInBox(start.elements?.[0]?.[0], box);
        const current = player();
        if (!current) return;
        // seek() only moves a player that is sounding; a stopped or paused one is started first.
        const request = requestedSeek = { cancelled: false };
        starting ??= startPlayer(current).finally(() => { starting = null; });
        await starting;
        if (player() !== current || requestedSeek !== request) return;
        requestedSeek = null;
        if (request.cancelled) {
          endRange();
          return;
        }
        if (!isSounding(current)) {
          endRange();
          setPlayingBar(null);
          return;
        }
        current.seek(start.milliseconds / 1000, 'seconds');
      };
      if (!audioHost || !audio) return;
      const { synth, dispose } = audio;
      control = synth;
      // Report a section once, when playback crosses into it.
      const marks = abcSectionMarks(abc);
      let section = -1, playingNow: number | null = null;
      synth.load(audioHost, {
        onStart() {
          // AudioContext.resume() can finish after the score view closes.
          if (!control) { queueMicrotask(() => synth.pausePlayback()); return; }
          lit.forEach(el => el.classList.remove('abcjs-highlight'));
          lit = [];
          onPlayingRef.current?.(true);
        },
        onEvent(ev: { elements?: Element[][]; startCharArray?: number[]; left?: number | null; top?: number | null; height?: number | null }) {
          const char = ev.startCharArray?.find(value => typeof value === 'number');
          const index = char === undefined ? -1 : sectionAtChar(marks, char);
          if (index >= 0 && index !== section) onSectionRef.current?.(section = index);
          const bar = barOf(char);
          if (bar !== null && bar !== playingNow) setPlayingBar(playingNow = bar);
          if (range && bar !== null && bar > range.to) {
            if (range.loop) void playRangeRef.current(range); else endRange();
            return;
          }
          moveHead(ev);
          lit.forEach(el => el.classList.remove('abcjs-highlight'));
          lit = (ev.elements ?? []).flat();
          lit.forEach(el => el.classList.add('abcjs-highlight'));
          followNoteInBox(lit[0], box);
        },
        onFinished() {
          lit.forEach(el => el.classList.remove('abcjs-highlight')); lit = [];
          moveHead(null);
          if (range?.loop) void playRangeRef.current(range); else endRange();
        },
      }, { displayLoop: false, displayRestart: true, displayPlay: true, displayProgress: true, displayWarp: false });
      void synth.setTune(tunes[0], false, {
        ...scoreSynthOptions, ...(click ? BAR_CLICK : {}),
      }).catch(reportScorePlaybackError);
      return () => {
        range = null;
        dispose();
        control = null;
        onPlayingRef.current?.(false);
      };
    }
  }, [sourceAbc, resetKey, movable, click, cover, delay, lyricEdit]);

  // abcjs writes its sizing styles to the inner div. Scroll the parent.
  return {
    previewValid,
    playingBar,
    playBar: (bar: number) => void playBarRef.current(bar),
    notation: (
      <div className={`${sourceAbc.trim() ? '' : 'hidden'} min-w-0 rounded-lg border border-zinc-200 bg-white overflow-y-auto dark:border-white/10 dark:bg-zinc-900`}
        style={{ height, maxHeight }}>
        <div ref={scoreRef} className="p-2 text-black dark:text-zinc-200 [color-scheme:light] dark:[color-scheme:dark] [&_svg]:fill-current [&_.prep-selected]:fill-fuchsia-600 dark:[&_.prep-selected]:fill-fuchsia-300 [&_.abcjs-highlight]:!fill-amber-500" />
      </div>
    ),
    audio: <div ref={audioRef} className={`min-w-0 text-xs ${previewValid ? '' : 'hidden'}`} />,
  };
}
