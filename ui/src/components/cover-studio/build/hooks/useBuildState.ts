import { useEffect, useRef, useState } from 'react';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import type { Yue2BuildTake } from '@/services/yue2CoverApi';
import { sectionColours } from '@/utils/abc/abcSections';
import { useHoverPopup, useSectionPlayer } from '@/components/cover-studio/lyrics/useSectionPlayback';
import { useBuildPlayer } from '../useBuildPlayer';
import {
  FPS,
  LEAD_IN,
  IMPROV_COLOUR,
  buildNext,
  planItems,
  occurrenceLines,
  pendingLyrics,
  submittedCaption,
  editedPlan,
  takePrefix,
  type PlanItem,
  type TakeCrop,
} from '../yue2BuildModel';
import type { PageProps } from '../buildPageTypes';

export function useBuildState(p: PageProps) {
  const [target, setTarget] = useState<string | null>(null);
  const [count, setCount] = useState(4);
  // New chords per take is the default for a build that is not a cover; a cover follows its score.
  const [newChords, setNewChords] = useState(p.coverSettings === false);
  const [menu, setMenu] = useState(false);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  // Crops set on takes not yet kept (applied by Keep), and the take whose crop is being edited.
  const [crops, setCrops] = useState<Record<string, TakeCrop>>({});
  // The previous section's crop while its panel is open (null: closed).
  const [keptCrop, setKeptCrop] = useState<TakeCrop | null>(null);
  const [caption, setCaption] = useState(p.caption);
  const dragging = useRef(false);
  const s = p.session;
  const next = buildNext(s);
  const spine = s?.takes.find((t) => t.id === s.kept.at(-1)) ?? null;
  const colours = sectionColours(p.sections.map((x) => x.label));
  const items = planItems(s);
  const finished = s?.arrangement.finished ?? false;
  const targetAt = items.findIndex((i) => i.id === target);
  const range = targetAt >= next ? targetAt : null;
  const candidates =
    s?.takes.filter((t) => t.from === next && t.parent === (spine?.id ?? null)) ?? [];
  const waiting = s?.pending.reduce((n, x) => n + x.count, 0) ?? 0;
  const chunk = s?.pending[0];
  const chunkStage =
    (
      {
        starting: 'Starting',
        semantic: 'Composing',
        plan: 'Planning',
        nar: 'Rendering',
        vae: 'Decoding audio',
        aligning: 'Aligning lyrics',
      } as Record<string, string>
    )[chunk?.phase ?? ''] ?? 'Rendering';
  const done = !!items.length && next >= items.length;
  const editable = !p.busy && waiting === 0 && !p.loading;
  const nameOf = (i: PlanItem) => (i.improv ? 'Improv' : (p.sections[i.section]?.label ?? '?'));
  // The source section after the song's last source section (an improv adds none): where the source would go next, if the user wants it.
  const nextSource = (items.filter((i) => !i.improv).at(-1)?.section ?? -1) + 1;
  const colourOf = (i: PlanItem) => (i.improv ? IMPROV_COLOUR : colours[i.section]);
  const [improvBars, setImprovBars] = useState(8);
  const sourcePopup = useHoverPopup<number>();
  const [sourceLoop, setSourceLoop] = useState(false);
  const section = useSectionPlayer(p.scoreAbc, p.recordingUrl);
  // One audio element for the takes and the build's own render. Its handlers
  // read the element through a ref, so they live in a hook rather than here.
  const player = useBuildPlayer(s?.id, section.stop);
  const { playing, paused, stop, toggle, seek, playheadOf } = player;
  /** Bars of source section `i`, first and last (1-based). */
  const sourceBars = (i: number): [number, number] => [
    p.sections[i].startBar,
    (p.sections[i + 1]?.startBar ?? p.totalBars + 1) - 1,
  ];

  // Each section starts from the build's caption.
  // A different section/take starts with no target and the section's caption.
  // Dependencies kept identical to the effect this replaces: any of the three
  // changing resets both, during render rather than in a second commit.
  const sectionKey = `${String(next)}:${String(s?.id)}:${p.caption}`;
  const [sectionOf, setSectionOf] = useState(sectionKey);
  if (sectionOf !== sectionKey) {
    setSectionOf(sectionKey);
    setTarget(null);
    setCaption(p.caption);
  }
  // Sections just added from the source bar arrive selected, so Generate is ready.
  const selectAddedRef = useRef(false);
  const lastItem = items.at(-1)?.id;
  useEffect(() => {
    if (!selectAddedRef.current || !lastItem) return;
    selectAddedRef.current = false;
    setTarget(lastItem);
  }, [items.length, lastItem]);
  // Crops belong to the takes of the section being built.
  const takeKey = `${String(spine?.id)}:${String(s?.id)}`;
  const [cropsOf, setCropsOf] = useState(takeKey);
  if (cropsOf !== takeKey) {
    setCropsOf(takeKey);
    setCrops({});
    setKeptCrop(null);
  }
  // Lyric drafts belong to the build they were typed in.
  const [draftsOf, setDraftsOf] = useState(s?.id);
  if (draftsOf !== s?.id) {
    setDraftsOf(s?.id);
    setDrafts({});
  }
  useGlobalEvent('pointerup', () => {
    dragging.current = false;
  });

  const keep = (take: string) => {
    stop();
    p.onKeep(take, crops[take]);
  };
  const undo = (section?: number) => {
    stop();
    p.onUndo(section);
  };
  const remove = (take: string) => {
    if (playing?.key === take) stop();
    p.onDelete(take);
  };
  /** What a take plays: from a lead-in before its new part (or its in point) to its end (or its out point). */
  const takeWindow = (take: Yue2BuildTake, crop?: TakeCrop | null) => {
    const start = takePrefix(take) / FPS;
    const from = crop?.in ?? Math.max(0, start - (start ? LEAD_IN : 0)),
      to = crop?.out ?? take.frames / FPS;
    return { from, to, newPart: to - Math.max(start, crop?.in ?? 0) };
  };

  // Lyrics of the chosen sections (block i pairs with section i).
  const shown = done
    ? []
    : items
        .slice(next, (range ?? next) + 1)
        .map((i) => ({ item: i, lines: occurrenceLines(p.lyrics, s, i) }));
  const current = Object.fromEntries(shown.map((x) => [x.item.id, x.lines]));
  const generate = async () => {
    if (range === null) return;
    if (
      await p.onGenerate(
        range,
        count,
        submittedCaption(caption, p.caption),
        pendingLyrics(drafts, current),
        newChords,
      )
    )
      setDrafts({});
  };
  const bars = (i: number) =>
    s?.arrangement.sections[i]?.bars ??
    (p.sections[i + 1]?.startBar ?? p.totalBars + 1) - p.sections[i].startBar;
  const itemBars = (i: PlanItem) => i.improv ?? bars(i.section);
  const rangeLabel =
    range === null
      ? ''
      : `${nameOf(items[next])}${range > next ? ` → ${nameOf(items[range])}` : ''}`;
  const edit = (change: Parameters<typeof editedPlan>[2], ends = finished) => {
    // The only section, nothing kept: the server keeps at least one, so go back to no build at all.
    if ('remove' in change && !s?.kept.length && items.length === 1) {
      p.onStartOver();
      return;
    }
    p.onPlan(editedPlan(items, next, change), ends);
  };
  /** Adds source section `i` to the end of the song, selected. Adding the last one ticks Ends the song. */
  const add = (i: number) => {
    selectAddedRef.current = true;
    edit({ add: i }, finished || i === p.sections.length - 1);
  };
  const crop = (frame: number | null) => {
    stop();
    if (spine) p.onCrop?.(spine.id, frame);
  };
  // The saved song's start, when the first kept take is the trimmed one.
  const first = s?.takes.find((t) => t.id === s.kept[0]);
  const trimAt =
    first && s?.trim && (first.cropOf ?? first.id) === s.trim.take ? s.trim.seconds : null;
  // What Play build plays: the build's own render while it is current, or a
  // spine from an older build whose audio still holds the whole song.
  const preview = s?.preview && spine && s.preview.spine === spine.id ? s.preview : null;
  const buildAudio =
    preview?.status === 'done'
      ? (preview.audioUrl ?? null)
      : spine && !spine.audioStart
        ? spine.audioUrl
        : null;

  return {
    target,
    setTarget,
    count,
    setCount,
    newChords,
    setNewChords,
    menu,
    setMenu,
    drafts,
    setDrafts,
    crops,
    setCrops,
    keptCrop,
    setKeptCrop,
    caption,
    setCaption,
    improvBars,
    setImprovBars,
    sourcePopup,
    sourceLoop,
    setSourceLoop,
    section,
    player,
    playing,
    paused,
    stop,
    toggle,
    seek,
    playheadOf,
    sourceBars,
    selectAddedRef,
    s,
    next,
    spine,
    colours,
    items,
    finished,
    range,
    candidates,
    waiting,
    chunk,
    chunkStage,
    done,
    editable,
    nameOf,
    nextSource,
    colourOf,
    keep,
    undo,
    remove,
    takeWindow,
    shown,
    current,
    generate,
    bars,
    itemBars,
    rangeLabel,
    edit,
    add,
    crop,
    first,
    trimAt,
    preview,
    buildAudio,
  };
}
