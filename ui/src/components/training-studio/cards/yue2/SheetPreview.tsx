// SheetPreview.tsx — the YuE2 lead-sheet section: the rendered score and the
// audio preview, under SheetCard.
//
// Cut from Yue2ArTrainCard.tsx (frontend-architecture.md §6, one part per
// commit). Nothing here starts a job: it reads what the sheet stage already
// wrote. `reloadKey` changes whenever the manifest's abc/abc_error counts do (a
// run or re-run finished), which is the cue to refetch the picker list.

import { useQuery } from '@tanstack/react-query';
import abcjs from 'abcjs';
import 'abcjs/abcjs-audio.css';
import { AlertTriangle, ChevronDown, ChevronRight, Loader2 } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { pollWhile } from '@/queries/contract';
import { useReload } from '@/queries/training-runs/hooks';
import { runQueries } from '@/queries/training-runs/queries';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { LABEL } from '@/components/training-studio/lib/yue2CardUi';
import { sampleAudioUrl } from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { errorMessage } from '@/utils/format/errorMessage';
import { followNoteInBox } from '@/utils/abc/abcFollow';
import {
  createScoreController,
  reportScorePlaybackError,
  scoreSynthOptions,
  withBundledScorePrograms,
} from '@/utils/abc/abcScorePlayback';


// ── Lead sheets: score + audio preview ──────────────────────────────────────
//
// A collapsible section under Yue2SheetCard, not its own card: nothing here
// starts a job, it only reads what the stage already wrote. `reloadKey`
// changes whenever the manifest's abc/abc_error counts do (a run or re-run
// finished), which is the cue to refetch the picker list.

export function Yue2SheetPreview({
  datasetId,
  reloadKey,
  live,
}: {
  datasetId: string;
  reloadKey: number;
  live: boolean;
}) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const worker = useTrainingStore((s) => s.trainingWorker);
  const sourcesQuery = useQuery({
    ...runQueries.sources(worker, datasetId),
    enabled: open,
    refetchInterval: pollWhile(() => live, 5000),
  });
  const sources = sourcesQuery.data?.sources ?? null;
  const listError = sourcesQuery.error?.message ?? '';
  const [selected, setSelected] = useState('');
  const detailQuery = useQuery({
    ...runQueries.source(worker, datasetId, selected),
    enabled: open && !!selected,
  });
  const detail = detailQuery.data ?? null;
  const detailError = detailQuery.error?.message ?? '';
  const loadingDetail = detailQuery.isPending;
  useReload(runQueries.sources(worker, datasetId).queryKey, reloadKey);
  // Two nested refs, not one. abcjs's `responsive: 'resize'` mode renders
  // straight into whatever element it's given and reaches into that SAME
  // element's inline style to install a padding-bottom aspect-ratio hack
  // (abcjs/src/write/svg.js setResponsiveWidth: position/width/padding-bottom/
  // overflow:hidden), so it was clobbering this component's own maxHeight +
  // overflow-auto on that div and, independently, CSS max-height never
  // constrains a percentage padding-bottom in the first place — the box just
  // grew to the score's full aspect-ratio height with no scrollbar. scoreRef
  // is the plain, unconstrained div abcjs is free to mutate; scoreOuterRef is
  // the actual fixed-height scroll container, which abcjs never touches.
  const scoreOuterRef = useRef<HTMLDivElement | null>(null);
  const scoreRef = useRef<HTMLDivElement | null>(null);
  // abcjs renders into a DOM node, so its warning/failure text is written to
  // that node rather than mirrored into React state: the render already owns
  // the node, and a state write from the render effect would cascade.
  const renderNoteRef = useRef<HTMLDivElement | null>(null);
  const setRenderNote = (message: string) => {
    const el = renderNoteRef.current;
    if (!el) return;
    el.textContent = message;
    el.hidden = message === '';
  };
  const audioControlRef = useRef<HTMLDivElement | null>(null);

  // A source that vanished (or stopped being usable) falls back to the first
  // usable one. Render-time, keyed on the list itself, so it runs once per
  // answer instead of once per render.
  const [selectionCheckedFor, setSelectionCheckedFor] = useState<unknown>(null);
  if (sources && sources !== selectionCheckedFor) {
    setSelectionCheckedFor(sources);
    if (!sources.some((source) => source.name === selected && source.ok)) {
      setSelected(sources.find((source) => source.ok)?.name ?? '');
    }
  }

  // The fetch above never clears a stale `detail` synchronously on unmount of
  // interest (that would be a setState-in-effect lint violation) — this
  // guards the render instead, so switching tracks never shows the PREVIOUS
  // track's score while the new one is still loading.
  const showDetail = detail && detail.name === selected && !loadingDetail;

  // Render the score and wire the transport once a lead sheet comes back.
  // abcjs's SynthController builds its own play/pause/progress UI inside
  // audioControlRef; the first Play click is the user gesture the browser
  // needs before it lets an AudioContext make sound. It loads bundled samples
  // on that click.
  useEffect(() => {
    // `open` too: collapsing the section keeps this component mounted, and the
    // synth plays on its own AudioContext until it is told to stop.
    if (!open || !showDetail || !detail?.abc || !scoreRef.current) return;
    scoreRef.current.innerHTML = '';
    let tunes: ReturnType<typeof abcjs.renderAbc> | undefined;
    try {
      tunes = abcjs.renderAbc(scoreRef.current, detail.abc, {
        responsive: 'resize',
        add_classes: true,
      });
    } catch (e) {
      setRenderNote(`abcjs could not render this sheet: ${errorMessage(e)}`);
      return;
    }
    if (!tunes) return;
    const warnings = tunes[0]?.warnings;
    setRenderNote(
      warnings && warnings.length ? `abcjs warnings: ${warnings.slice(0, 3).join(' | ')}` : '',
    );
    let synthControl: InstanceType<typeof abcjs.synth.SynthController> | null = null;
    if (audioControlRef.current && abcjs.synth.supportsAudio() && tunes[0]) {
      audioControlRef.current.innerHTML = '';
      synthControl = createScoreController();
      // Follow the playback: abcjs calls onEvent per note with the SVG
      // elements it drew for it (add_classes above), so we tint those and
      // keep them in view inside the scrolling paper.
      const box = scoreOuterRef.current;
      let lit: Element[] = [];
      const cursorControl = {
        onStart() {
          lit.forEach((el) => el.classList.remove('abcjs-highlight'));
          lit = [];
        },
        onEvent(ev: { elements?: Element[][] }) {
          lit.forEach((el) => el.classList.remove('abcjs-highlight'));
          lit = (ev.elements ?? []).flat();
          lit.forEach((el) => el.classList.add('abcjs-highlight'));
          followNoteInBox(lit[0], box);
        },
        onFinished() {
          lit.forEach((el) => el.classList.remove('abcjs-highlight'));
          lit = [];
        },
      };
      synthControl.load(audioControlRef.current, cursorControl, {
        displayLoop: false,
        displayRestart: true,
        displayPlay: true,
        displayProgress: true,
        displayWarp: false,
      });
      void synthControl
        .setTune(withBundledScorePrograms(tunes[0]), false, scoreSynthOptions)
        .catch(reportScorePlaybackError);
    }
    // Switching track, collapsing the preview or unmounting all land here.
    return () => {
      try {
        synthControl?.pause();
      } catch {
        /* nothing was playing */
      }
    };
  }, [detail, showDetail, open]);

  return (
    <div className="mt-3 pt-3 border-t border-zinc-200 dark:border-white/10">
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
      >
        {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        {t('trainingStudio.yue2ar.sheetPreview', 'Preview a lead sheet')}
      </button>

      {open && (
        <div className="mt-3 space-y-3">
          {listError && (
            <div className="flex items-start gap-2 text-xs text-amber-600 dark:text-amber-400">
              <AlertTriangle size={14} className="mt-0.5 flex-shrink-0" />
              <span>{listError}</span>
            </div>
          )}

          {sources && (
            <label className="flex flex-col gap-1">
              <ParamLabel
                label={t('trainingStudio.yue2ar.sheetTrack', 'Track')}
                className={LABEL}
                info={t(
                  'trainingStudio.yue2ar.sheetTrackInfo',
                  "Chooses which source's lead sheet and original audio show below. It only picks what this " +
                    'preview shows — it starts no job and changes nothing that gets trained.',
                )}
              />
              <StyledSelect
                accent="amber"
                value={selected}
                onChange={setSelected}
                placeholder={
                  t('trainingStudio.yue2ar.sheetTrackPick', 'Choose a source…') as string
                }
                options={sources.map((s) => ({
                  value: s.name,
                  disabled: !s.ok,
                  label: s.ok
                    ? `${s.name}${s.repaired ? ` (${t('trainingStudio.yue2ar.sheetRepairedTag', 'repaired')})` : ''}`
                    : `${s.name} — ${s.error || t('trainingStudio.yue2ar.sheetTrackNone', 'no lead sheet')}`,
                }))}
              />
            </label>
          )}

          {loadingDetail && (
            <div className="flex items-center gap-2 text-[11px] text-zinc-500">
              <Loader2 size={12} className="animate-spin" />{' '}
              {t('trainingStudio.yue2ar.sheetLoading', 'Loading…')}
            </div>
          )}

          {detailError && (
            <div className="flex items-start gap-2 text-xs text-amber-600 dark:text-amber-400">
              <AlertTriangle size={14} className="mt-0.5 flex-shrink-0" />
              <span>{detailError}</span>
            </div>
          )}

          {showDetail &&
            detail &&
            (detail.abc_error ? (
              <div className="text-[11px] text-amber-600 dark:text-amber-400 leading-relaxed">
                {t(
                  'trainingStudio.yue2ar.sheetSoftFail',
                  'This source soft-failed to render a lead sheet: {{error}}',
                  { error: detail.abc_error },
                )}
                {detail.abc_repaired && (
                  <div className="mt-1">
                    {t('trainingStudio.yue2ar.sheetRepairedNote', 'repaired: {{repaired}}', {
                      repaired: detail.abc_repaired,
                    })}{' '}
                    {t(
                      'trainingStudio.yue2ar.sheetRepairedStillFailed',
                      '(still failed after repair)',
                    )}
                  </div>
                )}
              </div>
            ) : detail.abc ? (
              <div className="space-y-2">
                <div
                  ref={scoreOuterRef}
                  style={{ maxHeight: 420 }}
                  className="bg-white rounded-lg overflow-y-auto overflow-x-hidden"
                >
                  <div
                    ref={scoreRef}
                    className="text-black p-2 [&_svg]:fill-current [&_.abcjs-highlight]:fill-amber-500 [&_.abcjs-highlight]:stroke-amber-500"
                  />
                </div>
                <div
                  ref={renderNoteRef}
                  hidden
                  className="mt-1 text-[11px] text-amber-600 dark:text-amber-400 break-words"
                />
                {detail.abc_repaired && (
                  <div className="mt-1 text-[11px] text-amber-600 dark:text-amber-400 break-words">
                    {t('trainingStudio.yue2ar.sheetRepairedNote', 'repaired: {{repaired}}', {
                      repaired: detail.abc_repaired,
                    })}
                  </div>
                )}
                <div ref={audioControlRef} className="text-xs" />
                <div className="flex flex-col gap-1">
                  <span className={LABEL}>
                    {t('trainingStudio.yue2ar.sheetOriginal', 'Original audio')}
                  </span>
                  <audio
                    controls
                    className="w-full h-8"
                    src={sampleAudioUrl(datasetId, detail.sampleId)}
                  />
                </div>
              </div>
            ) : (
              <span className="text-[11px] text-zinc-500">
                {t('trainingStudio.yue2ar.sheetTrackNone', 'No lead sheet for this source.')}
              </span>
            ))}
        </div>
      )}
    </div>
  );
}
