// TimingRow.tsx — the Timing scope: the two AI passes over whole spans, their
// licence badge, and the offsets that move every word or everything after the
// selection.
//
// This is the rarest row, and on a short screen the stack of header, line, word,
// transport and preview leaves it costing the timeline its height. It is a
// disclosure, closed by default: the scope label and a single button stay on
// screen, the run's stage and any error stay beside them, and one click opens
// the controls. The open state belongs to the DOM (`<details>`), so it needs no
// state of its own and survives a playhead tick.
import React from 'react';
import { ChevronDown, Sparkles } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { BTN, DIVIDER, ROW_BLOCK, ROW_BODY, ROW_LABEL } from '../editorStyles';
import { LyricEditorRepairPopover } from '../LyricEditorRepairPopover';
import type { RealignSettings } from '@/storage/lyricEditorSettings';

export interface TimingRowProps {
  onRealign: () => void;
  realignDisabled?: boolean;
  /** Re-runs only the statistics pass: seconds, no Whisper and no model. */
  onRepairTimings: () => void;
  repairDisabled?: boolean;
  /** The pass's switches, remembered per track. */
  repairSettings: RealignSettings;
  onRepairSettingsChange: (next: RealignSettings) => void;
  /** The lines the selection touches, or null with nothing selected. */
  selectionLines: { fromLine: number; toLine: number } | null;
  /** Whether any word is selected: the ripple offsets act on it. */
  hasWord: boolean;
  /** The committed step, in milliseconds. */
  step: number;
  /** Moves every word by `ms`, for an offset that is wrong throughout. */
  onShiftAll: (ms: number) => void;
  /** Moves the selection and everything after it by `ms`. */
  onShiftFromSelection: (ms: number) => void;
  /** The pipeline stage while a run is in flight, for the label beside it. */
  alignStage?: string | null;
  alignError?: string | null;
}

export const TimingRow: React.FC<TimingRowProps> = ({
  onRealign,
  realignDisabled,
  onRepairTimings,
  repairDisabled,
  repairSettings,
  onRepairSettingsChange,
  selectionLines,
  hasWord,
  step,
  onShiftAll,
  onShiftFromSelection,
  alignStage,
  alignError,
}) => {
  const { t } = useTranslation();

  // One selected line says "line 6", not "lines 6-6".
  const realignLabel = !selectionLines
    ? t('lyrics.editor.realignAll', 'Re-align track')
    : selectionLines.fromLine === selectionLines.toLine
      ? t('lyrics.editor.realignOneLine', 'Re-align line {{line}}', {
          line: selectionLines.fromLine + 1,
        })
      : t('lyrics.editor.realignRange', 'Re-align lines {{from}}-{{to}}', {
          from: selectionLines.fromLine + 1,
          to: selectionLines.toLine + 1,
        });

  return (
    <details className={ROW_BLOCK}>
      <summary className="flex cursor-pointer list-none flex-wrap items-center gap-2 [&::-webkit-details-marker]:hidden">
        <span className={ROW_LABEL}>{t('lyrics.editor.scopeTiming', 'Timing')}</span>
        <span className="flex items-center gap-1 rounded-md border border-zinc-300 px-1.5 py-0.5 text-[11px] text-zinc-600 dark:border-white/10 dark:text-zinc-300">
          <ChevronDown size={12} />
          {t('lyrics.editor.timingControls', 'Align and offsets')}
        </span>
        {alignStage && <span className="ml-1 text-[10px] text-amber-500">{alignStage}…</span>}
        {alignError && (
          <span className="ml-1 max-w-[60ch] truncate text-[10px] text-red-400">{alignError}</span>
        )}
      </summary>
      <div className={`${ROW_BODY} pt-1.5 pl-14`}>
        <LyricEditorRepairPopover
          settings={repairSettings}
          onChange={onRepairSettingsChange}
          onApply={onRepairTimings}
          disabled={repairDisabled}
        />
        <HintButton
          label={realignLabel}
          info={t(
            'lyrics.editor.realignHint',
            'Runs Whisper over this audio and then the CTC forced aligner over the same span, replacing only the lines you selected. Nothing outside the selection is re-timed. With nothing selected it runs the whole track.',
          )}
          className={BTN}
          onClick={onRealign}
          disabled={realignDisabled}
        >
          <Sparkles size={12} />
          {realignLabel}
        </HintButton>
        <Toggle
          size="sm"
          accent="pink"
          checked={repairSettings.uniqueRefine === true}
          onChange={(value) => onRepairSettingsChange({ ...repairSettings, uniqueRefine: value })}
          label={t('lyrics.editor.refineUnique', 'Refine unique lines')}
          info={t(
            'lyrics.editor.refineUniqueInfo',
            'Whole-track re-align only. After the global pass, each line that is not a repeat is aligned again on a small crop around it. Later repeats then copy its timing. This can fix a line the global pass placed badly, but it runs the aligner once for each unique line and takes longer. Selected-range and single-line re-aligns do not use it.',
          )}
          disabled={repairDisabled || realignDisabled}
        />
        {/* The licence notice belongs where the button is: the aligner's weights
            are non-commercial, and the timings a run produces are not. The same
            hover card as every other explained control: a native `title` here
            looked nothing like the rest of the app (rule 3 of
            docs/dev/ui-design.md). */}
        <ParamLabel
          label={t('lyrics.editor.alignerLicence', 'CC BY-NC 4.0')}
          info={t(
            'lyrics.editor.alignerLicenceInfo',
            'Whisper is MIT-licensed. The CTC word aligner runs Meta’s MMS_FA weights, licensed CC BY-NC 4.0: non-commercial use. HOT-Step itself is open source and non-commercial, and the timings it produces are just times, so they carry no extra restriction.',
          )}
        >
          <span className="rounded bg-zinc-500/10 px-1 py-0.5 text-[9px] uppercase tracking-wider opacity-60">
            {t('lyrics.editor.alignerLicence', 'CC BY-NC 4.0')}
          </span>
        </ParamLabel>
        <span className={DIVIDER} />
        <span className="opacity-60">{t('lyrics.editor.wholeTrack', 'Whole track')}</span>
        <HintButton
          label={t('lyrics.editor.wholeTrackEarlier', 'Whole track earlier')}
          info={t(
            'lyrics.editor.wholeTrackInfo',
            'Moves every word and line by the step, for an offset that is wrong from the first line to the last. Stops at zero rather than going negative.',
          )}
          className={BTN}
          onClick={() => onShiftAll(-step)}
        >
          -{step} ms
        </HintButton>
        <HintButton
          label={t('lyrics.editor.wholeTrackLater', 'Whole track later')}
          info={t(
            'lyrics.editor.wholeTrackInfo',
            'Moves every word and line by the step, for an offset that is wrong from the first line to the last.',
          )}
          className={BTN}
          onClick={() => onShiftAll(step)}
        >
          +{step} ms
        </HintButton>
        <span className={DIVIDER} />
        <span className="opacity-60">{t('lyrics.editor.fromSelected', 'From selected')}</span>
        <HintButton
          label={t('lyrics.editor.rippleEarlier', 'Ripple earlier')}
          info={t(
            'lyrics.editor.shiftLeftHint',
            'Moves the selected word and everything after it earlier by the step, leaving the part already right where it is. The fix for drift that builds up through the track.',
          )}
          className={BTN}
          onClick={() => onShiftFromSelection(-step)}
          disabled={!hasWord}
        >
          ← {step} ms
        </HintButton>
        <HintButton
          label={t('lyrics.editor.rippleLater', 'Ripple later')}
          info={t(
            'lyrics.editor.shiftRightHint',
            'Moves the selected word and everything after it later by the step, leaving the part before it alone.',
          )}
          className={BTN}
          onClick={() => onShiftFromSelection(step)}
          disabled={!hasWord}
        >
          {step} ms →
        </HintButton>
      </div>
    </details>
  );
};

