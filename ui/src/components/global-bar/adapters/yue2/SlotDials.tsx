// SlotDials.tsx — the strength dials for one YuE2 slot: re-base, planner (AR
// only), composer, attention/MLP, and the depth thirds behind a disclosure.
//
// None of these commit per tick: the panel keeps a draft and commits when a drag
// ends, a typed value is confirmed, or Reset is pressed.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { AlertTriangle, ChevronDown, ChevronRight, RotateCcw } from 'lucide-react';
import { Slider } from '@/components/shared/controls/Slider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { DEFAULT_STRENGTH, UNITY, type Dials, type SlotKind } from './model';

export interface SlotDialsProps {
  kind: SlotKind;
  draft: Dials;
  edit: (patch: Partial<Dials>) => void;
  onCommit: () => void;
  /** Reset every dial to unity. */
  onReset: () => void;
  disabled: boolean;
  /** The adapter was trained on another variant, so re-base applies. */
  showRebase: boolean;
  showDepth: boolean;
  onToggleDepth: () => void;
}

export const SlotDials: React.FC<SlotDialsProps> = ({
  kind,
  draft,
  edit,
  onCommit,
  onReset,
  disabled,
  showRebase,
  showDepth,
  onToggleDepth,
}) => {
  const { t } = useTranslation();

  return (
    <>
      {showRebase && (
        <Slider
          label={t('globalBar.yue2AdapterRebase', 'Re-base strength (β)')}
          info={t(
            'globalBar.yue2AdapterRebaseHint',
            'How far the layers this adapter targets move toward the model it was trained on before it merges. 1 runs them as that model, 0 applies the adapter to the loaded model unchanged.',
          )}
          value={draft.rebase}
          onChange={(v) => edit({ rebase: v })}
          min={0}
          max={1}
          step={0.05}
          showInput
          defaultValue={UNITY.rebase}
          onCommit={onCommit}
          disabled={disabled}
        />
      )}

      {/* ── Strength dials ── */}
      {kind === 'ar' && (
        <Slider
          label={t('globalBar.yue2AdapterPlannerStrength', 'Planner Strength')}
          info={t(
            'globalBar.yue2AdapterPlannerStrengthHint',
            "Strength while the AR writes the score: the lead sheet of melody, chords and sections it plans before any audio. Lower it to keep the base model's songwriting while the adapter still shapes the sound. It follows Composer Strength until you move it; Reset makes it follow again. Only used with Chain of Thought on. When it differs from Composer Strength, planning and rendering each load the model at their own strength, so every generation reloads the model twice.",
          )}
          value={draft.plan ?? draft.scale}
          onChange={(v) => edit({ plan: v })}
          min={0}
          max={2}
          step={0.05}
          showInput
          defaultValue={draft.scale}
          onReset={() => edit({ plan: null })}
          onCommit={onCommit}
          disabled={disabled}
        />
      )}
      <Slider
        label={
          kind === 'ar'
            ? t('globalBar.yue2AdapterComposerStrength', 'Composer Strength')
            : t('globalBar.yue2AdapterStrength', 'Strength')
        }
        info={
          kind === 'ar'
            ? t(
                'globalBar.yue2AdapterComposerStrengthHint',
                'Strength while the AR writes the audio tokens: it turns the score into the actual performance, arrangement and sound. Every other dial below multiplies on top of both strengths, so 0 here turns the adapter off for the render without clearing the pick.',
              )
            : t(
                'globalBar.yue2AdapterStrengthHint',
                'Master strength for this half. Every other dial multiplies on top of it, so 0 here turns the adapter off without clearing the pick.',
              )
        }
        value={draft.scale}
        onChange={(v) => edit({ scale: v })}
        min={0}
        max={2}
        step={0.05}
        showInput
        defaultValue={DEFAULT_STRENGTH[kind]}
        onCommit={onCommit}
        disabled={disabled}
      />
      <Slider
        label={t('globalBar.yue2AdapterAttn', 'Attention')}
        info={t(
          'globalBar.yue2AdapterGroupHint',
          'Hold the attention and MLP sites at different strengths. Timbre tends to sit in attention and phrasing in the MLPs, so pulling one back is how you keep half of what an adapter learned.',
        )}
        value={draft.attn}
        onChange={(v) => edit({ attn: v })}
        min={0}
        max={2}
        step={0.05}
        showInput
        defaultValue={UNITY.attn}
        onCommit={onCommit}
        disabled={disabled}
      />
      <Slider
        label={t('globalBar.yue2AdapterMlp', 'MLP')}
        info={t(
          'globalBar.yue2AdapterGroupHint',
          'Hold the attention and MLP sites at different strengths. Timbre tends to sit in attention and phrasing in the MLPs, so pulling one back is how you keep half of what an adapter learned.',
        )}
        value={draft.mlp}
        onChange={(v) => edit({ mlp: v })}
        min={0}
        max={2}
        step={0.05}
        showInput
        defaultValue={UNITY.mlp}
        onCommit={onCommit}
        disabled={disabled}
      />

      <div className="flex items-center justify-between gap-2 pt-1">
        <button
          type="button"
          onClick={onToggleDepth}
          className="flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
        >
          {showDepth ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
          {t('globalBar.yue2AdapterDepth', 'Depth thirds (advanced)')}
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={onReset}
          data-tooltip={
            t('globalBar.yue2AdapterResetHint', 'Restore the default strength settings') as string
          }
          className="flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors disabled:opacity-40"
        >
          <RotateCcw size={11} />
          {t('globalBar.yue2AdapterReset', 'Reset')}
        </button>
      </div>

      {showDepth && (
        <div className="space-y-3 pl-3 border-l-2 border-amber-500/30">
          <div className="flex gap-2 items-start">
            <AlertTriangle size={12} className="text-amber-500 flex-shrink-0 mt-0.5" />
            <ParamLabel
              label={t(
                'globalBar.yue2AdapterDepthWarningShort',
                'Leave these at 1.0 for renders you want to keep.',
              )}
              info={t(
                'globalBar.yue2AdapterDepthWarning',
                "Each dial covers a third of the planner's transformer blocks by depth (the first, middle and last third of the stack), not the start, middle and end of the song: every block processes the whole song. Each multiplies the adapter's strength in those blocks on top of the master and attention/MLP dials, so 1.0 changes nothing. On the MM3 planner the late third turned out to carry sequence termination, and halving it produced songs that faded out or never ended; the early third drove tempo. Nothing says YuE2 divides the work the same way, which is exactly why these are a probe rather than a setting.",
              )}
              className="text-[10px] text-amber-500/90 leading-relaxed"
            />
          </div>
          <Slider
            label={t('globalBar.yue2AdapterEarly', 'Early third')}
            info={t(
              'globalBar.yue2AdapterEarlyInfo',
              "Multiplies this adapter's strength in the first third of the planner's blocks (depth, not song position), on top of the master and attention/MLP dials. On the MM3 planner these blocks drove tempo and basic feel; nothing yet confirms YuE2 keeps the same things there. Lower it if the adapter is bending tempo or groove in ways you do not want, raise it if the render ignores the artist's feel, and leave it at 1.0 for renders you want to keep.",
            )}
            value={draft.early}
            onChange={(v) => edit({ early: v })}
            min={0}
            max={2}
            step={0.05}
            showInput
            defaultValue={UNITY.early}
            onCommit={onCommit}
            disabled={disabled}
          />
          <Slider
            label={t('globalBar.yue2AdapterMid', 'Middle third')}
            info={t(
              'globalBar.yue2AdapterMidInfo',
              "Multiplies this adapter's strength in the middle third of the planner's blocks (depth, not song position), on top of the master and attention/MLP dials. Nothing yet says what YuE2 keeps in its middle blocks, so this is a probe: lower it and listen for what changes, and leave it at 1.0 for renders you want to keep.",
            )}
            value={draft.mid}
            onChange={(v) => edit({ mid: v })}
            min={0}
            max={2}
            step={0.05}
            showInput
            defaultValue={UNITY.mid}
            onCommit={onCommit}
            disabled={disabled}
          />
          <Slider
            label={t('globalBar.yue2AdapterLate', 'Late third')}
            info={t(
              'globalBar.yue2AdapterLateInfo',
              "Multiplies this adapter's strength in the last third of the planner's blocks (depth, not song position), on top of the master and attention/MLP dials. On the MM3 planner these blocks carried sequence termination: halving this dial produced songs that faded out or never ended, so if a render loses its ending after you lower it, that is the same effect. Nothing confirms YuE2 divides its blocks the same way; treat it as a probe and leave it at 1.0 for renders you want to keep.",
            )}
            value={draft.late}
            onChange={(v) => edit({ late: v })}
            min={0}
            max={2}
            step={0.05}
            showInput
            defaultValue={UNITY.late}
            onCommit={onCommit}
            disabled={disabled}
          />
        </div>
      )}
    </>
  );
};
