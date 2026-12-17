// PreviewOptionsCard.tsx — what is rendered at each rung, and when.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { NumericField } from '@/components/training-studio/shared/NumericField';
import { RefineToggleRow } from './RefineToggleRow';

export interface PreviewOptionsCardProps {
  autoPreview: boolean;
  onAutoPreview: (v: boolean) => void;
  parallel: boolean;
  onParallel: (v: boolean) => void;
  draft: boolean;
  onDraft: (v: boolean) => void;
  takes: number;
  onTakes: (n: number) => void;
  seconds: number;
  onSeconds: (n: number) => void;
  locked: boolean;
}

export const PreviewOptionsCard: React.FC<PreviewOptionsCardProps> = ({
  autoPreview,
  onAutoPreview,
  parallel,
  onParallel,
  draft,
  onDraft,
  takes,
  onTakes,
  seconds,
  onSeconds,
  locked,
}) => {
  const { t } = useTranslation();
  return (
    <div className="rounded-lg border border-zinc-300/60 dark:border-white/5 p-3">
      <div className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider">
        {t('trainingStudio.refine.secPreviews', 'Rung previews')}
      </div>
      <div className="mt-2 flex flex-wrap items-end gap-x-6 gap-y-3">
        <RefineToggleRow
          id="refine-auto-preview"
          checked={autoPreview}
          onChange={onAutoPreview}
          label={t('trainingStudio.refine.autoPreview', 'Render previews at each rung')}
          info={t(
            'trainingStudio.refine.autoPreviewInfo',
            'Render the tracks for every rung as it lands, so the ladder is ready to listen to when the run ends. Off: render rungs by hand from the ladder.',
          )}
          onReset={!locked && !autoPreview ? () => onAutoPreview(true) : undefined}
          muted={locked}
        />
        <RefineToggleRow
          id="refine-parallel"
          checked={parallel}
          onChange={onParallel}
          label={t('trainingStudio.refine.parallel', 'In parallel with training')}
          info={t(
            'trainingStudio.refine.parallelInfo',
            'Render while training continues instead of pausing it at each rung. Needs the VRAM for both (about 22 GB measured); renders run at about half speed and training a little slower. Untick on a smaller card.',
          )}
          onReset={!locked && autoPreview && !parallel ? () => onParallel(true) : undefined}
          muted={locked || !autoPreview}
        />
        <RefineToggleRow
          id="refine-draft"
          checked={draft}
          onChange={onDraft}
          label={t('trainingStudio.refine.draft', 'Draft quality')}
          info={t(
            'trainingStudio.refine.draftInfo',
            'Previews only: the decoder runs 12 ODE steps instead of 32, with the velocity cache off (a raised cache ratio blunts artist likeness), about a third of the decoder time. Timbre is a little softer; structure, diction and late-song behaviour, which the planner sets, are unchanged. Off renders previews at production quality.',
          )}
          onReset={!locked && !draft ? () => onDraft(true) : undefined}
          muted={locked}
        />
        <NumericField
          className="w-24"
          label={t('trainingStudio.refine.takes', 'Tracks')}
          meta={t('trainingStudio.refine.takesMeta', '1–4 · default 2')}
          info={t(
            'trainingStudio.refine.takesInfo',
            'Tracks per rung, different seeds. Renders are not deterministic: one take can decay late while another from the same checkpoint is clean, so two is the minimum to trust a rung.',
          )}
          onReset={!locked && takes !== 2 ? () => onTakes(2) : undefined}
          value={takes}
          min={1}
          max={4}
          disabled={locked}
          onChange={(v) => onTakes(Math.max(1, Math.min(4, Number(v) || 1)))}
        />
        <NumericField
          className="w-28"
          label={t('trainingStudio.refine.seconds', 'Length (s)')}
          meta={t('trainingStudio.refine.secondsMeta', '30–360 · default 300')}
          info={t(
            'trainingStudio.refine.secondsInfo',
            'Preview length. A take shorter than the planned song is cut mid-song at this limit and has no ending, which can read as corruption in its last seconds; the take then shows "preview_limit". Keep it long enough for a whole song (most albums fit in 300 s; 360 is the most).',
          )}
          onReset={!locked && seconds !== 300 ? () => onSeconds(300) : undefined}
          value={seconds}
          min={30}
          max={360}
          step={30}
          disabled={locked}
          onChange={(v) => onSeconds(Math.max(30, Math.min(360, Number(v) || 300)))}
        />
      </div>
    </div>
  );
};
