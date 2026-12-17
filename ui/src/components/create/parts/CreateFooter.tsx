import { ListPlus, Loader2, Music2, Zap } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Fold } from '@/components/shared/controls/Fold';
import { StudioDraftPicker } from '@/components/shared/overlays/StudioDraftPicker';
import type { useStudioDraftMirror } from '@/hooks/useStudioDraftMirror';

type Preview = {
  open: boolean;
  data: unknown;
  error: string | null;
};

/** The Generate footer: minimized score chip, Generate button and Drafts fold. */
export function CreateFooter(props: {
  scorePreview: Preview;
  scoreMin: boolean;
  setScoreMin: (value: boolean) => void;
  yue2Ui: boolean;
  activeJobCount: number;
  handleGenerate: () => void;
  disabled: boolean;
  draft: ReturnType<typeof useStudioDraftMirror>;
  applyDraft: (body: { fields: Record<string, unknown> }) => void;
  refuseDraft: (body: { backendId?: string }) => string;
}) {
  const {
    scorePreview,
    scoreMin,
    setScoreMin,
    yue2Ui,
    activeJobCount,
    handleGenerate,
    disabled,
    draft,
    applyDraft,
    refuseDraft,
  } = props;
  const { t } = useTranslation();
  return (
    <div className="px-4 py-3 border-t border-zinc-200 dark:border-white/5 space-y-2">
      {scorePreview.open && scoreMin && (
        <button
          onClick={() => setScoreMin(false)}
          className="w-full flex items-center justify-center gap-2 py-1.5 rounded-lg text-xs font-semibold border border-amber-500/50 text-amber-700 dark:text-amber-300 hover:bg-amber-500/10"
        >
          {scorePreview.data ? (
            <Music2 size={12} />
          ) : (
            <Loader2 size={12} className="animate-spin" />
          )}
          {scorePreview.error
            ? t('createPanel.yue2ScoreChipError', 'Lead sheet failed — reopen')
            : scorePreview.data
              ? t('createPanel.yue2ScoreChipReady', 'Lead sheet ready — reopen')
              : t('createPanel.yue2ScoreChipPlanning', 'Planning the lead sheet…')}
        </button>
      )}
      <button
        className="w-full flex items-center justify-center gap-2 py-3 rounded-xl font-semibold text-sm transition-all duration-200 disabled:opacity-50 disabled:cursor-not-allowed bg-gradient-to-r from-pink-600 to-purple-600 hover:from-pink-500 hover:to-purple-500 hover:shadow-lg hover:shadow-pink-500/20 text-white"
        onClick={handleGenerate}
        disabled={disabled}
      >
        {activeJobCount > 0 ? (
          <>
            <ListPlus size={18} />
            {t('createPanel.queueGeneration')}
            <span className="ml-1 inline-flex items-center justify-center min-w-[20px] h-5 px-1.5 rounded-full bg-white/20 text-xs font-bold tabular-nums">
              {activeJobCount}
            </span>
          </>
        ) : (
          <>
            <Zap size={18} />
            {t('createPanel.generate')}
          </>
        )}
      </button>
      <Fold title={t('studioDrafts.title', 'Drafts')} storageKey="hs-create-fold-drafts">
        <StudioDraftPicker
          control={draft}
          textKey="hs-title"
          apply={applyDraft}
          refuse={refuseDraft}
          namedSave={yue2Ui}
          inline
        />
      </Fold>
    </div>
  );
}
