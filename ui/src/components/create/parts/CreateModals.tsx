import { AiGenerateModal, type AiGenerateResult } from '../AiGenerateModal';
import { Yue2ScorePreviewModal } from '../Yue2ScorePreviewModal';
import { requestedScoreKey } from '../scoreTransforms';
import type { useScorePreview } from '../hooks/useScorePreview';
import type { CreateIntent } from '../../../../../server/src/contracts/resolution';
import type { GenerationParams } from '@/types';

/** Create's two modals: AI Generate and the YuE2 lead-sheet preview. */
export function CreateModals(props: {
  aiModalOpen: boolean;
  setAiModalOpen: (value: boolean) => void;
  handleAiResult: (result: AiGenerateResult) => void;
  score: ReturnType<typeof useScorePreview>;
  setLyrics: (value: string) => void;
  onGenerate: (params: Partial<GenerationParams>, intent?: CreateIntent) => void;
  createIntent: (
    legacyParams: Partial<GenerationParams>,
    intentLyrics?: string,
  ) => CreateIntent;
}) {
  const {
    aiModalOpen,
    setAiModalOpen,
    handleAiResult,
    score,
    setLyrics,
    onGenerate,
    createIntent,
  } = props;
  const { scorePreview, setScorePreview, scoreMin, setScoreMin, planScore } = score;
  return (
    <>
      <AiGenerateModal
        isOpen={aiModalOpen}
        onClose={() => setAiModalOpen(false)}
        onResult={handleAiResult}
      />

      {/* YuE2 lead-sheet preview: continue renders the approved score with
          its seed pinned; retry plans again with a fresh seed. */}
      <Yue2ScorePreviewModal
        open={scorePreview.open && !scoreMin}
        data={scorePreview.data}
        error={scorePreview.error}
        requestedKey={requestedScoreKey(scorePreview.params?.keyScale, scorePreview.params?.caption)}
        onAbcChange={(abc) =>
          setScorePreview((prev) => (prev.data ? { ...prev, data: { ...prev.data, abc } } : prev))
        }
        lyrics={scorePreview.params?.lyrics ?? ''}
        onLyricsChange={(lyrics) =>
          setScorePreview((prev) =>
            prev.params ? { ...prev, params: { ...prev.params, lyrics } } : prev,
          )
        }
        onMinimize={() => setScoreMin(true)}
        onCancel={() => {
          setScoreMin(false);
          setScorePreview({ open: false, params: null, data: null, error: null });
        }}
        onRetry={(seed) => {
          if (scorePreview.params) void planScore(scorePreview.params, true, seed);
        }}
        onContinue={() => {
          const { params, data } = scorePreview;
          setScoreMin(false);
          setScorePreview({ open: false, params: null, data: null, error: null });
          if (!params || !data) return;
          const approved = {
            ...params,
            yue2Abc: data.abc,
            seed: data.seed,
            randomSeed: false,
          } as Partial<GenerationParams>;
          const approvedLyrics = params.lyrics ?? '';
          setLyrics(approvedLyrics);
          onGenerate(approved, createIntent(approved, approvedLyrics));
        }}
      />
    </>
  );
}
