import { useCallback, useState } from 'react';
import { generateApi } from '@/services/api';
import { errorMessage } from '@/utils/format/errorMessage';
import type { Yue2ScorePreviewData } from '../Yue2ScorePreviewModal';
import type { GenerationParams } from '@/types';
import type { useAuth } from '@/context/AuthContext';

/** YuE2 score preview: the "Preview the score first" toggle plans the lead
 *  sheet, shows it, and only enqueues the render once the user says Continue —
 *  with THAT score and THAT seed pinned. */
export function useScorePreview(opts: {
  token: ReturnType<typeof useAuth>['token'];
  gpRandomSeed: boolean;
  gpSeed: GenerationParams['seed'];
}) {
  const { token, gpRandomSeed, gpSeed } = opts;
  const [scorePreview, setScorePreview] = useState<{
    open: boolean;
    params: Partial<GenerationParams> | null;
    data: Yue2ScorePreviewData | null;
    error: string | null;
  }>({ open: false, params: null, data: null, error: null });
  // Minimised: the sheet is hidden but the plan stays until Continue, Retry or Cancel.
  const [scoreMin, setScoreMin] = useState(false);
  const planScore = useCallback(
    async (params: Partial<GenerationParams>, freshSeed: boolean, typedSeed?: number) => {
      if (!token) return;
      setScoreMin(false);
      setScorePreview({ open: true, params, data: null, error: null });
      try {
        // The plan and the render must share a seed for the render to be
        // reproducible from the sheet the user approved. Retry asks for a new
        // draw; the first attempt honours the global seed control.
        const seedParams =
          typedSeed !== undefined
            ? { ...params, randomSeed: false, seed: typedSeed }
            : freshSeed
              ? { ...params, randomSeed: true, seed: -1 }
              : { ...params, randomSeed: gpRandomSeed, seed: gpSeed };
        const data = await generateApi.yue2Plan(seedParams);
        setScorePreview((prev) => (prev.open ? { ...prev, data } : prev));
      } catch (err) {
        setScorePreview((prev) => (prev.open ? { ...prev, error: errorMessage(err) } : prev));
      }
    },
    [token, gpRandomSeed, gpSeed],
  );
  return { scorePreview, setScorePreview, scoreMin, setScoreMin, planScore };
}
