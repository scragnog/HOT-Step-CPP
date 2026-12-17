import type { EditLine } from './timingModel';

interface WordDataLike {
  method?: string;
  vocalsIsolated?: boolean;
  diagnostics?: {
    dtw?: boolean;
    wordsMoved?: number;
    fallback?: string | null;
    anchorDrift?: {
      anchors: number;
      medianMs: number;
      p90Ms: number;
      outliers: number;
      worst?: Array<{ line: number; driftMs: number; section?: string }>;
    } | null;
  };
}

export function editorProvenance(
  wordData: WordDataLike | null,
  seed: EditLine[] | null | undefined,
) {
  return wordData
    ? {
        method: wordData.method,
        vocalsIsolated: wordData.vocalsIsolated,
        dtw: wordData.diagnostics?.dtw,
        wordsMoved: wordData.diagnostics?.wordsMoved,
        fallback: wordData.diagnostics?.fallback,
        // Only a full-track run records this, so a file aligned by a selection run
        // alone shows the badge it always did.
        anchorDrift: wordData.diagnostics?.anchorDrift ?? null,
      }
    : seed?.length
      ? {
          // No word sidecar: these chips came from the `.lrc`'s line times, and the
          // badge says so rather than implying that anything heard the words.
          method: 'lrc lines',
          detail:
            'Split from the .lrc\u2019s line times: this track has no word timings yet, so each word starts somewhere inside its line and the placements are a guess until they are checked by ear.',
        }
      : null;
}
