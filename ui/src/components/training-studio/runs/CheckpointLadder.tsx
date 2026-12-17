// CheckpointLadder.tsx — the checkpoint ladder every engine draws: one card
// per saved checkpoint with its takes, "Render" / "Render more", and "Use this
// …", which makes that step the adapter. The plug-ins whose previewSource is a
// ladder ('yue2-ladder', 'mm3-ladder') map their records to rungs and draw it.
//
// Engine features ride in slots: `header` above the rungs (YuE2's blind toggle
// and album score), and per rung `badges` and `children` (YuE2's KL, replans,
// score buttons and notes). An engine without scores leaves them empty.
import React, { type ReactNode } from 'react';
import { hashKey, useMutationState } from '@tanstack/react-query';
import { LadderAbCompare } from './LadderAbCompare';
import { errorMessage } from '@/utils/format/errorMessage';
import {
  LADDER_IN_USE,
  TrainingLadderActions,
  TrainingPreviewLadderRows,
  TrainingPreviewRung,
  type PreviewTake,
} from '@/components/training-studio/panels/TrainingPreviewPanel';

const checkpointRenderPrefix = ['checkpoint-preview-render'] as const;

export function checkpointRenderKey(
  family: 'minimax-m3' | 'yue2' | 'flash',
  datasetId: string,
  run: string,
) {
  return [...checkpointRenderPrefix, family, datasetId, run] as const;
}

/** The app-wide mutation cache keeps the render request alive across tab switches. */
export function useCheckpointRenderState(mutationKey: ReturnType<typeof checkpointRenderKey>) {
  const renders = useMutationState({
    filters: { mutationKey: checkpointRenderPrefix },
    select: ({ state, options }) => ({
      key: hashKey(options.mutationKey ?? []),
      step: typeof state.variables === 'number' ? state.variables : null,
      status: state.status,
      error: state.error,
    }),
  });
  const key = hashKey(mutationKey);
  const latest = renders.filter((render) => render.key === key).at(-1);
  return {
    rendering: latest?.status === 'pending' ? latest.step : null,
    renderError:
      latest?.status === 'error' && latest.step !== null
        ? { step: latest.step, message: errorMessage(latest.error) }
        : null,
  };
}

export interface CheckpointLadderRung {
  key: string | number;
  step: number;
  /** Element id, for scroll targets. */
  id?: string;
  title: ReactNode;
  takes: PreviewTake[];
  /** Border and tint when the rung is not in use (best, KL rung, base). */
  className?: string;
  badges?: ReactNode;
  renderSettings?: ReactNode;
  /** Engine rows under the title, e.g. scores and notes. */
  children?: ReactNode;
  inUse: boolean;
  /** False when the step has no weights left to render from. */
  canRender: boolean;
  /** Absent: no Use button (the base model, a deleted checkpoint). */
  onUse?: () => void;
}

export const CheckpointLadder: React.FC<{
  rungs: CheckpointLadderRung[];
  header?: ReactNode;
  /** The step being rendered, or null. */
  rendering: number | null;
  onRender: (step: number) => void;
  /** A pick is in flight. */
  picking: boolean;
  /** Render and Use are off on every rung (MM3: the run is still training). */
  locked?: boolean;
  useLabel: string;
}> = ({ rungs, header, rendering, onRender, picking, locked = false, useLabel }) =>
  rungs.length === 0 ? null : (
    <TrainingPreviewLadderRows>
      {header}
      <LadderAbCompare rungs={rungs} />
      {rungs.map((r) => (
        <TrainingPreviewRung
          key={r.key}
          id={r.id}
          title={r.title}
          takes={r.takes}
          className={r.inUse ? LADDER_IN_USE : r.className}
          badges={r.badges}
          actions={
            <>
              {r.renderSettings}
              <TrainingLadderActions
                hasTakes={r.takes.length > 0}
                rendering={rendering === r.step}
                renderDisabled={locked || rendering !== null || !r.canRender}
                onRender={() => onRender(r.step)}
                inUse={r.inUse}
                useDisabled={locked || picking}
                onUse={r.onUse}
                useLabel={useLabel}
              />
            </>
          }
        >
          {r.children}
        </TrainingPreviewRung>
      ))}
    </TrainingPreviewLadderRows>
  );
