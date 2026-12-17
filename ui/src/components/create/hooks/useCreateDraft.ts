import { useCallback, useMemo } from 'react';
import { useStudioDraftMirror } from '@/hooks/useStudioDraftMirror';
import { writePersistedState } from '@/hooks/usePersistedState';
import { useBackendStore } from '@/stores/backendStore';
import { applyCreateDraft, liveBackendRefusal } from '../createContent';
import type { useAuth } from '@/context/AuthContext';
import type { Yue2CaptionSelection } from '@/utils/lyrics/yue2CaptionSource';

type Mm3CompositionState = { brief: string; caption: string } | null;

/** The form and its caption choices, mirrored into this browser's server draft,
 *  with a loaded draft going through the same persisted keys the form reads. */
export function useCreateDraft(opts: {
  token: ReturnType<typeof useAuth>['token'];
  fields: Record<string, unknown>;
  activeBackendId: string | undefined;
  yue2DatasetId: string;
  setMm3Composition: (value: Mm3CompositionState) => void;
  setYue2Selection: (value: Yue2CaptionSelection) => void;
}) {
  const { token, fields, activeBackendId, yue2DatasetId, setMm3Composition, setYue2Selection } =
    opts;
  const draft = useStudioDraftMirror(
    'create',
    token,
    fields,
    activeBackendId ? { backendId: activeBackendId } : {},
  );
  // A loaded draft goes through the same persisted keys the form reads, so
  // every field and caption choice updates as if typed. Nothing is generated.
  // Read from the store when the check runs (after the draft's fetch), not from this render.
  const refuseDraft = useMemo(
    () =>
      liveBackendRefusal(
        () => useBackendStore.getState().activeBackendId,
        (id) => useBackendStore.getState().backends.find((b) => b.id === id)?.displayName ?? id,
      ),
    [],
  );
  const applyDraft = useCallback(
    (body: { fields: Record<string, unknown> }) => {
      if (!Object.hasOwn(body.fields, 'hs-mm3Composition')) setMm3Composition(null);
      applyCreateDraft(body, writePersistedState);
      const selection = yue2DatasetId
        ? body.fields[`hs-yue2CaptionSource:ds:${yue2DatasetId}`]
        : undefined;
      if (selection && typeof selection === 'object')
        setYue2Selection(selection as Yue2CaptionSelection);
    },
    [yue2DatasetId, setMm3Composition, setYue2Selection],
  );
  return { draft, refuseDraft, applyDraft };
}
