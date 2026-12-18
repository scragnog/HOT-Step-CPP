// SlotPanel.tsx — one YuE2 half: its picker, its information card and its dials,
// with the draft state that keeps a drag from committing on every frame.
//
// The server is the source of truth for what is committed. Whenever it reports
// something different — another tab, a reconcile after an engine restart, this
// panel's own successful commit — the draft is replaced rather than merged: a
// half-dragged slider is not a change anyone asked to keep.
import React, { useEffect, useRef, useState } from 'react';
import { useLatest } from '@/hooks/useLatest';
import type { BackendModelCatalogue } from '@/stores/backendStore';
import { DEFAULT_STRENGTH, sameDials, UNITY, type Dials, type SlotKind } from './model';
import { SlotInfo } from './SlotInfo';
import { SlotDials } from './SlotDials';

export interface SlotPanelProps {
  kind: SlotKind;
  title: string;
  blurb: string;
  paths: string[];
  meta: NonNullable<BackendModelCatalogue['lmAdapterMeta']>;
  selected: string;
  dials: Dials;
  inForce: boolean;
  loadedVariant: string;
  disabled: boolean;
  onCommit: (kind: SlotKind, path: string | null, dials: Dials) => Promise<void>;
  /** Save a typed trigger word for an adapter file that carries none. */
  onTrigger: (path: string, trigger: string) => Promise<void>;
}

export const SlotPanel: React.FC<SlotPanelProps> = ({
  kind,
  title,
  blurb,
  paths,
  meta,
  selected,
  dials,
  inForce,
  loadedVariant,
  disabled,
  onCommit,
  onTrigger,
}) => {
  const [draft, setDraftState] = useState<Dials>(dials);
  const [showDepth, setShowDepth] = useState(false);
  // The latest draft, readable in the same event that changed it: a reset
  // sets the value and commits in one handler, before React re-renders.
  const draftRef = useRef(draft);
  const setDraft = (next: Dials) => {
    draftRef.current = next;
    setDraftState(next);
  };
  const edit = (patch: Partial<Dials>) => setDraft({ ...draftRef.current, ...patch });
  // Called when a drag ends, a typed value is confirmed, or on reset.
  const requestCommit = () => {
    const d = draftRef.current;
    if (!disabled && !sameDials(d, dials)) void onCommit(kind, selected, d);
  };

  // The server is the source of truth for what is committed. Whenever it says
  // something different — another tab, a reconcile after an engine restart,
  // this panel's own successful commit — the draft is replaced rather than
  // merged: a half-dragged slider is not a change anyone asked to keep.
  const dialsRef = useLatest(dials);
  useEffect(() => {
    setDraft(dialsRef.current);
  }, [
    dials.attn,
    dials.early,
    dials.late,
    dials.mid,
    dials.mlp,
    dials.plan,
    dials.rebase,
    dials.scale,
    dialsRef,
  ]);

  const entry = selected ? meta[selected] : undefined;
  const home = typeof entry?.home === 'string' && entry.home !== loadedVariant;

  return (
    <div className="space-y-3">
      <SlotInfo
        kind={kind}
        label={title}
        blurb={blurb}
        paths={paths}
        meta={meta}
        selected={selected}
        inForce={inForce}
        loadedVariant={loadedVariant}
        disabled={disabled}
        onPick={(path) => void onCommit(kind, path || null, draftRef.current)}
        onTrigger={onTrigger}
      />
      {selected && (
        <SlotDials
          kind={kind}
          draft={draft}
          edit={edit}
          onCommit={requestCommit}
          onReset={() => {
            setDraft({ ...UNITY, scale: DEFAULT_STRENGTH[kind] });
            requestCommit();
          }}
          disabled={disabled}
          showRebase={home}
          showDepth={showDepth}
          onToggleDepth={() => setShowDepth((v) => !v)}
        />
      )}
    </div>
  );
};
