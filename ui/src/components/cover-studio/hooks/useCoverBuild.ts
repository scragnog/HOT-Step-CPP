// useCoverBuild.ts — Cover Studio's build seam: whether the Build page is
// showing, the build session the studio is following, and the lyrics draft the
// build writes before its first session.
//
// Every field is one `useCoverState` call, so a new build field is one line and
// no new effect. The draft is tied to the source it was written for: a source
// change orphans it rather than showing it against another song.

import { useEffect } from 'react';
import { useCoverState } from './useCoverState';
import { onBuildSaved } from '../build/yue2BuildModel';

export function useCoverBuild() {
  // Build by section: compose a few sections at a time and keep the best take.
  // The Build page (true) or the Prepare page (false).
  const [buildMode, setBuildMode] = useCoverState<boolean>('buildMode', false);
  const [buildSessionId, setBuildSessionId] = useCoverState<string>('buildSessionId', '');
  // A saved build ends the session it was rendering from; any other outcome
  // keeps it, so the page can retry from where it stopped.
  useEffect(
    () => onBuildSaved((id) => setBuildSessionId((cur) => (cur === id ? '' : cur))),
    [setBuildSessionId],
  );
  // The build's own lyrics before its first session, tied to the source they
  // were written for. Prepare's lyrics and the dataset are never changed by it.
  const [buildLyricsDraft, setBuildLyricsDraft] = useCoverState<{
    source: string;
    text: string;
  } | null>('buildLyricsDraft', null);

  return {
    buildMode,
    setBuildMode,
    buildSessionId,
    setBuildSessionId,
    buildLyricsDraft,
    setBuildLyricsDraft,
  };
}
