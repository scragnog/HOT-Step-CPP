// useRefineForm.ts — the Refine panel's listening ladder form
//
// Everything the user tunes before starting a refinement rung lives here: the
// ladder ceiling, the rung step, the per-rung budget, how many takes to
// render, the planner/decoder learning-rate scales, and the decoder
// follow-up options. RefinePanel keeps the run selection, the queries and the
// mutations.
//
// The hook returns the plain state names, so the panel destructures them and
// its JSX keeps reading `ceiling`, `setCeiling` and friends unchanged.
//

import { useState } from 'react';

export function useRefineForm() {
  const [source, setSource] = useState('');
  const [ceiling, setCeiling] = useState(2.0);
  const [rung, setRung] = useState(0.1);
  const [seconds, setSeconds] = useState(300);
  const [takes, setTakes] = useState(2);
  const [autoPreview, setAutoPreview] = useState(true);
  const [parallel, setParallel] = useState(true);
  // Draft previews: decoder at 12 ODE steps, velocity cache OFF (Rob's
  // tests 2026-09-23: a raised cache ratio blunts artist likeness). The
  // planner stage, which is what a preview judges, is untouched.
  const [draft, setDraft] = useState(true);
  const [lrScale, setLrScale] = useState(0.1);
  const [narLrScale, setNarLrScale] = useState(0.2);
  // Further training for the decoder from the picked rung (planner frozen):
  // to a reconstruction target, a step budget, or the knee, whichever first.
  const [narFurther, setNarFurther] = useState(true);
  const [narTarget, setNarTarget] = useState<number | ''>(0.25);
  const [narBudget, setNarBudget] = useState(250);
  const [narKeepDelta, setNarKeepDelta] = useState(0.003);
  // The plateau stop: a line fitted through the last 10 checkpoints gaining
  // under 0.5%. Off: budget or recon target only.
  const [narKnee, setNarKnee] = useState(true);
  // The promoted rung belongs to one submit lifecycle, so it moves with the
  // form. The command error stays in the panel: it is the panel's own
  // effect that clears it, and a hook-returned setter would have to be
  // listed in that effect's deps.
  const [picked, setPicked] = useState('');

  return {
    source,
    setSource,
    ceiling,
    setCeiling,
    rung,
    setRung,
    seconds,
    setSeconds,
    takes,
    setTakes,
    autoPreview,
    setAutoPreview,
    parallel,
    setParallel,
    draft,
    setDraft,
    lrScale,
    setLrScale,
    narLrScale,
    setNarLrScale,
    narFurther,
    setNarFurther,
    narTarget,
    setNarTarget,
    narBudget,
    setNarBudget,
    narKeepDelta,
    setNarKeepDelta,
    narKnee,
    setNarKnee,
    picked,
    setPicked,
  };
}
