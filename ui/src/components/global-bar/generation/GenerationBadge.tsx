// GenerationBadge.tsx — the collapsed summary of the generation section.
//
// Reads the seven fields it prints and nothing else, so it lives beside the
// section it summarises rather than in it (items 6 and 72).
import React, { useMemo } from 'react';
import { usePluginRegistry } from '@/hooks/usePluginRegistry';
import { useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { formatDecimal } from '@/utils/format/format';
import { formatScheduler } from '@/utils/format/modelLabels';

const GEN_BADGE_KEYS = [
  'inferMethod',
  'guidanceMode',
  'scheduler',
  'shift',
  'randomSeed',
  'inferenceSteps',
  'guidanceScale',
] as const;

export const GenerationBadge: React.FC = () => {
  const gp = useGlobalParamsSlice(GEN_BADGE_KEYS);
  const { registry } = usePluginRegistry();

  const solver = useMemo(() => {
    const s = registry.solvers.find((p) => p.name === gp.inferMethod);
    return s?.display || gp.inferMethod;
  }, [registry.solvers, gp.inferMethod]);

  const guidance = useMemo(() => {
    const g = registry.guidance.find((p) => p.name === gp.guidanceMode);
    return g?.display || gp.guidanceMode;
  }, [registry.guidance, gp.guidanceMode]);

  const schedule = formatScheduler(gp.scheduler);
  const shiftLabel = gp.shift === -1 ? 'Auto' : gp.shift.toFixed(1);
  const seedLabel = gp.randomSeed ? 'Rnd' : 'Fix';

  return (
    <span className="text-[10px] text-zinc-500 font-mono truncate">
      {gp.inferenceSteps}s · {solver} · {schedule} · {guidance} {formatDecimal(gp.guidanceScale, 1)}{' '}
      · σ{shiftLabel} · Seed {seedLabel}
    </span>
  );
};
