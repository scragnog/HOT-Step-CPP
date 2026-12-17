// GenerationDropdown.tsx — DiT generation settings for the global param bar
//
// Adapted from the DiT section of create/GenerationSettings.tsx; it reads the
// global params store rather than props.
//
// The panel was one 1,428-line component: every control stated its own label,
// help text, bounds and reset value beside the store field it used. Each block is
// now a section under `generation/`, and every numeric knob is a descriptor row
// (`params/GEN_PARAMS`) rendered by `ParamSlider`, which resolves the field's
// getter and generated setter from the key alone. This file is the order those
// sections are shown in.
//

import React from 'react';
import { SeedControl } from './SeedControl';
import { ParamSlider } from './params/ParamSlider';
import { GEN_PARAMS } from './params/descriptors';
import { inputClasses } from './fieldStyles';
import { PerfSection } from './generation/PerfSection';
import { ShiftControl } from './generation/ShiftControl';
import { SamplerSection } from './generation/SamplerSection';
import { GuidanceSection } from './generation/GuidanceSection';
import { TimbreSection } from './generation/TimbreSection';
import { DcwSection } from './generation/DcwSection';
import { AutoTrimSection } from './generation/AutoTrimSection';
import { LatentSection } from './generation/LatentSection';
import { DenoiserSection } from './generation/DenoiserSection';
import { LssSection } from './generation/LssSection';

export const GenerationDropdown: React.FC = () => (
  <div className="space-y-3">
    <ParamSlider descriptor={GEN_PARAMS.inferenceSteps} />
    <ParamSlider descriptor={GEN_PARAMS.guidanceScale} />

    <PerfSection />

    <ShiftControl />

    {/* Attention Reach (DiT sliding-window override) — UI REMOVED, PARKED.
        The engine parameter still exists and still defaults to the model's own
        128; it is simply not exposed. Widening it broke every generation that
        used a heavily-converged LM planner adapter, and the cause was never
        identified. Investigation, rig and full results:
        docs/plans/attention-drift/. To resume, restore this control — the
        store field, context type and translateParams mapping are all intact. */}

    <SamplerSection />
    <GuidanceSection />
    <TimbreSection />
    <DcwSection />
    <AutoTrimSection />
    <LatentSection />
    <DenoiserSection />
    <LssSection />

    {/* Seed — shared with the generic backend cluster (SeedControl.tsx) so the
        two can never drift apart. */}
    <SeedControl inputClasses={inputClasses} />

    <ParamSlider descriptor={GEN_PARAMS.batchSize} />
  </div>
);
