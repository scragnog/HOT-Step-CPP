// Module "Sampler". Concept: src/js/25-module-sampler.js (and its css).

import type { ModuleDef } from '../types.ts';
import { samplerParams } from '../moduleData/samplerParams.ts';
import { samplerFace } from '../moduleData/samplerFace.ts';

export const sampler = {
  kind: 'module',
  id: 'sampler',
  starter: { at: 2 },
  name: 'Sampler',
  desc: 'Steps and guidance on a scope, plus solver, schedule and guidance plugins.',
  at: 80,
  category: 'Engine',
  engines: ['ace', 'minimax-m3', 'yue2', 'sa3', 'heartmula'],
  owner: 'engine',
  stored: 'settings',
  size: { w: 2, quickW: 2, grow: true, fold: true, stretch: 144 },
  tierSummary: [
    'Steps and guidance on a scope',
    '+ shift, retake, solver, schedule, guidance',
    '+ CFG interval, plugin toggle',
  ],
  params: samplerParams,
  face: samplerFace,
  thumb: { file: 'sampler' },
} satisfies ModuleDef;
