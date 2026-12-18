// Read-out parts split from partsCatalog.ts to keep files under the line budget.

import type { PartSpec } from './partsSpecs.ts';

export const PARTS_READOUTS = {
  dice: {
    kind: 'readout', reads: ['number'], css: ['25-module-replan.css'],
    doc: 'A row of numbered dice, one per allowed attempt (the first of `reads`), filled as attempts are used.',
    opts: { offWhen: { type: 'param', doc: 'A switch that, while off, draws the dice off.' } },
  },
  meter: {
    kind: 'readout', reads: true, css: ['27-pedals.css'],
    doc: 'A printed meter with a needle: the first of `reads` on its scale, or a level the engine reports when it reads nothing (the Mastering pedal\'s VU meter).',
    opts: {
      min: { type: 'number', doc: 'The scale\'s left end, for a meter that reads no number: one that reads a number is on that number\'s range.' },
      max: { type: 'number', doc: 'Its right end, likewise.' },
      red: { type: 'number', doc: 'Where the scale turns red.' },
    },
  },
  beatPulse: {
    kind: 'readout', reads: ['number'], css: ['25-module-tempo.css'],
    doc: 'Lamps that pulse on the beat at the BPM it reads, one per beat of the bar (the time signature it reads next; four without one).',
  },
  flowWindows: {
    kind: 'readout', reads: ['number'], css: ['25-module-flow.css'],
    doc: 'MiniMax-Music3\'s flow windows drawn at the hop it reads, and the count of windows a 3:00 song needs.',
  },
  speedGauge: {
    kind: 'readout', reads: ['number', 'number', 'number'], css: ['25-module-perf.css'],
    doc: 'An LCD that estimates how much faster the trades it reads make a run.',
  },
  adhereCurve: {
    kind: 'readout', reads: ['number', 'number', 'choice', 'number', 'number', 'number', 'number', 'number', 'number'], css: ['25-module-adhere.css'],
    doc: 'Plan strength across the run, from noise to clean, with the Plan CFG band and the CADS ramp, from the values it reads.',
  },
  planText: {
    kind: 'readout', reads: true, css: ['25-module-planner.css'],
    doc: 'The plan the planner will start from, as terminal text: caption, tempo, key, form, and whose each value is.',
    opts: { look: { type: ['plan', 'prose', 'compose', 'tags'], doc: 'plan: caption, tempo, key and form, reading the caption, the lyrics, the BPM, the key, the planner switch and its chain of thought; prose: tempo and key come from the caption (the caption, the lyrics); compose: the score the chain of thought writes (the caption, the lyrics, its mode); tags: the tags, the sections of the lyrics and the length (the caption, the lyrics, the length).' } },
  },
} as const satisfies Record<string, PartSpec>;
