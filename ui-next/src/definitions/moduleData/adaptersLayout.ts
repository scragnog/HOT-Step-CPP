import type { ModuleDef } from '../types.ts';

export const adaptersState: NonNullable<ModuleDef['state']> = [
  {
    key: 'slots',
    role: 'adapters',
    kind: 'slots',
    noun: 'the adapters',
    /* a second adapter loaded while Stack is Single stacks them; removing one moves the later strengths up and
       renumbers the lyric directives (concept 25-module-adapters.js) */
    steps: {
      load: { says: 'Load {file}', changes: ['ad.adv'] },
      remove: { says: 'Remove {file}', changes: ['s0', 's1', 's2', 'lyrics.text'] },
      /* a phase handle moved, and a section's mask set, named for the adapter they belong to (L-01, L-09) */
      phase: 'Phase of {file} {from} → {to}',
      mask: { says: '{section}: {file} {from} → {to}', changes: ['lyrics.text'] },
      masks: { says: 'Section masks of {file}', changes: ['lyrics.text'] },
    },
    owner: 'engine',
    stored: 'settings',
    wire: [
      {
        engines: ['ace'],
        wire: [
          { to: 'param:adapter', via: 'firstPath', note: 'Simple mode\'s single adapter.' },
          {
            to: 'param:adapterStack',
            via: 'stackPaths',
            note: 'Advanced mode\'s stack; each entry\'s strength is its slot\'s parameter.',
          },
        ],
      },
      {
        engines: ['minimax-m3'],
        wire: {
          to: 'ext:mm3LmAdapter',
          via: 'firstPath',
          note: 'Read by backends/minimax/generate.ts; not declared as an extension.',
        },
      },
      {
        engines: ['yue2'],
        wire: [
          { to: 'model:yue2.ar', note: 'AR and NAR slots, engine state (POST /api/backends/models).' },
          { to: 'intent:captionSource', via: 'yue2CaptionSource' },
        ],
      },
      {
        engines: ['heartmula'],
        wire: [
          { to: 'model:heartmula.lmAdapter' },
          {
            to: 'body:heartmulaAdapter',
            via: 'firstPath',
            note: 'Sent with the request so a queued job keeps its adapter.',
          },
        ],
      },
    ],
  },
];

export const adaptersStrip: NonNullable<ModuleDef['strip']> = [
  {
    when: { not: { state: 'adapters', atLeast: 1 } },
    tiers: ['quick'],
    says: 'No adapter loaded{say:adaptersAway}',
    actions: [{ do: 'bespoke', name: 'loadAdapter', label: '+ Load adapter' }],
  },
  {
    when: { all: [{ not: { state: 'adapters', atLeast: 1 } }, { engine: ['ace'] }] },
    tiers: ['studio'],
    says: 'No adapter loaded{say:adaptersAway}',
    actions: [{ do: 'bespoke', name: 'loadAdapter', label: '+ Load adapter' }],
  },
  {
    when: { all: [{ not: { state: 'adapters', atLeast: 1 } }, { engine: ['ace'] }, { param: 'ad.planner', is: '' }] },
    tiers: ['lab'],
    says: 'No DiT adapter loaded{say:adaptersAway}',
    actions: [
      { do: 'bespoke', name: 'loadAdapter', label: '+ DiT adapter' },
      { do: 'bespoke', name: 'loadPlannerAdapter', label: '+ Planner adapter' },
    ],
  },
  {
    when: { all: [{ not: { state: 'adapters', atLeast: 1 } }, { engine: ['minimax-m3'] }] },
    says: 'No Planner LM adapter loaded{say:adaptersAway}',
    actions: [{ do: 'bespoke', name: 'loadAdapter', label: '+ Planner LM adapter' }],
  },
  {
    when: { all: [{ not: { state: 'adapters', atLeast: 1 } }, { engine: ['yue2'] }] },
    says: 'No AR · composer adapter loaded{say:adaptersAway}',
    actions: [{ do: 'bespoke', name: 'loadAdapter', label: '+ AR · composer adapter' }],
  },
  {
    when: { all: [{ not: { state: 'adapters', atLeast: 1 } }, { engine: ['heartmula'] }] },
    says: 'No Global LM adapter loaded{say:adaptersAway}',
    actions: [{ do: 'bespoke', name: 'loadAdapter', label: '+ Global LM adapter' }],
  },
];
