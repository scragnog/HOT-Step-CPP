// Module "Planner". Concept: src/js/25-module-planner.js (and its css).

import type { ModuleDef } from '../types.ts';
import { plannerParams } from '../moduleData/plannerParams.ts';

export const planner = {
  kind: 'module',
  id: 'planner',
  name: 'Planner',
  desc: 'The language model that plans the song before the audio.',
  at: 60,
  category: 'Engine',
  engines: ['ace', 'minimax-m3', 'yue2', 'heartmula'],
  owner: 'song',
  stored: 'settings',
  size: { w: 2, quickW: 2, stretch: 144 },
  per: [
    {
      engines: ['minimax-m3'],
      tierSummary: ['A creativity row', '+ plan terminal with Top-K and Top-P', '+ the planner\'s seed'],
    },
    {
      engines: ['yue2'],
      tierSummary: [
        'What it writes down first, and a creativity row',
        '+ plan terminal, composer CFG, score preview',
        '+ composer sampling, CFG plausibility and rescale',
      ],
    },
    {
      engines: ['heartmula'],
      desc: 'The language model that writes the song, token by token.',
      tierSummary: ['A creativity row', '+ sampling terminal with Top-K and CFG', 'Same as Studio'],
    },
  ],
  tierSummary: [
    'On/off and a creativity knob',
    '+ plan terminal, LM CFG, Top-P, CoT',
    '+ Top-K, Min-P, CFG plausibility and rescale, codes strength, LM seed',
  ],
  params: plannerParams,
  face: [
    { part: 'pill', param: 'lm.on', engines: ['ace'], tiers: ['quick'] },
    {
      part: 'choiceRow',
      param: 'lm.cotmode',
      label: 'Writes down first',
      choices: [['Full score', 'full'], ['Melody', 'melody'], ['Nothing', 'off']],
      engines: ['yue2'],
      tiers: ['quick'],
    },
    {
      part: 'note',
      text: 'HeartMuLa\'s 3B language model writes the song as it goes.',
      opts: { look: 'hint' },
      engines: ['heartmula'],
      tiers: ['quick'],
    },
    {
      part: 'note',
      text: 'Planned by the 8B model before any audio.',
      opts: { look: 'hint' },
      engines: ['minimax-m3'],
      tiers: ['quick'],
    },
    {
      part: 'choiceRow',
      param: 'lm.temp',
      label: 'How adventurous',
      opts: { look: 'mood' },
      choices: [['Steady', 0.4], ['Calm', 0.6], ['Even', 0.8], ['Bold', 1.05], ['Wild', 1.35]],
      between: 'temperature {v}',
      engines: ['ace', 'minimax-m3', 'yue2', 'heartmula'],
      dim: { when: { param: 'lm.on', is: false }, says: 'Not used while the planner is off' },
      per: [
        {
          engines: ['minimax-m3'],
          param: 'mm.temp',
          choices: [['Steady', 0.7], ['Calm', 0.85], ['Even', 1], ['Bold', 1.2], ['Wild', 1.4]],
        },
        {
          engines: ['yue2'],
          param: 'yp.temp',
          choices: [['Steady', 0.5], ['Calm', 0.6], ['Even', 0.7], ['Bold', 0.85], ['Wild', 1]],
        },
        {
          engines: ['heartmula'],
          param: 'hm.temp',
          choices: [['Steady', 0.7], ['Calm', 0.85], ['Even', 1], ['Bold', 1.2], ['Wild', 1.4]],
        },
      ],
      tiers: ['quick'],
    },
    {
      part: 'terminal',
      opts: { title: 'Drag a value sideways, or focus it and use the arrow keys' },
      dim: { when: { param: 'lm.on', is: false }, says: 'Not used while the planner is off' },
      children: [
        {
          part: 'termBar',
          children: [
            { part: 'powerButton', param: 'lm.on', label: 'planner', tip: 'Turn the planner on or off', opts: { look: 'term' }, engines: ['ace'] },
            { part: 'flag', param: 'lm.cot', label: '--cot', engines: ['ace'] },
            { part: 'termChips', param: 'lm.cotmode', engines: ['yue2'] },
            { part: 'flag', param: 'lm.preview', label: '--preview-score', engines: ['yue2'] },
            {
              part: 'button',
              engines: ['yue2'],
              actions: [{ do: 'bespoke', name: 'scorePreview', label: '▶ score preview' }],
            },
            { part: 'note', text: '3B global LM · writes the song as it goes', engines: ['heartmula'] },
            /* what Plans & endings set: a replay, the plan cache, or none (E-15); off the desk it reads as its defaults */
            {
              part: 'note',
              text: '8B planner · plan cache {value:mm.reuse}',
              engines: ['minimax-m3'],
              per: [
                { when: { param: 'mm.hidpath', not: '' }, text: '8B planner · replaying {value:mm.hidpath}' },
                { when: { param: 'mm.plank', not: '' }, text: '8B planner · replaying {value:mm.plank}' },
              ],
            },
          ],
        },
        /* the plan the planner starts from: what it reads, and how it is laid out, per engine */
        {
          part: 'planText',
          opts: { look: 'plan' },
          reads: ['prompt.text', 'lyrics.text', 'tempo.bpm', 'tempo.key', 'lm.on', 'lm.cot'],
          per: [
            { engines: ['minimax-m3'], opts: { look: 'prose' }, reads: ['prompt.text', 'lyrics.text'] },
            { engines: ['yue2'], opts: { look: 'compose' }, reads: ['prompt.text', 'lyrics.text', 'lm.cotmode'] },
            { engines: ['heartmula'], opts: { look: 'tags' }, reads: ['prompt.text', 'lyrics.text', 'tempo.dur'] },
          ],
        },
        {
          part: 'termLine',
          opts: { command: 'sample' },
          engines: ['ace'],
          children: [
            { part: 'token', param: 'lm.temp', label: '--temp' },
            { part: 'token', param: 'lm.cfg', label: '--cfg' },
            { part: 'token', param: 'lm.topp', label: '--top-p' },
          ],
        },
        {
          part: 'termLine',
          opts: { command: 'sample' },
          engines: ['minimax-m3'],
          children: [
            { part: 'token', param: 'mm.temp', label: '--temp' },
            { part: 'token', param: 'mm.topk', label: '--top-k' },
            { part: 'token', param: 'mm.topp', label: '--top-p' },
          ],
        },
        {
          part: 'termLine',
          opts: { command: 'plan' },
          engines: ['yue2'],
          children: [
            { part: 'token', param: 'yp.temp', label: '--temp' },
            { part: 'token', param: 'yp.topp', label: '--top-p' },
            { part: 'token', param: 'yp.topk', label: '--top-k' },
          ],
        },
        {
          part: 'termLine',
          opts: { command: 'sample' },
          engines: ['heartmula'],
          children: [
            { part: 'token', param: 'hm.temp', label: '--temp' },
            { part: 'token', param: 'hm.topk', label: '--top-k' },
            { part: 'token', param: 'hm.cfg', label: '--cfg' },
          ],
        },
        /* the composer's line: its CFG, and at Lab its sampling after it on the same line */
        {
          part: 'termLine',
          opts: { command: 'composer' },
          engines: ['yue2'],
          children: [
            { part: 'token', param: 'yue.cfg', label: '--cfg' },
            { part: 'token', param: 'yc.temp', label: '--temp', tiers: ['lab'] },
            { part: 'token', param: 'yc.topp', label: '--top-p', tiers: ['lab'] },
            { part: 'token', param: 'yc.topk', label: '--top-k', tiers: ['lab'] },
            { part: 'token', param: 'yc.minp', label: '--min-p', tiers: ['lab'] },
          ],
        },
        {
          part: 'termLine',
          opts: { command: 'set' },
          engines: ['ace'],
          children: [
            { part: 'token', param: 'lm.topk', label: '--top-k' },
            { part: 'token', param: 'lm.minp', label: '--min-p' },
            { part: 'token', param: 'lm.plaus', label: '--cfg-plausibility' },
            { part: 'token', param: 'lm.resc', label: '--cfg-rescale' },
            { part: 'token', param: 'lm.codes', label: '--codes-strength', when: { param: 'lm.codesmode', is: 'ratio' } },
            { part: 'token', param: 'lm.codesteps', label: '--codes-steps', when: { param: 'lm.codesmode', is: 'steps' } },
          ],
          tiers: ['lab'],
        },
        {
          part: 'termLine',
          opts: { command: 'set' },
          engines: ['yue2'],
          children: [
            { part: 'token', param: 'lm.plaus', label: '--cfg-plausibility' },
            { part: 'token', param: 'lm.resc', label: '--cfg-rescale' },
          ],
          tiers: ['lab'],
        },
        {
          part: 'termLine',
          engines: ['ace'],
          children: [{ part: 'termChips', param: 'lm.codesmode', label: '--codes-by' }],
          tiers: ['lab'],
        },
        {
          part: 'termLine',
          engines: ['ace', 'yue2'],
          children: [
            { part: 'flag', param: 'lm.logp', label: 'cfg in log-probs' },
            { part: 'flag', param: 'lm.seedlock', label: 'lm seed follows', engines: ['ace'] },
          ],
          tiers: ['lab'],
        },
        {
          part: 'termLine',
          engines: ['ace'],
          children: [{ part: 'textArea', param: 'lm.neg', label: '--neg', opts: { look: 'term' } }],
          tiers: ['lab'],
        },
        {
          part: 'termLine',
          engines: ['minimax-m3'],
          children: [{ part: 'textField', param: 'mm.seed', label: '--seed', opts: { look: 'term', size: 10, placeholder: 'follows' } }],
          tiers: ['lab'],
        },
      ],
      tiers: ['studio', 'lab'],
    },
    {
      part: 'xyPad',
      params: ['lm.temp', 'lm.topp'],
      opts: {
        look: 'term',
        xl: 'temperature',
        yl: 'top-p',
        corners: ['calm & wide', 'wild', 'predictable', 'hot but narrow'],
      },
      engines: ['ace', 'minimax-m3', 'yue2', 'heartmula'],
      dim: { when: { param: 'lm.on', is: false }, says: 'Not used while the planner is off' },
      per: [
        {
          engines: ['minimax-m3'],
          params: ['mm.temp', 'mm.topp'],
          opts: {
            look: 'term',
            xl: 'temperature',
            yl: 'top-p',
            corners: ['calm & wide', 'wild', 'predictable', 'hot but narrow'],
            yOff: 'top-p off',
          },
        },
        {
          engines: ['yue2'],
          params: ['yp.temp', 'yp.topp'],
          opts: {
            look: 'term',
            xl: 'plan temperature',
            yl: 'plan top-p',
            corners: ['calm & wide', 'wild', 'predictable', 'hot but narrow'],
          },
        },
        {
          engines: ['heartmula'],
          params: ['hm.temp', 'hm.cfg'],
          opts: {
            look: 'term',
            xl: 'temperature',
            yl: 'cfg',
            corners: ['strict & calm', 'strict & wild', 'loose & calm', 'loose & wild'],
          },
        },
      ],
      tiers: ['studio', 'lab'],
    },
  ],
  thumb: { file: 'planner' },
} satisfies ModuleDef;
