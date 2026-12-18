import type { ModuleDef } from '../types.ts';

export const samplerFace: ModuleDef['face'] = [
    {
      part: 'choiceRow',
      param: 'samp.steps',
      label: 'Quality',
      between: '{v} steps',
      when: { not: { state: 'customTimesteps', set: true } },
      per: [
        { engines: ['ace'], choices: [['Draft', 8], ['Standard', 12], ['High', 30]] },
        { engines: ['minimax-m3'], choices: [['Draft', 10], ['Standard', 20], ['High', 40]] },
        { engines: ['yue2'], choices: [['Draft', 16], ['Standard', 32], ['High', 64]] },
        { engines: ['sa3'], choices: [['Draft', 4], ['Standard', 8], ['High', 16]] },
        { engines: ['heartmula'], choices: [['Draft', 6], ['Standard', 10], ['High', 20]] },
      ],
      tiers: ['quick'],
    },
    {
      part: 'note',
      text: 'Custom timesteps from Latent & correction set the steps',
      when: { state: 'customTimesteps', set: true },
      actions: [{ do: 'tier', tier: 'lab', ring: ['lat.ts'], label: 'Show in Lab' }],
      tiers: ['quick'],
    },
    {
      part: 'choiceRow',
      param: 'samp.cfg',
      label: 'Follow the prompt',
      between: 'guidance {v}',
      engines: ['ace', 'minimax-m3', 'heartmula'],
      per: [
        { engines: ['ace'], choices: [['Loose', 5], ['Balanced', 9], ['Strict', 13]] },
        { engines: ['minimax-m3'], choices: [['Loose', 1.3], ['Balanced', 1.7], ['Strict', 2.5]] },
        /* HeartMuLa reads tags: the row says the box's word there (S-05) */
        { engines: ['heartmula'], label: 'Follow the tags', choices: [['Loose', 1], ['Balanced', 1.25], ['Strict', 2]] },
      ],
      tiers: ['quick'],
    },
    {
      part: 'note',
      text: 'YuE2 guides inside its composer. The Planner holds its CFG.',
      opts: { look: 'hint' },
      engines: ['yue2'],
      tiers: ['quick'],
    },
    {
      part: 'note',
      text: 'Stable Audio 3 follows the prompt on its own.',
      opts: { look: 'hint' },
      engines: ['sa3'],
      tiers: ['quick'],
    },
    /* the scope reads the steps, shift and schedule, the schedule shapes' values, the custom timesteps and the CFG
       cutoff it draws, the solver and Stable Audio 3's own sampler (whether sampling is native), and the CFG interval;
       at Lab it edits the interval with its two handles. Its read-out offers the way to what replaces or ends what it
       draws: Latent & correction's timesteps, Performance trades' cutoff */
    {
      part: 'samplerScope',
      reads: ['samp.steps', 'samp.shift', 'samp.sched', 'sch.alpha', 'sch.beta', 'sch.exp', 'sch.a', 'sch.b', 'sch.x', 'sch.split', 'lat.ts', 'perf.cfgcut', 'samp.solver', 'sa3.sampler', 'samp.cs', 'samp.ce'],
      actions: [
        { do: 'tier', tier: 'lab', ring: ['lat.ts'], label: 'Show in Lab' },
        { do: 'tier', tier: 'lab', ring: ['perf.cfgcut'], label: 'Show in Lab' },
      ],
      children: [
        {
          part: 'powerButton',
          param: 'samp.plugins',
          label: 'Lua plugins (experimental)',
          tip: 'Solvers, schedules and guidance modes from Lua plugins, in place of native sampling. They were tuned for ACE-Step.',
          opts: { look: 'scope' },
        },
      ],
      per: [
        {
          engines: ['ace'],
          tiers: ['lab'],
          params: ['samp.cs', 'samp.ce'],
          reads: ['samp.steps', 'samp.shift', 'samp.sched', 'sch.alpha', 'sch.beta', 'sch.exp', 'sch.a', 'sch.b', 'sch.x', 'sch.split', 'lat.ts', 'perf.cfgcut', 'samp.solver', 'sa3.sampler'],
          opts: { interval: true },
          actions: [
            { do: 'tier', tier: 'lab', ring: ['lat.ts'], label: 'Show' },
            { do: 'tier', tier: 'lab', ring: ['perf.cfgcut'], label: 'Show' },
          ],
        },
      ],
      tiers: ['studio', 'lab'],
    },
    {
      part: 'well',
      children: [
        {
          part: 'numberBox',
          param: 'samp.steps',
          opts: { seconds: true },
          dim: { when: { state: 'customTimesteps', set: true }, says: 'custom' },
        },
        { part: 'knob', param: 'samp.cfg' },
        {
          part: 'knob',
          param: 'samp.shift',
          /* HeartMuLa reads its flow shift only with one of the three picks set (heartmula/generate.ts samplerPlugins) */
          dim: { when: { all: [{ engine: ['heartmula'] }, { param: 'samp.plugins', is: true }, { param: 'samp.solver', is: '' }, { param: 'samp.sched', is: '' }, { param: 'samp.guide', is: '' }] }, says: 'Native picks · not used' },
        },
        { part: 'knob', param: 'samp.retake', label: 'Retake', engines: ['ace'] },
        { part: 'pick', param: 'samp.solver', opts: { variant: 'plugin', title: 'Solvers' }, engines: ['yue2'] },
        { part: 'pick', param: 'samp.sched', opts: { variant: 'plugin', title: 'Schedules' }, engines: ['yue2'] },
        { part: 'pick', param: 'sa3.sampler', opts: { variant: 'plugin', title: 'Samplers' } },
      ],
      tiers: ['studio', 'lab'],
    },
    {
      part: 'row',
      engines: ['ace', 'minimax-m3', 'sa3', 'heartmula'],
      children: [
        { part: 'pick', param: 'samp.solver', opts: { variant: 'plugin', title: 'Solvers' } },
        {
          part: 'pick',
          param: 'samp.sched',
          opts: { variant: 'plugin', title: 'Schedules' },
          dim: {
            when: { state: 'customTimesteps', set: true },
            says: 'Custom timesteps from Latent & correction replace the schedule',
          },
        },
        { part: 'pick', param: 'samp.guide', opts: { variant: 'plugin', title: 'Guidance modes' } },
      ],
      tiers: ['studio', 'lab'],
    },
    {
      part: 'group',
      opts: { title: 'Beta (Custom)', look: 'strip' },
      engines: ['ace'],
      when: { param: 'samp.sched', is: 'beta' },
      children: [
        { part: 'knob', param: 'sch.alpha', label: 'α' },
        { part: 'knob', param: 'sch.beta', label: 'β' },
        { part: 'note', text: 'Step spacing follows Beta(α, β).' },
      ],
      tiers: ['studio', 'lab'],
    },
    {
      part: 'group',
      opts: { title: 'Power', look: 'strip' },
      engines: ['ace'],
      when: { param: 'samp.sched', is: 'power' },
      children: [
        { part: 'knob', param: 'sch.exp' },
        { part: 'note', text: 'Above 1 front-loads the steps; below 1 back-loads them.' },
      ],
      tiers: ['studio', 'lab'],
    },
    {
      part: 'group',
      opts: { title: 'Composite', look: 'strip' },
      engines: ['ace'],
      when: { param: 'samp.sched', is: 'composite' },
      children: [
        { part: 'labelled', label: 'A', children: [{ part: 'pick', param: 'sch.a', opts: { variant: 'lcd' } }] },
        { part: 'labelled', label: 'B', children: [{ part: 'pick', param: 'sch.b', opts: { variant: 'lcd' } }] },
        { part: 'knob', param: 'sch.x' },
        { part: 'knob', param: 'sch.split' },
        {
          part: 'note',
          text: 'A runs from full noise down to Crossover, over the first Split of the steps. B finishes.',
        },
      ],
      tiers: ['studio', 'lab'],
    },
    {
      part: 'group',
      opts: { title: 'Wasserstein Flow controls', look: 'plugin' },
      engines: ['yue2'],
      when: { param: 'samp.solver', is: 'wasserstein' },
      actions: [{ do: 'reset', label: 'Reset' }],
      children: [
        { part: 'labelled', children: [{ part: 'token', param: 'yn.wassersteinflow.0' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.wassersteinflow.1' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.wassersteinflow.2' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.wassersteinflow.3' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.wassersteinflow.4' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.wassersteinflow.5' }] },
        { part: 'pill', param: 'yn.wassersteinflow.6' },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.wassersteinflow.7' }] },
      ],
      tiers: ['lab'],
    },
    {
      part: 'group',
      opts: { title: 'Latent Channel EQ controls', look: 'plugin' },
      engines: ['yue2'],
      when: { param: 'samp.solver', is: 'latent_eq' },
      actions: [{ do: 'reset', label: 'Reset' }],
      children: [
        { part: 'labelled', children: [{ part: 'token', param: 'yn.latentchanneleq.0' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.latentchanneleq.1' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.latentchanneleq.2' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.latentchanneleq.3' }] },
        { part: 'textField', param: 'yn.latentchanneleq.4', opts: { look: 'lcd' } },
        { part: 'textField', param: 'yn.latentchanneleq.5', opts: { look: 'lcd' } },
      ],
      tiers: ['lab'],
    },
    {
      part: 'group',
      opts: { title: 'Timestep Lie controls', look: 'plugin' },
      engines: ['yue2'],
      when: { param: 'samp.solver', is: 'tlie' },
      actions: [{ do: 'reset', label: 'Reset' }],
      children: [
        { part: 'labelled', children: [{ part: 'token', param: 'yn.timesteplie.0' }] },
        { part: 'labelled', children: [{ part: 'pick', param: 'yn.timesteplie.1', opts: { variant: 'lcd' } }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.timesteplie.2' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.timesteplie.3' }] },
        { part: 'textField', param: 'yn.timesteplie.4', opts: { look: 'lcd' } },
      ],
      tiers: ['lab'],
    },
    {
      /* an experimental plugin with no controls of its own says so where its controls would be (RD-06) */
      part: 'note',
      text: 'This solver has no controls of its own; it runs on its plugin defaults unless a profile sets them.',
      opts: { look: 'plugin', head: 'Ancestral Euler' },
      engines: ['yue2'],
      when: { param: 'samp.solver', is: 'ancestral' },
      tiers: ['lab'],
    },
    {
      part: 'group',
      opts: { title: 'Plan Overdrive controls', look: 'plugin' },
      engines: ['yue2'],
      when: { param: 'samp.sched', is: 'plan_overdrive' },
      actions: [{ do: 'reset', label: 'Reset' }],
      children: [
        { part: 'labelled', children: [{ part: 'token', param: 'yn.planoverdrive.0' }] },
        { part: 'labelled', children: [{ part: 'pick', param: 'yn.planoverdrive.1', opts: { variant: 'lcd' } }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.planoverdrive.2' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.planoverdrive.3' }] },
      ],
      tiers: ['lab'],
    },
    {
      part: 'group',
      opts: { title: 'HT V3 controls', look: 'plugin' },
      engines: ['yue2'],
      when: { param: 'samp.sched', is: 'ht_v3' },
      actions: [{ do: 'reset', label: 'Reset' }],
      children: [
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.0' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.1' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.2' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.3' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.4' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.5' }] },
        { part: 'pill', param: 'yn.htv3.6' },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.7' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.8' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.9' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.10' }] },
        { part: 'labelled', children: [{ part: 'token', param: 'yn.htv3.11' }] },
      ],
      tiers: ['lab'],
    },
    {
      /* an experimental plugin with no controls of its own says so where its controls would be (RD-06) */
      part: 'note',
      text: 'This scheduler has no controls of its own; it runs on its plugin defaults unless a profile sets them.',
      opts: { look: 'plugin', head: 'Plan-Aware' },
      engines: ['yue2'],
      when: { param: 'samp.sched', is: 'plan_aware' },
      tiers: ['lab'],
    },
    {
      /* an experimental plugin with no controls of its own says so where its controls would be (RD-06) */
      part: 'note',
      text: 'This scheduler has no controls of its own; it runs on its plugin defaults unless a profile sets them.',
      opts: { look: 'plugin', head: 'Plan-Loose' },
      engines: ['yue2'],
      when: { param: 'samp.sched', is: 'plan_loose' },
      tiers: ['lab'],
    },
    {
      part: 'labelled',
      label: 'Retake seed',
      opts: { look: 'strip' },
      /* the strip waits with its field for a retake (25-module-sampler.js) */
      when: { param: 'samp.retake', above: 0 },
      engines: ['ace'],
      children: [
        { part: 'textField', param: 'samp.rseed', opts: { look: 'lcd', size: 14 } },
        { part: 'note', text: '-1 = new each run' },
      ],
      tiers: ['lab'],
    },
    {
      part: 'foot',
      engines: ['sa3'],
      children: [
        {
          part: 'pill',
          param: 'sa3.lufs',
          tip: 'Off by default. The Final normalizer pedal does the same on any engine.',
        },
        { part: 'labelled', label: 'Target', children: [{ part: 'token', param: 'sa3.lufst' }] },
      ],
      tiers: ['studio', 'lab'],
    },
];
