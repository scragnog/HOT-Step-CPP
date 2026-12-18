export const SOLVER_EXTRA_PARAMS: Record<
  string,
  Array<{
    key: string;
    label: string;
    min: number;
    max: number;
    step: number;
    default: number;
    fmt: (v: number) => string;
    color: string;
    title?: string;
    meta?: string;
  }>
> = {
  storm: [
    {
      key: 'stiffness_threshold',
      label: 'Detail Sens',
      min: 0.05,
      max: 0.5,
      step: 0.01,
      default: 0.15,
      fmt: (v) => v.toFixed(2),
      color: 'text-pink-600 dark:text-pink-400',
      title: 'Stiffness threshold — lower = more detail on transients',
    },
    {
      key: 'look_back_lambda',
      label: 'Coherence',
      min: 0,
      max: 1,
      step: 0.01,
      default: 0.15,
      fmt: (v) => v.toFixed(2),
      color: 'text-violet-600 dark:text-violet-400',
      title: 'Look-back smoothing — 0=off, higher=smoother output',
    },
    {
      key: 'look_back_snr_power',
      label: 'Early Focus',
      min: 0.5,
      max: 3,
      step: 0.1,
      default: 1.5,
      fmt: (v) => v.toFixed(1),
      color: 'text-cyan-700 dark:text-cyan-400',
      title: 'Concentrates smoothing on early structure steps',
    },
    {
      key: 'cache_depth',
      label: 'Cache Depth',
      min: 2,
      max: 10,
      step: 1,
      default: 5,
      fmt: (v) => String(Math.round(v)),
      color: 'text-blue-600 dark:text-blue-400',
      title: 'Steps of solver history — more=smoother blending',
    },
  ],
  pingpong: [
    {
      key: 'look_back_lambda',
      label: 'Coherence',
      min: 0,
      max: 1,
      step: 0.01,
      default: 0.15,
      fmt: (v) => v.toFixed(2),
      color: 'text-violet-600 dark:text-violet-400',
      title:
        'Blends each step with recent steps to smooth the trajectory and reduce harmonic hum, fading out at low sigma. 0 turns it off; the plugin’s own tuned values run around 0.55 for shorter runs (~25 steps) and 0.35 for longer ones (~35 steps).',
      meta: 'default 0.15 · range 0–1',
    },
    {
      key: 'look_back_snr_power',
      label: 'SNR Power',
      min: 0.5,
      max: 3,
      step: 0.1,
      default: 1.5,
      fmt: (v) => v.toFixed(1),
      color: 'text-cyan-700 dark:text-cyan-400',
      title:
        'Falloff exponent for how fast that look-back smoothing fades as sigma drops. Higher values fade it out sooner, concentrating the smoothing on the early, high-sigma steps.',
      meta: 'default 1.5 · range 0.5–3',
    },
  ],
  hap: [
    {
      key: 'kinetic_energy',
      label: 'Kinetic E',
      min: 0,
      max: 5,
      step: 0.05,
      default: 1.0,
      fmt: (v) => v.toFixed(2),
      color: 'text-cyan-700 dark:text-cyan-400',
      title:
        'Sent to the hap solver as kinetic_energy when that solver is selected. No hap solver plugin ships in this build, so it currently has no effect.',
      meta: 'default 1.0 · range 0–5',
    },
    {
      key: 'damping_friction',
      label: 'Friction',
      min: 0,
      max: 8,
      step: 0.1,
      default: 0.5,
      fmt: (v) => v.toFixed(1),
      color: 'text-blue-600 dark:text-blue-400',
      title:
        'Sent to the hap solver as damping_friction when that solver is selected. No hap solver plugin ships in this build, so it currently has no effect.',
      meta: 'default 0.5 · range 0–8',
    },
  ],
  otto: [
    {
      key: 'combustion_point',
      label: 'Combustion',
      min: 0.1,
      max: 0.9,
      step: 0.01,
      default: 0.4,
      fmt: (v) => v.toFixed(2),
      color: 'text-orange-600 dark:text-orange-400',
      title:
        'Sent to the otto solver as combustion_point when that solver is selected. No otto solver plugin ships in this build, so it currently has no effect.',
      meta: 'default 0.4 · range 0.1–0.9',
    },
    {
      key: 'compression_ratio',
      label: 'Compress',
      min: 1,
      max: 20,
      step: 0.5,
      default: 10.0,
      fmt: (v) => v.toFixed(1),
      color: 'text-red-600 dark:text-red-400',
      title:
        'Sent to the otto solver as compression_ratio when that solver is selected. No otto solver plugin ships in this build, so it currently has no effect.',
      meta: 'default 10.0 · range 1–20',
    },
    {
      key: 'adiabatic_index',
      label: 'Adiabatic',
      min: 0.5,
      max: 5,
      step: 0.1,
      default: 2.0,
      fmt: (v) => v.toFixed(1),
      color: 'text-amber-700 dark:text-amber-400',
      title:
        'Sent to the otto solver as adiabatic_index when that solver is selected. No otto solver plugin ships in this build, so it currently has no effect.',
      meta: 'default 2.0 · range 0.5–5',
    },
  ],
  brayton: [
    {
      key: 'pressure_ratio',
      label: 'Pressure',
      min: 1,
      max: 30,
      step: 0.5,
      default: 10.0,
      fmt: (v) => v.toFixed(1),
      color: 'text-sky-700 dark:text-sky-400',
      title:
        'Sent to the brayton solver as pressure_ratio when that solver is selected. No brayton solver plugin ships in this build, so it currently has no effect.',
      meta: 'default 10.0 · range 1–30',
    },
  ],
  causal: [
    {
      key: 'lina_shift',
      label: 'LINA Shift',
      min: 0.1,
      max: 3.0,
      step: 0.05,
      default: 1.2,
      fmt: (v) => v.toFixed(2),
      color: 'text-teal-700 dark:text-teal-400',
      title:
        'Time-axis warp on the step schedule — below 1 front-loads steps toward high sigma, above 1 back-loads them toward low sigma, 1.0 is no warp. Same lina_shift knob the causal scheduler uses; no causal solver plugin ships in this build, so it currently has no effect here.',
      meta: 'default 1.2 · range 0.1–3',
    },
  ],
  omni: [
    {
      key: 'relational_weight',
      label: 'Relational W',
      min: 0,
      max: 1,
      step: 0.05,
      default: 0.5,
      fmt: (v) => v.toFixed(2),
      color: 'text-pink-600 dark:text-pink-400',
      title:
        'Base weight of the relational blend term at high sigma, fading toward 0 as sigma drops. 0 keeps the solver at plain Euler throughout; 0.5 balances it during the structure phase.',
      meta: 'default 0.5 · range 0–1',
    },
    {
      key: 'sigma_power',
      label: 'Sigma Power',
      min: 0.25,
      max: 4,
      step: 0.25,
      default: 1.0,
      fmt: (v) => v.toFixed(2),
      color: 'text-violet-600 dark:text-violet-400',
      title:
        'How fast the relational weight fades with sigma. 1.0 fades linearly, 2.0 fades faster (quadratic) so the effect concentrates on early steps, below 1.0 fades more slowly.',
      meta: 'default 1.0 · range 0.25–4',
    },
  ],
};
