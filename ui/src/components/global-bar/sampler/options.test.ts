import assert from 'node:assert/strict';
import test from 'node:test';
import type { PluginInfo } from '@/types/pluginTypes';
import {
  NATIVE_SAMPLER,
  guidanceOptions,
  schedulerOptions,
  solverOptions,
} from './options';

const plugin = (over: Partial<PluginInfo> = {}): PluginInfo => ({
  name: 'x',
  display: 'X',
  params: [],
  ...over,
});

const solvers = [
  plugin({ name: 'euler', display: 'Euler', nfe: 1 }),
  plugin({ name: 'heun', display: 'Heun', nfe: 2 }),
  plugin({ name: 'loop', display: 'Loop', nfe: 1, owns_loop: true }),
];

test('native first, then 1-NFE solvers, then multi-NFE ones', () => {
  assert.deepEqual(
    solverOptions('Native (Euler)', solvers, { nfe: 'suffix' }).map((o) => o.label),
    ['Native (Euler)', 'Euler', 'Heun (2 NFE)'],
  );
});

test('owns-loop solvers are dropped unless the backend dispatches them', () => {
  const without = solverOptions('Native', solvers, { nfe: 'suffix' });
  assert.equal(
    without.some((o) => o.value === 'loop'),
    false,
  );
  const withLoop = solverOptions('Native', solvers, { nfe: 'suffix', allowOwnsLoop: true });
  assert.equal(
    withLoop.some((o) => o.value === 'loop'),
    true,
  );
});

test('the hint layout keeps the NFE out of the label', () => {
  const options = solverOptions('Native (ping-pong)', solvers, {
    nfe: 'hint',
    allowOwnsLoop: true,
  });
  assert.deepEqual(options[1], { value: 'euler', label: 'Euler', hint: '1 NFE' });
  assert.deepEqual(options[3], { value: 'heun', label: 'Heun', hint: '2 NFE' });
});

test('schedulers and guidance keep the native row on top with no hint', () => {
  const scheds = schedulerOptions('Native (SA3 LogSNR)', [
    plugin({ name: 'linear', display: 'Linear' }),
  ]);
  assert.deepEqual(scheds, [
    { value: NATIVE_SAMPLER, label: 'Native (SA3 LogSNR)' },
    { value: 'linear', label: 'Linear' },
  ]);

  const guides = guidanceOptions('Native (plain CFG)', [
    plugin({ name: 'apg', display: 'APG' }),
  ]);
  assert.deepEqual(guides, [
    { value: NATIVE_SAMPLER, label: 'Native (plain CFG)' },
    { value: 'apg', label: 'APG' },
  ]);
});
