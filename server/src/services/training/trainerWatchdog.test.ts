import assert from 'node:assert/strict';
import { test } from 'node:test';
import { trainerWatchdog } from './trainerWatchdog.js';

test('a trainer that keeps printing progress survives several idle intervals', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  let stopped = 0;
  const watchdog = trainerWatchdog(() => { stopped++; }, 100);
  for (let step = 1; step <= 4; step++) {
    t.mock.timers.tick(75);
    watchdog.line(`step ${step}`);
  }
  assert.equal(watchdog.expired, false);
  watchdog.stop();
  t.mock.timers.tick(100);
  assert.equal(stopped, 0);
});

test('a silent trainer stops once even when it emits blank lines', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  let stopped = 0;
  const watchdog = trainerWatchdog(() => { stopped++; }, 100);
  t.mock.timers.tick(75);
  watchdog.line('  ');
  t.mock.timers.tick(25);
  assert.equal(watchdog.expired, true);
  watchdog.line('late output');
  t.mock.timers.tick(100);
  assert.equal(stopped, 1);
});
