// coverSourceHandoff.test.ts — the "already applied" marker for Send to Cover
// Studio must be per-handoff, and a test must be able to forget it.
//
// Cover Studio unmounts when you leave the tab, so the marker lives in its own
// module and outlives the component; that is the whole reason the module
// exists (a sameness check kept inside the component re-applied the same
// library track on every revisit). Living outside the component is also why a
// test needs `resetCoverSourceHandoff`: without it a fixture would inherit the
// previous file's handoff and silently skip the load it is checking.
import test from 'node:test';
import assert from 'node:assert/strict';

const { isCoverSourceConsumed, markCoverSourceConsumed, resetCoverSourceHandoff } =
  await import('./coverSourceHandoff.js');

test('a handoff is applied once: the same timestamp is spent, a new one is not', () => {
  resetCoverSourceHandoff();
  assert.equal(isCoverSourceConsumed(1_000), false, 'nothing sent yet');
  markCoverSourceConsumed(1_000);
  assert.equal(isCoverSourceConsumed(1_000), true, 'the same handoff is not re-applied');
  assert.equal(isCoverSourceConsumed(1_001), false, 'the next send is a new handoff');
});

test('the reset forgets the last handoff, so a fixture starts clean', () => {
  resetCoverSourceHandoff();
  markCoverSourceConsumed(2_048);
  resetCoverSourceHandoff();
  assert.equal(
    isCoverSourceConsumed(2_048),
    false,
    'a reset must make the previous handoff applicable again',
  );
});
