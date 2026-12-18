import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { BOX_CLR, BOX_CLS, BOX_LBL, NEXT_PARAMS, boxState, fmtBuf, fmtT } from './deckState';

describe('boxState', () => {
  it('walks every slot from past to queued around the two counters', () => {
    assert.equal(boxState(0, 3, 5), 'past');
    assert.equal(boxState(2, 3, 5), 'past');
    assert.equal(boxState(3, 3, 5), 'playing');
    assert.equal(boxState(4, 3, 5), 'rendered');
    assert.equal(boxState(5, 3, 5), 'rendered');
    assert.equal(boxState(6, 3, 5), 'rendering');
    assert.equal(boxState(7, 3, 5), 'queued');
  });

  it('has exactly one rendering slot, and it is the received one plus one', () => {
    const states = Array.from({ length: 8 }, (_, i) => boxState(i, 0, 0));
    assert.deepEqual(states, [
      'playing',
      'rendering',
      'queued',
      'queued',
      'queued',
      'queued',
      'queued',
      'queued',
    ]);
  });
});

describe('the box tables', () => {
  it('draw every state, so a new state cannot ship unstyled', () => {
    assert.deepEqual(Object.keys(BOX_CLS).sort(), [
      'past',
      'playing',
      'queued',
      'rendered',
      'rendering',
    ]);
    assert.deepEqual(Object.keys(BOX_CLS), Object.keys(BOX_LBL));
    assert.deepEqual(Object.keys(BOX_CLS), Object.keys(BOX_CLR));
  });

  it('labels nothing for a slot already played', () => {
    assert.equal(BOX_LBL.past, '');
    assert.equal(BOX_LBL.playing, 'PLAYING ▶');
  });
});

describe('fmtT', () => {
  it('pads the seconds and lets the minutes grow', () => {
    assert.equal(fmtT(0), '0:00');
    assert.equal(fmtT(9), '0:09');
    assert.equal(fmtT(65), '1:05');
    assert.equal(fmtT(3599), '59:59');
  });
});

describe('fmtBuf', () => {
  it('switches at a minute and at an hour', () => {
    assert.equal(fmtBuf(30), '30s');
    assert.equal(fmtBuf(59), '59s');
    assert.equal(fmtBuf(60), '1m');
    assert.equal(fmtBuf(3599), '60m');
    assert.equal(fmtBuf(3600), '∞');
  });
});

describe('NEXT_PARAMS', () => {
  it('offers one slider per steered field, each inside its own range', () => {
    assert.deepEqual(
      NEXT_PARAMS.map((p) => p.key),
      ['guidance_scale', 'inference_steps', 'duration', 'bpm'],
    );
    for (const p of NEXT_PARAMS) {
      assert.ok(p.min < p.max, `${p.key} range is empty`);
      assert.ok(p.step > 0, `${p.key} cannot move`);
      assert.equal(typeof p.fmt(p.min), 'string');
    }
  });

  it('formats each slider in its own unit', () => {
    const byKey = Object.fromEntries(NEXT_PARAMS.map((p) => [p.key, p]));
    assert.equal(byKey.guidance_scale.fmt(7.25), '7.3');
    assert.equal(byKey.inference_steps.fmt(8.4), '8');
    assert.equal(byKey.duration.fmt(120), '120s');
    assert.equal(byKey.bpm.fmt(128), '128');
  });
});
