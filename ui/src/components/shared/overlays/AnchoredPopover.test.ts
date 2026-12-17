import assert from 'node:assert/strict';
import test from 'node:test';
import { MIN_CAPPED_HEIGHT, cappedPanelHeight, placePopover } from './popoverPlacement';

const viewport = { width: 1000, height: 800 };

test('placePopover puts the panel below a trigger that has room', () => {
  assert.deepEqual(
    placePopover(
      { left: 100, top: 100, width: 50, height: 20 },
      { width: 200, height: 100 },
      viewport,
    ),
    { left: 100, top: 124, side: 'bottom' },
  );
});

test('placePopover flips above when the panel does not fit below', () => {
  assert.deepEqual(
    placePopover(
      { left: 100, top: 700, width: 50, height: 20 },
      { width: 200, height: 100 },
      viewport,
    ),
    { left: 100, top: 596, side: 'top' },
  );
});

test('placePopover clamps the panel into the viewport on both axes', () => {
  assert.deepEqual(
    placePopover(
      { left: 950, top: 400, width: 50, height: 20 },
      { width: 200, height: 700 },
      viewport,
    ),
    { left: 792, top: 92, side: 'bottom' },
  );
});

test('placePopover anchors a right-side panel beside the trigger', () => {
  assert.deepEqual(
    placePopover(
      { left: 40, top: 300, width: 32, height: 32 },
      { width: 200, height: 160 },
      viewport,
      { side: 'right' },
    ),
    { left: 76, top: 300, side: 'right' },
  );
});

test('placePopover moves a right-side panel left when the right edge is full', () => {
  const placed = placePopover(
    { left: 900, top: 300, width: 32, height: 32 },
    { width: 200, height: 160 },
    viewport,
    { side: 'right' },
  );
  assert.equal(placed.side, 'left');
  assert.equal(placed.left, 696);
});

test('placePopover right-aligns a panel wider than its trigger', () => {
  assert.deepEqual(
    placePopover(
      { left: 400, top: 100, width: 50, height: 20 },
      { width: 200, height: 100 },
      viewport,
      { align: 'end' },
    ),
    { left: 250, top: 124, side: 'bottom' },
  );
});

test('placePopover clamps a right-aligned panel into the viewport', () => {
  assert.equal(
    placePopover(
      { left: 20, top: 100, width: 50, height: 20 },
      { width: 200, height: 100 },
      viewport,
      { align: 'end' },
    ).left,
    8,
  );
});

test('cappedPanelHeight takes the room on the larger side of the trigger', () => {
  // Trigger low in the window: 688 px above it, 68 below.
  assert.equal(cappedPanelHeight({ left: 100, top: 700, width: 50, height: 20 }, viewport), 688);
  // Trigger high: 88 above, 668 below.
  assert.equal(cappedPanelHeight({ left: 100, top: 100, width: 50, height: 20 }, viewport), 668);
});

test('cappedPanelHeight ignores the trigger for a horizontal panel', () => {
  assert.equal(
    cappedPanelHeight({ left: 100, top: 700, width: 50, height: 20 }, viewport, {
      side: 'right',
    }),
    viewport.height - 16,
  );
});

test('cappedPanelHeight never returns less than a few rows', () => {
  assert.equal(
    cappedPanelHeight({ left: 100, top: 100, width: 50, height: 20 }, { width: 1000, height: 100 }),
    MIN_CAPPED_HEIGHT,
  );
});

test('placePopover honours a preferred side until it does not fit', () => {
  assert.equal(
    placePopover(
      { left: 10, top: 300, width: 50, height: 20 },
      { width: 200, height: 100 },
      viewport,
      {
        side: 'top',
      },
    ).side,
    'top',
  );
  assert.equal(
    placePopover(
      { left: 10, top: 10, width: 50, height: 20 },
      { width: 200, height: 100 },
      viewport,
      {
        side: 'top',
      },
    ).side,
    'bottom',
  );
});
