// remoteKeyToast.test.ts - the "remote key required" toast must not sit on the top bar or stay forever.
//   (cd server && node --import tsx --test ../ui/src/services/remoteKeyToast.test.ts)
//
// Phone report (412x915): the toast was top-right with autoClose false, so it covered the top-bar buttons
// and could only be cleared by its small X.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { REMOTE_KEY_TOAST } from './axiosClient';

test('the remote-key toast closes by itself, can be tapped away, and is placed clear of the top bar', () => {
  const o = REMOTE_KEY_TOAST as Record<string, unknown>;
  console.log('autoClose:', o.autoClose, ' position:', o.position, ' closeOnClick:', o.closeOnClick, ' toastId:', o.toastId);
  assert.equal(typeof o.autoClose, 'number', 'autoClose must be a number of ms, not false');
  assert.ok((o.autoClose as number) >= 10_000 && (o.autoClose as number) <= 60_000, 'long enough to read, short enough to clear');
  assert.match(String(o.position), /^bottom-/, 'bottom, so the top-bar buttons stay reachable');
  assert.equal(o.closeOnClick, true, 'a tap anywhere on it dismisses it');
  assert.equal(o.toastId, 'remote-key-required', 'one toast, deduped');
});
