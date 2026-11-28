import test from 'node:test';
import assert from 'node:assert/strict';
import { parseResumeEpoch } from './aceTrain.js';

test('parseResumeEpoch reads the saved epoch from the DiT and LM resume lines', () => {
  assert.equal(parseResumeEpoch('[train-dit] resuming D:/a/adapter.safetensors (lokr, saved ma5 0.1234 @ epoch 120) — identity adopted from its log'), 120);
  assert.equal(parseResumeEpoch('[train-lm] resuming x.safetensors (lora, saved_loss 2.5000 @ epoch 15) — identity adopted from its log'), 15);
});

test('parseResumeEpoch ignores other lines', () => {
  assert.equal(parseResumeEpoch('[train-dit] epoch 3/900 loss=0.1'), 0);
  assert.equal(parseResumeEpoch('[train-dit] --epochs 900 is ADDITIONAL: this run\'s epoch 1 is cumulative epoch 121'), 0);
});
