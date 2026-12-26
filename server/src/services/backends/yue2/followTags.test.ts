import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mapYue2Params, yue2MayShareBatch } from './generate.js';
import type { Yue2PersistedSelection } from './index.js';

const scales = { global: 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1 };
const pick: Yue2PersistedSelection = {
  lm: '', vae_variant: '',
  adapters: { ar: { path: '', scales }, nar: { path: '', scales } },
};
const tagged = '[Verse 1]\nfirst line\n[Chorus]\nsecond line';
const follows = (p: Record<string, unknown>) =>
  mapYue2Params({ caption: 'folk', yue2Cot: 'full', lyrics: tagged, ...p }, pick).req.plan_follow_tags;

test('Follow lyric tags is on by default for tagged lyrics, and only when there is a plan to write', () => {
  assert.equal(follows({}), true);
  assert.equal(follows({ yue2FollowLyricTags: false }), undefined);
  assert.equal(follows({ lyrics: 'first line\nsecond line' }), undefined, 'no tags: free structure');
  assert.equal(follows({ yue2Cot: 'off' }), undefined, 'cot=off plans nothing');
  assert.equal(follows({ yue2Abc: 'X:1\nK:C\n% Verse 1\nV: Vocal\nC4|\n' }), undefined, 'a supplied score is not planned');
  assert.equal(follows({ instrumental: true }), undefined, 'an instrumental sends no lyrics');
});

const planBpm = (p: Record<string, unknown>) =>
  mapYue2Params({ caption: 'folk', yue2Cot: 'full', lyrics: tagged, bpm: 160, ...p }, pick).req.plan_bpm;

test('the BPM slider sets the tempo the planner writes, only when there is a plan to write', () => {
  assert.equal(planBpm({}), 160);
  assert.equal(planBpm({ bpm: 0 }), undefined, 'Auto: the planner picks');
  assert.equal(planBpm({ yue2CaptionBpmKey: false }), undefined, 'the user turned Song Info BPM off');
  assert.equal(planBpm({ yue2Cot: 'off' }), undefined, 'cot=off plans nothing');
  assert.equal(planBpm({ yue2Abc: 'X:1\nQ:1/4=90\nK:C\n% Verse 1\nV: Vocal\nC4|\n' }), undefined, 'a supplied score keeps its tempo');
});

test('a song with a fixed seed never shares a queue batch', () => {
  assert.equal(yue2MayShareBatch({ randomSeed: false, seed: 1234 }), false);
  assert.equal(yue2MayShareBatch({ randomSeed: false, seed: '18446744073709551615' }), false);
  assert.equal(yue2MayShareBatch({ randomSeed: true, seed: 1234 }), true);
  assert.equal(yue2MayShareBatch({ randomSeed: false, seed: -1 }), true, '-1 draws a random seed');
  assert.equal(yue2MayShareBatch({ randomSeed: true, yue2Coalesce: false }), false);
});
