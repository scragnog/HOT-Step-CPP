import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

// A saved prompt lives in the settings table, so the module needs a data
// directory before it is imported (same arrangement as settingsBackup.test).
const directory = fs.mkdtempSync(path.resolve('.test-prompt-overrides-'));
process.env.DATA_DIR = directory;

const database = await import('../../db/database.js');
const rows = await import('../../db/lireekDb.js');
const prompts = await import('./prompts.js');
const overrides = await import('./promptOverrides.js');

test('a saved prompt is the prompt the pipeline calls with', (t) => {
  database.initDb();
  t.after(() => fs.rmSync(directory, { recursive: true, force: true }));

  // Nothing saved: the shipped default, so a fresh install changes nothing.
  assert.equal(overrides.generationSystemPrompt(), prompts.GENERATION_SYSTEM_PROMPT);
  assert.equal(overrides.metadataSystemPrompt(), prompts.SONG_METADATA_SYSTEM_PROMPT);
  assert.equal(overrides.refineSystemPrompt(), prompts.REFINEMENT_SYSTEM_PROMPT);

  rows.setSetting('prompt_generation_system', 'Write like the album, not like a model.');
  rows.setSetting('prompt_metadata_system', 'Plan metadata.');
  rows.setSetting('prompt_refine_system', 'Tighten the chorus only.');

  assert.equal(overrides.generationSystemPrompt(), 'Write like the album, not like a model.');
  assert.equal(overrides.metadataSystemPrompt(), 'Plan metadata.');
  assert.equal(overrides.refineSystemPrompt(), 'Tighten the chorus only.');

  // Clearing a saved prompt (the editor's Reset) falls back rather than
  // sending an empty system prompt.
  rows.setSetting('prompt_generation_system', '');
  assert.equal(overrides.generationSystemPrompt(), prompts.GENERATION_SYSTEM_PROMPT);

  // Whitespace is not an override either.
  rows.setSetting('prompt_generation_system', '  \n ');
  assert.equal(overrides.generationSystemPrompt(), prompts.GENERATION_SYSTEM_PROMPT);
});

test('the profiler keeps its three roles, and one block goes to all three', () => {
  const defaults = overrides.splitProfilePrompt(null);
  assert.deepEqual(defaults, [prompts.PROFILE_PROMPT_1, prompts.PROFILE_PROMPT_2, prompts.PROFILE_PROMPT_3]);
  assert.deepEqual(overrides.splitProfilePrompt('   '), defaults);

  // The editor joins with PROFILE_PROMPT_SEPARATOR, so the split is its inverse.
  const joined = ['first role', 'second role', 'third role'].join(overrides.PROFILE_PROMPT_SEPARATOR);
  assert.deepEqual(overrides.splitProfilePrompt(joined), ['first role', 'second role', 'third role']);

  // One block the user wrote as a single instruction set is not guessed at.
  assert.deepEqual(overrides.splitProfilePrompt('one instruction set'), [
    'one instruction set',
    'one instruction set',
    'one instruction set',
  ]);

  // Two parts is not three: the whole text is used rather than half of it.
  const two = `a${overrides.PROFILE_PROMPT_SEPARATOR}b`;
  assert.deepEqual(overrides.splitProfilePrompt(two), [two, two, two]);
});

test('a saved profiler prompt reaches the three calls', (t) => {
  database.initDb();
  t.after(() => fs.rmSync(directory, { recursive: true, force: true }));

  const custom = ['one', 'two', 'three'].join(overrides.PROFILE_PROMPT_SEPARATOR);
  rows.setSetting('prompt_profile_system', custom);
  assert.deepEqual(overrides.profileSystemPrompts(), ['one', 'two', 'three']);
  rows.setSetting('prompt_profile_system', '');
  assert.deepEqual(overrides.profileSystemPrompts(), [
    prompts.PROFILE_PROMPT_1,
    prompts.PROFILE_PROMPT_2,
    prompts.PROFILE_PROMPT_3,
  ]);
});
