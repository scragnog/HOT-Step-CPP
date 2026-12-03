import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { getDefaultEnvironment, StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';
import Database from 'better-sqlite3';

const packageDir = fileURLToPath(new URL('../', import.meta.url));

test('save_profile calculates lyric stats without bootstrapping the app', { timeout: 30_000 }, async () => {
  const temp = mkdtempSync(join(tmpdir(), 'hotstep-mcp-profile-'));
  const dbPath = join(temp, 'fixture.db');
  const dataRoot = join(temp, 'data-root');
  const appRoot = join(temp, 'app');
  const profileDir = join(temp, 'profile');
  const client = new Client({ name: 'save-profile-test', version: '1.0.0' });
  try {
    for (const dir of [dataRoot, appRoot, profileDir]) mkdirSync(dir);
    const db = new Database(dbPath);
    try {
      db.exec(`
        CREATE TABLE artists (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE lyrics_sets (id INTEGER PRIMARY KEY, artist_id INTEGER, album TEXT, songs TEXT);
        CREATE TABLE training_datasets (
          lyrics_set_id INTEGER, slug TEXT, source_dir TEXT, dataset_json_path TEXT, created_at TEXT
        );
        CREATE TABLE profiles (
          id INTEGER PRIMARY KEY, lyrics_set_id INTEGER, provider TEXT, model TEXT,
          profile_data TEXT, created_at TEXT
        );
        INSERT INTO artists VALUES (1, 'Fixture');
      `);
      db.prepare('INSERT INTO lyrics_sets VALUES (1, 1, NULL, ?)').run(JSON.stringify([
        { title: 'Fixture song', lyrics: '[Verse]\nThe road is long\nWe walk along' },
      ]));
    } finally {
      db.close();
    }

    // App bootstrap would initialize the empty data root even though MCP uses
    // a separate database. Give it only disposable paths.
    await client.connect(new StdioClientTransport({
      command: process.execPath,
      args: ['--import', 'tsx', 'src/index.ts'],
      cwd: packageDir,
      env: {
        ...getDefaultEnvironment(),
        HOTSTEP_DB: dbPath,
        HOT_STEP_ROOT: appRoot,
        HOT_STEP_DATA_ROOT: dataRoot,
        HOT_STEP_PROFILE_DIR: profileDir,
      },
      stderr: 'inherit',
    }));
    const result = await client.callTool({
      name: 'save_profile',
      arguments: { lyrics_set_id: 1, model: 'fixture-model', profile_data: '{"themes":["travel"]}' },
    }, undefined, { timeout: 10_000 });
    assert.deepEqual(readdirSync(dataRoot), [], 'MCP must not initialize the app data layout');
    assert.ok(!result.isError, JSON.stringify(result.content));

    const savedDb = new Database(dbPath, { readonly: true, fileMustExist: true });
    try {
      const row = savedDb.prepare('SELECT profile_data FROM profiles WHERE lyrics_set_id = 1').get() as { profile_data: string };
      const profile = JSON.parse(row.profile_data);
      assert.deepEqual(profile.themes, ['travel']);
      assert.equal(profile.avg_verse_lines, 2);
      assert.equal(profile.vocabulary_stats.total_words, 8);
    } finally {
      savedDb.close();
    }
  } finally {
    await client.close();
    rmSync(temp, { recursive: true, force: true });
  }
});
