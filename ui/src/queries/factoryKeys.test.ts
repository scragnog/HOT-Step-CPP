// factoryKeys.test.ts — the key contract, one factory per area.
// Run with the ui suite: node --import tsx --test "src/**/*.test.ts"
//
// A key is a fixed five-slot tuple ['hs', resource, scope, id, filters]. This is
// the single snapshot that fails when a factory starts splicing a tuple by
// position, drops its scope, or builds an equal key for different arguments:
// cache identity is then wrong everywhere and nothing else notices.
import assert from 'node:assert/strict';
import test from 'node:test';
import { hashKey, type QueryKey, type QueryObserverOptions } from '@tanstack/react-query';
import { apiClient } from '@/services/httpClient';
import { healthOptions, workspaceArchiveVerifyOptions } from './shell-queue/settings';
import { songsOptions } from './shell-queue/songs';
import { generationStatusOptions } from './shell-queue/queue';
import { downloadsCacheOptions } from './global-models/downloads';
import { snapshotOptions } from './cover-lyrics/reads';
import { mm3CaptionCatalogOptions } from './cover-lyrics/mm3';
import { trainingQueries } from './training-data/queries';
import { sa3PreviewOptions } from './sa3-previews/queries';
import { midiNotesOptions, midiStatusOptions } from './studios/midi';

type Options = QueryObserverOptions<unknown, unknown, unknown, unknown, QueryKey>;

const factories: Array<[string, Options]> = [
  ['shell-queue/health', healthOptions()],
  ['shell-queue/data-folder-verify', workspaceArchiveVerifyOptions('import 1')],
  ['shell-queue/songs', songsOptions()],
  ['shell-queue/generation-status', generationStatusOptions('job 1')],
  ['global-models/downloads', downloadsCacheOptions()],
  ['cover-lyrics/snapshot', snapshotOptions('cover', '/workspace/builds')],
  ['cover-lyrics/mm3-catalog', mm3CaptionCatalogOptions([1, 2])],
  ['training-data/datasets', trainingQueries.datasets('A')],
  ['training-data/sa3-status', trainingQueries.sa3Status('A', 'dataset 1')],
  ['training-runs/sa3-previews', sa3PreviewOptions('A', 'dataset 1', 'run 1')],
  ['studios/midi-status', midiStatusOptions()],
  ['studios/midi-notes', midiNotesOptions('job 1')],
];

test('every factory key is the five-slot tuple with an area resource', () => {
  for (const [name, options] of factories) {
    const key = options.queryKey;
    assert.equal(key.length, 5, `${name}: five slots`);
    assert.equal(key[0], 'hs', `${name}: plane`);
    const resource = key[1];
    assert.equal(typeof resource, 'string', `${name}: resource is a string`);
    // A resource is a shared name ('songs') or `<area>/<name>`; never empty.
    assert.ok((resource as string).length > 0, `${name}: names its resource`);
    const scope = key[2];
    assert.equal(typeof scope, 'object', `${name}: scope`);
    assert.equal((scope as { api?: string }).api, apiClient.baseUrl, `${name}: api scope`);
    assert.equal(typeof key[4], 'object', `${name}: filters`);
    assert.equal(typeof options.queryFn, 'function', `${name}: has a read`);
  }
});

test('the same arguments build the same key, different ones never do', () => {
  const same = factories.map(([name, options]) => [name, hashKey(options.queryKey)] as const);
  assert.equal(new Set(same.map(([, key]) => key)).size, same.length, 'areas never collide');
  assert.equal(hashKey(midiStatusOptions().queryKey), hashKey(midiStatusOptions().queryKey));
  assert.notEqual(
    hashKey(trainingQueries.datasets('A').queryKey),
    hashKey(trainingQueries.datasets('B').queryKey),
    'a worker is part of the identity',
  );
  assert.notEqual(
    hashKey(mm3CaptionCatalogOptions([1]).queryKey),
    hashKey(mm3CaptionCatalogOptions([2]).queryKey),
    'the album set is part of the identity',
  );
  assert.equal(
    hashKey(mm3CaptionCatalogOptions([1, 2]).queryKey),
    hashKey(mm3CaptionCatalogOptions([1, 2]).queryKey),
    'the same album set is one entry',
  );
});

test('only keys whose read carries the bearer hold a session epoch', () => {
  const session = (k: QueryKey) => (k[2] as { session?: number }).session;
  assert.equal(typeof session(songsOptions().queryKey), 'number');
  assert.equal(session(healthOptions().queryKey), undefined);
  assert.equal(session(downloadsCacheOptions().queryKey), undefined);
  assert.equal(session(trainingQueries.datasets('A').queryKey), undefined);
});
