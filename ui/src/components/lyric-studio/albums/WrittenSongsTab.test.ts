import assert from 'node:assert/strict';
import test from 'node:test';
import { parseHTML } from 'linkedom';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AuthProvider } from '@/context/AuthContext';
import { authApi } from '@/services/api';
import { setAuthToken } from '@/services/axiosClient';
import { lireekApi } from '@/services/lireekApi';
import { lyricWorkflowApi } from '@/services/lyricWorkflowApi';
import { providersOptions } from '../write/ProviderSelector';
import { WrittenSongsTab, resolveGenerationProvider } from './WrittenSongsTab.tsx';

const providers = [
  { id: 'gemini', default_model: 'gemini-2.5-flash' },
  { id: 'openai', default_model: 'gpt-5' },
];

test('leaves an already-wired selection alone', () => {
  const model = { provider: 'openai', model: 'gpt-5-mini' };
  assert.deepEqual(resolveGenerationProvider(model, providers), model);
});

test('falls back to the first cached provider when empty', () => {
  const resolved = resolveGenerationProvider({ provider: '', model: '' }, providers);
  assert.deepEqual(resolved, { provider: 'gemini', model: 'gemini-2.5-flash' });
});

test('keeps an explicit model when only the provider was empty', () => {
  const resolved = resolveGenerationProvider({ provider: '', model: 'gpt-5-mini' }, providers);
  assert.deepEqual(resolved, { provider: 'gemini', model: 'gpt-5-mini' });
});

test('stays empty when no providers are cached either', () => {
  const model = { provider: '', model: '' };
  assert.deepEqual(resolveGenerationProvider(model, []), model);
});

test('Refine and Regenerate use the cached provider without mounting the picker', async t => {
  const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
  Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });
  const root = createRoot(document.getElementById('root')!);
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity, gcTime: Infinity } } });
  t.after(async () => {
    await act(async () => root.unmount());
    client.clear();
    setAuthToken(null);
    Reflect.deleteProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT');
    Reflect.deleteProperty(globalThis, 'document');
    Reflect.deleteProperty(globalThis, 'window');
  });

  const submit = t.mock.method(lyricWorkflowApi, 'submitBatch', async () => {
    throw new Error('Stop after capturing the request');
  });
  const regenerate = t.mock.method(lireekApi, 'regenerateSection', async () => ({ body: 'Refrain' }));
  const originalFetch = globalThis.fetch;
  t.mock.method(globalThis, 'fetch', async (input, init) => input === '/api/remote-access/session'
    ? Response.json({ enabled: true, loginNeeded: false }) : originalFetch(input, init));
  t.mock.method(authApi, 'autoLogin', async () => ({ token: 'test-token', user: null }));
  await act(async () => root.render(createElement(QueryClientProvider, { client }, createElement(AuthProvider))));

  client.setQueryData(providersOptions().queryKey, [
    { id: 'unavailable', available: false, default_model: 'unavailable-model' },
    { ...providers[0], available: true },
    { ...providers[1], available: true },
  ]);
  const lyrics = '[Chorus]\nRefrain';
  const selection = { provider: '', model: '' };
  await act(async () => root.render(createElement(QueryClientProvider, { client },
    createElement(AuthProvider, null, createElement(WrittenSongsTab, {
      generations: [{ id: 7, profile_id: 1, title: 'Test song', lyrics, provider: '', model: '', created_at: '' }],
      profiles: [], lyricsSetId: 1, refinementModel: selection, generationModel: selection,
      onRefresh: () => {}, onGenerateAudio: () => {}, showToast: () => {},
    })),
  )));
  const card = Array.from(document.querySelectorAll<HTMLElement>('[role="button"]'))
    .find(button => button.textContent?.includes('Test song'));
  assert.ok(card);
  await act(async () => card.click());

  const refine = document.querySelector<HTMLButtonElement>('button[title="Refine these lyrics using the refinement LLM"]')!;
  const rewrite = Array.from(document.querySelectorAll('button')).find(button => button.textContent?.trim() === 'Regenerate');
  assert.ok(refine && rewrite, document.body.textContent ?? '');
  await act(async () => refine.click());
  await act(async () => rewrite.click());

  assert.deepEqual(submit.mock.calls[0]?.arguments[0], [
    { type: 'refine', targetId: 7, provider: 'gemini', model: 'gemini-2.5-flash' },
  ]);
  assert.deepEqual(regenerate.mock.calls[0]?.arguments, [7, {
    provider_name: 'gemini', model: 'gemini-2.5-flash', tag: '[Chorus]', body: 'Refrain', lyrics,
  }]);
});
