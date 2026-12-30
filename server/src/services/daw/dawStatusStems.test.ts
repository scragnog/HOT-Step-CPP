// The status reply LINK polls carries capabilities.stems: the stem names the ACE
// engine can separate, only while the active backend is ACE.
import test from 'node:test';
import assert from 'node:assert/strict';
import { __setCaller, getStatus } from './dawFacade.js';
import { STEM_TRACK_NAMES } from '../../contracts/stemSeparation.js';

function upstream(backend: string, stemsFlag: boolean, up = true) {
  return async (_method: string, route: string) => {
    if (route === '/api/health') return { status: 200, data: { aceServer: { status: 'ok' }, engine: { ready: true } } };
    if (route === '/api/models') return { status: 200, data: { models: { dit: ['acestep-v15-base'] }, defaults: { synth_model: 'acestep-v15-base' } } };
    if (route === '/api/backends') return { status: 200, data: { activeId: backend } };
    if (route === '/api/capabilities') return { status: 200, data: { backend, up, features: { stems: stemsFlag, extract: stemsFlag } } };
    return { status: 404, data: null };
  };
}

async function statusFor(backend: string, stemsFlag: boolean, up = true) {
  const prev = __setCaller(upstream(backend, stemsFlag, up));
  try { return await getStatus(); } finally { __setCaller(prev); }
}

test('status on ACE lists the engine stem names under capabilities.stems', async () => {
  const st = await statusFor('ace', true);
  const stems = (st.capabilities as any)?.stems;
  console.log('ACE capabilities.stems:', JSON.stringify(stems));
  assert.deepEqual(stems, [...STEM_TRACK_NAMES]);
  assert.equal(stems.length, 12);
  assert.equal((st.capabilities as any).features.stems, true, 'the manifest feature flag is untouched');
});

test('status omits capabilities.stems off ACE, with the flag off, or with no manifest', async () => {
  const sa3 = await statusFor('sa3', false);
  const yue = await statusFor('yue2', false);
  const flagOff = await statusFor('ace', false);
  console.log('stems off ACE:', JSON.stringify({ sa3: (sa3.capabilities as any).stems, yue2: (yue.capabilities as any).stems, aceFlagOff: (flagOff.capabilities as any).stems }));
  for (const st of [sa3, yue, flagOff]) assert.equal('stems' in (st.capabilities as any), false);
  const prev = __setCaller(async (_m: string, route: string) => route === '/api/capabilities' ? { status: 500, data: null } : upstream('ace', true)(_m, route));
  try { assert.equal((await getStatus()).capabilities, null); } finally { __setCaller(prev); }
});
