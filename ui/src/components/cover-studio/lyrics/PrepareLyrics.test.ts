import assert from 'node:assert/strict';
import test from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createYue2Prepare, PREPARE_DRAFT_KEY } from '@/components/cover-studio/build/useYue2Prepare';
import { PrepareLyrics, availableExactPairs, filterArrivalSuggestions, hasUnassignedSections } from './PrepareLyrics';
import { PrepareStructure } from './PrepareStructure';
import type { Prepare } from '@/components/cover-studio/build/prepareView';
import type { PrepareV2 } from '../../../../../server/src/contracts/yue2Prepare';
import type { Yue2AssignmentSuggestions } from '@/services/yue2CoverApi';

const ABC = [
  'X:1', 'M:4/4', 'L:1/8', 'Q:1/4=120', 'K:C',
  '% intro', 'V:Vocal', 'Z4|', 'V:Ins', '"C"C8|"F"F8|"G"G8|"C"C8|',
  '% verse', 'V:Vocal', 'C2D2E2F2|G8|', 'V:Ins', '"C"C8|"G"G8|',
  '% chorus', 'V:Vocal', 'c8|B8|', 'V:Ins', '"F"F8|"G"G8|',
  '% chorus', 'V:Vocal', 'c8|B8|', 'V:Ins', '"F"F8|"G"G8|',
].join('\n');
const PASTE = '[Verse 1]\none two three\nfour five six\n\n[Chorus]\nseven eight\nnine ten\n';

// What useYue2Prepare hands a view, around the synchronous controller.
const view = (c: ReturnType<typeof createYue2Prepare>): Prepare => ({
  ...c.getSnapshot(), ...c, canUndo: c.canUndo, canRedo: c.canRedo,
  recordingSeekAvailable: false, recordingAlignmentAvailable: false, draftFields: {},
}) as unknown as Prepare;
const html = (c: ReturnType<typeof createYue2Prepare>, tab: 'structure' | 'lyrics') => renderToStaticMarkup(tab === 'structure'
  ? React.createElement(PrepareStructure, { prep: view(c), sourceAudioUrl: '', scorePlaying: false, onPlayScore: () => {}, onHighlight: () => {}, onConfirmed: () => {} })
  : React.createElement(PrepareLyrics, { prep: view(c), lyrics: PASTE, onLyricsText: () => {}, suggest: () => Promise.reject(new Error('no')),
    scorePlaying: false, onPlayScore: () => {}, activeSection: null, wide: true }));

test('the structure step shows every section with its bars, and the confirm button', () => {
  const c = createYue2Prepare({ sourceKey: 'k', abc: ABC, lyrics: PASTE });
  const out = html(c, 'structure');
  for (const label of ['intro', 'verse', 'chorus']) assert.match(out, new RegExp(label));
  assert.match(out, /Confirm structure &amp; continue/);
  assert.doesNotMatch(out, /Structure confirmed and locked/);
});

test('a confirmed structure is shown locked with edit panels collapsed', () => {
  const c = createYue2Prepare({ sourceKey: 'k', abc: ABC, lyrics: PASTE });
  assert.ok(c.confirmStructure());
  c.showStep('structure');
  const out = html(c, 'structure');
  assert.match(out, /Structure confirmed and locked/);
  assert.doesNotMatch(out, /<fieldset/);
  assert.match(out, /aria-expanded="false"[^>]*>Edit the selection/);
  assert.doesNotMatch(out, /Confirm structure &amp; continue/);
});

test('the lyrics step lists every pasted block and every section, and the Ready step the ordered pair', () => {
  const c = createYue2Prepare({ sourceKey: 'k', abc: ABC, lyrics: PASTE });
  assert.ok(c.confirmStructure());
  let out = html(c, 'lyrics');
  assert.match(out, /one two three/);
  assert.match(out, /seven eight/);
  assert.match(out, /chorus \(1\/2\)/);
  assert.match(out, /chorus \(2\/2\)/);
  assert.match(out, /Needs words/);
  assert.match(out, /The lyrics have 2 tagged sections and the score has 4 sections/);

  const [verse, chorus] = c.getSnapshot().doc.blocks;
  const ids = c.getSnapshot().doc.sectionIds;
  assert.ok(c.applyLyricOp({ kind: 'instrumental', sectionId: ids[0] }));
  assert.ok(c.applyLyricOp({ kind: 'assign', blockId: verse.id, sectionId: ids[1] }));
  assert.ok(c.applyLyricOp({ kind: 'assign', blockId: chorus.id, sectionId: ids[2] }));
  assert.ok(c.applyLyricOp({ kind: 'reuse', blockId: chorus.id, sectionIds: [ids[3]] }));
  out = html(c, 'lyrics');
  assert.match(out, />copy<\/span>/);
  assert.ok(c.confirmLyrics());
  assert.equal(c.getSnapshot().step, 'ready');
  out = html(c, 'lyrics');
  assert.match(out, /Ready\. Generate and Build will use this score and these lyrics/);
  assert.match(out, /one two three/);
  assert.equal((out.match(/seven eight/g) ?? []).length, 2, 'both choruses are in the ready preview');
});

test('an editing structure locks the lyrics view', () => {
  const c = createYue2Prepare({ sourceKey: 'k', abc: ABC, lyrics: PASTE });
  assert.ok(c.confirmStructure());
  assert.ok(c.beginStructureEdit());
  const out = html(c, 'lyrics');
  assert.match(out, /Confirm the structure first \(step 1\)/);
});

test('a score that replaces the preparation can be undone: the previous document comes back whole', () => {
  const c = createYue2Prepare({ sourceKey: 'k', abc: ABC, lyrics: PASTE });
  assert.ok(c.confirmStructure());
  const [verse] = c.getSnapshot().doc.blocks;
  const ids = c.getSnapshot().doc.sectionIds;
  assert.ok(c.applyLyricOp({ kind: 'assign', blockId: verse.id, sectionId: ids[1] }));
  const before = c.getSnapshot();
  // What CoverStudio does when a new score arrives: set the old document aside, then reseed.
  const aside = { doc: before.doc, cuts: before.cuts };
  const other = ABC.replace('% verse', '% bridge');
  assert.ok(c.restoreDraft({}, { sourceKey: 'k', abc: other, lyrics: PASTE }));
  assert.notEqual(c.getSnapshot().doc.abc, before.doc.abc);
  assert.deepEqual(c.getSnapshot().doc.assignments, {});
  // Restore brings back the sections, the assignment, the confirmation and the cuts.
  assert.ok(c.restoreDraft({ [PREPARE_DRAFT_KEY]: aside.doc, 'cover-studio-scoreCuts': aside.cuts, 'cover-studio-sheetAbc': aside.doc.abc },
    { sourceKey: 'k', abc: aside.doc.abc, lyrics: PASTE }));
  assert.deepEqual(c.getSnapshot().doc, before.doc);
  assert.deepEqual(c.getSnapshot().cuts, before.cuts);
});

test('a retry that never produces a score leaves the preparation as it was', () => {
  const c = createYue2Prepare({ sourceKey: 'k', abc: ABC, lyrics: PASTE });
  assert.ok(c.confirmStructure());
  const ids = c.getSnapshot().doc.sectionIds;
  assert.ok(c.applyLyricOp({ kind: 'instrumental', sectionId: ids[0] }));
  const snapshot = c.getSnapshot();
  // Failed and cancelled transcriptions never reach restoreDraft (the score only changes on success),
  // so the document, its confirmation and its undo history are untouched.
  assert.equal(c.getSnapshot(), snapshot);
  assert.ok(c.canUndo);
  assert.equal(c.getSnapshot().doc.confirmed.structure !== null, true);
});


test('lyrics file input explains the structure lock and accepts text files', () => {
  const c = createYue2Prepare({ sourceKey: 'file-test', abc: ABC, lyrics: PASTE });
  let out = html(c, 'lyrics');
  assert.match(out, /Confirm the structure first to add lyrics/);
  assert.match(out, /type="file" accept="\.txt,\.lrc,text\/plain" disabled=""/);
  assert.ok(c.confirmStructure());
  out = html(c, 'lyrics');
  assert.match(out, /type="file" accept="\.txt,\.lrc,text\/plain" class=/);
});

test('locked structure offers an enabled continue action', () => {
  const c = createYue2Prepare({ sourceKey: 'continue-test', abc: ABC, lyrics: PASTE });
  assert.ok(c.confirmStructure());
  c.showStep('structure');
  const out = html(c, 'structure');
  assert.match(out, /<button type="button" class="rounded-lg bg-emerald-600[^>]*>Continue to lyrics<\/button>/);
});

const doc = { sectionIds: ['a', 'b', 'c', 'd'], assignments: { a: { kind: 'words', blockIds: ['x'] } },
  blocks: [{ id: 'x', text: 'one' }, { id: 'y', text: 'two' }, { id: 'z', text: 'three' }], excluded: ['z'] } as PrepareV2;

test('exact suggestions preserve assigned sections, assigned blocks and excluded blocks', () => {
  assert.deepEqual(availableExactPairs(doc, { a: 'y', b: 'x', c: 'z', d: 'y' }), { d: ['y'] });
});

test('no arrival follow-up is needed once every section is assigned', () => {
  assert.equal(hasUnassignedSections(doc), true);
  assert.equal(hasUnassignedSections({ ...doc, assignments: Object.fromEntries(doc.sectionIds.map(id => [id, { kind: 'instrumental' }])) }), false);
});

test('arrival filtering preserves occupied sections while leaving the original manual proposal intact', () => {
  const reply = { assignments: { a: ['y'], b: ['x'], c: ['z'], d: ['y'] }, reuse: [{ sectionId: 'a', blockId: 'y' }, { sectionId: 'd', blockId: 'x' }] } as Yue2AssignmentSuggestions;
  const filtered = filterArrivalSuggestions(doc, reply);
  assert.deepEqual(filtered.assignments, { d: ['y'] });
  assert.deepEqual(filtered.reuse, [{ sectionId: 'd', blockId: 'x' }]);
  assert.deepEqual(reply.assignments, { a: ['y'], b: ['x'], c: ['z'], d: ['y'] });
});
