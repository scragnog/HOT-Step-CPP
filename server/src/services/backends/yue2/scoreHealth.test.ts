import assert from 'node:assert/strict';
import test from 'node:test';
import { classifyYue2Score, hasSoundingScore, hasSoundingVocalBar, repairYue2ScoreHeader, yue2PlanDraws, yue2PlanUsable, yue2StyleNorms } from './scoreHealth.js';
import { scoreBarClock } from './scoreClock.js';
import { scoreSections } from './scoreSections.js';

const HEADER = 'X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=120\nV: Vocal clef=treble name="Vocal Melody" snm="Vocal"\nV: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n';

test('dropped header fields are filled with explicit values before the body', () => {
  const abc = 'X:1\nQ:1/4=84\nV: Vocal\nz12"D"z4|"D"D8F8|\n';
  const repaired = repairYue2ScoreHeader(abc, { M: '2/4', L: '1/32', K: 'D' });
  assert.match(repaired, /M:2\/4\nL:1\/32\n/);
  assert.match(repaired, /K:D\nz12/);
  assert.equal(classifyYue2Score(repaired).verdict, 'healthy');
  assert.equal(repairYue2ScoreHeader(repaired, { M: '4/4', L: '1/16', K: 'C' }), repaired);
});

test('healthy headers and their line endings stay byte-identical', () => {
  for (const abc of [`${HEADER}V: Vocal\nCDEF|`, `${HEADER}V: Vocal\nCDEF|`.replaceAll('\n', '\r\n')]) {
    assert.equal(repairYue2ScoreHeader(abc, { M: '2/4', L: '1/32', K: 'D' }), abc);
    assert.equal(classifyYue2Score(abc).verdict, 'healthy');
  }
});

test('each dropped field is repaired without changing the surviving fields', () => {
  for (const eol of ['\n', '\r\n']) {
    const abc = `${HEADER}V: Vocal\nCDEF|`.replaceAll('\n', eol);
    for (const field of ['M', 'L', 'K']) {
      const dropped = abc.replace(new RegExp(`^${field}:.*\\r?\\n`, 'm'), '');
      const repaired = repairYue2ScoreHeader(dropped, { M: '4/4', L: '1/16', K: 'C' });
      assert.equal(classifyYue2Score(repaired).verdict, 'healthy');
      assert.equal(repaired.split(eol).filter(line => line.startsWith(`${field}:`)).length, 1);
      if (eol === '\r\n') assert.equal(repaired.replaceAll(eol, '').includes('\n'), false);
    }
  }
});

test('malformed headers and stray note colons replan even for instrumental styles', () => {
  for (const abc of [
    `${HEADER.replace('M:4/4', 'M:4/x')}V: Vocal\nCDEF|`,
    `${HEADER.replace('L:1/16', 'L:0/16')}V: Vocal\nCDEF|`,
    `${HEADER.replace('K:C', 'K:garbage')}V: Vocal\nCDEF|`,
    `${HEADER.replace('L:1/16', 'L 1/16')}V: Vocal\nCDEF|`,
    `${HEADER.replace('L:1/16', 'L1/16')}V: Vocal\nCDEF|`,
    `${HEADER.replace('M:4/4\n', '')}M:4/4\nV: Vocal\nCDEF|`,
    `${HEADER}V: Vocal\nCD:E:F|`,
    `${HEADER}V: Vocal\n[CE:G]|`,
  ]) {
    const health = classifyYue2Score(abc);
    assert.equal(health.verdict, 'runaway', abc);
    assert.equal(yue2PlanUsable(health.verdict, true), false);
    assert.equal(yue2PlanUsable(health.verdict, false), false);
  }
});

test('repeat bars, inline fields, chords, comments and lyrics keep their colons', () => {
  const abc = `${HEADER}V: Vocal\n|:"A:7"C[K:G]D:|::GABc| % cue: repeat\nw:la: la\n`;
  assert.equal(classifyYue2Score(abc).verdict, 'healthy');
});

test('repair preserves malformed fields and needs a value for every missing field', () => {
  const broken = `${HEADER.replace('M:4/4', 'M:bad')}V: Vocal\nCDEF|`;
  assert.equal(repairYue2ScoreHeader(broken, { M: '2/4', L: '1/32', K: 'D' }), broken);
  const missing = 'V: Vocal\nCDEF|';
  assert.equal(repairYue2ScoreHeader(missing, { M: '2/4' }), missing);
  assert.equal(classifyYue2Score(missing).verdict, 'runaway');
});

test('the generation repair policy fills only a dropped meter', () => {
  const abc = `${HEADER}V: Vocal\nCDEF|`;
  const missingMeter = abc.replace('M:4/4\n', '');
  const repaired = repairYue2ScoreHeader(missingMeter, { M: '2/4' });
  assert.match(repaired, /M:2\/4\n/);
  assert.equal(classifyYue2Score(repaired).verdict, 'healthy');
  for (const missing of [
    abc.replace('L:1/16\n', ''), abc.replace('K:C\n', ''),
    missingMeter.replace('L:1/16\n', ''), missingMeter.replace('K:C\n', ''),
  ]) {
    assert.equal(repairYue2ScoreHeader(missing, { M: '2/4' }), missing);
    assert.equal(classifyYue2Score(missing).verdict, 'runaway');
  }
});

test('auto-replan retains the repaired meter and redraws missing length or key', async t => {
  const { planYue2Jobs } = await import('./generate.js');
  const healthy = `${HEADER}V: Vocal\nCDEF|`;
  let score = healthy;
  let draws = 0;
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request) => {
    const url = new URL(String(input));
    if (url.pathname === '/yue2/props') return Response.json({ max_plan_batch: 1 });
    if (url.pathname === '/yue2/synth') { draws++; return Response.json({ id: 'header-plan' }); }
    assert.equal(url.pathname, '/job');
    return Response.json({ status: 'done', tracks: [{ song: 0, seed: 42, noise_seed: 42,
      variation: 0, abc: draws === 1 ? score : healthy, end_reason: 'completed' }] });
  });
  for (const missingField of ['M', 'L', 'K', 'none']) {
    score = missingField === 'none' ? healthy : healthy.replace(new RegExp(`^${missingField}:.*\\n`, 'm'), '');
    draws = 0;
    const logs: string[] = [];
    const member = {
      job: { status: 'queued', params: { yue2ReplanAttempts: 2, yue2ReplanFlags: false },
        envelope: { backendId: 'yue2', models: {}, options: {} } },
      req: { cot: 'full', style: 'folk', lyrics: 'la', seed: 42 },
      log: (_level: string, line: string) => { logs.push(line); },
    } as unknown as import('./generate.js').Yue2PreparedJob;
    await planYue2Jobs([member]);
    assert.equal(draws, missingField === 'L' || missingField === 'K' ? 2 : 1);
    assert.equal(member.req.abc, missingField === 'M' ? repairYue2ScoreHeader(score, { M: '2/4' }) : healthy);
    assert.equal(logs.filter(line => line.includes('Filled missing score header M:2/4')).length, missingField === 'M' ? 1 : 0);
    if (missingField === 'L' || missingField === 'K') {
      assert.ok(logs.some(line => line.includes(`score header missing ${missingField}:`)));
    }
  }
});

function song(bars: number, vocalEvery: number, sections: string[]): string {
  const lines: string[] = [HEADER];
  let bar = 0;
  const per = Math.round(bars / sections.length);
  for (const section of sections) {
    lines.push(`% ${section}`, 'V: Vocal');
    const chunk: string[] = [];
    for (let i = 0; i < per; i++, bar++) chunk.push(bar % vocalEvery === 0 ? '"C"C4D4E4F4' : 'z16');
    lines.push(chunk.join('|') + '|', 'V: Ins', `Z${per}|`);
  }
  return lines.join('\n');
}

test('a normal verse/chorus sheet is healthy', () => {
  const h = classifyYue2Score(song(120, 2, ['intro', 'verse', 'chorus', 'verse', 'chorus', 'outro']));
  assert.equal(h.verdict, 'healthy');
  assert.equal(h.bars, 120);
  assert.ok(Math.abs(h.vocalShare - 0.5) < 0.05);
  assert.equal(h.estSeconds, 240);
});

test('the same sheet is long, not runaway, when the render hit its cap', () => {
  assert.equal(classifyYue2Score(song(120, 2, ['verse', 'chorus']), 'limit_hit').verdict, 'long');
});

test('hundreds of vocal-less bars are runaway', () => {
  const h = classifyYue2Score(song(200, 1000, ['intro', 'verse']));
  assert.equal(h.verdict, 'runaway');
  assert.ok(h.longestSilentRun >= 64);
});

test('an intro>verse loop of section markers is runaway', () => {
  const loop = Array.from({ length: 12 }, (_, i) => (i % 2 ? 'verse' : 'intro'));
  assert.equal(classifyYue2Score(song(96, 2, loop)).verdict, 'runaway');
});

test('Z-rests count as whole bars and chord symbols are ignored', () => {
  const abc = `${HEADER}% verse\nV: Vocal\n"F#"z16|Z4|"B"c4c4A2c2-"B"c2d2-|\n`;
  const h = classifyYue2Score(abc);
  assert.equal(h.bars, 6);
  assert.equal(h.vocalBars, 1);
});

test('no vocal bars is unknown', () => {
  assert.equal(classifyYue2Score('').verdict, 'unknown');
});

test('bare sole voice and lyric-bearing voice count as vocal without changing named instrumental voice', () => {
  const single = 'X:1\nM:4/4\nQ:1/4=120\n% verse\nV:1\nK:C\nCDEF|\nw:la la la la';
  assert.equal(classifyYue2Score(single).vocalBars, 1);
  assert.equal(hasSoundingVocalBar(single), true);
  assert.equal(scoreBarClock(single).length, 1);
  assert.deepEqual(scoreSections(single), [{ label: 'verse', startBar: 1 }]);
  const duet = 'X:1\nV:1\nK:C\nCDEF|\nw:la la la la\nV:2\nGABc|';
  assert.equal(classifyYue2Score(duet).vocalBars, 1);
  assert.equal(hasSoundingVocalBar(duet), true);
  const instrumental = 'X:1\nV: Vocal\nK:C\nCDEF|\nV: Ins\nGABc|';
  assert.equal(classifyYue2Score(instrumental).vocalBars, 1);
  assert.equal(hasSoundingVocalBar('X:1\nV: Ins\nK:C\nGABc|'), false);
  assert.equal(hasSoundingVocalBar('X:1\nV: Ins\nK:C\nGABc|\nw:la la la la'), false);
});

test('instrumental-only score is accepted only with includeInstrumental', () => {
  const ins = 'X:1\nV: Ins\nK:C\nGABc|';
  assert.equal(hasSoundingVocalBar(ins), false);
  assert.equal(hasSoundingVocalBar(ins, true), true);
  assert.equal(hasSoundingVocalBar('X:1\nV: Ins\nK:C\nzzzz|', true), false);
  // a declared-but-silent Vocal voice still fails even with the flag
  assert.equal(hasSoundingVocalBar('X:1\nV: Vocal\nZ4|\nV: Ins\nC4|', true), false);
});

// Legibility: what a plan the verdict passed can still get wrong.
function sheet(vocalBars: string[], insBars: string[], sections = ['intro', 'verse', 'chorus', 'verse', 'chorus', 'outro']): string {
  const lines: string[] = [HEADER];
  const per = Math.ceil(vocalBars.length / sections.length);
  sections.forEach((section, s) => {
    lines.push(`% ${section}`, 'V: Vocal', vocalBars.slice(s * per, (s + 1) * per).join('|') + '|',
      'V: Ins', insBars.slice(s * per, (s + 1) * per).join('|') + '|');
  });
  return lines.join('\n');
}
const CHORDS = ['"C"', '"F"', '"G"', '"Am"'];
// A tune that never plays the same 4-bar phrase twice: pitch walks with the bar.
const tune = (n: number) => Array.from({ length: n }, (_, i) => `${CHORDS[i % 4]}${'CDEFGABc'[i % 8]}4${'CDEFGABc'[(i * 3) % 8]}4${'CDEFGABc'[(i * 5 + 1) % 8]}8`);

test('a varied sheet raises no legibility flag', () => {
  const h = classifyYue2Score(sheet(tune(96), tune(96)), undefined, '[Intro]\n[Verse 1]\nla\n[Chorus]\nla\n[Verse 2]\nla\n[Chorus]\nla\n[Outro]');
  assert.deepEqual(h.legibility.flags, []);
  assert.equal(h.legibility.lyricSections, 6);
  assert.ok(h.legibility.insLoop.bars < 8);
});

test('a two-bar riff played for the whole sheet is a loop, one chord and one pitch are flagged', () => {
  const ins = Array.from({ length: 96 }, (_, i) => (i % 2 ? '"D#m"d24-d4c4' : '"D#m"d8D4F4d4A4F4d4-'));
  const vocal = Array.from({ length: 96 }, (_, i) => (i % 8 ? '"D#m"z32' : '"D#m"d32'));
  const h = classifyYue2Score(sheet(vocal, ins));
  assert.equal(h.legibility.insLoop.period, 2);
  assert.equal(h.legibility.insLoop.bars, 96);
  assert.match(h.legibility.flags[0], /Ins voice repeats a 2-bar riff for 96 bars/);
  assert.ok(h.legibility.flags.some(f => /1 pitch/.test(f)));
  assert.ok(h.legibility.flags.some(f => /1 chord/.test(f)));
});

test('a plan with fewer sections than the lyric is flagged', () => {
  const h = classifyYue2Score(sheet(tune(48), tune(48), ['verse', 'chorus']), undefined, '[Verse 1]\nla\n[Chorus]\nla\n[Verse 2]\nla\n[Bridge]\nla\n[Chorus]\nla');
  assert.match(h.legibility.flags[0], /2 section\(s\) planned for 5 lyric section tags/);
});

test('plan draws: one per song first, then every slot within each budget', () => {
  assert.deepEqual(yue2PlanDraws([{ used: 0, max: 10 }], 8, true), [0]);
  assert.deepEqual(yue2PlanDraws([{ used: 1, max: 10 }], 8, false), [0, 0, 0, 0, 0, 0, 0, 0]);
  assert.deepEqual(yue2PlanDraws([{ used: 9, max: 10 }], 8, false), [0]);
  assert.deepEqual(yue2PlanDraws([{ used: 0, max: 3 }, { used: 0, max: 3 }], 8, true), [0, 1]);
  assert.deepEqual(yue2PlanDraws([{ used: 1, max: 3 }, { used: 1, max: 10 }], 8, false), [0, 1, 0, 1, 1, 1, 1, 1]);
  assert.deepEqual(yue2PlanDraws([{ used: 0, max: 3 }, { used: 0, max: 3 }, { used: 0, max: 3 }], 2, true), [0, 1]);
});

test('a check the dataset\'s own sheets fail is not held against its plans', () => {
  // A rap album: its sheets carry almost no vocal line, so a faithful plan has none either.
  const rap = yue2StyleNorms([1, 2, 3, 4].map(() => ({ abc: song(160, 200, ['intro', 'verse', 'chorus', 'verse']) })));
  assert.ok(rap.exempt.includes('silence'));
  const plan = song(160, 200, ['intro', 'verse', 'chorus', 'verse']);
  assert.equal(classifyYue2Score(plan).verdict, 'runaway');
  assert.equal(classifyYue2Score(plan, 'eos', undefined, rap).verdict, 'healthy');
  // A sung album keeps the vocal checks.
  const sung = yue2StyleNorms([1, 2, 3].map(() => ({ abc: song(120, 2, ['verse', 'chorus', 'verse', 'chorus']) })));
  assert.ok(!sung.exempt.includes('silence') && !sung.exempt.includes('thin-vocal'));
});

test('hasSoundingScore lets an instrumental cover use Ins while vocal stays strict', () => {
  const silentVocal = 'X:1\nV: Vocal\nZ4|\nV: Ins\nC4|';
  assert.equal(hasSoundingScore(silentVocal), true);       // instrumental render accepts
  assert.equal(hasSoundingVocalBar(silentVocal, true), false); // vocal render / training reject
  assert.equal(hasSoundingScore('X:1\nV: Ins\nK:C\nGABc|'), true); // Ins-only
  assert.equal(hasSoundingScore('X:1\nV: Vocal\nZ4|\nV: Ins\nzzzz|'), false);
});

// #430: an instrumental plan writes rests on Vocal and the tune on Ins.
function instrumentalPlan(bars: number, insPlays: (bar: number) => boolean): string {
  const ins = Array.from({ length: bars }, (_, i) => (insPlays(i) ? `"Em"${['E4G4B4e4', 'B4G4E4G4', 'e4d4B4G4', 'G4A4B4d4'][i % 4]}` : 'z16'));
  return `${HEADER}% intro\nV: Vocal\nZ${bars}|\nV: Ins\n${ins.join('|')}|\n`;
}

test('an instrumental with an empty Vocal staff is judged on what plays, not on the missing singer', () => {
  const abc = instrumentalPlan(200, () => true);
  assert.equal(classifyYue2Score(abc, 'eos', '[Lyrics] text').verdict, 'runaway', 'a vocal song with no singing is still a runaway');
  for (const lyrics of ['', '[Intro]\n[Verse]\n[Outro]']) {
    const h = classifyYue2Score(abc, 'eos', lyrics);
    assert.equal(h.verdict, 'healthy', h.reason);
    assert.equal(h.bars, 200);
    assert.equal(h.vocalBars, 0);
    assert.equal(h.longestSilentRun, 0);
  }
  const silent = classifyYue2Score(instrumentalPlan(200, i => i < 40), 'eos', '');
  assert.equal(silent.verdict, 'runaway');
  assert.match(silent.reason, /160 consecutive bars with nothing playing/);
  // Ins-only scores (no Vocal voice) are measured too, instead of passing as unknown.
  assert.equal(classifyYue2Score(`${HEADER}V: Ins\n${'z16|'.repeat(100)}\n`, 'eos', '').verdict, 'runaway');
});

test('an instrumental plan longer than the render cap is flagged; a vocal one is not', () => {
  const abc = instrumentalPlan(200, () => true); // 200 bars of 4/4 at 120 = 400 s
  const flag = (lyrics: string, maxSeconds?: number) => classifyYue2Score(abc, 'eos', lyrics, null, { maxSeconds }).legibility.flags.filter(f => /render can hold/.test(f));
  assert.equal(flag('', 360).length, 1);
  assert.equal(flag('', 420).length, 0);
  assert.equal(flag('', undefined).length, 0);
  assert.equal(flag('[Verse]\nla la', 360).length, 0);
});

test('a lyric section paired with a section that never sings is flagged', () => {
  const score = (chorus: string) => ['X:1', 'M:4/4', 'L:1/4', 'Q:1/4=120', 'K:C',
    '% Verse 1', 'V: Vocal', 'CDEF|', 'V: Ins', 'CDEF|',
    '% Chorus', 'V: Vocal', `${chorus}|`, 'V: Ins', 'GABc|',
    '% Guitar Solo', 'V: Vocal', 'z4|', 'V: Ins', 'GABc|', ''].join('\n');
  const lyrics = '[Verse 1]\nla la\n[Chorus] oh oh\n[Guitar Solo]\n';
  const flags = (abc: string, words = lyrics) => classifyYue2Score(abc, 'eos', words).legibility.flags;
  assert.deepEqual(flags(score('z4')), ['lyric section(s) with no sung bar: Chorus']);
  assert.deepEqual(flags(score('GABc')), [], 'every worded section sings; the solo may rest');
  assert.deepEqual(flags(score('z4'), lyrics.replace('[Chorus]', '[Hook]')), [], 'labels that do not pair are not judged');
});
