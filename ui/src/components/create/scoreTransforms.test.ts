import assert from 'node:assert/strict';
import test from 'node:test';
import { alignLyrics, lyricAttachments, moveLyric, type LyricMove, requestedScoreKey, shiftToRequestedKey, transposeAbc } from './scoreTransforms';

test('punctuation alone shares a note with a neighbour on its own line', () => {
  const abc = 'X:1\nV:Vocal\nK:C\n% Verse\nV:Vocal\nC D E F G A|\n';
  const result = alignLyrics(abc, '[Verse]\none –\n- two\n7 three');
  assert.equal(result.remaining, 0);
  assert.deepEqual(lyricAttachments(result.abc).map(x => x.text), ['one–', '-two', '7', 'three']);
});

test('omits marked instrumental sections from the missing-words warning', () => {
  const abc = 'X:1\nV:Vocal\nK:C\n% Intro\nV:Vocal\nC D|\n% Verse\nV:Vocal\nE F|\n% Chorus\nV:Vocal\nG A|\n';
  const result = alignLyrics(abc, '[Intro]\n\n[Verse]\none two', [0]);
  assert.deepEqual(result.skipped, ['3. Chorus']);
});

test('transposes accidentals, chords, octave and key with the existing score transposer', () => {
  const score = 'X:1\nM:4/4\nL:1/4\nK:D\n"D7/F#"F =F c B|\n';
  const result = transposeAbc(score, -1);
  assert.match(result, /^K:Db$/m);
  assert.match(result, /"Db7\/F"F _F c B\|/);
});

test('uses captured song key before the caption key', () => {
  assert.equal(requestedScoreKey('G minor', 'piano, key of D minor.'), 'G minor');
  assert.equal(requestedScoreKey('', 'piano, 90 BPM, key of D minor.'), 'D minor');
});

test('aligns each lyric block on vocal notes, skipping rests and ties', () => {
  const abc = 'X:1\nV: Vocal\nV: Ins\nK:C\n% Verse\nV: Vocal\nC2-|C z D E|\nV: Ins\nG4|\n% Chorus\nV: Vocal\nF G|\n';
  const result = alignLyrics(abc, '[Verse]\nWalk-ing home now\n[Chorus]\nSing loud');
  assert.match(result.abc, /C2-\|C z D E\|\nw:Walk- \* ing home/);
  assert.match(result.abc, /F G\|\nw:Sing loud/);
  assert.equal(result.remaining, 1);
  assert.throws(() => alignLyrics(result.abc, '[Verse]\nwords\n[Chorus]\nwords'), /existing w:/);
  const partial = alignLyrics(abc, '[Verse 1] words');
  assert.match(partial.abc, /w:words/);
  assert.deepEqual(partial.skipped, ['2. Chorus']);
});

test('uses inline backing vocals and reports skipped score sections and unmatched lyric tags', () => {
  const abc = 'X:1\nV: Vocal\nK:C\n% Pre-Chorus\nV: Vocal\nA B|\n% Outro\nV: Vocal\nC D E F|\n';
  const lyrics = '[Intro - Instrumental]\n[Bridge]\nFar away\n[Outro - Instrumental] (Sing loud)';
  const result = alignLyrics(abc, lyrics);
  assert.match(result.abc, /C D E F\|\nw:\(Sing loud\) \* \*/);
  assert.doesNotMatch(result.abc, /A B\|\nw:/);
  assert.deepEqual(result.skipped, ['1. Pre-Chorus']);
  assert.deepEqual(result.unmatched, ['2. Bridge']);
  assert.equal(result.remaining, 0);
});

test('keeps repeat blocks in order and leaves a no-op score byte for byte', () => {
  const abc = 'X:1\r\nV: Vocal\r\nK:C\r\n% Chorus\r\nV: Vocal\r\nC D|\r\n% Chorus\r\nV: Vocal\r\nE F|\r\n';
  const result = alignLyrics(abc, '[Chorus]\r\nSing loud\r\n[Chorus]\r\nSing low');
  assert.match(result.abc, /C D\|\r\nw:Sing loud[\s\S]+E F\|\r\nw:Sing low/);
  assert.equal(alignLyrics(abc, '[Verse]\nWords').abc, abc);
  assert.throws(() => alignLyrics(abc, '\nFirst line\n[Chorus]\nNext line'), /Lyric line 2.*First line/);
});

test('requested key uses the shortest shift and refuses a mode change', () => {
  assert.equal(shiftToRequestedKey('K:C\nC|', 'Bb major'), -2);
  assert.equal(shiftToRequestedKey('K:Am\nA|', 'B minor'), 2);
  assert.throws(() => shiftToRequestedKey('K:C\nC|', 'C minor'), /different modes/);
  assert.match(transposeAbc('X:1\nK:C\nB c|', 1), /c d\|/);
});

test('moves lyrics across lines, checks slack and preserves another verse', () => {
  const abc = 'X:1\nV:Vocal\nK:C\n% Verse\nV:Vocal\nC D|\nw:one two\nw:red blue\nE F|\nw:three *\nw:green gold\n';
  const two = lyricAttachments(abc).find(item => item.text === 'two' && item.verse === 0)!;
  const moved = moveLyric(abc, two.char, 0, 1, 'ripple');
  assert.equal(moved.message, undefined);
  assert.match(moved.abc, /w:one \*\nw:red blue\nE F\|\nw:two three\nw:green gold/);
  const shifted = lyricAttachments(moved.abc).find(item => item.text === 'two' && item.verse === 0)!;
  const back = moveLyric(moved.abc, shifted.char, 0, -1, 'ripple');
  assert.equal(back.abc, abc);
  assert.match(moveLyric(abc, two.char, 0, 2, 'ripple').message!, /free notes/);
  assert.match(moveLyric(abc, two.char, 0, 1, 'single').message!, /Occupied/);
});

test('skips rests without consuming a pending skip and refuses unsupported controls', () => {
  const abc = 'X:1\nV:Vocal\nK:C\nV:Vocal\nA z B C D|\nw:la * * da *\n';
  const da = lyricAttachments(abc).find(item => item.text === 'da')!;
  const moved = moveLyric(abc, da.char, 0, 1, 'single');
  assert.equal(moved.message, undefined);
  assert.match(moved.abc, /w:la \* \* \* da/);
  const next = lyricAttachments(moved.abc).find(item => item.text === 'da')!;
  assert.equal(moveLyric(moved.abc, next.char, 0, -1, 'single').abc, abc);
  const unsupported = abc.replace('la * * da *', 'la \\- da');
  const la = lyricAttachments(unsupported)[0];
  assert.match(moveLyric(unsupported, la.char, 0, 1, 'ripple').message!, /unsupported/);
});

test('keeps tied notes outside the index and preserves CRLF', () => {
  const abc = 'X:1\r\nV:Vocal\r\nK:C\r\n% Verse\r\nV:Vocal\r\nC- C D E|\r\nw:one * two *\r\n';
  const two = lyricAttachments(abc).find(item => item.text === 'two')!;
  const moved = moveLyric(abc, two.char, 0, 1, 'single');
  assert.equal(moved.message, undefined);
  assert.match(moved.abc, /w:one \* \* two\r\n/);
  assert.equal(moved.abc.replace(/\r\n/g, '').includes('\n'), false);
});

const verse = (words: string, notes = 'C D E F|G A B c|') => `X:1\nL:1/4\nK:C\n% Verse\nV:Vocal\n${notes}\nw:${words}\n`;
const edit = (abc: string, text: string, delta: number, mode: LyricMove) => {
  const hit = lyricAttachments(abc).find(item => item.text === text && item.verse === 0)!;
  return moveLyric(abc, hit.char, 0, delta, mode);
};

test('stretches a syllable into a melisma and takes it back', () => {
  const abc = verse('one * * two * * * *');
  const once = edit(abc, 'one', 1, 'extend');
  assert.equal(once.abc, verse('one _ * two * * * *'));
  const twice = edit(once.abc, 'one', 1, 'extend');
  assert.equal(twice.abc, verse('one _ _ two * * * *'));
  assert.match(edit(twice.abc, 'one', 1, 'extend').message!, /Occupied/);
  assert.match(edit(twice.abc, 'one', 1, 'single').message!, /melisma/);
  assert.equal(edit(edit(twice.abc, 'one', -1, 'extend').abc, 'one', -1, 'extend').abc, abc);
  assert.equal(edit(twice.abc, 'one', 0, 'join').abc, abc);
  assert.equal(edit(abc, 'one', 2, 'join').abc, twice.abc);
});

test('stacks two syllables on one note with ~, keeping their order', () => {
  const abc = verse('walk- ing * home * * * *');
  const right = edit(abc, 'walk', 1, 'extend');
  assert.equal(right.abc, verse('* walk~ing * home * * * *'));
  const left = edit(abc, 'ing', -1, 'extend');
  assert.equal(left.abc, verse('walk~ing * * home * * * *'));
  assert.equal(lyricAttachments(left.abc)[0].text, 'walk\u00a0ing');
  assert.equal(edit(abc, 'ing', 2, 'join').abc, verse('walk- * * ing~home * * * *'));
  assert.match(edit(abc, 'home', -1, 'extend').message!, /No syllable/);
  assert.match(edit(abc, 'walk', 3, 'join').message!, /Occupied/);
});

test('round-trips a verse with _, * and | and leaves the other verse byte for byte', () => {
  const second = 'w:red * * * blue * * *';
  for (const words of ['la _ * | da _ |', 'la_ * | da', 'la * * | da *', 'la | | * da', 'la|da * *']) {
    const abc = verse(`${words}\n${second}`, 'C D E F|G A B c|d e f g|');
    const moved = edit(abc, 'da', 1, 'ripple');
    assert.equal(moved.message, undefined, words);
    assert.ok(moved.abc.includes(second), words);
    const back = edit(moved.abc, 'da', -1, 'ripple');
    assert.equal(back.message, undefined, words);
    assert.deepEqual(lyricAttachments(back.abc), lyricAttachments(abc), words);
  }
  const abc = verse('la _ * | da _');
  const moved = edit(abc, 'da', 1, 'ripple');
  assert.equal(moved.abc, verse('la _ * | * da _'));
  assert.equal(edit(moved.abc, 'da', -1, 'ripple').abc, abc);
});

test('keeps a melisma over a tie, and refuses one across a rest', () => {
  const tied = verse('la _ da * *', 'C- C D E F|');
  assert.equal(edit(tied, 'da', 1, 'single').abc, verse('la _ * da *', 'C- C D E F|'));
  assert.match(edit(verse('la _ da', 'C z D E|'), 'da', 1, 'ripple').message!, /across a rest/);
});


test('estimates Cyrillic and accented Latin syllables while retaining English splits', () => {
  const abc = 'X:1\nV:Vocal\nK:C\n% Verse\nV:Vocal\nC D E F G A B c|\n';
  for (const [word, count] of [['Добрий', 2], ['господарю', 4], ['моєї', 3], ['МОЄЇ', 3], ['größer', 2], ['être', 1], ['walking', 2]] as const) {
    const result = alignLyrics(abc, `[Verse]\n${word}`);
    const tokens = /^w:(.*)$/m.exec(result.abc)![1].split(' ').filter(x => x !== '*');
    assert.equal(tokens.length, count, word);
    assert.equal(tokens.join('').replaceAll('-', ''), word);
  }
});

test('splits Cyrillic consonants at estimated syllable boundaries', () => {
  const score = 'X:1\nV:Vocal\nK:C\n% Verse\nV:Vocal\nC D E F G A B c|\n';
  for (const [word, expected] of [['Добрий','Доб- рий'], ['вечір','ве- чір'], ['тобі','то- бі'], ['пане','па- не'], ['господарю','гос- по- да- рю'], ['Радуйся','Ра- дуй- ся'], ['земле','зем- ле'], ['Божий','Бо- жий'], ['сьогодні','сьо- год- ні'], ['знайомий','зна- йо- мий'], ["п'ять", "п'ять"], ['walking','walk- ing'], ['ве-чір','ве- чір']]) {
    const line = /^w:(.*)$/m.exec(alignLyrics(score, `[Verse]\n${word}`).abc)![1];
    assert.equal(line.replace(/(?: \*)+$/, ''), expected, word);
  }
});

test('holds nested slurs across source lines and counts overflow', () => {
  const score = 'X:1\nL:1/4\nK:C\n% Verse\nV:Vocal\n(C (D E)|\nF) G A B c|\n';
  const result = alignLyrics(score, '[Verse]\nдо-ре мі фа соль ля сі');
  assert.match(result.abc, /\(C \(D E\)\|\nw:до- _ _\nF\) G A B c\|\nw:_ ре мі фа соль/);
  assert.equal(result.remaining, 2);
});

test('aligns the reported slur and keeps the following syllable after it', () => {
  const score = 'X:1\nL:1/4\nK:C\n% Verse\nV:Vocal\nF2F2 E2E2 (A2GF)E2|\n';
  const result = alignLyrics(score, '[Verse]\nДобрий вечір тобі');
  assert.match(result.abc, /w:Доб- рий ве- чір то- _ _ бі/);
  assert.equal(result.remaining, 0);
});

test('holds a chord slur and allows dragging the following syllable into slack', () => {
  const score = 'X:1\nL:1/4\nK:C\n% Verse\nV:Vocal\n([CE] [DF]) G A B|\n';
  const result = alignLyrics(score, '[Verse]\nla da');
  assert.match(result.abc, /w:la _ da \* \*/);
  const hit = lyricAttachments(result.abc).find(item => item.text === 'da')!;
  const edited = moveLyric(result.abc, hit.char, 0, 1, 'single');
  assert.equal(edited.message, undefined);
  assert.match(edited.abc, /w:la _ \* da/);
});

test('skips tied notes and rests while holding a slur', () => {
  const score = 'X:1\nL:1/4\nK:C\n% Verse\nV:Vocal\n(C- C z D) E|\n';
  const result = alignLyrics(score, '[Verse]\nla da');
  assert.match(result.abc, /w:la \* \* _ da/);
  assert.deepEqual(lyricAttachments(result.abc).map(item => item.text), ['la', 'da']);
});

test('aligns the three reported slurred bars exactly', () => {
  const score = 'X:1\nL:1/8\nM:4/4\nK:A\n% Verse\nV:Vocal\n"F#m"F2F2"E"E2E2"A"(A2GF)E2z2|\n"Bm"B2c2d2d2"C#"(c2B2A2)G2|\n"F#m"A4"E"(B2d2)"A"c4z4|\n';
  const result = alignLyrics(score, '[Verse]\nДобрий вечір тобі, пане господарю. Радуйся! Ой');
  assert.deepEqual(result.abc.match(/^w:.*$/gm), [
    'w:Доб- рий ве- чір то- _ _ бі,',
    'w:па- не гос- по- да- _ _ рю.',
    'w:Ра- дуй- _ ся!',
  ]);
  assert.equal(result.remaining, 1);
});


test('single consonant words share a note without merging other words', () => {
  const score = 'X:1\nV: Vocal\nK:C\n% Verse\nV: Vocal\nC D E F G A B c d e f g|\n';
  for (const [lyrics, expected] of [
    ['небо й земля', 'не- бо йзем- ля'],
    ['в дом', 'вдом'], ['k sun', 'ksun'], ['а і о у I a', 'а і о у I a'],
    ['hmm shh', 'hmm shh'], ['日本語 東京', '日本語 東京'],
    ['й зем-ля', 'йзем- ля'], ['небо в', 'не- бов'],
    ['(в) дом', '(в)дом'], ['1 дом', '1 дом'],
  ]) {
    const result = alignLyrics(score, `[Verse]\n${lyrics}`);
    assert.ok(result.abc.includes(`w:${expected}`), `${lyrics}: ${result.abc}`);
    assert.equal(result.remaining, 0);
  }
  assert.equal(alignLyrics(score.replace('C D E F G A B c d e f g|', 'C D E F|'), '[Verse]\nнебо й земля').remaining, 0);
});
