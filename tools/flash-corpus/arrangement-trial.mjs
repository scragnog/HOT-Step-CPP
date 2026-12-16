import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { PERSISTENCE_SCRIPT } from '../listening-save.mjs';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));
const VOCABULARY = new URL('../../server/src/data/flash-arrangement-notes.json', import.meta.url);
const GAP_SECONDS = 4;
const SNAP_SECONDS = 0.5;
const SAMPLE_RATE = 8000;
const VOCAL_FLOOR_DBFS = -60;
const VOCAL_FLOOR_RELATIVE_DB = -36;
const BYTES_PER_SECOND = SAMPLE_RATE * 2 * 4; // Stereo f32le.
const USAGE = [
  'Usage: node tools/flash-corpus/arrangement-trial.mjs <local-config.json>',
  'Keep the config outside the listening sheet. It is the key for the song numbers.',
  'Use one entry per album. Each entry names a YuE2 manifest and its exact sources[].name.',
  'Set beats to an existing ace-midi --beats-out JSON if available.',
  'Use absolute paths or paths relative to the working directory.',
  JSON.stringify({
    study: '2026-12-16-flash-arrangement-notes',
    models: '<Flamingo model directory>',
    songs: [{ manifest: '<dataset>/yue2-latents/yue2_preprocess.json', name: '<song filename>' }],
  }, null, 2),
  'Optional config keys: captioner, ffmpeg. Defaults are the Release ace-caption and ffmpeg on PATH.',
].join('\n');

const readJson = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const writeJson = (file, value) => fs.writeFileSync(file, JSON.stringify(value, null, 2) + '\n');
const round = number => Number(number.toFixed(3));
const db = rms => 20 * Math.log10(Math.max(rms, 1e-6));

export function readCursor(buffer, lyrics) {
  const length = [...lyrics].length;
  if (!buffer.length || buffer.length % 20) throw new Error('Expected five f32 columns per cursor row');
  const words = [];
  for (let offset = 0; offset < buffer.length; offset += 20) {
    const start = buffer.readFloatLE(offset);
    const end = buffer.readFloatLE(offset + 4);
    const from = buffer.readFloatLE(offset + 12);
    const to = buffer.readFloatLE(offset + 16);
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start ||
        !Number.isInteger(from) || !Number.isInteger(to) || from < 0 || to <= from || to > length ||
        (words.length && (from < words.at(-1).to || start < words.at(-1).start))) {
      throw new Error('Cursor spans do not match the timings or manifest lyric offsets');
    }
    words.push({ start, end, from, to });
  }
  return words;
}

function lyricSections(lyrics) {
  // Only pass known section names to the captioner and the listening sheet.
  const tags = /^[ \t]*\[([^\]\r\n]+)\]/gm;
  const sectionNames = /\b(?:pre[ -]chorus|post[ -]chorus|intro|outro|verse|chorus|refrain|hook|bridge|breakdown|drop|interlude|(?:guitar |instrumental )?solo|instrumental(?: break)?)(?:\s+\d{1,2})?\b/i;
  const sections = [];
  for (const tag of lyrics.matchAll(tags)) {
    const name = tag[1].split(/\s+[-–—]\s+/)[0];
    const label = (name.match(/\b(?:intro|outro)\b/i) ?? name.match(sectionNames))?.[0];
    if (!label) continue;
    sections.push({
      section: label.toLowerCase().replace(/\b[a-z]/g, char => char.toUpperCase()),
      from: [...lyrics.slice(0, tag.index)].length,
      content: [...lyrics.slice(0, tag.index + tag[0].length)].length,
    });
  }
  return sections;
}

export function timedSections(lyrics, words, duration, downbeats = []) {
  const tags = lyricSections(lyrics);
  if (!tags.length) throw new Error('No recognized section tags in the aligned lyrics');
  const regions = [{ section: 'Verse', from: 0, content: 0 }, ...tags].map((tag, index, all) => ({
    ...tag,
    words: words.filter(word => word.from >= tag.content && word.to <= (all[index + 1]?.from ?? Infinity)),
  }));
  const timed = regions.filter(region => region.words.length);
  if (!timed.length || timed.every(region => region === regions[0])) {
    throw new Error('No aligned words in the tagged sections');
  }

  const first = timed[0].words[0].start;
  const boundaries = [{ section: timed[0].section, start: 0 }];
  const gapLabel = (between, fallback) => between.find(tag =>
    /^(?:Intro|Outro|.*Solo|Instrumental.*|Interlude|Breakdown)$/i.test(tag.section))?.section ?? fallback;

  if (first > GAP_SECONDS) {
    boundaries[0].section = gapLabel(regions.slice(0, regions.indexOf(timed[0])), 'Intro');
    boundaries.push({ section: timed[0].section, start: first });
  }
  for (let i = 1; i < timed.length; i++) {
    const previous = timed[i - 1];
    const current = timed[i];
    const end = previous.words.at(-1).end;
    const start = current.words[0].start;
    if (start - end > GAP_SECONDS) {
      boundaries.push({
        section: gapLabel(regions.slice(regions.indexOf(previous) + 1, regions.indexOf(current)), 'Instrumental'),
        start: end,
      });
    }
    boundaries.push({ section: current.section, start });
  }
  const last = timed.at(-1);
  const lastEnd = last.words.at(-1).end;
  if (duration - lastEnd > GAP_SECONDS) {
    boundaries.push({ section: gapLabel(regions.slice(regions.indexOf(last) + 1), 'Outro'), start: lastEnd });
  }

  for (let i = 1; i < boundaries.length; i++) {
    const point = boundaries[i].start;
    const next = boundaries[i + 1]?.start ?? duration;
    let closest = point;
    let distance = SNAP_SECONDS;
    for (const beat of downbeats) {
      if (beat <= boundaries[i - 1].start || beat >= next || Math.abs(beat - point) >= distance) continue;
      closest = beat;
      distance = Math.abs(beat - point);
    }
    boundaries[i].start = closest;
  }
  return boundaries.map(({ section, start }, i) => {
    const end = boundaries[i + 1]?.start ?? duration;
    if (end <= start || end > duration) throw new Error('Section timings do not fit the mix');
    return { section, start, end };
  });
}

function rms(pcm, start, end) {
  const first = Math.round(start * SAMPLE_RATE) * 8;
  const last = Math.min(pcm.length, Math.round(end * SAMPLE_RATE) * 8);
  let squares = 0;
  for (let i = first; i < last; i += 4) squares += pcm.readFloatLE(i) ** 2;
  return last > first ? Math.sqrt(squares / ((last - first) / 4)) : 0;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function scoreSections(sections, mix, vocals) {
  const duration = mix.length / BYTES_PER_SECOND;
  const baseline = db(median(Array.from({ length: Math.ceil(duration) }, (_, second) =>
    rms(mix, second, second + 1))));
  const scored = sections.map(section => {
    const { start, end } = section;
    const mixDb = db(rms(mix, start, end));
    const vocalsDb = db(rms(vocals, start, end));
    const third = (end - start) / 3;
    const levels = [0, 1, 2].map(i => db(rms(mix, start + i * third, start + (i + 1) * third)));
    return {
      ...section, mixDb, vocalsDb, relativeDb: mixDb - baseline,
      vocalsPresent: vocalsDb >= VOCAL_FLOOR_DBFS && vocalsDb - mixDb >= VOCAL_FLOOR_RELATIVE_DB,
      build: levels[0] <= levels[1] && levels[1] <= levels[2] && levels[2] - levels[0] >= 3,
      fade: levels[0] >= levels[1] && levels[1] >= levels[2] && levels[0] - levels[2] >= 3,
    };
  });
  const peak = Math.max(...scored.map(section => section.mixDb));
  const chorus = /^(?:Chorus|Refrain|Hook)(?: \d+)?$/i;
  const chorusPeak = Math.max(...scored.filter(section => chorus.test(section.section)).map(section => section.mixDb));
  return scored.map(section => ({
    ...section,
    biggest: section.mixDb >= peak - 1 && section.relativeDb >= 1,
    biggestChorus: chorus.test(section.section) && section.mixDb >= chorusPeak - 1 && section.relativeDb >= 1,
  }));
}

export function closedVocabulary(entries) {
  const counts = new Map();
  for (const { part, count } of entries) counts.set(part, (counts.get(part) ?? 0) + count);
  return [...counts].filter(([, count]) => count >= 8)
    .sort(([a, countA], [b, countB]) => countB - countA || a.localeCompare(b, 'en'))
    .map(([part]) => part);
}

export function filterCaption(text, vocabulary, facts) {
  const response = text.trim();
  const requested = !response || /^none$/i.test(response) ? [] : response.split(/[,;\n]/).map(part => part.trim());
  const canonical = new Map(vocabulary.map(part => [part.toLowerCase(), part]));
  const matched = requested.map(part => canonical.get(part.toLowerCase()));
  const parts = [...new Set(matched.filter(Boolean))];
  const allowed = part => {
    if (/\b(?:vocals?|harmonies|male lead|female lead)\b/i.test(part) && !facts.vocalsPresent) return false;
    if (/^(?:sparse|stripped back)$/i.test(part)) return facts.relativeDb <= -3;
    if (/^build$/i.test(part)) return facts.build;
    if (/^(?:gentle )?fade$/i.test(part)) return facts.fade;
    if (/^biggest$/i.test(part)) return facts.biggest;
    if (/^biggest chorus$/i.test(part)) return facts.biggestChorus;
    return true;
  };
  return {
    compliant: !!response && matched.every(Boolean) && parts.length === requested.length && requested.length <= 3,
    outsideVocabulary: matched.filter(part => !part).length,
    parts: parts.filter(allowed).slice(0, 3),
  };
}

function runCommand(exe, args, options) {
  return execFileSync(exe, args, { windowsHide: true, timeout: 120_000, ...options });
}

export function analyzeSong(song, ffmpeg = 'ffmpeg', run = runCommand) {
  const base = path.dirname(path.resolve(song.manifest));
  const { sources } = readJson(song.manifest);
  const matching = sources.filter(source => source.name === song.name);
  if (matching.length !== 1 || !matching[0].cursor_words || !matching[0].lyrics) {
    throw new Error('Select a unique manifest source with lyrics and cursor_words');
  }
  const row = matching[0];
  const stem = path.parse(row.name).name.replace(/[. ]+$/, '') || '_';
  const audio = path.resolve(base, row.source);
  const stems = path.join(base, '..', 'yue2-stems', stem);
  const vocalPath = path.join(stems, 'vocals.wav');
  const hasStem = fs.existsSync(vocalPath);
  const noVocals = fs.existsSync(path.join(stems, 'no-vocals'));
  if (!hasStem && !noVocals) throw new Error('YuE2 vocal stem is missing');
  const decode = file => run(ffmpeg, [
    '-nostdin', '-v', 'error', '-xerror', '-i', file, '-map', '0:a:0', '-ac', '2', '-ar', String(SAMPLE_RATE),
    '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1',
  ], { maxBuffer: 128 * 1024 * 1024 });
  const mix = decode(audio);
  if (!mix.length) throw new Error('The mix decoded to zero samples');
  const duration = mix.length / BYTES_PER_SECOND;
  const words = readCursor(fs.readFileSync(path.resolve(base, row.cursor_words)), row.lyrics);
  const downbeats = song.beats ? readJson(song.beats).tracked_downbeats : [];
  if (!Array.isArray(downbeats) || downbeats.some(beat => !Number.isFinite(beat))) {
    throw new Error('Expected tracked_downbeats from ace-midi --beats-out');
  }
  const sections = timedSections(row.lyrics, words, duration, downbeats);
  const vocals = hasStem ? decode(vocalPath) : Buffer.alloc(0);
  if (hasStem && !vocals.length) throw new Error('YuE2 vocal stem decoded to zero samples');
  return { audio, sections: scoreSections(sections, mix, vocals), hasDownbeats: downbeats.length > 0 };
}

export function runTrial(config, run = runCommand) {
  const { study, models, songs, ffmpeg = 'ffmpeg' } = config;
  const captioner = config.captioner ?? path.join(ROOT, 'engine/build/Release',
    process.platform === 'win32' ? 'ace-caption.exe' : 'ace-caption');
  if (!/^\d{4}-\d{2}-\d{2}-flash-arrangement-notes(?:-[a-z0-9-]+)?$/.test(study) ||
      !models || !Array.isArray(songs) || !songs.length) throw new Error(USAGE);
  const manifests = songs.map(song => fs.realpathSync(song.manifest).toLowerCase());
  if (new Set(manifests).size !== songs.length) throw new Error('Choose one song per YuE2 dataset');

  const vocabulary = closedVocabulary(readJson(VOCABULARY));
  const analyzed = songs.map(song => analyzeSong(song, ffmpeg, run));
  const out = path.join(ROOT, '_experiments/_LISTENING', study);
  if (/[\t\r\n]/.test(out)) throw new Error('The batch path must fit on one TSV line');
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.mkdirSync(out);
  fs.mkdirSync(path.join(out, 'captions'));

  const rows = [];
  for (const [songIndex, { audio, sections }] of analyzed.entries()) {
    for (const [index, facts] of sections.entries()) {
      const song = songIndex + 1;
      const id = 's' + song + '-' + String(index + 1).padStart(2, '0');
      const file = id + '.wav';
      run(ffmpeg, ['-nostdin', '-v', 'error', '-xerror', '-ss', String(facts.start), '-i', audio, '-t',
        String(facts.end - facts.start), '-map', '0:a:0', '-c:a', 'pcm_s16le', path.join(out, file)]);
      rows.push({ id, song, file, facts });
    }
  }
  const prompt = path.join(out, 'captions', 'prompt.txt');
  fs.writeFileSync(prompt, [
    'Listen to the audio clip. Choose one to three arrangement descriptions you can hear.',
    'Reply with the exact descriptions separated by commas. Reply NONE if none fit.',
    'Allowed descriptions: ' + vocabulary.join(' | '),
  ].join('\n'));
  const captionPath = ({ id }) => path.join(out, 'captions', id + '.txt');
  const list = path.join(out, 'captions', 'clips.tsv');
  fs.writeFileSync(list, rows.map(row => [path.join(out, row.file), captionPath(row),
    'Section: ' + row.facts.section].join('\t')).join('\n') + '\n');
  const started = performance.now();
  run(captioner, ['--family', 'flamingo', '--models', path.resolve(models), '--src-list', list,
    '--mode', 'prose', '--prompt-file', prompt, '--max-tokens', '96', '--temperature', '0', '--seed', '1'],
  { timeout: 600_000, stdio: ['ignore', 'inherit', 'inherit'] });
  const wallSeconds = (performance.now() - started) / 1000;
  const captions = rows.map(row => filterCaption(fs.readFileSync(captionPath(row), 'utf8'), vocabulary, row.facts));
  const report = {
    clips: rows.length,
    captionerSeconds: round(wallSeconds),
    secondsPerClip: round(wallSeconds / rows.length),
    compliantClips: captions.filter(result => result.compliant).length,
    outsideVocabulary: captions.reduce((total, result) => total + result.outsideVocabulary, 0),
    songsWithDownbeats: analyzed.filter(song => song.hasDownbeats).length,
  };
  writeJson(path.join(out, 'captions', 'report.json'), {
    ...report,
    sections: rows.map(({ id, facts }, i) => ({ id, ...facts, ...captions[i] })),
  });
  const studyData = {
    id: study, title: 'Flash arrangement notes',
    tracks: rows.map(({ id, song, file, facts }, i) => ({
      id, song, file, section: facts.section, start: round(facts.start), end: round(facts.end),
      parts: captions[i].parts,
    })),
  };
  writeJson(path.join(out, 'study.json'), studyData);
  writeJson(path.join(out, 'scores.json'), { scores: {} });
  fs.writeFileSync(path.join(out, 'index.html'), sheetHtml(studyData));
  return { path: path.relative(ROOT, out), ...report };
}

function sheetHtml(study) {
  const data = JSON.stringify(study).replaceAll('<', '\\u003c');
  return [
    '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
    '<title>Flash arrangement notes</title><style>',
    ':root{color-scheme:light dark}body{font:1rem/1.5 system-ui;max-width:50rem;margin:2rem auto;padding:0 1rem}',
    'section{border-top:1px solid GrayText;padding:0.75rem 0}h2{font-size:1.1rem;margin:0 0 0.5rem}',
    'audio{width:min(100%,24rem)}label{display:flex;justify-content:space-between;gap:1rem;max-width:23rem;margin:0.5rem 0}',
    'button,select{font:inherit}</style><h1>Flash arrangement notes</h1>',
    '<p>Play each clip. Mark each proposed part Present or Absent. Leave it unscored if you are unsure.</p>',
    '<button id="connect">Save scores to a file…</button> <button id="export">Export scores</button>',
    '<p id="status" role="status"></p><main id="tracks"></main><script>',
    'const STUDY = ' + data + ';',
    'const LS = "listening:" + STUDY.id, scores = {}, controls = []; let fileHandle;',
    'const snapshot = () => ({scores});',
    'function say(text) { document.getElementById("status").textContent = text; }',
    'function el(tag, attrs, ...kids) {',
    '  const node = document.createElement(tag);',
    '  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);',
    '  node.append(...kids); return node;',
    '}',
    'function merge(data) {',
    '  for (const {id, parts} of STUDY.tracks) {',
    '    for (const part of parts) {',
    '      const value = data?.scores?.[id]?.[part];',
    '      if (["present", "absent", ""].includes(value) && !(part in (scores[id] ?? {}))) {',
    '        (scores[id] ??= {})[part] = value;',
    '      }',
    '    }',
    '  }',
    '}',
    'function render() {',
    '  for (const {id, part, select} of controls) select.value = scores[id]?.[part] ?? "";',
    '}',
    'for (const {id, song, file, section, start, end, parts} of STUDY.tracks) {',
    '  const row = el("section", {}, el("h2", {}, "Song " + song + " · " + section +',
    '    " · " + start.toFixed(1) + " to " + end.toFixed(1) + " s"),',
    '    el("audio", {controls: "", preload: "none", src: file}),',
    '    el("p", {}, parts.length ? "[" + section + " - " + parts.join(", ") + "]" : "No proposed parts"));',
    '  for (const part of parts) {',
    '    const select = el("select", {}, el("option", {value: ""}, "Unscored"),',
    '      el("option", {value: "present"}, "Present"), el("option", {value: "absent"}, "Absent"));',
    '    select.onchange = () => { (scores[id] ??= {})[part] = select.value; persist(); };',
    '    controls.push({id, part, select}); row.append(el("label", {}, part, select));',
    '  }',
    '  document.getElementById("tracks").append(row);',
    '}',
    PERSISTENCE_SCRIPT,
    'render();</script></html>',
  ].join('\n');
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (process.argv[2] === '--help') console.log(USAGE);
  else {
    try {
      if (process.argv.length !== 3) throw new Error(USAGE);
      console.log(JSON.stringify(runTrial(readJson(process.argv[2])), null, 2));
    } catch (error) {
      console.error(error.message);
      process.exitCode = 1;
    }
  }
}
