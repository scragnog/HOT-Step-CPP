import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// #438: a label job with a LOCAL captioner + local lyrics must commit captions
// while the lyrics batch is still queued behind the caption batch, and the late
// lyrics fill must never overwrite lyrics the user edited in the meantime.
//
// The scratch environment is set BEFORE anything imports config, so the label
// job runs against a fake ace-caption that keeps the real CLI's output
// contract (one "[MOSS] <mode> -> <file> (Ns)" line per written file on
// stderr), letting the REAL batch queue, Pass-B lane and sidecar writes run.

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'label-lyrics-'));
const dataDir = path.join(root, 'data');
const audioDir = path.join(root, 'audio');
const fakeDir = path.join(root, 'fake');
const modelsDir = path.join(root, 'models');
const marker = path.join(root, 'batches.log');
fs.mkdirSync(dataDir, { recursive: true });
fs.mkdirSync(audioDir, { recursive: true });
fs.mkdirSync(fakeDir, { recursive: true });
// resolveMossPaths only checks the binary and the weight files' existence.
for (const m of ['moss', 'flamingo']) {
  fs.mkdirSync(path.join(modelsDir, m), { recursive: true });
  fs.writeFileSync(path.join(modelsDir, m, `${m}-lm-q8_0.gguf`), '');
  fs.writeFileSync(path.join(modelsDir, m, `${m}-aud-f16.gguf`), '');
}
process.env.DATA_DIR = dataDir;
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.ACESTEPCPP_EXE = path.join(fakeDir, 'ace-server');
process.env.ACESTEPCPP_MODELS = modelsDir;
process.env.FAKE_MARKER = marker;
// Generous per-track delays: the caption batch stays the job's longest phase,
// so the test can observe commits while the lyrics batch has not started.
process.env.FAKE_CAPTION_DELAY_MS = '1000';
process.env.FAKE_LYRICS_DELAY_MS = '30';

const fakeExe = path.join(fakeDir, 'ace-caption');
fs.writeFileSync(fakeExe, `#!/bin/bash
# Fake ace-caption — same output contract runMossBatch watches.
family=moss
modes=prose
src_list=
src_audio=
out=
while [ $# -gt 0 ]; do
  case "$1" in
    --family) family="$2"; shift 2 ;;
    --mode) modes="$2"; shift 2 ;;
    --src-list) src_list="$2"; shift 2 ;;
    --src-audio) src_audio="$2"; shift 2 ;;
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
echo "$family started" >> "$FAKE_MARKER"
if [ "$family" = "flamingo" ]; then delay="\${FAKE_LYRICS_DELAY_MS:-30}"; else delay="\${FAKE_CAPTION_DELAY_MS:-600}"; fi
pause() { sleep "$((delay / 1000)).$(printf '%03d' $((delay % 1000)))"; }
# The progress parser only matches the CLI's UPPERCASE tags.
if [ "$family" = "flamingo" ]; then tag="Flamingo"; else tag="MOSS"; fi
IFS=',' read -ra MODES <<< "$modes"
if [ -n "$src_list" ]; then
  # Batch mode: list.txt lines are "<audio><TAB><base>[<TAB><hint>]"
  while IFS=$'\\t' read -r audio base hint || [ -n "$audio" ]; do
    [ -n "$audio" ] || continue
    pause
    for mode in "\${MODES[@]}"; do
      printf 'fake %s %s text\\n' "$family" "$mode" > "$base.$mode.txt"
      printf '[%s] %s -> %s.%s.txt (0.1s)\\n' "$tag" "$mode" "$base" "$mode" >&2
    done
  done < "$src_list"
elif [ -n "$src_audio" ]; then
  # Single-track mode: one mode writes the bare -o path, several get infixes.
  if [ "\${#MODES[@]}" -eq 1 ]; then
    mode="\${MODES[0]}"
    printf 'fake %s %s text\\n' "$family" "$mode" > "$out"
    printf '[%s] %s -> %s (0.1s)\\n' "$tag" "$mode" "$out" >&2
  else
    for mode in "\${MODES[@]}"; do
      printf 'fake %s %s text\\n' "$family" "$mode" > "$out.$mode.txt"
      printf '[%s] %s -> %s.%s.txt (0.1s)\\n' "$tag" "$mode" "$out" "$mode" >&2
    done
  fi
fi
`);
fs.chmodSync(fakeExe, 0o755);

/** Minimal valid WAV: 0.5 s of 16-bit PCM silence, 44.1 kHz mono. */
function writeWav(file: string): void {
  const sr = 44100;
  const data = Buffer.alloc(Math.floor(sr * 0.5) * 2);
  const header = Buffer.alloc(44);
  header.write('RIFF', 0); header.writeUInt32LE(36 + data.length, 4); header.write('WAVE', 8);
  header.write('fmt ', 12); header.writeUInt32LE(16, 16); header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22); header.writeUInt32LE(sr, 24); header.writeUInt32LE(sr * 2, 28);
  header.writeUInt16LE(2, 32); header.writeUInt16LE(16, 34);
  header.write('data', 36); header.writeUInt32LE(data.length, 40);
  fs.writeFileSync(file, Buffer.concat([header, data]));
}

test.after(() => fs.rmSync(root, { recursive: true, force: true }));

test('a local captioner + local lyrics commit before the lyrics batch starts, and the late fill never overwrites a user edit', async () => {
  const q = await import('./labelingQueue.js');
  const repo = await import('./datasetsRepo.js');
  const { initDb } = await import('../../db/database.js');
  const { buildSamples } = await import('./datasetScan.js');
  const { writeSidecar } = await import('./sidecarIO.js');
  const { readLabel } = await import('./labelStore.js');
  initDb();

  const tracks = ['alpha.wav', 'beta.wav', 'gamma.wav', 'delta.wav'];
  for (const t of tracks) writeWav(path.join(audioDir, t));
  repo.insertDataset({
    id: 'lyrics-ds', slug: 'lyrics-ds', name: 'lyrics-ds', sourceDir: audioDir,
    recursive: false, customTag: '', tagPosition: 'prepend', genreRatio: 0,
    defaultArtist: '', defaultAlbum: '', defaultGenre: '', defaultLanguage: 'en',
    sampleCount: tracks.length, labeledCount: 0, excludedCount: 0, status: 'draft',
    builtAt: '', datasetJsonPath: '', albumName: '',
    createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(),
  });
  const ds = repo.getDataset('lyrics-ds')!;
  const samples = await buildSamples(ds, { withDuration: false });
  assert.equal(samples.length, tracks.length);
  const byName = new Map(samples.map(s => [path.basename(s.audioPath), s]));

  const job = q.startLabelJob('lyrics-ds', samples.map(s => s.sampleId), {
    useEssentia: false,     // skip beat_this/Essentia entirely
    keySource: 'essentia',  // (and with useEssentia off, no SheetSage2 lane)
    useGenius: false,
    localLyrics: true,      // the default that stalls (#438)
    useCaption: true,
    caption: { provider: 'moss' },  // LOCAL captioner: the stall's precondition
  });

  const markerText = () => { try { return fs.readFileSync(marker, 'utf8'); } catch { return ''; } };
  const waitFor = async (cond: () => boolean, what: string, timeoutMs = 60000): Promise<void> => {
    const t0 = Date.now();
    while (!cond()) {
      if (Date.now() - t0 > timeoutMs) throw new Error(`timeout waiting for ${what}`);
      await new Promise(r => setTimeout(r, 25));
    }
  };

  await waitFor(() => markerText().includes('moss started'), 'the caption batch to start', 15000);

  // The stall (#438): the first track must commit while the lyrics batch —
  // queued BEHIND the caption batch on the one GPU queue — has not started.
  await waitFor(() => (q.getJob(job.id)?.done ?? 0) >= 1, 'the first commit', 30000);
  assert.ok(!markerText().includes('flamingo started'),
    'the lyrics batch must not start before the first caption commits');

  // A user edit lands between the commit and the late fill: it must survive.
  await waitFor(() => (q.getJob(job.id)?.done ?? 0) >= 2, 'the second commit', 30000);
  const betaSidecar = path.join(audioDir, 'beta.txt');
  await writeSidecar(betaSidecar, { lyrics: 'hand written lyrics' });

  // The job finishes on captions alone — the lyrics batch is still to come.
  await waitFor(() => ['done', 'failed'].includes(q.getJob(job.id)?.status ?? ''), 'the job to finish');
  const fin = q.getJob(job.id)!;
  assert.deepEqual([fin.status, fin.done, fin.failed], ['done', tracks.length, 0]);
  await waitFor(() => markerText().includes('flamingo started'), 'the lyrics batch to start');

  // The late fill lands the transcripts everywhere except the user's edit.
  const sidecarText = (f: string) => { try { return fs.readFileSync(f, 'utf8'); } catch { return ''; } };
  await waitFor(() => tracks.every(t =>
    path.basename(t, '.wav') === 'beta'
      ? sidecarText(path.join(audioDir, 'beta.txt')).includes('hand written lyrics')
      : sidecarText(path.join(audioDir, `${path.basename(t, '.wav')}.txt`)).includes('fake flamingo lyrics text')
  ), 'the late lyrics fills');

  // Captions were committed with the fills' lyrics, and the provenance says so.
  const alphaRec = readLabel('lyrics-ds', byName.get('alpha.wav')!.sampleId);
  assert.ok(sidecarText(path.join(audioDir, 'alpha.txt')).includes('fake moss prose text'),
    'the MOSS caption must be in the sidecar');
  assert.equal(alphaRec?.sources?.lyrics, 'flamingo', 'the late fill records its provenance');
  assert.equal(alphaRec?.sources?.caption, 'llm');

  // Edit-safety: beta keeps the user's lyrics, and its record stays without one.
  const betaText = sidecarText(betaSidecar);
  assert.ok(betaText.includes('hand written lyrics'), 'the user edit must survive the late fill');
  assert.ok(!betaText.includes('fake flamingo lyrics text'), 'the late fill must not overwrite the user edit');
  const betaRec = readLabel('lyrics-ds', byName.get('beta.wav')!.sampleId);
  assert.ok(!betaRec?.sources?.lyrics, 'a skipped fill records no lyrics provenance');
});