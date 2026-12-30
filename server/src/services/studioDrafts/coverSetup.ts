// coverSetup.ts — the Cover Studio setup that made a library song, rebuilt as a
// cover draft the studio can open (GET /api/studio-drafts/covers/:songId).
//
// Two records, both captured at render time: the song's generation_params (the
// effective engine request, which wins) and the `cover-render` job that
// produced it (the studio's own choices and Prepare document). Covers older
// than workflow jobs, and saved YuE2 builds, have the first only. A saved cover
// edited after the render is never read.
import fs from 'node:fs';
import type Database from 'better-sqlite3';
import type { StudioDraftBody } from '../../contracts/studioDrafts.js';
import { validDraftField } from '../../contracts/studioDraftFields.js';
import { prepareV2Problem } from '../../contracts/yue2Prepare.js';
import { resolveAudioAsset } from '../assets/audioAssets.js';
import { WorkflowError } from '../workflows/workflowJobs.js';

export interface CoverSetup {
  body: StudioDraftBody;
  /** The source recording is no longer on disk; the rest of the setup is here. */
  sourceMissing: boolean;
  /** The render used a stem mix, which cannot be rebuilt: the whole recording is the source. */
  stemsDropped: boolean;
}

export interface CoverSetupDeps {
  dataDir: string;
  /** The file a source audio URL names. */
  audioPath: (url: string) => string;
}

type Obj = Record<string, any>;
const parse = (text: unknown): Obj => {
  try { const value = JSON.parse(String(text || '{}')); return value && typeof value === 'object' ? value : {}; }
  catch { return {}; }
};
const NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
/** An ACE row holds the key after the pitch shift; the studio wants the source's. */
function unshiftKey(key: unknown, shift: number): string | undefined {
  if (typeof key !== 'string' || !key) return undefined;
  const [note, ...quality] = key.trim().split(/\s+/);
  const index = NOTES.indexOf(note);
  return !shift || index < 0 ? key : [NOTES[((index - shift) % 12 + 12) % 12], ...quality].join(' ');
}

export function coverSetupFromSong(db: Database.Database, songId: string, userId: string, deps: CoverSetupDeps): CoverSetup {
  const song = db.prepare('SELECT title, lyrics, caption, backend, generation_params FROM songs WHERE id = ? AND user_id = ?')
    .get(songId, userId) as Obj | undefined;
  if (!song) throw new WorkflowError(404, 'Song not found');
  const p = parse(song.generation_params);
  if (p.source !== 'cover-studio') throw new WorkflowError(404, 'Cover Studio did not make this song');

  const job = db.prepare(`SELECT j.input FROM workflow_jobs j, json_each(j.result, '$.audio.songIds') s
    WHERE j.user_id = ? AND j.kind = 'cover-render' AND j.status = 'succeeded' AND s.value = ?`)
    .get(userId, songId) as { input: string } | undefined;
  const input: Obj | null = job ? parse(job.input) : null;
  const row = input?.documentId ? db.prepare('SELECT data FROM workflow_documents WHERE id = ? AND user_id = ?')
    .get(input.documentId, userId) as { data: string } | undefined : undefined;
  const doc: Obj = row ? parse(row.data) : {};

  const yc: Obj = p.yue2Cover ?? {}, fc: Obj = p.flashCover ?? {};
  const scoreOnly = yc.sourceKind === 'musicxml';
  const stemsDropped = !!input?.stems;

  // ── Source recording ──
  const url: string = p.sourceAudioUrl || yc.sourceId || fc.sourceId || '';
  // A stem render's URL is the mix; the draft still names the recording.
  const assetRow = (stemsDropped && doc.assetId
    ? db.prepare('SELECT id, url, filename FROM audio_assets WHERE id = ? AND user_id = ?').get(doc.assetId, userId)
    : db.prepare('SELECT id, url, filename FROM audio_assets WHERE url = ? AND user_id = ?').get(url, userId)) as Obj | undefined;
  let assetId = '', sourceUrl = '';
  if (!scoreOnly) {
    if (assetRow) {
      try { resolveAudioAsset(db, assetRow.id, userId, deps.dataDir); assetId = assetRow.id; sourceUrl = assetRow.url; }
      catch (err) { if (!(err instanceof WorkflowError && err.status === 404)) throw err; }
    } else if (url && fs.existsSync(deps.audioPath(url))) sourceUrl = url;
  }
  const sourceMissing = !scoreOnly && !sourceUrl;
  // The draft may have been given another recording since: trust it only for this one.
  const sameSource = scoreOnly || (!!doc.assetId && doc.assetId === assetRow?.id);

  const artist: string = input?.artistName ?? p.sourceArtist ?? '';
  const target: string = input?.targetArtistName ?? (p.artistName && p.artistName !== p.sourceArtist ? p.artistName : '');
  const title: string = input?.title ?? String(song.title || '').replace(` (${artist} Cover)`, '');
  const lyrics: string = input?.lyrics ?? (p.lyrics === '[Instrumental]' ? '' : p.lyrics ?? song.lyrics ?? '');
  const ar: string = input?.controls?.lmAdapterAr ?? p.yue2Pick?.lmAdapterAr ?? '';
  const nar: string = input?.controls?.lmAdapterNar ?? p.yue2Pick?.lmAdapterNar ?? '';
  const c: Obj = input?.controls ?? {
    tempoScale: p.tempoScale, pitchShift: p.pitchShift, audioCoverStrength: p.audioCoverStrength,
    coverNoiseStrength: p.coverNoiseStrength, coverNoiseMethod: p.coverNoiseMethod, sourceLatentUrl: p.sourceLatentUrl,
    vocalLanguage: p.vocalLanguage ?? p.flashPlanLanguage, noFsq: p.taskType === 'cover-nofsq',
    voices: yc.voices, keepChords: p.yue2Cot ? p.yue2Cot === 'full' : yc.keepChords,
    tempoMode: typeof yc.tempo === 'number' ? 'set' : yc.tempo, coverBpm: typeof yc.tempo === 'number' ? yc.tempo : undefined,
    keyShift: yc.keyShift ?? fc.keyShift, vocalOctave: fc.vocalOctave, cfgScale: yc.cfgScale,
    lyricSchedule: p.yue2LyricSchedule, guide: yc.guide, pairMode: ar || nar ? 'pair' : 'base',
  };

  const analysis = input?.analysis ?? (sameSource ? doc.analysis : null)
    // An ACE row's bpm and key are what was asked for, so they give the source's back.
    ?? (p.bpm && p.keyScale && !p.backend
      ? { bpm: Math.round(p.bpm / (p.tempoScale || 1)), key: unshiftKey(p.keyScale, p.pitchShift || 0) } : null);
  const prepare = input?.prepare && !prepareV2Problem(input.prepare) ? input.prepare : undefined;
  const flashScore = !fc.keyShift && !fc.vocalOctave ? fc.score : undefined; // a moved score would move twice
  const abc: string = prepare?.abc ?? p.yue2Abc ?? (sameSource ? doc.approvedAbc : '') ?? flashScore ?? '';

  const fields: Obj = {};
  const set = (key: string, value: unknown) => {
    const name = `cover-studio-${key}`;
    if (value !== undefined && value !== null && validDraftField(name, value)) fields[name] = value;
  };
  set('sourceMode', scoreOnly ? 'musicxml' : 'audio');
  set('sourceAssetId', assetId);
  set('sourceAudioUrl', sourceUrl);
  if (sourceUrl) {
    set('sourceFileName', (sameSource ? doc.sourceLabel : '') || yc.sourceLabel || fc.sourceLabel || assetRow?.filename || title);
    set('metadata', (sameSource ? doc.metadata : null) ?? { artist, title, album: '', duration: null });
  }
  set('analysis', analysis);
  set('songArtist', artist);
  set('songTitle', title);
  set('lyrics', lyrics);
  set('lyricsSource', input?.lyricsSource ?? p.lyricsSource);
  set('coverInstrumental', input?.instrumental ?? p.instrumental ?? false);
  set('artistCaption', input?.caption ?? p.caption ?? p.style ?? song.caption ?? '');

  set('audioCoverStrength', c.audioCoverStrength);
  set('coverNoiseStrength', c.coverNoiseStrength);
  set('coverNoiseMethod', c.coverNoiseMethod);
  set('tempoScale', c.tempoScale);
  set('pitchShift', c.pitchShift);
  set('bpmCorrection', c.bpmCorrection);
  set('bpmOverride', c.bpmOverride);
  set('keyOverride', c.keyOverride);
  set('noFsq', c.noFsq);
  set('coverVocalLanguage', c.vocalLanguage);
  set('sourceLatentUrl', c.sourceLatentUrl);
  set('coverTimbreOverride', c.timbreOverridePath);
  set('coverVoices', c.voices);
  set('keepChords', c.keepChords);
  set('instrumentalMode', p.yue2InstrumentalMode);
  set('coverRenderer', p.yue2Renderer);
  set('coverTempoMode', c.tempoMode);
  set('coverBpm', c.coverBpm);
  const flash = p.backend === 'flash';
  set(flash ? 'flashKeyShift' : 'coverKeyShift', c.keyShift);
  set('flashVocalOctave', c.vocalOctave);
  set('coverCfgScale', c.cfgScale);
  set('coverLyricSchedule', c.lyricSchedule);
  set('captionMode', c.captionMode);
  if (c.guide) set('coverGuide', { ...c.guide, on: true });

  // ── Target artist and adapters ──
  set('yue2Ar', ar);
  set('yue2Nar', nar);
  set('pairMode', c.pairMode === 'pair' ? 'custom' : 'base');
  set('coveringBand', target);
  if (target) {
    const known = db.prepare('SELECT id FROM artists WHERE name = ?').get(target) as { id: number } | undefined;
    set('selectedArtistId', known?.id);
  }
  if (c.presetAdapterPath) {
    set('selectedPreset', { adapter_path: c.presetAdapterPath, reference_track_path: c.presetReferencePath || '' });
  }

  // ── Score ──
  set('leadSheetSource', sameSource ? doc.leadSheetSource : undefined);
  const scoreSource = input?.scoreSource ?? p.scoreSource;
  set('sheetScoreSource', scoreSource === 'dataset-sidecar' ? 'dataset' : scoreSource);
  set('sheetAbc', abc);
  if (prepare) { set('prepareV2', prepare); set('prepareStep', 'ready'); }

  // ── Per-engine extras ──
  set('heartmulaTags', input?.heartmulaTags);
  const seed = Number(p.seed);
  if (Number.isFinite(seed)) {
    if (p.backend === 'heartmula') set('heartmulaSeed', seed);
    if (p.backend === 'sa3') set('sa3Seed', seed);
  }
  if (p.backend === 'sa3') {
    set('sa3Transform', input?.strength ?? c.sa3Transform ?? p.sa3Cover?.transform);
    const adapter: string = input?.adapter ?? c.sa3Adapters ?? p.sa3Cover?.adapters ?? '';
    set('sa3Adapter', adapter.replace(/:[\d.]+$/, ''));
  }
  const m: Obj | undefined = input?.mm3Cover;
  if (m) {
    set('mm3Cover', {
      plank: m.plank ?? '', preparedSourceUrl: m.plank ? sourceUrl : '',
      trimSeconds: m.trimSeconds ? String(m.trimSeconds) : '', arSeed: m.arSeed, mode: m.mode ?? 'pin',
      continueAfter: m.forceContinue === true, seed: Number.isFinite(seed) ? seed : -1,
      // The inverse of the studio's match slider: bias = 10^(3 * match / 100).
      match: m.forceBias ? Math.round(Math.log10(m.forceBias) * 100 / 3) : 100,
      ...Object.fromEntries(['strength', 'candidates', 'stateFix', 'weight', 'blend']
        .filter(key => m[key] !== undefined).map(key => [key, m[key]])),
    });
  }

  const backendId: string = p.backend ?? song.backend ?? input?.expectedBackend ?? 'ace';
  return {
    body: { studio: 'cover', backendId, ...(assetId ? { sourceAssetId: assetId } : {}), fields },
    sourceMissing, stemsDropped,
  };
}
