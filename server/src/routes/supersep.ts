// supersep.ts — SuperSep stem separation route (proxy to ace-server)
//
// Routes:
//   POST /api/supersep/separate — start separation (reads file from disk)
//   GET  /api/supersep/:jobId/progress — poll job progress
//   GET  /api/supersep/:jobId/result — get stem list metadata
//   GET  /api/supersep/:jobId/stem/:index — download individual stem WAV
//   POST /api/supersep/recombine — remix stems with volume/mute controls

import { Router } from 'express';
import { config } from '../config.js';
import { ensureEngineFormat } from '../services/audioConvert.js';
import path from 'path';
import { supersepRecombineRequestSchema, supersepSeparateRequestSchema } from '../contracts/stemSeparation.js';

const router = Router();

const ACE_URL = config.aceServer.url;

/** Engine job ids and stem indexes are opaque tokens that go straight into an
 *  ace-server URL, so only URL-safe characters are accepted. */
const JOB_ID = /^[A-Za-z0-9_-]{1,64}$/;
const STEM_INDEX = /^\d{1,3}$/;
const MAX_LEVEL = 5;

/** The param when it matches, else null (the caller answers 400). */
function token(pattern: RegExp, raw: string): string | null {
  return pattern.test(raw) ? raw : null;
}

// POST /api/supersep/separate
// Body (JSON): { audioUrl: "/references/uuid.flac" }
// Query: level=0..5 (BASIC/VOCAL_SPLIT/FULL/MAXIMUM/VOCALS_ONLY/STABLESTEP)
//        4 = 2-stem via the 6-stem BS-RoFormer (instrumental = mix − vocals)
//        5 = 2-stem via the dual BS-Roformer-Leap Xe models (both stems neural)
//        See SuperSepLevel in engine/src/supersep.h.
// Reads the file from disk, converts non-WAV/MP3 to WAV, forwards to ace-server.
router.post('/separate', async (req, res) => {
  try {
    const rawLevel = req.query.level ?? '0';
    const level = typeof rawLevel === 'string' && /^\d{1,2}$/.test(rawLevel) ? Number(rawLevel) : NaN;
    if (!Number.isInteger(level) || level < 0 || level > MAX_LEVEL) {
      return res.status(400).json({ error: `level must be an integer from 0 to ${MAX_LEVEL}` });
    }
    const parsed = supersepSeparateRequestSchema.safeParse(req.body);
    if (!parsed.success) {
      return res.status(400).json({ error: 'audioUrl required in request body' });
    }
    const { audioUrl } = parsed.data;

    // Resolve server-side file path from URL
    // audioUrl is like "/references/uuid.flac" → data/references/uuid.flac
    const basename = path.basename(audioUrl);
    let filePath: string;
    if (audioUrl.startsWith('/references/')) {
      filePath = path.join(config.data.dir, 'references', basename);
    } else if (audioUrl.startsWith('/audio/')) {
      filePath = path.join(config.data.audioDir, basename);
    } else {
      // Fallback: try in references
      filePath = path.join(config.data.dir, 'references', basename);
    }

    console.log(`[SuperSep] separate: level=${level}, file=${filePath}`);

    // Read and convert to engine-compatible format (WAV/MP3)
    let audioBody: Buffer;
    try {
      audioBody = ensureEngineFormat(filePath);
    } catch (err: any) {
      console.error(`[SuperSep] Format conversion failed:`, err.message);
      return res.status(400).json({ error: `Audio conversion failed: ${err.message}` });
    }

    console.log(`[SuperSep] Forwarding ${audioBody.length} bytes to ace-server`);

    // Forward WAV/MP3 body to ace-server
    const aceRes = await fetch(
      `${ACE_URL}/supersep/separate?level=${level}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: audioBody,
      }
    );

    if (!aceRes.ok) {
      const err = await aceRes.text();
      console.error(`[SuperSep] ace-server returned ${aceRes.status}: ${err}`);
      return res.status(aceRes.status).json({ error: err });
    }

    const data = await aceRes.json();
    res.json(data);
  } catch (err: any) {
    console.error('[SuperSep] separate error:', err.message);
    res.status(500).json({ error: err.message });
  }
});

// GET /api/supersep/:jobId/progress
router.get('/:jobId/progress', async (req, res) => {
  const jobId = token(JOB_ID, req.params.jobId);
  if (!jobId) { res.status(400).json({ error: 'Invalid job id' }); return; }
  try {
    const aceRes = await fetch(
      `${ACE_URL}/supersep/progress?id=${encodeURIComponent(jobId)}`
    );
    const data = await aceRes.json();
    res.json(data);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

// POST /api/supersep/:jobId/release — let the engine drop a finished job.
// The engine keeps every job resident (its pool has no eviction); Cover
// Studio calls this when a split is cleared or replaced (#132).
router.post('/:jobId/release', async (req, res) => {
  const jobId = token(JOB_ID, req.params.jobId);
  if (!jobId) { res.status(400).json({ error: 'Invalid job id' }); return; }
  try {
    const aceRes = await fetch(`${ACE_URL}/supersep/release?id=${encodeURIComponent(jobId)}`, { method: 'POST' });
    res.status(aceRes.ok ? 200 : aceRes.status).json({ ok: aceRes.ok });
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

// GET /api/supersep/:jobId/result
router.get('/:jobId/result', async (req, res) => {
  const jobId = token(JOB_ID, req.params.jobId);
  if (!jobId) { res.status(400).json({ error: 'Invalid job id' }); return; }
  try {
    const aceRes = await fetch(
      `${ACE_URL}/supersep/result?id=${encodeURIComponent(jobId)}`
    );
    if (!aceRes.ok) {
      return res.status(aceRes.status).json(await aceRes.json());
    }
    const data = await aceRes.json();
    res.json(data);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

// GET /api/supersep/:jobId/stem/:index — proxy WAV download
router.get('/:jobId/stem/:index', async (req, res) => {
  const jobId = token(JOB_ID, req.params.jobId);
  const index = token(STEM_INDEX, req.params.index);
  if (!jobId || !index) { res.status(400).json({ error: 'Invalid job id or stem index' }); return; }
  try {
    const aceRes = await fetch(
      `${ACE_URL}/supersep/serve?id=${encodeURIComponent(jobId)}&stem=${index}`
    );
    if (!aceRes.ok) {
      return res.status(aceRes.status).json({ error: 'Failed to fetch stem' });
    }
    const buf = Buffer.from(await aceRes.arrayBuffer());
    res.set('Content-Type', 'audio/wav');
    res.set('Content-Disposition', `attachment; filename="stem_${index}.wav"`);
    res.send(buf);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

// POST /api/supersep/recombine — remix stems and return WAV
router.post('/recombine', async (req, res) => {
  // The body reaches ace-server verbatim, so it is checked against the
  // published shape first: an id, and stem volumes/mutes that are numbers and
  // booleans rather than whatever JSON happened to arrive.
  const parsed = supersepRecombineRequestSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'id and a well-formed stems list are required' });
    return;
  }
  try {
    const aceRes = await fetch(`${ACE_URL}/supersep/recombine`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(parsed.data),
    });
    if (!aceRes.ok) {
      return res.status(aceRes.status).json(await aceRes.json());
    }
    const buf = Buffer.from(await aceRes.arrayBuffer());
    res.set('Content-Type', 'audio/wav');
    res.send(buf);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

export default router;
