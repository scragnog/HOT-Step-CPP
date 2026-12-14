// modelManager.ts — Model download and management API routes
//
// GET  /api/model-manager/registry         — registry + installed status
// POST /api/model-manager/download         — start download { fileId }
// GET  /api/model-manager/downloads        — SSE stream of download progress
// POST /api/model-manager/download/:id/cancel  — cancel download
// POST /api/model-manager/download/:id/resume  — resume download
// DELETE /api/model-manager/files/:key         — delete installed model (key = filename, or the entry id for MuScriptor models)

import { Router, type Response } from 'express';
import { modelDownloadService } from '../services/modelDownloadService.js';
import type { ModelRegistryResponse, DownloadStartResponse } from '../contracts/modelManager.js';

const router = Router();

// GET /api/model-manager/registry
router.get('/registry', (_req, res) => {
  try {
    const data: ModelRegistryResponse = modelDownloadService.getRegistry();
    res.json(data);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

function sendSoundFont(id: string, res: Response): void {
  const file = modelDownloadService.getInstalledSoundFont(id);
  if (!file) {
    res.sendStatus(404);
    return;
  }
  res.set('Cache-Control', 'no-cache');
  res.type('application/octet-stream').sendFile(file, { cacheControl: false }, error => {
    if (!error) return;
    if (res.headersSent) {
      res.destroy(error);
      return;
    }
    res.sendStatus((error as { status?: number }).status === 404 ? 404 : 500);
  });
}

router.get('/midi-soundfont', (_req, res) => sendSoundFont('midi-generaluser-gs', res));
router.get('/midi-soundfont/:id', (req, res) => sendSoundFont(req.params.id, res));

// POST /api/model-manager/download
// Body: { fileId, hfToken? } — hfToken is an optional Hugging Face token
// forwarded as `Authorization: Bearer <token>` to huggingface.co (needed
// only for gated repos; omitted/empty = anonymous download).
router.post('/download', (req, res) => {
  try {
    const { fileId, hfToken } = req.body;
    if (!fileId) {
      res.status(400).json({ error: 'fileId is required' });
      return;
    }
    const jobId = modelDownloadService.startDownload(
      fileId,
      typeof hfToken === 'string' ? hfToken : undefined,
    );
    res.json({ jobId } satisfies DownloadStartResponse);
  } catch (err: any) {
    res.status(400).json({ error: err.message });
  }
});

// GET /api/model-manager/downloads — SSE stream
router.get('/downloads', (req, res) => {
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders();

  // One frame holds the whole job list, so the newest frame supersedes every
  // earlier one. A client that is not reading (a stalled tunnel, a background
  // tab) therefore gets the latest state when its socket drains, and nothing is
  // queued behind it. Writing on every event regardless let the unsent frames
  // pile up in the heap until the server died of "JavaScript heap out of
  // memory" during a long bulk download.
  let needDrain = false;   // last write() returned false: wait for 'drain'
  let pending = false;     // state changed while waiting
  let closed = false;
  let lastFrame = '';
  const sendUpdate = (periodic = false) => {
    if (closed) return;
    if (needDrain) { pending = true; return; }
    const frame = `data: ${JSON.stringify({ jobs: modelDownloadService.getJobs() })}\n\n`;
    // The 1 s tick exists so a missed event cannot leave the UI stale; when
    // nothing changed a comment keeps the connection alive instead of a copy.
    const out = periodic && frame === lastFrame ? ': keep-alive\n\n' : frame;
    lastFrame = frame;
    pending = false;
    needDrain = !res.write(out);
  };
  res.on('drain', () => {
    needDrain = false;
    if (pending) sendUpdate();
  });

  sendUpdate();

  // Send updates on progress events (the service coalesces byte-count updates)
  const onProgress = () => sendUpdate();
  modelDownloadService.on('progress', onProgress);

  // Also send periodic updates (in case events are missed)
  const interval = setInterval(() => sendUpdate(true), 1000);

  // Cleanup on disconnect
  req.on('close', () => {
    closed = true;
    modelDownloadService.off('progress', onProgress);
    clearInterval(interval);
  });
});

// POST /api/model-manager/download/:jobId/cancel
router.post('/download/:jobId/cancel', (req, res) => {
  const ok = modelDownloadService.cancelDownload(req.params.jobId);
  res.json({ ok });
});

// POST /api/model-manager/download/:jobId/resume
router.post('/download/:jobId/resume', (req, res) => {
  try {
    const jobId = modelDownloadService.resumeDownload(req.params.jobId);
    res.json({ jobId } satisfies DownloadStartResponse);
  } catch (err: any) {
    res.status(400).json({ error: err.message });
  }
});

// DELETE /api/model-manager/files/:filename
router.delete('/files/:filename', (req, res) => {
  try {
    const ok = modelDownloadService.deleteFile(req.params.filename);
    res.json({ ok });
  } catch (err: any) {
    res.status(400).json({ error: err.message });
  }
});

export default router;
