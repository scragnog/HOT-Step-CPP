// lireek.ts — Express routes for Lyric Studio / Lireek
//
// All endpoints under /api/lireek/*
// Route handlers are split into focused modules:
//   - lireek/crudRoutes.ts: Artists, Lyrics Sets, Profiles, Generations, Presets
//   - lireek/llmRoutes.ts: LLM-powered generation, profiling, refinement
//   - lireek/mm3Routes.ts: deterministic MiniMax-Music3 caption composition
// Small utility routes (slop, purge, prompts, recent) remain here.

import { Router, type Request, type Response } from 'express';
import * as db from '../db/lireekDb.js';
import { scanForSlop, BLACKLISTED_WORDS, BLACKLISTED_PHRASES } from '../services/lireek/slopDetector.js';
import {
  GENERATION_SYSTEM_PROMPT,
  SONG_METADATA_SYSTEM_PROMPT,
  PROFILE_PROMPT_1, PROFILE_PROMPT_2, PROFILE_PROMPT_3,
  REFINEMENT_SYSTEM_PROMPT,
} from '../services/lireek/prompts.js';
import { PROFILE_PROMPT_SEPARATOR } from '../services/lireek/promptOverrides.js';
import { clampQueryInt } from '../utils/jsonColumn.js';
import { registerCrudRoutes } from './lireek/crudRoutes.js';
import { registerLlmRoutes } from './lireek/llmRoutes.js';
import { registerMm3Routes } from './lireek/mm3Routes.js';
import { captureLyricItems, captureRenderItems, LYRIC_RENDER_KIND, type LyricRequest } from '../services/lireek/lyricWorkflow.js';
import type { WrittenSongIntent } from '../contracts/resolution.js';
import { workflowJobs } from './workflows.js';
import { getUserId } from './auth.js';
import { randomUUID } from 'node:crypto';

const router = Router();

/** Safely extract a route param as string (Express 5 types params as string | string[]) */
function param(req: Request, name: string): string {
  const v = req.params[name];
  return Array.isArray(v) ? v[0] : v;
}

// ── Register modular route groups ────────────────────────────────────────────
registerCrudRoutes(router);
registerLlmRoutes(router);
registerMm3Routes(router);

// Capture the DB sources and form choices before starting a durable batch.
// Single-item endpoints remain available for API and MCP callers.
router.post('/workflow-batches', (req: Request, res: Response) => {
  const userId = getUserId(req);
  if (!userId) { res.status(401).json({ error: 'Unauthorized' }); return; }
  try {
    if (!Array.isArray(req.body?.items)) { res.status(400).json({ error: 'items must be an array' }); return; }
    const input = captureLyricItems(req.body.items as LyricRequest[], req.body.concurrency);
    const key = typeof req.body.idempotencyKey === 'string' && req.body.idempotencyKey.length > 0
      ? req.body.idempotencyKey : randomUUID();
    const out = workflowJobs().submit({ kind: 'lyric-batch', idempotencyKey: key, input }, userId);
    res.status(out.created ? 201 : 200).json(out);
  } catch (error: any) {
    console.error(`[Lireek] Lyric batch rejected: ${error instanceof Error ? error.message : String(error)}`);
    res.status(error?.status === 409 ? 409 : 400).json({ error: error instanceof Error ? error.message : String(error) });
  }
});

router.post('/workflow-renders', async (req: Request, res: Response) => {
  const userId = getUserId(req);
  if (!userId) { res.status(401).json({ error: 'Unauthorized' }); return; }
  try {
    if (!Array.isArray(req.body?.intents)) { res.status(400).json({ error: 'intents must be an array' }); return; }
    const input = await captureRenderItems(req.body.intents as WrittenSongIntent[]);
    const key = typeof req.body.idempotencyKey === 'string' && req.body.idempotencyKey.length > 0
      ? req.body.idempotencyKey : randomUUID();
    const out = workflowJobs().submit({ kind: LYRIC_RENDER_KIND, idempotencyKey: key, input }, userId);
    res.status(out.created ? 201 : 200).json(out);
  } catch (error: any) {
    res.status(error?.status === 409 ? 409 : 400).json({ error: error instanceof Error ? error.message : String(error) });
  }
});

// ── Slop Scanner ────────────────────────────────────────────────────────────

router.post('/slop-scan', (req: Request, res: Response) => {
  try {
    const { text, fingerprint, statistical_weight } = req.body;
    if (!text) { res.status(400).json({ error: 'text required' }); return; }
    const result = scanForSlop(text, fingerprint, statistical_weight);
    res.json(result);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

// ── Purge ───────────────────────────────────────────────────────────────────

router.post('/purge', (_req: Request, res: Response) => {
  try {
    const result = db.purgeProfilesAndGenerations();
    res.json(result);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

router.post('/purge-generations', (_req: Request, res: Response) => {
  try {
    const result = db.purgeGenerationsOnly();
    res.json(result);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

router.post('/purge-profiles', (_req: Request, res: Response) => {
  try {
    const result = db.purgeProfilesOnly();
    res.json(result);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

// ── Settings / Prompts ──────────────────────────────────────────────────────

router.get('/prompts', (_req: Request, res: Response) => {
  const defaults: Record<string, string> = {
    generation_system: GENERATION_SYSTEM_PROMPT,
    metadata_system: SONG_METADATA_SYSTEM_PROMPT,
    profile_system: [PROFILE_PROMPT_1, PROFILE_PROMPT_2, PROFILE_PROMPT_3].join(PROFILE_PROMPT_SEPARATOR),
    refine_system: REFINEMENT_SYSTEM_PROMPT,
  };
  const names = Object.keys(defaults);
  const prompts = names.map(name => ({
    name,
    default_content: defaults[name],
    custom: db.getSetting(`prompt_${name}`) || null,
  }));
  res.json({ prompts });
});

router.put('/prompts/:name', (req: Request, res: Response) => {
  try {
    const promptName = param(req, 'name');
    const { value } = req.body;
    if (!value) { res.status(400).json({ error: 'value required' }); return; }
    db.setSetting(`prompt_${promptName}`, value);
    res.json({ success: true });
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

router.delete('/prompts/:name', (req: Request, res: Response) => {
  try {
    const promptName = param(req, 'name');
    db.setSetting(`prompt_${promptName}`, '');
    res.json({ success: true });
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

// ── Recent Songs ────────────────────────────────────────────────────────────

router.get('/recent-songs', (req: Request, res: Response) => {
  try {
    const limit = clampQueryInt(req.query.limit, 50, 1, 200);
    const rows = db.getRecentGenerationsWithAudio(limit);
    res.json({ songs: rows });
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

export default router;
