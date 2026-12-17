// seeds.ts — Seed management REST API
// MDMAchine / A&E Concepts 2026
// GPL v3 — safe for public repo
//
// File format is intentionally identical to MD_Nodes/SeedSaver (ComfyUI):
//   { seed: number, saved_at: string, metadata: { description?, tags?, ... } }
// Drop your existing ComfyUI seeds/ directory into the output dir and they load immediately.
//
// Mounts at: /api/seeds
// Routes:
//   GET    /api/seeds              — list all saved seeds (flat, default dir)
//   GET    /api/seeds/:name        — load one seed by name
//   POST   /api/seeds              — save seed { name, seed, description?, tags? }
//   DELETE /api/seeds/:name        — delete seed
//   GET    /api/seeds/favorites    — list favorites
//   POST   /api/seeds/:name/favorite — toggle favorite
//   GET    /api/seeds/random       — return a random saved seed
//
// Subdirectory support: pass ?subdir=mydir to scope to a subfolder.
// The UI currently uses the flat default (no subdir param).

import { Router } from 'express';
import fs from 'fs';
import path from 'path';
import { config } from '../config.js';
import type {
  ListSeedsResponse, ListFavoritesResponse, FavoriteSeedEntry, RandomSeedResponse, GetSeedResponse,
  SaveSeedResponse, DeleteSeedResponse, ToggleFavoriteResponse,
} from '../contracts/seeds.js';

const router = Router();

// ─── Storage root ─────────────────────────────────────────────────────────────

/** A refusal the API error handler answers with 400 rather than 500. */
function refused(message: string): Error {
  return Object.assign(new Error(message), { status: 400 });
}

/** True when `target` is `root` or below it. */
function isInside(root: string, target: string): boolean {
  const rel = path.relative(root, target);
  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel));
}

function seedsRoot(): string {
  // config.data.dir is the data root (matches scragnog's generate.ts pattern)
  return path.join(config.data.dir, 'seeds');
}

/** A request's `subdir`, resolved inside the seeds root. It reaches the route
 *  from the browser, so like the worker and preview routes it is confined
 *  rather than joined: `?subdir=../..` would otherwise read and delete
 *  anywhere the server can reach. */
export function resolveSeedsDir(root: string, subdir = ''): string {
  const dir = path.resolve(root, subdir);
  if (!isInside(path.resolve(root), dir)) throw refused(`subdir leaves the seeds folder: ${subdir}`);
  return dir;
}

/** One seed file, inside its folder. A `_` prefix is the router's own
 *  bookkeeping (`_favorites.json`), so a seed may not take it: `DELETE
 *  /api/seeds/_favorites` used to delete the favorites index itself. */
export function resolveSeedFile(root: string, name: string, subdir = ''): string {
  // Sanitize name — strip path separators and shell-hostile chars
  const safe = name.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').slice(0, 200);
  if (!safe || safe.startsWith('_')) throw refused(`seed name is reserved: ${name}`);
  return path.join(resolveSeedsDir(root, subdir), `${safe}.json`);
}

function seedsDir(subdir = ''): string {
  const dir = resolveSeedsDir(seedsRoot(), subdir);
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function seedPath(name: string, subdir = ''): string {
  // seedsDir refuses an escaping subdir and creates the folder; resolveSeedFile
  // then refuses a reserved name inside it.
  return resolveSeedFile(seedsDir(subdir), name);
}

function favoritesPath(): string {
  fs.mkdirSync(seedsRoot(), { recursive: true });
  return path.join(seedsRoot(), '_favorites.json');
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

function loadFavorites(): string[] {
  try {
    const raw = fs.readFileSync(favoritesPath(), 'utf8');
    const parsed = JSON.parse(raw);
    // Hand-edited or older files can hold anything; only names are usable.
    return Array.isArray(parsed) ? parsed.filter((n): n is string => typeof n === 'string') : [];
  } catch { return []; }
}

function saveFavorites(list: string[]): boolean {
  try {
    fs.writeFileSync(favoritesPath(), JSON.stringify(list, null, 2), 'utf8');
    return true;
  } catch (e) {
    console.error('[seeds] favorites write failed:', e);
    return false;
  }
}

function listSeedNames(subdir = ''): string[] {
  const dir = seedsDir(subdir);
  try {
    return fs.readdirSync(dir)
      .filter(f => f.endsWith('.json') && !f.startsWith('_'))
      .map(f => f.slice(0, -5))  // strip .json
      .sort((a, b) => a.localeCompare(b));
  } catch { return []; }
}

function readSeedFile(name: string, subdir = ''): { seed: number; saved_at: string; metadata: Record<string, unknown> } | null {
  const p = seedPath(name, subdir);
  if (!fs.existsSync(p)) return null;
  try {
    const parsed = JSON.parse(fs.readFileSync(p, 'utf8')) as {
      seed?: unknown; saved_at?: unknown; metadata?: unknown;
    };
    // The format is hand-editable JSON (a ComfyUI seeds folder drops straight
    // in), so the shape is checked here: a string seed used to reach the wire
    // as `seed: "abc"` against the contract's `number`.
    const seed = Number(parsed?.seed);
    if (!Number.isFinite(seed)) return null;
    return {
      seed,
      saved_at: typeof parsed.saved_at === 'string' ? parsed.saved_at : '',
      metadata: parsed.metadata && typeof parsed.metadata === 'object'
        ? parsed.metadata as Record<string, unknown>
        : {},
    };
  } catch { return null; }
}

function writeSeedFile(
  name: string,
  seed: number,
  subdir = '',
  meta: Record<string, unknown> = {},
): boolean {
  const p = seedPath(name, subdir);
  const data = {
    seed,
    saved_at: new Date().toISOString(),
    metadata: meta,
  };
  try {
    fs.writeFileSync(p, JSON.stringify(data, null, 2), 'utf8');
    return true;
  } catch (e) {
    console.error('[seeds] write failed:', e);
    return false;
  }
}

// ─── Routes ───────────────────────────────────────────────────────────────────

// GET /api/seeds — list all seeds with metadata inline (for the drawer list)
router.get('/', (req, res) => {
  const subdir    = String(req.query.subdir || '');
  const favorites = loadFavorites();
  const names     = listSeedNames(subdir);

  const seeds = names.map(name => {
    const data = readSeedFile(name, subdir);
    return {
      name,
      seed:        data?.seed ?? null,
      saved_at:    data?.saved_at ?? null,
      description: (data?.metadata?.description as string) || '',
      tags:        (data?.metadata?.tags as string[]) || [],
      favorite:    favorites.includes(name),
    };
  });

  res.json({ seeds, count: seeds.length } satisfies ListSeedsResponse);
});

// GET /api/seeds/favorites — list favorite seed names
router.get('/favorites', (_req, res) => {
  const favorites = loadFavorites();
  const seeds = favorites
    .map(name => {
      // A stale or hand-edited entry (a reserved name, a deleted folder) is
      // skipped rather than failing the whole list.
      let data: ReturnType<typeof readSeedFile> = null;
      try { data = readSeedFile(name); } catch { /* unresolvable entry */ }
      return data ? { name, seed: data.seed, saved_at: data.saved_at, favorite: true } : null;
    })
    .filter((s): s is FavoriteSeedEntry => s !== null);
  res.json({ seeds } satisfies ListFavoritesResponse);
});

// GET /api/seeds/random — return a random saved seed
router.get('/random', (req, res) => {
  const subdir = String(req.query.subdir || '');
  const names  = listSeedNames(subdir);
  if (names.length === 0) return res.status(404).json({ error: 'no seeds saved' });

  const name = names[Math.floor(Math.random() * names.length)];
  const data = readSeedFile(name, subdir);
  if (!data) return res.status(404).json({ error: 'seed file missing' });

  res.json({ name, seed: data.seed, saved_at: data.saved_at } satisfies RandomSeedResponse);
});

// GET /api/seeds/:name — load a single seed
router.get('/:name', (req, res) => {
  const { name } = req.params;
  const subdir   = String(req.query.subdir || '');
  const data     = readSeedFile(name, subdir);

  if (!data) return res.status(404).json({ error: `seed '${name}' not found` });

  const favorites = loadFavorites();
  res.json({
    name,
    seed:        data.seed,
    saved_at:    data.saved_at,
    description: (data.metadata?.description as string) || '',
    tags:        (data.metadata?.tags as string[]) || [],
    favorite:    favorites.includes(name),
  } satisfies GetSeedResponse);
});

// POST /api/seeds — save a seed
//   body: { name: string, seed: number, description?: string, tags?: string[] }
router.post('/', (req, res) => {
  const { name, seed, description = '', tags = [], subdir = '' } = req.body;

  if (!name || typeof name !== 'string' || !name.trim()) {
    return res.status(400).json({ error: 'name is required' });
  }
  // `Number('')`, `Number([])` and `Number(true)` are all finite, so a NaN test
  // alone let an empty string save as seed 0 and `true` save as seed 1.
  const seedNum =
    typeof seed === 'number'
      ? seed
      : typeof seed === 'string' && seed.trim() !== ''
        ? Number(seed)
        : Number.NaN;
  if (!Number.isFinite(seedNum)) {
    return res.status(400).json({ error: 'seed must be a number' });
  }

  const seedVal = Math.max(0, Math.min(Math.trunc(seedNum), 9007199254740991));
  const meta    = {
    description: String(description).slice(0, 500),
    tags:        Array.isArray(tags) ? tags.map(String) : [],
    source:      'hot-step-cpp',
  };

  const ok = writeSeedFile(name.trim(), seedVal, String(subdir), meta);
  if (!ok) return res.status(500).json({ error: 'failed to write seed file' });

  res.json({ ok: true, name: name.trim(), seed: seedVal } satisfies SaveSeedResponse);
});

// DELETE /api/seeds/:name — delete a seed
router.delete('/:name', (req, res) => {
  const { name } = req.params;
  const subdir   = String(req.query.subdir || '');
  const p        = seedPath(name, subdir);

  if (!fs.existsSync(p)) return res.status(404).json({ error: `seed '${name}' not found` });

  try {
    fs.unlinkSync(p);
    // Also remove from favorites if present
    const favs = loadFavorites();
    const next = favs.filter(f => f !== name);
    if (next.length !== favs.length && !saveFavorites(next)) {
      res.status(500).json({ error: 'seed deleted, but the favorites index could not be updated' });
      return;
    }
    res.json({ ok: true, deleted: name } satisfies DeleteSeedResponse);
  } catch (e) {
    res.status(500).json({ error: 'delete failed' });
  }
});

// POST /api/seeds/:name/favorite — toggle favorite
router.post('/:name/favorite', (req, res) => {
  const { name } = req.params;
  // Only a name a seed file can answer to belongs in the index, so a reserved
  // or escaping name is refused here instead of becoming a dead entry.
  seedPath(name);
  const favs     = loadFavorites();
  const idx      = favs.indexOf(name);
  let nowFavorite: boolean;

  if (idx >= 0) {
    favs.splice(idx, 1);
    nowFavorite = false;
  } else {
    favs.push(name);
    nowFavorite = true;
  }

  if (!saveFavorites(favs)) return res.status(500).json({ error: 'failed to save favorites' });
  res.json({ ok: true, name, favorite: nowFavorite } satisfies ToggleFavoriteResponse);
});

export default router;

// ─── Mount instructions ───────────────────────────────────────────────────────
//
// In your main server entry (app.ts or server.ts), add:
//
//   import seedsRouter from './routes/seeds.js';
//   app.use('/api/seeds', seedsRouter);
//
// Add BEFORE the generate router registration so /api/seeds/random and
// /api/seeds/favorites don't get caught by /api/seeds/:name.
// (Express matches routes in registration order.)