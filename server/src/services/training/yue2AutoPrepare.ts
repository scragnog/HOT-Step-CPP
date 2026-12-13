import fs from 'fs';
import path from 'path';
import { createHash, randomUUID } from 'crypto';
import { isCancelled, emitProgress, type TrainingJob } from './labelingQueue.js';
import { log } from './yue2TrainRunner.js';
import { refreshYue2ManifestCaptions, runYue2AitkPrepareJob, type ResolvedYue2AitkPrepareOptions } from './yue2AitkPrepareRunner.js';
import { FIXED_RECIPE_CAPTION_GRAMMAR } from './fixedRecipeCaption.js';

function stamp(file: string): unknown {
  const st = fs.statSync(file);
  if (!st.isFile()) throw new Error(`Preparation input is not a file: ${file}`);
  return [path.resolve(file), st.size, st.mtimeMs, st.ctimeMs];
}

/** Hash the small manifest; use filesystem identity for large immutable weights/caches. */
export function preparationFingerprint(o: ResolvedYue2AitkPrepareOptions): string {
  // Aligned with the engine's own legacy-manifest ceiling (1 GiB,
  // yue2-aitk-native-import.h): the server guard must not be stricter than the
  // engine it feeds, or large datasets fail before the engine ever sees them.
  if (fs.statSync(o.legacyManifest).size > 1024 * 1024 * 1024) throw new Error('Legacy manifest exceeds 1 GiB');
  const text = fs.readFileSync(o.legacyManifest, 'utf8');
  const legacy = JSON.parse(text);
  const files = [o.checkpoint, ...Object.values(o.models)];
  if (fs.statSync(o.tokenizer).isDirectory()) files.push(path.join(o.tokenizer, 'vocab.json'), path.join(o.tokenizer, 'merges.txt'));
  else files.push(o.tokenizer);
  for (const source of legacy.sources ?? []) {
    for (const key of ['latents', 'codec_ids', ...(o.lyricTiming === false ? [] : ['cursor_words'])]) {
      if (typeof source[key] === 'string' && source[key]) files.push(path.resolve(path.dirname(o.legacyManifest), source[key]));
    }
  }
  // version 3: the importer now clears a flagged instrumental's lyrics.
  // version 4 (2026-09-27): the importer emits the condition-dropout prefix
  // variants the base-matched method trains on.
  return createHash('sha256').update(JSON.stringify({ version: 4, text, timing: o.lyricTiming !== false, trigger: o.trigger || '',
    files: [...new Set(files)].sort().map(stamp), ...(o.captionGrammar ? { captionGrammar: FIXED_RECIPE_CAPTION_GRAMMAR } : {}) })).digest('hex');
}

function outputFingerprint(manifest: string, captionGrammar?: 'fixed-recipe'): string {
  // Same alignment as the input manifest (#444).
  if (fs.statSync(manifest).size > 1024 * 1024 * 1024) throw new Error('Prepared manifest exceeds 1 GiB');
  const text = fs.readFileSync(manifest, 'utf8');
  const data = JSON.parse(text);
  if (data.schema_version !== 1 || data.recipe_version !== 'aitk-yue2-2026-09-16' || !Array.isArray(data.items) || !data.items.length) {
    throw new Error('Invalid prepared dataset');
  }
  if (captionGrammar === 'fixed-recipe' && data.caption_grammar !== FIXED_RECIPE_CAPTION_GRAMMAR) {
    throw new Error('Prepared dataset has no Fixed recipe caption marker');
  }
  // Prepared before 2026-10-15: exports from it would not record the trigger.
  if (captionGrammar === 'fixed-recipe' && data.style_template !== 'bare') {
    throw new Error('Prepared dataset does not record its trigger');
  }
  // Prepared before 2026-09-20: no trigger-only prefixes, so caption dropout
  // (a card default) is refused by the engine. Stale, so it re-prepares.
  if (!data.items.every((item: Record<string, unknown>) => Array.isArray(item.prefix_full_nocap_ids))) {
    throw new Error('Prepared dataset predates trigger-only prefixes');
  }
  // Prepared before 2026-09-27: no condition-dropout variants, which the
  // base-matched method needs. Stale, so it re-prepares (both methods then
  // share the one prepared dataset).
  if (!data.items.every((item: Record<string, unknown>) => Array.isArray(item.prefix_full_uncond_ids))) {
    throw new Error('Prepared dataset predates condition-dropout prefixes');
  }
  const payloads = data.items.map((item: { latent_file: string }) => stamp(path.resolve(path.dirname(manifest), item.latent_file)));
  return createHash('sha256').update(text).update(JSON.stringify(payloads)).digest('hex');
}

/** One server-owned job covers preparation and training, including cancellation. */
export async function ensureYue2PreparedDataset(job: TrainingJob, options: ResolvedYue2AitkPrepareOptions,
  prepare = runYue2AitkPrepareJob): Promise<string | undefined> {
  if (isCancelled(job)) return;
  job.status = 'running'; job.startedAt ??= Date.now();
  job.phase = 'preparing'; job.done = 0; job.total = 1; emitProgress(job);
  // Before the fingerprint: a refresh rewrites the manifest, which is exactly
  // what must invalidate a prepared dataset built from the stale captions.
  await refreshYue2ManifestCaptions(job, options.legacyManifest);
  const fingerprint = preparationFingerprint(options);
  const index = path.join(path.dirname(options.legacyManifest), options.captionGrammar === 'fixed-recipe'
    ? 'aitk-auto-prepare-fixed-recipe-v1.json' : 'aitk-auto-prepare-v1.json');
  try {
    const cached = JSON.parse(fs.readFileSync(index, 'utf8'));
    if (cached.fingerprint === fingerprint && cached.outputFingerprint === outputFingerprint(cached.manifest, options.captionGrammar)) {
      log(job, 'info', 'Reusing prepared YuE2 dataset; source caches and settings are unchanged.');
      return cached.manifest;
    }
  } catch { /* Missing, changed or incomplete cache: prepare a fresh immutable dataset. */ }
  const output = path.join(path.dirname(options.legacyManifest), `aitk-prepared-${randomUUID()}`);
  log(job, 'info', 'Preparing YuE2 dataset automatically before training.');
  await prepare(job, { ...options, output });
  if (isCancelled(job) || ['failed'].includes(job.status)) return;
  if (preparationFingerprint(options) !== fingerprint) throw new Error('Dataset changed during preparation; start training again.');
  const manifest = path.join(output, 'dataset.json');
  const record = { fingerprint, manifest, outputFingerprint: outputFingerprint(manifest, options.captionGrammar) };
  const temp = `${index}.${randomUUID()}.tmp`;
  fs.writeFileSync(temp, JSON.stringify(record));
  fs.renameSync(temp, index);
  return manifest;
}
