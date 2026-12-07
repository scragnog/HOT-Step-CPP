/**
 * analyze.ts — Audio analysis routes
 *
 * POST /api/analyze         — BPM + key detection with selectable backends
 * POST /api/analyze/metadata — music-metadata: ID3/Vorbis/FLAC tag extraction
 */
import { Router, Request, Response } from 'express';
import path from 'path';
import { promisify } from 'node:util';
import { execFile } from 'child_process';
import { promises as fs } from 'fs';
import os from 'os';
import multer from 'multer';
import { parseBuffer } from 'music-metadata';
import { z } from 'zod/v4';
import { config, withFfmpegOnPath } from '../config.js';
import { metadataMeasurementBackendsSchema, type MetadataMeasurementResult } from '../contracts/preferences.js';
import { buildGpuEnv } from '../services/gpuDevices.js';
import { runOnGpuLane } from '../services/generation/gpuLane.js';
import { abcKeyString } from '../services/training/abcSidecar.js';
import { aceTrainExe } from '../services/training/aceTrain.js';
import { analyzeTempoWithBeatThis } from '../services/training/beatThisClient.js';
import { buildYue2SheetArgs, readYue2CoverAbc, resolveYue2SheetModel, writeYue2CoverSheetManifest } from '../services/training/yue2Sheet.js';
import * as audioMeta from '../services/training/audioMeta.js';
import { analyzeWithEssentia, reconcileEssentiaBpm } from '../services/training/essentiaClient.js';

const router = Router();
const execFileAsync = promisify(execFile);

const AUDIO_DIR = path.join(config.data.dir, 'audio');

/** Resolve a frontend audio URL (e.g. `/audio/xxx.mp3`) to an absolute file path. */
const resolveAudioPath = (audioUrl: string): string => {
    if (audioUrl.startsWith('/audio/')) {
        return path.join(AUDIO_DIR, audioUrl.replace('/audio/', ''));
    }
    if (audioUrl.startsWith('/references/')) {
        return path.join(config.data.dir, 'references', audioUrl.replace('/references/', ''));
    }
    if (audioUrl.startsWith('http')) {
        try {
            const parsed = new URL(audioUrl);
            if (parsed.pathname.startsWith('/audio/')) {
                return path.join(AUDIO_DIR, parsed.pathname.replace('/audio/', ''));
            }
            if (parsed.pathname.startsWith('/references/')) {
                return path.join(config.data.dir, 'references', parsed.pathname.replace('/references/', ''));
            }
        } catch {
            // fall through
        }
    }
    return audioUrl;
};

const analyzeBodySchema = metadataMeasurementBackendsSchema.partial().extend({
    audioUrl: z.string().min(1),
});

const analyzeSheetKey = async (audioPath: string, signal: AbortSignal): Promise<string> => {
    const exe = aceTrainExe();
    if (!exe || !resolveYue2SheetModel()) return '';

    let dir: string | undefined;
    try {
        dir = await fs.mkdtemp(path.join(os.tmpdir(), 'hotstep-measure-sheet-'));
        const { manifest, name } = writeYue2CoverSheetManifest(audioPath, dir);
        const args = buildYue2SheetArgs({
            manifest, only: '', force: false, fast: false, datasetSlug: '', refined: false,
        });
        await runOnGpuLane(async () => {
            signal.throwIfAborted();
            await execFileAsync(exe, args, {
                env: withFfmpegOnPath(buildGpuEnv().env),
                timeout: 300_000, maxBuffer: 10 * 1024 * 1024, signal, windowsHide: true,
            });
        }, { label: 'measure:sheetsage2', family: 'yue2' });
        return abcKeyString(readYue2CoverAbc(manifest, name));
    } catch (err) {
        if (!signal.aborted) console.warn('[analyze] SheetSage2 failed:', err);
        return '';
    } finally {
        if (dir) await fs.rm(dir, { recursive: true, force: true }).catch(err => {
            console.warn('[analyze] SheetSage2 cleanup failed:', err);
        });
    }
};

const defaultAnalyzers = {
    beat: analyzeTempoWithBeatThis,
    sheetKey: analyzeSheetKey,
    essentia: analyzeWithEssentia,
};

const validKey = (key: string, scale: string) => /^[A-G][#b]?$/.test(key) && /^(major|minor)$/.test(scale);

/** Omitted backends keep the Essentia behavior for existing API callers. */
export function createAnalyzeHandler(analyzers = defaultAnalyzers) {
    return async (req: Request, res: Response): Promise<void> => {
        const parsed = analyzeBodySchema.safeParse(req.body);
        if (!parsed.success) {
            res.status(400).json({ error: 'Provide an audioUrl and valid measurement backends.' });
            return;
        }
        const { audioUrl, bpmBackend = 'essentia', keyBackend = 'essentia' } = parsed.data;
        let essentiaReady: Promise<boolean> | undefined;
        const essentiaInstalled = () => essentiaReady ??= fs.access(config.essentia.bin).then(() => true, () => false);
        const unavailable = () => res.status(503).json({ error: 'Essentia is not installed. No metadata was saved.' });
        if (bpmBackend === 'essentia' && keyBackend === 'essentia' && !await essentiaInstalled()) {
            unavailable();
            return;
        }

        const audioPath = resolveAudioPath(audioUrl);
        try {
            await fs.access(audioPath);
        } catch {
            res.status(404).json({ error: `Audio file not found: ${audioPath}` });
            return;
        }

        const controller = new AbortController();
        const { signal } = controller;
        const cancel = () => controller.abort();
        res.once('close', cancel);
        try {
            const beat = bpmBackend === 'beat-this' ? await analyzers.beat(audioPath, signal) : null;
            if (signal.aborted) return;
            const sheet = keyBackend === 'sheetsage2' ? await analyzers.sheetKey(audioPath, signal) : '';
            if (signal.aborted) return;
            const [note = '', mode = ''] = sheet.split(' ');
            const scale = mode.toLowerCase();
            const hasSheetKey = validKey(note, scale);
            const bpm = Math.round(beat ?? 0);

            const result: MetadataMeasurementResult = {
                bpm: bpm > 0 ? bpm : 0,
                key: hasSheetKey ? note : '',
                scale: hasSheetKey ? scale : '',
                bpmBackend: bpm > 0 ? 'beat-this' : null,
                keyBackend: hasSheetKey ? 'sheetsage2' : null,
            };
            if (!result.bpmBackend || !result.keyBackend) {
                if (await essentiaInstalled()) {
                    const fallback = await analyzers.essentia(audioPath, signal);
                    if (fallback) {
                        if (!result.bpmBackend && fallback.bpm !== null) {
                            const tagBpm = await audioMeta.readBpmTag(audioPath);
                            result.bpm = reconcileEssentiaBpm(fallback.bpm, tagBpm) ?? 0;
                            if (result.bpm > 0) result.bpmBackend = 'essentia';
                        }
                        const scale = fallback.scale.toLowerCase();
                        if (!result.keyBackend && validKey(fallback.key, scale)) {
                            result.key = fallback.key;
                            result.scale = scale;
                            result.keyBackend = 'essentia';
                        }
                    } else if (!signal.aborted && !result.bpmBackend && !result.keyBackend) {
                        res.status(500).json({ error: 'Audio analysis failed. No metadata was saved.' });
                        return;
                    }
                } else if (!result.bpmBackend && !result.keyBackend) {
                    if (!signal.aborted) unavailable();
                    return;
                }
            }
            if (!signal.aborted) res.json(result);
        } catch (err) {
            if (signal.aborted) return;
            console.error('[analyze] Audio analysis failed:', err);
            res.status(500).json({ error: 'Audio analysis failed. No metadata was saved.' });
        } finally {
            res.off('close', cancel);
        }
    };
}

router.post('/', createAnalyzeHandler());

// ── Metadata extraction (music-metadata) ─────────────────────────────────────

const metadataUpload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 200 * 1024 * 1024 }, // 200MB
});

/**
 * POST /api/analyze/metadata — extract ID3/Vorbis/FLAC tags from uploaded audio.
 * Returns { artist, title, album, duration, sampleRate, bitrate }.
 */
router.post('/metadata', metadataUpload.single('audio'), async (req: Request, res: Response) => {
  try {
    if (!req.file) {
      res.status(400).json({ error: 'No file uploaded' });
      return;
    }
    const metadata = await parseBuffer(
      req.file.buffer,
      { mimeType: req.file.mimetype as any },
      { duration: true, skipCovers: true },
    );
    console.log(
      `[analyze/metadata] Extracted: artist="${metadata.common.artist || ''}", ` +
      `title="${metadata.common.title || ''}", album="${metadata.common.album || ''}"`,
    );
    res.json({
      artist: metadata.common.artist || '',
      title: metadata.common.title || '',
      album: metadata.common.album || '',
      duration: metadata.format.duration || null,
      sampleRate: metadata.format.sampleRate || null,
      bitrate: metadata.format.bitrate || null,
    });
  } catch (err: any) {
    console.error('[analyze/metadata] Failed:', err.message);
    res.status(500).json({ error: 'Failed to extract metadata', details: err.message });
  }
});

export default router;
