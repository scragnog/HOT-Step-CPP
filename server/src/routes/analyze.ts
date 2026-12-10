/**
 * analyze.ts — Audio analysis routes
 *
 * POST /api/analyze         — BPM + key detection with selectable backends
 * POST /api/analyze/jobs     - start BPM + key detection in the background
 * GET  /api/analyze/jobs/:id - queued, running, or completed measurement
 * POST /api/analyze/metadata — music-metadata: ID3/Vorbis/FLAC tag extraction
 */
import { Router, Request, Response } from 'express';
import path from 'path';
import { randomUUID } from 'node:crypto';
import { promisify } from 'node:util';
import { execFile } from 'child_process';
import { promises as fs } from 'fs';
import os from 'os';
import multer from 'multer';
import { parseBuffer } from 'music-metadata';
import { z } from 'zod/v4';
import { config, getFFmpegPath, withFfmpegOnPath } from '../config.js';
import { metadataMeasurementBackendsSchema, type MetadataMeasurementResult, type MetadataMeasurementJobStatus, type MetadataMeasurementDevice } from '../contracts/preferences.js';
import { buildGpuEnv } from '../services/gpuDevices.js';
import { gpuLaneAhead, gpuLaneBusy, gpuLaneDepth, runOnGpuLane } from '../services/generation/gpuLane.js';
import { aceMidiExe, BEAT_MODEL, modelDir, readGrid } from '../services/muscriptor.js';
import { abcKeyString } from '../services/training/abcSidecar.js';
import { aceTrainExe } from '../services/training/aceTrain.js';
import { analyzeTempoWithBeatThis, beatThisAvailable } from '../services/training/beatThisClient.js';
import { buildYue2SheetArgs, readYue2CoverAbc, resolveYue2SheetModel, writeYue2CoverSheetManifest } from '../services/training/yue2Sheet.js';
import * as audioMeta from '../services/training/audioMeta.js';
import { analyzeWithEssentia, reconcileEssentiaBpm } from '../services/training/essentiaClient.js';

import { trackBusy } from '../dataroot/pointer.js';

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

type DetectorDevice = Exclude<MetadataMeasurementDevice, 'auto'>;

const toolOptions = { timeout: 300_000, maxBuffer: 10 * 1024 * 1024, windowsHide: true };

async function runDetector(
    name: string, exe: string, args: string[], device: DetectorDevice, signal: AbortSignal,
): Promise<string> {
    const start = Date.now();
    const env = device === 'cpu' ? { ...process.env, GGML_BACKEND: 'CPU' } : buildGpuEnv().env;
    const { stderr } = await execFileAsync(exe, args, { ...toolOptions, env: withFfmpegOnPath(env), signal });
    if (device === 'cpu') {
        const backend = stderr.match(/^\[Load\] .* backend: CPU\b/m)?.[0];
        console.log('[analyze] %s finished in %d ms with CPU requested%s',
            name, Date.now() - start, backend ? ' ' + backend : '');
    }
    return stderr;
}

async function analyzeBeat(audioPath: string, signal: AbortSignal, device: DetectorDevice): Promise<number | null> {
    if (device === 'gpu') return analyzeTempoWithBeatThis(audioPath, signal);
    const exe = aceMidiExe();
    if (!exe) return null;
    // The training helper always takes the GPU lane. The CPU CLI runs directly.
    let dir: string | undefined;
    try {
        dir = await fs.mkdtemp(path.join(os.tmpdir(), 'hotstep-measure-beat-'));
        let input = audioPath;
        if (!['.wav', '.mp3'].includes(path.extname(input).toLowerCase())) {
            const ffmpeg = getFFmpegPath();
            if (!ffmpeg) return null;
            input = path.join(dir, 'input.wav');
            await execFileAsync(ffmpeg, ['-y', '-loglevel', 'error', '-i', audioPath, '-ar', '44100', '-ac', '2', input],
                { ...toolOptions, signal });
        }
        const beats = path.join(dir, 'beats.json');
        const stderr = await runDetector('Beat This!', exe,
            ['--track', input, '--beat-model', modelDir(BEAT_MODEL), '--beats-out', beats], device, signal);
        if (/writing 120 BPM/.test(stderr)) return null;
        const grid = readGrid(await fs.readFile(beats, 'utf8'));
        return grid && Number.isFinite(grid.bpm) && grid.bpm > 0 ? grid.bpm : null;
    } catch (err) {
        if (!signal.aborted) console.warn('[analyze] Beat This! failed:', err);
        return null;
    } finally {
        await cleanupDetectorDir(dir);
    }
}

async function cleanupDetectorDir(dir: string | undefined): Promise<void> {
    if (dir) await fs.rm(dir, { recursive: true, force: true }).catch(err => {
        console.warn('[analyze] Detector cleanup failed:', err);
    });
}

const analyzeSheetKey = async (audioPath: string, signal: AbortSignal, device: DetectorDevice): Promise<string> => {
    const exe = aceTrainExe();
    if (!exe || !resolveYue2SheetModel()) return '';

    let dir: string | undefined;
    try {
        dir = await fs.mkdtemp(path.join(os.tmpdir(), 'hotstep-measure-sheet-'));
        const { manifest, name } = writeYue2CoverSheetManifest(audioPath, dir);
        const args = buildYue2SheetArgs({
            manifest, only: '', force: false, fast: false, datasetSlug: '', refined: false,
        });
        await runDetector('SheetSage2', exe, args, device, signal);
        return abcKeyString(readYue2CoverAbc(manifest, name));
    } catch (err) {
        if (!signal.aborted) console.warn('[analyze] SheetSage2 failed:', err);
        return '';
    } finally {
        await cleanupDetectorDir(dir);
    }
};

interface Analyzers {
    beat: typeof analyzeBeat;
    sheetKey: typeof analyzeSheetKey;
    essentia: typeof analyzeWithEssentia;
    beatAvailable?: () => boolean;
    sheetKeyAvailable?: () => boolean;
}

const defaultAnalyzers: Analyzers = {
    beat: analyzeBeat,
    sheetKey: analyzeSheetKey,
    essentia: analyzeWithEssentia,
    beatAvailable: beatThisAvailable,
    sheetKeyAvailable: () => !!aceTrainExe() && !!resolveYue2SheetModel(),
};

const validKey = (key: string, scale: string) => /^[A-G][#b]?$/.test(key) && /^(major|minor)$/.test(scale);

const ESSENTIA_UNAVAILABLE = 'Essentia is not installed. No metadata was saved.';
const ANALYSIS_FAILED = 'Audio analysis failed. No metadata was saved.';
const QUEUE_WAIT_MS = 10 * 60_000;
const RESULT_TTL_MS = 30 * 60_000;

const jobs = new Map<string, MetadataMeasurementJobStatus>();
const measureLaneLabel = (id: string) => 'measure:metadata:' + id;
type MeasurementResponse = { code: number; body: MetadataMeasurementResult | { error: string } };

/** Omitted backends keep the Essentia behavior for existing API callers. */
export function createAnalyzeHandler(analyzers = defaultAnalyzers, queueWaitMs = QUEUE_WAIT_MS, background = false) {
    return async (req: Request, res: Response): Promise<void> => {
        const parsed = analyzeBodySchema.safeParse(req.body);
        if (!parsed.success) {
            res.status(400).json({ error: 'Provide an audioUrl and valid measurement backends.' });
            return;
        }
        const controller = new AbortController();
        const { signal } = controller;
        const id = background ? randomUUID() : undefined;
        if (id) {
            jobs.set(id, { status: 'running' });
            res.status(202).json({ id });
            await trackBusy('metadata measurement', measure(parsed.data, signal, analyzers, queueWaitMs, id)
                .then(({ body }) => {
                    jobs.set(id, 'error' in body ? { status: 'failed', error: body.error } : { status: 'done', result: body });
                    setTimeout(() => jobs.delete(id), RESULT_TTL_MS).unref();
                }));
            return;
        }

        const cancel = () => controller.abort();
        res.once('close', cancel);
        try {
            const { code, body } = await measure(parsed.data, signal, analyzers, queueWaitMs);
            if (!signal.aborted) res.status(code).json(body);
        } finally {
            res.off('close', cancel);
        }
    };
}

async function measure(
    { audioUrl, bpmBackend = 'essentia', keyBackend = 'essentia', device = 'gpu' }: z.infer<typeof analyzeBodySchema>,
    signal: AbortSignal, analyzers: Analyzers, queueWaitMs: number, id?: string,
): Promise<MeasurementResponse> {
    let essentiaReady: Promise<boolean> | undefined;
    const essentiaInstalled = () => essentiaReady ??= fs.access(config.essentia.bin).then(() => true, () => false);
    try {
        if (bpmBackend === 'essentia' && keyBackend === 'essentia' && !await essentiaInstalled()) {
            return { code: 503, body: { error: ESSENTIA_UNAVAILABLE } };
        }
        const audioPath = resolveAudioPath(audioUrl);
        try {
            await fs.access(audioPath);
        } catch {
            return { code: 404, body: { error: 'Audio file not found: ' + audioPath } };
        }
        const useBeat = bpmBackend === 'beat-this' && (analyzers.beatAvailable?.() ?? true);
        const useSheet = keyBackend === 'sheetsage2' && (analyzers.sheetKeyAvailable?.() ?? true);
        let beat: number | null = null;
        let sheet = '';
        const runDetectors = async (target: DetectorDevice) => {
            signal.throwIfAborted();
            if (useBeat) beat = await analyzers.beat(audioPath, signal, target);
            signal.throwIfAborted();
            if (useSheet) sheet = await analyzers.sheetKey(audioPath, signal, target);
        };
        if (useBeat || useSheet) {
            // Check and acquire synchronously so Auto cannot join a busy queue.
            const useCpu = device === 'cpu' || (device === 'auto' && (gpuLaneBusy() || gpuLaneDepth() > 0));
            if (useCpu) {
                await runDetectors('cpu');
            } else {
                const deadline = new AbortController();
                const timer = setTimeout(() => deadline.abort(), queueWaitMs);
                if (id) jobs.set(id, { status: 'queued', ahead: null });
                try {
                    await runOnGpuLane(async () => {
                        clearTimeout(timer);
                        if (id) jobs.set(id, { status: 'running' });
                        await runDetectors('gpu');
                    }, {
                        label: id ? measureLaneLabel(id) : 'measure:metadata',
                        family: useBeat ? 'midi' : 'yue2',
                        signal: AbortSignal.any([signal, deadline.signal]),
                    });
                } catch (err) {
                    if (!deadline.signal.aborted && !signal.aborted) {
                        console.warn('[analyze] Model measurement failed:', err);
                    }
                } finally {
                    clearTimeout(timer);
                    if (id) jobs.set(id, { status: 'running' });
                }
            }
        }
        signal.throwIfAborted();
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
                    return { code: 500, body: { error: ANALYSIS_FAILED } };
                }
            } else if (!result.bpmBackend && !result.keyBackend) {
                return { code: 503, body: { error: ESSENTIA_UNAVAILABLE } };
            }
        }
        return { code: 200, body: result };
    } catch (err) {
        if (!signal.aborted) console.error('[analyze] Audio analysis failed:', err);
        return { code: 500, body: { error: ANALYSIS_FAILED } };
    }
}

router.post('/', createAnalyzeHandler());
router.post('/jobs', createAnalyzeHandler(defaultAnalyzers, QUEUE_WAIT_MS, true));
router.get('/jobs/:id', (req, res) => {
    const job = jobs.get(req.params.id);
    if (!job) {
        res.status(404).json({ error: 'Measurement job not found.' });
        return;
    }
    res.set('Cache-Control', 'no-store');
    res.json(job.status === 'queued' ? { ...job, ahead: gpuLaneAhead(measureLaneLabel(req.params.id)) } : job);
});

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
