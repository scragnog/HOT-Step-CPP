import { leveledConsole } from './utils/log.js';
// index.ts — HOT-Step CPP Server
//
// Express server that:
// 1. Serves the React frontend (pre-built static files in production)
// 2. Manages the SQLite database (songs, playlists, users)
// 3. Orchestrates generation via ace-server HTTP API
// 4. Optionally spawns ace-server as a managed child process

import express from 'express';
import { listenForStartup } from './services/portGuard.js';
import { isLoopbackHost } from './services/security/originPolicy.js';
import { applySecurityGates } from './services/security/securityGates.js';
import { remoteLoginGate } from './services/security/remoteLogin.js';
import { MIN_SETUP_KEY } from './services/security/remoteSessions.js';
import { serveUiDist } from './services/uiDist.js';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';

import { config, PROJECT_ROOT, PORTABLE_MODE, APP_VERSION, DATA_ROOT, BUILD_INFO, LAUNCHER_PROTOCOL } from './config.js';
import { initLogger, closeLogger } from './services/logger.js';
import os from 'node:os';
import { initDb, closeDb, getDb, dbInitState } from './db/database.js';
import { UPDATER_DIR_ENV, leaseForStartup, maintenance, maintenanceRouter } from './services/updates/maintenance.js';
import { startInstance, stopInstance } from './services/instance.js';
import { hasActivePipeline, recoverStalePipelines } from './services/training/pipelineRunner.js';
import { hasActiveBatch, recoverStaleBatches } from './services/training/yue2BatchRunner.js';
import { getDispatch, listWorkers } from './services/training/trainingWorkers.js';
import { getUpdate } from './services/training/workerUpdate.js';
import { registerBusyCheck } from './dataroot/pointer.js';
// lireekDb is now part of the unified hotstep.db — no separate init needed
import authRoutes from './routes/auth.js';
import songRoutes from './routes/songs.js';
import generateRoutes from './routes/generate.js';
import modelRoutes from './routes/models.js';
import healthRoutes from './routes/health.js';
import updatesRoutes, { updateDownloads } from './routes/updates.js';
import { startUpdateCheck } from './services/updates/index.js';
import shutdownRoutes, { endWorkForShutdown, exitForLauncher } from './routes/shutdown.js';
import masteringRoutes from './routes/mastering.js';
import downloadRoutes from './routes/download.js';
import adapterRoutes from './routes/adapters.js';
import logsRoutes from './routes/logs.js';
import lireekRoutes from './routes/lireek.js';
import vstRoutes from './routes/vst.js';
import analyzeRoutes from './routes/analyze.js';
import uploadRoutes from './routes/upload.js';
import supersepRoutes from './routes/supersep.js';
import settingsRoutes from './routes/settings.js';
import settingsBackupRoutes from './routes/settingsBackup.js';
import { backupBodyParser } from './routes/settingsBackup.js';
import modelManagerRoutes from './routes/modelManager.js';
import stemStudioRoutes from './routes/stemStudio.js';
import assistantRoutes from './routes/assistant.js';
import pluginRoutes from './routes/plugins.js';
import inspireRoutes from './routes/inspire.js';
import coverArtRoutes from './routes/coverArt.js';
import artworkRoutes from './routes/artwork.js';
import seedsRoutes from './routes/seeds.js';
import profilesRoutes from './routes/profiles.js';
import songBuilderRoutes from './routes/songBuilder.js';
import midiStudioRoutes from './routes/midiStudio.js';
import soundFontLibraryRoutes from './routes/soundFontLibrary.js';
import trainingRoutes from './routes/training.js';
import datasetExportRouter from './routes/datasetExport.js';
import abcScoresRouter from './routes/training/abcScores.js';
import workerRoutes, { workerRouter } from './routes/workers.js';
import { workerTokenGate } from './services/training/trainingWorkers.js';
import { workerUpdateGate } from './services/training/workerUpdate.js';
import { reconcileYue2AitkRunsAtStartup } from './services/training/yue2AitkRuns.js';
import { startYue2Mirror, yue2MirrorStatus } from './services/training/yue2Mirror.js';
import backendsRoutes from './routes/backends.js';
import audioRoutes from './routes/audio.js';
import yue2CoverRoutes from './routes/yue2Cover.js';
import resolveRoutes from './routes/resolve.js';
import generationControlsRoutes from './routes/generationControls.js';
import audioQueueRoutes from './routes/audioQueue.js';
import { startAudioIntentQueue } from './routes/audioQueue.js';
import workflowRoutes from './routes/workflows.js';
import { startWorkflowJobs } from './routes/workflows.js';
import { registerRepaintLayerWorkflows } from './services/workflows/repaintLayerWorkflow.js';
import listeningRoutes from './routes/listening.js';
import preferencesRoutes from './routes/preferences.js';
import studioDraftsRoutes from './routes/studioDrafts.js';
import streamSessionsRoutes from './routes/streamSessions.js';
import exportImportRoutes from './routes/exportImport.js';
import compareRoutes from './routes/compare.js';
import remoteAccessRoutes from './routes/remoteAccess.js';
import dawV1Routes from './routes/dawV1.js';
import { dawBodyErrorHandler } from './routes/dawV1.js';
import { apiErrorHandler } from './routes/apiErrorHandler.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const { server, serve } = await listenForStartup(config.server.port, config.server.host).catch(err => {
  console.error(`[Server] ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});

// Initialize file-based logging BEFORE any console output
const logDir = initLogger();

leveledConsole.log(`
╔══════════════════════════════════════════╗
║         HOT-Step 9000 ⚡ CPP            ║
║    High-Performance Music Generation     ║
╚══════════════════════════════════════════╝
`);
leveledConsole.log(`[Logger] Session logs: ${logDir}`);

// An update's candidate starts under the maintenance lease (bootstrap.ts has
// already refused any other process). Its gate stays closed and the startup
// work below waits until the launcher releases it; only DB migrations and the
// engine run before that. With no lease on disk whenOpen() runs at once.
const startupLease = leaseForStartup({ updaterDir: process.env[UPDATER_DIR_ENV] || null, dataRoot: DATA_ROOT });
if (startupLease) maintenance.close(startupLease);

// Initialize databases
initDb();

// Busy-check gaps found by the update audit (HOTSTEP-1139). These also hold a
// data-folder move, which restarts the app the same way.
registerBusyCheck('pipelines', () => hasActivePipeline() ? ['a training pipeline is running or paused'] : []);
registerBusyCheck('batches', () => hasActiveBatch() ? ['a training batch is running'] : []);
registerBusyCheck('workers', () => listWorkers().flatMap(w => [
  ...(getDispatch(w.name)?.running ? [`sending work to ${w.name}`] : []),
  ...(yue2MirrorStatus(w.name)?.running ? [`copying runs from ${w.name}`] : []),
  ...(['done', 'failed', 'cancelled', undefined].includes(getUpdate(w.name)?.status) ? [] : [`updating worker ${w.name}`]),
]));
// Slice D's staging must not be mid-write when a transaction opens.
maintenance.addBlocker(() => {
  const { phase } = updateDownloads.status();
  return ['downloading', 'verifying', 'extracting'].includes(phase) ? [`the update download is ${phase}`] : [];
});
// An update also waits for queued rows; a data-folder move lets them resume after its restart.
maintenance.addBlocker(() => {
  const db = getDb();
  const audio = (db.prepare(`SELECT COUNT(*) AS n FROM audio_intents WHERE status = 'pending'`).get() as { n: number }).n;
  const flows = (db.prepare(`SELECT COUNT(*) AS n FROM workflow_jobs WHERE status = 'pending'`).get() as { n: number }).n;
  return [...(audio ? [`${audio} audio queue item(s) waiting`] : []), ...(flows ? [`${flows} workflow job(s) waiting`] : [])];
});
maintenance.whenOpen(() => {
  // Register this process, then settle what earlier processes left behind.
  // Dev and prod can share this database and training folder: every sweep
  // below skips work a live process in the other copy owns (services/instance.ts).
  startInstance(getDb(), { copy: `${os.hostname()}:${config.server.port}` });
  recoverStaleJobs();
  recoverStalePipelines();
  recoverStaleBatches();
  reconcileYue2AitkRunsAtStartup();
  // Moves any old pulled ladders out of _remote, then copies each worker's runs here as they land.
  void startYue2Mirror();
});
// lireek tables are created in initDb() — no separate init

// Create Express app
const app = express();

// Middleware
// Host allowlist (DNS rebinding), then Origin policy, CORS and the CSP report route. See services/security/securityGates.ts.
applySecurityGates(app, {
  serverHost: config.server.host,
  corsOrigins: process.env.CORS_ORIGINS,
  allowedHosts: process.env.ALLOWED_HOSTS,
});
// Update maintenance gate: ahead of every feature and static route.
app.use(maintenance.middleware);
// Who may use this server, ahead of everything it serves and of the body parsers. The built UI
// (filled in below, mounted last) is all a caller without a login gets. With the login off, a
// worker still checks its token.
const ui = express();
if (config.remoteLogin.enabled) app.use(remoteLoginGate(ui));
else app.use('/api', workerTokenGate);
app.use('/api/remote-access', remoteAccessRoutes);
// Training on another PC: the controller's proxy goes before the body
// parsers so proxied bodies stream through.
app.use('/api', workerUpdateGate);
app.use('/api/workers', workerRoutes);
// Backups can exceed 50 MB; this parser runs first and the global one then skips the parsed body.
app.use('/api/settings/backup', backupBodyParser);
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true, limit: '50mb' }));

// API routes
app.use('/api/auth', authRoutes);
app.use('/api/songs', songRoutes);
app.use('/api/generate', generateRoutes);
app.use('/api/models', modelRoutes);
app.use('/api/health', healthRoutes);
// The launcher's health attestation and gate release (token-only during an update).
app.use('/api/maintenance', maintenanceRouter(maintenance, () => ({
  version: APP_VERSION,
  build: BUILD_INFO,
  db: dbInitState,
  ui: fs.existsSync(path.join(PROJECT_ROOT, 'ui', 'dist', 'index.html')),
  // ready: /health answered. noModels: the binary ran and reported an empty
  // models folder. failed: it cannot come up without help (no binary, spawn
  // failed, crash limiter gave up). The launcher rolls back unless ready or noModels.
  engine: { ready: engineReady, status: engineBootStatus, noModels: engineNoModels, failed: engineFailed },
})));
app.use('/api/updates', updatesRoutes);
app.use('/api/shutdown', shutdownRoutes);
app.use('/api/mastering', masteringRoutes);
app.use('/api/download', downloadRoutes);
app.use('/api/adapters', adapterRoutes);
app.use('/api/logs', logsRoutes);
app.use('/api/lireek', lireekRoutes);
app.use('/api/vst', vstRoutes);
app.use('/api/analyze', analyzeRoutes);
app.use('/api/upload', uploadRoutes);
app.use('/api/supersep', supersepRoutes);
app.use('/api/settings', settingsRoutes);
app.use('/api/settings/backup', settingsBackupRoutes);
app.use('/api/model-manager', modelManagerRoutes);
app.use('/api/stem-studio', stemStudioRoutes);
app.use('/api/assistant', assistantRoutes);
app.use('/api/plugins', pluginRoutes);
app.use('/api/inspire', inspireRoutes);
app.use('/api/cover-art', coverArtRoutes);
app.use('/api/artwork', artworkRoutes);
app.use('/api/seeds', seedsRoutes);
app.use('/api/profiles', profilesRoutes);
app.use('/api/builder', songBuilderRoutes);
app.use('/api/midi-studio', midiStudioRoutes);
app.use('/api/midi-studio/soundfonts', soundFontLibraryRoutes);
app.use('/api/training/worker', workerRouter);
app.use('/api/training', datasetExportRouter);
app.use('/api/training', abcScoresRouter);
app.use('/api/training', trainingRoutes);
app.use('/api/audio', audioRoutes);
app.use('/api/yue2-cover', yue2CoverRoutes);
app.use('/api/resolve', resolveRoutes);
app.use('/api/generation-controls', generationControlsRoutes);
app.use('/api/audio-queue', audioQueueRoutes);
app.use('/api/workflows', workflowRoutes);
app.use('/api/preferences', preferencesRoutes);
app.use('/api/studio-drafts', studioDraftsRoutes);
app.use('/api/stream-sessions', streamSessionsRoutes);
app.use('/api/export-import', exportImportRoutes);
// Repaint and Stem Builder kinds have no route of their own to register from.
registerRepaintLayerWorkflows();
app.use('/api/compare', compareRoutes);
app.use('/api/v1/daw', dawV1Routes);
app.use('/api/v1/daw', dawBodyErrorHandler);
// Mounted at '/api' (not '/api/backends') — the router spells its own full
// sub-paths (/backends, /backends/active, /capabilities) per the plan's
// top-level /api/capabilities path (docs/plans/multi-backend-architecture.md §4.2).
app.use('/api', backendsRoutes);
app.use('/api', apiErrorHandler);

// Serve audio files from data/audio/
app.use('/audio', express.static(config.data.audioDir, {
  setHeaders: (res, filePath) => {
    if (filePath.endsWith('.mp3')) {
      res.setHeader('Content-Type', 'audio/mpeg');
    } else if (filePath.endsWith('.wav')) {
      res.setHeader('Content-Type', 'audio/wav');
    } else if (filePath.endsWith('.flac')) {
      res.setHeader('Content-Type', 'audio/flac');
    }
  },
}));

// Serve ear-test score sheets from _experiments/_LISTENING/<folder>/ and
// accept their scores.json saves — loopback-only, see routes/listening.ts.
app.use('/listening', listeningRoutes);

// Serve reference audio files from data/references/
const refsDir = path.join(config.data.dir, 'references');
fs.mkdirSync(refsDir, { recursive: true });
app.use('/references', express.static(refsDir, {
  setHeaders: (res, filePath) => {
    if (filePath.endsWith('.mp3')) {
      res.setHeader('Content-Type', 'audio/mpeg');
    } else if (filePath.endsWith('.wav')) {
      res.setHeader('Content-Type', 'audio/wav');
    } else if (filePath.endsWith('.flac')) {
      res.setHeader('Content-Type', 'audio/flac');
    }
  },
}));
// Serve React frontend (production only — in dev, Vite handles this)
const uiDistPath = path.join(PROJECT_ROOT, 'ui', 'dist');
if (fs.existsSync(uiDistPath)) {
  serveUiDist(ui, uiDistPath);
  app.use(ui);
  leveledConsole.log(`[Server] Serving UI from ${uiDistPath}`);
} else {
  leveledConsole.log('[Server] No UI build found — run "npm run build" in ui/ for production');
  leveledConsole.log('[Server] For development, run Vite dev server separately');
}

// The ace-server child lifecycle (spawn, log fan-out, crash-respawn limiter,
// deliberate stop/restart) lives in services/aceEngineProcess.ts so that the
// training preprocess job can borrow the GPU. §4.1 of the preprocess plan.
import { setEngineReady, engineReady, engineBootStatus, engineNoModels, engineFailed } from './engineState.js';
import { restoreMm3Selection } from './services/backends/minimax/index.js';
import { restoreYue2Selection } from './services/backends/yue2/index.js';
import { aceClient } from './services/aceClient.js';
import { bootAceServer, killEnginesNow, onEngineRestarted, retryIfGaveUp, SHUTDOWN_GRACE_MS, startEngineWorkers, stopAllEngines } from './services/aceEngineProcess.js';
import { engineWorkers } from './services/engineWorkers.js';
import { setWorkerConcurrency } from './services/generation/gpuLane.js';
import { killActiveChildren, recoverStaleJobs } from './services/training/labelingQueue.js';

// ── Required runtime DLL bootstrap ──────────────────────────────────
// On first launch, the CUDA engine variant needs cuBLAS DLLs that aren't
// in the release ZIP (they're ~530 MB). Download them from HuggingFace
// before starting ace-server, with clear progress and error messages.

import { modelDownloadService, ENGINE_VARIANT, CUDA_MAJOR } from './services/modelDownloadService.js';
import { hasRuntimeFile } from './services/runtimeFiles.js';

/** IDs of registry files that must exist before engine start (CUDA only) */
function getRequiredRuntimeIds(): string[] {
  if (CUDA_MAJOR <= 12) {
    return ['cuda-rt-cublas-12', 'cuda-rt-cublaslt-12', 'cuda-rt-cudart-12'];
  }
  return ['cuda-rt-cublas', 'cuda-rt-cublaslt', 'cuda-rt-cudart'];
}

async function ensureRequiredRuntime(): Promise<{ ok: boolean; missing: string[] }> {
  // Downloads land in the data folder's tools/runtime in a release
  // (modelDownloadService.engineDir); older installs keep them beside the exe.
  const runtimeDirs = [modelDownloadService.engineDir, path.dirname(config.aceServer.exe)];
  const present = (filename: string) => hasRuntimeFile(runtimeDirs, filename);
  const registry = JSON.parse(
    fs.readFileSync(path.join(__dirname, 'data', 'model-registry.json'), 'utf-8')
  );

  const missing: Array<{ id: string; filename: string }> = [];
  const REQUIRED_RUNTIME_IDS = getRequiredRuntimeIds();
  for (const id of REQUIRED_RUNTIME_IDS) {
    const file = registry.files.find((f: any) => f.id === id);
    if (!file) continue;
    if (!present(file.filename)) {
      missing.push({ id, filename: file.filename });
    }
  }

  if (missing.length === 0) return { ok: true, missing: [] };

  leveledConsole.log('');
  leveledConsole.log('╔══════════════════════════════════════════════════════════╗');
  leveledConsole.log('║  First-launch setup: downloading GPU runtime libraries  ║');
  leveledConsole.log('╚══════════════════════════════════════════════════════════╝');
  leveledConsole.log('');
  leveledConsole.log(`  Missing: ${missing.map(m => m.filename).join(', ')}`);
  leveledConsole.log('  Source:  HuggingFace (scragnog/HOT-Step-CPP-SuperSep)');
  leveledConsole.log('');

  // Start all downloads
  const jobIds: string[] = [];
  for (const m of missing) {
    const jobId = modelDownloadService.startDownload(m.id);
    jobIds.push(jobId);
    leveledConsole.log(`  ⬇ Queued: ${m.filename}`);
  }
  leveledConsole.log('');

  // Wait for all downloads to complete, logging progress
  let lastProgressLog = 0;
  await new Promise<void>((resolve) => {
    const check = () => {
      const jobs = modelDownloadService.getJobs();
      const active = jobs.filter(j => jobIds.includes(j.jobId));
      const allDone = active.every(j => j.status === 'completed' || j.status === 'failed');

      // Log progress every 2 seconds
      const now = Date.now();
      if (now - lastProgressLog > 2000) {
        lastProgressLog = now;
        for (const j of active) {
          if (j.status === 'downloading' && j.totalBytes > 0) {
            const pct = Math.round((j.bytesDownloaded / j.totalBytes) * 100);
            const mb = Math.round(j.bytesDownloaded / 1024 / 1024);
            const totalMb = Math.round(j.totalBytes / 1024 / 1024);
            const speedMb = (j.speed / 1024 / 1024).toFixed(1);
            leveledConsole.log(`  ⬇ ${j.filename}: ${mb}/${totalMb} MB (${pct}%) — ${speedMb} MB/s`);
          }
        }
      }

      if (allDone) {
        const failed = active.filter(j => j.status === 'failed');
        if (failed.length > 0) {
          leveledConsole.log('');
          leveledConsole.log('╔══════════════════════════════════════════════════════════╗');
          leveledConsole.log('║  ⚠  GPU Runtime Download Failed                         ║');
          leveledConsole.log('╠══════════════════════════════════════════════════════════╣');
          for (const f of failed) {
            leveledConsole.log(`║  ✗ ${f.filename}`);
            if (f.error) leveledConsole.log(`║    Error: ${f.error}`);
          }
          leveledConsole.log('║                                                          ║');
          leveledConsole.log('║  The engine will start on CPU only (much slower).        ║');
          leveledConsole.log('║                                                          ║');
          leveledConsole.log('║  To fix:                                                 ║');
          leveledConsole.log('║  1. Settings → Model Manager → CUDA Runtime → Download  ║');
          leveledConsole.log('║  2. Or restart the app with internet access              ║');
          leveledConsole.log('╚══════════════════════════════════════════════════════════╝');
          leveledConsole.log('');
        } else {
          leveledConsole.log('');
          leveledConsole.log('  ✓ GPU runtime downloaded successfully!');
          leveledConsole.log('');
        }
        resolve();
      } else {
        setTimeout(check, 500);
      }
    };
    check();
  });

  // Re-check which files are actually present
  const stillMissing: string[] = [];
  for (const m of missing) {
    if (!present(m.filename)) {
      stillMissing.push(m.filename);
    }
  }

  return { ok: stillMissing.length === 0, missing: stillMissing };
}

// Bootstrap: download required DLLs (portable only), then start engine
// In dev/build-from-source mode, CUDA DLLs are in the system PATH via the
// toolkit install — no need to download them into the engine directory.
(async () => {
  let cudaReady = true;

  if (PORTABLE_MODE && process.platform === 'win32') {
    // CUDA runtime DLLs are only needed for CUDA builds — skip for Vulkan/CPU
    if (ENGINE_VARIANT === 'cuda') {
      try {
        setEngineReady(false, 'Downloading CUDA runtime...');
        const result = await ensureRequiredRuntime();
        cudaReady = result.ok;
        if (!cudaReady) {
          leveledConsole.error(`[Server] CUDA runtime incomplete — missing: ${result.missing.join(', ')}`);
          leveledConsole.error('[Server] Engine will start but GPU acceleration will not be available.');
        }
      } catch (err: any) {
        leveledConsole.error('[Server] Runtime bootstrap failed:', err.message);
        cudaReady = false;
      }
    } else {
      leveledConsole.log(`[Server] Build variant: ${ENGINE_VARIANT} — skipping CUDA runtime download`);
    }
  }

  setEngineReady(false, cudaReady ? 'Starting engine...' : 'Starting engine (CPU only — CUDA runtime missing)...');
  // Ready only once the engine's /health answers; a missing binary or failed spawn stays down with its reason.
  bootAceServer(cudaReady ? 'Ready' : 'Ready (CPU only — GPU runtime missing)');
  // Multi-GPU opt-in: one more engine per further opted-in card. Each runs the
  // restore hooks below in its own scope once its /health answers. A no-op
  // with the opt-in empty (the default).
  maintenance.whenOpen(() => {
    void startEngineWorkers();
    // Generations run side by side only with two or more workers; one worker
    // (the default) keeps the single lane. Placement skips a worker until it is ready.
    setWorkerConcurrency(engineWorkers().length > 1);
  });

  // The engine scans models once at boot, so wait for the whole queue to
  // drain before retrying — retrying after the first file can boot it on a
  // VAE alone, blind to the DiT still downloading.
  modelDownloadService.on('progress', () => {
    const jobs = modelDownloadService.getJobs();
    if (jobs.some(j => j.status === 'completed')
        && !jobs.some(j => j.status === 'queued' || j.status === 'downloading')) {
      retryIfGaveUp();
    }
  });

  // MiniMax-Music3 holds its chosen quant in engine memory, so a restart
  // reverts to the best-first default (f16) and silently discards the user's
  // pick. Put the persisted choice back before the first generation can run.
  // Fire-and-forget: a failed restore leaves the engine on its default, which
  // still generates — it must never block request serving.
  maintenance.whenOpen(() => void restoreMm3Selection().catch(err => {
    leveledConsole.warn('[Server] MM3 model restore failed:', err?.message || err);
  }));

  // Same restore, but for every LATER respawn. Training stops and restarts the
  // engine on the way into and out of every run (and once per preview pause),
  // and each of those respawns forgets the selection exactly as a cold boot
  // does. Awaited inside restartAceServer, so a training run resumes on the
  // user's own quants rather than whatever the next capabilities poll happens
  // to reconcile after the fact.
  onEngineRestarted(restoreMm3Selection);

  // YuE2 holds the same kind of state — its LM quant, its VAE variant, and the
  // NAR LoRA merged into the resident weights — and loses all three on a
  // restart. The adapter is the one that matters most: without this a user
  // trains an adapter, picks it, restarts, and gets base-model renders while
  // the picker still shows their pick.
  maintenance.whenOpen(() => void restoreYue2Selection().catch(err => {
    leveledConsole.warn('[Server] YuE2 model restore failed:', err?.message || err);
  }));
  onEngineRestarted(restoreYue2Selection);

  // Fire-and-forget warm-on-startup: once the engine /health is up, POST /warm
  // with the configured DiT + VAE + adapter so the first user /synth skips the
  // cold-start. Gated on keepLoaded (the engine evicts instantly under STRICT,
  // making warm pointless) and a configured warmDit. Off by default since
  // keepLoaded is off. Failures only log — they never block request serving.
  if (config.aceServer.warmOnStartup && config.aceServer.keepLoaded && config.aceServer.warmDit) {
    maintenance.whenOpen(() => void warmEngineOnStartup());
  } else if (config.aceServer.warmOnStartup && config.aceServer.warmDit && !config.aceServer.keepLoaded) {
    leveledConsole.log('[Server] warm-on-startup skipped: keep-loaded is off (engine would evict immediately)');
  }
})();

/** Poll engine /health until reachable (or 90s), then POST /warm with the
 *  configured DiT + VAE + adapter. The warm is itself an async engine job; we
 *  kick it off without awaiting, so the wrapper stays free to accept requests
 *  while the LoKr deltas are copied to VRAM. Any /synth that arrives mid-warm
 *  queues behind it and gets the same hot cache for free. */
async function warmEngineOnStartup(): Promise<void> {
  const deadline = Date.now() + 90_000;
  let healthy = false;
  while (Date.now() < deadline) {
    if (await aceClient.isReachable()) { healthy = true; break; }
    await new Promise(r => setTimeout(r, 1000));
  }
  if (!healthy) {
    leveledConsole.warn('[Server] warm-on-startup: engine /health never came up in 90s — skipping warm');
    return;
  }
  const cfg = config.aceServer;
  const req: { dit: string; vae?: string; adapter?: string; adapter_scale?: number } = { dit: cfg.warmDit };
  if (cfg.warmVae) req.vae = cfg.warmVae;
  if (cfg.warmAdapter) {
    req.adapter = cfg.warmAdapter;
    if (Number.isFinite(cfg.warmAdapterScale)) req.adapter_scale = cfg.warmAdapterScale;
  }
  try {
    const jobId = await aceClient.warm(req, true);
    leveledConsole.log(`[Server] warm-on-startup: posted /warm dit=${cfg.warmDit}${cfg.warmAdapter ? ` adapter=${cfg.warmAdapter}` : ''} job=${jobId}`);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    leveledConsole.warn(`[Server] warm-on-startup: /warm failed (will warm on first user request instead): ${msg}`);
  }
}

// Only announce the listener to the updater once Express can answer health checks.
serve(app);
onListening();
function onListening() {
  // The stable launcher (release/updater/launcher.mjs) learns where to check health from this.
  if (LAUNCHER_PROTOCOL) process.send?.({ type: 'listening', port: (server.address() as { port: number }).port, host: config.server.host });
  leveledConsole.log(`[Server] HOT-Step CPP v${APP_VERSION}`);
  leveledConsole.log(`[Server] Listening on http://localhost:${config.server.port}`);
  if (!isLoopbackHost(config.server.host)) {
    leveledConsole.warn(`[Server] WARNING: bound to ${config.server.host}, reachable from other machines on the network.`);
    leveledConsole.warn('[Server] Unset SERVER_HOST to keep it local. Browser origins other than this host need CORS_ORIGINS.');
    if (!config.remoteLogin.enabled) {
      leveledConsole.warn('[Server] WARNING: HOTSTEP_REMOTE_LOGIN=off. Anyone who can reach this address controls HOT-Step without a login.');
    }
  } else if (config.workers.acceptToken) {
    leveledConsole.warn('[Server] WORKER_TOKEN is set but the server only listens on loopback. Set SERVER_HOST=0.0.0.0 so the controlling PC can reach this worker.');
  }
  if (config.remoteLogin.setupKey && config.remoteLogin.setupKey.length < MIN_SETUP_KEY) {
    leveledConsole.warn(`[Server] HOTSTEP_SETUP_KEY is ignored: it needs at least ${MIN_SETUP_KEY} characters.`);
  }
  leveledConsole.log(`[Server] ace-server URL: ${config.aceServer.url}`);
  if (DATA_ROOT) leveledConsole.log(`[Server] Data folder: ${DATA_ROOT}`);
  leveledConsole.log(`[Server] Data directory: ${config.data.dir}`);
  leveledConsole.log('');
  leveledConsole.log(`  🎵 Open http://localhost:${config.server.port} in your browser`);
  leveledConsole.log('');
  maintenance.whenOpen(() => {
    // Durable audio queue: surface items a previous process left mid-submit,
    // then start submitting pending ones.
    startAudioIntentQueue();
    // Workflow jobs: mark jobs a previous process left running as interrupted,
    // then start pending ones.
    startWorkflowJobs();
    startUpdateCheck();
  });
}

// Graceful shutdown
let isShuttingDown = false;
async function shutdown() {
  if (isShuttingDown) return;
  isShuttingDown = true;

  leveledConsole.log('\n[Server] Shutting down...');

  // Kill any spawned training child (ace-train) FIRST. It is not detached and
  // not in a job object, so Node exiting without this leaves a GPU-resident
  // process (~3.2 GB) behind that competes with the engine the relaunched
  // server starts — routine with tsx watch's SIGTERM during dev.
  try { killActiveChildren(); } catch (err) { leveledConsole.error('[Server] killActiveChildren failed:', err); }

  // Cancel jobs and stop engine polling, then stop every engine — tree kill on
  // Windows, SIGTERM with a short grace and then SIGKILL elsewhere. Awaited:
  // exiting first left a busy engine running on its port for the next start
  // (#483). `suspend: false` — a shutdown is not a preprocess suspension, so
  // /api/generate must not answer with the "paused for training" message.
  await endWorkForShutdown();
  await stopAllEngines('Server shutting down', SHUTDOWN_GRACE_MS, { suspend: false });

  // Close HTTP server
  server.close(() => {
    leveledConsole.log('[Server] HTTP server closed');
  });

  // Close DB and logger. Marking this instance stopped first lets the other
  // copy recover anything of ours at once rather than after the heartbeat lapses.
  stopInstance();
  closeDb();
  closeLogger();
  leveledConsole.log('[Server] Goodbye!');

  // Force exit after a short delay to let response flush
  setTimeout(() => {
    process.exit(0);
  }, 1000);
}

process.on('SIGINT', () => void shutdown());
process.on('SIGTERM', () => void shutdown());
// Whatever path ends this process, no engine may outlive it on its port (#483).
process.on('exit', killEnginesNow);
if (LAUNCHER_PROTOCOL) {
  // The launcher stops a server through the updater shutdown path, and a
  // server whose launcher died stops rather than outlive it on the install.
  process.on('message', (m: any) => { if (m?.type === 'stop') void exitForLauncher(); });
  process.on('disconnect', () => void shutdown());
}
process.on('uncaughtException', (err) => {
  leveledConsole.error('[Server] Uncaught exception:', err);
});
process.on('unhandledRejection', (err) => {
  leveledConsole.error('[Server] Unhandled rejection:', err);
});
