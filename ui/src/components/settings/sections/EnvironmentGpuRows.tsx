// EnvironmentGpuRows.tsx — the GPU picker and worker rows of the Environment tab.
//
// Extracted from EnvironmentSection to keep each file under the
// 400-line budget. Everything here derives from the env form: the device picker
// maps a stored UUID (or a legacy index) onto the detected cards, and the worker
// toggles build the comma-separated UUID list the engine reads.

import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { isPresent } from '@/utils/guards';
import { settingsApi } from '@/services/api';
import type { EnvSettingsForm } from '../useEnvSettingsForm';
import { Toggle } from '../SettingsPrimitives';

type EngineWorkers = Awaited<ReturnType<typeof settingsApi.getEngineWorkers>>;

interface EnvironmentGpuRowsProps {
  form: EnvSettingsForm;
  engineWorkers: EngineWorkers | null;
}

export const EnvironmentGpuRows: React.FC<EnvironmentGpuRowsProps> = ({
  form,
  engineWorkers,
}) => {
  const {
    values: envValues,
    gpus: detectedGpus,
    change: handleEnvChange,
  } = form;

  const gpuRaw = (envValues.CUDA_VISIBLE_DEVICES || '').trim();
  const gpuMatch = gpuRaw
    ? gpuRaw.toLowerCase() === 'all'
      ? undefined
      : (detectedGpus.find((g) => g.uuid && g.uuid.toLowerCase() === gpuRaw.toLowerCase()) ??
        detectedGpus.find((g) => String(g.index) === gpuRaw))
    : undefined;
  const gpuSelectValue = gpuRaw.toLowerCase() === 'all' ? 'all' : gpuRaw ? (gpuMatch ? gpuMatch.uuid || String(gpuMatch.index) : gpuRaw) : '';
  const gpuSelectUnknown = !!gpuRaw && gpuRaw.toLowerCase() !== 'all' && !gpuMatch;

  const workerGpuSet = new Set(
    (envValues.ACESTEPCPP_WORKER_GPUS || '')
      .split(',')
      .map((x) => x.trim().toLowerCase())
      .filter(isPresent),
  );
  const toggleWorkerGpu = (uuid: string) => {
    const key = uuid.toLowerCase();
    const chosen = detectedGpus.filter((g) =>
      g.uuid
        ? g.uuid.toLowerCase() === key
          ? !workerGpuSet.has(key)
          : workerGpuSet.has(g.uuid.toLowerCase())
        : false,
    );
    handleEnvChange('ACESTEPCPP_WORKER_GPUS', chosen.map((g) => g.uuid).join(','));
  };

  return (
    <>
                {/* GPU Device selector — auto-detects available GPUs */}
                <div className="setting-row">
                  <div className="setting-info">
                    <ParamLabel
                      label="GPU Device"
                      className="setting-label"
                      info="Which GPU the engine should use. Auto picks the card with the most VRAM. All keeps every GPU visible (use GGML_BACKEND in .env to pick one). Pick a specific card to pin the engine to it instead. Requires a restart to take effect."
                    />
                  </div>
                  {detectedGpus.length > 0 ? (
                    <StyledSelect
                      id="env-CUDA_VISIBLE_DEVICES"
                      accent="emerald"
                      value={gpuSelectValue}
                      onChange={(v) => handleEnvChange('CUDA_VISIBLE_DEVICES', v)}
                      className="min-w-[180px] max-w-[360px]"
                      options={[
                        { value: '', label: 'Auto (most VRAM)' },
                        { value: 'all', label: 'All GPUs (keep all visible)' },
                        ...detectedGpus.map((gpu) => ({
                          value: gpu.uuid || String(gpu.index),
                          label: `GPU ${gpu.index}: ${gpu.name} (${Math.round(gpu.memoryMB / 1024)} GB)`,
                        })),
                        ...(gpuSelectUnknown
                          ? [{ value: gpuSelectValue, label: `${gpuSelectValue} (from .env)` }]
                          : []),
                      ]}
                    />
                  ) : (
                    <input
                      id="env-CUDA_VISIBLE_DEVICES"
                      className="env-input"
                      type="text"
                      value={envValues.CUDA_VISIBLE_DEVICES || ''}
                      onChange={(e) => handleEnvChange('CUDA_VISIBLE_DEVICES', e.target.value)}
                      placeholder="(auto)"
                      style={{ width: '80px', textAlign: 'center' }}
                    />
                  )}
                </div>

                {/* Multi-GPU (experimental) — one engine per ticked card. Only shown with 2+ detected
                  cards. With two or more ticked cards, jobs run in parallel, one per card. */}
                {detectedGpus.length > 1 && (
                  <div className="setting-row">
                    <div className="setting-info">
                      <ParamLabel
                        label="Multi-GPU workers"
                        className="setting-label"
                        meta="experimental · off by default"
                        info="Starts one engine per ticked card instead of one engine in total. Each model must fit in a single card's VRAM; a model is never split across cards. CUDA-only: Vulkan, CPU and Apple Silicon keep the single engine. With two or more cards ticked, jobs run in parallel, one per card; training, post-processing and previews still take every card. Leave all unticked for the normal single engine, which still uses the GPU Device pick above. Requires a restart to take effect."
                      />
                    </div>
                    <div className="flex flex-col gap-1">
                      {detectedGpus.map((gpu) => (
                        <label key={gpu.uuid || gpu.index} className="flex items-center gap-2">
                          <Toggle
                            id={`env-worker-gpu-${gpu.index}`}
                            disabled={!gpu.uuid}
                            checked={!!gpu.uuid && workerGpuSet.has(gpu.uuid.toLowerCase())}
                            onChange={() => toggleWorkerGpu(gpu.uuid)}
                          />
                          <span>{`GPU ${gpu.index}: ${gpu.name} (${Math.round(gpu.memoryMB / 1024)} GB)`}</span>
                        </label>
                      ))}
                    </div>
                  </div>
                )}

                {/* Per-worker engine status: shown once a second worker exists (after a restart with the opt-in set) */}
                {engineWorkers && engineWorkers.workers.length > 1 && (
                  <div className="setting-row">
                    <div className="setting-info">
                      <ParamLabel
                        label="Engine workers"
                        className="setting-label"
                        info="One row per running engine. w0 is the primary. “busy” means a job is running on that worker; a worker is only restarted while idle."
                      />
                    </div>
                    <div className="flex flex-col gap-1 text-sm">
                      {engineWorkers.workers.map((w) => {
                        const card = detectedGpus.find((g) => g.uuid && g.uuid === w.gpuUuid);
                        return (
                          <div key={w.id}>
                            {`${w.id}${w.primary ? ' (primary)' : ''} · ${card ? `GPU ${card.index}` : 'auto'} · port ${w.port} · ${w.ready ? 'ready' : w.status}${w.busy > 0 ? ' · busy' : ''}`}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
    </>
  );
};
