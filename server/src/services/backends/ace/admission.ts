// ace/admission.ts — host-memory admission for the ACE model set.
//
// The other backends answer "does this fit" from the engine (POST /heartmula/
// preflight, POST /mm3/preflight). ACE had no admission model at all, so
// /api/generate/preflight said "no VRAM admission model" and the first sign of a
// machine that could not hold the model set was the load itself — swap, or a
// killed session.
//
// This is the missing dry run, done from what is measurable without loading
// anything: the sizes of the files the request names, and how much host memory
// is actually available. It answers with the same GenerationPreflight contract
// the engine-backed preflights use, so the UI and the route do not care which
// backend produced it.
//
// Deliberately not a hard block: the estimate is the file size of every model
// the request touches, which over-counts a warm engine (models already resident)
// and cannot see VRAM at all. It is an admission *report* — `refused` means
// starting now is how the machine gets hurt, and the detail says so.

import type { GenerationPreflight } from '../../../contracts/generation.js';

const GiB = 2 ** 30;
const gib = (bytes: number) => Math.round((bytes / GiB) * 100) / 100;
const mib = (bytes: number) => Math.round(bytes / 2 ** 20);

/** Host memory to leave untouched by a load: the engine's own buffers, the
 *  allocator's headroom, and everything else the desktop is doing. Override with
 *  ACESTEPCPP_HOST_RESERVE_MB when a machine is tight on purpose. */
export const ACE_HOST_RESERVE_BYTES = (() => {
  const raw = process.env.ACESTEPCPP_HOST_RESERVE_MB;
  const mb = raw === undefined || raw.trim() === '' ? 1024 : Number(raw);
  return (Number.isFinite(mb) && mb >= 0 ? mb : 1024) * 2 ** 20;
})();

/** The model files a request will load, as the names the engine resolves. */
export interface AceModelPick {
  dit?: string;
  lm?: string;
  vae?: string;
  embedding?: string;
}

export interface AceAdmissionDeps {
  /** Size of a model file by its request name, or undefined when it is not on disk. */
  modelBytes(name: string): number | undefined;
  /** Host memory a new load can take right now, in bytes. */
  availableBytes(): number;
  /** Headroom to keep free; defaults to ACE_HOST_RESERVE_BYTES. */
  reserveBytes?: number;
  /** Advisory warning from the TRT-DiT adapter preflight, when any. */
  warning?: string;
}

const orUnknown = (detail: string): GenerationPreflight => ({ verdict: 'unknown', detail });

/** True when the selected ACE DiT is an ONNX/TensorRT model. */
export function isTrtDitModel(dit: string | undefined): boolean {
  const name = (dit ?? '').toLowerCase().replace(/\\/g, '/');
  return name.endsWith('.onnx') || /(^|\/)onnx(\/|$)/.test(name) || name.includes('.engine');
}

/** True when an ACE request carries any DiT adapter selection. */
export function hasAceAdapter(submission: Readonly<Record<string, unknown>>): boolean {
  const adapter = submission.adapter ?? submission.loraPath;
  if (typeof adapter === 'string' && adapter.trim().length > 0) return true;
  const stack = submission.adapters;
  return Array.isArray(stack) && stack.some(a => {
    if (typeof a === 'string') return a.trim().length > 0;
    return !!a && typeof a === 'object' && typeof (a as { name?: unknown }).name === 'string'
      && (a as { name: string }).name.trim().length > 0;
  });
}

/** Advisory warning for adapters on a TensorRT DiT before the render starts.
 *  `ioDtype` is the last engine load's recorded I/O dtype, or undefined when
 *  the engine has not been built yet. */
export function trtAdapterWarning(
  dit: string | undefined,
  adapterRequested: boolean,
  ioDtype?: string,
): string | undefined {
  if (!adapterRequested || !isTrtDitModel(dit)) return undefined;
  const dtype = (ioDtype ?? '').trim().toLowerCase();
  if (dtype && dtype !== 'bf16') {
    return `TensorRT DiT I/O is ${dtype}, not bf16: LoRA adapters will be skipped for this render.`;
  }
  if (!dtype) {
    return 'TensorRT DiT: LoRA adapters apply only to engines with bf16 I/O; an fp8 or fp32 engine will skip them before rendering.';
  }
  return undefined;
}

/**
 * Would the ACE model set this request names fit in host memory?
 *
 * `fits`     — every named file was measured and the sum leaves the reserve intact
 * `refused`  — the sum does not fit; loading now would push the machine into swap
 * `unknown`  — nothing was named, nothing could be measured, or no memory reading
 */
export function aceAdmission(pick: AceModelPick, deps: AceAdmissionDeps): GenerationPreflight {
  const names = [pick.dit, pick.lm, pick.vae, pick.embedding]
    .filter((name): name is string => typeof name === 'string' && name.length > 0);
  if (names.length === 0) {
    return orUnknown('the request names no ACE model files and the engine reported no defaults');
  }

  let need = 0;
  const missing: string[] = [];
  for (const name of names) {
    const bytes = deps.modelBytes(name);
    if (bytes === undefined) missing.push(name);
    else need += bytes;
  }
  if (need === 0) {
    return orUnknown(`no ACE model file could be measured on disk (${missing.join(', ')})`);
  }

  const available = deps.availableBytes();
  if (!Number.isFinite(available)) {
    return orUnknown('the host memory reading is unavailable');
  }
  const reserveRaw = deps.reserveBytes ?? ACE_HOST_RESERVE_BYTES;
  const reserve = Number.isFinite(reserveRaw) ? Math.max(0, reserveRaw) : ACE_HOST_RESERVE_BYTES;
  const free = available - reserve;
  const shared = { estimateGb: gib(need), freeGb: gib(Math.max(0, free)) };

  const warning = deps.warning ? { warning: deps.warning } : {};
  if (need <= free) {
    if (missing.length > 0) {
      // The measured files fit, but the whole named set was not measured: a
      // missing model could still push the load over the limit.
      return {
        ...shared,
        ...warning,
        verdict: 'unknown',
        detail:
          `measured ${names.length - missing.length} of ${names.length} ACE model file(s) at ${gib(need)} GiB, ` +
          `but could not measure ${missing.join(', ')} on disk`,
      };
    }
    return {
      ...shared,
      ...warning,
      verdict: 'fits',
      detail: `${names.length} model file(s) need ${gib(need)} GiB; ${gib(free)} GiB is free after a ${mib(reserve)} MiB reserve`,
    };
  }
  const unmeasured = missing.length ? ` (could not measure ${missing.join(', ')})` : '';
  return {
    ...shared,
    ...warning,
    verdict: 'refused',
    detail:
      `loading ${names.join(', ')} needs ${gib(need)} GiB of host memory${unmeasured}, but only ` +
      `${gib(Math.max(0, free))} GiB is free after a ${mib(reserve)} MiB reserve — ` +
      'close other applications or unload a model first',
  };
}
