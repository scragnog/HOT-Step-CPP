interface SamplerPluginRequest {
  infer_method?: string;
  scheduler?: string;
  guidance_mode?: string;
  flow_shift?: number;
  apg_norm_threshold?: number;
  plugin_params?: Record<string, unknown>;
}

/** Picker defaults are populated even when plugins are off. Send plugin fields only
 *  after opt-in and when a supported picker names a plugin. */
export function samplerPlugins(
  params: Readonly<Record<string, unknown>>,
  shiftKey: 'heartmulaFlowShift' | 'flashFlowShift',
  { guidance = false } = {},
): SamplerPluginRequest {
  if (params.samplerPluginsEnabled !== true) return {};
  const out: SamplerPluginRequest = {};
  const picks = [
    ['inferMethod', 'infer_method'], ['scheduler', 'scheduler'],
    ...(guidance ? [['guidanceMode', 'guidance_mode'] as const] : []),
  ] as const;
  for (const [from, to] of picks) {
    const name = params[from];
    if (typeof name === 'string' && name) out[to] = name;
  }
  if (!Object.keys(out).length) return {};

  const shift = params[shiftKey] === undefined ? 1 : params[shiftKey];
  if (typeof shift !== 'number' || !Number.isFinite(shift) || shift < 0.01 || shift > 20) {
    throw new Error('schedule shift must be a number in 0.01..20');
  }
  out.flow_shift = shift;
  if (guidance && params.apgNormThreshold !== undefined) {
    const apg = Number(params.apgNormThreshold);
    if (Number.isFinite(apg) && apg >= 0 && apg <= 100) out.apg_norm_threshold = apg;
  }
  if (params.pluginParams && typeof params.pluginParams === 'object' && Object.keys(params.pluginParams).length) {
    out.plugin_params = params.pluginParams as Record<string, unknown>;
  }
  return out;
}
