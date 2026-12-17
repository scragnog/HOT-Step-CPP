// generationProvider.ts — resolving an album's generation provider against
// the cached provider list. Pure, so it is tested without the network.
// Split out of WrittenSongsTab.tsx so that file exports components only
// (react-refresh/only-export-components).

/** Falls back to the first cached provider when the wired-in selection is
 *  still empty — covers first-load clicks that land before the picker's own
 *  provider fetch resolves. Pure, so it's tested without the network. */
export function resolveGenerationProvider(
  model: { provider: string; model?: string },
  cachedProviders: Array<{ id: string; default_model: string }>,
): { provider: string; model?: string } {
  if (model.provider) return model;
  const first = cachedProviders[0];
  if (!first) return model;
  return { provider: first.id, model: model.model || first.default_model };
}
