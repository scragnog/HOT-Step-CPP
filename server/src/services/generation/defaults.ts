// Generation policy moved from globalParamsStore.getGlobalParams.
// The resolver lives in contracts/ so the UI shares it; re-exported here for the server's callers.

import { GENERATION_DEFAULTS } from '../../contracts/generationControls.js';

export { GENERATION_DEFAULTS };
export { resolveGenerationParams } from '../../contracts/resolveGenerationParams.js';
export type { GenerationResolverOptions } from '../../contracts/resolveGenerationParams.js';
