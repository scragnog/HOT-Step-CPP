// useBarVisibility.ts — which clusters the top bar shows for the active backend.
//
// Gating is per capability, never per backend id (plan §2 principle 2), and an
// absent manifest is not treated as ACE's manifest unless ACE is the active
// backend — a manifest reporting the engine down is deliberately never cached
// (backendStore, issue #153), so the null window can last the whole session and
// borrowing ACE's answer would misdescribe which engine is generating. The
// comment that used to guard this block in GlobalParamBar moved with it.
//

import { useCapabilities } from '@/hooks/useCapabilities';
import { useBackendStore } from '@/stores/backendStore';

export interface BarVisibility {
  showModels: boolean;
  /** Backends that hold model choice as engine state get the generic picker. */
  useBackendModelPicker: boolean;
  showAdapters: boolean;
  /** ACE's adapter stack. SA3 has its own picker and never borrows it. */
  adaptersSupported: boolean;
  /** Stable Audio 3 owns the adapter picker while it is active. */
  isSa3: boolean;
  lmAdaptersSupported: boolean;
  /** MM3 rides the request, YuE2 merges into the resident weights. */
  lmAdaptersAreEngineState: boolean;
  /** Engine whose LM adapter picker uses the catalogue-driven Flash controls. */
  catalogueAdapters: boolean;
  heartmulaAdapters: boolean;
  showGeneration: boolean;
  useBackendGenPicker: boolean;
  showLm: boolean;
  /** ACE's CoT metadata LM — the only one with an on/off switch. */
  aceLm: boolean;
  showPostProcessing: boolean;
  postProcessingSupported: boolean;
}

export interface ModelsMissing {
  /** Active backend id, so the banner can re-arm on any backend switch. */
  backend?: string;
  backendName: string;
  hint?: string;
}

export function useBarVisibility(): {
  visibility: BarVisibility;
  activeBackendId?: string;
  /** Non-null only when the ACTIVE backend is reachable and its own weights are missing. */
  modelsMissing: ModelsMissing | null;
} {
  const { capabilities } = useCapabilities();
  const activeBackendId = useBackendStore((s) => s.activeBackendId);
  const backends = useBackendStore((s) => s.backends);
  // What to show while the active backend's manifest has not arrived.
  //
  // Every gate below used to default to ACE's answer whenever `capabilities`
  // was null, on the reasoning that the null window is a brief one at first
  // paint. It is not always brief: a manifest reporting the engine down is
  // deliberately never cached (backendStore, issue #153), so any backend whose
  // readiness probe answers "down" leaves this null for the whole session —
  // and the top bar then shows ACE's models, ACE's adapter stack, ACE's
  // sampler plugins and ACE's thinking LM while a completely different backend
  // is the one generating. That is not a loading state, it is a lie about
  // which engine the user is driving.
  //
  // So the fallback is now "ACE's shape only when ACE is actually active".
  // Another backend with no manifest yet gets the honest empty placeholder.
  const assumeAce = activeBackendId === 'ace';

  // Capability gating (docs/plans/multi-backend-architecture.md §4.5,
  // §2 principle 2): a loaded manifest decides; an absent one falls back to
  // `assumeAce` above, so ACE never flash-hides its own clusters while
  // /api/capabilities is in flight and no other backend ever borrows them.
  //
  // PostProcessingDropdown has no dedicated capability flag in the manifest
  // (BackendFeatureCapabilities has no stems/postprocess-shaped field) — it
  // mixes ACE-VAE-specific panels (PP-VAE, Spectral Lifter) with genuinely
  // backend-agnostic ones (Mastering, VST chain, per §3.4 of the plan doc).
  // Gated behind `plugins` as the closest existing flag per the task brief;
  // a future finer-grained pass could split the agnostic sub-panels out.
  // Models is gated on its own `models` flag, not on `lm`: MiniMax-Music3 has
  // a selectable quant ladder but no ACE-style LM stage, and the old
  // `features.lm` gate hid its model picker entirely.
  const showModels = capabilities ? capabilities.features.models !== false : assumeAce;
  // Which picker: backends that hold model choice as engine state (MM3 loads
  // and pins one quant) get the generic bucket-driven one; ACE keeps its own,
  // which writes per-request globalParams. Keyed on the capability, not on the
  // backend id (plan §2 principle 2).
  const useBackendModelPicker = !!capabilities && capabilities.features.lm === false;

  // Adapters / Post-Processing stay VISIBLE for every backend and render an
  // empty placeholder when the subsystem doesn't exist yet, rather than
  // vanishing — the clusters are part of the app's shape, and a missing
  // section reads as a bug. Their contents are still capability-gated inside.
  const showAdapters = true;
  const showPostProcessing = true;
  const adaptersSupported = assumeAce && (capabilities?.features.adapters ?? true);
  const isSa3 = activeBackendId === 'sa3';
  // A backend can have adapters without having ACE's adapter STACK: MM3's are
  // runtime LM LoRAs with their own strength dials and nothing else from that
  // UI (no merge/runtime modes, no per-section masking, no DiT group scales).
  // So the cluster has a third state between "ACE's panel" and "not yet".
  const lmAdaptersSupported = !!capabilities && capabilities.features.lmAdapters === true;
  // ...and a second split inside that third state. MM3's LM LoRA rides on the
  // generation request (dials are live per render); YuE2's is merged into the
  // resident weights at load, so choosing one is a POST that evicts the model.
  // Same cluster, different panel — keyed on the capability, never the backend
  // id (plan §2 principle 2).
  const lmAdaptersAreEngineState =
    lmAdaptersSupported && capabilities.features.lmAdapterSelectable === true;
  const catalogueAdapters =
    !!capabilities &&
    'lmAdapterCatalogue' in capabilities.features &&
    capabilities.features.lmAdapterCatalogue === true;
  const heartmulaAdapters = lmAdaptersAreEngineState && activeBackendId === 'heartmula';
  // Post-processing is NOT all-or-nothing. The VST chain, reference mastering
  // and StableStep read the sample rate from the audio rather than assuming
  // ACE's 48 kHz, so they work for any backend; only PP-VAE re-encode and
  // Spectral Lifter are genuinely ACE-model-coupled. Gate the cluster on the
  // agnostic subset and let the dropdown hide the coupled panels.
  const postProcessingSupported = capabilities
    ? capabilities.features.plugins || capabilities.features.postProcess !== false
    : assumeAce;

  // Generation is NOT only plugins — the seed lives here, and seed is
  // backend-agnostic. Gating the whole cluster on `plugins` left MiniMax-Music3
  // with no way to change the seed, so every render of a given prompt came back
  // identical. Show it whenever the backend has plugins, a seed, or any
  // declared extension knob; the contents pick themselves below.
  const backendHasGenControls =
    !!capabilities &&
    (capabilities.core?.seed !== false || (capabilities.extensions?.length ?? 0) > 0);
  const showGeneration = capabilities
    ? capabilities.features.plugins || backendHasGenControls
    : assumeAce;
  // ACE's dropdown is built around the Lua plugin registry; a backend without
  // it gets the generic seed + declared-extensions cluster instead.
  const useBackendGenPicker = !capabilities || !capabilities.features.plugins;

  // The LM cluster is not ACE-only. `features.lm` means "has ACE's CoT
  // metadata LM" — a stage that is optional and can be switched off. A backend
  // whose LM is an autoregressive planner has no such switch but very much has
  // LM controls, and it says so by declaring knobs `group: 'lm'`. Both
  // get the tab; only the first gets the on/off toggle, because only there does
  // skipping mean anything.
  const aceLm = capabilities ? capabilities.features.lm : assumeAce;
  const backendLmParams = (capabilities?.extensions ?? []).some((p) => p.group === 'lm');
  const showLm = aceLm || backendLmParams;

  // capabilities().core.modelsMissing is true only when the ACTIVE backend is
  // reachable and ITS OWN weight files specifically weren't found — never for
  // engine-down or corrupt-file cases (docs/plans/yue2/01-seam-design.md
  // §4.2). Was gated on `backend === 'minimax-m3'`; any backend can report it
  // now (YuE2 will), so the gate reads only the flag. Surfacing stays
  // opt-in: a dismissible banner pointing at the Model Manager, never an
  // auto-started multi-GB download.
  const modelsMissing: ModelsMissing | null =
    capabilities?.core?.modelsMissing === true
      ? {
          backend: capabilities.backend,
          backendName:
            backends.find((b) => b.id === capabilities.backend)?.displayName ||
            capabilities.backend ||
            '',
          hint:
            typeof capabilities.core.modelsMissingHint === 'string'
              ? capabilities.core.modelsMissingHint
              : undefined,
        }
      : null;

  return {
    activeBackendId,
    modelsMissing,
    visibility: {
      showModels,
      useBackendModelPicker,
      showAdapters,
      adaptersSupported,
      isSa3,
      lmAdaptersSupported,
      lmAdaptersAreEngineState,
      catalogueAdapters,
      heartmulaAdapters,
      showGeneration,
      useBackendGenPicker,
      showLm,
      aceLm,
      showPostProcessing,
      postProcessingSupported,
    },
  };
}
