// adapterMethod.ts — the one place a training form's flags become an adapter
// method.
//
// The DiT, LM and MM3 forms all offer the same six methods and each carried its
// own copy of this union type and branch chain. They also disagreed about which
// flag wins, so a fix to the precedence had to be made three times. One helper
// keeps them the same by construction.

export type AdapterMethod = 'lokr' | 'lora' | 'dora' | 'hira' | 'loha' | 'hra';

/** The part of a form's state that decides the method. Every train form's state
 *  satisfies this structurally. */
export interface AdapterMethodFlags {
  /** 'lokr' switches the method outright; the rest are boolean flags. */
  adapterType?: string | null;
  dora?: boolean;
  hira?: boolean;
  loha?: boolean;
  hra?: boolean;
}

/** Each method's i18n suffixes, under a card's own namespace. The six train
 *  forms were growing the same table beside their buttons; it lives here so a
 *  new method gets its labels in one place. */
export const ADAPTER_METHOD_KEYS: Record<AdapterMethod, { label: string; info: string }> = {
  lokr: { label: 'adapterLokr', info: 'adapterTypeHint' },
  lora: { label: 'adapterLora', info: 'adapterTypeHint' },
  dora: { label: 'dora', info: 'doraInfo' },
  hira: { label: 'hira', info: 'hiraInfo' },
  loha: { label: 'loha', info: 'lohaInfo' },
  hra: { label: 'hra', info: 'hraInfo' },
};

/** Precedence: an explicit LoKr, then DoRA, HiRA, LoHa, HRA, else plain LoRA. */
export function methodOf(state: AdapterMethodFlags): AdapterMethod {
  return state.adapterType === 'lokr'
    ? 'lokr'
    : state.dora
      ? 'dora'
      : state.hira
        ? 'hira'
        : state.loha
          ? 'loha'
          : state.hra
            ? 'hra'
            : 'lora';
}
