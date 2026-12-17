// confirmStore.ts — one promise-based dialog for the whole app.
//
// `window.confirm` and `window.prompt` render unstyled browser modals that
// cannot be themed, block the event loop, ignore the app's typography and
// cannot say "Delete" where the app says "Remove". Call sites await these
// instead: the request is queued here, ConfirmHost/PromptHost render the
// shared dialogs, and the promise resolves with the user's answer. The
// dialogs keep `window`'s contracts — confirm resolves `false` on cancel and
// prompt resolves `null` — so a migrated call site reads the same as before.

import { create } from 'zustand';

export interface ConfirmRequest {
  /** Question shown as the dialog's heading, e.g. "Delete this run?" */
  title: string;
  /** What exactly will be removed. Say what cannot be undone. */
  message: string;
  /** Defaults to the shared "Confirm". Say the verb: "Delete", "Replace". */
  confirmLabel?: string;
  /** Red confirm button for anything destructive. */
  danger?: boolean;
}

export interface PromptRequest {
  /** Question shown as the dialog's heading, e.g. `Set a custom image for X`. */
  title: string;
  /** Optional supporting line under the heading. */
  message?: string;
  /** Label for the text field. */
  label?: string;
  placeholder?: string;
  /** Seed for the field, e.g. the value being edited. */
  defaultValue?: string;
  /** Defaults to the shared "Confirm". Say the verb: "Use image". */
  confirmLabel?: string;
  /** An empty answer is meaningful (clearing a value); by default it is refused. */
  allowEmpty?: boolean;
}

interface PendingBase {
  /** Distinguishes two requests so a host can reseed a controlled field. */
  id: number;
}

export type PendingConfirm = PendingBase &
  ConfirmRequest & {
    kind: 'confirm';
    resolve: (ok: boolean) => void;
  };

export type PendingPrompt = PendingBase &
  PromptRequest & {
    kind: 'prompt';
    resolve: (value: string | null) => void;
  };

export type PendingDialog = PendingConfirm | PendingPrompt;

interface ConfirmState {
  pending: PendingDialog | null;
  ask: (request: ConfirmRequest) => Promise<boolean>;
  askText: (request: PromptRequest) => Promise<string | null>;
  settle: (ok: boolean) => void;
  answer: (value: string | null) => void;
}

let nextId = 1;

/** Answer a displaced request with the cancel value its caller expects. */
function cancel(pending: PendingDialog): void {
  if (pending.kind === 'confirm') pending.resolve(false);
  else pending.resolve(null);
}

export const useConfirmStore = create<ConfirmState>((set, get) => ({
  pending: null,
  ask: (request) =>
    new Promise<boolean>((resolve) => {
      // Only one dialog can be up. A newer request displaces the older one and
      // answers it "no", so a stale prompt can never be confirmed by a later click.
      const previous = get().pending;
      if (previous) cancel(previous);
      set({
        pending: { ...request, kind: 'confirm', id: nextId++, resolve },
      });
    }),
  askText: (request) =>
    new Promise<string | null>((resolve) => {
      const previous = get().pending;
      if (previous) cancel(previous);
      set({
        pending: { ...request, kind: 'prompt', id: nextId++, resolve },
      });
    }),
  settle: (ok) => {
    const pending = get().pending;
    if (!pending || pending.kind !== 'confirm') return;
    set({ pending: null });
    pending.resolve(ok);
  },
  answer: (value) => {
    const pending = get().pending;
    if (!pending || pending.kind !== 'prompt') return;
    set({ pending: null });
    pending.resolve(value);
  },
}));

/** Ask the user to confirm; resolves true only when they press the confirm button. */
export const confirmAction = (request: ConfirmRequest): Promise<boolean> =>
  useConfirmStore.getState().ask(request);

/** Ask the user for a line of text; resolves null when they cancel. */
export const askText = (request: PromptRequest): Promise<string | null> =>
  useConfirmStore.getState().askText(request);
