// confirmations.ts — the vocabulary for asking before destroying something.
//
// Twenty-four call sites each wrote their own question, so the same action was
// worded three ways and half of them never said what could not be undone. These
// builders say it once: name the thing, list what goes with it, promise nothing
// is recoverable. They are pure, so they are testable without a renderer.
//
// Call sites await confirmAction(confirmDeleteEntity({...})). The strings are
// English defaults; pass `title`/`message` from `t()` where a screen translates.

import type { ConfirmRequest } from '@/stores/confirmStore';

/** "a, b and c" — the way a sentence lists things. */
export function joinList(items: string[]): string {
  if (items.length === 0) return '';
  if (items.length === 1) return items[0] ?? '';
  return `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

const consequenceLine = (consequences: string[]): string => {
  if (consequences.length === 0) return '';
  const list = joinList(consequences);
  return `${list.charAt(0).toUpperCase()}${list.slice(1)} will be removed. `;
};

/** One entity, optionally named, optionally with things that go with it. */
export function confirmDeleteEntity(opts: {
  entity: string;
  name?: string;
  consequences?: string[];
  title?: string;
  message?: string;
}): ConfirmRequest {
  const { entity, name, consequences = [], title, message } = opts;
  const subject = name ? `${entity} "${name}"` : `this ${entity}`;
  return {
    title: title ?? `Delete ${subject}?`,
    message: message ?? `${consequenceLine(consequences)}This cannot be undone.`,
    confirmLabel: 'Delete',
    danger: true,
  };
}

/** Several entities at once — bulk delete from a selection. */
export function confirmDeleteMany(opts: {
  entityPlural: string;
  count: number;
  consequences?: string[];
  title?: string;
  message?: string;
}): ConfirmRequest {
  const { entityPlural, count, consequences = [], title, message } = opts;
  return {
    title: title ?? `Delete ${count} ${entityPlural}?`,
    message: message ?? `${consequenceLine(consequences)}This cannot be undone.`,
    confirmLabel: `Delete ${count}`,
    danger: true,
  };
}

/** Unsaved or customised work is about to be replaced by defaults. */
export function confirmDiscardChanges(
  opts: {
    what?: string;
    title?: string;
    message?: string;
  } = {},
): ConfirmRequest {
  const { what = 'changes', title, message } = opts;
  return {
    title: title ?? `Discard ${what}?`,
    message: message ?? 'Your changes will be lost. This cannot be undone.',
    confirmLabel: 'Discard',
    danger: true,
  };
}

/** A saved preset will be replaced by the current settings. */
export function confirmOverwritePreset(opts: {
  name: string;
  title?: string;
  message?: string;
}): ConfirmRequest {
  const { name, title, message } = opts;
  return {
    title: title ?? `Replace the preset "${name}"?`,
    message: message ?? 'The settings it holds now are overwritten and cannot be recovered.',
    confirmLabel: 'Replace',
    danger: true,
  };
}

/** Abandon everything queued and in flight. */
export function confirmResetQueue(opts: {
  count: number;
  title?: string;
  message?: string;
}): ConfirmRequest {
  const { count, title, message } = opts;
  return {
    title: title ?? 'Reset the generation queue?',
    message:
      message ??
      `${count} active and pending ${count === 1 ? 'generation' : 'generations'} will be cancelled.`,
    confirmLabel: 'Reset',
    danger: true,
  };
}
