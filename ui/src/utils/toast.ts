// toast.ts — the app's one toast entry point, headless so stores and services
// can use it without importing a component.
//
// `react-toastify`'s `toast` was called 67 times across 19 files with
// inconsistent wording and colours: the same failure was an error in one
// studio and a default toast in another. These wrappers name the level, and
// `notify` keeps the old string-only call sites working by reading the
// wording. `toast.loading` / `toast.update` stay on react-toastify where a
// caller genuinely needs a handle.

import { toast, type Id, type ToastOptions } from 'react-toastify';
import type { ReactNode } from 'react';

export type ToastType = 'success' | 'error' | 'info' | 'warning';

// A word match decides the colour for callers that pass no type, so the
// studios' old string-only showToast calls keep working; pass a type where the
// wording is ambiguous.
const FAILURE =
  /\b(fail(ed|ure)?|error|not found|invalid|lost|not authenticated|could not|can't|cannot)\b/i;

/** Show a toast. Without a type, a message that reads as a failure is shown as an error. */
export function notify(message: string, type?: ToastType): void {
  toast(message, { type: type ?? (FAILURE.test(message) ? 'error' : 'default') });
}

export function toastSuccess(content: ReactNode, options?: ToastOptions): Id {
  return toast.success(content, options);
}

export function toastError(content: ReactNode, options?: ToastOptions): Id {
  return toast.error(content, options);
}

export function toastInfo(content: ReactNode, options?: ToastOptions): Id {
  return toast.info(content, options);
}

export function toastWarn(content: ReactNode, options?: ToastOptions): Id {
  return toast.warn(content, options);
}
