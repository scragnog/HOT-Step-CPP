// Toast.tsx — the app's one way to show a toast.
//
// Everything goes to the react-toastify stack mounted in main.tsx: top right,
// stacked, auto-dismissing, paused on hover. Studios used to draw their own
// toast boxes in assorted corners; call notify() instead.
//
// The implementation is headless (`utils/toast.ts`) so stores and services can
// use the same levels without importing a component. This module stays as the
// UI-facing import path.

export { notify, type ToastType } from '@/utils/toast';
