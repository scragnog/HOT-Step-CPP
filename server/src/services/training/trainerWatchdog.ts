/** Allow cold model loads, sparse metrics and long steps on slower devices. */
export const TRAINER_IDLE_MS = 60 * 60_000;

/** Each non-blank output line buys the trainer another full idle interval. */
export function trainerWatchdog(onIdle: () => void, idleMs = TRAINER_IDLE_MS) {
  const onTimeout = () => {
    expired = true;
    onIdle();
  };
  let expired = false;
  let timer = setTimeout(onTimeout, idleMs);
  return {
    line(line: string) {
      if (expired || !line.trim()) return;
      clearTimeout(timer);
      timer = setTimeout(onTimeout, idleMs);
    },
    stop() { clearTimeout(timer); },
    get expired() { return expired; },
  };
}
