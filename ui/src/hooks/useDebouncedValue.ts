import { useEffect, useState } from 'react';

/**
 * `value`, but only after it has stopped changing for `ms`.
 *
 * For inputs whose consumer is expensive — filtering thousands of log lines or
 * dataset samples — the input stays immediate while the expensive derivation
 * runs on the settled value. A component that filters in render on every
 * keystroke re-filters the whole array per character typed.
 */
export function useDebouncedValue<T>(value: T, ms = 200): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return debounced;
}
