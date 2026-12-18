import { createContext } from 'react';
import type { UpdateRestartAttempt } from '../../services/updatesApi';

// App owns the attempt so replacing Settings with a liveness screen cannot
// discard it. Settings starts the attempt only after apply returns 202.
export const UpdateRestartContext = createContext<{
  attempt: UpdateRestartAttempt | null;
  setAttempt: (attempt: UpdateRestartAttempt) => void;
} | null>(null);
