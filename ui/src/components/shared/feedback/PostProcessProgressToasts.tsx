// PostProcessProgressToasts.tsx — live progress of post-processing runs, shown
// in the app's toast stack with every other notification.
//
// A pass takes minutes and runs server-side, so its progress has to be visible
// from anywhere (a pass can start from the Library, which has no activity
// sidebar). It used to be a floating card over the player bar that covered the
// waveform and timeline controls (issue 418); it is one toast per run now, updated in
// place as the stage changes, keyed by song id.
//
// A finished run shows its tick and closes itself. Failures are not shown here:
// PostProcessFailureToasts owns them (they stay until dismissed and carry the
// retry/undo actions), so this component only retires the progress toast.

import React, { useEffect, useRef } from 'react';
import { toast } from 'react-toastify';
import { usePostProcessRunList, type PostProcessRun } from '@/stores/postProcessStore';

const toastIdFor = (songId: string) => `pp:${songId}`;

function body(run: PostProcessRun, done: boolean): React.ReactNode {
  return (
    <div className="flex max-w-[340px] flex-col">
      <span className="truncate text-[11px] font-semibold">{run.title || 'Untitled'}</span>
      <span className="truncate text-[11px] opacity-80">
        {done ? 'Post-processing complete' : run.stage || 'Working...'}
      </span>
    </div>
  );
}

export const PostProcessProgressToasts: React.FC = () => {
  const runs = usePostProcessRunList();
  const shown = useRef(new Set<string>());

  useEffect(() => {
    const live = new Set<string>();
    for (const run of runs) {
      const done = run.status === 'succeeded';
      if (run.status === 'failed') continue; // PostProcessFailureToasts owns failures
      live.add(run.songId);
      const id = toastIdFor(run.songId);
      const options = done
        ? { type: 'success' as const, isLoading: false, autoClose: 3000, closeOnClick: true }
        : {
            type: 'default' as const,
            isLoading: true,
            autoClose: false as const,
            closeOnClick: false,
          };
      if (toast.isActive(id)) {
        toast.update(id, { render: body(run, done), ...options });
      } else if (!done) {
        // A finished run whose toast the user already closed stays closed.
        toast(body(run, done), { toastId: id, ...options });
      }
      shown.current.add(run.songId);
    }
    // A run that vanished (reverted, pruned) or failed takes its progress toast with it.
    for (const songId of [...shown.current]) {
      if (live.has(songId)) continue;
      shown.current.delete(songId);
      toast.dismiss(toastIdFor(songId));
    }
  }, [runs]);

  return null;
};

