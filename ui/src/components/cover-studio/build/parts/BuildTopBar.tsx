import { ArrowLeft, MoreHorizontal } from 'lucide-react';
import { confirmAction } from '@/stores/confirmStore';
import { confirmDeleteEntity } from '@/utils/confirmations';
import type { PageProps } from '../buildPageTypes';
import type { useBuildState } from '../hooks/useBuildState';

export function BuildTopBar({
  p,
  b,
}: {
  p: PageProps;
  b: ReturnType<typeof useBuildState>;
}) {
  const { menu, setMenu, s, undo } = b;
  return (
    <div className="flex flex-wrap items-center gap-3 border-b border-zinc-200 dark:border-white/10 px-4 py-2">
      <button
        type="button"
        onClick={p.onBack}
        className="flex items-center gap-1 text-xs text-zinc-600 dark:text-zinc-300 hover:text-cyan-600"
      >
        <ArrowLeft className="w-3.5 h-3.5" />
        {p.backLabel ?? 'Prepare'}
      </button>
      <p className="min-w-0 flex-1 truncate text-sm font-semibold text-zinc-900 dark:text-white">
        {p.title}
      </p>
      <div className="relative">
        <button
          type="button"
          onClick={() => setMenu((m) => !m)}
          disabled={!s}
          aria-label="Build actions"
          className="rounded p-1.5 text-zinc-500 hover:bg-zinc-200 dark:hover:bg-white/10 disabled:opacity-40"
        >
          <MoreHorizontal className="w-4 h-4" />
        </button>
        {menu && s && (
          <div
            className="absolute right-0 top-8 z-20 w-44 rounded-lg border border-zinc-200 dark:border-white/10 bg-white dark:bg-zinc-900 py-1 text-xs shadow-xl"
            onMouseLeave={() => setMenu(false)}
          >
            <button
              type="button"
              disabled={!s.kept.length}
              onClick={() => {
                setMenu(false);
                undo();
              }}
              className="block w-full px-3 py-1.5 text-left hover:bg-zinc-100 dark:hover:bg-white/5 disabled:opacity-40"
            >
              Undo last keep
            </button>
            <button
              type="button"
              disabled={!s.kept.length}
              onClick={() => {
                setMenu(false);
                p.onSave();
              }}
              data-tooltip="Render everything kept so far as a library song; this ends the build"
              className="block w-full px-3 py-1.5 text-left hover:bg-zinc-100 dark:hover:bg-white/5 disabled:opacity-40"
            >
              Save the song so far
            </button>
            <button
              type="button"
              onClick={() => {
                setMenu(false);
                p.onStartOver();
              }}
              className="block w-full px-3 py-1.5 text-left text-red-500 hover:bg-zinc-100 dark:hover:bg-white/5"
            >
              Start over
            </button>
            <button
              type="button"
              onClick={() => {
                setMenu(false);
                void confirmAction(
                  confirmDeleteEntity({ entity: 'build', consequences: ['all of its takes'] }),
                ).then((ok) => {
                  if (ok) p.onDeleteBuild();
                });
              }}
              className="block w-full px-3 py-1.5 text-left text-red-500 hover:bg-zinc-100 dark:hover:bg-white/5"
            >
              Delete build
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
