// gridChrome.tsx — the card chrome AlbumGrid and ArtistGrid had duplicated.
//
// Both grids draw the same things around a grid of cover cards: an "Add …"
// button with a Fetch/Manually dropdown, a context menu that has to stay inside
// its card, and a set of covers whose images failed to load. Each was copy-
// pasted between the two files, so a fix to the menu's resize handling or the
// popover's click-outside had to be made twice. The hooks live in
// useGridChrome.ts.

import { useRef } from 'react';
import { ChevronDown, PenLine, Plus, Search } from 'lucide-react';
import { useClickOutside } from '@/hooks/useClickOutside';

interface AddMenuButtonProps {
  /** "Add Album" / "Add Artist". */
  label: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** The "Fetch from Genius" row. */
  onFetch: () => void;
  /** The "Add Manually" row. */
  onManual: () => void;
  /** Trigger padding differs between the two headers. */
  className?: string;
}

/** The pink "Add …" trigger and its Fetch/Manually dropdown. The caller owns
 *  `open` because the dashed "add" card in the grid opens the same panel. */
export function AddMenuButton({
  label,
  open,
  onOpenChange,
  onFetch,
  onManual,
  className = 'py-2',
}: AddMenuButtonProps) {
  const btnRef = useRef<HTMLDivElement>(null);
  useClickOutside([btnRef], () => onOpenChange(false), open);

  return (
    <div className="relative min-w-0 max-w-full" ref={btnRef}>
      <button
        onClick={() => onOpenChange(!open)}
        className={`flex max-w-full min-w-0 items-center gap-2 px-4 ${className} rounded-xl bg-pink-600 hover:bg-pink-500 text-white text-sm font-semibold transition-all hover:scale-105 shadow-lg shadow-pink-600/20`}
      >
        <Plus className="w-4 h-4 flex-shrink-0" />
        <span className="truncate">{label}</span>
        <ChevronDown className="w-3.5 h-3.5 flex-shrink-0 opacity-70" />
      </button>
      {open && (
        <div className="absolute right-0 top-full mt-1 z-30 min-w-[180px] rounded-xl bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 shadow-2xl py-1 animate-in fade-in slide-in-from-top-1">
          <button
            className="w-full flex items-center gap-2 px-3 py-2 text-sm text-zinc-700 dark:text-zinc-300 hover:bg-white/5 hover:text-white transition-colors"
            onClick={() => {
              onOpenChange(false);
              onFetch();
            }}
          >
            <Search className="w-3.5 h-3.5" />
            Fetch from Genius
          </button>
          <button
            className="w-full flex items-center gap-2 px-3 py-2 text-sm text-zinc-700 dark:text-zinc-300 hover:bg-white/5 hover:text-white transition-colors"
            onClick={() => {
              onOpenChange(false);
              onManual();
            }}
          >
            <PenLine className="w-3.5 h-3.5" />
            Add Manually
          </button>
        </div>
      )}
    </div>
  );
}
