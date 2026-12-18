// SourcePanel.tsx — the left column of the repaint studio: what is being
// repainted, and how to change it.
//
// Split out of `RepaintStudio.tsx`. Two states, two very different panels: with
// a source loaded it is one card plus the waveform and the region selector;
// without one it is a drop zone and the library picker. Nothing here generates
// anything — every handler is the studio's.

import React from 'react';
import { FolderOpen, Loader2, Music, Upload, X } from 'lucide-react';

import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import type { Song } from '@/types';
import { RepaintWaveform } from '../RepaintWaveform';

export type SourcePanelProps = {
  sourceSong: Song | null;
  sourceName: string;
  sourceAudioUrl: string;
  isUploading: boolean;
  regionStart: number;
  regionEnd: number;
  onRegionChange: (start: number, end: number) => void;
  onDurationChange: (duration: number) => void;
  onClear: () => void;
  onUploadFile: (file: File) => void;
  onDrop: (e: React.DragEvent) => void;
  /** Library picker: shown between the drop zone and the pick button. */
  showLibrary: boolean;
  onToggleLibrary: () => void;
  librarySearch: string;
  onLibrarySearchChange: (value: string) => void;
  librarySongs: Song[];
  onSelectSong: (song: Song) => void;
};

export const SourcePanel: React.FC<SourcePanelProps> = (p) => {
  const { disguiseArtist } = useDisguiseMode();

  return (
    <div className="p-4 border-b border-white/5">
      <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2">
        <Music size={14} className="text-pink-400" />
        Source Track
      </h3>

      {p.sourceAudioUrl ? (
        /* Source loaded */
        <div className="space-y-3">
          <div className="flex items-center gap-3 px-3 py-2.5 rounded-xl bg-white/[0.03] border border-white/5">
            <div className="w-8 h-8 rounded-lg bg-pink-500/10 flex items-center justify-center flex-shrink-0">
              <Music size={14} className="text-pink-400" />
            </div>
            <div className="flex-1 min-w-0">
              <div className="text-sm font-medium text-white truncate">{p.sourceName}</div>
              {p.sourceSong?.artistName && (
                <div className="text-[10px] text-zinc-500 truncate">
                  {disguiseArtist(p.sourceSong.artistName)}
                </div>
              )}
            </div>
            <button
              onClick={p.onClear}
              className="w-6 h-6 rounded-md flex items-center justify-center text-zinc-500 hover:text-red-400 hover:bg-red-500/10 transition-colors"
              aria-label="Clear source" data-tooltip="Clear source"
            >
              <X size={12} />
            </button>
          </div>

          {/* Waveform with region selector */}
          <RepaintWaveform
            audioUrl={p.sourceAudioUrl}
            regionStart={p.regionStart}
            regionEnd={p.regionEnd}
            onRegionChange={p.onRegionChange}
            onDurationChange={p.onDurationChange}
          />
        </div>
      ) : (
        /* Empty state — upload or pick from library */
        <div className="space-y-3">
          {/* Upload drop zone */}
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={p.onDrop}
            className="relative border-2 border-dashed border-white/10 rounded-xl p-6 text-center
            hover:border-pink-500/30 hover:bg-pink-500/5 transition-colors cursor-pointer group"
            onClick={() => {
              const input = document.createElement('input');
              input.type = 'file';
              input.accept = 'audio/*';
              input.onchange = (e) => {
                const file = (e.target as HTMLInputElement).files?.[0];
                if (file) p.onUploadFile(file);
              };
              input.click();
            }}
          >
            {p.isUploading ? (
              <Loader2 size={24} className="mx-auto text-pink-400 animate-spin" />
            ) : (
              <>
                <Upload
                  size={24}
                  className="mx-auto text-zinc-500 group-hover:text-pink-400 transition-colors mb-2"
                />
                <p className="text-xs text-zinc-500 group-hover:text-zinc-400">
                  Drop audio file or click to upload
                </p>
              </>
            )}
          </div>

          {/* Pick from library button */}
          <button
            onClick={p.onToggleLibrary}
            className="w-full px-3 py-2 rounded-xl bg-white/[0.03] border border-white/5
            text-xs text-zinc-400 hover:text-white hover:border-pink-500/30
            transition-colors flex items-center justify-center gap-2"
          >
            <FolderOpen size={12} />
            {p.showLibrary ? 'Hide Library' : 'Pick from Library'}
          </button>

          {/* Library picker */}
          {p.showLibrary && (
            <div className="border border-white/5 rounded-xl overflow-hidden max-h-[300px] flex flex-col">
              <div className="p-2 border-b border-white/5">
                <input
                  value={p.librarySearch}
                  onChange={(e) => p.onLibrarySearchChange(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-black/20 border border-white/10
                  text-xs text-white placeholder-zinc-600 focus:outline-none focus:border-pink-500"
                  placeholder="Search library..."
                />
              </div>
              <div className="flex-1 overflow-y-auto">
                {p.librarySongs.length === 0 ? (
                  <div className="p-4 text-center text-xs text-zinc-600">No tracks found</div>
                ) : (
                  p.librarySongs.slice(0, 50).map((song) => (
                    <button
                      key={song.id}
                      onClick={() => p.onSelectSong(song)}
                      className="w-full text-left px-3 py-2 hover:bg-white/5 transition-colors
                      border-b border-white/[0.02] last:border-0 flex items-center gap-2"
                    >
                      <div className="flex-1 min-w-0">
                        <div className="text-xs text-white truncate">
                          {song.title || 'Untitled'}
                        </div>
                        <div className="text-[10px] text-zinc-500 truncate">
                          {disguiseArtist(song.artistName || '')}{' '}
                          {song.duration
                            ? `· ${typeof song.duration === 'number' ? Math.round(song.duration) + 's' : song.duration}`
                            : ''}
                        </div>
                      </div>
                    </button>
                  ))
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
