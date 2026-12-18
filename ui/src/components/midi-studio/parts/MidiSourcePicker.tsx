import { useRef } from 'react';
import { FolderOpen, Loader2, Music, Search, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { formatClock } from '@/utils/format/format';
import type { Song } from '@/types';

interface Props {
  showLibrary: boolean;
  onToggleLibrary: () => void;
  songs: Song[];
  librarySearch: string;
  onLibrarySearchChange: (value: string) => void;
  onSelectSong: (song: Song) => void;
  sourceName: string;
  onClearSource: () => void;
  isUploading: boolean;
  onUploadFile: (file: File) => void;
}

/** Source picker: a library track or a file from the user's PC. */
export function MidiSourcePicker({
  showLibrary,
  onToggleLibrary,
  songs,
  librarySearch,
  onLibrarySearchChange,
  onSelectSong,
  sourceName,
  onClearSource,
  isUploading,
  onUploadFile,
}: Props) {
  const { t } = useTranslation();
  const fileInputRef = useRef<HTMLInputElement>(null);

  return (
    <>
      <div className="flex items-center gap-3 flex-wrap">
        <button
          onClick={onToggleLibrary}
          className="px-3 py-2 rounded-lg text-xs font-medium flex items-center gap-2 bg-zinc-100 dark:bg-white/5 hover:bg-zinc-200 dark:hover:bg-white/10 text-zinc-700 dark:text-zinc-300 transition-colors"
        >
          <FolderOpen size={14} /> {t('midiStudio.chooseFromLibrary')}
        </button>
        <button
          onClick={() => fileInputRef.current?.click()}
          disabled={isUploading}
          className="px-3 py-2 rounded-lg text-xs font-medium flex items-center gap-2 bg-zinc-100 dark:bg-white/5 hover:bg-zinc-200 dark:hover:bg-white/10 text-zinc-700 dark:text-zinc-300 disabled:opacity-50 transition-colors"
        >
          {isUploading ? <Loader2 size={14} className="animate-spin" /> : <Music size={14} />}
          {t('midiStudio.uploadFile')}
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onUploadFile(f);
            e.target.value = '';
          }}
        />
        {sourceName ? (
          <span className="flex min-w-0 items-center gap-2 break-all text-sm text-zinc-800 dark:text-zinc-200">
            <Music size={14} className="text-pink-500 dark:text-pink-400" />
            {sourceName}
            <button
              onClick={onClearSource}
              className="text-zinc-400 hover:text-zinc-600 dark:hover:text-zinc-200"
            >
              <X size={14} />
            </button>
          </span>
        ) : (
          <span className="text-xs text-zinc-400 dark:text-zinc-500">
            {t('midiStudio.noTrackSelected')}
          </span>
        )}
      </div>

      {showLibrary && (
        <div className="mt-3 rounded-lg border border-zinc-200 dark:border-white/5 bg-zinc-50 dark:bg-black/20">
          <div className="p-2 border-b border-zinc-200 dark:border-white/5 flex items-center gap-2">
            <Search size={14} className="text-zinc-400 flex-shrink-0" />
            <input
              value={librarySearch}
              onChange={(e) => onLibrarySearchChange(e.target.value)}
              placeholder={t('midiStudio.searchLibrary')}
              className="flex-1 bg-transparent text-sm text-zinc-900 dark:text-white placeholder-zinc-400 outline-none"
            />
          </div>
          <div className="max-h-56 overflow-y-auto">
            {songs.length === 0 && (
              <div className="px-3 py-4 text-xs text-zinc-400 dark:text-zinc-500">
                {t('midiStudio.libraryEmpty')}
              </div>
            )}
            {songs.map((song) => (
              <button
                key={song.id}
                onClick={() => onSelectSong(song)}
                className="w-full text-left px-3 py-2 flex items-center justify-between gap-3 hover:bg-zinc-100 dark:hover:bg-white/5 transition-colors"
              >
                <span className="text-sm text-zinc-800 dark:text-zinc-200 truncate">
                  {song.title || t('midiStudio.untitled')}
                </span>
                <span className="text-[11px] text-zinc-400 flex-shrink-0">
                  {song.duration ? formatClock(Number(song.duration)) : ''}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </>
  );
}
