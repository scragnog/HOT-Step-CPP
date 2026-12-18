import { HintButton } from '@/components/shared/controls/HintButton';
import { hasWildcards } from '@/utils/wildcardUtils';
import type { StormLiveCtx } from '../liveControlsContext';

export function LivePromptSection({ ctx }: { ctx: StormLiveCtx }) {
  const {
    t,
    received,
    persistStyle,
    onPersistStyleChange,
    persistLyrics,
    onPersistLyricsChange,
    streamPrompt,
    onStreamPromptChange,
    streamLyrics,
    onStreamLyricsChange,
    promptTab,
    setPromptTab,
    autoExpand,
    setAutoExpand,
    handleExpandWildcards,
    loraTrigger,
    setLoraTrigger,
    beatIntroOutro,
    setBeatIntroOutro,
    introOutroBars,
    setIntroOutroBars,
    stuckStyle,
    stuckLyrics,
    handleUnstick,
    styleTextareaRef,
    lyricsTextareaRef,
    sendFlash,
    handleSend,
  } = ctx;
  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-1">
        <button
          onClick={() => setPromptTab('style')}
          className={`text-[10px] px-2 py-0.5 rounded-md font-medium transition-colors ${promptTab === 'style' ? 'bg-pink-600 text-white' : 'text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-300 hover:bg-zinc-200 dark:hover:bg-zinc-800'}`}
        >
          🎨 Style
        </button>
        <button
          onClick={() => onPersistStyleChange(!persistStyle)}
          data-tooltip={persistStyle ? 'Style persists after Send' : 'Style clears after Send'}
          className={`text-[9px] px-1 py-0.5 rounded transition-colors ${persistStyle ? 'text-pink-600 dark:text-pink-400' : 'text-zinc-400 dark:text-zinc-600 hover:text-zinc-600 dark:hover:text-zinc-400'}`}
        >
          {persistStyle ? '📌' : '·'}
        </button>
        <div className="w-px h-3 bg-zinc-200 dark:bg-zinc-700 mx-0.5" />
        <button
          onClick={() => setPromptTab('lyrics')}
          className={`text-[10px] px-2 py-0.5 rounded-md font-medium transition-colors ${promptTab === 'lyrics' ? 'bg-violet-600 text-white' : 'text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-300 hover:bg-zinc-200 dark:hover:bg-zinc-800'}`}
        >
          🎤 Lyrics
        </button>
        <button
          onClick={() => onPersistLyricsChange(!persistLyrics)}
          data-tooltip={persistLyrics ? 'Lyrics persist after Send' : 'Lyrics clear after Send'}
          className={`text-[9px] px-1 py-0.5 rounded transition-colors ${persistLyrics ? 'text-violet-600 dark:text-violet-400' : 'text-zinc-400 dark:text-zinc-600 hover:text-zinc-600 dark:hover:text-zinc-400'}`}
        >
          {persistLyrics ? '📌' : '·'}
        </button>
      </div>

      {/* Wildcard controls */}
      <div className="flex items-center gap-1.5 min-h-[18px]">
        {promptTab === 'style' && hasWildcards(streamPrompt) && (
          <HintButton
            onClick={() => handleExpandWildcards('style')}
            label={t('storm.live.expandStyle', 'Expand wildcards in style')}
            info={t(
              'storm.live.expandStyleInfo',
              'Resolves every {A|B} choice in the style once, using the current slot seed.',
            )}
            ariaLabel={t('storm.live.expandStyle', 'Expand wildcards in style')}
            className="text-[9px] px-1.5 py-0.5 rounded bg-pink-500/15 text-pink-700 dark:text-pink-300 hover:bg-pink-500/25 transition-colors font-mono"
          >
            {'{·}'} expand
          </HintButton>
        )}
        {promptTab === 'lyrics' && hasWildcards(streamLyrics) && (
          <HintButton
            onClick={() => handleExpandWildcards('lyrics')}
            label={t('storm.live.expandLyrics', 'Expand wildcards in lyrics')}
            info={t(
              'storm.live.expandLyricsInfo',
              'Resolves every {A|B} choice in the lyrics once, using the current slot seed.',
            )}
            ariaLabel={t('storm.live.expandLyrics', 'Expand wildcards in lyrics')}
            className="text-[9px] px-1.5 py-0.5 rounded bg-violet-500/15 text-violet-700 dark:text-violet-300 hover:bg-violet-500/25 transition-colors font-mono"
          >
            {'{·}'} expand
          </HintButton>
        )}
        <button
          onClick={() => setAutoExpand((v) => !v)}
          data-tooltip={
            autoExpand
              ? 'Auto-expand ON: wildcards resolved before each Send'
              : 'Auto-expand OFF'
          }
          className={`text-[9px] px-1.5 py-0.5 rounded transition-colors ml-auto ${
            autoExpand
              ? 'bg-pink-500/15 text-pink-700 dark:text-pink-300 hover:bg-pink-500/25'
              : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-800'
          }`}
        >
          ⚄ auto
        </button>
      </div>

      {/* LoRA trigger word */}
      {promptTab === 'style' && (
        <div className="flex items-center gap-1.5">
          <span className="text-[9px] text-zinc-500 dark:text-zinc-400 shrink-0">🔌 LoRA</span>
          <input
            type="text"
            value={loraTrigger}
            onChange={(e) => setLoraTrigger(e.target.value)}
            placeholder="trigger word (prepended to style)"
            className="flex-1 min-w-0 px-1.5 py-0.5 rounded bg-zinc-50 dark:bg-zinc-900 border border-zinc-300 dark:border-zinc-800 text-[9px] text-zinc-700 dark:text-zinc-400 placeholder:text-zinc-400 dark:placeholder:text-zinc-700 outline-none focus:border-pink-500/40 transition-colors"
          />
        </div>
      )}

      {/* Beat intro/outro for DJ crossfading */}
      {promptTab === 'style' && (
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setBeatIntroOutro(!beatIntroOutro)}
            className={`text-[9px] px-1.5 py-0.5 rounded font-medium transition-colors shrink-0 ${
              beatIntroOutro
                ? 'bg-pink-500/15 text-pink-700 dark:text-pink-300'
                : 'text-zinc-500 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-800 hover:text-zinc-900 dark:hover:text-zinc-200'
            }`}
          >
            🥁 Beat I/O
          </button>
          {beatIntroOutro && (
            <>
              <span className="text-[9px] text-zinc-500 dark:text-zinc-400">bars:</span>
              {([1, 2, 4, 8] as const).map((n) => (
                <button
                  key={n}
                  onClick={() => setIntroOutroBars(n)}
                  className={`text-[9px] w-5 h-4 rounded font-medium transition-colors ${
                    introOutroBars === n
                      ? 'bg-pink-600 text-white'
                      : 'text-zinc-500 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-800'
                  }`}
                >
                  {n}
                </button>
              ))}
            </>
          )}
        </div>
      )}

      {stuckStyle && promptTab === 'style' && (
        <div className="flex items-center gap-1 px-1.5 py-0.5 rounded bg-pink-500/10 border border-pink-500/20">
          <span className="text-[9px] text-pink-700 dark:text-pink-400 flex-1 truncate">
            📌 stuck: {stuckStyle.slice(0, 30)}
            {stuckStyle.length > 30 ? '…' : ''}
          </span>
          <button
            onClick={() => handleUnstick('style')}
            className="text-[9px] text-zinc-500 dark:text-zinc-400 hover:text-red-500 transition-colors shrink-0"
          >
            ✕
          </button>
        </div>
      )}
      {stuckLyrics && promptTab === 'lyrics' && (
        <div className="flex items-center gap-1 px-1.5 py-0.5 rounded bg-violet-500/10 border border-violet-500/20">
          <span className="text-[9px] text-violet-700 dark:text-violet-400 flex-1 truncate">
            📌 stuck: {stuckLyrics.split('\n')[0].slice(0, 30)}…
          </span>
          <button
            onClick={() => handleUnstick('lyrics')}
            className="text-[9px] text-zinc-500 dark:text-zinc-400 hover:text-red-500 transition-colors shrink-0"
          >
            ✕
          </button>
        </div>
      )}

      {promptTab === 'style' ? (
        <textarea
          ref={styleTextareaRef}
          value={streamPrompt}
          onChange={(e) => onStreamPromptChange(e.target.value)}
          placeholder={t('storm.live.newStylePlaceholder', 'New style for next slot…')}
          rows={2}
          className="w-full px-2 py-1.5 rounded-md bg-zinc-50 dark:bg-zinc-800 border border-zinc-300 dark:border-zinc-700 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none resize-none focus:border-pink-500/50 transition-colors"
        />
      ) : (
        <textarea
          ref={lyricsTextareaRef}
          value={streamLyrics}
          onChange={(e) => onStreamLyricsChange(e.target.value)}
          placeholder={t('storm.live.newLyricsPlaceholder', 'Lyrics for next slot…')}
          rows={2}
          className="w-full px-2 py-1.5 rounded-md bg-zinc-50 dark:bg-zinc-800 border border-zinc-300 dark:border-zinc-700 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none resize-none focus:border-violet-500/50 transition-colors"
        />
      )}

      <div className="flex gap-1">
        <button
          onClick={handleSend}
          className={`flex-1 px-2.5 py-1.5 rounded-md text-white text-[10px] font-medium transition-all ${sendFlash === 'sent' ? 'bg-green-600 scale-[0.98]' : 'bg-pink-600 hover:bg-pink-500'}`}
        >
          {sendFlash === 'sent' ? `✓ slot ${received + 2}` : 'Send'}
        </button>
        {/* Stick button removed — pin (📌) auto-sticks on Send */}
      </div>
    </div>
  );
}
