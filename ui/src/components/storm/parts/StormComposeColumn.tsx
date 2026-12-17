import { useTranslation } from 'react-i18next';
import { Music } from 'lucide-react';
import { HintButton } from '@/components/shared/controls/HintButton';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { expandWildcards, hasWildcards } from '@/utils/wildcardUtils';
import type { LyricsMode } from '../StormLiveControls';
import type { useStormPageState } from '../hooks/useStormPageState';

type State = ReturnType<typeof useStormPageState>;

export function StormComposeColumn({ sp }: { sp: State }) {
  const { t } = useTranslation();
  const {
    caption, setCaption, streamSeed, autoExpand, setAutoExpand, loraTrigger, setLoraTrigger,
    beatIntro, setBeatIntro, introBars, setIntroBars, instrumental, setInstrumental, lyrics,
    setLyrics, lyricsMode, setLyricsMode, negPrompt, setNegPrompt,
  } = sp;
  return (
    <>
                  {/* Left — Compose */}
                  <div className="w-full xl:w-[360px] xl:min-w-[220px] xl:shrink xl:overflow-y-auto hide-scrollbar p-4 space-y-3 border-b xl:border-b-0 xl:border-r border-zinc-200 dark:border-zinc-800/60">
                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <ParamLabel
                          label="Style"
                          className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
                          info="The style caption for the stream. Supports {A|B|C} wildcard syntax, expandable in place with the wildcard button. Combined with the LoRA trigger word and beat intro/outro text before sending."
                        />
                        <div className="flex items-center gap-1">
                          {hasWildcards(caption) && (
                            <HintButton
                              onClick={() => setCaption(expandWildcards(caption, streamSeed, 0))}
                              label={t('storm.expandWildcards', 'Expand wildcards')}
                              info={t(
                                'storm.expandWildcardsInfo',
                                'Resolves every {A|B} choice in this field once, using the stream seed.',
                              )}
                              ariaLabel={t('storm.expandWildcards', 'Expand wildcards')}
                              className="text-[9px] px-1.5 py-0.5 rounded font-medium bg-pink-500/15 text-pink-700 dark:text-pink-300 hover:bg-pink-500/25 transition-colors"
                            >
                              {'{·}'} expand
                            </HintButton>
                          )}
                          <button
                            onClick={() => setAutoExpand((v) => !v)}
                            data-tooltip={
                              autoExpand
                                ? 'Auto-expand ON: wildcards resolve on Start'
                                : 'Auto-expand OFF'
                            }
                            className={`text-[9px] px-1.5 py-0.5 rounded font-medium transition-colors ${autoExpand ? 'bg-pink-500/15 text-pink-700 dark:text-pink-300 hover:bg-pink-500/25' : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-800'}`}
                          >
                            auto
                          </button>
                        </div>
                      </div>
                      <textarea
                        value={caption}
                        onChange={(e) => setCaption(e.target.value)}
                        rows={4}
                        placeholder="Dreamy indie folk, warm acoustic guitar…"
                        className="w-full px-2.5 py-2 rounded-lg bg-zinc-50 dark:bg-zinc-900 border border-zinc-300 dark:border-zinc-700 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-pink-500/40 transition-colors resize-y min-h-[80px]"
                      />
                    </div>
                    {/* LoRA + Beat */}
                    <div className="flex flex-col gap-1.5">
                      <div className="flex items-center gap-2">
                        <ParamLabel
                          label="LoRA"
                          className="text-[10px] text-zinc-500"
                          rootClassName="shrink-0 w-10"
                          info="A trigger word prepended to the style caption. Leave blank to render with no adapter styling."
                        />
                        <input
                          type="text"
                          value={loraTrigger}
                          onChange={(e) => setLoraTrigger(e.target.value)}
                          placeholder="trigger word"
                          className="flex-1 min-w-0 px-2 py-1 rounded bg-zinc-50 dark:bg-zinc-900 border border-zinc-300 dark:border-zinc-700 text-[11px] text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-pink-500/40 transition-colors"
                        />
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          onClick={() => setBeatIntro(!beatIntro)}
                          className={`text-[10px] px-2 py-0.5 rounded font-medium transition-colors shrink-0 ${beatIntro ? 'bg-pink-500/15 text-pink-700 dark:text-pink-300 border border-pink-500/30' : 'text-zinc-500 hover:bg-zinc-200 dark:hover:bg-zinc-800 hover:text-zinc-900 dark:hover:text-zinc-300 border border-zinc-300 dark:border-zinc-700'}`}
                        >
                          Beat I/O
                        </button>
                        {beatIntro && (
                          <div className="flex items-center gap-1">
                            <span className="text-[9px] text-zinc-600">bars:</span>
                            {[1, 2, 4, 8].map((n) => (
                              <button
                                key={n}
                                onClick={() => setIntroBars(n)}
                                className={`text-[9px] w-5 h-4 rounded font-medium transition-colors ${introBars === n ? 'bg-pink-600 text-white' : 'text-zinc-500 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-800'}`}
                              >
                                {n}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                    {/* Instrumental */}
                    <div className="flex items-center gap-2">
                      <Music size={13} className="text-zinc-500" />
                      <Toggle
                        accent="pink"
                        size="sm"
                        checked={instrumental}
                        onChange={setInstrumental}
                        label="Instrumental"
                        info="Skips lyrics and forces an instrumental generation. On: hides the Lyrics field and sends [Instrumental] instead, so only the caption shapes the arrangement. Off: uses whatever is written in Lyrics."
                      />
                    </div>
                    {/* Lyrics */}
                    {!instrumental && (
                      <div>
                        <div className="flex items-center justify-between mb-1">
                          <ParamLabel
                            label="Lyrics"
                            className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
                            info="Lyrics for the stream. The loop/cycle/shuffle buttons control how sections advance automatically as slots play: loop repeats the same lyrics, cycle steps through sections in order, shuffle picks a random unseen section each slot. Ignored when Instrumental is on."
                          />
                          <div className="flex items-center gap-1">
                            {hasWildcards(lyrics) && (
                              <HintButton
                                onClick={() => setLyrics(expandWildcards(lyrics, streamSeed, 0))}
                                label={t('storm.expandWildcards', 'Expand wildcards')}
                                info={t(
                                  'storm.expandWildcardsInfo',
                                  'Resolves every {A|B} choice in this field once, using the stream seed.',
                                )}
                                ariaLabel={t('storm.expandWildcards', 'Expand wildcards')}
                                className="text-[9px] px-1.5 py-0.5 rounded font-medium bg-pink-500/15 text-pink-700 dark:text-pink-300 hover:bg-pink-500/25 transition-colors"
                              >
                                {'{·}'} expand
                              </HintButton>
                            )}
                            <button
                              onClick={() => setAutoExpand((v) => !v)}
                              data-tooltip={autoExpand ? 'Auto-expand ON' : 'Auto-expand OFF'}
                              className={`text-[9px] px-1.5 py-0.5 rounded font-medium transition-colors ${autoExpand ? 'bg-pink-500/15 text-pink-700 dark:text-pink-300 hover:bg-pink-500/25' : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-800'}`}
                            >
                              auto
                            </button>
                            <div className="flex gap-0.5">
                              {(['loop', 'cycle', 'shuffle'] as LyricsMode[]).map((m) => (
                                <button
                                  key={m}
                                  onClick={() => setLyricsMode(m)}
                                  className={`text-[9px] px-1.5 py-0.5 rounded font-medium transition-colors ${lyricsMode === m ? 'bg-violet-600 text-white' : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-800'}`}
                                >
                                  {m === 'loop' ? '↻' : m === 'cycle' ? '→' : '⇌'}
                                </button>
                              ))}
                            </div>
                          </div>
                        </div>
                        <textarea
                          value={lyrics}
                          onChange={(e) => setLyrics(e.target.value)}
                          rows={6}
                          placeholder={'[verse 1]\nYour lyrics here…'}
                          className="w-full px-2.5 py-2 rounded-lg bg-zinc-50 dark:bg-zinc-900 border border-zinc-300 dark:border-zinc-700 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-pink-500/40 transition-colors resize-y min-h-[120px]"
                        />
                      </div>
                    )}
                    {/* Negative prompt */}
                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <ParamLabel
                          label="Negative Prompt"
                          className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
                          info="Free-text negative prompt, sent with every slot. Optional; leave blank to skip."
                        />
                        <div className="flex items-center gap-1">
                          {hasWildcards(negPrompt) && (
                            <HintButton
                              onClick={() =>
                                setNegPrompt(expandWildcards(negPrompt, streamSeed, 0))
                              }
                              label={t('storm.expandWildcards', 'Expand wildcards')}
                              info={t(
                                'storm.expandWildcardsInfo',
                                'Resolves every {A|B} choice in this field once, using the stream seed.',
                              )}
                              ariaLabel={t('storm.expandWildcards', 'Expand wildcards')}
                              className="text-[9px] px-1.5 py-0.5 rounded font-medium bg-pink-500/15 text-pink-700 dark:text-pink-300 hover:bg-pink-500/25 transition-colors"
                            >
                              {'{·}'} expand
                            </HintButton>
                          )}
                          <button
                            onClick={() => setAutoExpand((v) => !v)}
                            data-tooltip={autoExpand ? 'Auto-expand ON' : 'Auto-expand OFF'}
                            className={`text-[9px] px-1.5 py-0.5 rounded font-medium transition-colors ${autoExpand ? 'bg-pink-500/15 text-pink-700 dark:text-pink-300 hover:bg-pink-500/25' : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-800'}`}
                          >
                            auto
                          </button>
                        </div>
                      </div>
                      <textarea
                        value={negPrompt}
                        onChange={(e) => setNegPrompt(e.target.value)}
                        rows={2}
                        placeholder="jazz, acoustic, slow…"
                        className="w-full px-2.5 py-2 rounded-lg bg-zinc-50 dark:bg-zinc-900 border border-zinc-300 dark:border-zinc-700 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-pink-500/40 transition-colors resize-y min-h-[52px]"
                      />
                    </div>
                  </div>
    </>
  );
}
