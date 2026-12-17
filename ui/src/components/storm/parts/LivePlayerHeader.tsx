import { formatClock, formatPercent } from '@/utils/format/format';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import type { StormLiveCtx } from '../liveControlsContext';

export function LiveMiniPlayer({ ctx }: { ctx: StormLiveCtx }) {
  const { t, sa, appliedFlash, playing, received } = ctx;
  return (
    <div className="bg-zinc-50 dark:bg-zinc-900/80 rounded-lg p-2.5 space-y-2 border border-zinc-200 dark:border-zinc-700/50">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-red-500 animate-pulse" />
          <span className="text-xs text-zinc-700 dark:text-zinc-300 font-medium">
            {appliedFlash
              ? `✓ applied at slot ${appliedFlash}`
              : `Slot ${playing || received || 0}`}
          </span>
          {sa.detectedKey && (
            <ParamLabel
              label={t('storm.live.detectedKey', 'Detected key')}
              info={t(
                'storm.live.detectedKeyInfo',
                'Key detected from the audio in the current slot.',
              )}
            >
              <span className="text-[9px] text-violet-600 dark:text-violet-400 font-medium">
                🎹 {sa.detectedKey}
              </span>
            </ParamLabel>
          )}
          {sa.detectedBpm > 0 && (
            <ParamLabel
              label={t('storm.live.measuredBpm', 'Measured BPM')}
              info={t(
                'storm.live.measuredBpmInfo',
                'Tempo measured from the audio in the current slot.',
              )}
            >
              <span className="text-[9px] text-orange-600 dark:text-orange-400 tabular-nums">♩{sa.detectedBpm}</span>
            </ParamLabel>
          )}
          {/* Record button */}
          <button
            onClick={sa.isRecording ? sa.stopRecording : sa.startRecording}
            className={`flex items-center gap-0.5 text-[9px] px-1.5 py-0.5 rounded font-medium transition-all ${
              sa.isRecording
                ? 'bg-red-600 text-white animate-pulse'
                : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:text-red-500 border border-zinc-300 dark:border-zinc-700'
            }`}
          >
            {sa.isRecording
              ? `⏹ ${Math.floor((sa.recordingTime || 0) / 60)}:${String((sa.recordingTime || 0) % 60).padStart(2, '0')}`
              : '🔴 REC'}
          </button>
        </div>
        <span className="text-[10px] text-zinc-500 tabular-nums">
          {formatClock(sa.currentTime)} / {formatClock(sa.bufferedTime)}
        </span>
      </div>
      <div className="w-full h-1 rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
        <div
          className="h-full rounded-full bg-gradient-to-r from-pink-600 to-violet-500 transition-all"
          style={{
            width: `${sa.bufferedTime ? Math.min(100, (sa.currentTime / sa.bufferedTime) * 100) : 0}%`,
          }}
        />
      </div>
      <div className="flex items-center gap-2">
        <span className="text-[10px] text-zinc-500 w-8">Vol</span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={sa.volume}
          onChange={(e) => sa.setVolume(Number(e.target.value))}
          className="flex-1 accent-pink-500 h-1"
        />
        <span className="text-[10px] text-zinc-600 dark:text-zinc-400 w-8 text-right tabular-nums">
          {formatPercent(sa.volume)}
        </span>
      </div>
    </div>
  );
}

export function LiveSlotHeader({ ctx }: { ctx: StormLiveCtx }) {
  const { sa, appliedFlash, playing, received } = ctx;
  return (
    <div className="flex items-center justify-between">
      <div className="flex items-center gap-2">
        <span className="w-2 h-2 rounded-full bg-red-500 animate-pulse" />
        <span className="text-xs text-zinc-700 dark:text-zinc-300 font-medium">
          {appliedFlash
            ? `✓ applied at slot ${appliedFlash}`
            : `Slot ${playing || received || 0}`}
        </span>
        {sa.detectedKey && (
          <span className="text-[9px] text-violet-600 dark:text-violet-400">🎹 {sa.detectedKey}</span>
        )}
        {sa.detectedBpm > 0 && (
          <span className="text-[9px] text-orange-600 dark:text-orange-400 tabular-nums">♩{sa.detectedBpm}</span>
        )}
      </div>
      <button
        onClick={sa.isRecording ? sa.stopRecording : sa.startRecording}
        className={`text-[9px] px-1.5 py-0.5 rounded font-medium transition-all ${
          sa.isRecording
            ? 'bg-red-600 text-white animate-pulse'
            : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:text-red-500 border border-zinc-300 dark:border-zinc-700'
        }`}
      >
        {sa.isRecording
          ? `⏹ ${Math.floor((sa.recordingTime || 0) / 60)}:${String((sa.recordingTime || 0) % 60).padStart(2, '0')}`
          : '🔴 REC'}
      </button>
    </div>
  );
}
