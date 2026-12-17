import React, { useState, useCallback } from 'react';
import { useMutation } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { Trash2, Loader2, Users, Sparkles, ChevronDown, ChevronRight } from 'lucide-react';
import { lireekApi, skipThinking } from '@/services/lireekApi';
import { runLyricOperation } from '@/services/lyricWorkflowApi';
import { useAuth } from '@/context/AuthContext';
import type { Profile } from '@/services/lireekApi';
import { StreamingPanel } from '@/components/lyric-studio/queue/StreamingPanel';
import { formatDay } from '@/utils/format/dateUtils';
import { EmptyState } from '@/components/shared/layout/EmptyState';
import { errorMessage } from '@/utils/format/errorMessage';
import { confirmAction } from '@/stores/confirmStore';
import { confirmDeleteEntity } from '@/utils/confirmations';
import { ProfileDetail } from './ProfileDetail';

interface ProfilesTabProps {
  lyricsSetId: number;
  instrumentalOnly?: boolean;
  profiles: Profile[];
  onRefresh: () => void;
  showToast: (msg: string) => void;
  profilingModel: { provider: string; model?: string };
}

export const ProfilesTab: React.FC<ProfilesTabProps> = ({
  lyricsSetId,
  profiles,
  onRefresh,
  showToast,
  profilingModel,
  instrumentalOnly = false,
}) => {
  const [building, setBuilding] = useState(false);
  const { t } = useTranslation();
  const { token } = useAuth();
  const [selectedProfile, setSelectedProfile] = useState<Profile | null>(null);

  // Inline streaming state (replaces the lyricStreamStore singleton)
  const [streamVisible, setStreamVisible] = useState(false);
  const [streamText, setStreamText] = useState('');
  const [streamPhase, setStreamPhase] = useState('');
  const [streamDone, setStreamDone] = useState(false);

  const provider = profilingModel.provider;
  const model = profilingModel.model || '';

  const handleBuild = useCallback(async () => {
    if (!token) {
      showToast('Not authenticated');
      return;
    }
    setBuilding(true);
    setStreamVisible(true);
    setStreamText('');
    setStreamPhase('');
    setStreamDone(false);

    try {
      await runLyricOperation(
        { type: 'profile', targetId: lyricsSetId, provider, model: model || undefined },
        {
          onChunk: (text) =>
            setStreamText((prev) => {
              const next = prev + text;
              return next.length > 200_000
                ? '\u2026(earlier output trimmed)\u2026\n' + next.slice(-200_000)
                : next;
            }),
          onPhase: (phase) => setStreamPhase(phase),
          onResult: () => {
            setStreamDone(true);
            setBuilding(false);
            onRefresh();
            showToast('Profile built successfully');
          },
        },
      );
    } catch (err) {
      showToast(`Build failed: ${errorMessage(err)}`);
      setBuilding(false);
      setStreamDone(true);
    }
  }, [lyricsSetId, provider, model, onRefresh, showToast, token]);

  const deleteMut = useMutation({
    mutationFn: (profile: Profile) => lireekApi.deleteProfile(profile.id),
    onSuccess: () => {
      showToast('Profile deleted');
      onRefresh();
    },
  });

  const handleDelete = (profile: Profile) => {
    void confirmAction(confirmDeleteEntity({ entity: 'profile' })).then((ok) => {
      if (ok) deleteMut.mutate(profile);
    });
  };

  return (
    <div className="p-4 space-y-4">
      {/* Build button */}
      <div className="flex items-center gap-3">
        <button
          onClick={handleBuild}
          disabled={building}
          className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:bg-zinc-200 dark:bg-zinc-700 disabled:text-zinc-500 text-white text-sm font-semibold transition-all"
        >
          {building ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              {t('lyric.building')}
            </>
          ) : (
            <>
              <Sparkles className="w-4 h-4" />
              {t('lyric.buildNewProfile')}
            </>
          )}
        </button>
        {instrumentalOnly && (
          <span className="text-xs text-zinc-500">
            {t(
              'lyric.soundProfileHint',
              'Build a sound profile from the source captions and audio metadata.',
            )}
          </span>
        )}
      </div>

      {/* Streaming panel */}
      {streamVisible && (
        <div className="rounded-xl border border-indigo-500/20 bg-indigo-500/5 overflow-hidden">
          <StreamingPanel
            visible={streamVisible}
            streamText={streamText}
            phase={streamPhase}
            done={streamDone}
            onSkipThinking={() => skipThinking()}
          />
        </div>
      )}

      {/* Profile list */}
      {profiles.length === 0 && !building ? (
        <EmptyState
          icon={Users}
          title={t('lyric.noProfilesYet')}
          hint={t('lyric.buildProfileDesc')}
        />
      ) : (
        <div className="space-y-2">
          {profiles.map((profile, idx) => {
            const data = profile.profile_data;
            const themes = data?.themes as string[] | undefined;
            return (
              <div
                key={profile.id}
                className={`group rounded-xl border border-zinc-200 dark:border-white/5 hover:border-zinc-300 dark:border-white/10 bg-white/[0.01] overflow-hidden transition-colors ls2-card-in ls2-stagger-${Math.min(idx + 1, 11)}`}
              >
                <div
                  className="flex items-center gap-3 px-4 py-3 cursor-pointer hover:bg-white/[0.02] transition-colors"
                  onClick={() =>
                    setSelectedProfile(selectedProfile?.id === profile.id ? null : profile)
                  }
                >
                  {selectedProfile?.id === profile.id ? (
                    <ChevronDown className="w-4 h-4 text-zinc-500 flex-shrink-0" />
                  ) : (
                    <ChevronRight className="w-4 h-4 text-zinc-500 flex-shrink-0" />
                  )}
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs px-2 py-0.5 rounded-md bg-indigo-500/10 text-indigo-400 font-medium">
                        {data?.instrumental
                          ? t('lyric.soundProfile', 'Sound profile')
                          : profile.provider}
                      </span>
                      {profile.model && (
                        <span className="text-xs text-zinc-500 truncate">{profile.model}</span>
                      )}
                    </div>
                    {themes && themes.length > 0 && (
                      <p className="text-xs text-zinc-600 dark:text-zinc-400 truncate">
                        {themes.slice(0, 4).join(', ')}
                      </p>
                    )}
                    <p className="text-[11px] text-zinc-600 mt-1">
                      {formatDay(profile.created_at)}
                    </p>
                  </div>
                  <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                    <button
                      onClick={() => handleDelete(profile)}
                      disabled={deleteMut.isPending}
                      className="p-2 rounded-lg hover:bg-red-500/10 text-zinc-600 dark:text-zinc-400 hover:text-red-400 transition-colors opacity-0 group-hover:opacity-100"
                      aria-label={t('lyric.deleteProfile')} data-tooltip={t('lyric.deleteProfile')}
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>

                {/* Expanded profile detail */}
                {selectedProfile?.id === profile.id && data && <ProfileDetail data={data} />}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
