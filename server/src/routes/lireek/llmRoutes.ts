// lireek/llmRoutes.ts — LLM-powered routes for Lyric Studio
//
// Build Profile, Generate Lyrics, Refine Lyrics (streaming + non-streaming),
// Provider listing, Recalculate Stats, Skip Thinking.
// Registered on the parent router by lireek.ts.

import type { Router, Request, Response } from 'express';
import * as db from '../../db/lireekDb.js';
import * as llmService from '../../services/lireek/llmService.js';
import { buildCuratedProfile, curatedProfileRequest, CuratedSelectionError } from '../../services/lireek/curatedProfile.js';
import * as profilerService from '../../services/lireek/profilerService.js';
import { computeAlbumEnrichment } from '../../services/lireek/prompts.js';
import type { LLMProvider } from '../../services/lireek/llm/base.js';

export function hasExcessiveLineReuse(original: string, reply: string): boolean {
  const lines = (s: string) => s.split('\n').map(line => line.trim()).filter(Boolean);
  const originalLines = lines(original);
  const remaining = lines(reply);
  let reused = 0;
  for (const line of originalLines) {
    const index = remaining.indexOf(line);
    if (index !== -1) { reused++; remaining.splice(index, 1); }
  }
  return originalLines.length > 0 && reused > originalLines.length / 2;
}

export async function regenerateSection(provider: Pick<LLMProvider, 'call'>, prompt: string, original: string, model?: string): Promise<string> {
  const system = 'Rewrite one section of a song with entirely new lines. Keep its role, line count and the song theme. Do not reuse the original lines. Reply with the new lines only: no section tag, commentary or code fences.';
  const clean = (raw: string) => llmService.stripThinkingBlocks(raw).replace(/^```\w*\s*/, '').replace(/\s*```$/, '')
    .split('\n').filter(l => !/^\[[^\]]+\]\s*$/.test(l.trim())).join('\n').trim();
  let text = clean(await provider.call(system, prompt, model, undefined, { noThink: true, temperature: 0.7 }));
  if (text && hasExcessiveLineReuse(original, text)) {
    text = clean(await provider.call(system, prompt, model, undefined, { noThink: true, temperature: 1 }));
  }
  return text;
}

/**
 * Build CallOptions for a generation request.
 *
 * no_think is the hard off-switch (providers layer every known mechanism).
 * reasoning_effort is the graded control for runtimes that expose real
 * reasoning budgets rather than a boolean - NInfer accepts none|low|medium|xhigh
 * as a chat-template change. no_think wins if both are sent.
 */
function buildCallOptions(noThink?: boolean, reasoningEffort?: string) {
  if (noThink) return { noThink: true };
  const allowed = ['none', 'low', 'medium', 'xhigh'];
  if (reasoningEffort && allowed.includes(reasoningEffort)) {
    return { reasoning_effort: reasoningEffort };
  }
  return undefined;
}

/** Safely extract a route param as string (Express 5 types params as string | string[]) */
function param(req: Request, name: string): string {
  const v = req.params[name];
  return Array.isArray(v) ? v[0] : v;
}

/** Parse an integer route param */
function intParam(req: Request, name: string): number {
  return parseInt(param(req, name), 10);
}

/** Set up SSE headers on the response */
function initSse(res: Response): (type: string, data: any) => void {
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders();
  return (type: string, data: any) => {
    res.write(`event: ${type}\ndata: ${JSON.stringify(data)}\n\n`);
  };
}

/** Resolve past generation history for diversity tracking */
function resolveHistory(artistId: number | undefined) {
  const pastGenerations = artistId
    ? db.getAllGenerationsWithContext().filter((g: any) => g.artist_id === artistId)
    : [];
  return {
    usedSubjects: pastGenerations.map((g: any) => g.subject || g.song_subject).filter(Boolean) as string[],
    usedBpms: pastGenerations.map((g: any) => g.bpm).filter((b: any): b is number => b !== null && b > 0) as number[],
    usedKeys: pastGenerations.map((g: any) => g.key || g.song_key).filter(Boolean) as string[],
    usedTitles: pastGenerations.map((g: any) => g.title).filter(Boolean) as string[],
    usedDurations: pastGenerations.map((g: any) => g.duration).filter((d: any): d is number => d !== null && d > 0) as number[],
  };
}

export function registerLlmRoutes(router: Router): void {

  // ── LLM Providers ───────────────────────────────────────────────────────────

  router.get('/providers', async (_req: Request, res: Response) => {
    try {
      const providers = await llmService.listProviders();
      res.json(providers);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // ── Build Profile ───────────────────────────────────────────────────────────

  router.post('/lyrics-sets/:id/build-profile', async (req: Request, res: Response) => {
    try {
      const id = intParam(req, 'id');
      const { provider_name, model } = req.body;
      const lyricsSet = db.getLyricsSet(id);
      if (!lyricsSet) return res.status(404).json({ error: 'Lyrics set not found' });
      if (!profilerService.lyricSongs(lyricsSet.songs).length && !lyricsSet.songs.some((song: any) => song.instrumental)) {
        return res.status(400).json({ error: profilerService.NO_LYRICS_TO_PROFILE });
      }
      const artist = db.getArtist(lyricsSet.artist_id);
      if (!artist) return res.status(404).json({ error: 'Artist not found' });
      
      const profileData = await profilerService.buildProfile(
        artist?.name || 'Unknown', 
        null, 
        lyricsSet.songs, 
        provider_name, 
        model
      );
      const profile = db.saveProfile(lyricsSet.id, provider_name, model || '', profileData);
      res.json(profile);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  router.post('/lyrics-sets/:id/build-profile-stream', async (req: Request, res: Response) => {
    try {
      const id = intParam(req, 'id');
      const { provider_name, model } = req.body;
      const lyricsSet = db.getLyricsSet(id);
      if (!lyricsSet) throw new Error('Lyrics set not found');
      if (!profilerService.lyricSongs(lyricsSet.songs).length && !lyricsSet.songs.some((song: any) => song.instrumental)) {
        return res.status(400).json({ error: profilerService.NO_LYRICS_TO_PROFILE });
      }
      const artist = db.getArtist(lyricsSet.artist_id);
      if (!artist) throw new Error('Artist not found');

      const sendSse = initSse(res);

      const profileData = await profilerService.buildProfile(
        artist?.name || 'Unknown', 
        null, 
        lyricsSet.songs, 
        provider_name, 
        model,
        (phase) => sendSse('phase', { phase }),
        (chunk) => sendSse('chunk', { text: chunk })
      );
      const profile = db.saveProfile(lyricsSet.id, provider_name, model || '', profileData);
      sendSse('complete', profile);
      res.end();
    } catch (err: any) {
      res.write(`event: error\ndata: ${JSON.stringify({ error: err.message })}\n\n`);
      res.end();
    }
  });

  // ── Recalculate Stats (no LLM) ──────────────────────────────────────────────

  router.post('/profiles/recalculate-stats', async (req: Request, res: Response) => {
    try {
      // Optional profile_ids narrows the run to specific profiles. Omit it to
      // recalculate every profile, which is the original behaviour.
      const requestedIds: number[] | undefined = Array.isArray(req.body?.profile_ids)
        ? req.body.profile_ids.map((n: any) => Number(n)).filter((n: number) => Number.isFinite(n))
        : undefined;

      const allProfiles = db.getProfiles();
      const profiles = requestedIds?.length
        ? allProfiles.filter((p: any) => requestedIds.includes(p.id))
        : allProfiles;

      const updated: number[] = [];
      const skipped: { id: number; reason: string }[] = [];
      for (const profile of profiles) {
        const lyricsSet = db.getLyricsSet(profile.lyrics_set_id);
        if (!lyricsSet) {
          skipped.push({ id: profile.id, reason: 'lyrics set not found' });
          continue;
        }
        const songs = profilerService.lyricSongs((lyricsSet.songs || []) as profilerService.SongLyrics[]);
        if (profile.profile_data.instrumental) {
          db.updateProfileData(profile.id, { ...profile.profile_data, audio_enrichment: computeAlbumEnrichment(lyricsSet.songs) });
          updated.push(profile.id);
          continue;
        }
        if (!songs.length) {
          skipped.push({ id: profile.id, reason: 'lyrics set has no songs' });
          continue;
        }
        const patched = profilerService.recalculateProfileStats(songs, profile.profile_data);
        db.updateProfileData(profile.id, patched);
        updated.push(profile.id);
      }

      const missing = requestedIds?.length
        ? requestedIds.filter((id) => !allProfiles.some((p: any) => p.id === id))
        : [];

      res.json({
        updated: updated.length,
        updated_ids: updated,
        skipped,
        missing,
        total: profiles.length,
      });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // ── Generate Lyrics ─────────────────────────────────────────────────────────

  router.post('/profiles/:id/generate', async (req: Request, res: Response) => {
    try {
      const id = intParam(req, 'id');
      const profile = db.getProfile(id);
      if (!profile) return res.status(404).json({ error: 'Profile not found' });
      
      const { provider_name, model, extra_instructions, auto_save = true, user_subject, no_think, reasoning_effort } = req.body;

      const lyricsSet = db.getLyricsSet(profile.lyrics_set_id);
      const artistId = lyricsSet?.artist_id;
      const { usedSubjects, usedBpms, usedKeys, usedTitles, usedDurations } = resolveHistory(artistId);

      // Enrichment is PURE derived data — recompute it from the lyrics set on
      // every request rather than trusting the copy frozen into profile_data at
      // build time. A stored copy goes stale two ways: the set gains per-song
      // captions after the profile was built, or the distillation itself
      // changes (the caption-example cap was 500 chars until 2026-08-08, which
      // silently kept truncated examples alive in every profile built before
      // then). Sets without enrichment yield null and the prompts skip it.
      if (lyricsSet) {
        profile.profile_data.audio_enrichment = computeAlbumEnrichment(lyricsSet.songs);
      }

      const generated = await llmService.generateLyricsStreaming(
        profile.profile_data, provider_name, model, extra_instructions,
        usedSubjects, usedBpms, usedKeys, usedTitles, usedDurations,
        undefined, undefined, user_subject || undefined,
        buildCallOptions(no_think, reasoning_effort)
      );
      
      if (auto_save) {
        const saved = db.saveGeneration({
          profileId: id,
          provider: provider_name,
          model: generated.model,
          lyrics: generated.lyrics,
          title: generated.title,
          subject: generated.subject,
          bpm: generated.bpm || undefined,
          key: generated.key,
          caption: generated.caption,
          captionMm3: generated.caption_mm3,
          captionYue2: generated.caption_yue2,
          duration: generated.duration || undefined,
          systemPrompt: generated.system_prompt,
          userPrompt: generated.user_prompt
        });
        res.json(saved);
      } else {
        res.json(generated);
      }
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  router.post('/profiles/:id/generate-stream', async (req: Request, res: Response) => {
    try {
      const id = intParam(req, 'id');
      const profile = db.getProfile(id);
      if (!profile) throw new Error('Profile not found');
      
      const { provider_name, model, extra_instructions, auto_save = true, user_subject, no_think, reasoning_effort } = req.body;

      const sendSse = initSse(res);
      llmService.resetSkipThinking();

      const lyricsSet = db.getLyricsSet(profile.lyrics_set_id);
      const artistId = lyricsSet?.artist_id;
      const { usedSubjects, usedBpms, usedKeys, usedTitles, usedDurations } = resolveHistory(artistId);

      // Enrichment is PURE derived data — recompute it from the lyrics set on
      // every request rather than trusting the copy frozen into profile_data at
      // build time. A stored copy goes stale two ways: the set gains per-song
      // captions after the profile was built, or the distillation itself
      // changes (the caption-example cap was 500 chars until 2026-08-08, which
      // silently kept truncated examples alive in every profile built before
      // then). Sets without enrichment yield null and the prompts skip it.
      if (lyricsSet) {
        profile.profile_data.audio_enrichment = computeAlbumEnrichment(lyricsSet.songs);
      }

      const generated = await llmService.generateLyricsStreaming(
        profile.profile_data, provider_name, model, extra_instructions,
        usedSubjects, usedBpms, usedKeys, usedTitles, usedDurations,
        (chunk) => sendSse('chunk', { text: chunk }),
        (phase) => sendSse('phase', { phase }),
        user_subject || undefined,
        buildCallOptions(no_think, reasoning_effort)
      );

      if (auto_save) {
        const saved = db.saveGeneration({
          profileId: id,
          provider: provider_name,
          model: generated.model,
          lyrics: generated.lyrics,
          title: generated.title,
          subject: generated.subject,
          bpm: generated.bpm || undefined,
          key: generated.key,
          caption: generated.caption,
          captionMm3: generated.caption_mm3,
          captionYue2: generated.caption_yue2,
          duration: generated.duration || undefined,
          systemPrompt: generated.system_prompt,
          userPrompt: generated.user_prompt
        });
        sendSse('complete', saved);
      } else {
        sendSse('complete', generated);
      }
      res.end();
    } catch (err: any) {
      res.write(`event: error\ndata: ${JSON.stringify({ error: err.message })}\n\n`);
      res.end();
    }
  });

  // ── Refine Lyrics ───────────────────────────────────────────────────────────

  router.post('/generations/:id/refine', async (req: Request, res: Response) => {
    try {
      const id = intParam(req, 'id');
      const existing = db.getGeneration(id);
      if (existing?.lyrics?.trim() === '[Instrumental]') return res.status(400).json({ error: 'Instrumental tracks have no lyrics to refine' });
      if (!existing) return res.status(404).json({ error: 'Generation not found' });
      
      const { provider_name, model, auto_save = true } = req.body;
      const profile = db.getProfile(existing.profile_id);
      const lyricsSet = profile ? db.getLyricsSet(profile.lyrics_set_id) : null;
      const artist = lyricsSet ? db.getArtist(lyricsSet.artist_id) : undefined;

      const refined = await llmService.refineLyricsStreaming(
        existing.lyrics, artist?.name || 'Unknown', existing.title, provider_name, model, profile?.profile_data || undefined
      );

      if (auto_save) {
        const saved = db.saveGeneration({
          profileId: existing.profile_id,
          provider: provider_name,
          model: refined.model,
          lyrics: refined.lyrics,
          title: refined.title,
          subject: existing.song_subject,
          bpm: existing.bpm || undefined,
          key: existing.song_key,
          caption: existing.caption,
          captionMm3: existing.caption_mm3,
          captionYue2: existing.caption_yue2,
          duration: existing.duration || undefined,
          systemPrompt: refined.system_prompt,
          userPrompt: refined.user_prompt,
          parentGenerationId: existing.id
        });
        res.json(saved);
      } else {
        res.json(refined);
      }
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // Rewrites one section of a saved song. Returns the new body only; the caller
  // splices it in, so every other section stays byte-identical.
  router.post('/generations/:id/regenerate-section', async (req: Request, res: Response) => {
    try {
      const existing = db.getGeneration(intParam(req, 'id'));
      if (!existing) return res.status(404).json({ error: 'Generation not found' });
      const { provider_name, model, tag = '', body = '', lyrics = existing.lyrics } = req.body ?? {};
      if (!provider_name) return res.status(400).json({ error: 'Select a model first' });
      const profile = db.getProfile(existing.profile_id);
      const lyricsSet = profile ? db.getLyricsSet(profile.lyrics_set_id) : null;
      const artist = lyricsSet ? db.getArtist(lyricsSet.artist_id) : undefined;
      const provider = llmService.getProvider(provider_name);
      const text = await regenerateSection(provider,
        `Song: "${existing.title}" in the style of ${artist?.name || 'the artist'}.

Full lyrics for context:
${lyrics}

Rewrite only this section: ${tag || '(untagged opening)'}
Current lines:
${body}`,
        body, model,
      );
      if (!text) return res.status(502).json({ error: 'The lyric model returned no lines. Try again.' });
      res.json({ body: text });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  router.post('/generations/:id/refine-stream', async (req: Request, res: Response) => {
    try {
      const id = intParam(req, 'id');
      const existing = db.getGeneration(id);
      if (existing?.lyrics?.trim() === '[Instrumental]') return res.status(400).json({ error: 'Instrumental tracks have no lyrics to refine' });
      if (!existing) throw new Error('Generation not found');
      
      const { provider_name, model, auto_save = true } = req.body;
      const profile = db.getProfile(existing.profile_id);
      const lyricsSet = profile ? db.getLyricsSet(profile.lyrics_set_id) : null;
      const artist = lyricsSet ? db.getArtist(lyricsSet.artist_id) : undefined;
      
      const sendSse = initSse(res);
      llmService.resetSkipThinking();

      const refined = await llmService.refineLyricsStreaming(
        existing.lyrics, artist?.name || 'Unknown', existing.title, provider_name, model, profile?.profile_data || undefined,
        (chunk) => sendSse('chunk', { text: chunk })
      );

      if (auto_save) {
        const saved = db.saveGeneration({
          profileId: existing.profile_id,
          provider: provider_name,
          model: refined.model,
          lyrics: refined.lyrics,
          title: refined.title,
          subject: existing.song_subject,
          bpm: existing.bpm || undefined,
          key: existing.song_key,
          caption: existing.caption,
          captionMm3: existing.caption_mm3,
          captionYue2: existing.caption_yue2,
          duration: existing.duration || undefined,
          systemPrompt: refined.system_prompt,
          userPrompt: refined.user_prompt,
          parentGenerationId: existing.id
        });
        sendSse('complete', saved);
      } else {
        sendSse('complete', refined);
      }
      res.end();
    } catch (err: any) {
      res.write(`event: error\ndata: ${JSON.stringify({ error: err.message })}\n\n`);
      res.end();
    }
  });

  // ── Curated Profile ─────────────────────────────────────────────────────────

  function curatedProfileHandler(stream: boolean) {
    return async (req: Request, res: Response) => {
      let sendSse: ReturnType<typeof initSse> | undefined;
      try {
        const artistId = Number(param(req, 'id'));
        if (!Number.isSafeInteger(artistId) || artistId <= 0) {
          throw new CuratedSelectionError('Artist not found', 404);
        }
        const { selections, provider, model } = curatedProfileRequest(req.body);
        const result = await buildCuratedProfile(
          artistId, selections, provider, model,
          stream ? (artist, album, songs, providerName, modelName) => {
            const emit = sendSse = initSse(res);
            return profilerService.buildProfile(artist, album, songs, providerName, modelName,
              phase => emit('phase', { phase }), text => emit('chunk', { text }));
          } : undefined,
        );
        if (sendSse) {
          sendSse('complete', result);
          res.end();
        } else {
          res.json(result);
        }
      } catch (err) {
        const error = err instanceof Error ? err.message : 'Curated profile build failed';
        if (sendSse) {
          sendSse('error', { error });
          res.end();
        } else {
          res.status(err instanceof CuratedSelectionError ? err.status : 500).json({ error });
        }
      }
    };
  }

  router.post('/artists/:id/curated-profile', curatedProfileHandler(false));
  router.post('/artists/:id/curated-profile-stream', curatedProfileHandler(true));

  // ── Generate Style Caption ─────────────────────────────────────────────────

  router.post('/artists/:id/generate-caption', async (req: Request, res: Response) => {
    try {
      const artistId = intParam(req, 'id');
      const { provider, model, force } = req.body;
      if (!provider) return res.status(400).json({ error: 'provider is required' });

      const artist = db.getArtist(artistId);
      if (!artist) return res.status(404).json({ error: 'Artist not found' });

      // Find the first profile across all lyrics sets
      const lyricsSets = db.getLyricsSets(artistId);
      let profileRow: any = null;
      for (const ls of lyricsSets) {
        const profiles = db.getProfiles(ls.id);
        if (profiles.length) { profileRow = profiles[0]; break; }
      }
      if (!profileRow) return res.status(404).json({ error: 'No profile found for this artist' });

      const profileData = profileRow.profile_data || {};

      // Return cached caption unless force regeneration
      if (profileData.style_caption && !force) {
        return res.json({ caption: profileData.style_caption });
      }

      // Build user prompt from profile data
      const { STYLE_CAPTION_PROMPT } = await import('../../services/lireek/prompts.js');
      const captionUserPrompt = [
        `Artist: ${artist.name}`,
        profileData.album ? `Album: ${profileData.album}` : '',
        profileData.themes?.length ? `Themes: ${profileData.themes.join(', ')}` : '',
        profileData.tone_and_mood ? `Tone and mood: ${profileData.tone_and_mood}` : '',
        profileData.vocabulary_notes ? `Vocabulary: ${profileData.vocabulary_notes}` : '',
      ].filter(Boolean).join('\n');

      const llmProvider = llmService.getProvider(provider);
      const effModel = model || llmProvider.defaultModel;
      const raw = await llmProvider.call(STYLE_CAPTION_PROMPT, captionUserPrompt, effModel);
      const caption = raw.replace(/^["'`]+|["'`]+$/g, '').trim();

      // Persist back to profile
      profileData.style_caption = caption;
      db.updateProfileData(profileRow.id, profileData);

      res.json({ caption });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // ── Skip Thinking ───────────────────────────────────────────────────────────

  router.post('/skip-thinking', (_req: Request, res: Response) => {
    llmService.setSkipThinking();
    res.json({ success: true });
  });
}
