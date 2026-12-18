export function openCuratedProfile(
  artistId: number,
  selections: { lyrics_set_id: number; song_indices: number[] }[],
  provider: string,
  model?: string,
): Promise<Response> {
  return fetch(`/api/lireek/artists/${artistId}/curated-profile`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ selections, provider, model }),
  });
}
