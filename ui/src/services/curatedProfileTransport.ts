// The build is a command, so the modal posts directly and reads one JSON answer:
// `{ lyrics_set, profile }`, or `{ error }` with a 400/404/500 when the selection
// is refused. Nothing to observe, so no Query entry.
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
