// nearestBpm.ts — the one "which track is this song's tempo" walk.
//
// Both caption sources (YuE2 and MiniMax-Music3) pick the dataset/album track
// whose tempo is nearest the song's, and both define "nearest" the same way:
// ties go to the earlier track, hence the strictly-smaller test. Only the way
// a track reports its tempo differs, so that is the one parameter.

/** The item whose tempo is nearest `bpm`.
 *
 *  Ties go to the earlier item because the walk only takes a STRICTLY smaller
 *  distance. A song with no tempo, or a set whose items carry none, falls back
 *  to the first — there is nothing to be nearest to. */
export function pickNearestTempo<T>(
  tracks: readonly T[],
  bpm: number | undefined,
  tempo: (track: T) => number | undefined,
): T | null {
  if (tracks.length === 0) return null;
  if (!bpm || bpm <= 0) return tracks[0] ?? null;

  let best: T | null = null;
  let bestDist = Infinity;
  for (const track of tracks) {
    const t = tempo(track);
    if (t === undefined || t <= 0) continue;
    const dist = Math.abs(t - bpm);
    if (dist < bestDist) {
      bestDist = dist;
      best = track;
    }
  }
  return best ?? tracks[0] ?? null;
}
