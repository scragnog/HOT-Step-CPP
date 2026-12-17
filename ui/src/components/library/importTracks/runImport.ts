// runImport.ts — the import job itself: upload every file, convert the batch
// into songs, and optionally start post-processing on what landed.
//
// Split out of `ImportTracksModal.tsx`, which had the whole pipeline between its
// progress bar and its footer. It is a command, not a pure function: it talks to
// the export/import API, emits `song-created` for the library list, and starts
// the post-processing runs. Keeping it out of the component is what lets the
// modal read as markup plus a state machine.

import { importAssets, uploadImportAsset } from '@/services/exportImportApi';
import { startPostProcessing } from '@/stores/postProcessStore';
import { emit } from '@/utils/appEvents';
import { errorMessage } from '@/utils/format/errorMessage';

export interface ImportFailure {
  file: string;
  error: string;
}

export interface ImportOutcome {
  imported: number;
  failures: ImportFailure[];
}

export interface RunImportDeps {
  files: File[];
  /** Applied to every file in the batch; also the genre tag when a file has none. */
  description: string;
  /** Start post-processing on each imported track, one at a time. */
  runPp: boolean;
  /** 0–1 across the whole batch. */
  onProgress: (fraction: number) => void;
  /** Uploading is done; conversion has begun. */
  onConverting: () => void;
}

export async function runImport(d: RunImportDeps): Promise<ImportOutcome> {
  const uploaded: { file: File; assetId: string }[] = [];
  const failures: ImportFailure[] = [];
  for (const [index, file] of d.files.entries()) {
    try {
      uploaded.push({
        file,
        assetId: await uploadImportAsset(file, (fraction) =>
          d.onProgress((index + fraction) / d.files.length),
        ),
      });
    } catch (err) {
      failures.push({ file: file.name, error: errorMessage(err) });
    }
    d.onProgress((index + 1) / d.files.length);
  }

  d.onConverting();
  const results = uploaded.length
    ? await importAssets(uploaded.map(({ assetId }) => ({ assetId, description: d.description })))
    : [];
  const songs = results.flatMap((result) => (result.song ? [result.song] : []));
  for (const result of results) {
    if (result.error)
      failures.push({
        file: uploaded[result.index]?.file.name || result.assetId,
        error: result.error,
      });
  }

  // App keeps the library list; it already listens for this.
  for (const song of songs) {
    emit('song-created', { song });
  }

  if (d.runPp) {
    // Sequential on purpose: the server runs one pass at a time on the GPU lane
    // anyway, and starting them in order keeps the activity dock readable. A
    // refusal shows up there per track, so it is not swallowed.
    for (const song of songs) {
      try {
        await startPostProcessing(song);
      } catch {
        /* reported on the dock */
      }
    }
  }

  return { imported: songs.length, failures };
}
