"""Pair staged real-window YuE2 caches with stereo-refined Flash targets."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np
from translator_pilot import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('selection', 'audio', 'preprocess', 'out', 'exclude-albums'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--refined', type=Path, action='append', required=True, help='refinement output directory; repeat for shards')
    p.add_argument('--skip-silent', action='store_true', help='omit digitally silent staged windows')
    a = p.parse_args()
    selection = [json.loads(line) for line in a.selection.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    meta = json.loads(a.preprocess.read_text(encoding='utf-8-sig'))
    if (meta.get('latent_layout'), meta.get('latent_dim'), meta.get('latent_kind'), meta.get('loudness_target_lufs')) != ('frame_major', 64, 'posterior_mean', 0):
        raise ValueError('Require frame-major 64-channel posterior mean with loudness disabled')
    sources = {Path(row['name']).stem: row for row in meta['sources']}
    ids = {row['id'] for row in selection}
    if len(ids) != len(selection) or len(sources) != len(meta['sources']) or set(sources) != ids:
        raise ValueError('Preprocess sources must match the selected windows')
    heldout = json.loads(a.exclude_albums.read_text(encoding='utf-8-sig'))
    if not isinstance(heldout, list) or not heldout or any(not isinstance(x, str) or not x for x in heldout):
        raise ValueError('exclude-albums must be a nonempty JSON array of folder names')
    forbidden = {'_mm3-cache', '_simpletuner-lm'} | {x.casefold() for x in heldout}
    if any(any(part.casefold() in forbidden for part in Path(row['audio']).parts) for row in selection):
        raise ValueError('Selection includes a held-out album or cache')
    reports, recipe, shard_ids = {}, None, set()
    for folder in a.refined:
        state = json.loads((folder / 'refine.json').read_text(encoding='utf-8'))
        identity = dict(state['identity'])
        shard = identity.pop('shard')
        if recipe is None:
            recipe = identity
        if identity != recipe or shard in shard_ids:
            raise ValueError('Refinement shards have different recipes or duplicate shard IDs')
        shard_ids.add(shard)
        for key, record in state['windows'].items():
            if key in reports:
                raise ValueError(f'Duplicate refined window: {key}')
            reports[key] = (folder, record)
    if len(shard_ids) != recipe['shards'] or set(reports) != ids:
        raise ValueError('Refinement report must include exactly the selected windows')
    a.out.mkdir(parents=True, exist_ok=True)
    folder = a.out / 'yue-real'
    folder.mkdir(exist_ok=True)
    pairs = []
    for key in sorted(ids):
        src = sources[key]
        frames = int(src['frames'])
        raw = a.preprocess.parent / src['latents']
        folder_for_target, record = reports[key]
        target = (folder_for_target / (key + '.npy')).resolve(strict=True)
        staged = (a.audio / (key + '.wav')).resolve(strict=True)
        if (Path(src['source']).resolve(strict=True) != staged or digest(staged) != record['audio_sha256']
                or digest(target) != record['latent_sha256']):
            raise ValueError(f'Staged audio or refined target changed: {key}')
        if a.skip_silent:
            with wave.open(str(staged), 'rb') as audio:
                if (audio.getsampwidth(), audio.getnchannels()) != (2, 2):
                    raise ValueError(f'Expected stereo PCM16: {key}')
                silent = True
                while block := audio.readframes(262144):
                    if np.any(np.frombuffer(block, dtype='<i2')):
                        silent = False
                        break
            if silent:
                print(f'Skipping digitally silent window: {key}', flush=True)
                continue
        flash = np.load(target, mmap_mode='r', allow_pickle=False)
        if frames != 1500 or flash.shape != (frames, 128) or raw.stat().st_size != frames * 64 * 4:
            raise ValueError(f'Unaligned real pair: {key}')
        yue = np.memmap(raw, mode='r', dtype='<f4', shape=(frames, 64))
        dest = folder / (key + '.npy')
        if dest.exists():
            old = np.load(dest, mmap_mode='r', allow_pickle=False)
            if old.shape != yue.shape or not np.array_equal(old, yue):
                raise ValueError(f'Existing YuE2 cache differs: {dest}')
        else:
            tmp = dest.with_suffix('.npy.tmp')
            with tmp.open('wb') as stream:
                np.save(stream, yue, allow_pickle=False)
            tmp.replace(dest)
        pairs.append({'id': key, 'yue': str(dest.resolve()), 'flash': str(target)})
    output = a.out / 'real.jsonl'
    content = ''.join(json.dumps(row) + '\n' for row in pairs)
    if output.exists() and output.read_text(encoding='utf-8') != content:
        raise ValueError(f'Existing manifest differs: {output}')
    if not output.exists():
        output.write_text(content, encoding='utf-8')
    print(f'{len(pairs)} real pairs -> {output}', flush=True)


if __name__ == '__main__':
    main()
