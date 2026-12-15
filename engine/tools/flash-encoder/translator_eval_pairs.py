"""Pair the staged E2 windows with their YuE2 preprocess caches."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('windows', 'audio', 'preprocess', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    windows = [json.loads(line) for line in a.windows.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    meta = json.loads(a.preprocess.read_text(encoding='utf-8-sig'))
    if (meta.get('latent_layout'), meta.get('latent_dim'), meta.get('latent_kind'), meta.get('loudness_target_lufs')) != ('frame_major', 64, 'posterior_mean', 0):
        raise ValueError('Require frame-major 64-channel posterior mean with loudness disabled')
    sources = {Path(row['name']).stem: row for row in meta['sources']}
    ids = {row['id'] for row in windows}
    if len(ids) != len(windows) or len(sources) != len(meta['sources']) or set(sources) != ids:
        raise ValueError('Preprocess sources must match the evaluation windows')
    a.out.mkdir(parents=True, exist_ok=True)
    folder = a.out / 'yue-e2'
    folder.mkdir(exist_ok=True)
    pairs = []
    for window in windows:
        key = window['id']
        src = sources[key]
        audio = (a.audio / (key + '.wav')).resolve(strict=True)
        frames = int(window['frames'])
        raw = a.preprocess.parent / src['latents']
        if (Path(src['source']).resolve(strict=True) != audio or int(src['frames']) != frames
                or raw.stat().st_size != frames * 64 * 4):
            raise ValueError(f'Unaligned E2 window: {key}')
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
        pairs.append({'id': key, 'audio': str(audio), 'yue': str(dest.resolve())})
    output = a.out / 'e2.jsonl'
    content = ''.join(json.dumps(row) + '\n' for row in pairs)
    if output.exists() and output.read_text(encoding='utf-8') != content:
        raise ValueError(f'Existing manifest differs: {output}')
    if not output.exists():
        output.write_text(content, encoding='utf-8')
    print(f'{len(pairs)} evaluation pairs -> {output}', flush=True)


if __name__ == '__main__':
    main()
