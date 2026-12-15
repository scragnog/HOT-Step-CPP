"""Pair YuE2 preprocess caches with the exact Flash corpus targets."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--preprocess', type=Path, required=True, help='yue2_preprocess.json')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    meta = json.loads(a.preprocess.read_text(encoding='utf-8-sig'))
    if (meta.get('latent_layout'), meta.get('latent_dim'), meta.get('latent_kind'), meta.get('loudness_target_lufs')) != ('frame_major', 64, 'posterior_mean', 0):
        raise ValueError('Require frame-major 64-channel posterior mean with loudness disabled')
    corpus = [json.loads(line) for line in (a.corpus / 'manifest.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    lookup = {row['id']: row for row in corpus}
    if len(lookup) != len(corpus):
        raise ValueError('Duplicate corpus IDs')
    sources = {Path(row['name']).stem: row for row in meta['sources']}
    if len(sources) != len(meta['sources']) or set(sources) != set(lookup):
        raise ValueError('Preprocess sources must match the complete corpus')
    a.out.mkdir(parents=True, exist_ok=True)
    latent_dir = a.out / 'yue'
    latent_dir.mkdir(exist_ok=True)
    output = {'train': [], 'holdout': []}
    for key in sorted(lookup):
        if not key.startswith('fc') or not key[2:].isdigit():
            raise ValueError(f'Unexpected corpus ID: {key}')
        src, target = sources[key], lookup[key]
        frames = int(target['n_tokens'])
        flash = (a.corpus / target['latents']).resolve(strict=True)
        array = np.load(flash, mmap_mode='r', allow_pickle=False)
        raw = a.preprocess.parent / src['latents']
        if int(src['frames']) != frames or array.shape != (frames, 128) or raw.stat().st_size != frames * 64 * 4:
            raise ValueError(f'Unaligned pair: {key}')
        yue = np.memmap(raw, mode='r', dtype='<f4', shape=(frames, 64))
        dest = latent_dir / (key + '.npy')
        if dest.exists():
            old = np.load(dest, mmap_mode='r', allow_pickle=False)
            if old.shape != yue.shape or not np.array_equal(old, yue):
                raise ValueError(f'Existing YuE2 cache differs: {dest}')
        else:
            tmp = dest.with_suffix('.npy.tmp')
            with tmp.open('wb') as stream:
                np.save(stream, yue, allow_pickle=False)
            tmp.replace(dest)
        subset = 'holdout' if int(key[2:]) % 20 == 19 else 'train'
        output[subset].append({'id': key, 'yue': str(dest.resolve()), 'flash': str(flash)})
    for subset, records in output.items():
        path = a.out / (subset + '.jsonl')
        content = ''.join(json.dumps(row) + '\n' for row in records)
        if path.exists() and path.read_text(encoding='utf-8') != content:
            raise ValueError(f'Existing manifest differs: {path}')
        if not path.exists():
            path.write_text(content, encoding='utf-8')
        print(f'{subset}: {len(records)} pairs -> {path}', flush=True)


if __name__ == '__main__':
    main()
