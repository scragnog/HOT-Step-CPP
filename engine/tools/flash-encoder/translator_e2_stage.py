"""Recreate the fixed E2 evaluation windows as stereo PCM16 WAV files."""
import argparse
import json
from pathlib import Path, PureWindowsPath
import wave

import numpy as np

from codec import SAMPLES_PER_FRAME
from prepare_album import decode_song


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'dataset', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    records = []
    for row in map(json.loads, (a.reference / 'album.jsonl').read_text(encoding='utf-8').splitlines()):
        sid = row['id']
        if Path(sid).name != sid:
            raise ValueError('Invalid song ID')
        audio, frames = decode_song(a.dataset / PureWindowsPath(row['audio']).name)
        audio = (audio.clamp(-1, 32767 / 32768) * 32768).round()
        with np.load(a.reference / f'album-{sid}.npz') as pred:
            count = min(frames, *(len(pred[key]) for key in ('head', 'audio', 'text')))
        for index, frac in enumerate((0.25, 0.5, 0.75)):
            start = max(0, min(int(count * frac) - 384, count - 768))
            n = min(768, count-start)
            if n < 1 or np.fromfile(a.reference / f'{sid}-{index}.ref', dtype='<f4').size != n*128:
                raise ValueError(f'E2 reference window mismatch: {sid}-{index}')
            pcm = audio[:, start*SAMPLES_PER_FRAME:(start+n)*SAMPLES_PER_FRAME].T.numpy().astype('<i2').tobytes()
            key = f'{sid}-{index}'
            path = a.out / (key + '.wav')
            if path.exists():
                with wave.open(str(path), 'rb') as old:
                    if (old.getnchannels(), old.getsampwidth(), old.getframerate(), old.readframes(old.getnframes())) != (2, 2, 48000, pcm):
                        raise ValueError(f'Existing E2 window differs: {path}')
            else:
                with wave.open(str(path), 'wb') as out:
                    out.setnchannels(2); out.setsampwidth(2); out.setframerate(48000)
                    out.writeframes(pcm)
            records.append({'id': key, 'song_id': sid, 'window': index, 'start': start, 'frames': n, 'audio': str(path.resolve())})
        print(f'{sid}: three E2 windows', flush=True)
    manifest = a.out / 'windows.jsonl'
    content = ''.join(json.dumps(row) + '\n' for row in records)
    if manifest.exists() and manifest.read_text(encoding='utf-8') != content:
        raise ValueError('Existing E2 manifest differs')
    if not manifest.exists():
        manifest.write_text(content, encoding='utf-8')
    print(f'{len(records)} windows -> {manifest}', flush=True)


if __name__ == '__main__':
    main()
