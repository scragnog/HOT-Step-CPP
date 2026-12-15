"""Stage selected one-minute real-audio windows without writing to source drives."""
import argparse
import json
from pathlib import Path
import subprocess
import wave


def validate(path):
    with wave.open(str(path), 'rb') as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) != (2, 2, 48000, 60 * 48000):
            raise ValueError(f'Expected 60 seconds of stereo 48 kHz PCM16: {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--ffmpeg', default='ffmpeg')
    a = p.parse_args()
    if a.limit < 0:
        p.error('limit must be nonnegative')
    records = [json.loads(line) for line in a.manifest.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if len({row['id'] for row in records}) != len(records):
        raise ValueError('Duplicate IDs')
    if a.limit:
        records = records[:a.limit]
    folder = a.out.resolve()
    for row in records:
        source = Path(row['audio']).resolve(strict=True)
        if folder.drive and source.drive.casefold() == folder.drive.casefold():
            raise ValueError('Output must be on a different drive from the source')
    folder.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(records, 1):
        if Path(row['id']).name != row['id'] or row['seconds'] != 60 or row['start'] < 0:
            raise ValueError('Invalid window')
        source = Path(row['audio']).resolve(strict=True)
        info = source.stat()
        identity = {'audio': str(source), 'start': row['start'], 'seconds': row['seconds'],
                    'source_bytes': info.st_size, 'source_mtime_ns': info.st_mtime_ns}
        dest, meta = folder / (row['id'] + '.wav'), folder / (row['id'] + '.json')
        if dest.exists() or meta.exists():
            saved = json.loads(meta.read_text(encoding='utf-8')) if meta.exists() else {}
            actual_start = saved.pop('actual_start', identity['start'])
            if not dest.exists() or saved != identity or not max(0, identity['start'] - 1) <= actual_start <= identity['start']:
                raise ValueError(f'Incomplete or changed staged input: {dest}')
            validate(dest)
            continue
        tmp = folder / (row['id'] + '.tmp')
        for start in (row['start'], max(0, row['start'] - 1)):
            if tmp.exists():
                partial = folder / (row['id'] + '.partial')
                if not partial.exists():
                    tmp.replace(partial)
            subprocess.run([a.ffmpeg, '-v', 'error', '-ss', str(start), '-i', str(source),
                            '-map', '0:a:0', '-vn', '-t', '60', '-ar', '48000', '-ac', '2',
                            '-c:a', 'pcm_s16le', '-f', 'wav', '-y', str(tmp)], check=True, timeout=120)
            try:
                validate(tmp)
                if start != row['start']:
                    identity['actual_start'] = start
                break
            except ValueError:
                if start == max(0, row['start'] - 1):
                    raise
        dest_meta = meta.with_suffix('.json.tmp')
        dest_meta.write_text(json.dumps(identity, indent=2) + '\n', encoding='utf-8')
        tmp.replace(dest)
        dest_meta.replace(meta)
        print(f'{i}/{len(records)}: {row["id"]}', flush=True)


if __name__ == '__main__':
    main()
