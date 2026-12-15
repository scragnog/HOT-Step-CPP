"""Stream local WAVs to a remote GPU and write all experiment results locally."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from data import write_json
from translator_pilot import digest


def receive(stream):
    while True:
        line = stream.readline()
        if not line:
            raise RuntimeError('Remote worker exited before responding')
        text = line.decode('utf-8', errors='replace').rstrip()
        if text.startswith('E4JSON '):
            result = json.loads(text[7:])
            if result.get('kind') == 'error':
                raise RuntimeError('Remote worker: ' + result.get('message', 'unknown error'))
            return result
        print(text, file=sys.stderr, flush=True)


def accept_identity(state, identity, allow_worker_update):
    old = state.get('identity', {})
    if old == identity:
        return False
    old_sha, new_sha = old.get('sha256', []), identity['sha256']
    unchanged = {k: v for k, v in old.items() if k != 'sha256'} == {k: v for k, v in identity.items() if k != 'sha256'}
    worker_only = len(old_sha) == len(new_sha) and len(new_sha) > 5 and all(
        x == y for i, (x, y) in enumerate(zip(old_sha, new_sha)) if i != 5)
    if not (allow_worker_update and unchanged and worker_only and old_sha[5] != new_sha[5]):
        raise ValueError('Resume requires the same models, input list and recipe')
    state.setdefault('worker_revisions', []).append({'after_windows': len(state['windows']),
                                                     'old_sha256': old_sha[5], 'new_sha256': new_sha[5]})
    state['identity'] = identity
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('selection', 'audio', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('host', 'python', 'worker', 'source', 'decoder', 'roman'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--steps', type=int, default=44)
    p.add_argument('--side-weight', type=float, default=0.1)
    p.add_argument('--shards', type=int, default=2)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--allow-worker-update', action='store_true', help='accept a reviewed worker-only code change on resume')
    a = p.parse_args()
    if a.steps < 1 or a.side_weight < 0 or a.shards < 1 or a.limit < 0 or not 0 <= a.shard < a.shards:
        p.error('Invalid recipe or shard')
    if any(not re.fullmatch(r'[A-Za-z0-9_./:\\-]+', item) for item in (a.host, a.python, a.worker, a.source, a.decoder, a.roman)):
        p.error('Remote paths and host must use simple unquoted characters')
    selection = [json.loads(line) for line in a.selection.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    ids = sorted(row['id'] for row in selection)
    if not ids or len(set(ids)) != len(ids) or any(Path(key).name != key for key in ids):
        raise ValueError('Invalid or duplicate selected IDs')
    chosen = [key for i, key in enumerate(ids) if i % a.shards == a.shard]
    if a.limit:
        chosen = chosen[:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    worker_args = [a.python, '-B', '-u', a.worker, '--source', a.source, '--decoder', a.decoder,
                   '--roman', a.roman, '--steps', str(a.steps), '--side-weight', str(a.side_weight)]
    launch = worker_args if a.host == 'local' else ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', a.host, ' '.join(worker_args)]
    proc = subprocess.Popen(launch,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        ready = receive(proc.stdout)
        if ready.get('kind') != 'ready' or ready['steps'] != a.steps or ready['side_weight'] != a.side_weight:
            raise ValueError('Unexpected remote worker recipe')
        identity = {'steps': a.steps, 'lr': 0.02, 'side_weight': a.side_weight,
                    'shards': a.shards, 'shard': a.shard, 'selection_sha256': digest(a.selection),
                    'sha256': ready['sha256']}
        report = a.out / 'refine.json'
        state = json.loads(report.read_text(encoding='utf-8')) if report.exists() else {'identity': identity, 'windows': {}}
        if accept_identity(state, identity, a.allow_worker_update):
            write_json(report, state)
        for key in chosen:
            if (a.out / 'STOP').exists():
                print('STOP requested; completed windows are saved', flush=True)
                break
            audio = a.audio / (key + '.wav')
            audio_hash = digest(audio)
            dest, temp = a.out / (key + '.npy'), a.out / (key + '.npy.tmp')
            if key in state['windows']:
                old = state['windows'][key]
                if not dest.exists() and temp.exists() and digest(temp) == old['latent_sha256']:
                    temp.replace(dest)
                if old['audio_sha256'] != audio_hash or not dest.exists() or digest(dest) != old['latent_sha256']:
                    raise ValueError(f'Changed or missing completed window: {key}')
                continue
            if dest.exists():
                raise ValueError(f'Unrecorded output, refusing to overwrite: {dest}')
            wav = audio.read_bytes()
            request = {'id': key, 'audio_sha256': audio_hash, 'wav': base64.b64encode(wav).decode('ascii')}
            proc.stdin.write((json.dumps(request, separators=(',', ':')) + '\n').encode('ascii'))
            proc.stdin.flush()
            response = receive(proc.stdout)
            if response.get('kind') != 'result' or response.get('id') != key or response.get('audio_sha256') != audio_hash:
                raise ValueError(f'Wrong worker response: {key}')
            latent = base64.b64decode(response.pop('latent'), validate=True)
            if hashlib.sha256(latent).hexdigest() != response['latent_sha256']:
                raise ValueError(f'Latent transfer hash mismatch: {key}')
            array = np.load(io.BytesIO(latent), allow_pickle=False)
            if array.shape != (1500, 128) or array.dtype != np.dtype('<f4') or not np.isfinite(array).all():
                raise ValueError(f'Invalid returned latent: {key}')
            temp.write_bytes(latent)
            response.pop('kind'); response.pop('id')
            state['windows'][key] = response
            write_json(report, state)
            temp.replace(dest)
            print(json.dumps({'id': key, 'count': len(state['windows']), 'seconds': response['seconds'],
                              'refined_snr_db': response['refined_snr_db'], 'side': response['side']}), flush=True)
            if len(state['windows']) == 50:
                mean = sum(r['seconds'] for r in state['windows'].values()) / 50
                print(json.dumps({'first_50_seconds_per_window': mean, 'above_95_seconds': mean > 95}), flush=True)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
            raise RuntimeError('Remote worker did not exit after EOF')
        if code != 0 and sys.exc_info()[0] is None:
            raise RuntimeError(f'Remote worker exited with code {code}')


if __name__ == '__main__':
    main()
