"""Refine staged one-minute windows with Roman's warm start and a stereo term."""
import argparse
import json
import sys
import time
from pathlib import Path
import wave

import numpy as np
import torch

from codec import Decoder, SAMPLES_PER_FRAME, SpectralMetrics
from data import write_json
from prepare_album import song_snr
from translator_eval import measurements
from translator_pilot import digest
from translator_refinement import refine_stereo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('selection', 'audio', 'source', 'decoder', 'roman', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--lr', type=float, default=0.02)
    p.add_argument('--side-weight', type=float, default=0.1)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--limit', type=int, default=0, help='only the first N selected windows; 0 means all')
    a = p.parse_args()
    if a.steps < 1 or a.lr <= 0 or a.side_weight < 0 or a.shards < 1 or a.limit < 0 or not 0 <= a.shard < a.shards:
        p.error('Invalid refinement recipe or shard')
    torch.set_num_threads(2)
    sys.path.insert(0, str(a.roman))
    from ace_spec_encoder_v2 import AceSpecEncoderV2
    device = torch.device('cuda')
    identity_files = [a.roman / 'ace_spec_encoder_v2.py', a.roman / 'ace_spec_encoder_v2.safetensors',
                      a.decoder / 'config.json', a.decoder / 'weights.safetensors', Path(__file__),
                      a.source / 'acemusic/backend/pytorch/audio_decoder_model.py',
                      Path(__file__).with_name('codec.py'), Path(__file__).with_name('translator_refinement.py'),
                      Path(__file__).with_name('translator_eval.py')]
    selection = [json.loads(line) for line in a.selection.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    ids = [row['id'] for row in selection]
    if not ids or len(set(ids)) != len(ids) or any(Path(key).name != key for key in ids):
        raise ValueError('Invalid or duplicate selected IDs')
    identity = {'steps': a.steps, 'lr': a.lr, 'side_weight': a.side_weight, 'shards': a.shards, 'shard': a.shard,
                'selection_sha256': digest(a.selection),
                'sha256': [digest(path) for path in identity_files]}
    a.out.mkdir(parents=True, exist_ok=True)
    state_path = a.out / 'refine.json'
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'identity': identity, 'windows': {}}
    if state.get('identity') != identity:
        raise ValueError('Resume requires the same models, implementation and recipe')
    roman = AceSpecEncoderV2.from_pretrained(a.roman / 'ace_spec_encoder_v2.safetensors', device=device)
    decoder = Decoder(a.source, a.decoder, device)
    metrics = SpectralMetrics().to(device)
    selected = sorted(ids)
    if a.limit:
        selected = selected[:a.limit]
    for index, key in enumerate(selected):
        if index % a.shards != a.shard:
            continue
        path = a.audio / (key + '.wav')
        dest = a.out / (path.stem + '.npy')
        temp = dest.with_suffix('.npy.tmp')
        audio_hash = digest(path)
        if path.stem in state['windows']:
            record = state['windows'][path.stem]
            if not dest.exists() and temp.exists() and digest(temp) == record['latent_sha256']:
                temp.replace(dest)
            if record['audio_sha256'] != audio_hash or not dest.exists() or digest(dest) != record['latent_sha256']:
                raise ValueError(f'Changed or missing completed window: {path}')
            continue
        if dest.exists():
            raise ValueError(f'Unrecorded output, refusing to overwrite: {dest}')
        with wave.open(str(path), 'rb') as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (2, 2, 48000, 60*48000):
                raise ValueError(f'Invalid staged audio: {path}')
            raw = wav.readframes(wav.getnframes())
        data = np.frombuffer(raw, dtype='<i2').astype(np.float32).reshape(-1, 2).T.copy() / 32768
        audio = torch.from_numpy(data)[None].to(device)
        started = time.monotonic()
        with torch.no_grad():
            warm = roman.encode_track(audio[0], device=device).to(device)[None].float()
        if warm.shape != (1, audio.shape[-1] // SAMPLES_PER_FRAME, 128) or not torch.isfinite(warm).all():
            raise ValueError(f'Invalid warm-start latent: {path}')
        refined, history = refine_stereo(decoder, metrics, audio, warm, a.steps, a.lr, a.side_weight)
        seconds = time.monotonic() - started
        snr_before = song_snr(decoder, metrics, audio, warm)
        snr_after = song_snr(decoder, metrics, audio, refined)
        with torch.no_grad():
            expected = measurements(audio[0])
            actual = measurements(decoder(refined)[0])
            if any(float(value) <= 0 for value in expected):
                raise ValueError(f'Zero reference energy: {path}')
            flux, side, side_low = [float(x/y) for x, y in zip(actual, expected)]
        with temp.open('wb') as stream:
            np.save(stream, refined[0].cpu().numpy().astype('<f4'), allow_pickle=False)
        record = {'audio_sha256': audio_hash, 'latent_sha256': digest(temp), 'seconds': seconds,
                  'warm_snr_db': snr_before, 'refined_snr_db': snr_after,
                  'flux': flux, 'side': side, 'side_below_200': side_low, 'objective': history}
        state['windows'][path.stem] = record
        write_json(state_path, state)
        temp.replace(dest)
        print(json.dumps({'id': path.stem, 'count': len(state['windows']), 'seconds': seconds,
                          'warm_snr_db': snr_before, 'refined_snr_db': snr_after,
                          'flux': flux, 'side': side, 'side_below_200': side_low}), flush=True)


if __name__ == '__main__':
    main()
