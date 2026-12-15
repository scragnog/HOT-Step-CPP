"""Extend failed Roman-start pilot cases without changing the E1 baseline."""
import argparse
import json
import sys
import time
from pathlib import Path
import wave

import numpy as np
import torch

from codec import Decoder, SpectralMetrics
from data import write_json
from translator_pilot import digest
from translator_pilot_exact import first_passing_step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('pilot', 'audio', 'source', 'decoder', 'roman', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--max-steps', type=int, default=80)
    a = p.parse_args()
    prior = json.loads(a.pilot.read_text(encoding='utf-8'))
    recipe = prior['identity']
    if a.max_steps <= recipe['steps']:
        p.error('max-steps must exceed the original limit')
    check_files = [a.roman / 'ace_spec_encoder_v2.py', a.roman / 'ace_spec_encoder_v2.safetensors',
                   a.decoder / 'config.json', a.decoder / 'weights.safetensors',
                   a.source / 'acemusic/backend/pytorch/audio_decoder_model.py',
                   Path(__file__).with_name('translator_pilot_exact.py'), Path(__file__).with_name('codec.py'),
                   Path(__file__).with_name('prepare_album.py')]
    if [digest(path) for path in check_files] != recipe['sha256'][1:]:
        raise ValueError('Pilot models or implementation changed')
    identity = {'pilot_sha256': digest(a.pilot), 'max_steps': a.max_steps,
                'code_sha256': digest(Path(__file__))}
    state = json.loads(a.out.read_text(encoding='utf-8')) if a.out.exists() else {'identity': identity, 'windows': {}}
    if state['identity'] != identity:
        raise ValueError('Resume requires the same pilot and extension recipe')
    torch.set_num_threads(2)
    device = torch.device('cuda')
    sys.path.insert(0, str(a.roman))
    from ace_spec_encoder_v2 import AceSpecEncoderV2
    roman = AceSpecEncoderV2.from_pretrained(a.roman / 'ace_spec_encoder_v2.safetensors', device=device)
    decoder = Decoder(a.source, a.decoder, device)
    metrics = SpectralMetrics().to(device)
    for key, row in sorted(prior['windows'].items()):
        if key in state['windows']:
            if state['windows'][key]['max_difference_db'] > 0.01:
                raise ValueError(f'Prior extended trajectory failed reproducibility: {key}')
            continue
        if row['roman_first_step'] is not None:
            continue
        path = a.audio / (key + '.wav')
        if digest(path) != row['audio_sha256']:
            raise ValueError(f'Pilot audio changed: {key}')
        with wave.open(str(path), 'rb') as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (2, 2, 48000, 60*48000):
                raise ValueError(f'Invalid staged audio: {path}')
            raw = wav.readframes(wav.getnframes())
        data = np.frombuffer(raw, dtype='<i2').astype(np.float32).reshape(-1, 2).T.copy() / 32768
        audio = torch.from_numpy(data)[None].to(device)
        started = time.monotonic()
        with torch.no_grad():
            warm = roman.encode_track(audio[0], device=device).to(device)[None].float()
        if warm.shape != (1, 1500, 128) or not torch.isfinite(warm).all():
            raise ValueError(f'Invalid Roman start: {key}')
        passing, scores = first_passing_step(decoder, metrics, audio, warm,
                                             row['e1_snr_db']-recipe['tolerance'], a.max_steps, recipe['lr'])
        # The original scores are a reproducibility check, not a new baseline.
        previous = row['roman_scores_db']
        max_difference = max(abs(x-y) for x, y in zip(previous, scores))
        state['windows'][key] = {'roman_first_step': passing, 'roman_scores_db': scores,
                                 'seconds': time.monotonic()-started, 'max_difference_db': max_difference}
        write_json(a.out, state)
        print(json.dumps({'id': key, **state['windows'][key]}), flush=True)
        if max_difference > 0.01:
            raise ValueError(f'Extended trajectory differs from the original by {max_difference:.4f} dB: {key}')


if __name__ == '__main__':
    main()
