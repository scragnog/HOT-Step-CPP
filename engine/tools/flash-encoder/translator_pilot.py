"""Compare refinement trajectories from E1 and a community encoder on staged windows."""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from codec import Decoder, Encoder, FRAMES_PER_LATENT, HOP, SAMPLES_PER_FRAME, SpectralMetrics, encode_audio
from data import write_json
from prepare_album import MARGIN, read_song


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def trajectory(decoder, metrics, audio, initial, steps, lr):
    """Use D0's chunk-grid objective and record its score at every iterate."""
    fast = copy.deepcopy(decoder)
    fast.model.to(torch.bfloat16, memory_format=torch.channels_last)
    fast.checkpoint = False
    chunks = decoder.chunks(initial.shape[1])
    targets = []
    for _, lo, hi in chunks:
        spec = metrics.spectra(audio[..., lo * SAMPLES_PER_FRAME:hi * SAMPLES_PER_FRAME])
        targets.append((spec, metrics.mel(spec)))
    param = torch.nn.Parameter(initial.detach().clone())
    optimizer = torch.optim.Adam([param], lr=lr, betas=(0.8, 0.99))
    scores = []
    best = float('-inf')
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        values = []
        with torch.set_grad_enabled(step < steps):
            for (start, lo, hi), (target_spec, target_mel) in zip(chunks, targets):
                latent = param[:, start:start + fast.chunk]
                first, end = (lo - start) * FRAMES_PER_LATENT, (hi - start) * FRAMES_PER_LATENT
                left, right = max(0, first - MARGIN), min(latent.shape[1] * FRAMES_PER_LATENT, end + MARGIN)
                wave = fast.decode_chunk(latent, (left, right))
                spec = metrics.spectra(wave[..., (first-left)*HOP:(end-left)*HOP])
                snr = metrics.snr(metrics.mel(spec), target_mel)
                values.append(snr.detach())
                if step < steps:
                    (-snr / 10 + metrics.distance(spec, target_spec)).backward()
        score = torch.stack(values).mean().item()
        if not np.isfinite(score):
            raise ValueError(f"Non-finite SNR at step {step}")
        best = max(best, score)
        scores.append(best)
        if step < steps:
            optimizer.step()
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('audio', 'source', 'decoder', 'e1', 'roman', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--steps', type=int, default=38)
    p.add_argument('--lr', type=float, default=0.02)
    a = p.parse_args()
    if a.steps < 1 or a.lr <= 0:
        p.error('steps and lr must be positive')
    torch.set_num_threads(2)
    sys.path.insert(0, str(a.roman))
    from ace_spec_encoder_v2 import AceSpecEncoderV2
    device = torch.device('cuda')
    e1 = Encoder().to(device, memory_format=torch.channels_last).eval()
    e1.load_state_dict(torch.load(a.e1, map_location='cpu', weights_only=True)['model'])
    roman = AceSpecEncoderV2.from_pretrained(a.roman / 'ace_spec_encoder_v2.safetensors', device=device)
    decoder = Decoder(a.source, a.decoder, device)
    metrics = SpectralMetrics().to(device)
    identity_files = [a.e1, a.roman / 'ace_spec_encoder_v2.py', a.roman / 'ace_spec_encoder_v2.safetensors',
                      a.decoder / 'config.json', a.decoder / 'weights.safetensors',
                      Path(__file__), Path(__file__).with_name('codec.py'), Path(__file__).with_name('prepare_album.py')]
    identity = {'steps': a.steps, 'lr': a.lr, 'sha256': [digest(path) for path in identity_files]}
    state = json.loads(a.out.read_text(encoding='utf-8')) if a.out.exists() else {'identity': identity, 'windows': {}}
    if state.get('identity') != identity:
        raise ValueError('Resume requires the same inputs, implementation and recipe')
    records = state['windows']
    for path in sorted(a.audio.glob('*.wav')):
        audio_hash = digest(path)
        if path.stem in records:
            if records[path.stem].get('audio_sha256') != audio_hash:
                raise ValueError(f'Audio changed since the last run: {path}')
            continue
        audio = read_song(a.audio.parent, path.stem) if a.audio.name == 'audio' else None
        if audio is None:
            import wave
            with wave.open(str(path), 'rb') as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (2, 2, 48000):
                    raise ValueError(f'Expected stereo PCM16 48 kHz: {path}')
                raw = wav.readframes(wav.getnframes())
            audio = torch.from_numpy((np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768).reshape(-1, 2).T.copy())
        if audio.shape[-1] != 1500 * SAMPLES_PER_FRAME:
            raise ValueError(f'Expected exactly 60 seconds: {path}')
        audio = audio.unsqueeze(0).to(device)
        with torch.no_grad():
            initial_e1 = encode_audio(e1, audio)
            initial_roman = roman.encode_track(audio[0], device=device).to(device)[None].float()
        if initial_e1.shape != initial_roman.shape or initial_roman.shape != (1, 1500, 128):
            raise ValueError(f'Unexpected latent shape for {path}')
        if not torch.isfinite(initial_e1).all() or not torch.isfinite(initial_roman).all():
            raise ValueError(f'Non-finite latent for {path}')
        started = time.monotonic()
        first = trajectory(decoder, metrics, audio, initial_e1, a.steps, a.lr)
        second = trajectory(decoder, metrics, audio, initial_roman, a.steps, a.lr)
        seconds = time.monotonic() - started
        records[path.stem] = {'e1': first, 'roman': second, 'seconds': seconds, 'audio_sha256': audio_hash}
        write_json(a.out, state)
        print(json.dumps({'id': path.stem, 'count': len(records), 'seconds_both': seconds,
                          'e1_38': first[-1], 'roman_38': second[-1]}), flush=True)


if __name__ == '__main__':
    main()
