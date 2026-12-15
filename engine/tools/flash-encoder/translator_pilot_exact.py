"""Find the first Roman-start step meeting the float32 E1 refinement score."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path
import wave

import numpy as np
import torch

from codec import Decoder, Encoder, FRAMES_PER_LATENT, HOP, SAMPLES_PER_FRAME, SpectralMetrics, encode_audio
from data import write_json
from prepare_album import MARGIN, refine_song, song_snr
from translator_pilot import digest


def first_passing_step(decoder, metrics, audio, initial, threshold, steps, lr):
    """Score every Roman iterate through the float32 decoder, stopping at the first pass."""
    fast = copy.deepcopy(decoder)
    fast.model.to(torch.bfloat16, memory_format=torch.channels_last)
    fast.checkpoint = False
    chunks = decoder.chunks(initial.shape[1])
    targets = []
    for _, lo, hi in chunks:
        spec = metrics.spectra(audio[..., lo*SAMPLES_PER_FRAME:hi*SAMPLES_PER_FRAME])
        targets.append((spec, metrics.mel(spec)))
    latent = torch.nn.Parameter(initial.detach().clone())
    optimizer = torch.optim.Adam([latent], lr=lr, betas=(0.8, 0.99))
    scores = []
    for step in range(steps + 1):
        score = song_snr(decoder, metrics, audio, latent.detach())
        if not np.isfinite(score):
            raise ValueError(f'Non-finite float32 score at step {step}')
        scores.append(score)
        if score >= threshold:
            return step, scores
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        for (start, lo, hi), (target_spec, target_mel) in zip(chunks, targets):
            z = latent[:, start:start + fast.chunk]
            first, end = (lo-start)*FRAMES_PER_LATENT, (hi-start)*FRAMES_PER_LATENT
            left, right = max(0, first-MARGIN), min(z.shape[1]*FRAMES_PER_LATENT, end+MARGIN)
            wave = fast.decode_chunk(z, (left, right))[..., (first-left)*HOP:(end-left)*HOP]
            spec = metrics.spectra(wave)
            snr = metrics.snr(metrics.mel(spec), target_mel)
            (-snr/10 + metrics.distance(spec, target_spec)).backward()
        optimizer.step()
    return None, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('audio', 'source', 'decoder', 'e1', 'roman', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--steps', type=int, default=38)
    p.add_argument('--lr', type=float, default=0.02)
    p.add_argument('--tolerance', type=float, default=0.5)
    a = p.parse_args()
    if a.steps < 1 or a.lr <= 0 or a.tolerance < 0:
        p.error('Invalid recipe')
    torch.set_num_threads(2)
    sys.path.insert(0, str(a.roman))
    from ace_spec_encoder_v2 import AceSpecEncoderV2
    device = torch.device('cuda')
    identity_files = [a.e1, a.roman / 'ace_spec_encoder_v2.py', a.roman / 'ace_spec_encoder_v2.safetensors',
                      a.decoder / 'config.json', a.decoder / 'weights.safetensors',
                      a.source / 'acemusic/backend/pytorch/audio_decoder_model.py', Path(__file__),
                      Path(__file__).with_name('codec.py'), Path(__file__).with_name('prepare_album.py')]
    identity = {'steps': a.steps, 'lr': a.lr, 'tolerance': a.tolerance, 'sha256': [digest(x) for x in identity_files]}
    state = json.loads(a.out.read_text(encoding='utf-8')) if a.out.exists() else {'identity': identity, 'windows': {}}
    if state.get('identity') != identity:
        raise ValueError('Resume requires the same models, implementation and recipe')
    e1 = Encoder().to(device, memory_format=torch.channels_last).eval()
    e1.load_state_dict(torch.load(a.e1, map_location='cpu', weights_only=True)['model'])
    roman = AceSpecEncoderV2.from_pretrained(a.roman / 'ace_spec_encoder_v2.safetensors', device=device)
    decoder = Decoder(a.source, a.decoder, device)
    metrics = SpectralMetrics().to(device)
    for path in sorted(a.audio.glob('*.wav')):
        audio_hash = digest(path)
        if path.stem in state['windows']:
            if state['windows'][path.stem]['audio_sha256'] != audio_hash:
                raise ValueError(f'Audio changed since prior run: {path}')
            continue
        with wave.open(str(path), 'rb') as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (2, 2, 48000, 60*48000):
                raise ValueError(f'Invalid staged audio: {path}')
            raw = wav.readframes(wav.getnframes())
        data = np.frombuffer(raw, dtype='<i2').astype(np.float32).reshape(-1, 2).T.copy() / 32768
        audio = torch.from_numpy(data)[None].to(device)
        with torch.no_grad():
            start_e1 = encode_audio(e1, audio)
        began = time.monotonic()
        baseline = refine_song(decoder, metrics, audio, start_e1, a.steps, a.lr)
        baseline_time = time.monotonic() - began
        baseline_snr = song_snr(decoder, metrics, audio, baseline)
        began = time.monotonic()
        with torch.no_grad():
            start_roman = roman.encode_track(audio[0], device=device).to(device)[None].float()
        if start_roman.shape != (1, 1500, 128) or not torch.isfinite(start_roman).all():
            raise ValueError(f'Invalid Roman start: {path}')
        passing, scores = first_passing_step(decoder, metrics, audio, start_roman,
                                             baseline_snr-a.tolerance, a.steps, a.lr)
        elapsed = time.monotonic() - began
        row = {'audio_sha256': audio_hash, 'e1_snr_db': baseline_snr, 'e1_seconds': baseline_time,
               'roman_first_step': passing, 'roman_scores_db': scores, 'roman_seconds': elapsed}
        state['windows'][path.stem] = row
        write_json(a.out, state)
        print(json.dumps({'id': path.stem, 'count': len(state['windows']), **row}), flush=True)


if __name__ == '__main__':
    main()
