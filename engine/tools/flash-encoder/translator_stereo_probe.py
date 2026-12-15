"""Measure late stereo-refinement iterates with the float32 decoder."""
import argparse
import json
import sys
from pathlib import Path
import wave

import numpy as np
import torch

from codec import Decoder, SpectralMetrics
from data import write_json
from prepare_album import song_snr
from translator_pilot import digest
from translator_refinement import refine_stereo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('audio', 'source', 'decoder', 'roman', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--steps', type=int, default=46)
    p.add_argument('--from-step', type=int, default=38)
    a = p.parse_args()
    if a.steps < 1 or not 0 <= a.from_step <= a.steps or a.out.exists():
        p.error('Invalid steps or output already exists')
    torch.set_num_threads(2)
    sys.path.insert(0, str(a.roman))
    from ace_spec_encoder_v2 import AceSpecEncoderV2
    device = torch.device('cuda')
    roman = AceSpecEncoderV2.from_pretrained(a.roman / 'ace_spec_encoder_v2.safetensors', device=device)
    decoder = Decoder(a.source, a.decoder, device)
    metrics = SpectralMetrics().to(device)
    with wave.open(str(a.audio), 'rb') as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (2, 2, 48000, 60*48000):
            raise ValueError('Expected one minute of stereo PCM16 at 48 kHz')
        raw = wav.readframes(wav.getnframes())
    data = np.frombuffer(raw, dtype='<i2').astype(np.float32).reshape(-1, 2).T.copy() / 32768
    audio = torch.from_numpy(data)[None].to(device)
    with torch.no_grad():
        warm = roman.encode_track(audio[0], device=device).to(device)[None].float()
    if warm.shape != (1, 1500, 128) or not torch.isfinite(warm).all():
        raise ValueError('Invalid Roman start')
    scores = {}

    def score(step, best):
        if step >= a.from_step:
            scores[str(step)] = song_snr(decoder, metrics, audio, best)
            print(json.dumps({'step': step, 'mel_snr': scores[str(step)]}), flush=True)

    refine_stereo(decoder, metrics, audio, warm, a.steps, on_step=score)
    write_json(a.out, {'audio_sha256': digest(a.audio), 'scores': scores})


if __name__ == '__main__':
    main()
