"""Refine WAV windows supplied over stdin; return latents over stdout without disk writes."""
import argparse
import base64
import contextlib
import hashlib
import io
import json
import sys
import time
from pathlib import Path
import wave

import numpy as np
import torch

from codec import Decoder, SpectralMetrics
from prepare_album import song_snr
from translator_eval import measurements
from translator_pilot import digest
from translator_refinement import refine_stereo


def send(value):
    sys.stdout.write('E4JSON ' + json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')
    sys.stdout.flush()


def ratios(actual, expected):
    """Return None where the reference energy is zero, as for mono side."""
    return [float(x/y) if float(y) > 0 else None for x, y in zip(actual, expected)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'decoder', 'roman'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--steps', type=int, default=44)
    p.add_argument('--side-weight', type=float, default=0.1)
    a = p.parse_args()
    if a.steps < 1 or a.side_weight < 0:
        p.error('Invalid recipe')
    torch.set_num_threads(2)
    sys.path.insert(0, str(a.roman))
    from ace_spec_encoder_v2 import AceSpecEncoderV2
    device = torch.device('cuda')
    files = [a.roman / 'ace_spec_encoder_v2.py', a.roman / 'ace_spec_encoder_v2.safetensors',
             a.decoder / 'config.json', a.decoder / 'weights.safetensors',
             a.source / 'acemusic/backend/pytorch/audio_decoder_model.py', Path(__file__),
             Path(__file__).with_name('codec.py'), Path(__file__).with_name('translator_refinement.py'),
             Path(__file__).with_name('translator_eval.py'), Path(__file__).with_name('prepare_album.py')]
    fingerprint = [digest(path) for path in files]
    with contextlib.redirect_stdout(sys.stderr):
        roman = AceSpecEncoderV2.from_pretrained(a.roman / 'ace_spec_encoder_v2.safetensors', device=device)
        decoder = Decoder(a.source, a.decoder, device)
        metrics = SpectralMetrics().to(device)
    send({'kind': 'ready', 'steps': a.steps, 'side_weight': a.side_weight, 'sha256': fingerprint})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            key = request['id']
            if not isinstance(key, str) or Path(key).name != key or not key:
                raise ValueError('Invalid window ID')
            wav_bytes = base64.b64decode(request['wav'], validate=True)
            audio_hash = hashlib.sha256(wav_bytes).hexdigest()
            if audio_hash != request['audio_sha256']:
                raise ValueError('Audio transfer hash mismatch')
            with wave.open(io.BytesIO(wav_bytes), 'rb') as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (2, 2, 48000, 60*48000):
                    raise ValueError('Expected one minute of stereo PCM16 at 48 kHz')
                raw = wav.readframes(wav.getnframes())
            data = np.frombuffer(raw, dtype='<i2').astype(np.float32).reshape(-1, 2).T.copy() / 32768
            audio = torch.from_numpy(data)[None].to(device)
            started = time.monotonic()
            with torch.no_grad(), contextlib.redirect_stdout(sys.stderr):
                warm = roman.encode_track(audio[0], device=device).to(device)[None].float()
            if warm.shape != (1, 1500, 128) or not torch.isfinite(warm).all():
                raise ValueError('Invalid Roman latent')
            with contextlib.redirect_stdout(sys.stderr):
                refined, history = refine_stereo(decoder, metrics, audio, warm, a.steps, side_weight=a.side_weight)
            seconds = time.monotonic() - started
            with torch.no_grad(), contextlib.redirect_stdout(sys.stderr):
                snr_before = song_snr(decoder, metrics, audio, warm)
                snr_after = song_snr(decoder, metrics, audio, refined)
                expected, actual = measurements(audio[0]), measurements(decoder(refined)[0])
                # A mono reference has exactly zero side energy. Its ratio is
                # undefined, but its valid zero-side training target is useful.
                flux, side, side_low = ratios(actual, expected)
            buffer = io.BytesIO()
            np.save(buffer, refined[0].cpu().numpy().astype('<f4'), allow_pickle=False)
            latent_bytes = buffer.getvalue()
            send({'kind': 'result', 'id': key, 'audio_sha256': audio_hash,
                  'latent_sha256': hashlib.sha256(latent_bytes).hexdigest(),
                  'latent': base64.b64encode(latent_bytes).decode('ascii'), 'seconds': seconds,
                  'warm_snr_db': snr_before, 'refined_snr_db': snr_after, 'flux': flux,
                  'side': side, 'side_below_200': side_low, 'objective': history})
        except Exception as exc:
            send({'kind': 'error', 'message': str(exc)})
            raise


if __name__ == '__main__':
    main()
