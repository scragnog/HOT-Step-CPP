"""Score translator reconstructions on staged E2 windows."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np
import torch

from codec import Decoder, SpectralMetrics, SAMPLES_PER_FRAME
from data import write_json
from translator_train import Translator


def measurements(waveform):
    window = torch.hann_window(4096, device=waveform.device)
    spec = torch.stft(waveform, 4096, 480, window=window, pad_mode='constant', return_complex=True)
    side = waveform[0] - waveform[1]
    side_spec = torch.stft(side, 4096, 480, window=window, pad_mode='constant', return_complex=True)
    return spec.abs().diff(dim=-1).abs().mean(), side.square().mean(), side_spec[:18].abs().square().sum()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'weights', 'source', 'decoder', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    dev = torch.device(a.device)
    torch.set_num_threads(2)
    state = torch.load(a.weights, map_location='cpu', weights_only=True)
    net = Translator(state['recipe']['width'], state['recipe']['depth']).to(dev).eval()
    net.load_state_dict(state['model'])
    xm, xs, ym, ys = [v.to(dev) for v in state['norms']]
    decoder = Decoder(a.source, a.decoder, dev)
    metrics = SpectralMetrics().to(dev)
    rows = []
    for line in a.manifest.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        audio_path = (a.manifest.parent / row['audio']).resolve(strict=True)
        yue_path = (a.manifest.parent / row['yue']).resolve(strict=True)
        yue = np.load(yue_path, allow_pickle=False)
        if yue.ndim != 2 or yue.shape[1] != 64 or not len(yue) or not np.isfinite(yue).all():
            raise ValueError(f'Invalid YuE2 latent: {yue_path}')
        with wave.open(str(audio_path), 'rb') as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (2, 2, 48000, len(yue)*SAMPLES_PER_FRAME):
                raise ValueError(f'Audio and latent do not match: {audio_path}')
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype(np.float32) / 32768
        ref = torch.from_numpy(pcm.reshape(-1, 2).T.copy()).to(dev)
        with torch.no_grad():
            features = torch.from_numpy(yue.astype(np.float32)).to(dev).T[None]
            latent = (net((features-xm)/xs)*ys + ym).transpose(1, 2)
            result = decoder(latent)[0]
            expected, actual = measurements(ref), measurements(result)
            if any(float(x) <= 0 for x in expected):
                raise ValueError(f'Zero reference energy: {audio_path}')
            ratios = [float(x/y) for x, y in zip(actual, expected)]
            snr = float(metrics.snr(metrics.mel(metrics.spectra(result[None])), metrics.mel(metrics.spectra(ref[None]))))
        rows.append({'id': row['id'], 'flux': ratios[0], 'side': ratios[1],
                     'side_below_200': ratios[2], 'mel_snr': snr})
        print(json.dumps(rows[-1]), flush=True)
    if not rows:
        raise ValueError('Empty evaluation manifest')
    summary = {name: float(np.mean([r[name] for r in rows])) for name in ('flux', 'side', 'side_below_200', 'mel_snr')}
    write_json(a.out, {'windows': rows, 'mean': summary})
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
