"""Compare encoder reconstructions on the fixed token-benchmark windows."""
import argparse
import json
import sys
from pathlib import Path, PureWindowsPath

import numpy as np
import torch

from codec import Decoder, Encoder, SpectralMetrics, encode_audio, SAMPLES_PER_FRAME
from prepare_album import decode_song


def measurements(wave):
    window = torch.hann_window(4096, device=wave.device)
    spec = torch.stft(wave, 4096, 480, window=window, pad_mode="constant", return_complex=True)
    flux = spec.abs().diff(dim=-1).abs().mean()
    side = wave[0] - wave[1]
    side_spec = torch.stft(side, 4096, 480, window=window, pad_mode="constant", return_complex=True)
    return flux, side.square().mean(), side_spec[:18].abs().square().sum()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "dataset", "source", "decoder", "weights", "roman", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda")
    sys.path.insert(0, str(a.roman))
    from ace_spec_encoder_v2 import AceSpecEncoderV2
    roman = AceSpecEncoderV2.from_pretrained(a.roman / "ace_spec_encoder_v2.safetensors", device=device)
    e1 = Encoder().to(device, memory_format=torch.channels_last).eval()
    e1.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True)["model"])
    decoder = Decoder(a.source, a.decoder, device)
    metrics = SpectralMetrics().to(device)
    rows = []
    for record in map(json.loads, (a.reference / "album.jsonl").read_text(encoding="utf-8").splitlines()):
        sid = record["id"]
        audio, frames = decode_song(a.dataset / PureWindowsPath(record["audio"]).name)
        # Staging uses rounded PCM16; recreate it before reading the exact benchmark windows.
        audio = (audio.clamp(-1, 32767 / 32768) * 32768).round() / 32768
        with np.load(a.reference / f"album-{sid}.npz") as pred:
            n = min(frames, *(len(pred[k]) for k in ("head", "audio", "text")))
        for index, frac in enumerate((0.25, 0.5, 0.75)):
            lo = max(0, min(int(n * frac) - 384, n - 768))
            count = min(768, n - lo)
            ref = audio[:, lo*SAMPLES_PER_FRAME:(lo+count)*SAMPLES_PER_FRAME].to(device)
            refined = np.fromfile(a.reference / f"{sid}-{index}.ref", dtype="<f4").reshape(-1, 128)
            if len(refined) != count:
                raise ValueError(f"Window mismatch: {sid} {index}")
            with torch.no_grad():
                target = measurements(ref)
                target_mel = metrics.mel(metrics.spectra(ref[None]))
                enc = encode_audio(e1, ref[None])
                rom = roman.encode_track(ref, device=device).to(device)[None].float()
                for name, z in (("e1", enc), ("refined", torch.from_numpy(refined).to(device)[None]), ("roman", rom)):
                    if z.shape != (1, count, 128):
                        raise ValueError(f"Unexpected latent shape: {sid} {name} {z.shape}")
                    result = decoder(z)[0]
                    actual = measurements(result)
                    ratios = [float(x / y) for x, y in zip(actual, target)]
                    snr = float(metrics.snr(metrics.mel(metrics.spectra(result[None])), target_mel))
                    rows.append(dict(id=sid, window=index, start=lo, arm=name, flux=ratios[0],
                                     side=ratios[1], side_below_200=ratios[2], mel_snr=snr))
            print(json.dumps(rows[-3:]), flush=True)
    a.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
