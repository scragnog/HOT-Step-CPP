"""Compare flash-prepare latents against the upstream one-pass PyTorch encoder.

Use a flash-prepare manifest whose audio inputs are stereo 48 kHz PCM16 WAV files.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from codec import CHANNELS, Decoder, SpectralMetrics
from data import read_corpus_audio, read_manifest
from prepare_album import song_snr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "source", "decoder", "encoder-code", "encoder-weights"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.encoder_code))
    from ace_spec_encoder_v2 import AceSpecEncoderV2

    torch.set_num_threads(2)
    device = torch.device("cuda")
    encoder = AceSpecEncoderV2.from_pretrained(args.encoder_weights, device=device)
    decoder = Decoder(args.source, args.decoder, device)
    metrics = SpectralMetrics().to(device)
    rows = list(read_manifest(args.prepared / "manifest.jsonl"))
    if not rows:
        parser.error("prepared manifest is empty")
    passed = True
    for row in rows:
        frames = row["n_tokens"]
        audio = read_corpus_audio(Path(row["audio"]), 0, frames).to(device)
        native = np.load(args.prepared / row["latents"], allow_pickle=False)
        if native.shape != (frames, CHANNELS) or native.dtype != np.float32 or not np.isfinite(native).all():
            raise ValueError(f"{row['id']}: invalid latent array {native.shape}, {native.dtype}")
        native = torch.from_numpy(native).to(device)
        reference = encoder.encode_track(audio, device=device).to(device)
        cosine = torch.nn.functional.cosine_similarity(native.flatten(), reference.flatten(), dim=0).item()
        ref_snr = song_snr(decoder, metrics, audio[None], reference[None])
        native_snr = song_snr(decoder, metrics, audio[None], native[None])
        delta = native_snr - ref_snr
        ok = cosine >= 0.999 and abs(delta) <= 0.1
        passed &= ok
        print(f"{row['id']} {frames} frames cosine={cosine:.7f} PyTorch={ref_snr:.4f} dB "
              f"ggml={native_snr:.4f} dB delta={delta:+.4f} dB {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
