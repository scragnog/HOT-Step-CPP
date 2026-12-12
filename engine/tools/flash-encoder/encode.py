"""Encode a recording to Flash DiT latents in NumPy [frames, 128] format."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.nn import functional as F

from codec import Encoder, RATE, SAMPLES_PER_FRAME, encode_audio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.out.suffix != ".npy" or args.out.exists():
        p.error("--out must be an unused .npy path")
    torch.set_num_threads(args.threads)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(args.audio), "-map", "0:a:0",
                          "-vn", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "pipe:1"],
                         check=True, stdout=subprocess.PIPE, timeout=300).stdout
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    if not len(samples):
        raise ValueError("Recording has no audio samples")
    audio = torch.from_numpy(samples.T.copy()).unsqueeze(0).to(args.device)
    audio = F.pad(audio, (0, -audio.shape[-1] % SAMPLES_PER_FRAME))
    model = Encoder().to(args.device, memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True)["model"])
    latent = encode_audio(model, audio)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, latent[0].cpu().numpy().astype("<f4"))
    print(f"{latent.shape[1]} frames -> {args.out}")


if __name__ == "__main__":
    main()
