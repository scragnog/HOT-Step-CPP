"""Refine an encoder latent against a stereo reference through the frozen decoder."""
import argparse
from pathlib import Path

import numpy as np
import torch

from codec import CHANNELS, SAMPLES_PER_FRAME, Decoder, SpectralMetrics
from data import read_real_audio, write_json, write_wav


def refine(decoder, metrics, audio, initial, steps, lr):
    """Return the iterate with the highest mel SNR, including the initial latent."""
    if steps < 1 or lr <= 0:
        raise ValueError("Refinement requires positive steps and learning rate")
    target_spec = metrics.spectra(audio)
    target_mel = metrics.mel(target_spec)
    latent = torch.nn.Parameter(initial.detach().clone())
    optimizer = torch.optim.Adam([latent], lr=lr)
    best = initial
    best_snr = float("-inf")
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < steps):
            prediction = decoder(latent)
            spec = metrics.spectra(prediction)
            snr = metrics.snr(metrics.mel(spec), target_mel)
            score = snr.item()
            if not np.isfinite(score):
                raise ValueError(f"Non-finite refinement at step {step}")
            if step == 0:
                initial_snr = score
            if score > best_snr:
                best, best_snr = latent.detach().clone(), score
            if step < steps:
                objective = -snr / 10 + metrics.distance(spec, target_spec)
                objective.backward()
                torch.nn.utils.clip_grad_norm_([latent], 1, error_if_nonfinite=True)
                optimizer.step()
    return best, initial_snr, best_snr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--latent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.015)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    array = np.load(args.latent, allow_pickle=False)
    if array.ndim != 2 or array.shape[1] != CHANNELS or not len(array):
        parser.error("latent must have shape [frames, 128]")
    audio = read_real_audio(args.audio, args.start, len(array)).unsqueeze(0).to(args.device)
    initial = torch.from_numpy(array).unsqueeze(0).to(args.device, dtype=torch.float32)
    assert audio.shape[-1] == initial.shape[1] * SAMPLES_PER_FRAME
    decoder = Decoder(args.source, args.decoder, args.device)
    metrics = SpectralMetrics().to(args.device)
    best, before, after = refine(decoder, metrics, audio, initial, args.steps, args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "refined.npy", best[0].cpu().numpy())
    with torch.no_grad():
        write_wav(args.out / "refined.wav", decoder(best))
    write_json(args.out / "refinement.json", {"encoder_mel_snr_db": before, "refined_mel_snr_db": after})


if __name__ == "__main__":
    main()
