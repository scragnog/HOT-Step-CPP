"""Stereo-aware refinement of Flash latents on the decoder's chunk grid."""
import copy

import numpy as np
import torch

from codec import FRAMES_PER_LATENT, HOP, SAMPLES_PER_FRAME
from prepare_album import MARGIN


def refine_stereo(decoder, metrics, audio, initial, steps, lr=0.02, side_weight=0.1, on_step=None):
    """Minimize the D0 spectral objective plus normalized decoded L-R waveform L1.

    Returns the best iterate by the full objective and its per-step scores. Equal
    chunk weights match the existing D0 refinement; this function does not
    decide whether the stereo term improves the held-out side-energy metric.
    """
    if steps < 1 or lr <= 0 or side_weight < 0:
        raise ValueError('steps and lr must be positive and side weight nonnegative')
    if audio.ndim != 3 or audio.shape[:2] != (1, 2) or audio.shape[-1] != initial.shape[1] * SAMPLES_PER_FRAME:
        raise ValueError('Expected one stereo wave aligned to the latent frames')
    fast = copy.deepcopy(decoder)
    fast.model.to(torch.bfloat16, memory_format=torch.channels_last)
    fast.checkpoint = False
    chunks = decoder.chunks(initial.shape[1])
    targets = []
    for _, lo, hi in chunks:
        wave = audio[..., lo * SAMPLES_PER_FRAME:hi * SAMPLES_PER_FRAME]
        spec = metrics.spectra(wave)
        side = wave[:, 0] - wave[:, 1]
        targets.append((spec, metrics.mel(spec), side, side.abs().mean().clamp_min(1e-4)))
    latent = torch.nn.Parameter(initial.detach().clone())
    optimizer = torch.optim.Adam([latent], lr=lr, betas=(0.8, 0.99))
    best, best_loss, history = None, float('inf'), []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        values = []
        with torch.set_grad_enabled(step < steps):
            for (start, lo, hi), (target_spec, target_mel, side, side_scale) in zip(chunks, targets):
                z = latent[:, start:start + fast.chunk]
                first, end = (lo-start) * FRAMES_PER_LATENT, (hi-start) * FRAMES_PER_LATENT
                left, right = max(0, first-MARGIN), min(z.shape[1]*FRAMES_PER_LATENT, end+MARGIN)
                wave = fast.decode_chunk(z, (left, right))[..., (first-left)*HOP:(end-left)*HOP]
                spec = metrics.spectra(wave)
                snr = metrics.snr(metrics.mel(spec), target_mel)
                side_error = ((wave[:, 0] - wave[:, 1] - side).abs().mean() / side_scale)
                objective = -snr / 10 + metrics.distance(spec, target_spec) + side_weight * side_error
                values.append(objective.detach())
                if step < steps:
                    objective.backward()
        score = torch.stack(values).mean().item()
        if not np.isfinite(score):
            raise ValueError(f'Non-finite refinement objective at step {step}')
        history.append(score)
        if score < best_loss:
            best, best_loss = latent.detach().clone(), score
        if on_step is not None:
            on_step(step, best)
        if step < steps:
            optimizer.step()
    return best, history
