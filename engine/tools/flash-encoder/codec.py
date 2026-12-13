"""Trainable Flash encoder and differentiable wrapper for the released decoder."""
import importlib.util
import json

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file

RATE = 48_000
FFT = 4096
HOP = 480
SAMPLES_PER_FRAME = 1920
FRAMES_PER_LATENT = SAMPLES_PER_FRAME // HOP  # STFT frames per latent frame
CHANNELS = 128


class DownBlock(nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__()
        self.pool = nn.AvgPool2d(stride)
        self.skip = nn.Conv2d(ci, co, 1)
        self.down = nn.Conv2d(ci, co, tuple(max(3, 2 * s) for s in stride), stride,
                              tuple(max(1, s // 2) for s in stride))
        self.conv = nn.Conv2d(co, co, 3, padding=1)
        self.norm = nn.GroupNorm(8, co)

    def forward(self, x):
        return self.skip(self.pool(x)) + self.conv(F.silu(self.norm(self.down(x))))


class Encoder(nn.Module):
    """Stereo complex STFT to [batch, latent frame, channel]."""
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(FFT), persistent=False)
        # (time, frequency) strides of SpecDecoder in reverse order.
        strides = [(1, 2), (1, 2), (1, 4), (1, 2), (1, 2), (2, 2), (2, 2)]
        widths = [4, 24, 32, 48, 64, 96, 128, 192]
        self.down = nn.Sequential(*(DownBlock(ci, co, stride)
                                    for ci, co, stride in zip(widths, widths[1:], strides)))
        self.bottleneck = nn.Sequential(nn.Conv1d(widths[-1] * 8, 384, 1),
                                        nn.SiLU(), nn.Conv1d(384, 384, 3, padding=1),
                                        nn.SiLU(), nn.Conv1d(384, CHANNELS, 1))

    def forward(self, audio):
        batch, sides, samples = audio.shape
        if sides != 2 or not samples or samples % SAMPLES_PER_FRAME:
            raise ValueError("Encoder requires stereo audio in whole 1920-sample frames")
        spectrum = torch.stft(audio.reshape(-1, samples).float(), FFT, HOP,
                              window=self.window, pad_mode="constant", normalized=True,
                              return_complex=True)
        # The decoder omits Nyquist and emits exactly four STFT frames per latent.
        spectrum = torch.view_as_real(spectrum[:, :-1, :-1])
        features = spectrum.reshape(batch, sides, FFT // 2, -1, 2)
        features = features.permute(0, 1, 4, 3, 2).flatten(1, 2)
        features = self.down(torch.asinh(features * 8))
        return self.bottleneck(features.transpose(-1, -2).flatten(1, 2)).transpose(1, 2)


@torch.no_grad()
def encode_audio(model, audio):
    """Bound STFT and convolution memory using overlapping latent-frame windows."""
    frames = audio.shape[-1] // SAMPLES_PER_FRAME
    parts = []
    for start in range(0, frames, 96):
        lo, hi = max(0, start - 16), min(frames, start + 112)
        latent = model(audio[..., lo * SAMPLES_PER_FRAME:hi * SAMPLES_PER_FRAME])
        parts.append(latent[:, start - lo:min(frames, start + 96) - lo])
    return torch.cat(parts, dim=1)


class Snake(torch.autograd.Function):
    """x + sin(alpha x)^2 / beta. The hand-written backward keeps only x and runs three full-size
    kernels instead of autograd's eight, which cuts refinement memory by a third."""
    @staticmethod
    def forward(ctx, x, alpha, inverse_beta):
        ctx.save_for_backward(x, alpha, inverse_beta)
        return torch.addcmul(x, (x * alpha).sin_().square_(), inverse_beta)

    @staticmethod
    def backward(ctx, grad):
        x, alpha, inverse_beta = ctx.saved_tensors
        return torch.addcmul(grad, grad, (x * (2 * alpha)).sin_().mul_(alpha * inverse_beta)), None, None


class FoldedSnake(nn.Module):
    def __init__(self, original, alpha, inverse_beta):
        super().__init__()
        shape = (1, -1, 1) if hasattr(original, "in_features") else (1, 1, 1, -1)
        self.register_buffer("alpha", alpha.reshape(shape))
        self.register_buffer("inverse_beta", inverse_beta.reshape(shape))

    def forward(self, x):
        # The upstream inference-only out= implementation blocks latent gradients.
        return Snake.apply(x, self.alpha, self.inverse_beta)


class Decoder(nn.Module):
    """Use upstream architecture, folded weights and streaming chunk ownership."""
    def __init__(self, source, assets, device):
        super().__init__()
        model_path = source / "acemusic/backend/pytorch/audio_decoder_model.py"
        spec = importlib.util.spec_from_file_location("flash_upstream_decoder", model_path)
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        config = json.loads((assets / "config.json").read_text(encoding="utf-8"))
        if (config["fft_size"], config["hop_size"], config["samples_per_latent"],
                config["latent_channels"]) != (FFT, HOP, SAMPLES_PER_FRAME, CHANNELS):
            raise ValueError("Unexpected Flash decoder geometry")
        self.chunk = config["chunk_frames"]
        self.overlap = config["chunk_overlap"]
        self.istft = upstream.istft_center_true
        with torch.device("meta"):
            self.model = upstream.SpecDecoder(C0=config["width"])
        weights = load_file(assets / "weights.safetensors")
        for name, module in list(self.model.named_modules()):
            if isinstance(module, (upstream.SnakeBeta1d, upstream.SnakeBeta2d)):
                alpha = weights.pop(name + ".alpha")
                inverse_beta = weights.pop(name + ".inverse_beta")
                self.model.set_submodule(name, FoldedSnake(module, alpha, inverse_beta))
            elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
                nn.utils.parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
                key = name + ".weight"
                weight = weights[key]
                if weight.ndim == 2:
                    weight = weight.reshape(module.weight.shape)
                elif isinstance(module, nn.ConvTranspose2d):
                    weight = weight.permute(3, 0, 1, 2)
                else:
                    weight = weight.permute(0, 3, 1, 2)
                weights[key] = weight.contiguous()
        # FoldedSnake buffers already reference the loaded tensors.
        missing, unexpected = self.model.load_state_dict(weights, strict=False, assign=True)
        expected = {name for name, _ in self.model.named_buffers()}
        if set(missing) != expected or unexpected:
            raise ValueError(f"Decoder weight mismatch: missing {missing}, unexpected {unexpected}")
        self.register_buffer("window", torch.hann_window(FFT))
        self.requires_grad_(False).eval().to(device=device, dtype=torch.float32)
        self.checkpoint = True

    def spectra(self, features, rows=None):
        """Left and right spectra. `rows` = (first, end) keeps only those STFT frames after the last
        block that upsamples time; the later blocks see only ±13 frames, so frames well inside the
        kept range are unchanged and the full-resolution blocks do less work."""
        model = self.model
        grad = torch.is_grad_enabled() and self.checkpoint
        if rows is None and not grad:
            return model(features)

        def run(module, x):
            # Save only block boundaries, including on the two full-resolution stereo branches.
            return checkpoint(module, x, use_reentrant=False) if grad else module(x)

        last_time = max(i for i, block in enumerate(model.decoder_stream) if block.stride[0] != 1)
        b, _, t = features.shape
        z = run(model.bottleneck_block, features)
        z = z.reshape(b, 8 * model.C0, 8, t).permute(0, 1, 3, 2)
        z = run(model.pre_split_block, z)
        sides = []
        for side in z.chunk(2, dim=1):
            for i, block in enumerate(model.decoder_stream):
                side = run(block, side)
                if rows and i == last_time:
                    side = side[:, :, rows[0]:rows[1]]
            sides.append(run(model.output_conv, side))
        return sides

    def decode_chunk(self, latent, rows=None):
        """Audio for `latent` [B, frames, 128]; with `rows`, only for those STFT frames (4 per latent
        frame), and only the part more than about 20 frames from a cut edge matches the full decode."""
        first, end = rows or (0, latent.shape[1] * FRAMES_PER_LATENT)
        waveforms = []
        for channel in self.spectra(latent.transpose(1, 2).to(self.model.output_conv.weight.dtype), rows):
            channel = channel.float()
            spectrum = torch.complex(channel[:, 0], channel[:, 1]).transpose(1, 2)
            spectrum = F.pad(spectrum, (0, 0, 0, 1))
            waveforms.append(self.istft(spectrum, FFT, HOP, FFT, self.window, (end - first) * HOP))
        return torch.stack(waveforms, dim=1)

    def chunks(self, total):
        """(start, first owned frame, end of owned frames) for each chunk decoded from `total` frames.
        A chunk's audio depends only on latent[start:start + chunk]."""
        last = max(0, total - self.chunk)
        out, position = [], 0
        for start in [*range(0, last, self.chunk - self.overlap), last]:
            end = min(total, start + self.chunk)
            stable = end if start == last else end - self.overlap // 2
            if stable > position:
                out.append((start, position, stable))
                position = stable
        return out

    def forward(self, latent):
        pieces = []
        for start, lo, hi in self.chunks(latent.shape[1]):
            chunk = self.decode_chunk(latent[:, start:start + self.chunk])
            pieces.append(chunk[..., (lo - start) * SAMPLES_PER_FRAME:(hi - start) * SAMPLES_PER_FRAME])
        return torch.cat(pieces, dim=-1)


class SpectralMetrics(nn.Module):
    def __init__(self, sizes=(512, 1024, 2048, 4096)):
        super().__init__()
        self.sizes = sizes
        mel_max = 2595 * torch.log10(torch.tensor(1 + RATE / 2 / 700))
        edges = 700 * (10 ** (torch.linspace(0, mel_max, 82) / 2595) - 1)
        for size in sizes:
            freqs = torch.linspace(0, RATE / 2, size // 2 + 1)[:, None]
            lo, mid, hi = edges[:-2], edges[1:-1], edges[2:]
            weights = torch.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid))
            self.register_buffer(f"mel_{size}", weights.clamp_min(0))
            self.register_buffer(f"window_{size}", torch.hann_window(size))

    def spectra(self, wave):
        wave = wave.flatten(0, 1).float()
        return [torch.stft(wave, size, size // 4, window=getattr(self, f"window_{size}"),
                           normalized=True, pad_mode="constant", return_complex=True).abs()
                for size in self.sizes]

    def mel(self, spectra):
        return [(s.transpose(-1, -2).square() @ getattr(self, f"mel_{size}")).clamp_min(1e-10).sqrt()
                for s, size in zip(spectra, self.sizes)]

    @staticmethod
    def snr(actual, target):
        return torch.stack([10 * torch.log10((ref.square().sum() + 1e-12) /
                            ((got - ref).square().sum() + 1e-12))
                            for got, ref in zip(actual, target)]).mean()

    @staticmethod
    def distance(actual, target):
        return torch.stack([(got.clamp_min(1e-4).log() - ref.clamp_min(1e-4).log()).abs().mean()
                            for got, ref in zip(actual, target)]).mean()

    def loss(self, prediction, target_spec, target_mel):
        spec = self.spectra(prediction)
        return -self.snr(self.mel(spec), target_mel) / 10 + self.distance(spec, target_spec)
