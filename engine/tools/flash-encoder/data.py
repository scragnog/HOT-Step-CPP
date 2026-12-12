"""Manifest and audio I/O for the Flash encoder experiments."""
import hashlib
import json
from pathlib import Path
import subprocess
import wave

import numpy as np
import torch

from codec import RATE, SAMPLES_PER_FRAME


def read_manifest(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip() and line.endswith("\n"):
                yield json.loads(line)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def holdout_ids(corpus, count):
    ids = {row["id"] for row in read_manifest(corpus / "prompts.jsonl")}
    if count < 1 or len(ids) <= count:
        raise ValueError(f"Need more than {count} distinct prompts")
    return sorted(ids, key=lambda key: hashlib.sha256(key.encode("utf-8")).digest())[:count]


def corpus_rows(corpus):
    rows = list(read_manifest(corpus / "manifest.jsonl"))
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate corpus ID in manifest.jsonl")
    return rows


def read_corpus_audio(path, start, frames):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (2, 2, RATE):
            raise ValueError(f"Expected stereo 48 kHz PCM16: {path}")
        wav.setpos(start * SAMPLES_PER_FRAME)
        samples = wav.readframes(frames * SAMPLES_PER_FRAME)
    if len(samples) != frames * SAMPLES_PER_FRAME * 4:
        raise ValueError(f"Corpus audio shorter than its latent crop: {path}")
    data = np.frombuffer(samples, dtype="<i2").astype(np.float32) / 32768
    return torch.from_numpy(data.reshape(-1, 2).T.copy())


def read_real_audio(path, seconds, frames):
    # Request one extra frame to absorb FFmpeg seek and resampling rounding.
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(seconds), "-i", str(path),
                          "-map", "0:a:0", "-vn", "-t", str((frames + 1) / 25), "-ac", "2",
                          "-ar", str(RATE), "-f", "f32le", "pipe:1"],
                         check=True, stdout=subprocess.PIPE, timeout=120).stdout
    data = np.frombuffer(raw, dtype="<f4")
    if len(data) < frames * SAMPLES_PER_FRAME * 2:
        raise ValueError(f"Clip is too short for the requested frames: {path}")
    return torch.from_numpy(data[:frames * SAMPLES_PER_FRAME * 2].reshape(-1, 2).T.copy())


def write_wav(path, audio):
    pcm = (audio.squeeze(0).detach().cpu().float().T.clamp(-1, 32767 / 32768) * 32768)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(pcm.round().numpy().astype("<i2").tobytes())


def real_rows(manifest):
    rows = list(read_manifest(manifest))
    names = set()
    for row in rows:
        clip = row["id"]
        if not clip or Path(clip).name != clip or clip in (".", "..") or clip in names:
            raise ValueError(f"Invalid or duplicate real clip ID: {clip}")
        names.add(clip)
        row["audio"] = (manifest.parent / row["audio"]).resolve(strict=True)
    return rows
