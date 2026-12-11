"""Streaming gate fixtures for ACE Music Flash, stitched by upstream's own acemusic/timeline.py.

    python stream_oracle.py oracle SOURCE BUILD GGUF FIXTURES OUT
        Renders FIXTURES/full_music_tokens.npy as upstream's fixed-window stream does
        (Timeline(16, fixed_window=True), one acemusic-dit and one acemusic-decode call per
        window) and writes OUT/window<k>.npy, OUT/stream_pcm.npy and OUT/windows.json.

    python stream_oracle.py replay SOURCE PROBE
        Stitches the windows that `flash-audio-probe --stage stream --out PROBE` saved
        (window<k>.npy, window<k>_pcm.npy) with upstream's Timeline and compares the result
        with the probe's own stream_pcm.npy. Exit 1 if they differ by more than 1e-6.

SOURCE is the upstream checkout at dd00bae; only acemusic/timeline.py is loaded from it.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def timeline_module(source):
    spec = importlib.util.spec_from_file_location("timeline", Path(source) / "acemusic" / "timeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def oracle(source, build, gguf, fixtures, out):
    tl = timeline_module(source)
    build, gguf, fixtures, out = map(Path, (build, gguf, fixtures, out))
    out.mkdir(parents=True, exist_ok=True)
    tokens = np.load(fixtures / "full_music_tokens.npy").astype(np.int32)
    seed = json.loads((fixtures / "request.json").read_text(encoding="utf-8"))["seed"]
    timeline = tl.Timeline(16, fixed_window=True)
    windows, parts = [], []
    # Live order, as in replay: windows fire on their tokens; the source closes after the last one.
    while (window := timeline.next_window(len(tokens), False) or timeline.next_window(len(tokens), True)) is not None:
        k = len(windows) + 1
        np.save(out / "tokens.npy", tokens[window.start : window.end])
        np.save(out / "reference.npy", timeline.reference(window))
        latent = out / f"window{k}.npy"
        subprocess.run(
            [build / "acemusic-dit", "--model", gguf / "dit.gguf", "--prompt-ids", fixtures / "prompt_ids.npy",
             "--lyric-ids", fixtures / "lyric_ids.npy", "--music-tokens", out / "tokens.npy", "--out", latent,
             "--seed", str(seed), "--reference", out / "reference.npy", "--redo", str(window.redo),
             "--sampler", "ab3", "--steps", "15"],
            check=True,
        )
        pcm_start = timeline.committed - window.start * tl.SAMPLES_PER_FRAME
        subprocess.run(
            [build / "acemusic-decode", "--model", gguf / "decoder.gguf", "--latent", latent,
             "--out", out / "decoded.npy", "--start-sample", str(pcm_start)],
            check=True,
        )
        _, pcm = timeline.accept(window, np.load(latent), np.load(out / "decoded.npy"),
                                     pcm_start=pcm_start, codec_tail=0)
        parts.append(pcm)
        windows.append(dict(start=window.start, end=window.end, overlap=window.overlap, redo=window.redo,
                            final=window.final, pcm_start=pcm_start))
    parts.append(timeline.finish()[1])
    np.save(out / "stream_pcm.npy", np.concatenate(parts).astype(np.float32))
    (out / "windows.json").write_text(json.dumps(windows) + "\n", encoding="utf-8")
    print(json.dumps(dict(windows=windows, samples=int(timeline.committed))))


def replay(source, probe):
    tl = timeline_module(source)
    probe = Path(probe)
    windows = json.loads((probe / "windows.json").read_text(encoding="utf-8"))
    timeline = tl.Timeline(16, fixed_window=True)
    parts = []
    available = windows[-1]["end"]
    for k, saved in enumerate(windows, 1):
        # Live order: every window fires as soon as its tokens exist; the source closes after the last token.
        window = timeline.next_window(available, False) or timeline.next_window(available, True)
        got = dict(start=window.start, end=window.end, overlap=window.overlap, redo=window.redo, final=window.final)
        if got != {key: saved[key] for key in got}:
            raise SystemExit(f"window {k}: upstream plans {got}, probe rendered {saved}")
        if timeline.committed - window.start * tl.SAMPLES_PER_FRAME != saved["pcm_start"]:
            raise SystemExit(f"window {k}: pcm_start differs")
        _, pcm = timeline.accept(window, np.load(probe / f"window{k}.npy"), np.load(probe / f"window{k}_pcm.npy"),
                                 pcm_start=saved["pcm_start"], codec_tail=0)
        parts.append(pcm)
    if timeline.next_window(available, True) is not None:
        raise SystemExit("upstream plans more windows than the probe rendered")
    parts.append(timeline.finish()[1])
    expected = np.concatenate(parts)
    actual = np.load(probe / "stream_pcm.npy")
    if expected.shape != actual.shape:
        raise SystemExit(f"shape {actual.shape}, upstream {expected.shape}")
    diff = float(np.abs(expected - actual).max())
    print(f"stream replay: {len(windows)} windows, {len(actual)} samples, max |diff| {diff:.3g}")
    sys.exit(0 if diff <= 1e-6 else 1)


if __name__ == "__main__":
    {"oracle": oracle, "replay": replay}[sys.argv[1]](*sys.argv[2:])
