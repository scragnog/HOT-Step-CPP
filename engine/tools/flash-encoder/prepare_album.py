"""Turn one labelled album into Flash DiT training songs: audio, predicted tokens, refined latents.

The DiT trainer (ace-train flash-dit-train) reads a manifest in flash-corpus's layout, so an
album and the rendered corpus train the same way. Steps, in order:

  select   dataset.json -> album.jsonl (id, audio path, caption, lyrics, plan fields)
  stage    full songs -> audio/<id>.wav (48 kHz stereo) and yue2_preprocess.json for MERT
           (then: ace-train yue2-tokenize --manifest <dir>/yue2_preprocess.json --tok <mert> --dump-mert)
  tokens   MERT features -> tokens/<id>.npy through the Flash token head (its top pick), plus
           topk/<id>.ids.npy and topk/<id>.probs.npy: the head's top --topk ids and softmax
           probabilities per frame, [frames, k], for flash-lm-train --soft. A head trained on several
           MERT blocks reads <dir>/codes/<id>.npy.mert.bNN.f16 per block (block 20 is the plain
           .mert.f16); dump them with ace-train yue2-tokenize --dump-mert-blocks.
  latents  encoder latents, then per-song refinement through the frozen decoder ->
           latents/<id>.npy (refined) and latents-encoder/<id>.npy (the warm start only)
  manifest manifest.jsonl for the trainer

Refinement optimises the whole song at once on the decoder's own chunk grid (refine_song), one
chunk at a time into a shared gradient, so memory stays flat for any song length and there are
no window seams.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time
import wave

import numpy as np
import torch

from codec import CHANNELS, FRAMES_PER_LATENT, HOP, RATE, SAMPLES_PER_FRAME, Decoder, Encoder, SpectralMetrics, encode_audio
from data import read_manifest, write_json

STEPS = 38  # refinement steps per song
MARGIN = 24  # STFT frames decoded beyond a chunk's own frames during refinement (receptive field + iSTFT)


def select(args):
    meta = json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    rows = []
    for sample in meta["samples"]:
        if sample.get("excluded") or not sample.get("caption") or not sample.get("audio_path"):
            continue
        path = Path(sample["audio_path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append({"id": f"{args.prefix}{len(rows) + 1:02d}", "audio": str(path), "caption": sample["caption"],
                     "lyrics": sample.get("lyrics") or "", "plan_caption": sample["caption"],
                     "plan_language": "en" if (sample.get("language") or "english") in ("english", "en") else sample["language"],
                     "plan_bpm": str(sample.get("bpm") or ""), "plan_key": sample.get("keyscale") or "",
                     "plan_timesig": str(sample.get("timesignature") or ""),
                     "plan_duration": float(sample.get("duration") or 0)})
    if not rows:
        raise ValueError("No usable samples")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"{len(rows)} songs -> {args.out}")


def album_rows(path):
    rows = list(read_manifest(path))
    for row in rows:
        row["audio"] = Path(row["audio"])
    return rows


def decode_song(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "2",
                          "-ar", str(RATE), "-f", "f32le", "pipe:1"], check=True, stdout=subprocess.PIPE,
                         timeout=600).stdout
    data = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    frames = len(data) // SAMPLES_PER_FRAME
    if frames < 1:
        raise ValueError(f"No audio in {path}")
    return torch.from_numpy(data[:frames * SAMPLES_PER_FRAME].T.copy()), frames


def stage(args):
    folder = args.out.resolve()
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    sources = []
    for row in album_rows(args.manifest):
        audio, frames = decode_song(row["audio"])
        target = folder / "audio" / (row["id"] + ".wav")
        pcm = (audio.T.clamp(-1, 32767 / 32768) * 32768).round().numpy().astype("<i2")
        with wave.open(str(target), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes(pcm.tobytes())
        sources.append({"name": row["id"], "source": str(target), "latents": f"latents/{row['id']}.npy",
                        "frames": frames, "clips": 0, "loudness_gain_db": 0})
        print(row["id"], frames, "frames", flush=True)
    write_json(folder / "yue2_preprocess.json", {
        "format": "yue2-preprocess-v1", "sample_rate": RATE, "downsampling_ratio": SAMPLES_PER_FRAME,
        "latent_dim": CHANNELS, "clip_frames": 1, "sources": sources, "clips": []})


def song_frames(folder, clip):
    with wave.open(str(folder / "audio" / (clip + ".wav")), "rb") as wav:
        return wav.getnframes() // SAMPLES_PER_FRAME


def read_song(folder, clip):
    with wave.open(str(folder / "audio" / (clip + ".wav")), "rb") as wav:
        raw = wav.readframes(wav.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    return torch.from_numpy(data.reshape(-1, 2).T.copy())


@torch.no_grad()
def predict_topk(model, feat, device, k, maxlen, rows, stride=384):
    """train_head.predict with the top-k: sliding windows of maxlen, each window's middle kept.
    Returns ids [T, k] and their softmax probabilities [T, k]. Column 0 is predict()'s own pick
    (the first of its top 5), so the hard tokens do not depend on k when bf16 logits tie; the rest
    are the next best ids in topk order."""
    T = len(feat[0])
    x = torch.from_numpy(rows(feat, 0, T).astype(np.float32)).to(device)
    ids = np.zeros((T, k), np.int64)
    probs = np.zeros((T, k), np.float32)
    margin = (maxlen - stride) // 2
    s = 0
    while True:
        e = min(s + maxlen, T)
        s0 = max(0, e - maxlen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x[s0:e][None])[0].float()
        lo = 0 if s0 == 0 else margin
        hi = e - s0 if e == T else maxlen - margin
        hard = lg[lo:hi].topk(5, dim=-1).indices[:, :1]
        top = lg[lo:hi].topk(min(k + 1, lg.shape[-1]), dim=-1).indices
        # the other ids, in order, with predict's pick taken out wherever it appears
        rest = top.gather(-1, torch.sort((top == hard).to(torch.int8), dim=-1, stable=True).indices)
        top = torch.cat([hard, rest[:, :k - 1]], -1)
        ids[s0 + lo:s0 + hi] = top.cpu().numpy()
        probs[s0 + lo:s0 + hi] = lg[lo:hi].softmax(-1).gather(-1, top).cpu().numpy()
        if e == T:
            break
        s = s0 + stride
    return ids, probs


def tokens(args):
    sys.path.insert(0, str(args.head_source))
    from train_head import MAXLEN, Tok, rows

    device = torch.device(args.device)
    state = torch.load(args.head, map_location=device, weights_only=True)
    blocks = state.get("blocks") or [20]
    model = Tok(n_in=len(blocks), mix=state.get("mix") or "softmax").to(device).eval()
    model.load_state_dict(state["model"])
    k = max(1, args.topk)
    (args.dir / "tokens").mkdir(exist_ok=True)
    if args.topk:
        (args.dir / "topk").mkdir(exist_ok=True)
    for row in album_rows(args.manifest):
        clip = row["id"]
        features = [np.fromfile(args.dir / "codes" / (clip + (".npy.mert.f16" if b == 20 else f".npy.mert.b{b:02d}.f16")),
                                dtype="<f2").reshape(-1, 1024) for b in blocks]
        n = min(len(f) for f in features)
        frames = song_frames(args.dir, clip)
        if not n or abs(n - frames) > 1 or any(len(f) != n for f in features):
            raise ValueError(f"{clip}: {[len(f) for f in features]} MERT rows (blocks {blocks}) for {frames} latent frames")
        ids, probs = predict_topk(model, features, device, k, MAXLEN, rows)
        indices = (np.arange(frames) - args.shift).clip(0, len(ids) - 1)
        stale = [args.dir / "topk" / (clip + suffix) for suffix in (".ids.npy", ".probs.npy")]
        for path in stale:  # an older pair must not outlive the tokens it was made with
            path.unlink(missing_ok=True)
        np.save(args.dir / "tokens" / (clip + ".npy"), ids[indices, 0].astype("<i4"))
        if args.topk:
            np.save(args.dir / "topk" / (clip + ".ids.npy"), ids[indices].astype("<i4"))
            np.save(args.dir / "topk" / (clip + ".probs.npy"), probs[indices].astype("<f4"))
        print(clip, frames, "tokens", f"top-{k} mass {probs[:, :k].sum(1).mean():.3f}" if args.topk else "", flush=True)


def refine_song(decoder, metrics, audio, initial, steps, lr):
    """Refine `initial` [1, T, 128] for the whole song at once on the decoder's own chunk grid.

    Each chunk's audio depends only on its 128 latent frames, so the loss on the frames a chunk
    owns is exact, and one chunk at a time is decoded and backpropagated into the shared latent's
    gradient: memory stays flat for any song length, there are no seams to manage, and every
    step updates the whole song. The decoder runs in bf16 without checkpointing, and past its last
    time upsampling only on the owned frames plus MARGIN; the scores reported by song_snr use the
    float32 decoder."""
    fast = copy.deepcopy(decoder)
    fast.model.to(torch.bfloat16, memory_format=torch.channels_last)
    fast.checkpoint = False
    chunks = decoder.chunks(initial.shape[1])
    targets = []
    for _, lo, hi in chunks:
        spec = metrics.spectra(audio[..., lo * SAMPLES_PER_FRAME:hi * SAMPLES_PER_FRAME])
        targets.append((spec, metrics.mel(spec)))
    param = torch.nn.Parameter(initial.detach().clone())
    # Measured on a 4.4 min song: higher rates and schedules lose; lower betas gain about 0.3 dB at 30 steps.
    optimizer = torch.optim.Adam([param], lr=lr, betas=(0.8, 0.99))
    best, best_snr = param.detach().clone(), float("-inf")
    for step in range(steps + 1):
        train = step < steps
        optimizer.zero_grad(set_to_none=True)
        scores = []
        with torch.set_grad_enabled(train):
            for (start, lo, hi), (target_spec, target_mel) in zip(chunks, targets):
                latent = param[:, start:start + fast.chunk]
                first, end = (lo - start) * FRAMES_PER_LATENT, (hi - start) * FRAMES_PER_LATENT
                rows = max(0, first - MARGIN), min(latent.shape[1] * FRAMES_PER_LATENT, end + MARGIN)
                wave = fast.decode_chunk(latent, rows)
                spec = metrics.spectra(wave[..., (first - rows[0]) * HOP:(end - rows[0]) * HOP])
                snr = metrics.snr(metrics.mel(spec), target_mel)
                scores.append(snr.detach())
                if train:
                    (-snr / 10 + metrics.distance(spec, target_spec)).backward()
        score = torch.stack(scores).mean().item()
        if not np.isfinite(score):
            raise ValueError(f"Non-finite refinement at step {step}")
        if score > best_snr:
            best, best_snr = param.detach().clone(), score
        if train:
            optimizer.step()
    return best


@torch.no_grad()
def song_snr(decoder, metrics, audio, latent):
    """Mel SNR of the whole song through the decoder's own chunking, in 60 s pieces to bound memory."""
    piece = 1500
    values = []
    for start in range(0, latent.shape[1], piece):
        end = min(latent.shape[1], start + piece)
        lo, hi = max(0, start - 32), min(latent.shape[1], end + 32)
        out = decoder(latent[:, lo:hi])[..., (start - lo) * SAMPLES_PER_FRAME:(end - lo) * SAMPLES_PER_FRAME]
        ref = audio[..., start * SAMPLES_PER_FRAME:end * SAMPLES_PER_FRAME]
        values.append(metrics.snr(metrics.mel(metrics.spectra(out)), metrics.mel(metrics.spectra(ref))).item())
    return float(np.mean(values))


def latents(args):
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    encoder = Encoder().to(device, memory_format=torch.channels_last).eval()
    encoder.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True)["model"])
    decoder = Decoder(args.source, args.decoder, device)
    metrics = SpectralMetrics().to(device)
    for sub in ("latents", "latents-encoder"):
        (args.dir / sub).mkdir(exist_ok=True)
    report_path = args.dir / "refine.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    for row in album_rows(args.manifest):
        clip = row["id"]
        if clip in report and (args.dir / "latents" / (clip + ".npy")).exists():
            continue
        audio = read_song(args.dir, clip).unsqueeze(0).to(device)
        frames = audio.shape[-1] // SAMPLES_PER_FRAME
        warm = encode_audio(encoder, audio)
        if warm.shape != (1, frames, CHANNELS) or not torch.isfinite(warm).all():
            raise ValueError(f"Invalid encoder latent for {clip}")
        np.save(args.dir / "latents-encoder" / (clip + ".npy"), warm[0].cpu().numpy().astype("<f4"))
        if audio.is_cuda:
            torch.cuda.reset_peak_memory_stats()
        started = time.time()
        refined = refine_song(decoder, metrics, audio, warm, args.steps, args.lr)
        seconds = time.time() - started
        np.save(args.dir / "latents" / (clip + ".npy"), refined[0].cpu().numpy().astype("<f4"))
        report[clip] = {"frames": frames, "refine_seconds": seconds, "seconds_per_audio_minute": seconds / (frames / 1500),
                        "encoder_mel_snr_db": song_snr(decoder, metrics, audio, warm),
                        "refined_mel_snr_db": song_snr(decoder, metrics, audio, refined),
                        "steps": args.steps, "lr": args.lr, "method": "chunk-grid",
                        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30 if audio.is_cuda else 0}
        write_json(report_path, report)
        print(clip, json.dumps(report[clip]), flush=True)


def manifest(args):
    out = []
    for row in album_rows(args.manifest):
        clip = row["id"]
        frames = np.load(args.dir / "tokens" / (clip + ".npy"), mmap_mode="r").shape[0]
        shape = np.load(args.dir / "latents" / (clip + ".npy"), mmap_mode="r").shape
        if shape != (frames, CHANNELS):
            raise ValueError(f"{clip}: latents {shape} for {frames} tokens")
        line = {k: v for k, v in row.items() if k != "audio"}
        line.update(audio=f"audio/{clip}.wav", tokens=f"tokens/{clip}.npy", latents=f"latents/{clip}.npy",
                    n_tokens=int(frames), seed=int(args.seed) + len(out))
        topk = [args.dir / "topk" / (clip + suffix) for suffix in (".ids.npy", ".probs.npy")]
        if all(path.exists() for path in topk):
            shapes = [np.load(path, mmap_mode="r").shape for path in topk]
            if shapes[0] != shapes[1] or len(shapes[0]) != 2 or shapes[0][0] != frames:
                raise ValueError(f"{clip}: top-k {shapes} for {frames} tokens")
            if not (np.load(topk[0])[:, 0] == np.load(args.dir / "tokens" / (clip + ".npy"))).all():
                raise ValueError(f"{clip}: top-k column 0 is not the hard tokens; rerun tokens")
            line.update(topk_ids=f"topk/{clip}.ids.npy", topk_probs=f"topk/{clip}.probs.npy")
        out.append(line)
    (args.dir / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    print(f"{len(out)} songs -> {args.dir / 'manifest.jsonl'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cmds = p.add_subparsers(dest="mode", required=True)
    s = cmds.add_parser("select")
    s.add_argument("--dataset", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--prefix", default="a")
    for name in ("stage", "tokens", "latents", "manifest"):
        c = cmds.add_parser(name)
        c.add_argument("--manifest", type=Path, required=True, help="album.jsonl from select")
        if name == "stage":
            c.add_argument("--out", type=Path, required=True)
            continue
        c.add_argument("--dir", type=Path, required=True, help="the folder stage wrote")
        if name == "tokens":
            c.add_argument("--head", type=Path, required=True)
            c.add_argument("--head-source", type=Path, default=Path(__file__).resolve().parents[3] / "tools/flash-head")
            c.add_argument("--shift", type=int, default=0)
            c.add_argument("--topk", type=int, default=8, help="top-k ids and probabilities per frame; 0 skips")
            c.add_argument("--device", default="cuda")
        elif name == "latents":
            c.add_argument("--weights", type=Path, required=True, help="encoder checkpoint (the warm start)")
            c.add_argument("--source", type=Path, required=True)
            c.add_argument("--decoder", type=Path, required=True)
            c.add_argument("--device", default="cuda")
            c.add_argument("--steps", type=int, default=STEPS)
            c.add_argument("--lr", type=float, default=0.02)
            # Window refinement is gone; older launchers still pass these.
            c.add_argument("--core", type=int, help=argparse.SUPPRESS)
            c.add_argument("--context", type=int, help=argparse.SUPPRESS)
        else:
            c.add_argument("--seed", type=int, default=1528)
    a = p.parse_args()
    {"select": select, "stage": stage, "tokens": tokens, "latents": latents, "manifest": manifest}[a.mode](a)


if __name__ == "__main__":
    main()
