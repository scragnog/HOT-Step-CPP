"""Train E0 on corpus pairs or fine-tune E1 with frozen-decoder STFT loss."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from codec import CHANNELS, Decoder, Encoder, SpectralMetrics
from data import corpus_rows, holdout_ids, read_corpus_audio, read_real_audio, real_rows


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    model = Encoder().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    heldout = holdout_ids(args.corpus, args.holdout)
    excluded = set(heldout)
    corpus = corpus_rows(args.corpus)
    if args.require_songs and len(corpus) < args.require_songs:
        raise ValueError(f'Corpus has {len(corpus)} songs, need {args.require_songs}')
    rows = [row for row in corpus
            if row["id"] not in excluded and row["n_tokens"] >= args.frames]
    if not rows:
        raise ValueError("No complete corpus songs long enough for the training window")
    stage = "E1" if args.real_train else "E0"
    recipe = {"stage": stage, "song_ids": [row["id"] for row in rows], "heldout": heldout,
              "frames": args.frames, "batch": args.batch, "seed": args.seed, "lr": args.lr}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.real_train:
        recipe["real_manifest_sha256"] = hashlib.sha256(args.real_train.read_bytes()).hexdigest()
        recipe['real_weight'] = args.real_weight
    offset = 0
    if args.resume:
        state = torch.load(args.out, map_location=device, weights_only=True)
        previous = state['recipe']
        indexed = {row['id']: row for row in rows}
        if all(clip in indexed for clip in previous['song_ids']):
            rows = [indexed[clip] for clip in previous['song_ids']]
            recipe['song_ids'] = previous['song_ids']
        if previous != recipe:
            raise ValueError("Resume requires the same input manifest and training recipe")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        offset = state["step"]
    elif args.out.exists():
        raise FileExistsError(f"{args.out} exists. Use --resume or a new output file.")
    elif args.init:
        state = torch.load(args.init, map_location=device, weights_only=True)
        if state["recipe"]["heldout"] != heldout:
            raise ValueError("E1 must preserve E0's held-out songs")
        model.load_state_dict(state["model"])

    if args.real_train:
        tr = real_rows(args.real_train)
        va = real_rows(args.real_eval)
        if not tr or {r["audio"] for r in tr} & {r["audio"] for r in va}:
            raise ValueError("E1 requires real training sources disjoint from all L2/L3 sources")
        metrics = SpectralMetrics().to(device)
        decoder = Decoder(args.source, args.decoder, device)

    def save(step):
        temp = args.out.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "step": step, "recipe": recipe}, temp)
        temp.replace(args.out)

    batches = (len(rows) + args.batch - 1) // args.batch
    stop = args.epochs * batches
    if args.steps:
        stop = min(stop, args.steps)
    start = time.monotonic()
    print(json.dumps({"stage": stage, "songs": len(rows), "heldout": len(heldout),
                      "from_step": offset, "to_step": stop}), flush=True)
    shuffled = []
    for step in range(offset, stop):
        epoch, batch = divmod(step, batches)
        if step == offset or batch == 0:
            shuffled = rows.copy()
            random.Random(args.seed + epoch).shuffle(shuffled)
        rng = random.Random(args.seed + step)
        audios, latents = [], []
        for row in shuffled[batch * args.batch:(batch + 1) * args.batch]:
            start_frame = rng.randrange(row["n_tokens"] - args.frames + 1)
            audio = read_corpus_audio(args.corpus / row["audio"], start_frame, args.frames)
            latent = np.load(args.corpus / row["latents"], mmap_mode="r", allow_pickle=False)
            if latent.shape != (row["n_tokens"], CHANNELS):
                raise ValueError(f"Wrong latent shape for {row['id']}: {latent.shape}")
            audios.append(audio)
            latents.append(latent[start_frame:start_frame + args.frames])
        audio = torch.stack(audios).to(device)
        target = torch.from_numpy(np.stack(latents)).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prediction = model(audio)
        loss = F.mse_loss(prediction.float(), target)
        loss.backward()
        if args.real_train:
            row = tr[rng.randrange(len(tr))]
            real = read_real_audio(row["audio"], row["start"], args.frames).unsqueeze(0).to(device)
            spec = metrics.spectra(real)
            real_loss = metrics.loss(decoder(model(real)), spec, metrics.mel(spec))
            (args.real_weight * real_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step == offset or (step + 1) % 50 == 0 or step + 1 == stop:
            stats = {"step": step + 1, "mse": loss.item(), "elapsed_s": round(time.monotonic() - start, 2)}
            if args.real_train:
                stats["real_spectral_loss"] = real_loss.item()
            print(json.dumps(stats), flush=True)
        if (step + 1) % args.checkpoint_every == 0 or step + 1 == stop:
            save(step + 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps", type=int)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument('--require-songs', type=int)
    p.add_argument("--holdout", type=int, default=200)
    p.add_argument("--seed", type=int, default=1525)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init", type=Path, help="E0 checkpoint for E1")
    p.add_argument("--real-train", type=Path, help="E1 real-audio JSONL with id, audio and start")
    p.add_argument("--real-eval", type=Path)
    p.add_argument("--real-weight", type=float, default=0.1)
    p.add_argument("--source", type=Path, help="Upstream Flash checkout for E1")
    p.add_argument("--decoder", type=Path, help="Upstream decoder assets for E1")
    args = p.parse_args()
    if min(args.frames, args.batch, args.epochs, args.checkpoint_every, args.threads) < 1:
        p.error("frame, batch, epoch, checkpoint and thread counts must be positive")
    if args.steps is not None and args.steps < 1:
        p.error("--steps must be positive")
    if args.real_train and not (args.real_eval and args.source and args.decoder and (args.init or args.resume)):
        p.error("E1 requires --real-eval, --source, --decoder and --init or --resume")
    if args.init and (args.resume or not args.real_train):
        p.error("--init starts E1 from an E0 checkpoint")
    train(args)


if __name__ == "__main__":
    main()
