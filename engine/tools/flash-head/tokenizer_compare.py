"""Compare audio tokenizer predictions on a shared holdout and paired DiT windows."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch


ARMS = ("head", "audio", "text")


def manifest(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def codes_at(codes, sid, blocks):
    return [
        np.memmap(
            codes / (f"{sid}.npy.mert.f16" if block == 20 else f"{sid}.npy.mert.b{block:02d}.f16"),
            dtype="<f2",
            mode="r",
        ).reshape(-1, 1024)
        for block in blocks
    ]


def predict(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/flash-head"))
    from train_head import Tok, predict as predict_head

    sys.path.insert(0, str(args.community))
    import flash_tokenize

    state = torch.load(args.head, map_location="cpu", weights_only=True)
    blocks = state["blocks"]
    head = Tok(n_in=len(blocks), mix=state["mix"]).cuda().eval()
    head.load_state_dict(state["model"])
    holdout = set(args.clean)
    rows = manifest(args.corpus / "manifest.jsonl")
    source = {row["id"]: row for row in rows if row["id"] in holdout}
    if holdout != source.keys():
        raise ValueError("Corpus manifest is missing a selected holdout song")
    datasets = {
        "corpus": (list(source.values()), args.corpus, args.mert),
        "album": (manifest(args.album / "album.jsonl"), args.album, args.album_codes),
    }
    for name, (rows, audio_root, feature_root) in datasets.items():
        for row in rows:
            sid = row["id"]
            stem = args.out / f"{name}-{sid}"
            meta = stem.with_suffix(".json")
            if meta.exists():
                continue
            audio = audio_root / "audio" / f"{sid}.wav"
            timings = {}
            arrays = {}
            start = time.perf_counter()
            feat = codes_at(feature_root, sid, blocks)
            n = min(map(len, feat))
            arrays["head"], _ = predict_head(head, [f[:n] for f in feat], "cuda")
            timings["head"] = time.perf_counter() - start

            start = time.perf_counter()
            latent = flash_tokenize.encode(str(audio), str(args.encoder), "cuda")
            enc_s = time.perf_counter() - start
            caption = row.get("plan_caption") or row["caption"]
            lyrics = row.get("lyrics", "").strip() or "[Instrumental]"
            for arm in ("audio", "text"):
                start = time.perf_counter()
                arrays[arm] = flash_tokenize.tokenize(
                    latent, str(args.lm), str(args.community / "flash-audiotok-lm-lora.safetensors"),
                    str(args.community / "flash-audiotok-lm-projector.safetensors"),
                    caption if arm == "text" else "", lyrics if arm == "text" else "",
                )
                timings[arm] = enc_s + time.perf_counter() - start
            for arm, values in arrays.items():
                if values.ndim != 1 or not len(values) or np.any((values < 0) | (values >= 32768)):
                    raise ValueError(f"{name} {sid} {arm}: invalid music codes")
            np.savez(stem.with_suffix(".npz"), **arrays)
            meta.write_text(json.dumps(timings), encoding="utf-8")
            print(name, sid, {arm: (len(arrays[arm]), round(timings[arm], 2)) for arm in ARMS}, flush=True)


def score(args):
    corpus_rows = []
    counts = dict.fromkeys(ARMS, 0)
    frames = 0
    for sid in args.clean:
        stem = args.out / f"corpus-{sid}"
        truth = np.load(args.corpus / "tokens" / f"{sid}.npy")
        with np.load(stem.with_suffix(".npz")) as pred:
            n = min(len(truth), *(len(pred[arm]) for arm in ARMS))
            row_counts = {arm: int(np.count_nonzero(pred[arm][:n] == truth[:n])) for arm in ARMS}
        frames += n
        for arm in ARMS:
            counts[arm] += row_counts[arm]
        corpus_rows.append(stem.with_suffix(".json"))

    album_rows = []
    jobs = []
    for row in manifest(args.album / "album.jsonl"):
        sid = row["id"]
        stem = args.out / f"album-{sid}"
        refined = np.load(args.album / "latents" / f"{sid}.npy")
        with np.load(stem.with_suffix(".npz")) as pred:
            n = min(len(refined), *(len(pred[arm]) for arm in ARMS))
            for index, frac in enumerate((0.25, 0.5, 0.75)):
                lo = max(0, min(int(n * frac) - 384, n - 768))
                hi = min(n, lo + 768)
                ref_file = args.out / f"{sid}-{index}.ref"
                refined[lo:hi].astype("<f4").tofile(ref_file)
                for arm in ARMS:
                    tok_file = args.out / f"{sid}-{index}-{arm}.tok"
                    pred[arm][lo:hi].astype("<i4").tofile(tok_file)
                    jobs.append({**row, "frames": hi - lo, "tokens": str(tok_file),
                                 "encoded": str(ref_file), "reference": str(ref_file), "seed": 1566 + index})
        album_rows.append(stem.with_suffix(".json"))

    job_file = args.out / "jobs.jsonl"
    job_file.write_text("".join(json.dumps(job) + "\n" for job in jobs), encoding="utf-8")
    loss_file = args.out / "loss.jsonl"
    subprocess.run([str(args.loss_bin), str(args.lm_gguf), str(args.dit_gguf), str(job_file), str(loss_file)],
                   check=True, timeout=1800)
    losses = manifest(loss_file)
    if [row["index"] for row in losses] != list(range(len(jobs))):
        raise ValueError("Flow loss output does not match the job order")
    summary = {
        "holdout_songs": len(corpus_rows),
        "shared_frames": frames,
        "album_songs": len(album_rows),
        "windows_per_arm": len(jobs) // len(ARMS),
        "arms": {
            arm: {
                "top1": counts[arm] / frames,
                "flow_loss": float(np.mean([row["reference"] for row in losses[index::len(ARMS)]])),
                "corpus_seconds": mean_time(corpus_rows, arm),
                "album_seconds": mean_time(album_rows, arm),
            }
            for index, arm in enumerate(ARMS)
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def mean_time(files, arm):
    return float(np.mean([json.loads(file.read_text(encoding="utf-8"))[arm] for file in files]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("predict", "score"))
    for name in ("corpus", "album", "out", "head", "mert", "album-codes", "community", "encoder", "lm",
                 "loss-bin", "lm-gguf", "dit-gguf"):
        parser.add_argument(f"--{name}", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--clean", nargs="+", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (predict if args.mode == "predict" else score)(args)


if __name__ == "__main__":
    main()
