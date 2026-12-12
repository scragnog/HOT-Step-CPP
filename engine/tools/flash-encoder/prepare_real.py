"""Select real training-dataset clips, stage MERT input and predict Flash tokens."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import wave

import numpy as np
import torch

from codec import RATE, SAMPLES_PER_FRAME
from data import read_real_audio, real_rows, write_json, write_wav


def select(args):
    """Take one distinct source per dataset and retain its existing conditioning."""
    if args.library_db:
        uri = args.library_db.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            rows = db.execute("SELECT dataset_json_path, source_dir FROM training_datasets")
            datasets = {Path(path) if path else Path(source) / "dataset.json" for path, source in rows}
    else:
        datasets = set(args.datasets.rglob("dataset.json"))

    def key(path):
        return hashlib.sha256(path.as_posix().encode("utf-8")).digest()

    excluded = real_rows(args.exclude) if args.exclude else []
    sources = {r["audio"] for r in excluded}
    excluded_datasets = {Path(r["dataset"]) for r in excluded if "dataset" in r}
    selected = []
    for dataset in sorted(datasets - excluded_datasets, key=key):
        if not dataset.is_file():
            continue
        meta = json.loads(dataset.read_text(encoding="utf-8-sig"))
        rows = meta.get("samples") or []
        for row in rows:
            if row.get("excluded") or not row.get("caption") or not row.get("audio_path"):
                continue
            path = (dataset.parent / row["audio_path"]).resolve()
            duration = float(row.get("duration") or 0)
            seconds = args.frames / 25
            if not path.is_file() or duration < seconds + 6 or path in sources:
                continue
            # Avoid lead-in and fade-out, keeping all metadata local.
            start = round((duration - seconds) * 0.4, 3)
            selected.append({"id": f"clip{len(selected) + 1:02d}", "audio": str(path),
                             "start": start, "dataset": str(dataset), "caption": row["caption"], "lyrics": row.get("lyrics") or "",
                             "plan_language": row.get("language") or "", "plan_duration": duration,
                             "plan_bpm": str(row.get("bpm") or ""), "plan_key": row.get("keyscale") or "",
                             "plan_timesig": str(row.get("timesignature") or "")})
            sources.add(path)
            break
        if len(selected) == args.count:
            break
    if len(selected) != args.count:
        raise ValueError(f"Only {len(selected)} eligible real clips for {args.count} requested")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in selected), encoding="utf-8")
    print(f"Selected {len(selected)} clips from distinct datasets")


def stage(args):
    folder = args.out.resolve()
    sources = []
    for row in real_rows(args.manifest):
        clip = row["id"]
        path = folder / "audio" / (clip + ".wav")
        path.parent.mkdir(parents=True, exist_ok=True)
        audio = read_real_audio(row["audio"], row["start"], args.frames)
        write_wav(path, audio)
        sources.append({"name": clip, "source": str(path), "latents": f"latents/{clip}.npy",
                        "frames": args.frames, "clips": 0, "loudness_gain_db": 0})
    write_json(folder / "yue2_preprocess.json", {
        "format": "yue2-preprocess-v1", "sample_rate": RATE, "downsampling_ratio": SAMPLES_PER_FRAME,
        "latent_dim": 128, "clip_frames": 1, "sources": sources, "clips": [],
    })


def tokens(args):
    # Reuse the HOTSTEP-1512 head implementation and overlap policy.
    sys.path.insert(0, str(args.head_source))
    from train_head import Tok, predict

    device = torch.device(args.device)
    model = Tok().to(device).eval()
    model.load_state_dict(torch.load(args.head, map_location=device, weights_only=True)["model"])
    output = args.staged / "tokens"
    output.mkdir(exist_ok=True)
    for row in real_rows(args.manifest):
        clip = row["id"]
        feature_path = args.staged / "codes" / (clip + ".npy.mert.f16")
        features = np.fromfile(feature_path, dtype="<f2").reshape(-1, 1024)
        with wave.open(str(args.staged / "audio" / (clip + ".wav")), "rb") as audio:
            frames = audio.getnframes() // SAMPLES_PER_FRAME
        if not len(features) or abs(len(features) - frames) > 1:
            raise ValueError(f"{clip}: {len(features)} MERT rows for {frames} latent frames")
        predicted, _ = predict(model, features, device)
        # Trainer shift is token index minus feature index. Repeat the closest
        # available token for edge positions without a matching feature row.
        indices = (np.arange(frames) - args.shift).clip(0, len(predicted) - 1)
        np.save(output / (clip + ".npy"), predicted[indices].astype("<i4"))
    print(f"Wrote Flash tokens to {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="mode", required=True)
    select_p = cmds.add_parser("select")
    source = select_p.add_mutually_exclusive_group(required=True)
    source.add_argument('--datasets', type=Path)
    source.add_argument('--library-db', type=Path)
    select_p.add_argument('--exclude', type=Path)
    select_p.add_argument("--out", type=Path, required=True)
    select_p.add_argument("--frames", type=int, default=256)
    select_p.add_argument("--count", type=int, default=20)
    stage_p = cmds.add_parser("stage")
    stage_p.add_argument("--manifest", type=Path, required=True)
    stage_p.add_argument("--out", type=Path, required=True)
    stage_p.add_argument("--frames", type=int, default=256)
    token_p = cmds.add_parser("tokens")
    token_p.add_argument("--manifest", type=Path, required=True)
    token_p.add_argument("--staged", type=Path, required=True)
    token_p.add_argument("--head", type=Path, required=True)
    token_p.add_argument("--head-source", type=Path,
                         default=Path(__file__).resolve().parents[3] / "tools/flash-head")
    token_p.add_argument("--shift", type=int, required=True)
    token_p.add_argument("--device", default="cuda")
    a = p.parse_args()
    {"select": select, "stage": stage, "tokens": tokens}[a.mode](a)


if __name__ == "__main__":
    main()
