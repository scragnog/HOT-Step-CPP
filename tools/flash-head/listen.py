"""Render a blind listening pack for held-out Flash corpus songs.

Single-head mode writes the original A/B pack. Supply --new-head, --hoppou,
--wannabe and explicit --ids for a three-way comparison with a reference clip.
Run the ear-test scoresheet generator on the resulting study.json.
"""
import argparse
import json
import os
from pathlib import Path
import random
import runpy
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave

import numpy as np
import torch

from train_head import Tok, predict, is_heldout

ROOT = Path(__file__).resolve().parents[2]


def feature_path(args, sid):
    return Path(args.corpus) / "_mert/codes" / f"{sid}.npy.mert.f16"


def load_head(path):
    model = Tok().cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return model


def roundtrip(args, sid, tokens, wav):
    gguf = Path(args.gguf)
    subprocess.run([
        args.exe, "--lm", str(gguf / "lm.gguf"), "--dit", str(gguf / "dit.gguf"),
        "--decoder", str(gguf / "decoder.gguf"), "--corpus", args.corpus,
        "--id", sid, "--tokens", str(tokens), "--wav", str(wav),
    ], check=True, timeout=180)


def crop(src, dst, frames):
    with wave.open(str(src), "rb") as wav:
        count = frames * wav.getframerate() // 25
        if wav.getsampwidth() != 2 or wav.getnframes() < count:
            raise ValueError(f"expected at least {count} frames of 16-bit PCM in {src}")
        params, audio = wav.getparams(), wav.readframes(count)
    with wave.open(str(dst), "wb") as wav:
        wav.setparams(params)
        wav.writeframes(audio)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def compare(args):
    import sys
    sys.path.insert(0, args.wannabe)
    from wannabe_tokenizer import WannabeTokenizer
    from wannabe_tokenizer.audio import load_audio

    corpus = Path(args.corpus)
    rows = {row["id"]: row for row in map(json.loads, (corpus / "manifest.jsonl").read_text(encoding="utf-8").splitlines())}
    ids = args.ids
    if len(set(ids)) != len(ids) or any(sid not in rows or not is_heldout(sid) for sid in ids):
        raise ValueError("--ids must contain distinct held-out songs in the corpus manifest")

    out = Path(args.out)
    keydir = out.with_name(out.name + "-key")
    if out.exists() or keydir.exists():
        raise FileExistsError(f"choose a new output folder: {out}")
    match_loudness = runpy.run_path(str(ROOT / "engine/tools/flash-encoder/dit-ladder.py"))["match_loudness"]
    old_model, new_model = load_head(args.head), load_head(args.new_head)
    community = WannabeTokenizer(args.hoppou, device="cuda")
    rng = random.Random(1552)
    tracks, key = [], {}
    clips = out / "clips"
    clips.mkdir(parents=True)
    keydir.mkdir()
    with TemporaryDirectory(dir=keydir) as scratch:
        for sid in ids:
            original = corpus / "audio" / f"{sid}.wav"
            feat = np.fromfile(feature_path(args, sid), "<f2").reshape(-1, 1024)
            truth = np.load(corpus / "tokens" / f"{sid}.npy")
            feat = feat[:len(truth)]
            streams = {
                "old head": predict(old_model, feat, "cuda")[0],
                "new head": predict(new_model, feat, "cuda")[0],
                "HoppouAI": np.asarray(community.tokenize(load_audio(original))),
            }
            frames = 30 * 25
            for arm, tokens in streams.items():
                if tokens.ndim != 1 or len(tokens) < frames or np.any((tokens[:frames] < 0) | (tokens[:frames] >= 32768)):
                    raise ValueError(f"{sid}: invalid or short token stream for {arm}")
            arms = list(streams)
            rng.shuffle(arms)
            paths = []
            for order, arm in enumerate(["reference", *arms]):
                label = "Reference" if order == 0 else f"Clip {chr(64 + order)}"
                clip = f"{sid}-{order}"
                dst = clips / f"{clip}.wav"
                if order == 0:
                    crop(original, dst, frames)
                else:
                    token_file = Path(scratch) / "tokens.i32"
                    streams[arm][:frames].astype("<i4").tofile(token_file)
                    roundtrip(args, sid, token_file, dst)
                    with wave.open(str(dst), "rb") as wav:
                        if wav.getsampwidth() != 2 or wav.getnframes() * 25 != frames * wav.getframerate():
                            raise ValueError(f"{sid}: unexpected render format or length in {dst}")
                paths.append(dst)
                tracks.append({
                    "id": clip, "round": 1, "group": sid, "order": order, "label": label,
                    "reference": order == 0, "x": order, "file": f"clips/{dst.name}",
                })
                key[clip] = {"song": sid, "arm": arm, "seed": rows[sid]["seed"]}
            for path, gain in match_loudness(paths).items():
                key[Path(path).stem].update(gain)

    write_json(keydir / "key.json", key)
    write_json(out / "study.json", {
        "id": out.name,
        "title": "Flash token heads",
        "intro": "Play the reference, then score how closely each anonymous 30-second clip follows it. "
                 "Score from 1 (very different) to 5 (very close). Levels are matched within each song.",
        "criteria": [{"key": "close", "name": "Closeness", "desc": "How closely the clip follows the reference", "series": "close"}],
        "series": {"close": {"name": "Closeness", "color": "var(--accent)"}},
        "roundNames": {"1": "Blind"}, "axis": {"1": "Clip"}, "pickLabel": "Closest to the reference",
        "tracks": tracks,
    })
    write_json(out / "scores.json", {"scores": {}, "picks": {}})


def legacy(a):
    os.makedirs(a.out, exist_ok=True)
    model = load_head(a.head)
    ids = [json.loads(l)["id"] for l in open(os.path.join(a.corpus, "manifest.jsonl"), encoding="utf8") if l.strip()]
    ids = [i for i in ids if is_heldout(i)][: a.n]
    rng = random.Random(7)
    key = ["# Key (do not open before listening)", ""]
    sheet = ["# Flash token head: blind A/B", "", "For each song, which of A / B sounds closer to a finished track, and how close are they? Original and head-predicted tokens are shuffled.", ""]
    for k, sid in enumerate(ids, 1):
        feat = np.fromfile(feature_path(a, sid), "<f2").reshape(-1, 1024)
        tok = np.load(os.path.join(a.corpus, "tokens", sid + ".npy"))
        n = min(len(feat), len(tok))
        p1, _ = predict(model, feat[:n], "cuda")
        acc = float((p1 == tok[:n]).mean())
        i32 = os.path.join(a.out, f"_{sid}.i32")
        p1.astype("<i4").tofile(i32)
        pred_wav = os.path.join(a.out, f"_{sid}_pred.wav")
        roundtrip(a, sid, i32, pred_wav)
        orig = os.path.join(a.corpus, "audio", sid + ".wav")
        pair = [("original", orig), ("predicted", pred_wav)]
        rng.shuffle(pair)
        for tag, (kind, src) in zip("AB", pair):
            shutil.copy(src, os.path.join(a.out, f"song{k}_{tag}.wav"))
            key.append(f"song{k} {tag}: {kind}  ({sid}, held-out token top-1 {acc:.4f})")
        sheet.append(f"- song{k}: A vs B")
        os.remove(i32); os.remove(pred_wav)
    open(os.path.join(a.out, "SHEET.md"), "w").write("\n".join(sheet) + "\n")
    open(os.path.join(a.out, "KEY.md"), "w").write("\n".join(key) + "\n")
    print("pack ->", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--gguf", default=r"D:\Ace-Step-Latest\hotstep-1500-flash\gguf")
    ap.add_argument("--exe", default=str(ROOT / "engine/build/Release/flash-roundtrip.exe"))
    ap.add_argument("--new-head")
    ap.add_argument("--hoppou")
    ap.add_argument("--wannabe")
    ap.add_argument("--ids", nargs="+")
    args = ap.parse_args()
    comparison = (args.new_head, args.hoppou, args.wannabe, args.ids)
    if all(comparison):
        compare(args)
    elif any(comparison):
        ap.error("comparison requires --new-head, --hoppou, --wannabe and --ids")
    else:
        legacy(args)


if __name__ == "__main__":
    main()
