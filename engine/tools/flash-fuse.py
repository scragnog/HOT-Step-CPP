"""Data for flash-fuse (token fusion) and the album flow-loss check.

  topk  songs -> <out>/manifest.jsonl, tokens/<id>.npy, topk/<id>.{ids,probs}.npy: the token head's
        top --k per frame (prepare_album.predict_topk). With --truth the tokens are the true ones (corpus
        songs), else the head's top pick. --holdout FIRST:COUNT keeps that slice of the corpus hold-out
        (id % 20 == 19, sorted by id).
  flow  the frozen DiT's flow loss on an album's refined latents, head tokens against fused tokens, on
        paired 768-frame windows at 25/50/75% of each song (as tokenizer_compare.py), through
        flash-dit-base-loss.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "flash-encoder"))
sys.path.insert(0, str(TOOLS.parents[1] / "tools" / "flash-head"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def topk(args):
    from prepare_album import predict_topk
    from train_head import MAXLEN, Tok, rows as stack_rows

    state = torch.load(args.head, map_location=args.device, weights_only=True)
    blocks = state.get("blocks") or [20]
    model = Tok(n_in=len(blocks), mix=state.get("mix") or "softmax").to(args.device).eval()
    model.load_state_dict(state["model"])
    rows = read_rows(args.rows)
    if args.holdout:
        first, count = map(int, args.holdout.split(":"))
        rows = sorted((r for r in rows if int(r["id"].lstrip("fca")) % 20 == 19), key=lambda r: r["id"])[first:first + count]
    for sub in ("tokens", "topk"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        sid = row["id"]
        feat = [np.fromfile(args.codes / (sid + (".npy.mert.f16" if b == 20 else f".npy.mert.b{b:02d}.f16")),
                            dtype="<f2").reshape(-1, 1024) for b in blocks]
        n = min(len(f) for f in feat)
        if args.truth:
            truth = np.load(args.truth / (sid + ".npy"))
            n = min(n, len(truth))
        ids, probs = predict_topk(model, [f[:n] for f in feat], torch.device(args.device), args.k, MAXLEN, stack_rows)
        np.save(args.out / "tokens" / (sid + ".npy"), (truth[:n] if args.truth else ids[:, 0]).astype("<i4"))
        np.save(args.out / "topk" / (sid + ".ids.npy"), ids.astype("<i4"))
        np.save(args.out / "topk" / (sid + ".probs.npy"), probs.astype("<f4"))
        line = {k: v for k, v in row.items() if k not in ("audio", "latents")}
        line.update(tokens=f"tokens/{sid}.npy", topk_ids=f"topk/{sid}.ids.npy", topk_probs=f"topk/{sid}.probs.npy",
                    n_tokens=int(n))
        lines.append(json.dumps(line, ensure_ascii=False) + "\n")
        hit = f", head top-1 {np.mean(ids[:, 0] == truth[:n]):.4f}" if args.truth else ""
        print(sid, n, "frames", f"top-{args.k} mass {probs.sum(1).mean():.3f}{hit}", flush=True)
    (args.out / "manifest.jsonl").write_text("".join(lines), encoding="utf-8")


def flow(args):
    rows = read_rows(args.album / "album.jsonl")
    arms = {name: path for name, path in zip(("head", "fused"), (args.head_tokens, args.fused_tokens))}
    work = args.out
    work.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in rows:
        sid = row["id"]
        refined = np.load(args.album / "latents" / f"{sid}.npy")
        toks = {arm: np.load(path / f"{sid}.npy") for arm, path in arms.items()}
        n = min(len(refined), *(len(t) for t in toks.values()))
        for index, frac in enumerate((0.25, 0.5, 0.75)):
            lo = max(0, min(int(n * frac) - 384, n - 768))
            hi = min(n, lo + 768)
            ref = work / f"{sid}-{index}.ref"
            refined[lo:hi].astype("<f4").tofile(ref)
            for arm, t in toks.items():
                tok = work / f"{sid}-{index}-{arm}.tok"
                t[lo:hi].astype("<i4").tofile(tok)
                jobs.append({**row, "frames": hi - lo, "tokens": str(tok), "encoded": str(ref), "reference": str(ref),
                             "seed": 1564 + index, "_song": sid, "_arm": arm})
    (work / "jobs.jsonl").write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs), encoding="utf-8")
    subprocess.run([str(args.loss_bin), str(args.lm_gguf), str(args.dit_gguf), str(work / "jobs.jsonl"),
                    str(work / "loss.jsonl")], check=True, timeout=3600)
    losses = read_rows(work / "loss.jsonl")
    if [r["index"] for r in losses] != list(range(len(jobs))):
        raise ValueError("Flow loss output does not match the job order")
    per = {}
    for job, loss in zip(jobs, losses):
        per.setdefault(job["_song"], {}).setdefault(job["_arm"], []).append(loss["reference"])
    songs = {sid: {arm: float(np.mean(v)) for arm, v in d.items()} for sid, d in per.items()}
    diff = np.array([s["fused"] - s["head"] for s in songs.values()])
    summary = {"windows_per_arm": len(jobs) // 2, "songs": songs,
               "head": float(np.mean([l["reference"] for j, l in zip(jobs, losses) if j["_arm"] == "head"])),
               "fused": float(np.mean([l["reference"] for j, l in zip(jobs, losses) if j["_arm"] == "fused"])),
               "fused_lower_songs": int((diff < 0).sum()), "mean_song_diff": float(diff.mean())}
    (work / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "songs"}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cmds = p.add_subparsers(dest="mode", required=True)
    t = cmds.add_parser("topk")
    t.add_argument("--rows", type=Path, required=True, help="corpus manifest.jsonl or album.jsonl")
    t.add_argument("--codes", type=Path, required=True, help="folder with <id>.npy.mert[.bNN].f16")
    t.add_argument("--head", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--truth", type=Path, help="folder of true tokens/<id>.npy (corpus)")
    t.add_argument("--holdout", help="FIRST:COUNT of the corpus hold-out")
    t.add_argument("--k", type=int, default=16)
    t.add_argument("--device", default="cuda")
    f = cmds.add_parser("flow")
    for name in ("album", "head-tokens", "fused-tokens", "out", "loss-bin", "lm-gguf", "dit-gguf"):
        f.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    {"topk": topk, "flow": flow}[a.mode](a)


if __name__ == "__main__":
    main()
