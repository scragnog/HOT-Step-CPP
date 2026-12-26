"""Data for `ace-train flash-rerank` (token fusion).

  topk  songs -> <out>/manifest.jsonl, tokens/<id>.npy, topk/<id>.{ids,probs}.npy: the token head's
        top --k per frame (prepare_album.predict_topk). With --truth the tokens are the true ones (corpus
        songs), else the head's top pick. --holdout FIRST:COUNT keeps that slice of the corpus hold-out
        (id % 20 == 19, sorted by id).
"""
import argparse
import json
from pathlib import Path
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
    a = p.parse_args()
    topk(a)


if __name__ == "__main__":
    main()
