"""Which audio-to-token model comes closest to Flash's own tokens? (HOTSTEP-1541)

Scores token predictors against the Flash LM's tokens on the fixed corpus hold-out (id % 20 == 19) and writes
the whole-song predictions so a sheet arm can reuse them. Nothing from the community models is stored here:
the WannabeTokenizer package and the checkpoint are paths given on the command line.

  hold folder (stage it from the corpus): audio/<id>.wav, tokens/<id>.npy (Flash's own),
      _mert/codes/<id>.npy.mert.f16 (MERT features for our head), _mert/codes/<id>.npy.i32 (yue2-tokenize codes)
  python tokenizer-bakeoff.py --hold H --out O --head head.pt [--hoppou ckpt.safetensors --wannabe PKG_PARENT]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def stats(pred, truth):
    """Per-song distinct share and neighbour-repeat share of a token stream."""
    return len(set(pred.tolist())) / len(pred), float((pred[1:] == pred[:-1]).mean())


def score(name, preds, truths, top5=None):
    c1 = c5 = n = 0
    for sid, p in preds.items():
        t = truths[sid][: len(p)]
        p = p[: len(t)]
        c1 += int((p == t).sum())
        n += len(t)
        if top5 is not None:
            c5 += int((top5[sid][: len(t)] == t[:, None]).any(1).sum())
    d, r = zip(*(stats(p, truths[s]) for s, p in preds.items()))
    return {"name": name, "songs": len(preds), "frames": n, "top1": c1 / n, "top5": c5 / n if top5 is not None else None,
            "distinct": float(np.mean(d)), "repeat": float(np.mean(r))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hold", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--head-source", type=Path, default=HERE.parents[2] / "tools/flash-head")
    ap.add_argument("--hoppou", type=Path, help="flash-audiotok-v1.safetensors")
    ap.add_argument("--wannabe", type=Path, help="folder that contains the wannabe_tokenizer package")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.name[:-len(".npy")] for p in (a.hold / "tokens").glob("*.npy"))
    truths = {i: np.load(a.hold / "tokens" / f"{i}.npy").astype(np.int64) for i in ids}
    rows = [{**score("flash (the LM's own)", truths, truths), "top1": 1.0, "top5": None}]

    # our head
    sys.path.insert(0, str(a.head_source))
    from train_head import Tok, predict
    model = Tok().cuda().eval()
    model.load_state_dict(torch.load(a.head, map_location="cuda", weights_only=True)["model"])
    p1, p5 = {}, {}
    for i in ids:
        feat = np.fromfile(a.hold / "_mert/codes" / f"{i}.npy.mert.f16", dtype="<f2").reshape(-1, 1024)
        n = min(len(feat), len(truths[i]))
        p1[i], p5[i] = predict(model, feat[:n], "cuda")
    rows.append(score("our head (MERT, trained on the corpus)", p1, truths, p5))
    del model

    # YuE2 tokenizer zero-shot: its codes as they are, at a few frame offsets
    z = {i: np.fromfile(a.hold / "_mert/codes" / f"{i}.npy.i32", dtype="<i4").astype(np.int64) for i in ids}
    for shift in (-2, -1, 0, 1, 2):
        # shift s: Flash frame t is compared with YuE2 code t - s
        sp = {i: (np.concatenate([np.full(max(shift, 0), -1), z[i]])[: len(z[i])] if shift >= 0 else z[i][-shift:]) for i in ids}
        rows.append(score(f"YuE2 tokenizer zero-shot, shift {shift:+d}", sp, truths))

    # the community Flash tokenizer
    if a.hoppou:
        sys.path.insert(0, str(a.wannabe))
        import torch.nn.functional as F
        from wannabe_tokenizer import quantizer as q
        from wannabe_tokenizer.audio import load_audio

        class Top5(q.WannabeTokenizer):
            """The package's windowing, keeping the five best codes of every frame."""
            def _predict(self, features, batch_windows):
                x = features.astype(np.float32)
                if self.instnorm:
                    x = (x - x.mean(0)) / (x.std(0) + 1e-5)
                x = torch.from_numpy(x)
                total = len(x)
                starts = list(range(0, max(1, total - q.HEAD_WINDOW + 1), q.HEAD_WINDOW // 2))
                if starts[-1] + q.HEAD_WINDOW < total:
                    starts.append(max(0, total - q.HEAD_WINDOW))
                out = torch.zeros(total, 5, dtype=torch.long)
                for first in range(0, len(starts), batch_windows):
                    group = starts[first:first + batch_windows]
                    windows = torch.stack([F.pad(x[s:s + q.HEAD_WINDOW], (0, 0, 0, q.HEAD_WINDOW - min(q.HEAD_WINDOW, total - s)))
                                           for s in group]).to(self.device)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        logits = self.head(windows).float()
                    for s, lg in zip(group, logits):
                        count = min(q.HEAD_WINDOW, total - s)
                        lo = s + (0 if s == 0 else q.HEAD_WINDOW // 4)
                        hi = s + count - (0 if s + count >= total else q.HEAD_WINDOW // 4)
                        out[lo:hi] = lg[:count].topk(5, -1).indices[lo - s:hi - s].cpu()
                return np.stack([q.to_token_clock(out[:, k].numpy(), self.offset) for k in range(5)], 1)

        tok = Top5(a.hoppou, device="cuda")
        (a.out / "hoppou").mkdir(exist_ok=True)
        h1, h5 = {}, {}
        for i in ids:
            wave = load_audio(a.hold / "audio" / f"{i}.wav")
            t5 = tok.tokenize(wave)  # [T, 5] via the overridden _predict
            h5[i], h1[i] = t5, t5[:, 0].astype(np.int64)
            np.save(a.out / "hoppou" / f"{i}.npy", t5[:, 0].astype("<i4"))
        rows.append(score("HoppouAI Flash tokenizer", h1, truths, h5))
    (a.out / "bakeoff.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        t5 = "   n/a" if r["top5"] is None else f"{r['top5']:6.1%}"
        print(f"{r['name']:46s} songs {r['songs']:3d} top1 {r['top1']:6.1%} top5 {t5} distinct {r['distinct']:.3f} repeat {r['repeat']:.3f}")


if __name__ == "__main__":
    main()
