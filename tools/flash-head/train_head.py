"""Flash token head on MERT features (HOTSTEP-1512).

Same module as the YuE2 tokenizer head (ar_prep.py Tok): Linear(1024,512) + learned pos
+ 8-layer pre-norm transformer encoder + LayerNorm + Linear(512, 32768). Input: the MERT
features `ace-train yue2-tokenize --dump-mert` writes (25 fps, instance-normed, f16).
Target: the Flash LM token of the same frame (25 fps, 0..32767).

  python tools/flash-head/train_head.py --corpus F:\\hot-step-flash-corpus --out F:\\hot-step-flash-corpus\\_head \\
         --minutes 20

Hold-out: songs whose numeric id % 20 == 19 (fixed by id, so it holds as the corpus grows).
The manifest is re-read at the start of every epoch, so new songs join the training set.
Run tools/flash-head/extract.cmd first (and again any time) to extract features for new songs.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

MAXLEN = 512  # positional table length, same as the YuE2 head


class Tok(nn.Module):
    def __init__(s, d=512, layers=8, vocab=32768):
        super().__init__()
        s.inp = nn.Linear(1024, d)
        s.pos = nn.Parameter(torch.zeros(1, MAXLEN, d))
        layer = nn.TransformerEncoderLayer(d, 8, 2048, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        s.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d)
        s.head = nn.Linear(d, vocab)
        nn.init.normal_(s.pos, std=0.02)

    def forward(s, x):
        return s.head(s.norm(s.enc(s.inp(x) + s.pos[:, : x.shape[1]])))


def is_heldout(sid):
    return int(sid.lstrip("fc")) % 20 == 19


def scan(corpus, cache):
    """Re-read manifest.jsonl; load features+tokens of every finished song once."""
    for line in open(os.path.join(corpus, "manifest.jsonl"), encoding="utf8"):
        try:
            sid = json.loads(line)["id"]
        except Exception:
            continue
        if sid in cache:
            continue
        f = os.path.join(corpus, "_mert", "codes", sid + ".npy.mert.f16")
        t = os.path.join(corpus, "tokens", sid + ".npy")
        if not (os.path.exists(f) and os.path.exists(t)):
            continue
        feat = np.fromfile(f, dtype=np.float16).reshape(-1, 1024)
        tok = np.load(t).astype(np.int64)
        n = min(len(feat), len(tok))
        cache[sid] = (feat[:n], tok[:n])


@torch.no_grad()
def predict(model, feat, dev, stride=384):
    """Sliding windows of MAXLEN, keep each window's middle; returns logits argmax [T] and top5 [T,5]."""
    T = len(feat)
    x = torch.from_numpy(feat.astype(np.float32)).to(dev)
    top1 = np.zeros(T, np.int64)
    top5 = np.zeros((T, 5), np.int64)
    margin = (MAXLEN - stride) // 2
    s = 0
    while True:
        e = min(s + MAXLEN, T)
        s0 = max(0, e - MAXLEN)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x[s0:e][None])[0].float()
        lo = 0 if s0 == 0 else margin
        hi = e - s0 if e == T else MAXLEN - margin
        v, i = lg[lo:hi].topk(5, dim=-1)
        top1[s0 + lo : s0 + hi] = i[:, 0].cpu().numpy()
        top5[s0 + lo : s0 + hi] = i.cpu().numpy()
        if e == T:
            break
        s = s0 + stride
    return top1, top5


def evaluate(model, held, dev):
    model.eval()
    n = c1 = c5 = 0
    for sid, (feat, tok) in held.items():
        p1, p5 = predict(model, feat, dev)
        n += len(tok)
        c1 += (p1 == tok).sum()
        c5 += (p5 == tok[:, None]).any(1).sum()
    model.train()
    return c1 / max(n, 1), c5 / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epoch-steps", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--shift", type=int, default=0, help="token index = feature index + shift (alignment probe)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    model = Tok().to(dev)
    ck = os.path.join(a.out, "head.pt")
    if a.resume and os.path.exists(ck):
        model.load_state_dict(torch.load(ck, map_location=dev)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)
    cache = {}
    t0 = time.time()
    budget = a.minutes * 60
    step = 0
    best = 0.0
    log = open(os.path.join(a.out, "train.log"), "a")
    while time.time() - t0 < budget:
        scan(a.corpus, cache)
        train = [v for k, v in cache.items() if not is_heldout(k)]
        held = {k: v for k, v in cache.items() if is_heldout(k)}
        # frames-weighted song sampling, random 512-frame crops
        w = np.array([len(t) for _, t in train], np.float64)
        w /= w.sum()
        model.train()
        for _ in range(a.epoch_steps):
            frac = min((time.time() - t0) / budget, 1.0)
            lr = a.lr * (min(step / 200, 1.0)) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            xs, ys = [], []
            for si in np.random.choice(len(train), a.batch, p=w):
                feat, tok = train[si]
                sh = a.shift
                n = len(tok) - abs(sh)
                st = random.randint(0, max(n - MAXLEN, 0))
                fs, ts = (st, st + sh) if sh >= 0 else (st - sh, st)
                f = feat[fs : fs + MAXLEN]
                t = tok[ts : ts + MAXLEN]
                m = min(len(f), len(t), MAXLEN)
                x = np.zeros((MAXLEN, 1024), np.float16)
                y = np.full(MAXLEN, -100, np.int64)
                x[:m] = f[:m]
                y[:m] = t[:m]
                xs.append(x)
                ys.append(y)
            x = torch.from_numpy(np.stack(xs)).to(dev).float()
            y = torch.from_numpy(np.stack(ys)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x)
            loss = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), y.view(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                print(f"step {step} loss {loss.item():.3f} lr {lr:.2e} songs {len(train)}+{len(held)}", flush=True)
            if time.time() - t0 >= budget:
                break
        a1, a5, n = evaluate(model, held, dev)
        msg = f"EVAL step {step} songs train {len(train)} held {len(held)} frames {n} top1 {a1:.4f} top5 {a5:.4f} shift {a.shift} peakVRAM {torch.cuda.max_memory_allocated()/2**30:.1f}GiB"
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        # keep the held-out winner (head.pt); head_last.pt is the latest
        state = {"model": model.state_dict(), "step": step, "top1": float(a1), "top5": float(a5)}
        torch.save(state, os.path.join(a.out, "head_last.pt"))
        if a1 >= best:
            best = a1
            torch.save(state, ck)


if __name__ == "__main__":
    main()
