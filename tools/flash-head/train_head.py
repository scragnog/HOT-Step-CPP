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

Multi-layer (HOTSTEP-1553): --blocks 8,12,16,20 reads <mert-dir>/codes/<id>.npy.mert.bNN.f16 per block
(block 20, the last, is the plain .mert.f16), written by extract.cmd with BLOCKS set. --mix softmax learns
one weight per block and sums them; --mix concat feeds all blocks to a wider input layer.
"""
import argparse, json, math, os, random, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

MAXLEN = 512  # positional table length, same as the YuE2 head


class Tok(nn.Module):
    def __init__(s, d=512, layers=8, vocab=32768, dropout=0.1, n_in=1, mix="softmax"):
        super().__init__()
        s.n_in, s.mixmode = n_in, mix
        if n_in > 1 and mix == "softmax":
            s.mix = nn.Parameter(torch.zeros(n_in))
        s.inp = nn.Linear(1024 * (n_in if mix == "concat" else 1), d)
        s.pos = nn.Parameter(torch.zeros(1, MAXLEN, d))
        layer = nn.TransformerEncoderLayer(d, 8, 2048, dropout=dropout, batch_first=True, norm_first=True, activation="gelu")
        s.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d)
        s.head = nn.Linear(d, vocab)
        nn.init.normal_(s.pos, std=0.02)

    def forward(s, x):
        if x.dim() == 4:  # [B, T, n_in, 1024]
            if s.n_in == 1:
                x = x[:, :, 0]
            elif s.mixmode == "concat":
                x = x.flatten(2)
            else:
                x = (x * torch.softmax(s.mix, 0)[:, None]).sum(2)
        return s.head(s.norm(s.enc(s.inp(x) + s.pos[:, : x.shape[1]])))


def is_heldout(sid):
    return int(sid.lstrip("fc")) % 20 == 19


def rows(feat, a, b):
    """Frames a:b of every block, stacked: [b-a, n_blocks, 1024] f16."""
    return np.stack([f[a:b] for f in feat], 1)


def scan(corpus, cache, mert_dir, blocks):
    """Re-read manifest.jsonl; load features+tokens of every finished song once.
    One block is read into RAM as before; several are memory-mapped (they do not all fit in RAM)."""
    for line in open(os.path.join(corpus, "manifest.jsonl"), encoding="utf8"):
        try:
            sid = json.loads(line)["id"]
        except Exception:
            continue
        if sid in cache:
            continue
        fs = [os.path.join(mert_dir, "codes", sid + (".npy.mert.f16" if b == 20 else f".npy.mert.b{b:02d}.f16")) for b in blocks]
        t = os.path.join(corpus, "tokens", sid + ".npy")
        if not all(os.path.exists(f) for f in fs + [t]):
            continue
        if len(fs) == 1:
            feat = [np.fromfile(fs[0], dtype=np.float16).reshape(-1, 1024)]
        else:
            feat = [np.memmap(f, dtype=np.float16, mode="r").reshape(-1, 1024) for f in fs]
        tok = np.load(t).astype(np.int64)
        n = min(min(len(f) for f in feat), len(tok))
        cache[sid] = ([f[:n] for f in feat], tok[:n])


@torch.no_grad()
def predict(model, feat, dev, stride=384):
    """Sliding windows of MAXLEN, keep each window's middle; returns logits argmax [T] and top5 [T,5].
    feat is one [T, 1024] array (the single-block API other tools call) or a list of them, one per block."""
    if isinstance(feat, np.ndarray):
        feat = [feat]
    T = len(feat[0])
    x = torch.from_numpy(rows(feat, 0, T).astype(np.float32)).to(dev)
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


def evaluate(model, held, dev, shift=0):
    """Exact top-1/top-5 on the hold-out, plus the bake-off's per-song distinct share and neighbour-repeat share.
    shift s compares the prediction from feature frame i with token i+s (same convention as --shift in training)."""
    model.eval()
    n = c1 = c5 = 0
    dist, rep = [], []
    for sid, (feat, tok) in held.items():
        if len(tok) <= abs(shift):  # no overlap at this shift: nothing to score
            continue
        p1, p5 = predict(model, feat, dev)
        dist.append(len(set(p1.tolist())) / len(p1))
        rep.append(float((p1[1:] == p1[:-1]).mean()))
        if shift >= 0:
            p1, p5, tok = p1[: len(tok) - shift], p5[: len(tok) - shift], tok[shift:]
        else:
            p1, p5, tok = p1[-shift:], p5[-shift:], tok[: len(tok) + shift]
        n += len(tok)
        c1 += (p1 == tok).sum()
        c5 += (p5 == tok[:, None]).any(1).sum()
    model.train()
    return c1 / max(n, 1), c5 / max(n, 1), n, float(np.mean(dist)), float(np.mean(rep))


def load_neighbours(gguf_path, k, tau, dev):
    """Nearest neighbours of every Flash token in ace_music_token_embed (cosine): [V,k] ids and softmax(sim/tau) weights."""
    import gguf
    r = gguf.GGUFReader(gguf_path)
    t = next(t for t in r.tensors if t.name.endswith("ace_music_token_embed.weight") or t.name == "ace_music_token_embed")
    e = torch.from_numpy(np.array(t.data, dtype=np.float32)).to(dev)
    e = F.normalize(e.reshape(-1, e.shape[-1]), dim=-1)
    ids, sims = [], []
    for a in range(0, len(e), 4096):
        v, i = (e[a : a + 4096] @ e.T).topk(k + 1, dim=-1)  # first hit is the token itself
        ids.append(i[:, 1:])
        sims.append(v[:, 1:])
    ids, sims = torch.cat(ids), torch.cat(sims)
    print(f"neighbours: k {k} tau {tau} mean cos of 1st {sims[:, 0].mean():.3f} of last {sims[:, -1].mean():.3f}", flush=True)
    return ids, torch.softmax(sims / tau, dim=-1)


def augment(x, time_mask, feat_mask):
    """Zero (= the instance-normed mean) random 4-16 frame spans and random channels, per sample."""
    B, T, C = x.shape[0], x.shape[1], x.shape[-1]
    ones = (1,) * (x.dim() - 2)  # x is [B, T, C] or [B, T, n_blocks, C]
    if feat_mask > 0:
        x = x * (torch.rand(B, *ones, C, device=x.device) >= feat_mask)
    if time_mask > 0:
        keep = torch.ones(B, T, device=x.device)
        for b in range(B):
            masked = 0
            while masked < time_mask * T:
                ln = random.randint(4, 16)
                st = random.randint(0, max(T - ln, 0))
                keep[b, st : st + ln] = 0
                masked += ln
        x = x * keep.view(B, T, *ones)
    return x


def sample_crops(train, weights, batch_size, shift):
    crops = []
    for index in np.random.choice(len(train), batch_size, p=weights):
        feat, tok = train[index]
        start = random.randint(0, max(len(tok) - abs(shift) - MAXLEN, 0))
        fs, ts = (start, start + shift) if shift >= 0 else (start - shift, start)
        crops.append((feat, tok, fs, ts))
    return crops


def read_crop(crop):
    feat, tok, fs, ts = crop
    f = rows(feat, fs, fs + MAXLEN)
    t = tok[ts : ts + MAXLEN]
    m = min(len(f), len(t), MAXLEN)
    x = np.zeros((MAXLEN, len(feat), 1024), np.float16)
    y = np.full(MAXLEN, -100, np.int64)
    x[:m] = f[:m]
    y[:m] = t[:m]
    return x, y


def training_batches(train, weights, batch_size, shift, count, pool):
    if pool is None:
        for _ in range(count):
            yield list(map(read_crop, sample_crops(train, weights, batch_size, shift)))
        return
    # Sample on the main thread and preserve crop order. Read one batch ahead
    # while the trainer processes the current batch.
    pending = None
    for _ in range(count):
        crops = sample_crops(train, weights, batch_size, shift)
        next_batch = pool.map(read_crop, crops)
        if pending is not None:
            yield list(pending)
        pending = next_batch
    if pending is not None:
        yield list(pending)


def load_head(model, path, blocks, mix, dev):
    """Load a checkpoint, refusing one trained on other blocks or another mix (that would load and change the
    logits silently). Checkpoints from before --blocks carry neither key and mean block 20 alone."""
    state = torch.load(path, map_location=dev)
    saved = state.get("blocks", [20])
    if saved != blocks or (len(blocks) > 1 and state.get("mix", "softmax") != mix):
        raise SystemExit(f"{path} was trained with --blocks {','.join(map(str, saved))} --mix {state.get('mix', 'softmax')}; "
                         f"this run asks for --blocks {','.join(map(str, blocks))} --mix {mix}")
    model.load_state_dict(state["model"])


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
    ap.add_argument("--steps", type=int, default=0, help="run this many steps and schedule the lr on steps, not minutes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--time-mask", type=float, default=0.0, help="fraction of frames zeroed in 4-16 frame spans")
    ap.add_argument("--feat-mask", type=float, default=0.0, help="fraction of the 1024 channels zeroed per sample")
    ap.add_argument("--soft", type=float, default=0.0, help="weight of the neighbour-smoothed loss term (0 = plain CE)")
    ap.add_argument("--soft-k", type=int, default=8)
    ap.add_argument("--soft-tau", type=float, default=0.05)
    ap.add_argument("--embed-gguf", help="Flash dit.gguf (for --soft)")
    ap.add_argument("--eval-only", help="evaluate this checkpoint at --eval-shifts and exit")
    ap.add_argument("--eval-shifts", default="-2,-1,0,1,2")
    ap.add_argument("--blocks", default="20", help="MERT blocks to read, e.g. 8,12,16,20 (20 = the plain .mert.f16)")
    ap.add_argument("--mix", choices=["softmax", "concat"], default="softmax", help="how several --blocks combine")
    ap.add_argument("--mert-dir", help="feature folder (default <corpus>/_mert)")
    ap.add_argument("--feature-readers", type=int, default=1, help="parallel crop readers with one batch of prefetch")
    a = ap.parse_args()
    if a.feature_readers < 1:
        ap.error("--feature-readers must be at least 1")
    blocks = [int(b) for b in a.blocks.split(",")]
    mert_dir = a.mert_dir or os.path.join(a.corpus, "_mert")
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    model = Tok(dropout=a.dropout, n_in=len(blocks), mix=a.mix).to(dev)
    ck = os.path.join(a.out, "head.pt")
    if a.resume and os.path.exists(ck):
        load_head(model, ck, blocks, a.mix, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)
    cache = {}
    if a.eval_only:
        load_head(model, a.eval_only, blocks, a.mix, dev)
        scan(a.corpus, cache, mert_dir, blocks)
        held = {k: v for k, v in cache.items() if is_heldout(k)}
        for sh in [int(v) for v in a.eval_shifts.split(",")]:
            a1, a5, n, dd, rr = evaluate(model, held, dev, sh)
            print(f"SHIFT {sh:+d} held {len(held)} frames {n} top1 {a1:.4f} top5 {a5:.4f} distinct {dd:.3f} repeat {rr:.3f}", flush=True)
        return
    nb = nbw = None
    if a.soft > 0:
        nb, nbw = load_neighbours(a.embed_gguf, a.soft_k, a.soft_tau, dev)
    scan(a.corpus, cache, mert_dir, blocks)  # load everything once, outside the training clock
    t0 = time.time()
    budget = a.minutes * 60
    step = 0
    best = 0.0
    log = open(os.path.join(a.out, "train.log"), "a")
    pool = ThreadPoolExecutor(max_workers=a.feature_readers) if a.feature_readers > 1 else None
    while (step < a.steps) if a.steps else (time.time() - t0 < budget):
        scan(a.corpus, cache, mert_dir, blocks)
        train = [v for k, v in cache.items() if not is_heldout(k)]
        held = {k: v for k, v in cache.items() if is_heldout(k)}
        # frames-weighted song sampling, random 512-frame crops
        w = np.array([len(t) for _, t in train], np.float64)
        w /= w.sum()
        model.train()
        batch_count = min(a.epoch_steps, a.steps - step) if a.steps else a.epoch_steps
        for batch in training_batches(train, w, a.batch, a.shift, batch_count, pool):
            frac = min(step / a.steps if a.steps else (time.time() - t0) / budget, 1.0)
            lr = a.lr * (min(step / 200, 1.0)) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            xs, ys = zip(*batch)
            x = torch.from_numpy(np.stack(xs)).to(dev).float()
            y = torch.from_numpy(np.stack(ys)).to(dev)
            x = augment(x, a.time_mask, a.feat_mask)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x)
            lg, yv = lg.float().view(-1, lg.shape[-1]), y.view(-1)
            loss = F.cross_entropy(lg, yv, ignore_index=-100)
            if nb is not None:
                ok = yv >= 0
                logp = F.log_softmax(lg[ok], dim=-1)
                yo = yv[ok]
                soft = -(logp.gather(1, nb[yo]) * nbw[yo]).sum(1).mean()
                loss = (1 - a.soft) * loss + a.soft * soft
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                print(f"step {step} loss {loss.item():.3f} lr {lr:.2e} songs {len(train)}+{len(held)}", flush=True)
            if (step >= a.steps) if a.steps else (time.time() - t0 >= budget):
                break
        a1, a5, n, dd, rr = evaluate(model, held, dev, a.shift)
        if hasattr(model, "mix"):
            print("mix " + " ".join(f"b{b}:{w:.3f}" for b, w in zip(blocks, torch.softmax(model.mix, 0).tolist())), flush=True)
        msg = f"EVAL step {step} songs train {len(train)} held {len(held)} frames {n} top1 {a1:.4f} top5 {a5:.4f} distinct {dd:.3f} repeat {rr:.3f} shift {a.shift} peakVRAM {torch.cuda.max_memory_allocated()/2**30:.1f}GiB"
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        # keep the held-out winner (head.pt); head_last.pt is the latest
        state = {"model": model.state_dict(), "blocks": blocks, "mix": a.mix, "step": step, "top1": float(a1), "top5": float(a5), "distinct": dd, "repeat": rr}
        torch.save(state, os.path.join(a.out, "head_last.pt"))
        if a1 >= best:
            best = a1
            torch.save(state, ck)
    if pool is not None:
        pool.shutdown()


if __name__ == "__main__":
    main()
