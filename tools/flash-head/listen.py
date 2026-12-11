"""Blind listening pack for the Flash token head (HOTSTEP-1512).

For each held-out song: predicted tokens -> Flash DiT + decoder (flash-roundtrip), next to the
original corpus audio, shuffled into A/B. The key is written to KEY.md, not to the sheet.
  python tools/flash-head/listen.py --corpus F:\hot-step-flash-corpus --head F:\...\head.pt --out <pack dir> [--n 4]
"""
import argparse, json, os, random, shutil, subprocess, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from train_head import Tok, predict, is_heldout

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", required=True)
ap.add_argument("--head", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--gguf", default=r"D:\Ace-Step-Latest\hotstep-1500-flash\gguf")
a = ap.parse_args()
exe = os.path.join(os.path.dirname(__file__), "..", "..", "engine", "build", "Release", "flash-roundtrip.exe")
os.makedirs(a.out, exist_ok=True)
model = Tok().cuda()
model.load_state_dict(torch.load(a.head, map_location="cuda")["model"])
model.eval()
ids = [json.loads(l)["id"] for l in open(os.path.join(a.corpus, "manifest.jsonl"), encoding="utf8") if l.strip()]
ids = [i for i in ids if is_heldout(i)][: a.n]
rng = random.Random(7)
key = ["# Key (do not open before listening)", ""]
sheet = ["# Flash token head: blind A/B", "", "For each song, which of A / B sounds closer to a finished track, and how close are they? Original and head-predicted tokens are shuffled.", ""]
for k, sid in enumerate(ids, 1):
    feat = np.fromfile(os.path.join(a.corpus, "_mert", "codes", sid + ".npy.mert.f16"), np.float16).reshape(-1, 1024)
    tok = np.load(os.path.join(a.corpus, "tokens", sid + ".npy"))
    n = min(len(feat), len(tok))
    p1, _ = predict(model, feat[:n], "cuda")
    acc = float((p1 == tok[:n]).mean())
    i32 = os.path.join(a.out, f"_{sid}.i32")
    p1.astype("<i4").tofile(i32)
    pred_wav = os.path.join(a.out, f"_{sid}_pred.wav")
    subprocess.run([exe, "--lm", f"{a.gguf}\lm.gguf", "--dit", f"{a.gguf}\dit.gguf", "--decoder", f"{a.gguf}\decoder.gguf",
                    "--corpus", a.corpus, "--id", sid, "--tokens", i32, "--wav", pred_wav], check=True)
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
