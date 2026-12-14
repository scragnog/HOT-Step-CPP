"""Where does the artist get lost between a real song and a Flash DiT LoRA render? (HOTSTEP-1541)

Albums are the folders overnight-queue.mjs leaves under <work>: manifest.jsonl, audio/, codes/ (MERT),
tokens/ (token head), latents/ (refined), latents-encoder/, run/adapter-stepNNNNNN.safetensors.

  render  per album, 3 songs, one 30 s excerpt at the same spot of each:
            original   the song's own audio
            head-base  head tokens -> base DiT -> decoder
            head-lora  the same head tokens -> the 2000-step adapter
            lm-lora    base LM tokens from the song's caption -> the 2000-step adapter (the ladder's arm)
  sheet   one blind sheet (a tab per song), loudness-matched to the quietest clip, key beside it
  loss    DiT flow loss on the album's own refined latents and head tokens, base vs each adapter step
  probs   head mean top-1 softmax probability on an album's MERT features vs corpus held-out songs

  hoppou  community tokenizer tokens -> base DiT and -> the 2000-step adapter (hoppou-base, hoppou-lora)

  python chain-diagnostic.py render --work W --out O --flash F --bin B --albums blink_onemoretime=Artist,...
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

FRAMES = 750          # 30 s at 25 fps, inside the trainer's 768-frame window
SAMPLES = 1920        # 48 kHz samples per token frame
ADAPTER = "adapter-step{:06d}.safetensors"


def albums(args):
    return [a.split("=", 1) for a in args.albums.split(",")]


def rows(work, album):
    return [json.loads(l) for l in (work / album / "manifest.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]


def picks(all_rows):
    n = len(all_rows)
    return [all_rows[i] for i in sorted({n // 5, n // 2, 4 * n // 5})]


def title(work, album, row):
    """Song name from the staged source file name (track number and artist prefix dropped)."""
    for line in (work / album / "album.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        if r["id"] == row["id"]:
            return Path(r["audio"].replace("\\", "/")).stem
    return row["id"]


def excerpt(tokens):
    start = int(len(tokens) * 0.4)
    return start, tokens[start:start + FRAMES]


def crop_wav(src, dst, start):
    with wave.open(str(src), "rb") as w:
        w.setpos(start * SAMPLES)
        raw = w.readframes(FRAMES * SAMPLES)
        params = w.getparams()
    with wave.open(str(dst), "wb") as w:
        w.setparams(params)
        w.writeframes(raw)


def models(flash):
    return {k: str(Path(flash) / "gguf" / f"{k}.gguf") for k in ("lm", "dit", "decoder")}


def render(args):
    work, out, bin_ = args.work, args.out, args.bin
    m = models(args.flash)
    out.mkdir(parents=True, exist_ok=True)
    corpus_rows = []
    for album, _ in albums(args):
        adapter = work / album / "run" / ADAPTER.format(2000)
        for row in picks(rows(work, album)):
            sid, tag = row["id"], f"{album}-{row['id']}"
            tokens = np.load(work / album / "tokens" / (sid + ".npy"))
            start, window = excerpt(tokens)
            i32 = out / f"{tag}.i32"
            window.astype("<i4").tofile(i32)
            crop_wav(work / album / "audio" / (sid + ".wav"), out / f"{tag}-original.wav", start)
            for arm, lora in (("head-base", None), ("head-lora", adapter)):
                wav = out / f"{tag}-{arm}.wav"
                if wav.exists():
                    continue
                cmd = [str(bin_ / "flash-roundtrip.exe"), "--lm", m["lm"], "--dit", m["dit"], "--decoder", m["decoder"],
                       "--corpus", str(work / album), "--id", sid, "--tokens", str(i32), "--wav", str(wav)]
                if lora:
                    cmd += ["--dit-lora", str(lora)]
                subprocess.run(cmd, check=True)
            # the LM arm gets the first two lyric sections: 30 s cannot hold a whole song's words
            lyrics = "\n\n".join(row["lyrics"].split("\n\n")[:2])
            corpus_rows.append(json.dumps({"id": tag, "caption": row["caption"], "lyrics": lyrics, "seconds": 30,
                                           "seed": row["seed"], "lang": "en", "dit_lora": str(adapter), "dit_lora_scale": 1.0}))
    prompts = out / "lm-prompts.jsonl"
    prompts.write_text("\n".join(corpus_rows) + "\n", encoding="utf8")
    subprocess.run([str(bin_ / "flash-corpus.exe"), "--lm", m["lm"], "--dit", m["dit"], "--decoder", m["decoder"],
                    "--prompts", str(prompts), "--out", str(out / "lm")], check=True)


def hoppou(args):
    """Extra arms: the community Flash tokenizer's tokens for the same excerpt -> base DiT (hoppou-base) and -> the
    2000-step adapter (hoppou-lora). Weights and package stay outside the repo."""
    m = models(args.flash)
    tok = None
    for album, _ in albums(args):
        for row in picks(rows(work := args.work, album)):
            sid, tag = row["id"], f"{album}-{row['id']}"
            i32 = args.out / f"{tag}-hoppou.i32"
            if not i32.exists():
                if tok is None:
                    sys.path.insert(0, str(args.wannabe))
                    from wannabe_tokenizer import WannabeTokenizer
                    from wannabe_tokenizer.audio import load_audio
                    tok = WannabeTokenizer(args.hoppou, device="cuda")
                frames = len(np.load(work / album / "tokens" / (sid + ".npy")))
                start, _ = excerpt(np.zeros(frames))  # the same spot the other arms use
                ids = np.asarray(tok.tokenize(load_audio(work / album / "audio" / (sid + ".wav"))), dtype="<i4")
                ids[start:start + FRAMES].tofile(i32)
            for arm, lora in (("hoppou-base", None), ("hoppou-lora", work / album / "run" / ADAPTER.format(2000))):
                wav = args.out / f"{tag}-{arm}.wav"
                if wav.exists():
                    continue
                cmd = [str(args.bin / "flash-roundtrip.exe"), "--lm", m["lm"], "--dit", m["dit"], "--decoder", m["decoder"],
                       "--corpus", str(work / album), "--id", sid, "--tokens", str(i32), "--wav", str(wav)]
                if lora:
                    cmd += ["--dit-lora", str(lora)]
                subprocess.run(cmd, check=True)


def match_loudness(paths):
    import importlib.util  # dit-ladder.py has a dash in its name, so load it by path
    spec = importlib.util.spec_from_file_location("dit_ladder", Path(__file__).parent / "dit-ladder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.match_loudness(paths)


def sheet(args):
    work, out = args.work, args.out
    folder = args.sheet.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "clips").mkdir()
    keydir = folder.parent / (folder.name + "-key")
    keydir.mkdir(exist_ok=False)
    rng = random.Random(args.seed)
    tracks, key = [], {}
    # --arms picks the clips and so the tab size; default is the HOTSTEP-1541 sheet
    arms = {a: a for a in args.arms.split(",")}
    for album, artist in albums(args):
        for row in picks(rows(work, album)):
            tag = f"{album}-{row['id']}"
            tab = tag.replace("_", "")
            sub = f"{artist}: {title(work, album, row)}"
            names = list(arms)
            rng.shuffle(names)
            files = []
            for order, (letter, arm) in enumerate(zip("ABCDE", names), 1):
                src = out / (f"{tag}-{arm}.wav" if arm != "lm-lora" else f"lm/audio/{tag}.wav")
                clip = f"{tab}-{letter}"
                shutil.copyfile(src, folder / "clips" / (clip + ".wav"))
                files.append(folder / "clips" / (clip + ".wav"))
                tracks.append({"id": clip, "round": 1, "group": tab, "order": order, "label": f"Clip {letter}", "sublabel": sub,
                               "x": order, "file": f"clips/{clip}.wav"})
                key[clip] = {"arm": arm, "song": sub}
            gains = match_loudness(files)
            for letter in "ABCDE"[:len(arms)]:
                key[f"{tab}-{letter}"].update(gains[f"{tab}-{letter}.wav"])
    (keydir / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    study = {
        "id": folder.name, "title": "Flash chain diagnostic: where the artist gets lost (blind)",
        "intro": "Each tab is one real song, named in the tab, and several 30 s clips of it in random order: the original excerpt "
                 "and the Flash renders of it. Score one thing: how close is each clip to the original song and artist, "
                 "1 (not at all) to 5 (it is the song). Nothing says which clip is which. Loudness is matched within a tab.",
        "criteria": [{"key": "close", "name": "Closeness", "desc": "how close to the original song and artist, 1 to 5", "series": "close"}],
        "series": {"close": {"name": "Closeness", "color": "var(--accent)"}},
        "roundNames": {"1": "Blind"}, "axis": {"1": "Clip (random order)"}, "pickLabel": "Closest to the original", "tracks": tracks,
    }
    (folder / "study.json").write_text(json.dumps(study, indent=1), encoding="utf-8")
    root = Path(__file__).resolve().parents[3]
    subprocess.run(["node", str(root / ".claude/skills/ear-test-scoresheet/make-scoresheet.mjs"), str(folder / "study.json")],
                   check=True, timeout=60)
    print(f"sheet {folder}, key {keydir / 'key.json'}")


def loss(args):
    work, out = args.work, args.out
    m = models(args.flash)
    result = {}
    for album, _ in albums(args):
        stage = out / "loss" / album
        stage.mkdir(parents=True, exist_ok=True)
        jobs = []
        for row in rows(work, album):
            sid = row["id"]
            tokens = np.load(work / album / "tokens" / (sid + ".npy")).astype("<i4")
            refined = np.load(work / album / "latents" / (sid + ".npy")).astype("<f4")
            encoded = np.load(work / album / "latents-encoder" / (sid + ".npy")).astype("<f4")
            n = min(len(tokens), len(refined), len(encoded))
            for k, frac in enumerate((0.25, 0.5, 0.75)):
                lo = max(0, min(int(n * frac) - FRAMES // 2, n - FRAMES))
                hi = min(n, lo + FRAMES)
                base = stage / f"{sid}-{k}"
                tokens[lo:hi].tofile(f"{base}.tok")
                encoded[lo:hi].tofile(f"{base}.enc")
                refined[lo:hi].tofile(f"{base}.ref")
                jobs.append({**row, "frames": hi - lo, "tokens": f"{base}.tok", "encoded": f"{base}.enc", "reference": f"{base}.ref"})
        (stage / "jobs.jsonl").write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf8")
        result[album] = {"jobs": len(jobs)}
        for step in (0, 500, 1000, 2000):
            res = stage / f"losses-{step}.jsonl"
            cmd = [str(args.bin / "flash-dit-base-loss.exe"), m["lm"], m["dit"], str(stage / "jobs.jsonl"), str(res)]
            if step:
                cmd += [str(work / album / "run" / ADAPTER.format(step)), "1.0"]
            subprocess.run(cmd, check=True)
            ls = [json.loads(l) for l in res.read_text().splitlines()]
            result[album][step] = {"refined": float(np.mean([l["reference"] for l in ls])),
                                   "encoder": float(np.mean([l["encoded"] for l in ls]))}
    (out / "loss.json").write_text(json.dumps(result, indent=1))
    for album, r in result.items():
        b = r[0]["refined"]
        print(album, r["jobs"], "windows;", "; ".join(f"step {s}: refined {r[s]['refined']:.4f} ({r[s]['refined'] / b:.3f}x base), "
                                                        f"encoder {r[s]['encoder']:.4f}" for s in (0, 500, 1000, 2000)))


def probs(args):
    import torch
    sys.path.insert(0, str(args.head_source))
    from train_head import MAXLEN, Tok
    model = Tok().cuda().eval()
    model.load_state_dict(torch.load(args.head, map_location="cuda", weights_only=True)["model"])

    @torch.no_grad()
    def song(feat, stride=384):  # same windowing as train_head.predict, keeps the max softmax and the argmax
        x = torch.from_numpy(feat.astype(np.float32)).cuda()
        T = len(x)
        p, a = np.zeros(T), np.zeros(T, np.int64)
        margin, s = (MAXLEN - stride) // 2, 0
        while True:
            e = min(s + MAXLEN, T)
            s0 = max(0, e - MAXLEN)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x[s0:e][None])[0].float()
            lo = 0 if s0 == 0 else margin
            hi = e - s0 if e == T else MAXLEN - margin
            pr, ix = lg[lo:hi].softmax(-1).max(-1)
            p[s0 + lo:s0 + hi], a[s0 + lo:s0 + hi] = pr.cpu().numpy(), ix.cpu().numpy()
            if e == T:
                return p, a
            s = s0 + stride

    out = {}
    for album, _ in albums(args):
        ps = [song(np.fromfile(f, dtype="<f2").reshape(-1, 1024))[0].mean() for f in sorted((args.work / album / "codes").glob("*.mert.f16"))]
        out[album] = {"songs": len(ps), "mean_top1_prob": float(np.mean(ps))}
    ps, acc = [], []
    for f in sorted(args.heldout.glob("*.mert.f16")):
        feat = np.fromfile(f, dtype="<f2").reshape(-1, 1024)
        truth = np.load(args.heldout / f.name.replace(".mert.f16", ""))
        n = min(len(feat), len(truth))
        p, a = song(feat[:n])
        ps.append(p.mean())
        acc.append((a == truth[:n]).mean())
    out["corpus-heldout"] = {"songs": len(ps), "mean_top1_prob": float(np.mean(ps)), "top1_accuracy": float(np.mean(acc))}
    (args.out / "probs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["render", "hoppou", "sheet", "loss", "probs"])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--albums", required=True, help="album=Artist,album=Artist")
    p.add_argument("--flash", type=Path)
    p.add_argument("--bin", type=Path, default=Path(__file__).resolve().parents[2] / "build/Release")
    p.add_argument("--sheet", type=Path, help="sheet: a new folder under _experiments/_LISTENING")
    p.add_argument("--arms", default="original,head-base,head-lora,lm-lora,hoppou-base", help="sheet: comma list of arms, shuffled per tab")
    p.add_argument("--seed", type=int, default=1541, help="sheet: shuffle seed")
    p.add_argument("--head", type=Path)
    p.add_argument("--hoppou", type=Path, help="hoppou: the community Flash tokenizer checkpoint")
    p.add_argument("--wannabe", type=Path, help="hoppou: folder that contains the wannabe_tokenizer package")
    p.add_argument("--head-source", type=Path, default=Path(__file__).resolve().parents[3] / "tools/flash-head")
    p.add_argument("--heldout", type=Path, help="probs: folder of corpus held-out <id>.npy.mert.f16 and <id>.npy")
    a = p.parse_args()
    {"render": render, "hoppou": hoppou, "sheet": sheet, "loss": loss, "probs": probs}[a.mode](a)


if __name__ == "__main__":
    main()
