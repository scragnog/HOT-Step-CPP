"""Render a Flash DiT adapter ladder through flash-corpus and build the blind listening sheet.

  render  one prompt list, every prompt once per rung: rung 0 is the base DiT, the others load
          <run>/adapter-step<rung>.safetensors through dit_lora. The LM is not adapted and each
          prompt keeps its seed, so the LM writes the same music tokens in every arm and the
          arms differ only in the DiT. flash-corpus skips ids it already finished, so a rerun
          fills the gaps.
  sheet   copies the renders into the listening folder under shuffled letters per tab and
          writes the key beside it (not inside), study.json and index.html. Within a tab every clip
          is turned down to the quietest one's RMS (never boosted); the gains go in the key.

--dataset <dataset.json> replaces the built-in synthwave prompts with five in the album's own
style (its captions, original lyrics) and the two off-genre ones. render and sheet must get the same.
"""
import argparse
import json
import wave
from pathlib import Path
import random
import shutil
import subprocess

import numpy as np

# Original prompts and lyrics (none from the training album). (tab, caption, lyrics, seed, what)
PROMPTS = [
    ("g1", "Driving mid-tempo synthwave with pulsing analog bass, gated reverb snares and shimmering arpeggiated synths, "
           "male lead vocal with a dark cinematic delivery, night-drive atmosphere",
     "[Verse 1]\nNeon on the wet road, engine in my chest\nEvery mile behind me is a promise I made\n\n"
     "[Chorus]\nRun the night, run the night\nChase the light until it's gone\nRun the night, run the night\nWe were never meant to stop",
     11, "Synthwave, male vocal, seed A"),
    ("g2", "Driving mid-tempo synthwave with pulsing analog bass, gated reverb snares and shimmering arpeggiated synths, "
           "male lead vocal with a dark cinematic delivery, night-drive atmosphere",
     "[Verse 1]\nNeon on the wet road, engine in my chest\nEvery mile behind me is a promise I made\n\n"
     "[Chorus]\nRun the night, run the night\nChase the light until it's gone\nRun the night, run the night\nWe were never meant to stop",
     12, "Synthwave, male vocal, seed B"),
    ("g3", "Dark cinematic synthwave instrumental with heavy side-chained pads, pounding four-on-the-floor kick, "
           "soaring lead synth and a retro-futuristic mood",
     "[Instrumental]", 13, "Synthwave, instrumental"),
    ("g4", "Bright retro synth-pop with a female lead vocal, bouncing arpeggios, punchy drum machine and glossy chorus pads",
     "[Verse 1]\nSummer lights on the boulevard\nYou're dancing like the world is ours\n\n"
     "[Chorus]\nDon't let the music fade away\nHold on, hold on, hold on till the day",
     14, "Synth-pop, female vocal"),
    ("g5", "Epic dark synthwave anthem with deep bass, big gated drums, cinematic string pads and a powerful male vocal chorus",
     "[Verse 1]\nEmbers in the city, ash across the sky\nWe built it from the wreckage and we never said goodbye\n\n"
     "[Chorus]\nRise up, rise up, the sun will find us yet\nRise up, rise up, we're not finished yet",
     15, "Synthwave, anthem"),
    ("g6", "Gentle acoustic folk ballad with fingerpicked guitar, a warm female vocal and soft harmonica",
     "[Verse 1]\nThe river runs below the hill\nThe evening air is soft and still\n\n"
     "[Chorus]\nCarry me home, carry me slow\nWhere the wild roses grow",
     16, "Not the style: acoustic folk"),
    ("g7", "Solo piano ballad, intimate and emotional, with a tender male vocal",
     "[Verse 1]\nThe room is quiet now, the light is low\nI keep the words I never let you know\n\n"
     "[Chorus]\nStay a little longer, stay a little while\nLet the silence hold us, let the quiet smile",
     17, "Not the style: piano ballad"),
]


# Original lyric sets for dataset-driven prompts; none come from any album.
ROCK_LYRICS = [
    "[Verse 1]\nStreetlights flicker on the empty avenue\nI keep walking back to things I thought I knew\n\n"
    "[Chorus]\nWe were loud, we were young, we were on fire\nNothing we could say was ever a lie",
    "[Verse 1]\nSlammed the door and left the radio on\nEvery song reminds me where you've gone\n\n"
    "[Chorus]\nCall me back before the morning comes\nI'll be waiting where the highway runs",
    "[Verse 1]\nCoffee gone cold on the kitchen floor\nPromises we made don't matter anymore\n\n"
    "[Chorus]\nHold the line, hold the line\nWe'll be fine, we'll be fine",
]
RAP_LYRICS = [
    "[Verse 1]\nWoke up with a notebook and a head full of noise\nTurned the static into rhythm, learned to love the poise\n"
    "Every door I knocked on said come back when you're known\nSo I built my own front porch and I'm sitting on the throne\n\n"
    "[Hook]\nKeep it moving, keep it moving, never let it fade\nEvery line I write is a promise that I made",
    "[Verse 1]\nCity at midnight, taxi lights blur\nCarry what I can't say in every word\n"
    "Pressure makes the diamonds but it also makes the rain\nI'm still standing in the middle of the lane\n\n"
    "[Hook]\nSay it loud, say it proud, we ain't going down\nEvery scar's a story that I'm wearing like a crown",
]
OFF_GENRE = [
    ("g6", "Gentle acoustic folk ballad with fingerpicked guitar, a warm female vocal and soft harmonica",
     "[Verse 1]\nThe river runs below the hill\nThe evening air is soft and still\n\n"
     "[Chorus]\nCarry me home, carry me slow\nWhere the wild roses grow", 16, "Not the style: acoustic folk"),
    ("g7", "Solo piano ballad, intimate and emotional, with a tender male vocal",
     "[Verse 1]\nThe room is quiet now, the light is low\nI keep the words I never let you know\n\n"
     "[Chorus]\nStay a little longer, stay a little while\nLet the silence hold us, let the quiet smile", 17,
     "Not the style: piano ballad"),
]


def album_prompts(dataset):
    """Five prompts from the album's own captions (spread across the track list) plus the two off-genre ones."""
    samples = [x for x in json.loads(Path(dataset).read_text(encoding="utf-8-sig"))["samples"]
               if x.get("caption") and not x.get("excluded")]
    picks = sorted({round(i * (len(samples) - 1) / 4) for i in range(5)})
    picks += [i for i in range(len(samples)) if i not in picks]  # a short album still gets five
    out = []
    for n, i in enumerate(picks[:5], 1):
        sample = samples[i]
        caption = sample["caption"].strip()
        if len(caption) > 420:  # cut at a sentence end so the caption stays whole
            cut = caption[:420].rfind(". ")
            caption = caption[:cut + 1] if cut > 120 else caption[:420]
        rap = any(w in (sample.get("genre") or "").lower() + caption.lower() for w in ("hip-hop", "hip hop", "rap "))
        instrumental = str(sample.get("is_instrumental")).lower() == "true"
        lyrics = "[Instrumental]" if instrumental else (RAP_LYRICS if rap else ROCK_LYRICS)[n % (2 if rap else 3)]
        out.append((f"g{n}", caption, lyrics, 10 + n, f"Album style {n}: " + (sample.get("genre") or "song")))
    return out + OFF_GENRE


def prompts_for(args):
    return album_prompts(args.dataset) if args.dataset else PROMPTS


def match_loudness(paths):
    """Turn every clip down to the quietest one's RMS, in place. Returns {path: (rms before, gain)}."""
    clips = []
    for path in paths:
        with wave.open(str(path), "rb") as wav:
            params, raw = wav.getparams(), wav.readframes(wav.getnframes())
        clips.append((path, params, np.frombuffer(raw, dtype="<i2").astype(np.float64)))
    rms = [float(np.sqrt(np.mean(x * x))) for _, _, x in clips]
    floor, gains = min(rms), {}
    for (path, params, x), r in zip(clips, rms):
        gain = floor / r if r else 1.0
        with wave.open(str(path), "wb") as wav:
            wav.setparams(params)
            wav.writeframes(np.clip(np.round(x * gain), -32768, 32767).astype("<i2").tobytes())
        gains[path.name] = {"rms": round(r, 1), "gain": round(gain, 5)}
    return gains


def render(args):
    run = args.run.resolve()
    rungs = [int(r) for r in args.rungs.split(",")]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for tab, caption, lyrics, seed, _ in prompts_for(args):
        for rung in rungs:
            row = {"id": f"{tab}-r{rung:04d}", "group": tab, "caption": caption, "lyrics": lyrics,
                   "seconds": args.seconds, "seed": seed, "lang": "en"}
            if rung:
                adapter = run / f"adapter-step{rung:06d}.safetensors"
                if not adapter.is_file():
                    raise FileNotFoundError(adapter)
                row.update(dit_lora=str(adapter), dit_lora_scale=args.scale)
            lines.append(json.dumps(row))
    flash = args.flash.resolve()
    models = {name: str(flash / "gguf" / f"{name}.gguf") for name in ("lm", "dit", "decoder")}
    text = "\n".join(lines) + "\n"
    # flash-corpus skips ids it already finished, so a changed adapter, scale, duration or model
    # would silently reuse the old audio: a rerun must have exactly the same render inputs
    inputs = json.dumps({"prompts": text, "models": models}, indent=1)
    record = out / "render-inputs.json"
    if not record.exists() and (out / "manifest.jsonl").exists():
        # renders from before the record existed: their inputs are unknown, so they cannot be resumed
        raise SystemExit(f"{out} has renders but no render-inputs.json, so their models and prompts are unknown; use a new --out")
    if record.exists() and record.read_text(encoding="utf-8") != inputs:
        raise SystemExit(f"{record} differs from this run (prompts, adapters, scale, seconds, rungs or model files changed); use a new --out")
    record.write_text(inputs, encoding="utf-8")
    prompts = out / "prompts.jsonl"
    prompts.write_text(text, encoding="utf-8")
    subprocess.run([str(args.bin / "flash-corpus.exe"), "--lm", models["lm"],
                    "--dit", models["dit"], "--decoder", models["decoder"],
                    "--prompts", str(prompts), "--out", str(out)], check=True)


def sheet(args):
    renders = args.renders.resolve()
    rungs = [int(r) for r in args.rungs.split(",")]
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "clips").mkdir()
    rng = random.Random(args.seed)
    tracks, key = [], {}
    names = {tab: what for tab, _, _, _, what in prompts_for(args)}
    for tab in names:
        arms = list(rungs)
        rng.shuffle(arms)
        for order, (letter, rung) in enumerate(zip("ABCDEFGH", arms), 1):
            clip = f"{tab}-{letter}"
            shutil.copyfile(renders / "audio" / f"{tab}-r{rung:04d}.wav", folder / "clips" / (clip + ".wav"))
            tracks.append({"id": clip, "round": 1, "group": tab, "order": order, "label": f"Clip {letter}",
                           "sublabel": names[tab], "x": order, "file": f"clips/{clip}.wav"})
            key[clip] = {"rung": rung, "render": f"{tab}-r{rung:04d}"}
        gains = match_loudness([folder / "clips" / f"{tab}-{letter}.wav" for letter in "ABCDEFGH"[:len(arms)]])
        for letter in "ABCDEFGH"[:len(arms)]:
            key[f"{tab}-{letter}"].update(gains[f"{tab}-{letter}.wav"])
    keydir = folder.parent / (folder.name + "-key")  # outside the folder the page and the app serve
    keydir.mkdir(exist_ok=False)
    (keydir / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    study = {
        "id": folder.name, "title": f"ACE Music Flash DiT LoRA ladder: {args.artist} (blind)" if args.artist else "ACE Music Flash DiT LoRA ladder (blind)",
        "intro": (f"A DiT adapter trained on one {args.artist} album, so compare the clips with that record. " if args.artist
                  else "A DiT adapter trained on one real album. ")
                 + "The clips are rendered on new prompts and loudness-matched within a tab. "
                 "The language model is the same in every "
                 "clip of a tab, so the tracks share their music tokens and differ only in the DiT: the base model and "
                 "several training lengths, in a random order. Nothing on the page says which is which. Tabs 1 to 5 are in "
                 "the album's style; the last tabs are other genres, where the album's sound creeping in is a fault.",
        "criteria": [
            {"key": "sound", "name": "Album sound", "desc": f"sounds like {args.artist or 'the training album'}: its tone, drums, voice and mix",
             "series": "style"},
            {"key": "prompt", "name": "Prompt", "desc": "matches its caption: genre, instruments, voice", "series": "style"},
            {"key": "coherence", "name": "Coherence", "desc": "holds together, no loops or collapses, ends properly",
             "series": "quality"},
            {"key": "audio", "name": "Audio", "desc": "clean: no hiss, phasing, crackle, smearing or clipping",
             "series": "quality"},
            {"key": "vocals", "name": "Vocals", "desc": "voice sounds natural, words intelligible", "series": "quality"},
        ],
        "series": {"style": {"name": "Style", "color": "var(--accent)"},
                   "quality": {"name": "Quality", "color": "var(--warn)"}},
        "roundNames": {"1": "Blind"}, "axis": {"1": "Clip (random order, the chart means nothing)"},
        "pickLabel": "Favourite clip", "tracks": tracks,
    }
    (folder / "study.json").write_text(json.dumps(study, indent=1), encoding="utf-8")
    root = Path(__file__).resolve().parents[3]
    subprocess.run(["node", str(root / ".claude/skills/ear-test-scoresheet/make-scoresheet.mjs"),
                    str(folder / "study.json")], check=True, timeout=60)
    print(f"sheet {folder}, key {keydir / 'key.json'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cmds = p.add_subparsers(dest="mode", required=True)
    r = cmds.add_parser("render")
    r.add_argument("--run", type=Path, required=True, help="the flash-dit-train output folder")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--rungs", default="0,500,1000,2000", help="0 is the base DiT")
    r.add_argument("--flash", type=Path, required=True, help="folder with gguf/lm.gguf, dit.gguf and decoder.gguf")
    r.add_argument("--bin", type=Path, default=Path(__file__).resolve().parents[2] / "build/Release")
    r.add_argument("--seconds", type=float, default=60)
    r.add_argument("--scale", type=float, default=1.0)
    s = cmds.add_parser("sheet")
    s.add_argument("--renders", type=Path, required=True, help="the render command's --out")
    s.add_argument("--out", type=Path, required=True, help="a new folder under _experiments/_LISTENING")
    s.add_argument("--rungs", default="0,500,1000,2000")
    s.add_argument("--artist", default="", help="named in the sheet title, intro and the Album sound criterion")
    s.add_argument("--seed", type=int, default=1528, help="shuffle seed")
    for c in (r, s):
        c.add_argument("--dataset", type=Path, help="dataset.json: prompts in the album's style (render and sheet must agree)")
    a = p.parse_args()
    {"render": render, "sheet": sheet}[a.mode](a)


if __name__ == "__main__":
    main()
