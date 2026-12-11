"""Replay recorded prompts and tokens at each loop depth and save oracle logits."""

import argparse
import json
import os
from pathlib import Path
import sys

SHORT_ROWS = 48


def ids_line(ids):
    return f"ids {len(ids)} {' '.join(map(str, ids))}\n"


def trace_call(lm, call, limit, output):
    stage = call["stage"]
    prior = call["history_ids"]
    targets = call["generated_ids"][:]
    if isinstance(call["stop"], int):
        targets.append(call["stop"])
    if limit is not None:
        targets = targets[:limit]
    recipe = call["recipe"]
    music = stage == "music"
    allow = (lm.first, lm.last) if music else (-1, -1)
    block = (-1, -1) if music else (lm.first if stage == "plan" else lm.text_limit, lm.last)
    stops = lm.stops + ([lm.think_id] if stage == "plan" else [])
    command = (
        f"trace {call['seed']} {len(targets)} {recipe['temperature']} {recipe['top_k']} {recipe['top_p']} "
        f"{recipe['penalty']} {recipe['window']} {len(prior)} {allow[0]} {allow[1]} {block[0]} {block[1]} "
        f"- - 0 {len(stops)} {' '.join(map(str, stops))}\n"
    )
    lm.program.send(command + ids_line(call["prompt_ids"] + prior) + ids_line(targets))
    name, first, width, positions = lm.program.line().split()
    first, width, positions = int(first), int(width), int(positions)
    if name != "trace" or positions != len(targets) or width <= 0:
        raise RuntimeError("Unexpected oracle trace header")
    rows = []
    with output.open("xb") as logits:
        for forced in targets:
            kind, uniform, replay = lm.program.line().split()
            binary = lm.program.process.stdout.read(4 * width)
            if kind != "row" or len(binary) != 4 * width:
                raise RuntimeError("Incomplete oracle logit row")
            logits.write(binary)
            rows.append({"forced_token": forced, "uniform": float(uniform), "replay_token": int(replay)})
    if lm.program.line() != "end trace":
        raise RuntimeError("Missing oracle trace terminator")
    return dict(stage=stage, first_id=first, width=width, logits=output.name,
                allow_ids=allow, block_ids=block, stop_ids=stops, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("song", type=Path, help="lm.json from capture_song.py")
    parser.add_argument("output", type=Path, help="New directory for trace")
    args = parser.parse_args()
    root = args.root.resolve()
    song = json.loads(args.song.read_text(encoding="utf-8"))
    output = args.output.resolve()
    output.mkdir(parents=True)
    sys.path.insert(0, str(root / "source"))
    from acemusic.backend.cpp.lm import AceMusicFlashLoopLM

    os.environ["ACEMUSIC_CPP_DIR"] = str(root / "build")
    for depth in (2, 1, 3):
        os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
        model = AceMusicFlashLoopLM(root / "gguf/lm.gguf", checkpoint=root / "assets/lm")
        try:
            rows = [
                trace_call(model, call, None if depth == 2 else SHORT_ROWS, output / f"d{depth}-{index:02}.f32")
                for index, call in enumerate(song["sampling_calls"])
            ]
        finally:
            model.close()
        (output / f"d{depth}.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
