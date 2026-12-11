"""Capture the Flash plan, score, music token stream and greedy prefixes."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

from capture_tokenizer import CAPTION, CJK


def capture(root, output, seed):
    sys.path.insert(0, str(root / "source"))
    from acemusic.backend.cpp.lm import AceMusicFlashLoopLM
    from acemusic.lm.stages import Cancel

    output.mkdir(parents=True)
    cancel_path = output / "cancel"
    os.environ["ACEMUSIC_CPP_DIR"] = str(root / "build")
    os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"
    calls = []
    timings = []

    class RecordingLM(AceMusicFlashLoopLM):
        def sample(self, state, *, seed, limit, cancel, emit):
            stage = state["stage"]
            initial = deepcopy(state)
            recipe = dict(self.sampling[stage])
            reason, stop = super().sample(state, seed=seed, limit=limit, cancel=cancel, emit=emit)
            calls.append({
                "stage": stage,
                "prompt_ids": initial["prefix"],
                "history_ids": initial["ids"],
                "generated_ids": state["ids"][len(initial["ids"]):],
                "seed": seed,
                "recipe": recipe,
                "reason": reason,
                "stop": stop,
            })
            return reason, stop

    def emit(event, **values):
        if event == "stage_end":
            timings.append(values)

    lm = RecordingLM(root / "gguf/lm.gguf", checkpoint=root / "assets/lm")
    state = {"stage": "plan", "ids": [], "music_tokens": []}
    options = {"seed": seed, "caption": CAPTION, "lyrics": CJK, "abc": True, "music": True, "duration": 96}
    try:
        from acemusic.lm.contract import build_chat_prompt, prepare_user_prompt

        chat = build_chat_prompt(prepare_user_prompt(CAPTION, CJK) + "\n\n# Reference\nnone\nuse_abc: true")
        state["prefix"] = lm.encode(chat)
        result = lm.run({"options": options, "state": state, "cancel": str(cancel_path)}, emit)
        if result["status"] != "complete" or len(state["music_tokens"]) < 2000 or not state.get("abc"):
            raise RuntimeError("This seed did not produce a complete plan, score, and 2,000 music tokens")
        music = next(row for row in reversed(timings) if row["stage"] == "music")
        greedy = {}
        for stage in ("plan", "abc", "music"):
            call = next(row for row in calls if row["stage"] == stage)
            lm.sampling = {stage: dict(call["recipe"], top_k=1, top_p=1.0, penalty=1.0)}
            probe = {"stage": stage, "prefix": call["prompt_ids"], "ids": [], "music_tokens": []}
            reason, stop = AceMusicFlashLoopLM.sample(
                lm, probe, seed=seed, limit=48, cancel=Cancel(cancel_path), emit=lambda *_args, **_fields: None,
            )
            greedy[stage] = {
                "prompt_ids": call["prompt_ids"],
                "generated_ids": probe["ids"],
                "reason": reason,
                "stop": stop,
            }
    finally:
        lm.close()

    def write(name, data):
        (output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    write("audio-request.json", {"music_tokens": state["music_tokens"], "condition": state["condition"], "seed": seed})
    write("lm.json", {
        "options": options,
        "depth": 2,
        "plan": state["plan"],
        "abc": state["abc"],
        "sampling_calls": calls,
        "greedy": greedy,
        "music_tokens_per_second": music["tokens"] / music["seconds"],
        "timings": timings,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the captured streams")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64 - 1:
        parser.error("seed and seed + 1 must both fit in an unsigned 64-bit integer")
    capture(args.root.resolve(), args.output.resolve(), args.seed)


if __name__ == "__main__":
    main()
