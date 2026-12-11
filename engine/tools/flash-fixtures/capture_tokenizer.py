"""Capture the Flash tokenizer corpus from the pinned C++ oracle's stdin protocol."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

CAPTION = "Brush drums, upright bass, and a close-miked nylon-string guitar in 6/8."
CJK = "[Verse]\n春風越過山丘\n夜明けまで歩こう\n바람 따라 걷는다"
ABC = "X:1\nM:6/8\nL:1/8\nK:Dm\n|: DFA GFE | D3 z3 :|\n"


def capture(program, model, cases):
    with subprocess.Popen(
        [program, "--model", model, "--vocab-only"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as worker:
        try:
            ready = worker.stdout.readline().split()
            if len(ready) < 2 or ready[0] != b"ready":
                raise RuntimeError(f"Oracle tokenizer failed to start: {ready!r}")
            vocab_size = int(ready[1])
            rows = []
            for name, value in cases:
                data = value.encode("utf-8")
                worker.stdin.write(f"tokenize {len(data)}\n".encode("ascii") + data + b"\n")
                worker.stdin.flush()
                response = worker.stdout.readline().split()
                if len(response) < 2 or response[0] != b"ids":
                    raise RuntimeError(f"Unexpected tokenizer response for {name}: {response!r}")
                ids = [int(token) for token in response[2:]]
                if len(ids) != int(response[1]) or any(not 0 <= token < vocab_size for token in ids):
                    raise ValueError(f"Invalid tokenizer ids for {name}")
                rows.append({"name": name, "text": value, "ids": ids})
            worker.stdin.close()
            if worker.wait(timeout=10) != 0:
                raise RuntimeError(f"Oracle tokenizer exited with {worker.returncode}")
            return {"vocab_size": vocab_size, "cases": rows}
        finally:
            if worker.poll() is None:
                worker.kill()


def chat_prompt():
    from acemusic.lm.contract import build_chat_prompt, prepare_user_prompt

    user = prepare_user_prompt(CAPTION, CJK)
    return build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "source"))

    cases = [
        ("caption", CAPTION),
        ("cjk_lyrics", CJK),
        ("abc", ABC),
        ("chat", chat_prompt()),
        ("control_tokens", "<|im_start|><|im_end|><|endoftext|><think></think><|00000|><|32767|>"),
    ]
    program = root / "build" / ("acemusic-lm.exe" if os.name == "nt" else "acemusic-lm")
    result = capture(program, root / "gguf/lm.gguf", cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
