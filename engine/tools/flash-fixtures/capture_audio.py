"""Capture DiT and decoder fixtures using a frozen Flash request."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

WINDOW = 768
OVERLAP = 256
HOP = WINDOW - OVERLAP


def capture(root, request_path, output):
    source = root / "source"
    sys.path.insert(0, str(source))
    from acemusic.backend.cpp.engine import LM_PROGRAM, Program, Tokenizer
    from acemusic.backend.pytorch.dit_noise import seeded_noise
    from acemusic.lm.conditions import Condition, format_condition

    request = json.loads(request_path.read_text(encoding="utf-8"))
    tokens = request["music_tokens"]
    if len(tokens) < 2000 or any(type(token) is not int or not 0 <= token < 32768 for token in tokens):
        raise ValueError("Provide at least 2,000 music code indices in [0, 32767]")
    seed = request["seed"]
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Provide an unsigned 64-bit seed")
    output.mkdir(parents=True)
    request_path = output / "request.json"
    request_path.write_text(
        json.dumps({"music_tokens": tokens, "condition": request["condition"], "seed": seed,
                    "sampler": "ab3", "steps": 15}),
        encoding="utf-8",
    )

    os.environ["ACEMUSIC_CPP_DIR"] = str(root / "build")
    gguf = root / "gguf"
    worker = Program([LM_PROGRAM, "--model", gguf / "lm.gguf", "--vocab-only"])
    try:
        tokenizer = Tokenizer(worker)
        prompt, lyric = format_condition(Condition(**request["condition"]))
        np.save(output / "prompt_ids.npy", np.asarray(tokenizer.encode(prompt)[:512], dtype=np.int32))
        np.save(output / "lyric_ids.npy", np.asarray(tokenizer.encode(lyric)[:2048], dtype=np.int32))
    finally:
        worker.close()

    def run(tool, name, *args):
        executable = root / "build" / (tool + (".exe" if os.name == "nt" else ""))
        log_path = output / f"{name}.log"
        with log_path.open("wb") as log:
            subprocess.run([executable, *args], check=True, stderr=log)
        return log_path.read_text(encoding="utf-8", errors="replace")

    def dit(name, codes, *extra):
        latent = output / f"{name}.npy"
        token_path = output / f"{name}_music_tokens.npy"
        np.save(token_path, np.asarray(codes, dtype=np.int32))
        log = run(
            "acemusic-dit", name, "--device", "CUDA0", "--model", gguf / "dit.gguf",
            "--prompt-ids", output / "prompt_ids.npy", "--lyric-ids", output / "lyric_ids.npy",
            "--music-tokens", token_path, "--seed", str(seed), "--sampler", "ab3", "--steps", "15",
            "--out", latent, *extra,
        )
        timing = re.search(r"\b16 evaluations: .*solver ([0-9.]+) s", log)
        if timing is None:
            raise RuntimeError(f"Missing 16-evaluation solver timing for {name}")
        return latent, float(timing[1])

    dump = output / "first_eval"
    dump.mkdir()
    first, first_seconds = dit("window1", tokens[:WINDOW], "--dump", dump)
    reference = output / "overlap.npy"
    np.save(reference, np.load(first, allow_pickle=False)[HOP:])
    _, second_seconds = dit("window2", tokens[HOP:HOP + WINDOW], "--reference", reference, "--redo", str(OVERLAP))

    noise = output / "full_noise.npy"
    np.save(noise, seeded_noise(len(tokens), seed).numpy())
    full, full_seconds = dit("full", tokens, "--full-context", "--noise", noise)
    pcm = output / "pcm.npy"
    run("acemusic-decode", "decoder", "--device", "CUDA0", "--model", gguf / "decoder.gguf", "--latent", full, "--out", pcm)

    def compare(stage, reference_path, *args):
        check = source / "src/tools/dev/check_pytorch_audio.py"
        result = subprocess.check_output(
            [sys.executable, check, stage, "--assets", root / "assets" / stage, "--device", "cuda",
             "--reference", reference_path, "--out", output / f"pytorch_{stage}.npy", *args],
            cwd=source, text=True,
        )
        return json.loads(result.strip().splitlines()[-1])

    metrics = {
        "window1_solver_seconds": first_seconds,
        "window2_solver_seconds": second_seconds,
        "full_solver_seconds": full_seconds,
        "pytorch_dit": compare("dit", full, "--request", request_path, "--noise", noise),
        "pytorch_decoder": compare("decoder", pcm, "--latent", full),
    }
    manifest = {str(path.relative_to(output)): path.stat().st_size for path in sorted(output.rglob("*")) if path.is_file()}
    report = json.dumps({"metrics": metrics, "files_bytes": manifest}, indent=2)
    (output / "manifest.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("request", type=Path, help="JSON containing zero-based music_tokens, condition, and seed")
    parser.add_argument("output", type=Path, help="New directory for fixtures")
    args = parser.parse_args()
    capture(args.root.resolve(), args.request.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
