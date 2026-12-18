"""Parity of the native Hissyfilter (engine/src/post/hissyfilter.h, via the hissy-filter tool) against the
PyTorch reference (hissyfilter/model.py from https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter).

The gate is the residual SNR, energy(ref - input) / energy(ours - ref) in dB, against the reference on the CPU
in float32: the filter removes hiss far below the music, so comparing outputs would pass a port that did nothing.
The reference's own CUDA bfloat16 run is printed beside it as a yardstick.

    python engine/tools/hissy-parity.py --ref <repo checkout> --tool engine/build/Release/hissy-filter \
        --model flash-hissyfilter-f16.gguf --work <scratch dir> clip.wav[@strength] ...

Extra checks: --seam CLIP (chunked vs single pass, ours and the reference at the same --chunk), --offset CLIP
(what a 240-sample shift off the 480-sample grid costs the reference).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def residual_snr(inp, ref, other):
    return 10 * np.log10(np.sum((ref - inp) ** 2) / max(np.sum((other - ref) ** 2), 1e-30))


def reference(net, audio, strength, chunk, device):
    net = net.to(device)
    y = torch.from_numpy(audio.T.copy()).to(device)
    return net.apply(y, strength, chunk).cpu().numpy().T.astype(np.float64)


def ours(args, path, strength, chunk, tag):
    out = Path(args.work) / f"{Path(path).stem}_s{strength}_c{chunk}_{tag}.wav"
    run = subprocess.run([args.tool, str(path), str(out), "--model", args.model, "--strength", str(strength),
                          "--chunk", str(chunk)], capture_output=True, text=True)
    if run.returncode:
        sys.exit(f"hissy-filter failed:\n{run.stderr}")
    report = json.loads(run.stdout.strip().splitlines()[-1])
    return sf.read(out, dtype="float64", always_2d=True)[0], report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clips", nargs="*", help="48 kHz audio, optionally FILE@STRENGTH (default 1.0)")
    p.add_argument("--ref", required=True, help="checkout of the Hissyfilter repository")
    p.add_argument("--tool", required=True, help="hissy-filter executable")
    p.add_argument("--model", required=True, help="weights GGUF")
    p.add_argument("--work", required=True, help="scratch directory for outputs")
    p.add_argument("--chunk", type=float, default=10.0)
    p.add_argument("--seam", help="clip for the chunked-vs-single-pass check")
    p.add_argument("--offset", help="clip for the 240-sample grid-offset check")
    p.add_argument("--gate", type=float, default=40.0)
    args = p.parse_args()
    Path(args.work).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, args.ref)
    import hissyfilter

    net = hissyfilter.load(str(Path(args.ref) / "hissyfilter.safetensors"))
    cuda = torch.cuda.is_available()
    failed = False
    for spec in args.clips:
        path, _, s = spec.partition("@")
        strength = float(s) if s else 1.0
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        assert sr == 48000, f"{path}: {sr} Hz"
        ref = reference(net, audio, strength, args.chunk, "cpu")
        mine, report = ours(args, path, strength, args.chunk, "ours")
        snr = residual_snr(audio, ref, mine)
        line = {"clip": Path(path).name, "strength": strength, "seconds": round(len(audio) / sr, 2),
                "residual_snr_db": round(snr, 2)}
        if cuda:
            line["ref_cuda_bf16_db"] = round(residual_snr(audio, ref, reference(net, audio, strength, args.chunk, "cuda")), 2)
        line.update(peak_in=report["peak_in"], peak_out=report["peak_out"], splits=report["splits"],
                    cpu_nodes=report["cpu_nodes"], compute_mb=report["compute_mb"], wall_s=report["seconds"])
        failed |= snr < args.gate
        print(json.dumps(line), flush=True)

    if args.seam:
        audio, _ = sf.read(args.seam, dtype="float32", always_2d=True)
        # Ours rounds the start of an extended tail window down to the hop grid; the reference does not, so
        # the gate here is against the reference's single pass, which chunking is meant to reproduce.
        ref = reference(net, audio, 1.0, args.chunk, "cpu")
        ref_single = reference(net, audio, 1.0, 1000.0, "cpu")
        chunked, _ = ours(args, args.seam, 1.0, args.chunk, "ours")
        single, _ = ours(args, args.seam, 1.0, 1000.0, "single")
        snr = residual_snr(audio, ref_single, chunked)
        failed |= snr < args.gate
        print(json.dumps({"seam_clip": Path(args.seam).name, "seconds": round(len(audio) / 48000, 2),
                          "ours_chunked_vs_ref_single_db": round(snr, 2),
                          "ours_chunked_vs_ref_chunked_db": round(residual_snr(audio, ref, chunked), 2),
                          "ref_chunked_vs_ref_single_db": round(residual_snr(audio, ref_single, ref), 2),
                          "ours_chunked_vs_ours_single_db": round(residual_snr(audio, single, chunked), 2)}), flush=True)

    if args.offset:
        audio, _ = sf.read(args.offset, dtype="float32", always_2d=True)
        ref = reference(net, audio, 1.0, args.chunk, "cpu")
        shifted = np.concatenate([np.zeros((240, 2), np.float32), audio])
        moved = reference(net, shifted, 1.0, args.chunk, "cpu")[240:]
        print(json.dumps({"offset_clip": Path(args.offset).name, "offset_samples": 240,
                          "residual_snr_db": round(residual_snr(audio, ref, moved), 2)}), flush=True)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
