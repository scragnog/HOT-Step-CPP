"""Build the pinned Flash oracle and convert its unquantized weights."""

import argparse
from pathlib import Path
import subprocess
import sys

UPSTREAM = "https://github.com/ACE-Music/ACE-Music-V1-Flash.git"
SOURCE_REV = "dd00bae43af42eac3c458f260ebafca70b1c1e94"
MODEL_REPO = "ACE-Music/ACE-Music-V1-Flash"
MODEL_REV = "c01db1a4d8a63356c1cc624fe7a170b2cb98176d"


def run(*args):
    subprocess.run(args, check=True)


def build(root, cuda_arch, trace):
    source = root / "source"
    if not source.exists():
        run("git", "clone", "--no-checkout", UPSTREAM, source)
        run("git", "-C", source, "checkout", "--detach", SOURCE_REV)
    require_source(source)
    if trace:
        from instrument_lm import instrument_lm

        instrument_lm(source)
    build_dir = root / "build"
    run(
        "cmake", "-S", source / "src/cpp", "-B", build_dir, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
        "-DBUILD_SHARED_LIBS=OFF", "-DGGML_CUDA=ON",
    )
    run("cmake", "--build", build_dir, "--target", "acemusic-lm", "acemusic-audio", "acemusic-dit", "acemusic-decode")


def require_source(source):
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE_REV:
        raise ValueError(f"{source} is at {revision}, expected {SOURCE_REV}")


def download(root):
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=MODEL_REPO, revision=MODEL_REV, local_dir=root / "assets",
        allow_patterns=["LICENSE*", "config.json", "lm/*", "dit/*", "decoder/*"],
    )


def convert(root):
    source = root / "source"
    require_source(source)
    llama = root / "build/_deps/llama-src"
    convert_dir = source / "src/cpp/convert"
    assets = root / "assets"
    gguf = root / "gguf"
    gguf.mkdir(exist_ok=True)

    def write(script, name, *args):
        output = gguf / name
        if output.exists():
            raise FileExistsError(f"Move the existing GGUF out of the way before converting: {output}")
        partial = output.with_suffix(".partial.gguf")
        run(sys.executable, script, *args, partial)
        partial.replace(output)
        return output

    intermediate = write(
        llama / "convert_hf_to_gguf.py", "lm-24.gguf", assets / "lm", "--outtype", "f16", "--outfile",
    )
    write(convert_dir / "convert_lm.py", "lm.gguf", "--gguf", intermediate, "--lm", assets / "lm", "--out")
    write(convert_dir / "convert_dit.py", "dit.gguf", "--dit", assets / "dit", "--out")
    write(convert_dir / "convert_audio_decoder.py", "decoder.gguf", "--decoder", assets / "decoder", "--f16", "--out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["build", "download", "convert"])
    parser.add_argument("root", type=Path, help="Dedicated work directory outside the HOT-Step checkout")
    parser.add_argument("--cuda-arch", default="120", help="CUDA architecture (120 for RTX 5090, 89 for RTX 4090)")
    parser.add_argument("--trace", action="store_true", help="enable LM teacher-forced trace command")
    args = parser.parse_args()
    root = args.root.resolve()
    repo = Path(__file__).resolve().parents[3]
    if root.is_relative_to(repo):
        parser.error("the work directory must be outside the HOT-Step checkout")
    root.mkdir(parents=True, exist_ok=True)
    if args.step == "build":
        build(root, args.cuda_arch, args.trace)
    else:
        {"download": download, "convert": convert}[args.step](root)


if __name__ == "__main__":
    main()
