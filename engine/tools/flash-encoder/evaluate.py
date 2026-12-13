"""Build and score the fixed Flash encoder L1/L2 comparisons, then build L3."""
import argparse
import json
from pathlib import Path
import random
import shutil
import subprocess

import numpy as np
import torch

from codec import CHANNELS, SAMPLES_PER_FRAME, Decoder, Encoder, SpectralMetrics, encode_audio
from data import corpus_rows, read_corpus_audio, read_manifest, real_rows, write_json, write_wav
from refine import refine

L1_FLOW_LIMIT = 1.00
L2_FLOW_LIMIT = 1.10
MEL_SNR_GAP_LIMIT_DB = 1.0


def l1_inputs(args, heldout):
    songs = {row["id"]: row for row in corpus_rows(args.corpus)}
    ids = [clip for clip in heldout if clip in songs]
    if args.limit is None and len(ids) != len(heldout):
        raise ValueError(f"Corpus contains only {len(ids)} of {len(heldout)} held-out songs")
    for clip in ids[:args.limit]:
        row = songs[clip]
        tokens = np.load(args.corpus / row["tokens"], allow_pickle=False)
        stored = np.load(args.corpus / row["latents"], mmap_mode="r", allow_pickle=False)
        if tokens.shape != (row["n_tokens"],) or stored.shape != (len(tokens), CHANNELS):
            raise ValueError(f"Wrong corpus array shape for {clip}")
        frames = min(args.frames, len(tokens))
        start = (len(tokens) - frames) // 2
        window = slice(start, start + frames)
        audio = read_corpus_audio(args.corpus / row["audio"], start, frames)
        yield row, tokens[window], audio, np.array(stored[window], dtype=np.float32), start


def l2_inputs(args):
    rows = real_rows(args.real)
    if args.limit is None and len(rows) != 20:
        raise ValueError(f"L2 requires exactly 20 real clips, got {len(rows)}")
    for row in rows[:args.limit]:
        clip = row["id"]
        tokens = np.load(args.staged / "tokens" / (clip + ".npy"), allow_pickle=False)
        if tokens.ndim != 1 or not 1 <= len(tokens) <= args.frames:
            raise ValueError(f"Unexpected real token shape for {clip}: {tokens.shape}")
        audio = read_corpus_audio(args.staged / "audio" / (clip + ".wav"), 0, len(tokens))
        yield row, tokens, audio, None, row["start"]


def load_ceiling(args):
    if args.refined_from is None:
        return None, {}
    baseline = json.loads((args.refined_from / "metrics.json").read_text(encoding="utf-8"))
    if baseline["gate"] != "L2" or baseline["stage"] != "E0" or (baseline["pilot"] and args.limit is None):
        raise ValueError("The refinement reference must be an E0 L2 run of the same scope")
    return baseline, {row["id"]: row for row in baseline["clips"]}


def fixed_reference(folder, clips, clip, tokens, start, device):
    recorded = clips.get(clip)
    if recorded is None or recorded["frames"] != len(tokens) or recorded["start"] != start:
        raise ValueError(f"E0 refinement does not match the clip window for {clip}")
    pairs = folder / "pairs"
    if not np.array_equal(np.fromfile(pairs / (clip + ".tokens"), dtype="<i4"), tokens):
        raise ValueError(f"E0 refinement used different tokens for {clip}")
    latent = np.fromfile(pairs / (clip + ".reference"), dtype="<f4").reshape(len(tokens), CHANNELS)
    return torch.from_numpy(latent).unsqueeze(0).to(device), recorded["refined_mel_snr_db"]


def prepare(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    model = Encoder().to(device, memory_format=torch.channels_last).eval()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    decoder = Decoder(args.source, args.decoder, device)
    metrics = SpectralMetrics().to(device)
    is_real = args.real is not None
    ceiling, ceiling_clips = load_ceiling(args)
    inputs = l2_inputs(args) if is_real else l1_inputs(args, state["recipe"]["heldout"])
    args.out.mkdir(parents=True, exist_ok=True)
    # Create a fresh run directory so incomplete jobs cannot be mistaken for new results.
    artifacts = args.out / "pairs"
    artifacts.mkdir()
    stats, jobs = [], []
    for row, tokens, audio, stored, start in inputs:
        clip = row["id"]
        audio = audio.unsqueeze(0).to(device)
        latent = encode_audio(model, audio)
        if latent.shape != (1, len(tokens), CHANNELS) or not torch.isfinite(latent).all():
            raise ValueError(f"Invalid encoder latent for {clip}")
        stat = {"id": clip, "frames": len(tokens), "start": start}
        if is_real:
            if ceiling is None:
                best, before, after = refine(decoder, metrics, audio, latent, args.refine_steps, args.refine_lr)
            else:
                best, after = fixed_reference(args.refined_from, ceiling_clips, clip, tokens, start, device)
                with torch.no_grad():
                    target = metrics.mel(metrics.spectra(audio))
                    before = metrics.snr(metrics.mel(metrics.spectra(decoder(latent))), target).item()
            stat.update(encoder_mel_snr_db=before, refined_mel_snr_db=after, mel_snr_gap_db=after - before)
            reference = best.squeeze(0).cpu().numpy()
            if len(stats) < 10:
                with torch.no_grad():
                    write_wav(artifacts / (clip + "-original.wav"), audio)
                    write_wav(artifacts / (clip + "-encoded.wav"), decoder(latent))
                    if ceiling is None:
                        write_wav(artifacts / (clip + "-refined.wav"), decoder(best))
                    else:
                        shutil.copyfile(args.refined_from / "pairs" / (clip + "-refined.wav"),
                                        artifacts / (clip + "-refined.wav"))
        else:
            reference = stored
            target = torch.from_numpy(reference).unsqueeze(0).to(device)
            with torch.no_grad():
                original_mel = metrics.mel(metrics.spectra(audio))
                distance = metrics.distance(metrics.mel(metrics.spectra(decoder(latent))), original_mel)
                nmse = (latent - target).square().sum() / target.square().sum().clamp_min(1e-12)
            stat.update(latent_nmse=nmse.item(), mel_distance=distance.item())
        job = {key: row[key] for key in ("caption", "lyrics", "plan_caption", "plan_language",
                                        "plan_bpm", "plan_key", "plan_timesig", "plan_duration") if key in row}
        job.update(frames=len(tokens), seed=int(row.get("seed", 1525 + len(stats))))
        for field, array, dtype in (("tokens", tokens, "<i4"), ("encoded", latent[0].cpu().numpy(), "<f4"),
                                    ("reference", reference, "<f4")):
            path = (artifacts / (clip + "." + field)).resolve()
            np.asarray(array, dtype=dtype).tofile(path)
            job[field] = str(path)
        jobs.append(job)
        stats.append(stat)
        print(json.dumps(stat), flush=True)
    if not stats:
        raise ValueError("No eligible clips for evaluation")
    refine_steps = ceiling["refine_steps"] if ceiling else args.refine_steps
    write_json(args.out / "metrics.json", {"gate": "L2" if is_real else "L1",
                                          "stage": state["recipe"]["stage"], "pilot": args.limit is not None,
                                          "refine_steps": refine_steps if is_real else None,
                                          "refined_from": args.refined_from.name if ceiling else None, "clips": stats})
    (args.out / "flow-jobs.jsonl").write_text("".join(json.dumps(job) + "\n" for job in jobs), encoding="utf-8")


def flow(args):
    losses_path = args.out / "flow-losses.jsonl"
    subprocess.run([str(args.tool), str(args.lm), str(args.dit), str(args.out / "flow-jobs.jsonl"), str(losses_path)],
                   check=True, timeout=args.timeout)
    report = json.loads((args.out / "metrics.json").read_text(encoding="utf-8"))
    clips = report["clips"]
    losses = list(read_manifest(losses_path))
    if len(losses) != len(clips):
        raise ValueError("Native flow evaluator returned a different number of jobs")
    for i, (row, loss) in enumerate(zip(clips, losses)):
        if loss["index"] != i or loss["reference"] <= 0:
            raise ValueError(f"Invalid flow loss for job {i}")
        row.update(encoded_flow=loss["encoded"], reference_flow=loss["reference"],
                   flow_ratio=loss["encoded"] / loss["reference"])
    avg = lambda field: float(np.mean([row[field] for row in clips]))
    report["encoded_flow"] = avg("encoded_flow")
    report["reference_flow"] = avg("reference_flow")
    report["flow_ratio"] = report["encoded_flow"] / report["reference_flow"]
    report["max_clip_flow_ratio"] = max(row["flow_ratio"] for row in clips)
    if report["gate"] == "L1":
        report["latent_nmse"] = avg("latent_nmse")
        report["mel_distance"] = avg("mel_distance")
        report["flow_limit"] = L1_FLOW_LIMIT
        report["pass"] = report["flow_ratio"] <= L1_FLOW_LIMIT
    else:
        report["encoder_mel_snr_db"] = avg("encoder_mel_snr_db")
        report["refined_mel_snr_db"] = avg("refined_mel_snr_db")
        report["max_clip_mel_snr_gap_db"] = max(row["mel_snr_gap_db"] for row in clips)
        report["flow_limit"] = L2_FLOW_LIMIT
        report["mel_snr_gap_limit_db"] = MEL_SNR_GAP_LIMIT_DB
        report["pass"] = (report["max_clip_mel_snr_gap_db"] <= MEL_SNR_GAP_LIMIT_DB
                          and report["max_clip_flow_ratio"] <= L2_FLOW_LIMIT)
    write_json(args.out / "report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "clips"}), flush=True)


def listen(args):
    report = json.loads((args.results / "report.json").read_text(encoding="utf-8"))
    if report["gate"] != "L2" or report["pilot"] or len(report["clips"]) != 20:
        raise ValueError("L3 requires the complete L2 report and renders")
    args.out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(1525)
    tracks, key = [], {}
    for i, clip in enumerate(report["clips"][:10], 1):
        arms = ["original", "encoded", "refined"]
        rng.shuffle(arms)
        for order, (label, arm) in enumerate(zip("ABC", arms), 1):
            name = f"clip{i:02d}-{label}"
            filename = name + ".wav"
            tracks.append({"id": name, "round": 1, "group": f"Clip {i:02d}", "order": order,
                           "label": label, "x": order, "file": filename})
            shutil.copyfile(args.results / "pairs" / (clip["id"] + "-" + arm + ".wav"), args.out / filename)
            key[name] = arm
    write_json(args.results / "blind-key.json", key)
    write_json(args.out / "study.json", {
        "id": args.out.name, "title": "Flash encoder round trip",
        "intro": "Play the three arms in each clip and rate how well each preserves the recording and how clean it sounds. The order changes from clip to clip.",
        "criteria": [
            {"key": "identity", "name": "Same recording", "desc": "The performance, timing and mix sound intact.", "series": "likeness"},
            {"key": "audio", "name": "Audio quality", "desc": "No obvious buzz, smearing, crackle or clipping.", "series": "quality"},
        ],
        "series": {"likeness": {"name": "Recording", "color": "var(--accent)"},
                   "quality": {"name": "Audio quality", "color": "var(--warn)"}},
        "roundNames": {"1": "Blind round trips"}, "axis": {"1": "Arm"}, "pickLabel": "Preferred arm",
        "tracks": tracks,
    })
    root = Path(__file__).resolve().parents[3]
    generator = root / ".claude/skills/ear-test-scoresheet/make-scoresheet.mjs"
    subprocess.run(["node", str(generator), str(args.out / "study.json")], check=True, timeout=60)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    for option in ("weights", "source", "decoder", "out"):
        prep.add_argument("--" + option, required=True, type=Path)
    datasets = prep.add_mutually_exclusive_group(required=True)
    datasets.add_argument("--corpus", type=Path)
    datasets.add_argument("--real", type=Path)
    prep.add_argument("--staged", type=Path)
    prep.add_argument("--frames", type=int, default=768)
    prep.add_argument("--limit", type=int, help="Pilot only")
    prep.add_argument("--refined-from", type=Path, help="Reuse the fixed E0 L2 refinement reference")
    prep.add_argument("--refine-steps", type=int, default=80)
    prep.add_argument("--refine-lr", type=float, default=0.015)
    prep.add_argument("--threads", type=int, default=2)
    prep.add_argument("--device", default="cuda")
    score = modes.add_parser("flow")
    for option in ("tool", "lm", "dit", "out"):
        score.add_argument("--" + option, required=True, type=Path)
    score.add_argument("--timeout", type=int, default=7200)
    blind = modes.add_parser("listen")
    blind.add_argument("--results", required=True, type=Path)
    blind.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.mode == "prepare":
        if args.refined_from and not args.real:
            p.error("--refined-from requires --real")
        if args.real and not args.staged:
            p.error("--real requires --staged with audio and predicted Flash tokens")
        if not 1 <= args.frames <= 768 or (args.limit is not None and args.limit < 1):
            p.error("--frames must be 1 to 768 and --limit must be positive")
    {"prepare": prepare, "flow": flow, "listen": listen}[args.mode](args)


if __name__ == "__main__":
    main()
