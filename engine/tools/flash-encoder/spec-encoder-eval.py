"""Score a community audio-to-latent encoder against D0's refined latents and E1 (HOTSTEP-1541).

The encoder's own code and weights are paths on the command line; nothing of theirs lives in this repo.

  python spec-encoder-eval.py --source S --decoder-assets A --encoder-code DIR --encoder-weights W \\
      --d0 <folder with e0-l2, e1-l2, real> [--album <folder with audio/, latents/, refine.json> --songs a01,a02]

Clips: the 20 real L2 clips, scored as D0 scores them (mel SNR of the decoded latent against the clip, in the frozen
decoder), once with the encoder alone and once with its closed-loop pass (the frozen decoder fed back in).
Songs: whole album songs against the album's refined latents (refine.json holds that SNR and the refine time).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from codec import CHANNELS, SAMPLES_PER_FRAME, Decoder, SpectralMetrics  # noqa: E402
from data import read_corpus_audio  # noqa: E402
from prepare_album import song_snr  # noqa: E402


class Tap(torch.nn.Module):
    """The frozen upstream SpecDecoder as the encoder's closed loop wants it: z -> (left, right) spectra."""
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, z):
        left, right = self.decoder.spectra(z.float())
        return left, right


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--decoder-assets", type=Path, required=True)
    ap.add_argument("--encoder-code", type=Path, required=True, help="folder holding ace_spec_encoder_v2.py")
    ap.add_argument("--encoder-weights", type=Path, required=True)
    ap.add_argument("--d0", type=Path, required=True)
    ap.add_argument("--album", type=Path)
    ap.add_argument("--songs", default="")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    sys.path.insert(0, str(a.encoder_code))
    from ace_spec_encoder_v2 import AceSpecEncoderV2

    enc = AceSpecEncoderV2.from_pretrained(str(a.encoder_weights), device=dev)
    decoder = Decoder(a.source, a.decoder_assets, dev)
    metrics = SpectralMetrics().to(dev)
    tap = Tap(decoder)

    def snr(latent, audio):  # latent [T,128] on cpu or gpu, audio [2,N]
        with torch.no_grad():
            out = decoder(latent.to(dev)[None].float())
            return metrics.snr(metrics.mel(metrics.spectra(out)), metrics.mel(metrics.spectra(audio[None].to(dev)))).item()

    e0 = {c["id"]: c for c in json.loads((a.d0 / "e0-l2/metrics.json").read_text())["clips"]}
    e1 = {c["id"]: c for c in json.loads((a.d0 / "e1-l2/metrics.json").read_text())["clips"]}
    rows = []
    for clip, ref in e0.items():
        audio = read_corpus_audio(a.d0 / "real/audio" / (clip + ".wav"), 0, ref["frames"])
        refined = torch.from_numpy(np.fromfile(a.d0 / "e0-l2/pairs" / (clip + ".reference"), dtype="<f4").reshape(-1, CHANNELS))
        row = {"id": clip, "e0": ref["encoder_mel_snr_db"], "e1": e1[clip]["encoder_mel_snr_db"], "refined": ref["refined_mel_snr_db"]}
        for name, loop in (("open", None), ("closed", tap)):
            wav = audio.to(dev)
            latent, sec = timed(lambda: enc.encode_track(wav, spec_decoder=loop, device=dev))
            row[name] = snr(latent, audio)
            row[name + "_sec"] = sec
            row[name + "_nmse_vs_refined"] = float((latent - refined).square().sum() / refined.square().sum())
        rows.append(row)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "id"}
    summary["within_1db_of_refined_open"] = sum(r["open"] >= r["refined"] - 1 for r in rows)
    summary["within_1db_of_refined_closed"] = sum(r["closed"] >= r["refined"] - 1 for r in rows)
    out = {"clips": rows, "mean": summary, "songs": []}

    for sid in [s for s in a.songs.split(",") if s]:
        audio = read_corpus_audio(a.album / "audio" / (sid + ".wav"), 0, json.loads((a.album / "refine.json").read_text())[sid]["frames"])
        info = json.loads((a.album / "refine.json").read_text())[sid]
        row = {"id": sid, "frames": info["frames"], "audio_sec": info["frames"] / 25, "refine_snr": info["refined_mel_snr_db"],
               "refine_sec": info["refine_seconds"], "e1_snr": info["encoder_mel_snr_db"]}
        for name, loop in (("open", None), ("closed", tap)):
            wav = audio.to(dev)
            latent, sec = timed(lambda: enc.encode_track(wav, spec_decoder=loop, device=dev))
            row[name] = song_snr(decoder, metrics, audio[None].to(dev), latent.to(dev)[None].float())
            row[name + "_sec"] = sec
        out["songs"].append(row)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
