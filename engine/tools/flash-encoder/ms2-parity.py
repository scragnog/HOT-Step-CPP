"""Gate the native MS2 encoder (flash/flash-ms2-encoder.h) against the PyTorch reference.

Inputs: a folder of stereo 48 kHz WAVs with their true latents (<stem>.wav in --audio, <stem>.npy in --truth), and
two `ace-train flash-prepare` outputs over the same files in the same order: --native-full (MS2) and --native-trunk
(MS2 with --no-bass-patch). The reference runs on the CPU in f32 with the same windows (encode(): 96 frames,
16 of context); its CUDA bf16 run is printed beside each gate as the yardstick.

Gates per clip:
  1. trunk cosine (patch off on both sides) >= .9995;
  2. patch delta: energy(d_ref) / energy(d_ours - d_ref) >= 20 dB, d = full - trunk;
  3. means over clips: latent error <= .033, bass error <= .05 st; decoded SNR per clip no more than 0.3 dB
     below the reference's (ms2-bakeoff-eval.py formulas).

    python engine/tools/flash-encoder/ms2-parity.py --reference <dir holding ms2_latent_encoder/>
        --weights ms2_latent_encoder.safetensors --decoder <Flash decoder folder> --audio <dir> --truth <dir>
        --native-full <prepare out> --native-trunk <prepare out> --out results.json
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location('bakeoff_eval', Path(__file__).with_name('ms2-bakeoff-eval.py'))
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)


@torch.inference_mode()
def encode_both(enc, audio, window=96, context=16):
    """encode() with and without the bass patch in one pass: (trunk, full), each [frames, 128] on the CPU."""
    t = audio.shape[-1] // 1920
    trunk, full = [], []
    for s in range(0, t, window):
        a, e = max(0, s - context), min(t, s + window + context)
        x = audio[None, :, a * 1920:e * 1920]
        z = enc.trunk(x)
        c = enc.correct(z, enc.patch_features(x, z))
        keep = slice(s - a, s - a + min(window, t - s))
        trunk.append(z[0, keep].float().cpu())
        full.append(c[0, keep].float().cpu())
    return torch.cat(trunk), torch.cat(full)


def cosine(a, b):
    return float(F.cosine_similarity(torch.as_tensor(a).flatten().double(), torch.as_tensor(b).flatten().double(), dim=0))


def delta_snr(ref_trunk, ref_full, trunk, full):
    d_ref = np.asarray(ref_full, np.float64) - np.asarray(ref_trunk, np.float64)
    d = np.asarray(full, np.float64) - np.asarray(trunk, np.float64)
    return float(10 * np.log10(np.sum(d_ref ** 2) / max(np.sum((d - d_ref) ** 2), 1e-30)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('reference', 'weights', 'decoder', 'audio', 'truth', 'native-full', 'native-trunk', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(16)
    sys.path.insert(0, str(args.reference))
    import ms2_latent_encoder as ms2

    decoder_cpu = ms2.load_decoder(args.decoder, 'cpu')
    decoder_gpu = ms2.load_decoder(args.decoder, 'cuda')
    enc_cpu = ms2.load(str(args.weights), decoder_cpu, 'cpu')
    enc_gpu = ms2.load(str(args.weights), decoder_gpu, 'cuda')
    rows = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {r['id'] for r in rows}
    for i, path in enumerate(sorted(args.audio.glob('*.wav')), 1):
        if path.stem in done:
            continue
        data, rate = sf.read(path, dtype='float32', always_2d=True)
        assert rate == 48000 and data.shape[1] == 2
        data = data[:len(data) // 1920 * 1920]
        x = torch.from_numpy(data.T.copy())
        truth = np.load(args.truth / f'{path.stem}.npy')
        native_full = np.load(args.native_full / 'latents' / f'a{i:02}.npy')
        native_trunk = np.load(args.native_trunk / 'latents' / f'a{i:02}.npy')
        ref_trunk, ref_full = (z.numpy() for z in encode_both(enc_cpu, x))
        bf_trunk, bf_full = (z.numpy() for z in encode_both(enc_gpu, x.cuda()))
        assert native_full.shape == ref_full.shape == truth.shape
        decode = lambda z: ms2.decode(decoder_gpu, torch.from_numpy(z).cuda()).T.cpu().numpy()[:len(data)]
        ref_audio, ours_audio = common.audio_metrics(data, decode(ref_full)), common.audio_metrics(data, decode(native_full))
        var = np.mean(np.var(truth, axis=0))
        row = dict(id=path.stem,
                   trunk_cosine=cosine(native_trunk, ref_trunk), trunk_cosine_bf16=cosine(bf_trunk, ref_trunk),
                   delta_snr_db=delta_snr(ref_trunk, ref_full, native_trunk, native_full),
                   delta_snr_db_bf16=delta_snr(ref_trunk, ref_full, bf_trunk, bf_full),
                   full_cosine=cosine(native_full, ref_full),
                   latent_error=float(np.mean((native_full - truth) ** 2) / var),
                   latent_error_ref=float(np.mean((ref_full - truth) ** 2) / var),
                   wave_snr_db=ours_audio['wave_snr_db'], wave_snr_db_ref=ref_audio['wave_snr_db'],
                   bass_semitones=ours_audio['bass_semitones'], bass_semitones_ref=ref_audio['bass_semitones'])
        row['gate1'] = row['trunk_cosine'] >= .9995
        row['gate2'] = row['delta_snr_db'] >= 20
        row['gate3_snr'] = row['wave_snr_db'] >= row['wave_snr_db_ref'] - 0.3
        rows.append(row)
        args.out.write_text(json.dumps(rows, indent=2), encoding='utf8')
        print(json.dumps(row), flush=True)
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    summary = dict(clips=len(rows), latent_error=mean('latent_error'), latent_error_ref=mean('latent_error_ref'),
                   bass_semitones=mean('bass_semitones'), bass_semitones_ref=mean('bass_semitones_ref'),
                   wave_snr_db=mean('wave_snr_db'), wave_snr_db_ref=mean('wave_snr_db_ref'),
                   min_trunk_cosine=min(r['trunk_cosine'] for r in rows),
                   min_delta_snr_db=min(r['delta_snr_db'] for r in rows))
    summary['pass'] = (all(r['gate1'] and r['gate2'] and r['gate3_snr'] for r in rows)
                       and summary['latent_error'] <= .033 and summary['bass_semitones'] <= .05)
    print(json.dumps(summary), flush=True)
    return 0 if summary['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
