import argparse, json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

DEVICE = 'cuda'

def load_references(root):
    sys.path[:0] = [str(root / 'ms2'), str(root / 'roman')]
    import ms2_latent_encoder as ms2
    from ace_spec_encoder_v2 import AceSpecEncoderV2
    return ms2, AceSpecEncoderV2
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def peak_frequency(audio):
    mid = audio.mean(axis=1)
    n = 48000
    spectra = []
    for start in range(0, len(mid) - n + 1, n // 2):
        spectra.append(abs(np.fft.rfft(mid[start:start+n] * np.hanning(n))) ** 2)
    spectrum = np.mean(spectra, axis=0)
    return int(np.argmax(spectrum[30:121])) + 30

def audio_metrics(ref, out):
    ref, out = ref.astype(np.float64), out.astype(np.float64)
    eps = 1e-30
    rms_ref, rms_out = np.sqrt(np.mean(ref**2)), np.sqrt(np.mean(out**2))
    snr = 10 * np.log10((np.sum(ref**2)+eps)/(np.sum((ref-out)**2)+eps))
    crest_ref = np.max(abs(ref))/(rms_ref+eps)
    crest_out = np.max(abs(out))/(rms_out+eps)
    bass = abs(12 * np.log2(peak_frequency(out) / peak_frequency(ref)))
    return dict(wave_snr_db=float(snr), bass_semitones=float(bass),
                rms_change_db=float(20*np.log10((rms_out+eps)/(rms_ref+eps))),
                crest_change_db=float(20*np.log10((crest_out+eps)/(crest_ref+eps))))

@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser(description='Compare MS2 and Roman reference encoders')
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--decoder', type=Path, required=True)
    args = parser.parse_args()
    ROOT = args.work.resolve()
    ms2, AceSpecEncoderV2 = load_references(ROOT)
    outdir = ROOT / 'results'
    outdir.mkdir(exist_ok=True)
    decoder = ms2.load_decoder(args.decoder, DEVICE)
    encoders = {
        'ms2': ms2.load(str(ROOT/'ms2/ms2_latent_encoder.safetensors'), decoder, DEVICE),
        'roman': AceSpecEncoderV2.from_pretrained(ROOT/'roman/ace_spec_encoder_v2.safetensors', device=DEVICE),
    }
    paths = sorted((ROOT/'holdout/audio').glob('*.wav')) + sorted((ROOT/'real').glob('*.wav'))
    results = []
    for path in paths:
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        assert rate == 48000 and audio.shape[1] == 2
        audio = audio[:len(audio)//1920*1920]
        x = torch.from_numpy(audio.T.copy()).to(DEVICE)
        truth_path = ROOT/'holdout/latents'/f'{path.stem}.npy'
        truth = np.load(truth_path) if truth_path.exists() else None
        for name, enc in encoders.items():
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            z = enc.encode(x) if name == 'ms2' else enc.encode_track(x, device=DEVICE)
            z = z.to(DEVICE).float()
            torch.cuda.synchronize(); elapsed = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated()/2**20
            y = ms2.decode(decoder, z).T.cpu().numpy()[:len(audio)]
            row = {'id':path.stem, 'encoder':name, 'encode_seconds':elapsed, 'peak_allocated_mib':peak}
            row.update(audio_metrics(audio, y))
            if truth is not None:
                latent = z.cpu().numpy()
                assert latent.shape == truth.shape, (latent.shape, truth.shape)
                row['latent_error'] = float(np.mean((latent-truth)**2) / np.mean(np.var(truth,axis=0)))
                row['frame_cosine'] = float(F.cosine_similarity(torch.from_numpy(latent), torch.from_numpy(truth), dim=-1).mean())
            else:
                sf.write(outdir/f'{path.stem}-{name}.wav', y, rate, subtype='FLOAT')
            results.append(row)
            (outdir/'metrics.json').write_text(json.dumps(results, indent=2),encoding='utf8')
            print(json.dumps(row), flush=True)

if __name__ == '__main__': run()
