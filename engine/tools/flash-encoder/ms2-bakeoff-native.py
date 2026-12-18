import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
spec = importlib.util.spec_from_file_location('bakeoff_eval', Path(__file__).with_name('ms2-bakeoff-eval.py'))
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description='Compare native and reference Roman encoders')
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--decoder', type=Path, required=True)
    args = parser.parse_args()
    root = args.work.resolve()
    ms2, AceSpecEncoderV2 = common.load_references(root)
    (root/'results').mkdir(exist_ok=True)
    decoder = ms2.load_decoder(args.decoder, 'cuda')
    roman = AceSpecEncoderV2.from_pretrained(root/'roman/ace_spec_encoder_v2.safetensors',device='cuda')
    rows = []
    for i in range(1,13):
        song = f'hold{i:02}'
        data, rate = sf.read(root/'holdout/audio'/f'{song}.wav',dtype='float32',always_2d=True)
        truth = np.load(root/'holdout/latents'/f'{song}.npy')
        native = np.load(root/'native/latents'/f'a{i:02}.npy')
        assert native.shape == truth.shape
        ref = roman.encode_track(torch.from_numpy(data.T.copy()).cuda(),device='cuda')
        cos = float(F.cosine_similarity(torch.from_numpy(native).flatten(),ref.flatten(),dim=0))
        y = ms2.decode(decoder,torch.from_numpy(native).cuda()).T.cpu().numpy()
        true_audio = ms2.decode(decoder,torch.from_numpy(truth).cuda()).T.cpu().numpy()
        row = dict(id=song,encoder='ggml',reference_cosine=cos,
                   latent_error=float(np.mean((native-truth)**2)/np.mean(np.var(truth,axis=0))),
                   frame_cosine=float(F.cosine_similarity(torch.from_numpy(native),torch.from_numpy(truth),dim=-1).mean()))
        row.update(common.audio_metrics(data,y))
        row['true_decode_snr_db'] = common.audio_metrics(data,true_audio)['wave_snr_db']
        rows.append(row)
        (root/'results/native-metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
        print(json.dumps(row),flush=True)
main()
