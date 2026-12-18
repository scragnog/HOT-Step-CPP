import argparse, json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
parser = argparse.ArgumentParser(description='Benchmark a reference encoder on hold01')
parser.add_argument('encoder', choices=['ms2', 'roman'])
parser.add_argument('--work', type=Path, required=True)
parser.add_argument('--decoder', type=Path, required=True)
args = parser.parse_args()
root = args.work.resolve()
sys.path[:0] = [str(root/'ms2'),str(root/'roman')]
import ms2_latent_encoder as ms2
from ace_spec_encoder_v2 import AceSpecEncoderV2
torch.set_num_threads(4)
name=args.encoder
audio,sr=sf.read(root/'holdout/audio/hold01.wav',dtype='float32',always_2d=True)
x=torch.from_numpy(audio.T.copy()).cuda()
torch.cuda.reset_peak_memory_stats()
if name == 'ms2':
    model=ms2.load(str(root/'ms2/ms2_latent_encoder.safetensors'),str(args.decoder),'cuda')
    encode=lambda:model.encode(x)
else:
    model=AceSpecEncoderV2.from_pretrained(root/'roman/ace_spec_encoder_v2.safetensors',device='cuda')
    encode=lambda:model.encode_track(x,device='cuda')
with torch.inference_mode():
    encode(); torch.cuda.synchronize()
    times=[]
    for i in range(3):
        start=time.perf_counter(); encode(); torch.cuda.synchronize(); times.append(time.perf_counter()-start)
print(json.dumps(dict(encoder=name,seconds=times,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)),flush=True)
