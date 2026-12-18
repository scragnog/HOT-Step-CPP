"""Benchmark native preparation on the worker with and without the latent encoder."""
import argparse
import json
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
for name in ('work', 'ace-train', 'dataset', 'mert', 'head', 'registry', 'models'):
    parser.add_argument('--' + name, type=Path, required=True)
parser.add_argument('--encoder-id', default='flash-latent-encoder-roman-v2-f16')
args = parser.parse_args()
work = args.work.resolve()
base = [str(args.ace_train), 'flash-prepare', '--dataset', str(args.dataset),
        '--mert', str(args.mert), '--head', str(args.head)]
extra = ['--latent-encoder', args.encoder_id, '--model-registry', str(args.registry), '--models', str(args.models)]
for name, suffix in [('tokens-only', []), ('tokens-plus-encoder', extra)]:
    out = work / ('bench-' + name)
    log_path = work / ('bench-' + name + '.log')
    if out.exists() or log_path.exists():
        raise FileExistsError(out if out.exists() else log_path)
    with log_path.open('w', encoding='utf8') as log:
        start = time.monotonic()
        p = subprocess.Popen(base + ['--out', str(out)] + suffix, stdout=log, stderr=subprocess.STDOUT)
        peak = 0
        try:
            while p.poll() is None:
                if time.monotonic() - start > 600:
                    raise TimeoutError(name)
                result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                        capture_output=True, text=True, timeout=10, check=True)
                peak = max(peak, int(result.stdout.strip().splitlines()[0]))
                time.sleep(1)
        except BaseException:
            p.terminate()
            p.wait(timeout=10)
            raise
        elapsed = time.monotonic() - start
        if p.returncode:
            raise RuntimeError(f'{name}: exit {p.returncode}; see {log_path}')
    print(json.dumps(dict(name=name, seconds=elapsed, peak_gpu_mib=peak)), flush=True)
