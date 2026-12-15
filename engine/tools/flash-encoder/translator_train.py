"""Train a YuE2-to-Flash latent translator from paired frame-major arrays."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.conv = nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation)
        self.mix = nn.Conv1d(width, width, 1)

    def forward(self, x):
        return x + self.mix(F.gelu(self.conv(self.norm(x))))


class Translator(nn.Module):
    def __init__(self, width=768, depth=12):
        super().__init__()
        self.inp = nn.Conv1d(64, width, 3, padding=1)
        self.blocks = nn.Sequential(*(Block(width, (1, 2, 4, 8)[i % 4]) for i in range(depth)))
        self.out = nn.Sequential(nn.GroupNorm(8, width), nn.Conv1d(width, 128, 1))

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


def rows(path):
    result = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            row = json.loads(line)
            for key in ('yue', 'flash'):
                row[key] = str((path.parent / row[key]).resolve(strict=True))
            result.append(row)
    if not result or len({r['id'] for r in result}) != len(result):
        raise ValueError(f'Empty manifest or duplicate IDs: {path}')
    return result


def pair(row):
    yue = np.load(row['yue'], mmap_mode='r', allow_pickle=False)
    flash = np.load(row['flash'], mmap_mode='r', allow_pickle=False)
    if yue.ndim != 2 or flash.ndim != 2 or not len(flash) or yue.shape != (len(flash), 64) or flash.shape[1] != 128:
        raise ValueError(f"Unaligned [T,64]/[T,128] pair: {row['id']}")
    return yue, flash


def stats(train):
    """Training-only channel statistics, sampled evenly across each recording."""
    sums = [np.zeros(64), np.zeros(128)]
    squares = [np.zeros(64), np.zeros(128)]
    count = 0
    for row in train:
        x, y = pair(row)
        indices = np.linspace(0, len(x)-1, min(256, len(x)), dtype=int)
        for i, arr in enumerate((x, y)):
            sample = np.asarray(arr[indices], dtype=np.float64)
            if not np.isfinite(sample).all():
                raise ValueError(f"Non-finite training pair: {row['id']}")
            sums[i] += sample.sum(axis=0)
            squares[i] += (sample * sample).sum(axis=0)
        count += len(indices)
    mean = [value / count for value in sums]
    std = [np.maximum(squares[i] / count - mean[i] ** 2, 1e-8) ** 0.5 for i in range(2)]
    return [torch.tensor(v, dtype=torch.float32)[None, :, None] for v in (mean[0], std[0], mean[1], std[1])]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('train', 'holdout', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--real', type=Path, help='additional real-audio pairs, sampled on alternating steps')
    p.add_argument('--init', type=Path, help='initialize a new mixed-data run from a corpus checkpoint')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--save-every', type=int, default=200)
    p.add_argument('--frames', type=int, default=256)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--width', type=int, default=768)
    p.add_argument('--depth', type=int, default=12)
    p.add_argument('--seed', type=int, default=1591)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if min(a.steps, a.save_every, a.frames, a.batch, a.width, a.depth) < 1 or a.width % 8 or a.lr <= 0:
        p.error('positive dimensions, steps and learning rate required; width must be divisible by eight')
    if a.resume and a.init:
        p.error('--resume and --init are mutually exclusive')
    if not a.resume and a.out.exists():
        raise FileExistsError(a.out)
    train, held = rows(a.train), rows(a.holdout)
    real = rows(a.real) if a.real else []
    if {r['id'] for r in train + real} & {r['id'] for r in held}:
        raise ValueError('Holdout IDs overlap training')
    if {r['yue'] for r in train + real} & {r['yue'] for r in held}:
        raise ValueError('Holdout inputs overlap training')
    if {r['flash'] for r in train + real} & {r['flash'] for r in held}:
        raise ValueError('Holdout targets overlap training')
    recipe = {'train': sha(a.train), 'holdout': sha(a.holdout), 'real': sha(a.real) if a.real else None,
              'width': a.width, 'depth': a.depth, 'frames': a.frames, 'batch': a.batch,
              'lr': a.lr, 'seed': a.seed}
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    device = torch.device(a.device)
    model = Translator(a.width, a.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    offset = 0
    if a.resume or a.init:
        state = torch.load(a.out if a.resume else a.init, map_location='cpu', weights_only=True)
        if a.resume and state['recipe'] != recipe:
            raise ValueError('Resume requires the original recipe and manifests')
        if a.init and (state['recipe']['train'] != recipe['train'] or state['recipe']['holdout'] != recipe['holdout']):
            raise ValueError('Fine-tuning must preserve corpus and holdout manifests')
        if state['recipe']['width'] != a.width or state['recipe']['depth'] != a.depth:
            raise ValueError('Checkpoint architecture differs')
        model.load_state_dict(state['model'])
        norms = [v.to(device) for v in state['norms']]
        if a.resume:
            opt.load_state_dict(state['optimizer'])
            offset = state['step']
    else:
        norms = [v.to(device) for v in stats(train)]
    xm, xs, ym, ys = norms
    for step in range(offset, a.steps):
        rng = random.Random(a.seed + step)
        source = real if real and step % 2 else train
        batch_x, batch_y = [], []
        for _ in range(a.batch):
            x, y = pair(rng.choice(source))
            if len(x) < a.frames:
                raise ValueError('Pair shorter than training crop')
            start = rng.randrange(len(x) - a.frames + 1)
            batch_x.append(np.array(x[start:start+a.frames], dtype=np.float32))
            batch_y.append(np.array(y[start:start+a.frames], dtype=np.float32))
        x = torch.from_numpy(np.stack(batch_x)).to(device).transpose(1, 2)
        y = torch.from_numpy(np.stack(batch_y)).to(device).transpose(1, 2)
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError('Non-finite training data')
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            prediction = model((x-xm)/xs)
        target = (y-ym)/ys
        loss = F.l1_loss(prediction.float(), target) + F.mse_loss(prediction.float(), target)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        loss.backward()
        opt.step()
        if (step+1) % a.save_every == 0 or step+1 == a.steps:
            holdout_loss = None
            if step + 1 == a.steps:
                metrics = []
                model.eval()
                with torch.no_grad():
                    for record in held:
                        hx, hy = pair(record)
                        if len(hx) < a.frames:
                            raise ValueError(f"Holdout pair too short: {record['id']}")
                        start = (len(hx)-a.frames) // 2
                        hx = torch.from_numpy(np.array(hx[start:start+a.frames], dtype=np.float32)).to(device).T[None]
                        hy = torch.from_numpy(np.array(hy[start:start+a.frames], dtype=np.float32)).to(device).T[None]
                        prediction = model((hx-xm)/xs).float()
                        target = (hy-ym)/ys
                        metrics.append((F.l1_loss(prediction, target) + F.mse_loss(prediction, target)).item())
                model.train()
                holdout_loss = sum(metrics) / len(metrics)
                if not np.isfinite(holdout_loss):
                    raise ValueError('Non-finite holdout loss')
            a.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = a.out.with_suffix(a.out.suffix + '.tmp')
            torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'norms': [v.cpu() for v in norms],
                        'recipe': recipe, 'step': step+1, 'holdout_loss': holdout_loss}, tmp)
            tmp.replace(a.out)
            print(json.dumps({'step': step+1, 'loss': loss.item(), 'holdout_loss': holdout_loss}), flush=True)


if __name__ == '__main__':
    main()
