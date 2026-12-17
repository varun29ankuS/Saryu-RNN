"""GROWTH, LOOPING AND THE BOUNDARY OPERATOR ON SARYU (after Chen, Vegesna, Dahal, Wilson 2026,
"How Model Growth, Recursion, and Boundary Operators Influence Scaling Exponents", arXiv 2609.19107).

Their family: a PRELUDE of blocks embeds the input into e, a CORE is applied in passes to a state h,
a CODA produces the output. The boundary operator BO(h, e) = Norm(h) + alpha e runs before every core
pass and before the coda. They report, for transformers, that BO alone is a 1.25x compute multiplier
at 1e20 FLOPs, and that GROWING the core during training (stacking copies of it after g steps) changes
the scaling exponent most -- untied copies best, tied copies (looping) close behind with fewer params.

Here the blocks are Saryu's (SaryuV3Block + SwiGLU, as in SaryuV3LM), on enwik8 characters, at EQUAL
TRAINING COMPUTE measured in block-steps (the cost of one block on one batch):
  base      8 blocks, every step                                     steps S
  bo        prelude 2 | core 4 | coda 2, BO before core and coda     steps S
  grow      prelude 2 | core 2 | coda 2 for the first third, then the core is copied (UNTIED) into a
            second pass: prelude 2 | core 2+2 | coda 2, BO between passes and before the coda
            -> 6 blocks for a third of the steps, 8 after: steps S * 8 / (6/3 + 8*2/3) = 1.09 S
  loopgrow  as grow, but the second pass REUSES the core (tied): same compute, fewer stored params
Each arm runs a WSD schedule over its own step count. Two seeds.

REGISTERED PREDICTION, before running: bo < base in bpc; grow and loopgrow < bo. The paper's gains
grow with scale, so at this size the effect may be small; anything inside the seed spread is a tie.

    python evidence/growth.py      Environment: D (512), CTX (512), BS (32), S (2400), LR (1e-3),
                                   SEEDS (2), ARMS ('base,bo,grow,loopgrow'), SEED0 (0)
"""
import copy
import glob
import io
import json
import math
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from saryu.model import SaryuV3Block, SwiGLU  # noqa: E402

D, CTX, BS = int(os.environ.get('D', 512)), int(os.environ.get('CTX', 512)), int(os.environ.get('BS', 32))
S, LR = int(os.environ.get('S', 2400)), float(os.environ.get('LR', 1e-3))
SEEDS, SEED0 = int(os.environ.get('SEEDS', 2)), int(os.environ.get('SEED0', 0))
ARMS = os.environ.get('ARMS', 'base,bo,grow,loopgrow').split(',')
OUT = os.environ.get('OUT', '/kaggle/working' if os.path.exists('/kaggle') else '.')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
T0 = time.time()


def log(msg):
    print(f'[{(time.time() - T0) / 60:6.1f} min] {msg}', flush=True)


def corpus():
    """enwik8 as code points, rare ones (< 100 occurrences) folded to 0 -- as scripts/train.py."""
    cands = glob.glob('/kaggle/input/**/enwik8', recursive=True)
    path = cands[0] if cands else os.environ.get('CORPUS', os.path.join(ROOT, 'corpus', 'enwik8'))
    if not os.path.exists(path):
        raw = urllib.request.urlopen('http://mattmahoney.net/dc/enwik8.zip', timeout=300).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            data = z.read('enwik8')
    else:
        data = open(path, 'rb').read()
    text = data.decode('utf-8', errors='ignore')
    if os.environ.get('CHARS'):
        text = text[:int(os.environ['CHARS'])]
    cps = np.frombuffer(text.encode('utf-32-le'), dtype=np.uint32)
    uniq, counts = np.unique(cps, return_counts=True)
    keep = np.sort(uniq[counts >= 100])
    pos = np.clip(np.searchsorted(keep, cps), 0, len(keep) - 1)
    ids = torch.tensor(np.where(keep[pos] == cps, pos + 1, 0).astype(np.int64))
    n = len(ids)
    return ids[:int(0.9 * n)], ids[int(0.95 * n):], len(keep) + 1


class Block(nn.Module):
    """One Saryu layer as SaryuV3LM stacks it: recurrent mixer, then SwiGLU, both residual."""

    def __init__(self, d):
        super().__init__()
        self.mix, self.ffn = SaryuV3Block(d, chunk=32), SwiGLU(d)

    def forward(self, x):
        x = x + self.mix(x)
        return x + self.ffn(x)


class Stack(nn.Module):
    """prelude | core passes | coda, with the boundary operator BO(h, e) = RMSNorm(h) + alpha e
    before every core pass and before the coda when `boundary` is on."""

    def __init__(self, vocab, d, prelude, core, coda, boundary):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.prelude = nn.ModuleList([Block(d) for _ in range(prelude)])
        self.cores = nn.ModuleList([nn.ModuleList([Block(d) for _ in range(core)])])   # one per pass
        self.passes = [0]                         # which stored core each pass runs (tied = repeats)
        self.coda = nn.ModuleList([Block(d) for _ in range(coda)])
        self.boundary = boundary
        self.alpha = nn.Parameter(torch.ones(())) if boundary else None
        self.lnf, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def bo(self, h, e):
        return F.rms_norm(h, (h.shape[-1],)) + self.alpha * e if self.boundary else h

    def forward(self, x):
        h = self.emb(x)
        for b in self.prelude:
            h = b(h)
        e = h
        for p in self.passes:
            h = self.bo(h, e)
            for b in self.cores[p]:
                h = b(h)
        h = self.bo(h, e)
        for b in self.coda:
            h = b(h)
        return self.head(self.lnf(h))

    def blocks_run(self):
        return len(self.prelude) + len(self.coda) + sum(len(self.cores[p]) for p in self.passes)

    def grow(self, tied):
        """Add a second core pass: a COPY of the core with its own weights, or the same core again."""
        if tied:
            self.passes.append(0)
        else:
            self.cores.append(copy.deepcopy(self.cores[0]))
            self.passes.append(len(self.cores) - 1)


def build(arm, vocab):
    if arm == 'base':
        return Stack(vocab, D, 0, 8, 0, False), None
    if arm == 'bo':
        return Stack(vocab, D, 2, 4, 2, True), None
    if arm in ('grow', 'loopgrow'):
        return Stack(vocab, D, 2, 2, 2, True), arm == 'loopgrow'
    raise ValueError(arm)


def run(arm, seed, train, val, vocab):
    torch.manual_seed(seed)
    m, tied = build(arm, vocab)
    m = m.to(dev)
    steps = S if tied is None else round(S * 8 / (6 / 3 + 8 * 2 / 3))
    grow_at = steps // 3 if tied is not None else None
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)

    def lr_at(s):                                  # WSD: warm up 5%, hold, decay the last 20%
        w, dcy = steps // 20, int(0.8 * steps)
        return LR * (min(1.0, (s + 1) / w) if s < dcy else max(0.0, (steps - s) / (steps - dcy)))
    rng = torch.Generator().manual_seed(1000 + seed)
    cost = 0
    for s in range(steps):
        if s == grow_at:
            m.grow(tied)
            opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)   # new params join
            log(f'{arm} seed {seed}: grew at step {s} -> {m.blocks_run()} blocks run')
        for g in opt.param_groups:
            g['lr'] = lr_at(s)
        i = torch.randint(0, len(train) - CTX - 1, (BS,), generator=rng)
        x = torch.stack([train[j:j + CTX] for j in i]).to(dev)
        y = torch.stack([train[j + 1:j + CTX + 1] for j in i]).to(dev)
        loss = F.cross_entropy(m(x).reshape(-1, vocab), y.reshape(-1)) + getattr(m, 'aux', 0)  # aux: evidence/straighten.py
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        cost += m.blocks_run()
        if (s + 1) % 400 == 0:
            log(f'{arm} seed {seed} step {s + 1}/{steps}: train bpc {float(loss) / math.log(2):.4f}')
    m.eval()
    g = torch.Generator().manual_seed(7)
    starts = torch.randint(0, len(val) - CTX - 1, (256,), generator=g)
    tot = 0.0
    with torch.no_grad():
        for k in range(0, 256, 32):
            x = torch.stack([val[j:j + CTX] for j in starts[k:k + 32]]).to(dev)
            y = torch.stack([val[j + 1:j + CTX + 1] for j in starts[k:k + 32]]).to(dev)
            tot += float(F.cross_entropy(m(x).reshape(-1, vocab), y.reshape(-1))) * 32
    bpc = tot / 256 / math.log(2)
    params = sum(p.numel() for p in m.parameters())
    return dict(arm=arm, seed=seed, bpc=bpc, steps=steps, block_steps=cost, params=params,
                minutes=round((time.time() - T0) / 60, 1))


def main():
    train, val, vocab = corpus()
    log(f'{dev} | train {len(train):,} val {len(val):,} chars | vocab {vocab} | d={D} ctx={CTX} bs={BS} S={S}')
    out = []
    for arm in ARMS:
        for seed in range(SEED0, SEED0 + SEEDS):
            r = run(arm, seed, train, val, vocab)
            out.append(r)
            log('RESULT ' + json.dumps(r))
            with open(os.path.join(OUT, 'growth_result.json'), 'w') as f:
                json.dump(out, f, indent=1)
    for arm in ARMS:
        rs = [r for r in out if r['arm'] == arm]
        seeds = ', '.join(f'{r["bpc"]:.4f}' for r in rs)
        log(f'{arm:>9}: bpc {np.mean([r["bpc"] for r in rs]):.4f} (seeds {seeds}) '
            f'| {rs[0]["params"] / 1e6:.1f}M params, {rs[0]["block_steps"]:,} block-steps')


if __name__ == '__main__':
    main()
