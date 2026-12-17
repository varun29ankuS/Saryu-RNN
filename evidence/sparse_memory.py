"""SPARSE STATE EXPANSION: A BIGGER MEMORY AT THE SAME COST PER TOKEN?

Sparse Delta Memory (arXiv 2607.07386), Sparse State Expansion (2507.16577) and Mixture-of-Memories
(Du et al. 2025) grow a linear RNN's state by giving it MANY memories and letting each token write
to (and read from) only a few, chosen by a learned router: the state grows, the work per token does
not. Saryu's memory arm lost the launch on step cost, not on what it learned (ctx512_memory.txt), so
this is the direction that addresses its actual problem.

CELL: evidence/delta_reference.py's DeltaNetRef, the reference-faithful delta rule (per-head
S <- S + b (v - S k) k^T, read S q, silu + short conv on q/k/v, L2-normalised q/k, beta in (0, 2),
per-head RMSNorm on the read), which solves 4-pair MQAR at 1.000. The sparse arms keep S copies of
that memory per head; a router Linear(d, S) per head picks the top-1 copy for each token: only that
copy is written, and the read is the router-weighted read of the selected copy (the router learns
through that weight).

ARMS (H=4 heads; state = floats in all memories):
  dense16   1 memory of 16x16 per head                  1,024 floats   1x work per token
  dense32   1 memory of 32x32 per head                  4,096 floats   ~4x
  sparse4   4 routed memories of 16x16, top-1           4,096 floats   ~1x (one memory touched)
  sparse8   8 routed memories of 16x16, top-1           8,192 floats   ~1x
TASK: MQAR as delta_reference.py (2 layers, d=128), with NPAIRS in {8, 16, 32} and 256 entities.

REGISTERED PREDICTION, before running: at 8 pairs every arm is near its ceiling; at 16 and 32
dense16 falls off; sparse4 recovers most of what dense32 gains at a quarter of its per-token work;
sparse8 beats both. FALSIFIER: sparse4 no better than dense16 at 32 pairs -- the router does not learn
to spread keys over the memories, and extra memories go unused.

    python evidence/sparse_memory.py   Environment: ARMS, PAIRS ('8,16,32'), STEPS (6000), SEEDS (2),
                                       LR (3e-3), THREADS
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta_reference import ShortConvolution  # noqa: E402

ARMS = os.environ.get('ARMS', 'dense16,dense32,sparse4,sparse8').split(',')
PAIRS = [int(p) for p in os.environ.get('PAIRS', '8,16,32').split(',')]
STEPS, SEEDS = int(os.environ.get('STEPS', 6000)), int(os.environ.get('SEEDS', 2))
LR = float(os.environ.get('LR', 3e-3))
D, HEADS, BS, GAP, NENT = 128, 4, 32, 4, 256
SEP = NENT
OUT = os.environ.get('OUT', '/kaggle/working' if os.path.exists('/kaggle') else '.')
torch.set_num_threads(int(os.environ.get('THREADS', 4)))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
ARM = {'dense16': (16, 1), 'dense32': (32, 1), 'sparse4': (16, 4), 'sparse8': (16, 8)}


class SparseDelta(nn.Module):
    """DeltaNetRef with n_mem routed copies of the memory per head (n_mem = 1: DeltaNetRef)."""

    def __init__(self, d, heads, dk, n_mem):
        super().__init__()
        self.h, self.dk, self.n = heads, dk, n_mem
        inner = heads * dk
        self.ln = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, inner, bias=False)
        self.k_proj = nn.Linear(d, inner, bias=False)
        self.v_proj = nn.Linear(d, inner, bias=False)
        self.q_conv, self.k_conv, self.v_conv = (ShortConvolution(inner) for _ in range(3))
        self.b_proj = nn.Linear(d, heads)
        self.router = nn.Linear(d, heads * n_mem) if n_mem > 1 else None
        self.o_norm = nn.RMSNorm(dk)
        self.o_proj = nn.Linear(inner, d, bias=False)

    def forward(self, x):
        z = self.ln(x)
        B, L, _ = z.shape
        q = F.silu(self.q_conv(self.q_proj(z)))
        k = F.silu(self.k_conv(self.k_proj(z)))
        v = F.silu(self.v_conv(self.v_proj(z)))
        q, k, v = (t.view(B, L, self.h, self.dk) for t in (q, k, v))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta = 2.0 * torch.sigmoid(self.b_proj(z))                   # (0, 2): negative eigenvalues
        if self.router is not None:
            logits = self.router(z).view(B, L, self.h, self.n)
            pick = logits.argmax(-1)                                  # [B, L, H] top-1 memory
            w = torch.softmax(logits, -1).gather(-1, pick[..., None])[..., 0]   # its weight
        S = torch.zeros(B, self.h, self.n, self.dk, self.dk, device=z.device, dtype=z.dtype)
        outs = []
        for t in range(L):
            kt, vt, qt, bt = k[:, t], v[:, t], q[:, t], beta[:, t][..., None]
            if self.router is None:
                sel = torch.zeros(B, self.h, dtype=torch.long, device=z.device)
            else:
                sel = pick[:, t]
            onehot = F.one_hot(sel, self.n).to(z.dtype)[..., None, None]         # [B,H,n,1,1]
            Sk = torch.einsum('bhnvk,bhk->bhnv', S, kt)
            upd = torch.einsum('bhnv,bhk->bhnvk', bt[..., None] * (vt[:, :, None] - Sk), kt)
            S = S + onehot * upd                                       # only the selected memory
            read = torch.einsum('bhnvk,bhk->bhnv', S, qt)
            r = (onehot[..., 0] * read).sum(2)                          # the selected memory's read
            if self.router is not None:
                r = r * w[:, t][..., None]                              # router learns through this
            outs.append(r)
        o = self.o_norm(torch.stack(outs, 1))
        return self.o_proj(o.reshape(B, L, self.h * self.dk))


class Net(nn.Module):
    def __init__(self, vocab, dk, n_mem, nl=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.cells = nn.ModuleList([SparseDelta(D, HEADS, dk, n_mem) for _ in range(nl)])
        self.ffns = nn.ModuleList([nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D), nn.GELU(),
                                                 nn.Linear(2 * D, D)) for _ in range(nl)])
        self.lnf, self.head = nn.LayerNorm(D), nn.Linear(D, vocab)

    def forward(self, x):
        h = self.emb(x)
        for c, f in zip(self.cells, self.ffns):
            h = h + c(h)
            h = h + f(h)
        return self.head(self.lnf(h))


def make(rng, n):
    ent = rng.choice(NENT, size=2 * n, replace=False)
    ks, vs = ent[:n], ent[n:]
    rest = np.setdiff1d(np.arange(NENT), ent)
    s = []
    for a, b in zip(ks, vs):
        s += [int(a), int(b)]
    s += [int(x) for x in rng.choice(rest, size=GAP, replace=True)]
    i = int(rng.integers(0, n))
    return s + [SEP, int(ks[i])], int(vs[i])


def batch(rng, n):
    o = [make(rng, n) for _ in range(BS)]
    return torch.tensor([a for a, _ in o]).to(dev), torch.tensor([b for _, b in o]).to(dev)


def train(arm, npairs, seed):
    dk, n_mem = ARM[arm]
    torch.manual_seed(seed)
    m = Net(NENT + 2, dk, n_mem).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(1000 + seed)
    best, t0 = 0.0, time.time()
    for s in range(STEPS):
        x, y = batch(rng, npairs)
        loss = F.cross_entropy(m(x)[:, -1], y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if (s + 1) % 500 == 0:
            m.eval()
            with torch.no_grad():
                ev = np.random.default_rng(7)
                acc = np.mean([float((m(xx)[:, -1].argmax(-1) == yy).float().mean())
                               for xx, yy in (batch(ev, npairs) for _ in range(4))])
            m.train()
            best = max(best, acc)
    state = HEADS * n_mem * dk * dk * 2            # both layers
    return dict(arm=arm, pairs=npairs, seed=seed, best=round(best, 4), state_floats=state,
                params=sum(p.numel() for p in m.parameters()), seconds=round(time.time() - t0))


def main():
    print(f'{dev} | arms {ARMS} | pairs {PAIRS} | {STEPS} steps, {SEEDS} seeds, lr {LR}', flush=True)
    rows = []
    for npairs in PAIRS:
        for arm in ARMS:
            for seed in range(SEEDS):
                r = train(arm, npairs, seed)
                rows.append(r)
                print('RESULT ' + json.dumps(r), flush=True)
                with open(os.path.join(OUT, 'sparse_memory_result.json'), 'w') as f:
                    json.dump(rows, f, indent=1)
    print(f'\n{"pairs":>5} ' + ' '.join(f'{a:>16}' for a in ARMS))
    for npairs in PAIRS:
        cells = []
        for a in ARMS:
            b = [r['best'] for r in rows if r['arm'] == a and r['pairs'] == npairs]
            cells.append(f'{np.mean(b):.3f} ({min(b):.2f}-{max(b):.2f})')
        print(f'{npairs:>5} ' + ' '.join(f'{c:>16}' for c in cells))


if __name__ == '__main__':
    main()
