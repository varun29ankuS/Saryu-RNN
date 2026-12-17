"""Does the trained Saryu model USE its transport? A measure-intervene study (no retraining).

Saryu's recurrence is parallel transport: every token supplies T_t = H_2 H_1, H_i = I - beta_i u_i u_i^T,
per head, and the state is the transport of the path so far (docs/memory_geometry.md). Our claim is that
this curved, token-dependent transport is what makes the model work. Grover & Bourgerie (KTH, ECCV 2026,
"Do Sheaf Neural Networks Use Holonomy?") show why that needs testing: in sheaf networks the learned
transport grows with training and a trained model degrades when it is removed, yet models trained
without it do as well. This script runs their first two steps on the launch model.

MEASURE, per layer, on held-out enwik8:
  beta         reflection strength, 0 (identity) .. 2 (pure reflection)
  |T - I|_F    how far each token's transport is from doing nothing
  [T_t, T_t+1] how much two consecutive transports fail to commute, i.e. how much ORDER matters
INTERVENE, freeze every weight, change only the transports, re-score bits per character:
  identity     beta = 0 everywhere: the state only decays and accumulates, no transport
  shuffle      each sequence's (u, beta) permuted in time: the right transports, wrong tokens
  random_axes  u replaced by random unit vectors, beta kept: right strengths, wrong directions
  mean_beta    beta replaced by the layer's mean beta, directions kept: strength not token-dependent
  constant     one fixed transport per sequence and head (the time-average): content-independent
  identity@k   identity in layer k only
The CONTROL (train with identity transports from the start) needs a GPU run and is not done here.

    python evidence/holonomy_intervene.py [checkpoints/saryu_launch_plain_40k.pt]
Environment: EVAL_LENS (512,2048), EVAL_WINDOWS (64), THREADS (8)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from saryu.model import SaryuV3Block, load_checkpoint  # noqa: E402
import rescore  # noqa: E402  (the corrected protocol: same positions at every length, last 128 scored)

torch.set_num_threads(int(os.environ.get('THREADS', 8)))
rescore.DEV = 'cpu'                     # measurement tensors live on the CPU; keep the model there too
EVAL_LENS = [int(x) for x in os.environ.get('EVAL_LENS', '512,2048').split(',')]
STATE = {'mode': 'learned', 'layer': None, 'measure': None}
ORIG_MIX = SaryuV3Block.mix


def patched_mix(self, z, ve=None, gate_lb=None, dur=None):
    u, beta, a, b = ORIG_MIX(self, z, ve, gate_lb, dur)
    k = self._layer_idx
    if STATE['measure'] is not None:
        STATE['measure'].setdefault(k, []).append((u.detach(), beta.detach()))
    mode = STATE['mode']
    if mode == 'learned' or (STATE['layer'] is not None and STATE['layer'] != k):
        return u, beta, a, b
    B, L = u.shape[:2]
    g = torch.Generator(device=u.device).manual_seed(1000 + k)
    if mode == 'identity':
        beta = torch.zeros_like(beta)
    elif mode == 'shuffle':
        perm = torch.stack([torch.randperm(L, generator=g) for _ in range(B)]).to(u.device)
        u = torch.gather(u, 1, perm[:, :, None, None, None].expand_as(u))
        beta = torch.gather(beta, 1, perm[:, :, None, None].expand_as(beta))
    elif mode == 'random_axes':
        u = F.normalize(torch.randn(u.shape, generator=g).to(u), dim=-1)
    elif mode == 'mean_beta':
        beta = torch.full_like(beta, self._mean_beta)
    elif mode == 'constant':
        u = F.normalize(u.mean(1, keepdim=True), dim=-1).expand_as(u)
        beta = beta.mean(1, keepdim=True).expand_as(beta)
    else:
        raise ValueError(mode)
    return u, beta, a, b


def transports(u, beta):
    """u [N, nh, dh], beta [N, nh] -> T [N, dh, dh], T = H_{nh-1} ... H_0 (the kernel's order)."""
    N, nh, dh = u.shape
    T = torch.eye(dh).expand(N, dh, dh).clone()
    for i in range(nh):
        Hi = torch.eye(dh) - beta[:, i, None, None] * u[:, i, :, None] * u[:, i, None, :]
        T = Hi @ T
    return T


@torch.no_grad()
def measure(model, va, ends):
    STATE['measure'] = {}
    L = 512
    x = torch.stack([va[e - L:e] for e in ends[:8]])
    model(x)
    rows = {}
    for k, recs in sorted(STATE['measure'].items()):
        u, beta = recs[0]                                   # [B, L, H, nh, dh], [B, L, H, nh]
        B, L_, H, nh, dh = u.shape
        ub = u[:, :-1].reshape(-1, nh, dh)
        bb = beta[:, :-1].reshape(-1, nh)
        un = u[:, 1:].reshape(-1, nh, dh)
        bn = beta[:, 1:].reshape(-1, nh)
        idx = torch.randperm(ub.shape[0], generator=torch.Generator().manual_seed(k))[:4096]
        T1, T2 = transports(ub[idx], bb[idx]), transports(un[idx], bn[idx])
        eye = torch.eye(dh)
        rows[k] = dict(
            beta_mean=round(beta.mean().item(), 3),
            beta_near_reflection=round((beta > 1.5).float().mean().item(), 3),
            beta_near_identity=round((beta < 0.1).float().mean().item(), 3),
            T_minus_I=round((T1 - eye).flatten(1).norm(dim=1).mean().item(), 3),
            commutator=round((T1 @ T2 - T2 @ T1).flatten(1).norm(dim=1).mean().item(), 3),
            beta_token_std=round(beta.std(1).mean().item(), 3))
    STATE['measure'] = None
    return rows


def score(model, va, ends, mode, layer=None, lens=None):
    STATE['mode'], STATE['layer'] = mode, layer
    out = {}
    for L in lens or EVAL_LENS:
        t0 = time.time()
        out[L] = round(rescore.bpc_at(model, va, L, ends), 4)
        print(f'    {mode:<12} layer={layer if layer is not None else "all"}  bpc@{L:<5} {out[L]:.4f}'
              f'  ({time.time() - t0:.0f}s)', flush=True)
    STATE['mode'], STATE['layer'] = 'learned', None
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'checkpoints', 'saryu_launch_plain_40k.pt')
    data, V = rescore.load()
    va = data[int(0.95 * len(data)):]
    model, ck = load_checkpoint(path)
    model.eval()
    blocks = [m for m in model.modules() if isinstance(m, SaryuV3Block)]
    for i, blk in enumerate(blocks):
        blk._layer_idx = i
    SaryuV3Block.mix = patched_mix
    ends = rescore.eval_ends(va)
    print(f'{os.path.basename(path)}: {len(blocks)} Saryu layers, H={blocks[0].H} heads, '
          f'nh={blocks[0].nh} reflections, dh={blocks[0].dh}', flush=True)

    print('MEASURE (512-character windows, 8 of them)', flush=True)
    meas = measure(model, va, ends)
    for k, r in meas.items():
        print(f'  layer {k}: {r}', flush=True)
        blocks[k]._mean_beta = r['beta_mean']

    print('INTERVENE', flush=True)
    res = {'learned': score(model, va, ends, 'learned')}
    for mode in ('identity', 'shuffle', 'random_axes', 'mean_beta', 'constant'):
        res[mode] = score(model, va, ends, mode)
    per_layer = {k: score(model, va, ends, 'identity', layer=k, lens=[512])[512] for k in range(len(blocks))}

    out = dict(checkpoint=os.path.basename(path), measure=meas, bpc=res, identity_per_layer_bpc512=per_layer)
    os.makedirs(os.path.join(ROOT, 'evidence', 'results'), exist_ok=True)
    with open(os.path.join(ROOT, 'evidence', 'results', 'holonomy_intervene.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('SAVED evidence/results/holonomy_intervene.json', flush=True)


if __name__ == '__main__':
    main()
