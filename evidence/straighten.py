"""TEMPORAL STRAIGHTENING ON SARYU'S HIDDEN STATES

Wang, Bounou, Zhou, Balestriero, Rudner, LeCun, Ren (2026), "Temporal Straightening for Latent
Planning" (arXiv 2603.12231): a curvature penalty on consecutive latent velocities,
L_curv = 1 - cos(v_t, v_{t+1}), v_t = z_{t+1} - z_t, added to a world model's prediction loss, makes
its latent trajectories locally straight and lifts goal-reaching success by 20-60 points. Here the
latent is Saryu's residual stream over characters, the prediction loss is next-character cross
entropy, and the question is whether straightening the stream helps a recurrent LM predict.

Same harness, data, steps, evaluation and seeds as evidence/growth.py (8 Saryu blocks, 23.7M params):
  base        no penalty (re-run here to measure its natural curvature)
  straight4   lambda * L_curv on the stream after block 4 of 8
  straightall lambda * L_curv averaged over the streams after every block
LAMBDA 0.1. Every arm reports eval bpc and the mean cosine between consecutive velocities after
block 4 and after block 8 (1 = straight, 0 = orthogonal turns).

REGISTERED PREDICTION, before running: no straightening arm beats base by more than the seed
spread (~0.005 bpc). Character-level next-token prediction needs sharp turns at word and markup
boundaries, so forcing smooth trajectories should cost a little, straightall more than straight4.
Base's natural cosine will be well below 1. A win on both seeds for either arm falsifies this.

    python evidence/straighten.py    Environment: as evidence/growth.py, ARMS ('base,straight4,straightall'),
                                     LAMBDA (0.1)
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('ARMS', 'base,straight4,straightall')
import growth as G  # noqa: E402  -- the same corpus, training loop and evaluation

LAMBDA = float(os.environ.get('LAMBDA', 0.1))
BUILT = []


def curvature(h):
    """Mean cosine between consecutive velocities of h [B, T, d]."""
    v = h[:, 1:] - h[:, :-1]
    return F.cosine_similarity(v[:, :-1], v[:, 1:], dim=-1).mean()


class Straight(G.Stack):
    def __init__(self, vocab, where):
        super().__init__(vocab, G.D, 0, 8, 0, False)
        self.where = where                        # None, 'mid' or 'all'
        self.aux = 0
        self.stats = {4: [], 8: []}

    def forward(self, x):
        h = self.emb(x)
        cos = []
        for k, b in enumerate(self.cores[0], 1):
            h = b(h)
            if self.where == 'all' or k in (4, 8):
                cos.append((k, curvature(h)))
        if self.training:
            use = [c for k, c in cos if self.where == 'all' or (self.where == 'mid' and k == 4)]
            self.aux = LAMBDA * (1 - torch.stack(use).mean()) if use else 0
        else:
            for k, c in cos:
                if k in self.stats:
                    self.stats[k].append(float(c))
        return self.head(self.lnf(h))


def build(arm, vocab):
    m = Straight(vocab, {'base': None, 'straight4': 'mid', 'straightall': 'all'}[arm])
    BUILT.append(m)
    return m, None


G.build = build


def main():
    train, val, vocab = G.corpus()
    G.log(f'{G.dev} | d={G.D} ctx={G.CTX} bs={G.BS} S={G.S} | lambda {LAMBDA} | arms {G.ARMS}')
    out = []
    for arm in G.ARMS:
        for seed in range(G.SEED0, G.SEED0 + G.SEEDS):
            r = G.run(arm, seed, train, val, vocab)
            st = BUILT[-1].stats
            r.update(cos_after_4=round(float(np.mean(st[4])), 4), cos_after_8=round(float(np.mean(st[8])), 4),
                     lam=LAMBDA)
            out.append(r)
            G.log('RESULT ' + json.dumps(r))
            with open(os.path.join(G.OUT, 'straighten_result.json'), 'w') as f:
                json.dump(out, f, indent=1)
    for arm in G.ARMS:
        rs = [r for r in out if r['arm'] == arm]
        seeds = ', '.join(f'{r["bpc"]:.4f}' for r in rs)
        c4, c8 = np.mean([r['cos_after_4'] for r in rs]), np.mean([r['cos_after_8'] for r in rs])
        G.log(f'{arm:>12}: bpc {np.mean([r["bpc"] for r in rs]):.4f} (seeds {seeds}) | cos after 4 {c4:.3f}, after 8 {c8:.3f}')


if __name__ == '__main__':
    main()
