"""CAN THE MEMORY SAY "NOT STORED"?  The presence channel (mem_presence), after Navya-Nyaya's abhava.

The delta-rule read is RMS-normalised per head before the output projection. A query whose key was
never written reads S q ~ 0, and the norm scales that to a unit-size vector: the network downstream
sees something the same size as a real recall. mem_presence passes the log of each head's read
magnitude BEFORE the norm through its own zero-initialised projection.

TASK. 4-pair MQAR as in memory_on.py (d=128, H=8, nh=2, 2 layers), except that half the queries ask
for a key that was NOT stored -- drawn from entities that appear nowhere in the sequence -- and the
right answer is a dedicated ABSENT token.

REGISTERED PREDICTION, before running: with presence on, absent-query accuracy rises and false
recall (answering an absent query with a stored value) falls, at no cost to present-query recall.
FALSIFIER: equal absent accuracy and false recall with presence off and on -- the network already
recovers absence without the magnitude, and the norm is not the bottleneck.

RUN 1 (P_ABSENT=0.5, 3000 steps) was UNINFORMATIVE: both arms settled on answering ABSENT to
everything, which scores 0.5 for free, and never learned recall (present <= 0.12), so the
hypothesis was never tested. Run 2 lowers P_ABSENT to 0.25, where the shortcut is worth 0.25.

    python evidence/absence.py   Environment: STEPS (3000), SEEDS (2), LR (1e-3), P_ABSENT (0.5), THREADS
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from saryu.model import SaryuV3LM  # noqa: E402

STEPS = int(os.environ.get('STEPS', 3000))
SEEDS = int(os.environ.get('SEEDS', 2))
LR = float(os.environ.get('LR', 1e-3))
D, H, NH, NL, BS, GAP, NENT, NPAIRS = 128, 8, 2, 2, 32, 4, 64, 4
SEP, ABSENT = NENT, NENT + 1
P_ABSENT = float(os.environ.get('P_ABSENT', 0.5))   # share of queries whose key was never stored
torch.set_num_threads(int(os.environ.get('THREADS', 4)))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def make(rng):
    e = rng.choice(NENT, size=2 * NPAIRS, replace=False)
    ks, vs = e[:NPAIRS], e[NPAIRS:]
    rest = np.setdiff1d(np.arange(NENT), e)
    gap = rng.choice(rest, size=GAP, replace=True)
    s = []
    for a, b in zip(ks, vs):
        s += [int(a), int(b)]
    s += [int(x) for x in gap]
    if rng.random() >= P_ABSENT:
        i = int(rng.integers(0, NPAIRS))
        return s + [SEP, int(ks[i])], int(vs[i]), True, vs
    unseen = np.setdiff1d(rest, gap)                     # appears nowhere in the sequence
    return s + [SEP, int(rng.choice(unseen))], ABSENT, False, vs


def batch(rng, bs):
    o = [make(rng) for _ in range(bs)]
    return (torch.tensor([a for a, *_ in o]), torch.tensor([b for _, b, *_ in o]),
            torch.tensor([p for _, _, p, _ in o]), [v for *_, v in o])


@torch.no_grad()
def evaluate(m):
    m.eval()
    rng = np.random.default_rng(7)
    pres_ok = pres_n = abs_ok = abs_n = false_recall = 0
    for _ in range(16):
        x, y, present, vals = batch(rng, BS)
        pred = m(x.to(dev))[:, -1].argmax(-1).cpu()
        for j in range(BS):
            if present[j]:
                pres_n += 1
                pres_ok += int(pred[j] == y[j])
            else:
                abs_n += 1
                abs_ok += int(pred[j] == ABSENT)
                false_recall += int(int(pred[j]) in set(int(v) for v in vals[j]))
    m.train()
    return pres_ok / pres_n, abs_ok / abs_n, false_recall / abs_n


def train(presence, seed):
    torch.manual_seed(seed)
    m = SaryuV3LM(NENT + 2, D, NL, nh=NH, H=H, memory=True, mem_presence=presence).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(1000 + seed)
    best = (0, 0, 1, 0)
    for s in range(STEPS):
        x, y, _, _ = batch(rng, BS)
        loss = F.cross_entropy(m(x.to(dev))[:, -1], y.to(dev))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if (s + 1) % 500 == 0:
            p, a, fr = evaluate(m)
            if p + a > best[0] + best[1]:
                best = (p, a, fr, s + 1)
            print(f'    presence={presence} seed={seed} step {s + 1}: present {p:.3f} absent {a:.3f} '
                  f'false-recall {fr:.3f}', flush=True)
    return best


def main():
    print(f'ABSENCE  4-pair MQAR, {P_ABSENT:.0%} of queries unstored; d={D} H={H} nh={NH} L={NL}, {STEPS} steps, '
          f'{SEEDS} seeds; the always-ABSENT shortcut scores {P_ABSENT:.2f} overall')
    t0 = time.time()
    rows = []
    for presence in (False, True):
        for seed in range(SEEDS):
            rows.append((presence, seed) + train(presence, seed))
    print(f'\n{"presence":>9} {"seed":>4} {"present":>8} {"absent":>7} {"false-recall":>13} {"at step":>8}')
    for pr, sd, p, a, fr, st in rows:
        print(f'{str(pr):>9} {sd:>4} {p:>8.3f} {a:>7.3f} {fr:>13.3f} {st:>8}')
    print(f'\n{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
