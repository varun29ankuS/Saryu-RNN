"""Does a recurrent drawing model improve when it can SEE its own canvas?

The question comes from Render-in-the-Loop (arXiv 2604.20730), which feeds the rendered drawing back
into an 8B vision-language model at every step. Nothing says that transfers to a 3M recurrence. The
reason to try it here is specific: Saryu's documented weakness is recall from a fixed state, and a
small canvas is a fixed-size spatial memory that does not need to be stored in that state.

THE CANVAS CONTAINS NO NEW INFORMATION. It is a deterministic function of the tokens already read,
so any gain is about what the model can learn to use, not about what it is told. That also makes a
leak the main way this experiment can lie, which is why MODE=selftest checks causality on every arm
and first confirms that the checker catches a deliberately leaky rasteriser.

TASK. Class-conditional Quick, Draw! on five categories (bee, bus, flower, giraffe, pig). Each
drawing is normalised to a 64x64 grid and written as tokens:

    CLASS  X Y  X Y ...  PENUP  X Y ...  EOS

ARMS, parameter-matched by width to TARGET (default 3M):

    saryu         plain recurrence (matrix memory and gate bound off)
    saryu+canvas  the same, adding a 32x32 ink + pen-position canvas to every token embedding
    gru           pre-norm residual GRU, the baseline that tied Saryu on text
    gru+canvas    the same canvas

METRICS.
    PRIMARY    held-out negative log-likelihood, bits per drawing, on the whole test split.
    SECONDARY  recognisability: the share of samples, at temperature 1.0, that an independently
               trained classifier assigns to the class they were conditioned on.

THE NOISE RULE, fixed in advance. A beats B only if the mean difference across seeds exceeds twice
the larger of the two seed standard deviations. Anything smaller is reported as a tie. With fewer
than two complete seeds no comparison is read at all.

REGISTERED PREDICTIONS, written before any run on real data:
  P1  saryu+canvas beats saryu on bits per drawing.
  P2  gru+canvas beats gru on bits per drawing.
  P3  saryu and gru tie on bits per drawing, as they did on enwik8.
  P4  saryu+canvas and gru+canvas tie on bits per drawing.
  P5  Each canvas arm beats its no-canvas partner on recognisability.

FALSIFIER. If P1 and P2 both fail, the canvas does not help at this scale, and the idea is not
carried into a larger model on the strength of the paper alone.

KNOWN LIMITS, named before the result. One learning rate is shared by all arms. Five categories of
doodles say nothing about illustration. Bits per drawing here is not comparable with published FID.
A run that was still improving when it stopped supports no claim about a capability limit, so each
run reports its improvement over the final 20% of training.

    MODE=selftest python evidence/draw_canvas.py     CPU, synthetic data, no download
    MODE=probe    python evidence/draw_canvas.py     real data, timing for each arm
    MODE=full     python evidence/draw_canvas.py     the experiment
Environment: MODE, TARGET, STEPS, BS, LR, NL, SEEDS, ARMS, BUDGET_H, NSAMPLE, DATA.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from saryu.model import SaryuV3LM                                    # noqa: E402
from saryu.metrics import Run                                        # noqa: E402

MODE = os.environ.get('MODE', 'selftest')
TARGET = int(os.environ.get('TARGET', 3_000_000))
STEPS = int(os.environ.get('STEPS', 6000))
BS = int(os.environ.get('BS', 64))
LR = float(os.environ.get('LR', 1e-3))
NL = int(os.environ.get('NL', 4))
SEEDS = int(os.environ.get('SEEDS', 3))
BUDGET_H = float(os.environ.get('BUDGET_H', 8.0))
NSAMPLE = int(os.environ.get('NSAMPLE', 200))                # samples per class
EVAL_EVERY = int(os.environ.get('EVAL_EVERY', 500))
CHUNK = int(os.environ.get('CHUNK', 32))
DATA = pathlib.Path(os.environ.get('DATA', '/tmp/quickdraw'))
OUT = pathlib.Path(ROOT) / 'out_draw'
URL = 'https://storage.googleapis.com/quickdraw_dataset/sketchrnn/{}.npz'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

CATS = ['bee', 'bus', 'flower', 'giraffe', 'pig']
G, RES, T = 64, 32, 256                 # coordinate grid, canvas size, maximum tokens
SEG = 64                                # samples along a segment, enough to leave no gaps at RES
CB = 128                                # canvas bottleneck
PAD, EOS, PENUP, CLS0 = 0, 1, 2, 3
X0 = CLS0 + len(CATS)
Y0 = X0 + G
V = Y0 + G


# ------------------------------------------------------------------ data
def encode(s3, cls):
    """stroke-3 (dx, dy, lift) -> token list, or None if it does not fit in T+1 tokens."""
    xy = np.cumsum(s3[:, :2].astype(np.float64), 0)
    lo = xy.min(0)
    span = max(float((xy.max(0) - lo).max()), 1.0)
    q = np.rint((xy - lo) / span * (G - 1)).astype(int)
    out, last = [CLS0 + cls], None
    for (x, y), lift in zip(q.tolist(), s3[:, 2].tolist()):
        if last != (x, y):
            out += [X0 + x, Y0 + y]
            last = (x, y)
        if lift:
            out.append(PENUP)
            last = None
    out.append(EOS)
    return out if len(out) <= T + 1 else None


def pack(seqs):
    a = np.full((len(seqs), T + 1), PAD, dtype=np.int16)
    for i, s in enumerate(seqs):
        a[i, :len(s)] = s
    return torch.from_numpy(a)


def load_real():
    DATA.mkdir(parents=True, exist_ok=True)
    split = {'train': [], 'valid': [], 'test': []}
    seen = dict.fromkeys(split, 0)
    for c, name in enumerate(CATS):
        p = DATA / f'{name}.npz'
        if not p.exists():
            urllib.request.urlretrieve(URL.format(name), p)
        # The sketch-rnn release stores variable-length arrays as pickled objects.
        z = np.load(p, allow_pickle=True, encoding='latin1')
        for k in split:
            for s in z[k]:
                seen[k] += 1
                e = encode(s, c)
                if e is not None:
                    split[k].append(e)
    for k in split:
        print(f'  {k}: kept {len(split[k]):,} of {seen[k]:,} '
              f'({len(split[k]) / seen[k]:.1%} fit in {T} tokens)', flush=True)
    return {k: pack(v) for k, v in split.items()}


def synthetic(n, seed=0):
    """Class-dependent polygons, so the pipeline can be tested without downloading anything."""
    r = np.random.default_rng(seed)
    out = []
    for i in range(n):
        c = i % len(CATS)
        pts = 6 + 2 * c
        a = np.linspace(0, 2 * np.pi, pts) + r.normal(0, .05, pts)
        xy = np.stack([np.cos(a), np.sin(a)], 1) * 100
        d = np.diff(np.vstack([[0, 0], xy]), axis=0).round()
        lift = np.zeros(pts)
        lift[pts // 2], lift[-1] = 1, 1
        out.append(encode(np.column_stack([d, lift]), c))
    return pack(out)


# ------------------------------------------------------------------ canvas
class Raster(nn.Module):
    """Tokens -> canvas after each token. Position t depends only on tokens 0..t."""

    @torch.no_grad()
    def forward(self, idx, last_only=False):
        B, L = idx.shape
        dev = idx.device
        ink = torch.zeros(B, RES * RES, dtype=torch.bool, device=dev)
        out = None if last_only else torch.zeros(B, L, 2, RES, RES, dtype=torch.bool, device=dev)
        xc, px, py = [torch.zeros(B, dtype=torch.long, device=dev) for _ in range(3)]
        cell = torch.full((B,), -1, dtype=torch.long, device=dev)
        has = torch.zeros(B, dtype=torch.bool, device=dev)
        alpha = torch.linspace(0, 1, SEG, device=dev)[None]
        rows = torch.arange(B, device=dev)
        for t in range(L):
            tok = idx[:, t]
            isx = (tok >= X0) & (tok < Y0)
            isy = tok >= Y0
            xc = torch.where(isx, tok - X0, xc)
            r = isy.nonzero()[:, 0]
            if len(r):
                x1, y1 = xc[r], tok[r] - Y0
                x0 = torch.where(has[r], px[r], x1)
                y0 = torch.where(has[r], py[r], y1)
                xs = (x0[:, None] + (x1 - x0)[:, None] * alpha).round().long() * RES // G
                ys = (y0[:, None] + (y1 - y0)[:, None] * alpha).round().long() * RES // G
                ink[r[:, None].expand_as(xs), ys * RES + xs] = True
                px[r], py[r] = x1, y1
                has[r] = True
                cell[r] = (y1 * RES // G) * RES + x1 * RES // G
            has = has & (tok != PENUP)
            if out is not None:
                out[:, t, 0] = ink.view(B, RES, RES)
                v = cell >= 0
                out[:, t, 1].view(B, -1)[rows[v], cell[v]] = True
        return ink.view(B, RES, RES) if last_only else out


class CanvasEmb(nn.Module):
    """Token embedding plus an encoding of the canvas. Starts exactly at the plain embedding."""

    def __init__(self, vocab, d):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.raster = Raster()
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(64 * 16, CB), nn.GELU())
        self.proj = nn.Linear(CB, d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, idx):
        e = self.tok(idx)
        m = idx != PAD
        add = torch.zeros_like(e)
        add[m] = self.proj(self.cnn(self.raster(idx)[m].float()))
        return e + add


# ------------------------------------------------------------------ arms
class SaryuNet(nn.Module):
    def __init__(self, d, nl, canvas):
        super().__init__()
        self.net = SaryuV3LM(V, d, nl, chunk=CHUNK)
        if canvas:
            self.net.emb = CanvasEmb(V, d)

    def forward(self, idx):
        return self.net(idx)


class GRUNet(nn.Module):
    """Pre-norm and residual per layer, matching the GRU arm of evidence/efficiency.py."""

    def __init__(self, d, nl, canvas):
        super().__init__()
        self.emb = CanvasEmb(V, d) if canvas else nn.Embedding(V, d)
        if not canvas:
            nn.init.normal_(self.emb.weight, std=0.02)
        self.lns = nn.ModuleList([nn.LayerNorm(d) for _ in range(nl)])
        self.rnns = nn.ModuleList([nn.GRU(d, d, batch_first=True) for _ in range(nl)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)

    def forward(self, idx):
        x = self.emb(idx)
        for ln, rnn in zip(self.lns, self.rnns):
            h, _ = rnn(ln(x))
            x = x + h
        return self.head(self.lnf(x))


ARMS = {'saryu': (SaryuNet, False), 'saryu+canvas': (SaryuNet, True),
        'gru': (GRUNet, False), 'gru+canvas': (GRUNet, True)}


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def sized(ctor, canvas, target, nl, lo=64, hi=1024, mult=8):
    best = None
    while lo <= hi:
        mid = ((lo + hi) // 2 // mult) * mult
        n = nparams(ctor(mid, nl, canvas))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (mid, n)
        if n < target:
            lo = mid + mult
        else:
            hi = mid - mult
    return best


# ------------------------------------------------------------------ training and evaluation
def cut(s):
    """Trim a batch to its longest drawing, then split into input and target."""
    L = int((s != PAD).sum(1).max())
    s = s[:, :L].long().to(DEV)
    return s[:, :-1], s[:, 1:]


@torch.no_grad()
def bits_per_drawing(m, data, bs=128):
    m.eval()
    tot = 0.0
    for i in range(0, len(data), bs):
        x, y = cut(data[i:i + bs])
        tot += float(F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1), ignore_index=PAD,
                                     reduction='sum'))
    m.train()
    return tot / math.log(2) / len(data)


@torch.no_grad()
def sample(m, cls, temp=1.0, seed=0):
    """Grammar is enforced identically for every arm, so samples are always valid drawings."""
    m.eval()
    g = torch.Generator(device=DEV).manual_seed(seed)
    seq = (cls + CLS0).long().to(DEV)[:, None]
    done = torch.zeros(len(seq), dtype=torch.bool, device=DEV)
    for _ in range(T - 1):
        logit = m(seq)[:, -1] / temp
        last = seq[:, -1]
        allow = torch.zeros_like(logit, dtype=torch.bool)
        wasx = (last >= X0) & (last < Y0)
        wasy = last >= Y0
        allow[wasx, Y0:] = True
        allow[~wasx, X0:Y0] = True
        allow[wasy | (last == PENUP), EOS] = True
        allow[wasy, PENUP] = True
        p = F.softmax(logit.masked_fill(~allow, -1e9), -1)
        nxt = torch.multinomial(p, 1, generator=g)[:, 0]
        nxt[done] = PAD
        done = done | (nxt == EOS)
        seq = torch.cat([seq, nxt[:, None]], 1)
        if done.all():
            break
    m.train()
    return seq


def train_classifier(tr, te, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(128, len(CATS))).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    rast = Raster()

    def batch(d):
        s = d.long().to(DEV)
        return rast(s[:, :-1] if s.shape[1] > 1 else s, last_only=True)[:, None].float(), s[:, 0] - CLS0

    n = min(len(tr), 40_000)
    g = torch.Generator().manual_seed(seed)
    for _ in range(4):
        order = torch.randperm(len(tr), generator=g)[:n]
        for i in range(0, n, 128):
            x, y = batch(tr[order[i:i + 128]])
            loss = F.cross_entropy(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    hit = 0
    with torch.no_grad():
        for i in range(0, len(te), 256):
            x, y = batch(te[i:i + 256])
            hit += int((net(x).argmax(1) == y).sum())
    return net, hit / len(te)


@torch.no_grad()
def recognisability(m, clf, seed):
    rast, hit, tot, keep = Raster(), 0, 0, []
    labels = torch.arange(len(CATS)).repeat_interleave(NSAMPLE)
    for i in range(0, len(labels), 128):
        c = labels[i:i + 128]
        s = sample(m, c, seed=seed + i)
        pred = clf(rast(s, last_only=True)[:, None].float()).argmax(1).cpu()
        hit += int((pred == c).sum())
        tot += len(c)
        keep.append(s.cpu())
    return hit / tot, keep


def strokes(seq):
    out, cur, x = [], [], 0
    for t in seq.tolist():
        if X0 <= t < Y0:
            x = t - X0
        elif t >= Y0:
            cur.append((x, t - Y0))
        elif t in (PENUP, EOS, PAD) and cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def grid(seqs, labels, path, per=8):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(CATS), per, figsize=(per * 1.3, len(CATS) * 1.3))
    for c in range(len(CATS)):
        idx = (labels == c).nonzero()[:, 0][:per].tolist()
        for j in range(per):
            a = ax[c, j]
            a.set_xlim(-2, G + 1)
            a.set_ylim(G + 1, -2)
            a.set_aspect('equal')
            a.axis('off')
            if j < len(idx):
                for st in strokes(seqs[idx[j]]):
                    a.plot(*zip(*st), color='#1b1b1b', lw=.9)
        ax[c, 0].set_title(CATS[c], fontsize=8, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def train(name, d, npar, data, seed, clf, steps):
    ctor, canvas = ARMS[name]
    torch.manual_seed(seed)
    m = ctor(d, NL, canvas).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    warm = min(200, max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / warm) * (
        .05 + .95 * .5 * (1 + math.cos(math.pi * min(1., s / max(1, steps))))))
    g = torch.Generator().manual_seed(1000 + seed)
    tr, va = data['train'], data['valid'][:2000]
    log = Run(f'draw-{name}-s{seed}', config=dict(arm=f'draw_canvas/{name}', d=d, nl=NL, params=npar,
                                                  bs=BS, steps=steps, lr=LR, seed=seed, chunk=CHUNK))
    t0, curve = time.time(), []
    for s in range(steps):
        x, y = cut(tr[torch.randint(0, len(tr), (BS,), generator=g)])
        loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1), ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if (s + 1) % EVAL_EVERY == 0 or s + 1 == steps:
            b = bits_per_drawing(m, va)
            curve.append((s + 1, b))
            log.log(s + 1, loss=float(loss), **{'eval/bits_per_drawing': b,
                                                'eval/hours': (time.time() - t0) / 3600})
            print(f'    {name:<13} s{seed} step {s + 1:>6}  val bits/drawing {b:8.2f}  '
                  f'({(time.time() - t0) / 60:.0f}m)', flush=True)
    train_s = time.time() - t0
    test = bits_per_drawing(m, data['test'])
    before = next((b for st, b in curve if st >= .8 * steps), curve[-1][1])
    late = (before - curve[-1][1]) / abs(before)
    rec, kept = recognisability(m, clf, seed) if clf is not None else (float('nan'), [])
    log.done(test_bits_per_drawing=test, recognisability=rec, late_improvement=late)
    if seed == 0 and kept:
        OUT.mkdir(exist_ok=True)
        labels = torch.arange(len(CATS)).repeat_interleave(NSAMPLE)
        grid(torch.nn.utils.rnn.pad_sequence([q for b in kept for q in b], batch_first=True),
             labels, OUT / f'samples_{name}.png')
        torch.save({'state': m.state_dict(), 'arm': name, 'd': d, 'nl': NL},
                   OUT / f'draw_{name}_s0.pt')
    return dict(arm=name, seed=seed, d=d, params=npar, test_bits=test, recognisability=rec,
                late_improvement=late, train_seconds=train_s, seconds=time.time() - t0)


# ------------------------------------------------------------------ reading the result
def verdict(res, a, b, key, lower_better):
    seeds = sorted({r['seed'] for r in res if r['arm'] == a} & {r['seed'] for r in res if r['arm'] == b})
    if len(seeds) < 2:
        return f'{a} vs {b}: VOID, fewer than two complete seeds'
    va = np.array([r[key] for r in res if r['arm'] == a and r['seed'] in seeds])
    vb = np.array([r[key] for r in res if r['arm'] == b and r['seed'] in seeds])
    gap = float(va.mean() - vb.mean())
    noise = 2 * max(float(va.std(ddof=1)), float(vb.std(ddof=1)))
    if abs(gap) <= noise:
        word = 'TIE within noise'
    else:
        word = f'{a if (gap < 0) == lower_better else b} WINS'
    return (f'{a} {va.mean():.3f} vs {b} {vb.mean():.3f}: gap {gap:+.3f}, noise threshold '
            f'{noise:.3f}, {len(seeds)} seeds -> {word}')


def report(res):
    print('\nRESULTS BY RUN')
    print(f'{"arm":<14}{"seed":>5}{"params":>11}{"test bits":>11}{"recog":>8}{"late impr":>11}{"hours":>7}')
    for r in sorted(res, key=lambda q: (q['arm'], q['seed'])):
        print(f'{r["arm"]:<14}{r["seed"]:>5}{r["params"]:>11,}{r["test_bits"]:>11.2f}'
              f'{r["recognisability"]:>8.3f}{r["late_improvement"]:>11.2%}{r["seconds"] / 3600:>7.2f}')
    print('\nREAD AGAINST THE REGISTERED PREDICTIONS')
    k, rk = 'test_bits', 'recognisability'
    print('  P1 (predicted saryu+canvas wins):', verdict(res, 'saryu+canvas', 'saryu', k, True))
    print('  P2 (predicted gru+canvas wins):  ', verdict(res, 'gru+canvas', 'gru', k, True))
    print('  P3 (predicted tie):              ', verdict(res, 'saryu', 'gru', k, True))
    print('  P4 (predicted tie):              ', verdict(res, 'saryu+canvas', 'gru+canvas', k, True))
    print('  P5a (predicted saryu+canvas wins):', verdict(res, 'saryu+canvas', 'saryu', rk, False))
    print('  P5b (predicted gru+canvas wins):  ', verdict(res, 'gru+canvas', 'gru', rk, False))


# ------------------------------------------------------------------ self-test
def first_change(fn, idx, t):
    """Largest change at positions <= t when only tokens after t are altered."""
    other = idx.clone()
    other[:, t + 1:] = X0 + (other[:, t + 1:] - X0 + 7) % G
    a, b = fn(idx).float(), fn(other).float()
    return float((a[:, :t + 1] - b[:, :t + 1]).abs().max())


def selftest():
    torch.manual_seed(0)
    data = synthetic(64)
    x = data[:8, :64].long()
    r = Raster()

    # A known drawing: a horizontal line, a pen lift, and a separate dot.
    toks = [CLS0, X0, Y0 + 8, X0 + 16, Y0 + 8, PENUP, X0 + 40, Y0 + 40, EOS]
    ink = r(torch.tensor([toks]), last_only=True)[0]
    assert ink[4, :9].all() and int(ink.sum()) == 10, 'raster: wrong pixels'
    assert not ink[4, 9:].any(), 'raster: pen lift drew a connecting line'
    print('ok  raster draws the known answer and respects pen lifts')

    assert first_change(r, x, 20) == 0, 'raster leaks future tokens'
    leaky = lambda q: torch.roll(r(q), -1, 1)        # a deliberately wrong canvas, one step ahead
    assert first_change(leaky, x, 20) > 0, 'the causality check cannot see a known leak'
    print('ok  raster is causal, and the check catches a deliberately leaky canvas')

    for name, (ctor, canvas) in ARMS.items():
        m = ctor(64, 2, canvas).eval()
        with torch.no_grad():
            gap = first_change(m, x, 20)
        assert gap < 1e-4, f'{name}: logits depend on future tokens ({gap:.2e})'
        s = sample(m, torch.arange(len(CATS)), seed=1)[:, :40]
        for row in s.tolist():
            for a, b in zip(row, row[1:]):
                if X0 <= a < Y0:
                    assert b >= Y0, f'{name}: sampler broke the grammar'
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        first = None
        for _ in range(25):
            a, b = cut(data[:32])
            loss = F.cross_entropy(m(a).reshape(-1, V), b.reshape(-1), ignore_index=PAD)
            first = float(loss) if first is None else first
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert float(loss) < first * .8, f'{name}: loss did not fall ({first:.2f} -> {float(loss):.2f})'
        print(f'ok  {name:<13} causal (max change {gap:.1e}), valid samples, '
              f'loss {first:.2f} -> {float(loss):.2f}')

    res = []
    for seed, shift in enumerate([0., .1, .2]):
        res += [dict(arm='a', seed=seed, v=1 + shift), dict(arm='b', seed=seed, v=9 + shift),
                dict(arm='c', seed=seed, v=1.05 + shift)]
    assert 'a WINS' in verdict(res, 'a', 'b', 'v', True), 'noise rule missed a clear win'
    assert 'TIE' in verdict(res, 'a', 'c', 'v', True), 'noise rule called a tie a win'
    print('ok  the noise rule separates a clear win from a tie')
    print('SELFTEST PASSED')
    return 0


# ------------------------------------------------------------------ entry points
def main():
    if MODE == 'selftest':
        return selftest()
    t0 = time.time()
    print(f'device {DEV} | {MODE}', flush=True)
    data = load_real()
    want = [a for a in os.environ.get('ARMS', ','.join(ARMS)).split(',') if a in ARMS]
    specs = {}
    for name in want:
        ctor, canvas = ARMS[name]
        specs[name] = sized(ctor, canvas, TARGET, NL)
        print(f'  {name:<13} d={specs[name][0]:>4}  {specs[name][1]:>10,} params', flush=True)

    if MODE == 'probe':
        for name in want:
            ctor, canvas = ARMS[name]
            m = ctor(specs[name][0], NL, canvas).to(DEV)
            opt = torch.optim.AdamW(m.parameters(), lr=LR)
            ts = []
            for i in range(25):
                t1 = time.time()
                x, y = cut(data['train'][torch.randint(0, len(data['train']), (BS,))])
                loss = F.cross_entropy(m(x).reshape(-1, V), y.reshape(-1), ignore_index=PAD)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if DEV == 'cuda':
                    torch.cuda.synchronize()
                ts.append(time.time() - t1)
            per = float(np.median(ts[5:]))
            t1 = time.time()
            sample(m, torch.arange(len(CATS)).repeat(26)[:128])
            peak = torch.cuda.max_memory_allocated() / 1e9 if DEV == 'cuda' else 0
            print(f'  {name:<13} {per:.3f} s/step | {STEPS} steps = {per * STEPS / 3600:.2f} h | '
                  f'128 samples {time.time() - t1:.0f}s | peak {peak:.1f} GB', flush=True)
        return 0

    OUT.mkdir(exist_ok=True)
    clf, acc = train_classifier(data['train'], data['test'])
    print(f'classifier accuracy on real test drawings: {acc:.3f}', flush=True)
    real = data['test'][torch.randperm(len(data['test']), generator=torch.Generator().manual_seed(0))[:2000]]
    grid(real, (real[:, 0] - CLS0), OUT / 'samples_real.png')
    res, longest = [], 0.
    for seed in range(SEEDS):
        for name in want:
            if (time.time() - t0 + longest * 1.2) / 3600 > BUDGET_H:
                print(f'  SKIPPED {name} seed {seed}: would pass the {BUDGET_H} h budget', flush=True)
                continue
            r = train(name, specs[name][0], specs[name][1], data, seed, clf, STEPS)
            longest = max(longest, r['seconds'])
            res.append(r)
            (OUT / 'results.json').write_text(json.dumps(dict(classifier=acc, runs=res), indent=1))
    report(res)
    print(f'\nclassifier accuracy on real drawings: {acc:.3f} (the ceiling for recognisability)')
    print(f'total {(time.time() - t0) / 3600:.2f} h')
    return 0


if __name__ == '__main__':
    sys.exit(main())
