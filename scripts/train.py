"""Train one or more arms on enwik8 (from the repo root: python scripts/train.py).

Recipe: WSD schedule, no decay on 1-D params, residual init 1/sqrt(2nl), z-loss, optional Muon.
Checkpoints carry the model's full config (saryu.model.checkpoint_dict), so load_checkpoint,
serve.py and talk.py rebuild any arm exactly, and resume restores data order and both optimizers.

ARCH picks the architecture; everything else about the arm comes from the environment:
  ARCH=saryu        the recurrence. MEMORY=1 adds the corrected matrix memory (output gate, A_log
                    decay), GATE_LB=1 the forget-gate lower bound, ATTN_EVERY=4 the 3:1 hybrid.
  ARCH=transformer  the same stack with every block attention (RoPE, GQA, gated) -- matched
                    embeddings, FFN and head, so the comparison is the mixer alone.
  ARCH=gru          pre-norm residual GRU (saryu.model.GRULM).
Width is found by binary search to TARGET_PARAMS, so arms are parameter-matched.

Session config for the launch: NL=8 CTX=512 BS=32 CHUNK=32 TARGET_PARAMS=23700000 (ACCUM=2 with
MEMORY=1, which does not fit a T4 at BS=32 otherwise), SAVE and RESUME
set, STEPS the TOTAL over all sessions (the WSD schedule spans them), WALLCAP_S per session.

REFERENCES
  [Liu et al. 2025] Muon is Scalable for LLM Training, arXiv 2502.16982
  [Wen et al. 2024] Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective, arXiv 2410.05192
"""
import glob
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TARGET_PARAMS = int(os.environ.get('TARGET_PARAMS', 25_000_000))
CTX = int(os.environ.get('CTX', 128))
BS = int(os.environ.get('BS', 48))
# Gradient accumulation: BS is split into ACCUM micro-batches. The memory arm's activations at
# BS=32, T=512, d=512, 8 layers are ~21 GB against a T4's 15 -- ACCUM=2 brings them to ~11.
ACCUM = int(os.environ.get('ACCUM', 1))
assert BS % ACCUM == 0, 'BS must divide by ACCUM'
NL = int(os.environ.get('NL', 4))
STEPS = int(os.environ.get('STEPS', 10000))
EVAL_LENS = [int(x) for x in os.environ.get('EVAL_LENS','128,512,2048,8192').split(',') if x.strip()]
SCORE_LAST = 128
EVAL_WINDOWS = 64
WALLCAP_S = float(os.environ.get('WALLCAP_S', 9 * 3600))   # one Kaggle session, eval after

if DEV == 'cuda':
    cap = torch.cuda.get_device_capability(0)
    archs = [int(a[3:5]) for a in torch.cuda.get_arch_list() if a.startswith('sm_')]
    print('  {} sm_{}{}'.format(torch.cuda.get_device_name(0), cap[0], cap[1]), flush=True)
    if cap[0] * 10 + cap[1] < min(archs):
        print('  UNUSABLE GPU -> CPU fallback', flush=True)
        DEV = 'cpu'
        STEPS = min(STEPS, 1200)
print('device ' + DEV, flush=True)


def fetch_enwik8(dest='enwik8'):
    """Download enwik8 from its canonical source. The Kaggle dataset is private to one account,
    so a kernel on any other account finds no corpus; kernels have internet, so fetch it."""
    import io
    import urllib.request
    import zipfile
    print('corpus not found locally -> downloading enwik8', flush=True)
    raw = urllib.request.urlopen('http://mattmahoney.net/dc/enwik8.zip', timeout=300).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z, open(dest, 'wb') as f:
        f.write(z.read('enwik8'))
    return dest


def load(vocab_min=100):
    cands = glob.glob('/kaggle/input/**/enwik8', recursive=True)
    _local = os.environ.get('CORPUS', 'corpus/enwik8')
    _p = cands[0] if cands else (_local if os.path.exists(_local)
                                 else 'enwik8' if os.path.exists('enwik8') else fetch_enwik8())
    raw = open(_p, 'rb').read().decode('utf-8', errors='ignore')
    if os.environ.get('CHARS'):        # laptop: cap the corpus to keep encode time sane
        raw = raw[:int(os.environ['CHARS'])]
    cps = np.frombuffer(raw.encode('utf-32-le'), dtype=np.uint32)
    uniq, counts = np.unique(cps, return_counts=True)
    keep = np.sort(uniq[counts >= vocab_min])
    pos = np.clip(np.searchsorted(keep, cps), 0, len(keep) - 1)
    return torch.tensor(np.where(keep[pos] == cps, pos + 1, 0).astype(np.int64)), len(keep) + 1


# model code: saryu/model.py (identical to what this script trained)
from saryu.model import GRULM, NHH, SaryuV3Block, SaryuV3LM, checkpoint_dict  # noqa: E402


def _ns5(G, steps=5):
    """Newton-Schulz orthogonalization (Keller Jordan coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tall:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Muon for 2D hidden matrices: orthogonalized momentum + decoupled decay."""

    def __init__(self, params, lr=0.02, momentum=0.95, wd=0.01):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                if 'buf' not in st:
                    st['buf'] = torch.zeros_like(p)
                buf = st['buf']
                buf.mul_(g['momentum']).add_(p.grad)
                upd = _ns5(p.grad.add(buf, alpha=g['momentum']))
                scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.mul_(1 - g['lr'] * g['wd'])
                p.add_(upd, alpha=-g['lr'] * scale)


def wsd_lambda(step, total, warm=0.05, decay=0.2):
    w, d0 = int(total * warm), int(total * (1 - decay))
    if step < w:
        return step / max(w, 1)
    if step < d0:
        return 1.0
    return max(0.0, (total - step) / max(total - d0, 1))


def sized(ctor, vocab, target, nl, lo=64, hi=2048):
    best = None
    while lo <= hi:
        mid = max(NHH, ((lo + hi) // 2 // NHH) * NHH)
        n = sum(p.numel() for p in ctor(vocab, mid, nl).parameters())
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (mid, n)
        if n < target:
            lo = mid + NHH
        else:
            hi = mid - NHH
    return best


def eval_ends(va, seed=99):
    """Scoring positions shared by every context length.

    A window of length L ENDS at one of these positions, so each L scores the SAME final
    SCORE_LAST characters with more or less context in front of them. (Until 2026-09-16 the window
    STARTS were drawn per length, so the columns of the results table scored different characters
    and were only loosely comparable.)

    The earliest position is set by EVAL_ANCHOR, not by the lengths this run happens to ask for, so
    two runs are comparable even if one evaluates at fewer lengths."""
    lo = int(os.environ.get('EVAL_ANCHOR', 8192)) + 1
    if lo >= len(va) - 1:                      # tiny corpora (smoke runs)
        lo = max(1, len(va) // 2)
    ge = torch.Generator().manual_seed(seed)
    return torch.randint(lo, len(va) - 1, (EVAL_WINDOWS,), generator=ge).tolist()


@torch.no_grad()
def bpc_at(m, va, L, ends):
    m.eval()
    if L > min(ends):
        m.train()
        return float('nan')                    # not enough text in front of the scoring positions
    per = max(1, min(32, 8192 // L))
    tot, ntok = 0.0, 0
    for i in range(0, len(ends), per):
        ch = ends[i:i + per]
        x = torch.stack([va[e - L:e] for e in ch]).to(DEV)
        y = torch.stack([va[e - L + 1:e + 1] for e in ch]).to(DEV)
        lg = m(x)[:, -SCORE_LAST:]
        yy = y[:, -SCORE_LAST:]
        tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yy.reshape(-1),
                                     reduction='sum'))
        ntok += yy.numel()
    m.train()
    return tot / ntok / math.log(2)


# ------------------------------------------------------------ main
t0 = time.time()
data, V = load()
print('enwik8: {:,} chars, vocab {} ({:.0f}s)'.format(len(data), V, time.time() - t0),
      flush=True)
# STANDARD enwik8 SPLIT: 90M train / 5M valid / 5M test. This was 95/5, which is why the
# README had to say our bpc is "not comparable with published enwik8 numbers". It is a one-line
# change that makes every number from here on citable instead of self-referential, and it is
# unfixable after a run rather than before one.
_n = len(data)
tr, va, te = data[:int(0.90 * _n)], data[int(0.90 * _n):int(0.95 * _n)], data[int(0.95 * _n):]

def modern_init(m, nl):
    """Residual-branch output projections scaled by 1/sqrt(2nl). The attention block names its
    projection `o`, the recurrent block `out`; the GRU has no residual projection to scale."""
    if not hasattr(m, 'mix'):
        return m
    with torch.no_grad():
        for blk in m.mix:
            (blk.out if hasattr(blk, 'out') else blk.o).weight.mul_(1.0 / (2 * nl) ** 0.5)
        for f in m.ffn:
            f.w2.weight.mul_(1.0 / (2 * nl) ** 0.5)
    return m


def split_params(m):
    twoD, rest = [], []
    for name, p in m.named_parameters():
        if p.ndim == 2 and 'emb' not in name and 'head' not in name:
            twoD.append(p)
        else:
            rest.append(p)
    return twoD, rest


def parse_arms(spec, seeds):
    """ARMS='adamw@1e-3,muon@0.02' with SEEDS='0,1,2' -> one arm per (setting, seed).

    The learning rate after @ is AdamW's in adamw mode and Muon's in muon mode (where the
    embeddings, the head and every 1-D parameter stay on AdamW at 1e-3, as Muon requires)."""
    arms = []
    for seed in [int(s) for s in seeds.split(',') if s.strip()]:
        for item in [a for a in spec.split(',') if a.strip()]:
            mode, _, lr = item.partition('@')
            lr = float(lr) if lr else (0.02 if mode == 'muon' else 1e-3)
            arms.append(('{}@{:g} s{}'.format(mode, lr, seed), mode, lr, seed))
    return arms


ARMS = (parse_arms(os.environ['ARMS'], os.environ.get('SEEDS', '0'))
        if os.environ.get('ARMS') else [('adamw@0.001 s0', 'adamw', 1e-3, 0)])
results = []
ARCH = os.environ.get('ARCH', 'saryu')
if ARCH not in ('saryu', 'transformer', 'gru'):
    raise SystemExit('ARCH must be saryu, transformer or gru, not {!r}'.format(ARCH))
# chunk size is exact at any value; 32-64 is 3-6x faster than 8 on a T4 (evidence/results/
# kernel_profile.txt). The released checkpoints were trained at 8.
CHUNK_TRAIN = int(os.environ.get('CHUNK', 32))
_on = lambda k: os.environ.get(k, '0') == '1'           # noqa: E731
# MEMORY=1 is the memory as corrected on 2026-09-22 and measured by evidence/efficiency.py's
# saryu-mem arm: output gate, A_log decay (floor -3), decoupled write. Its chunk is left to the
# block, which picks one float32 can hold at that floor.
MEM_KW = (dict(memory=True, mem_decay=True, mem_decouple=True, mem_ogate=True, mem_alog=True)
          if _on('MEMORY') else {})
MODEL_KW = dict(
    # gate options, off by default (defaults reproduce the released checkpoints)
    timescales=_on('GATE_TIMESCALES'), write_scale=_on('WRITE_SCALE'),
    # with timescales on, the gate's input term is scaled by this so the bias ladder is not swamped
    gate_w_scale=float(os.environ.get('GATE_W_SCALE', 0.01)),
    freeze_gate_bias=_on('FREEZE_GATE_BIAS'), gate_ceiling=_on('GATE_CEILING'),
    gate_lb=_on('GATE_LB'), chunk=CHUNK_TRAIN,
    # CONV_INIT=normal: short convs at N(0, 0.02), no bias, as the incumbents do
    conv_init=os.environ.get('CONV_INIT', 'default'),
    attn_every=(1 if ARCH == 'transformer' else int(os.environ.get('ATTN_EVERY', 0)) or None),
    # BO_PRELUDE / BO_CODA: boundary operator with that prelude-core-coda split; GROW_AT (a
    # fraction of STEPS): the core is two passes and the second is copied in and switched on then
    # (arXiv 2609.19107; evidence/results/growth_result.json)
    bo_prelude=int(os.environ.get('BO_PRELUDE', 0)), bo_coda=int(os.environ.get('BO_CODA', 0)),
    grow_passes=bool(os.environ.get('GROW_AT')),
    **MEM_KW)
GROW_AT = float(os.environ['GROW_AT']) if os.environ.get('GROW_AT') else None


def _ctor(vocab, width, nl):
    if ARCH == 'gru':
        return GRULM(vocab, width, nl)
    return SaryuV3LM(vocab, width, nl, **MODEL_KW)


def self_check():
    """Kernel vs step-by-step recurrence on THIS arm's configuration, at the training chunk, in
    float32 -- the dtype that trains. The check this replaced ran a bare level-1 block at chunk 8,
    so it could not see the memory, the hybrid, or a chunk that overflows float32; the float64 test
    suite was green on a configuration that trained NaN."""
    if ARCH == 'gru':
        return
    torch.manual_seed(0)
    # a prelude-core-coda split needs the real depth; the plain stack checks at 2 layers as before
    m = _ctor(64, 64, NL if MODEL_KW['bo_prelude'] else 2).eval()
    if getattr(m, 'grow_passes', False):
        m.grow()                       # check the grown stack, the one most of training runs
    for blk in m.mix:                  # zero-init output maps would hide the memory path entirely
        if getattr(blk, 'memory', False):
            torch.nn.init.normal_(blk.m_out.weight, std=0.05)
    x = torch.randint(0, 64, (2, 2 * CHUNK_TRAIN + 5))
    try:
        with torch.no_grad():
            SaryuV3Block.USE_KERNEL = True
            fast = m(x)
            SaryuV3Block.USE_KERNEL = False
            slow = m(x)
    finally:
        SaryuV3Block.USE_KERNEL = True
    err = float((fast - slow).abs().max())
    print('kernel self-check ({}, chunk {}): max err {:.2e}'.format(ARCH, CHUNK_TRAIN, err),
          flush=True)
    assert torch.isfinite(fast).all() and err < 1e-3, 'kernel != sequential on this arm -- aborting'


def save(path, m, name, step, opt, opt2, g):
    """Atomic: a session killed mid-write must not leave a truncated checkpoint in place."""
    torch.save(checkpoint_dict(m, arm=name, step=step, opt=opt.state_dict(), gen=g.get_state(),
                               opt2=(opt2.state_dict() if opt2 is not None else None),
                               use_kernel=SaryuV3Block.USE_KERNEL), path + '.tmp')
    os.replace(path + '.tmp', path)


self_check()


for name, mode, arm_lr, arm_seed in ARMS:
    d, n = sized(_ctor, V, TARGET_PARAMS, NL)
    torch.manual_seed(arm_seed)
    m = _ctor(V, d, NL).to(DEV)
    if mode != 'old':
        modern_init(m, NL)
    if mode == 'old':
        opt = torch.optim.AdamW(m.parameters(), lr=arm_lr, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, arm_lr, total_steps=STEPS,
                                                  pct_start=0.05)
        opt2 = None
    else:
        twoD, rest = split_params(m)
        decay1d = [p for p in rest if p.ndim >= 2]
        nodecay = [p for p in rest if p.ndim < 2]
        opt = torch.optim.AdamW([{'params': decay1d, 'weight_decay': 0.01},
                                 {'params': nodecay, 'weight_decay': 0.0}],
                                lr=(1e-3 if mode == 'muon' else arm_lr))
        if mode == 'muon':
            opt2 = Muon(twoD, lr=arm_lr, momentum=0.95, wd=0.01)
        else:
            opt.add_param_group({'params': twoD, 'weight_decay': 0.01})
            opt2 = None
        base_lrs = [g['lr'] for g in opt.param_groups]
        sch = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda st: wsd_lambda(st, STEPS))
    g = torch.Generator().manual_seed(1 + arm_seed)
    _start = 0
    _r = os.environ.get('RESUME')
    if _r and not os.path.exists(_r):
        # Kaggle mounts datasets at paths that vary (/kaggle/input/<slug>/ or
        # /kaggle/input/datasets/<owner>/<slug>/); look for the file by name. A RESUME that finds
        # nothing is an error: silently starting from scratch would spend a session re-training
        # what the last one already learned, under a log that looks like a resume.
        import glob as _glob
        _found = sorted(_glob.glob('/kaggle/input/**/' + os.path.basename(_r), recursive=True))
        if not _found:
            raise FileNotFoundError('RESUME={} not found (nor under /kaggle/input)'.format(_r))
        _r = _found[0]
    if _r and os.path.exists(_r):
        _ck = torch.load(_r, map_location=DEV, weights_only=False)
        m.load_state_dict(_ck['state'])
        if 'opt' in _ck:
            opt.load_state_dict(_ck['opt'])
        _start = int(_ck.get('step', 0))
        for _ in range(_start):
            sch.step()          # replay the schedule so LR is correct on resume
        # THE DATA ORDER. Without this the generator restarts from its seed and the resumed
        # session re-trains on exactly the batches the first session already saw -- silently,
        # with a loss curve that looks perfectly healthy. A two-session run would have been one
        # session of data seen twice.
        if 'gen' in _ck:
            # map_location=DEV moves the saved generator state onto the GPU with everything else,
            # and a CPU generator only takes a CPU ByteTensor: the resume test ran on CPU and could
            # not see this; the first resumed GPU session died on it (2026-09-25)
            g.set_state(_ck['gen'].cpu())
        else:
            print('  WARNING: checkpoint has no generator state; data order restarts and this'
                  ' session will repeat batches already seen', flush=True)
        # Muon's momentum buffers live in opt2 and were never saved, so a resumed muon run
        # restarted its momentum from zero every session.
        if opt2 is not None and _ck.get('opt2') is not None:
            opt2.load_state_dict(_ck['opt2'])
        # A session that fell back to the sequential path did so because the kernel went
        # non-finite; resuming on the kernel would walk straight back into it.
        if _ck.get('use_kernel') is False:
            SaryuV3Block.USE_KERNEL = False
            print('  checkpoint ran on the sequential path; staying on it', flush=True)
        print('  RESUMED from {} at step {}'.format(_r, _start), flush=True)
    name = '{} {}'.format(ARCH, name)
    print('{}: d={} {:,} params'.format(name, d, n), flush=True)
    t1, done, skips = time.time(), _start, 0
    for s in range(_start, STEPS):
        # GROWTH: at GROW_AT * STEPS the dormant second core pass becomes a copy of the first. The
        # flag is a saved buffer, so a session that resumes past this point is already grown.
        if GROW_AT is not None and s >= int(GROW_AT * STEPS) and not int(m.grown):
            m.grow()
            print('  GREW at step {}: {} blocks run per step'.format(s, m.blocks_run()), flush=True)
        i = torch.randint(0, len(tr) - CTX - 1, (BS,), generator=g)
        opt.zero_grad()
        if opt2 is not None:
            opt2.zero_grad()
        loss, finite = 0.0, True
        for mi in i.chunk(ACCUM):
            x = torch.stack([tr[j:j + CTX] for j in mi]).to(DEV)
            y = torch.stack([tr[j + 1:j + CTX + 1] for j in mi]).to(DEV)
            lg = m(x)
            ml = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
            if mode != 'old':
                ml = ml + 1e-4 * torch.logsumexp(lg, -1).pow(2).mean()   # z-loss
            if not torch.isfinite(ml):
                finite = False
                break
            (ml / ACCUM).backward()
            loss += float(ml.detach()) / ACCUM
        if not finite:
            skips += 1
            opt.zero_grad()
            sch.step()
            if skips >= 25 and SaryuV3Block.USE_KERNEL:
                SaryuV3Block.USE_KERNEL = False
                print('  25 non-finite steps -> permanent fallback to sequential path (~7x '
                      'slower; this session will reach far fewer steps)', flush=True)
            done = s + 1
            continue
        # A finite loss can still backpropagate a non-finite gradient (the float32 overflow found
        # on 2026-09-22 did both), and clipping a NaN norm writes NaN into every weight.
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)):
            skips += 1
            opt.zero_grad()
            if opt2 is not None:
                opt2.zero_grad()
            sch.step()
            done = s + 1
            continue
        opt.step()
        if opt2 is not None:
            fac = wsd_lambda(s, STEPS)
            for gg in opt2.param_groups:
                gg['lr'] = arm_lr * fac
            opt2.step()
        sch.step()
        done = s + 1
        if done % 1000 == 0:
            print('  step {:>5} train bpc {:.3f} {:.0f}s'.format(
                done, loss / math.log(2), time.time() - t1), flush=True)
        _sv = os.environ.get('SAVE', '')
        if _sv and done % max(1, int(os.environ.get('SAVE_EVERY', 500))) == 0:
            save(_sv, m, name, done, opt, opt2, g)
            print('    saved at step {}'.format(done), flush=True)
        if time.time() - t1 > WALLCAP_S:
            print('  WALLCAP at {}'.format(done), flush=True)
            break
    ts = time.time() - t1
    ends = eval_ends(va)
    row = {}
    for L in EVAL_LENS:
        try:
            row[L] = bpc_at(m, va, L, ends)
        except RuntimeError as e:
            row[L] = float('nan')
            print('  L={} failed: {}'.format(L, str(e)[:80]), flush=True)
            if DEV == 'cuda':
                torch.cuda.empty_cache()
        print('  bpc@{:<5} {:.4f}'.format(L, row[L]), flush=True)
    print('  non-finite steps skipped: {}'.format(skips), flush=True)
    results.append((name, d, n, done, ts / max(done - _start, 1), skips,
                    SaryuV3Block.USE_KERNEL, row))
    # Final save. SAVE if given; on Kaggle a default in the output directory; locally, nothing
    # (the old default was a /kaggle path, so a local run crashed after training).
    _sv = os.environ.get('SAVE') or ('/kaggle/working/saryu.pt' if os.path.isdir('/kaggle/working')
                                     else '')
    if _sv:
        save(_sv, m, name, done, opt, opt2, g)
    del m, opt
    if DEV == 'cuda':
        torch.cuda.empty_cache()

print('=' * 92)
print('RESULTS  arch {}  ctx {}  batch {}'.format(ARCH, CTX, BS))
print('{:>22} {:>5} {:>11} {:>6} {:>7} {:>6} '.format('arm', 'd', 'params', 'steps', 's/step',
                                                    'skips')
      + ' '.join('{:>10}'.format('bpc@' + str(L)) for L in EVAL_LENS))
print('-' * 92)
for name, d, n, done, sps, skips, kern, row in results:
    print('{:>22} {:>5} {:>11,} {:>6} {:>7.3f} {:>6} '.format(name, d, n, done, sps, skips)
          + ' '.join('{:>10.4f}'.format(row[L]) for L in EVAL_LENS)
          + ('' if kern else '   SEQUENTIAL FALLBACK'))
print('  s/step is over this session only; skips counts non-finite losses and gradients.')
